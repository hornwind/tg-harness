package bboltstor

import (
	"errors"
	"fmt"
	"time"

	"go.etcd.io/bbolt"
	bbolterrors "go.etcd.io/bbolt/errors"
)

// JournalAdmissionLimits bounds durable admission. Values arrive from the
// service layer; this package stays configuration-blind.
type JournalAdmissionLimits struct {
	PerChatLimit  int
	GlobalLimit   int
	MaxEntryBytes int
}

// JournalAdmission is the caller-supplied content of one new journal row.
// Lifecycle fields — version, group, sequence, state, mutation marker,
// attempt bookkeeping, and the wall-clock created/updated timestamps —
// are stamped by the admission transaction and cannot be supplied here,
// so no caller can forge a non-pending or marker-ambiguous row through
// admission. ReferenceTime is the sole exception: an optional
// caller-supplied event time, already UTC-normalized and
// microsecond-aligned at the tool boundary, stored verbatim as the row's
// reference; nil means the transaction stamps its own clock as the
// reference. This layer does not re-normalize caller input.
type JournalAdmission struct {
	UUID              string
	Name              string
	Content           string
	SourceDescription string
	ReferenceTime     *time.Time
	Actor             JournalActor
}

// JournalQuotaFullError reports admission refused by a retained-row limit.
// Every retained row counts — pending, in-flight, completed-cleanup,
// failed, needs-reconciliation, and corrupt — and retained rows are never
// evicted automatically; freeing capacity is an operator action.
type JournalQuotaFullError struct {
	ChatID   int64
	PerChat  bool // false: the global limit was reached
	Retained int
	Limit    int
}

func (e *JournalQuotaFullError) Error() string {
	if e.PerChat {
		return fmt.Sprintf(
			"memory journal for chat %d is full: %d retained entries (limit %d); failed, needs-reconciliation, and corrupt rows all count toward the limit and are never evicted automatically; an operator must reconcile or clean up retained entries before new writes are accepted",
			e.ChatID, e.Retained, e.Limit)
	}
	return fmt.Sprintf(
		"global memory journal capacity is full: %d retained entries across all chats (limit %d); no chat can accept new writes until an operator reconciles or removes retained entries",
		e.Retained, e.Limit)
}

// JournalChatBlockedError reports admission refused because the chat holds
// a row awaiting manual reconciliation: corrupt, unknown version, group
// mismatch, or state needs-reconciliation. The row is preserved untouched.
type JournalChatBlockedError struct {
	ChatID int64
	Key    string
	Cause  error
}

func (e *JournalChatBlockedError) Error() string {
	return fmt.Sprintf(
		"chat %d is blocked by journal row %q awaiting manual reconciliation: %v; new memory writes for this chat are refused until an operator resolves the row",
		e.ChatID, e.Key, e.Cause)
}

// JournalEntryTooLargeError reports a row whose serialized form exceeds the
// configured entry cap even though admission received it field by field.
type JournalEntryTooLargeError struct {
	ChatID int64
	UUID   string
	Size   int
	Limit  int
}

func (e *JournalEntryTooLargeError) Error() string {
	return fmt.Sprintf(
		"episode %s for chat %d encodes to %d bytes, above the %d-byte journal entry limit; shorten the episode name, text, or source description and submit again with a fresh UUID",
		e.UUID, e.ChatID, e.Size, e.Limit)
}

// JournalDuplicateUUIDError reports an admission reusing an episode UUID
// already retained in the chat. Retained rows are never overwritten or
// evicted; every add_memory invocation must generate a fresh UUID.
type JournalDuplicateUUIDError struct {
	ChatID int64
	UUID   string
}

func (e *JournalDuplicateUUIDError) Error() string {
	return fmt.Sprintf(
		"chat %d already retains a journal row with episode UUID %q; each invocation must generate a fresh UUID and retained rows are never overwritten",
		e.ChatID, e.UUID)
}

// JournalCommitOutcomeUnknownError reports an admission whose transaction
// function succeeded but whose commit could not be confirmed. The row may
// or may not be durable; it must not be treated as a definite refusal, and callers
// must not blindly resubmit (a fresh submission creates a different
// episode and can duplicate logical memory).
type JournalCommitOutcomeUnknownError struct {
	ChatID int64
	Cause  error
}

func (e *JournalCommitOutcomeUnknownError) Error() string {
	return fmt.Sprintf(
		"journal admission for chat %d could not be confirmed: the transaction commit failed (%v); the row may or may not be durable and must not be treated as a definite refusal",
		e.ChatID, e.Cause)
}

func (e *JournalCommitOutcomeUnknownError) Unwrap() error { return e.Cause }

// AdmitJournalRow durably admits one new pending journal row in a single
// Update transaction: resolve (creating if absent) the chat's nested
// gmjournal bucket, refuse duplicate episode UUIDs, scan the chat for
// rows that block admission, enforce per-chat and global retained-row
// quotas, enforce the encoded-entry cap, allocate the next durable
// per-chat sequence, write the row with state pending and an explicit
// false mutation marker, and commit. now stamps the created and updated
// lifecycle times, and the row reference when no caller reference is
// supplied; now is normalized to UTC, while a supplied reference is
// stored verbatim as boundary-normalized. It returns the allocated
// sequence.
//
// Error contract: a transaction-function failure is a definite rollback
// (nothing written); a commit-phase failure returns
// *JournalCommitOutcomeUnknownError. Rejections are typed and
// self-contained; none of them modifies or removes any stored row.
func (r *Repository) AdmitJournalRow(chatID int64, adm JournalAdmission, limits JournalAdmissionLimits, now time.Time) (uint64, error) {
	var seq uint64
	var fnErr error
	err := r.DB.Update(func(tx *bbolt.Tx) error {
		seq2, inner := admitJournalRowTx(tx, chatID, adm, limits, now.UTC())
		seq, fnErr = seq2, inner
		return inner
	})
	return seq, classifyAdmissionUpdate(chatID, fnErr, err)
}

// classifyAdmissionUpdate maps the Update outcome pair to the admission
// verdict: a function error is a definite rollback; an Update error with
// no function error means the commit phase failed and durability cannot be
// established. Pre-transaction failures (database not open, read-only
// database) never ran the function and are definite refusals.
func classifyAdmissionUpdate(chatID int64, fnErr, updateErr error) error {
	if updateErr == nil {
		return nil
	}
	if fnErr != nil {
		return fnErr
	}
	if errors.Is(updateErr, bbolterrors.ErrDatabaseNotOpen) || errors.Is(updateErr, bbolterrors.ErrDatabaseReadOnly) {
		return fmt.Errorf(
			"journal admission for chat %d did not start: the transaction never ran (%w); nothing was written; re-open the database read-write and try again",
			chatID, updateErr)
	}
	return &JournalCommitOutcomeUnknownError{ChatID: chatID, Cause: updateErr}
}

// admitJournalRowTx is the in-transaction admission body. Check order is
// part of the contract: bucket, duplicate UUID, blocked scan plus per-chat
// count in one pass, per-chat quota, global quota, sequence, encode with
// the entry cap, put. Every failure path leaves the transaction to roll
// back untouched; because the whole transaction reverts, an over-cap or
// otherwise rejected admission consumes no sequence number.
func admitJournalRowTx(tx *bbolt.Tx, chatID int64, adm JournalAdmission, limits JournalAdmissionLimits, now time.Time) (uint64, error) {
	bucket, err := journalBucket(tx, chatID, true)
	if err != nil {
		return 0, err
	}

	uuidKey := []byte(adm.UUID)
	if bucket.Get(uuidKey) != nil {
		return 0, &JournalDuplicateUUIDError{ChatID: chatID, UUID: adm.UUID}
	}

	// One pass counts every key (corrupt rows are retained rows too) and
	// decodes each to detect a chat-blocking row. Blocked wins over a full
	// quota in the same chat: it is the classification requiring human
	// action, so the scan aborts admission before the quota checks.
	canonicalGroup := fmt.Sprintf("%d", chatID)
	retained := 0
	var blocked *JournalChatBlockedError
	blockedBy := func(key string, cause error) {
		blocked = &JournalChatBlockedError{ChatID: chatID, Key: key, Cause: cause}
	}
	err = bucket.ForEach(func(k, v []byte) error {
		if v == nil {
			return nil // nested buckets are not rows
		}
		retained++
		key := string(k)
		row, decodeErr := DecodeJournalRow(key, v)
		switch {
		case decodeErr != nil:
			blockedBy(key, decodeErr)
		case row.Group != canonicalGroup:
			blockedBy(key, fmt.Errorf("row carries group %q which does not match its chat bucket %d; the row does not belong to this chat", row.Group, chatID))
		case row.State == JournalStateNeedsReconciliation:
			blockedBy(key, fmt.Errorf("row state is %q", row.State))
		}
		if blocked != nil {
			return blocked
		}
		return nil
	})
	if err != nil {
		return 0, err
	}

	if retained >= limits.PerChatLimit {
		return 0, &JournalQuotaFullError{ChatID: chatID, PerChat: true, Retained: retained, Limit: limits.PerChatLimit}
	}
	global, err := countRetainedJournalRows(tx)
	if err != nil {
		return 0, err
	}
	if global >= limits.GlobalLimit {
		return 0, &JournalQuotaFullError{ChatID: chatID, PerChat: false, Retained: global, Limit: limits.GlobalLimit}
	}

	// The sequence is allocated before encoding so the entry cap measures
	// the exact bytes that would be written; decode rejects a row whose
	// sequence field is absent, so a sequence-less pre-measurement cannot
	// produce a valid encoding.
	seq, err := bucket.NextSequence()
	if err != nil {
		return 0, fmt.Errorf(
			"allocating the next journal sequence for chat %d failed: %s; the admission was rolled back and nothing was written",
			chatID, err)
	}
	// The row reference is the caller's event time when supplied; the
	// admission wall clock otherwise. The lifecycle stamps always use the
	// wall clock — the two clocks are never conflated.
	reference := now
	if adm.ReferenceTime != nil {
		reference = *adm.ReferenceTime
	}
	row := JournalRow{
		Version:           JournalEntryVersion,
		UUID:              adm.UUID,
		Group:             canonicalGroup,
		Sequence:          seq,
		Name:              adm.Name,
		Content:           adm.Content,
		SourceDescription: adm.SourceDescription,
		ReferenceTime:     reference,
		Actor:             adm.Actor,
		State:             JournalStatePending,
		MutationStarted:   new(false),
		AttemptCount:      0,
		NextAttemptAt:     time.Time{},
		CreatedAt:         now,
		UpdatedAt:         now,
	}
	encoded, err := EncodeJournalRow(row)
	if err != nil {
		return 0, err
	}
	if len(encoded) > limits.MaxEntryBytes {
		return 0, &JournalEntryTooLargeError{ChatID: chatID, UUID: adm.UUID, Size: len(encoded), Limit: limits.MaxEntryBytes}
	}
	if err := bucket.Put(uuidKey, encoded); err != nil {
		return 0, fmt.Errorf(
			"storing journal row %q for chat %d failed: %s; the admission was rolled back and nothing was written",
			adm.UUID, chatID, err)
	}
	return seq, nil
}

// countRetainedJournalRows counts every journal row across every canonical
// chat bucket without decoding anything: a stored key is a retained row,
// so corrupt and unknown-version rows count. It mirrors the streaming
// discovery scan's bucket enumeration (canonical decimal names only,
// reserved roots skipped, absent nested buckets skipped); keep the two in
// sync if either changes.
func countRetainedJournalRows(tx *bbolt.Tx) (int, error) {
	total := 0
	c := tx.Cursor()
	for k, _ := c.First(); k != nil; k, _ = c.Next() {
		name := string(k)
		if _, ok := ParseCanonicalChatID(name); !ok || IsReservedApplicationRoot(name) {
			continue
		}
		root := tx.Bucket(k)
		if root == nil {
			continue
		}
		journal := root.Bucket([]byte(JournalBucketName))
		if journal == nil {
			// gmjournal as a plain value instead of a nested bucket is
			// skipped, same rule as the streaming scan.
			continue
		}
		if err := journal.ForEach(func(_, v []byte) error {
			if v != nil {
				total++
			}
			return nil
		}); err != nil {
			return 0, fmt.Errorf("counting retained journal rows in chat bucket %q failed: %s", name, err)
		}
	}
	return total, nil
}
