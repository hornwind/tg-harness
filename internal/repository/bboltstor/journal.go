package bboltstor

import (
	"fmt"
	"strconv"
	"time"

	"github.com/hornwind/tg-harness/internal/metrics"

	"go.etcd.io/bbolt"
)

// ParseCanonicalChatID reports whether name is the canonical base-10
// spelling of a nonzero int64: parseable, nonzero, and byte-identical to
// its own strconv.FormatInt rendering (rejects "+5", "007", "-0",
// surrounding whitespace, non-ASCII digits, and int64 overflow). Negative
// IDs are valid Telegram group/supergroup chats.
func ParseCanonicalChatID(name string) (int64, bool) {
	v, err := strconv.ParseInt(name, 10, 64)
	if err != nil || v == 0 || strconv.FormatInt(v, 10) != name {
		return 0, false
	}
	return v, true
}

func isCanonicalGroup(group string) bool {
	_, ok := ParseCanonicalChatID(group)
	return ok
}

// InitJournalBucket ensures the nested gmjournal bucket exists beneath the
// chat bucket named by the exact decimal chat ID. Idempotent. It creates
// the chat root only if absent and touches no sibling nested buckets
// (ctxA/ctxB/runs stay the existing init path's business). Feature-gated
// callers decide whether journal buckets may be created at all; this
// package reads no configuration.
func (r *Repository) InitJournalBucket(chatID int64) error {
	return r.DB.Update(func(tx *bbolt.Tx) error {
		_, err := journalBucket(tx, chatID, true)
		return err
	})
}

// journalBucket resolves the nested gmjournal bucket inside the chat root.
// With create=true the chat root and the nested bucket are created if
// missing (admission paths); with create=false a missing root or nested
// bucket returns a self-contained not-found error (read paths). Shared by
// every exported CRUD method and by the admission transaction that lives
// in this package (quota check + sequence + put in one Update tx).
func journalBucket(tx *bbolt.Tx, chatID int64, create bool) (*bbolt.Bucket, error) {
	rootName := fmt.Sprintf("%d", chatID)
	root := tx.Bucket([]byte(rootName))
	if root == nil && create {
		var err error
		root, err = tx.CreateBucketIfNotExists([]byte(rootName))
		if err != nil {
			return nil, fmt.Errorf("journal storage setup for chat %d failed: could not create chat bucket %q: %s; verify the database is writable and retry", chatID, rootName, err)
		}
	}
	if root == nil {
		return nil, fmt.Errorf("chat bucket %q not found for chat %d; journal rows live beneath an existing chat root. Call InitJournalBucket first", rootName, chatID)
	}

	journal := root.Bucket([]byte(JournalBucketName))
	if journal == nil && create {
		var err error
		journal, err = root.CreateBucketIfNotExists([]byte(JournalBucketName))
		if err != nil {
			return nil, fmt.Errorf("journal storage setup for chat %d failed: could not create nested bucket %q beneath chat bucket %q: %s; check that %q is not already a plain value and retry", chatID, JournalBucketName, rootName, err, JournalBucketName)
		}
	}
	if journal == nil {
		return nil, fmt.Errorf("nested journal bucket %q not found beneath chat bucket %q; call InitJournalBucket before reading or writing journal rows", JournalBucketName, rootName)
	}
	return journal, nil
}

// GetJournalRow fetches and decodes one row by episode UUID. Unknown
// version and corrupt rows return their typed errors; the raw bytes stay
// untouched in the database.
func (r *Repository) GetJournalRow(chatID int64, uuid string) (JournalRow, error) {
	var row JournalRow
	err := r.DB.View(func(tx *bbolt.Tx) error {
		journal, err := journalBucket(tx, chatID, false)
		if err != nil {
			return err
		}
		raw := journal.Get([]byte(uuid))
		if raw == nil {
			return fmt.Errorf("journal row %q not found in chat %d; the episode was never written or was already deleted. Re-check the UUID or create a new journal entry", uuid, chatID)
		}
		row, err = DecodeJournalRow(uuid, raw)
		return err
	})
	if err != nil {
		return JournalRow{}, err
	}
	return row, nil
}

// PutJournalRow encodes and stores one complete row under its UUID,
// overwriting any current row (transition writers own overwrite policy).
func (r *Repository) PutJournalRow(chatID int64, row JournalRow) error {
	encoded, err := EncodeJournalRow(row)
	if err != nil {
		return err
	}
	return r.DB.Update(func(tx *bbolt.Tx) error {
		journal, err := journalBucket(tx, chatID, false)
		if err != nil {
			return err
		}
		if err := journal.Put([]byte(row.UUID), encoded); err != nil {
			return fmt.Errorf("storing journal row %q for chat %d failed: %s", row.UUID, chatID, err)
		}
		return nil
	})
}

// UpdateJournalRow atomically read-modify-writes one row inside a single
// Update transaction: decode, hand the decoded row to mutate, re-encode,
// commit. A mutate error rolls the whole transaction back, leaving the
// stored bytes unchanged. Corrupt or unknown-version rows surface their
// typed decode errors here — callers cannot accidentally rewrite a row
// they could not read. Consumed by the state-machine transitions
// (in-flight claim, mutation-marker commit, completion, retry fields).
func (r *Repository) UpdateJournalRow(chatID int64, uuid string, mutate func(*JournalRow) error) error {
	var before, after JournalRow
	err := r.DB.Update(func(tx *bbolt.Tx) error {
		journal, err := journalBucket(tx, chatID, false)
		if err != nil {
			return err
		}
		raw := journal.Get([]byte(uuid))
		if raw == nil {
			return fmt.Errorf("journal row %q not found in chat %d; cannot update a row that does not exist. Re-read the journal and retry with a current UUID", uuid, chatID)
		}
		row, err := DecodeJournalRow(uuid, raw)
		if err != nil {
			return err
		}
		before = row
		if err := mutate(&row); err != nil {
			return err
		}
		after = row
		encoded, err := EncodeJournalRow(row)
		if err != nil {
			return err
		}
		if err := journal.Put([]byte(uuid), encoded); err != nil {
			return fmt.Errorf("storing updated journal row %q for chat %d failed: %s", uuid, chatID, err)
		}
		return nil
	})
	if err != nil {
		metrics.GraphMemoryJournalErrorsTotal.WithLabelValues("update").Inc()
		return err
	}
	// Transaction success is the durability boundary; mutate callbacks may roll back.
	if before.State != after.State {
		event := ""
		switch after.State {
		case JournalStateCompletedCleanup:
			event = "completed_cleanup"
		case JournalStateFailed:
			event = "failed"
		case JournalStateNeedsReconciliation:
			event = "needs_reconciliation"
		case JournalStatePending:
			if before.State == JournalStateInFlight && !after.NextAttemptAt.IsZero() && !after.NextAttemptAt.Equal(before.NextAttemptAt) {
				event = "retry_scheduled"
			}
		}
		if event != "" {
			metrics.GraphMemoryJournalEventsTotal.WithLabelValues(event).Inc()
			now := time.Now()
			if event != "retry_scheduled" && !after.CreatedAt.IsZero() && !after.CreatedAt.After(now) {
				metrics.GraphMemoryJobDurationSeconds.WithLabelValues("finalization", event).Observe(now.Sub(after.CreatedAt).Seconds())
			}
		}
	}
	return nil
}

// DeleteJournalRow removes one row by episode UUID. Deleting an absent key
// is success (idempotent local cleanup retry). It never removes the
// gmjournal bucket itself; removing the bucket is a destructive manual
// operation reserved for operators.
func (r *Repository) DeleteJournalRow(chatID int64, uuid string) error {
	var createdAt time.Time
	err := r.DB.Update(func(tx *bbolt.Tx) error {
		root := tx.Bucket(fmt.Appendf(nil, "%d", chatID))
		if root == nil {
			return nil
		}
		journal := root.Bucket([]byte(JournalBucketName))
		if journal == nil {
			return nil
		}
		raw := journal.Get([]byte(uuid))
		if raw == nil {
			return nil
		}
		if row, decodeErr := DecodeJournalRow(uuid, raw); decodeErr == nil {
			createdAt = row.CreatedAt
		}
		if err := journal.Delete([]byte(uuid)); err != nil {
			return fmt.Errorf("deleting journal row %q for chat %d failed: %s", uuid, chatID, err)
		}
		return nil
	})
	if err != nil {
		metrics.GraphMemoryJournalErrorsTotal.WithLabelValues("delete").Inc()
		return err
	}
	now := time.Now()
	if !createdAt.IsZero() && !createdAt.After(now) {
		metrics.GraphMemoryJournalResidenceSeconds.Observe(now.Sub(createdAt).Seconds())
	}
	return nil
}

// ForEachJournalRow streams every journal row in the database to visit,
// chat by chat: enumerate top-level bucket names, keep only canonical
// nonzero decimal int64 names (reserved application roots and any other
// non-chat name are skipped naturally), then read ONLY the nested
// gmjournal bucket of each. No chat marker is consulted or written.
//
// Contract:
//   - visit returning nil continues the scan; any non-nil error aborts and
//     is returned to the caller unchanged (the caller owns retry policy).
//   - raw is valid only inside the visit call (bbolt mmap reuse); callers
//     that retain it must copy. Rows arrive in UUID byte order, not
//     sequence order — sort by the decoded Sequence field if order matters.
//   - the whole scan runs in one DB.View: readers do not block writers,
//     but a long scan delays page reclamation; the startup scan is
//     one-shot by design.
//   - the scan never writes; corrupt rows are preserved by construction.
func (r *Repository) ForEachJournalRow(visit func(chatID int64, key string, raw []byte) error) error {
	return r.DB.View(func(tx *bbolt.Tx) error {
		c := tx.Cursor()
		for k, _ := c.First(); k != nil; k, _ = c.Next() {
			name := string(k)
			chatID, ok := ParseCanonicalChatID(name)
			if !ok || IsReservedApplicationRoot(name) {
				continue
			}
			root := tx.Bucket(k)
			if root == nil {
				continue
			}
			journal := root.Bucket([]byte(JournalBucketName))
			if journal == nil {
				// Chats without a journal bucket (or with gmjournal as a
				// plain value instead of a nested bucket) are normal.
				continue
			}
			if err := journal.ForEach(func(rowKey, rowVal []byte) error {
				if rowVal == nil {
					return nil // nested buckets inside gmjournal are not rows
				}
				return visit(chatID, string(rowKey), rowVal)
			}); err != nil {
				return err
			}
		}
		return nil
	})
}

// ForEachChatJournalRow streams every journal row of one chat: resolve the
// chat's root bucket by its exact decimal name, read only the nested
// gmjournal bucket, and hand each row's key and raw bytes to visit. A chat
// root or journal bucket that does not exist means the chat holds no
// journal rows, which is an empty scan rather than an error — callers use
// this on the dispatch path where absence is a definitive answer, not a
// setup failure. The scan runs in one DB.View; it never writes, and visit
// errors abort and propagate unchanged (the caller owns retry policy).
func (r *Repository) ForEachChatJournalRow(chatID int64, visit func(key string, raw []byte) error) error {
	return r.DB.View(func(tx *bbolt.Tx) error {
		root := tx.Bucket(fmt.Appendf(nil, "%d", chatID))
		if root == nil {
			return nil
		}
		journal := root.Bucket([]byte(JournalBucketName))
		if journal == nil {
			return nil
		}
		return journal.ForEach(func(rowKey, rowVal []byte) error {
			if rowVal == nil {
				return nil // nested buckets inside gmjournal are not rows
			}
			return visit(string(rowKey), rowVal)
		})
	})
}
