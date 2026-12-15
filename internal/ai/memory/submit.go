package memory

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// SubmitOutcome is the durability verdict of one Submit call. Acceptance
// means the pending row is durably committed — never that processing,
// search visibility, or eventual delivery is promised.
type SubmitOutcome int

const (
	// SubmitAccepted: the journal transaction committed; the UUID and
	// sequence identify the durable pending row.
	SubmitAccepted SubmitOutcome = iota
	// SubmitNotAccepted: definitely not accepted; nothing was written and
	// a corrected resubmission (with a fresh UUID) is safe to attempt.
	SubmitNotAccepted
	// SubmitOutcomeUnknown: the commit result could not be established;
	// the write may or may not be durable. Never describe it as rejected
	// or as safe to resubmit — a new invocation uses a fresh UUID and can
	// duplicate logical memory.
	SubmitOutcomeUnknown
)

// SubmitRequest is one admission. The group is derived from ChatID inside
// the transaction; it is never accepted from the caller.
type SubmitRequest struct {
	ChatID            int64
	UUID              string
	Name              string
	Content           string
	SourceDescription string
	// ReferenceTime is the optional caller-supplied event/reference time,
	// boundary-validated and microsecond-aligned when it arrives from the
	// tool layer; nil means admission stamps its own clock as the row
	// reference. It never feeds the wall-clock lifecycle stamps.
	ReferenceTime *time.Time
	Actor         bboltstor.JournalActor
}

// SubmitResult carries the outcome; UUID is set for accepted and unknown.
// Sequence is set for accepted, and for unknown it carries the sequence the
// admission transaction allocated — durability, not the sequence, is what
// is unknown. Err is non-nil for the two failure outcomes and is always
// self-contained and actionable.
type SubmitResult struct {
	Outcome  SubmitOutcome
	UUID     string
	Sequence uint64
	Err      error
}

// AdmissionNotifier is signaled only after an admission transaction has
// been confirmed committed. A signaling failure never changes the
// outcome: the row is already durable and later scans rediscover it. The
// scheduler provides the real implementation.
type AdmissionNotifier interface {
	Admitted(chatID int64, uuid string, sequence uint64)
}

type noopNotifier struct{}

func (noopNotifier) Admitted(int64, string, uint64) {}

// Submitter is the admission half of the memory service: it owns the
// admission limits, stamps the Submit reference time, classifies the
// storage verdict into the three-valued outcome, and signals scheduling
// after confirmed commits only.
type Submitter struct {
	store    JournalStore
	limits   bboltstor.JournalAdmissionLimits
	notifier AdmissionNotifier
}

// validateSubmitterLimits rejects the limit sets that would silently
// refuse every admission: all three must be positive. It is separate
// from NewSubmitter so a caller can reject bad limits before it commits
// any durable side effect that the failed construction would strand.
func validateSubmitterLimits(limits bboltstor.JournalAdmissionLimits) error {
	if limits.PerChatLimit <= 0 {
		return fmt.Errorf("submitter limits are invalid: PerChatLimit must be positive, got %d; a zero limit would silently refuse every admission", limits.PerChatLimit)
	}
	if limits.GlobalLimit <= 0 {
		return fmt.Errorf("submitter limits are invalid: GlobalLimit must be positive, got %d; a zero limit would silently refuse every admission", limits.GlobalLimit)
	}
	if limits.MaxEntryBytes <= 0 {
		return fmt.Errorf("submitter limits are invalid: MaxEntryBytes must be positive, got %d; a zero limit would silently refuse every admission", limits.MaxEntryBytes)
	}
	return nil
}

// NewSubmitter validates the limits and normalizes a nil notifier to a
// no-op. Wiring maps the journal configuration keys into limits at
// construction time.
func NewSubmitter(store JournalStore, limits bboltstor.JournalAdmissionLimits, notifier AdmissionNotifier) (*Submitter, error) {
	if err := validateSubmitterLimits(limits); err != nil {
		return nil, err
	}
	if notifier == nil {
		notifier = noopNotifier{}
	}
	return &Submitter{store: store, limits: limits, notifier: notifier}, nil
}

// refuse logs and returns one definite not-accepted verdict. Nothing was
// written on every path that reaches here.
func (s *Submitter) refuse(req SubmitRequest, err error) SubmitResult {
	logging.GetLogger().
		WithString("component", "memory-journal").
		WithInt64("chat_id", req.ChatID).
		WithString("uuid", req.UUID).
		WithError(err).
		Warn("journal submit refused")
	return SubmitResult{Outcome: SubmitNotAccepted, Err: err}
}

// Submit durably admits one episode. Acceptance is returned only after
// the journal transaction commits; volatile queueing alone is never
// acceptance and no in-memory buffering precedes the transaction.
func (s *Submitter) Submit(ctx context.Context, req SubmitRequest) SubmitResult {
	if ctx == nil {
		ctx = context.TODO()
	}
	if err := ctx.Err(); err != nil {
		return s.refuse(req, fmt.Errorf(
			"submit for episode UUID %q was refused before writing: the caller context is already done (%s); nothing was attempted; retry from an active caller",
			req.UUID, err))
	}
	if req.ChatID == 0 {
		return s.refuse(req, fmt.Errorf(
			"submit for episode UUID %q was refused before writing: ChatID is zero; supply the Telegram chat ID of the target chat and try again",
			req.UUID))
	}
	if req.UUID == "" {
		return s.refuse(req, fmt.Errorf(
			"submit for chat %d was refused before writing: the episode UUID is empty; generate a fresh episode UUID and try again",
			req.ChatID))
	}
	if req.Name == "" {
		return s.refuse(req, fmt.Errorf(
			"submit for chat %d was refused before writing: episode UUID %q carries an empty name; supply the episode name and try again",
			req.ChatID, req.UUID))
	}
	if req.Content == "" {
		return s.refuse(req, fmt.Errorf(
			"submit for chat %d was refused before writing: episode UUID %q carries an empty content; supply the episode text and try again",
			req.ChatID, req.UUID))
	}
	if req.Actor.Kind == "" {
		return s.refuse(req, fmt.Errorf(
			"submit for chat %d was refused before writing: episode UUID %q carries an empty actor kind; supply the acting host record and try again",
			req.ChatID, req.UUID))
	}

	now := time.Now().UTC()
	seq, err := s.store.AdmitJournalRow(req.ChatID, bboltstor.JournalAdmission{
		UUID:              req.UUID,
		Name:              req.Name,
		Content:           req.Content,
		SourceDescription: req.SourceDescription,
		ReferenceTime:     req.ReferenceTime,
		Actor:             req.Actor,
	}, s.limits, now)
	if err == nil {
		logging.GetLogger().
			WithString("component", "memory-journal").
			WithInt64("chat_id", req.ChatID).
			WithString("uuid", req.UUID).
			WithAny("sequence", seq).
			Debug("journal admission accepted")
		s.notifier.Admitted(req.ChatID, req.UUID, seq)
		return SubmitResult{Outcome: SubmitAccepted, UUID: req.UUID, Sequence: seq}
	}

	if unknown, ok := errors.AsType[*bboltstor.JournalCommitOutcomeUnknownError](err); ok {
		metrics.GraphMemoryJournalErrorsTotal.WithLabelValues("admit").Inc()
		causeText := "commit failure without a reported cause"
		if unknown.Cause != nil {
			causeText = unknown.Cause.Error()
		}
		boundedCause := SanitizeErrorText(causeText)
		logging.GetLogger().
			WithString("component", "memory-journal").
			WithInt64("chat_id", req.ChatID).
			WithString("uuid", req.UUID).
			WithString("cause", boundedCause).
			Error("journal admission commit outcome could not be established")
		return SubmitResult{
			Outcome:  SubmitOutcomeUnknown,
			UUID:     req.UUID,
			Sequence: seq,
			Err: fmt.Errorf(
				"acceptance of episode %s for chat %d could not be established: the journal transaction commit failed (%s); the row may or may not be durable; a new invocation uses a fresh UUID and may create a duplicate memory; inspect the stored journal for this episode before invoking add_memory again",
				req.UUID, req.ChatID, boundedCause),
		}
	}

	if _, full := errors.AsType[*bboltstor.JournalQuotaFullError](err); full {
		metrics.GraphMemoryJournalEventsTotal.WithLabelValues("admission_throttled").Inc()
		return SubmitResult{Outcome: SubmitNotAccepted, Err: err}
	}
	_, blocked := errors.AsType[*bboltstor.JournalChatBlockedError](err)
	_, oversized := errors.AsType[*bboltstor.JournalEntryTooLargeError](err)
	_, duplicate := errors.AsType[*bboltstor.JournalDuplicateUUIDError](err)
	if !blocked && !oversized && !duplicate {
		metrics.GraphMemoryJournalErrorsTotal.WithLabelValues("admit").Inc()
	}
	return s.refuse(req, err)
}

// unknownCommitRereadTimeout bounds the durable reread that resolves an
// unknown admission commit outcome. The reread is a bounded per-chat
// scan; a store that hangs must not hold the caller indefinitely.
const unknownCommitRereadTimeout = 5 * time.Second

// reconcileUnknownCommit resolves a Submit whose admission commit outcome
// could not be established. Sequence of events, all before returning:
//
//  1. Block the chat immediately: no same-chat dispatch or mutation may
//     pass while durable truth is being established.
//  2. Reread the chat's durable rows under a service-owned context with a
//     short timeout. The caller's context is never used: a caller that
//     cancels mid-admission must not turn an adoptable row into a
//     retained block.
//  3. Row confirmed pending with the expected UUID and sequence: lift the
//     local block (conditionally — see unblockChatIfReconciled), THEN
//     signal scheduling so the row is adopted exactly once and ordered by
//     its durable sequence. The caller still receives the unknown
//     outcome: the commit protocol never confirmed acceptance.
//  4. Scan completed without the UUID: nothing was written. Return
//     definitely-not-accepted and lift the step-1 block.
//  5. Scan failed or the row is ambiguous (present but not pending, or a
//     sequence mismatch): retain the block; the next startup scan
//     reclassifies the durable truth.
//
// A lift refusal on the adoption path (a durable quarantine row appeared
// during the window) still notifies scheduling: the enqueue is
// UUID-deduplicated and the blocked chat keeps the row out of the ring,
// so the notify is safe and the row becomes dispatchable only after
// reconciliation clears the block.
func (svc *Service) reconcileUnknownCommit(req SubmitRequest, result SubmitResult) SubmitResult {
	log := logging.GetLogger().
		WithString("component", "memory-journal").
		WithInt64("chat_id", req.ChatID).
		WithString("uuid", req.UUID)

	// Step 1: the barrier goes in before any durable read.
	svc.sched.blockChat(req.ChatID)

	// Step 2: service-owned context, never the caller's. A canceled
	// reread context (service closing or the timeout elapsed) fails
	// safely into step 5 even when the scan itself returned.
	rereadCtx, cancel := context.WithTimeout(svc.life.OpContext(), unknownCommitRereadTimeout)
	defer cancel()

	var found *bboltstor.JournalRow
	rereadErr := svc.store.ForEachChatJournalRow(req.ChatID, func(key string, raw []byte) error {
		if raw == nil {
			return nil // nested buckets are not rows
		}
		if key != req.UUID {
			return nil
		}
		row, err := bboltstor.DecodeJournalRow(key, raw)
		if err != nil {
			// The UUID's row exists but cannot be decoded: something is
			// durable under this key and absence cannot be claimed.
			return err
		}
		rowCopy := row
		found = &rowCopy
		return nil
	})
	if rereadErr == nil {
		rereadErr = rereadCtx.Err()
	}

	switch {
	case rereadErr != nil:
		// Step 5: durable truth could not be established. The row stays
		// unresolved until the next startup scan reclassifies it.
		log.WithError(rereadErr).
			Warn("unknown admission commit retains its chat block: the durable reread could not establish what was written")
		return result
	case found == nil:
		// Step 4: the scan completed and never saw the UUID, so the
		// transaction wrote nothing.
		svc.sched.unblockChatIfReconciled(req.ChatID)
		log.Info("unknown admission commit resolved: the reread confirmed no row was written")
		return SubmitResult{
			Outcome: SubmitNotAccepted,
			UUID:    req.UUID,
			Err: fmt.Errorf(
				"admission of episode %s for chat %d was not accepted: the journal transaction failed and a reread of the stored journal confirmed no row was written; nothing is durable, so retrying with a fresh UUID cannot duplicate memory",
				req.UUID, req.ChatID),
		}
	case found.State == bboltstor.JournalStatePending && (result.Sequence == 0 || found.Sequence == result.Sequence):
		// Step 3: lift before the notify so the adopted row enters the
		// dispatch ring instead of stalling outside it.
		svc.sched.unblockChatIfReconciled(req.ChatID)
		svc.sched.Admitted(req.ChatID, req.UUID, found.Sequence)
		log.WithAny("sequence", found.Sequence).
			Info("unknown admission commit adopted its durable row; the caller still receives the unknown outcome")
		return result
	default:
		// Step 5: the row exists but is not provably the admitted one.
		// Never adopt a row that cannot be proven.
		log.WithString("state", found.State).
			WithAny("sequence", found.Sequence).
			Warn("unknown admission commit retains its chat block: the durable row is present but does not provably match the admission")
		return result
	}
}
