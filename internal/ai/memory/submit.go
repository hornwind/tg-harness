package memory

import (
	"context"
	"errors"
	"fmt"
	"time"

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
	Actor             bboltstor.JournalActor
}

// SubmitResult carries the outcome; UUID is set for accepted and unknown,
// Sequence only for accepted. Err is non-nil for the two failure outcomes
// and is always self-contained and actionable.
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

// NewSubmitter validates the limits (all three must be positive; a zero
// limit would silently reject every admission) and normalizes a nil
// notifier to a no-op. Wiring maps the journal configuration keys into
// limits at construction time.
func NewSubmitter(store JournalStore, limits bboltstor.JournalAdmissionLimits, notifier AdmissionNotifier) (*Submitter, error) {
	if limits.PerChatLimit <= 0 {
		return nil, fmt.Errorf("submitter limits are invalid: PerChatLimit must be positive, got %d; a zero limit would silently refuse every admission", limits.PerChatLimit)
	}
	if limits.GlobalLimit <= 0 {
		return nil, fmt.Errorf("submitter limits are invalid: GlobalLimit must be positive, got %d; a zero limit would silently refuse every admission", limits.GlobalLimit)
	}
	if limits.MaxEntryBytes <= 0 {
		return nil, fmt.Errorf("submitter limits are invalid: MaxEntryBytes must be positive, got %d; a zero limit would silently refuse every admission", limits.MaxEntryBytes)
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
			Outcome: SubmitOutcomeUnknown,
			UUID:    req.UUID,
			Err: fmt.Errorf(
				"acceptance of episode %s for chat %d could not be established: the journal transaction commit failed (%s); the row may or may not be durable; a new invocation uses a fresh UUID and may create a duplicate memory; inspect the stored journal for this episode before invoking add_memory again",
				req.UUID, req.ChatID, boundedCause),
		}
	}

	return s.refuse(req, err)
}
