package bboltstor

import (
	"encoding/json"
	"fmt"
	"time"
)

// JournalBucketName is the nested bucket holding durable journal rows
// inside each chat bucket. Nested names may carry a prefix; top-level
// chat buckets never do.
const JournalBucketName = "gmjournal"

// JournalEntryVersion is the current wire version of a journal row.
// Exported so the startup classifier can double-check the version it
// decodes; decode already enforces the value.
const JournalEntryVersion = 1

// Journal state vocabulary. Transitions between states are owned by the
// journal state machine; the codec only stores and validates the string.
const (
	JournalStatePending             = "pending"
	JournalStateInFlight            = "in-flight"
	JournalStateCompletedCleanup    = "completed-cleanup"
	JournalStateFailed              = "failed"
	JournalStateNeedsReconciliation = "needs-reconciliation"
)

// JournalRow is one durable journal entry. Decode never invents values:
// missing required fields and unknown versions surface as typed errors.
type JournalRow struct {
	Version           int
	UUID              string
	Group             string
	Sequence          uint64
	Name              string
	Content           string
	SourceDescription string
	ReferenceTime     time.Time
	Actor             JournalActor
	State             string
	// MutationStarted is tri-state: nil means the field is absent from
	// the stored row, which is not equivalent to false.
	MutationStarted  *bool
	AttemptCount     int
	NextAttemptAt    time.Time
	LastErrorKind    string
	LastErrorMessage string
	CreatedAt        time.Time
	UpdatedAt        time.Time
}

// JournalActor records the executor of the journaled write.
type JournalActor struct {
	Kind string `json:"kind"`
	ID   string `json:"id"`
}

// UnknownJournalRowVersionError reports a stored row whose wire version is
// not understood by this build. The row must be preserved untouched and its
// chat blocked; it is never decoded as if it were the current version.
type UnknownJournalRowVersionError struct {
	Key     string
	Version int
}

func (e *UnknownJournalRowVersionError) Error() string {
	return fmt.Sprintf(
		"journal row %q has unknown schema version %d (supported: %d); preserve the row and reconcile chat state manually before upgrading or removing it",
		e.Key, e.Version, JournalEntryVersion)
}

// CorruptJournalRowError reports a row that cannot be decoded as a complete
// current-shape entry. Version and Sequence are best-effort partial reads:
// nil when even those fields are unreadable, so diagnostics can still name
// chat, key, and sequence-if-readable.
type CorruptJournalRowError struct {
	Key      string
	Version  *int
	Sequence *uint64
	Reason   string
}

func (e *CorruptJournalRowError) Error() string {
	return fmt.Sprintf(
		"journal row %q is corrupt: %s (version %s, sequence %s); preserve the row and reconcile chat state manually, never delete or overwrite it from this error",
		e.Key, e.Reason, describePartial(e.Version), describePartial(e.Sequence))
}

func describePartial[T any](v *T) string {
	if v == nil {
		return "unreadable"
	}
	return fmt.Sprintf("%v", *v)
}

func isKnownJournalState(state string) bool {
	switch state {
	case JournalStatePending,
		JournalStateInFlight,
		JournalStateCompletedCleanup,
		JournalStateFailed,
		JournalStateNeedsReconciliation:
		return true
	}
	return false
}

// journalActorWire mirrors JournalActor with pointer fields so a missing
// kind is distinguishable from an empty one.
type journalActorWire struct {
	Kind *string `json:"kind"`
	ID   *string `json:"id"`
}

// journalWire mirrors JournalRow with pointer fields so absence is
// distinguishable from zero values at decode time; time fields are stored
// as *string parsed with time.Parse(time.RFC3339Nano, ...) so malformed
// stamps fail loudly instead of silently zeroing.
type journalWire struct {
	Version           *int              `json:"version"`
	UUID              *string           `json:"uuid"`
	Group             *string           `json:"group"`
	Sequence          *uint64           `json:"sequence"`
	Name              *string           `json:"name"`
	Content           *string           `json:"content"`
	SourceDescription *string           `json:"source_description"`
	ReferenceTime     *string           `json:"reference_time"`
	Actor             *journalActorWire `json:"actor"`
	State             *string           `json:"state"`
	MutationStarted   *bool             `json:"mutation_started"`
	AttemptCount      *int              `json:"attempt_count"`
	NextAttemptAt     *string           `json:"next_attempt_at"`
	LastErrorKind     *string           `json:"last_error_kind"`
	LastErrorMessage  *string           `json:"last_error_message"`
	CreatedAt         *string           `json:"created_at"`
	UpdatedAt         *string           `json:"updated_at"`
}

// journalPartial is the best-effort re-read used to fill
// CorruptJournalRowError diagnostics for rows the full decode rejected.
type journalPartial struct {
	Version  *int    `json:"version"`
	Sequence *uint64 `json:"sequence"`
}

func formatJournalTime(t time.Time) *string {
	return new(t.UTC().Format(time.RFC3339Nano))
}

func parseJournalTime(field, raw string) (time.Time, error) {
	t, err := time.Parse(time.RFC3339Nano, raw)
	if err != nil {
		return time.Time{}, fmt.Errorf("field %q is not a valid RFC3339Nano timestamp: %s", field, err)
	}
	return t.UTC(), nil
}

// EncodeJournalRow serializes row at the current wire version. It refuses
// to produce a row that would decode as incomplete or marker-less: state
// must be a known constant, MutationStarted must be non-nil, and required
// fields nonempty/nonzero. Returns a self-contained error naming the field.
func EncodeJournalRow(row JournalRow) ([]byte, error) {
	switch {
	case row.Version != JournalEntryVersion:
		return nil, fmt.Errorf("journal row %q: field \"version\" must be %d (current wire version), got %d; encode at the current version only", row.UUID, JournalEntryVersion, row.Version)
	case row.UUID == "":
		return nil, fmt.Errorf("journal row encode: field \"uuid\" is required and empty; supply the episode UUID before writing")
	case !isCanonicalGroup(row.Group):
		return nil, fmt.Errorf("journal row %q: field \"group\" must be the canonical base-10 spelling of a nonzero int64 chat ID, got %q", row.UUID, row.Group)
	case row.Name == "":
		return nil, fmt.Errorf("journal row %q: field \"name\" is required and empty; supply the episode name before writing", row.UUID)
	case row.Content == "":
		return nil, fmt.Errorf("journal row %q: field \"content\" is required and empty; supply the episode text before writing", row.UUID)
	case row.Actor.Kind == "":
		return nil, fmt.Errorf("journal row %q: field \"actor.kind\" is required and empty; supply the actor kind before writing", row.UUID)
	case !isKnownJournalState(row.State):
		return nil, fmt.Errorf("journal row %q: field \"state\" must be one of the journal state constants, got %q", row.UUID, row.State)
	case row.MutationStarted == nil:
		return nil, fmt.Errorf("journal row %q: field \"mutation_started\" must be an explicit true or false; a nil marker would decode ambiguously", row.UUID)
	case row.AttemptCount < 0:
		return nil, fmt.Errorf("journal row %q: field \"attempt_count\" must be zero or greater, got %d", row.UUID, row.AttemptCount)
	case row.ReferenceTime.IsZero():
		return nil, fmt.Errorf("journal row %q: field \"reference_time\" is required and zero; supply the Submit timestamp before writing", row.UUID)
	case row.CreatedAt.IsZero():
		return nil, fmt.Errorf("journal row %q: field \"created_at\" is required and zero; supply the creation timestamp before writing", row.UUID)
	case row.UpdatedAt.IsZero():
		return nil, fmt.Errorf("journal row %q: field \"updated_at\" is required and zero; supply the update timestamp before writing", row.UUID)
	}

	data, err := json.Marshal(journalWire{
		Version:           new(row.Version),
		UUID:              new(row.UUID),
		Group:             new(row.Group),
		Sequence:          new(row.Sequence),
		Name:              new(row.Name),
		Content:           new(row.Content),
		SourceDescription: new(row.SourceDescription),
		ReferenceTime:     formatJournalTime(row.ReferenceTime),
		Actor:             &journalActorWire{Kind: new(row.Actor.Kind), ID: new(row.Actor.ID)},
		State:             new(row.State),
		MutationStarted:   new(*row.MutationStarted),
		AttemptCount:      new(row.AttemptCount),
		NextAttemptAt:     formatJournalTime(row.NextAttemptAt),
		LastErrorKind:     new(row.LastErrorKind),
		LastErrorMessage:  new(row.LastErrorMessage),
		CreatedAt:         formatJournalTime(row.CreatedAt),
		UpdatedAt:         formatJournalTime(row.UpdatedAt),
	})
	if err != nil {
		return nil, fmt.Errorf("journal row %q: JSON encoding failed: %s", row.UUID, err)
	}
	return data, nil
}

// DecodeJournalRow parses raw under bucket key key. Unknown versions return
// *UnknownJournalRowVersionError; structurally incomplete or invalid rows
// return *CorruptJournalRowError (with best-effort Version/Sequence);
// otherwise a fully populated JournalRow. It never mutates raw.
func DecodeJournalRow(key string, raw []byte) (JournalRow, error) {
	var wire journalWire
	unmarshalErr := json.Unmarshal(raw, &wire)

	// Best-effort diagnostics: fields decoded before the failure point
	// survive, so ignore the error and read whatever is there.
	var partial journalPartial
	_ = json.Unmarshal(raw, &partial)

	corrupt := func(reason string) (JournalRow, error) {
		return JournalRow{}, &CorruptJournalRowError{
			Key:      key,
			Version:  partial.Version,
			Sequence: partial.Sequence,
			Reason:   reason,
		}
	}

	// The version gate runs before any other validation so an unknown
	// version wins even when other fields are also broken.
	if wire.Version != nil && *wire.Version != JournalEntryVersion {
		return JournalRow{}, &UnknownJournalRowVersionError{Key: key, Version: *wire.Version}
	}
	if unmarshalErr != nil {
		return corrupt(fmt.Sprintf("invalid JSON: %s", unmarshalErr))
	}
	if wire.Version == nil {
		return corrupt("required field \"version\" is missing")
	}
	if wire.UUID == nil || *wire.UUID == "" {
		return corrupt("required field \"uuid\" is missing or empty")
	}
	if !isCanonicalGroup(deref(wire.Group)) {
		return corrupt(fmt.Sprintf("field \"group\" is missing or not the canonical base-10 spelling of a nonzero int64 chat ID: %q", deref(wire.Group)))
	}
	if wire.Sequence == nil {
		return corrupt("required field \"sequence\" is missing")
	}
	if wire.Name == nil || *wire.Name == "" {
		return corrupt("required field \"name\" is missing or empty")
	}
	if wire.Content == nil || *wire.Content == "" {
		return corrupt("required field \"content\" is missing or empty")
	}
	referenceTime, err := decodeJournalTime(wire.ReferenceTime, "reference_time")
	if err != nil {
		return corrupt(err.Error())
	}
	if referenceTime.IsZero() {
		return corrupt("required field \"reference_time\" is zero")
	}
	if wire.Actor == nil {
		return corrupt("required field \"actor\" is missing")
	}
	if wire.Actor.Kind == nil || *wire.Actor.Kind == "" {
		return corrupt("required field \"actor.kind\" is missing or empty")
	}
	if wire.State == nil {
		return corrupt("required field \"state\" is missing")
	}
	if !isKnownJournalState(*wire.State) {
		return corrupt(fmt.Sprintf("field \"state\" is not one of the journal state constants: %q", *wire.State))
	}
	if wire.AttemptCount == nil {
		return corrupt("required field \"attempt_count\" is missing")
	}
	if *wire.AttemptCount < 0 {
		return corrupt(fmt.Sprintf("field \"attempt_count\" must be zero or greater, got %d", *wire.AttemptCount))
	}
	nextAttemptAt, err := decodeJournalTime(wire.NextAttemptAt, "next_attempt_at")
	if err != nil {
		return corrupt(err.Error())
	}
	createdAt, err := decodeJournalTime(wire.CreatedAt, "created_at")
	if err != nil {
		return corrupt(err.Error())
	}
	if createdAt.IsZero() {
		return corrupt("required field \"created_at\" is zero")
	}
	updatedAt, err := decodeJournalTime(wire.UpdatedAt, "updated_at")
	if err != nil {
		return corrupt(err.Error())
	}
	if updatedAt.IsZero() {
		return corrupt("required field \"updated_at\" is zero")
	}

	return JournalRow{
		Version:           *wire.Version,
		UUID:              *wire.UUID,
		Group:             *wire.Group,
		Sequence:          *wire.Sequence,
		Name:              *wire.Name,
		Content:           *wire.Content,
		SourceDescription: deref(wire.SourceDescription),
		ReferenceTime:     referenceTime,
		Actor:             JournalActor{Kind: *wire.Actor.Kind, ID: deref(wire.Actor.ID)},
		State:             *wire.State,
		MutationStarted:   wire.MutationStarted,
		AttemptCount:      *wire.AttemptCount,
		NextAttemptAt:     nextAttemptAt,
		LastErrorKind:     deref(wire.LastErrorKind),
		LastErrorMessage:  deref(wire.LastErrorMessage),
		CreatedAt:         createdAt,
		UpdatedAt:         updatedAt,
	}, nil
}

// decodeJournalTime parses one required timestamp field: absent or
// malformed values are errors, while a zero value is left to the caller
// (next_attempt_at legally stores the zero time: no retry scheduled yet).
func decodeJournalTime(raw *string, field string) (time.Time, error) {
	if raw == nil {
		return time.Time{}, fmt.Errorf("required field %q is missing", field)
	}
	return parseJournalTime(field, *raw)
}

func deref(s *string) string {
	if s == nil {
		return ""
	}
	return *s
}
