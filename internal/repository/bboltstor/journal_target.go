package bboltstor

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"time"

	"go.etcd.io/bbolt"
)

// JournalTargetBucketName is the top-level reserved bucket holding the
// durable binding of this journal namespace to its storage destination.
// It is an application root, never a chat bucket, so every chat scan
// skips it.
const JournalTargetBucketName = "gmjournal_target"

// JournalTargetEntryVersion is the current wire version of the binding
// record. A stored record with a different version is never interpreted;
// it surfaces a typed error and blocks journal work.
const JournalTargetEntryVersion = 1

// journalTargetKey is the single fixed key the binding record lives
// under. One namespace, one destination: several keys would allow two
// competing bindings to coexist.
const journalTargetKey = "binding"

// ErrJournalTargetNotBound reports that no binding record exists. It is
// distinct from a corrupt or unknown-version record: an absent binding
// may be created automatically on an empty or safely drained namespace,
// while an unreadable one never is.
var ErrJournalTargetNotBound = errors.New("journal storage target is not bound")

// JournalTargetRecord durably identifies the storage destination this
// journal's work is destined for: the provider, the credential-free
// canonical endpoint, the resolved database or graph namespace, and the
// versioned group-routing scheme. It carries no secrets and no timeouts,
// so a credential-only configuration change leaves it untouched. The
// fingerprint identifies the configured destination, not the historical
// contents of that destination: it cannot prove continuity after a
// same-endpoint replacement or restore.
type JournalTargetRecord struct {
	Version   int
	Provider  string
	Endpoint  string
	Database  string
	Routing   string
	CreatedAt time.Time
	UpdatedAt time.Time
}

// UnknownJournalTargetVersionError reports a stored binding record whose
// wire version this build does not understand. The record is preserved
// untouched and journal work stays blocked until an operator reconciles
// it.
type UnknownJournalTargetVersionError struct {
	Version int
}

func (e *UnknownJournalTargetVersionError) Error() string {
	return fmt.Sprintf(
		"the journal storage target binding has unknown schema version %d (supported: %d); the record is preserved untouched and journal work stays blocked until an operator reconciles it against a build that understands this version",
		e.Version, JournalTargetEntryVersion)
}

// CorruptJournalTargetError reports a binding record that cannot be
// decoded as a complete current-shape entry. Preserved untouched; never
// treated as absent.
type CorruptJournalTargetError struct {
	Reason string
}

func (e *CorruptJournalTargetError) Error() string {
	return fmt.Sprintf(
		"the journal storage target binding is corrupt: %s; the record is preserved untouched and never treated as an absent binding, so journal work stays blocked until an operator repairs or removes it deliberately",
		e.Reason)
}

// journalTargetWire mirrors the record with pointer fields so absence is
// distinguishable from zero values at decode time; timestamps are stored
// as *string parsed with time.RFC3339Nano so malformed stamps fail loudly
// instead of silently zeroing.
type journalTargetWire struct {
	Version   *int    `json:"version"`
	Provider  *string `json:"provider"`
	Endpoint  *string `json:"endpoint"`
	Database  *string `json:"database"`
	Routing   *string `json:"routing"`
	CreatedAt *string `json:"created_at"`
	UpdatedAt *string `json:"updated_at"`
}

// EncodeJournalTarget serializes the record at the current wire version.
// It refuses shapes that would decode ambiguously: a nonempty credential
// is impossible by field, but an endpoint carrying userinfo (an "@") is
// rejected here as defense in depth, as are empty identity fields and
// zero timestamps.
func EncodeJournalTarget(rec JournalTargetRecord) ([]byte, error) {
	switch {
	case rec.Version != JournalTargetEntryVersion:
		return nil, fmt.Errorf("journal target binding: field \"version\" must be %d (current wire version), got %d; encode at the current version only", JournalTargetEntryVersion, rec.Version)
	case rec.Provider == "":
		return nil, fmt.Errorf("journal target binding encode: field \"provider\" is required and empty; supply the resolved storage provider before writing")
	case rec.Endpoint == "":
		return nil, fmt.Errorf("journal target binding encode: field \"endpoint\" is required and empty; supply the credential-free canonical endpoint before writing")
	case strings.Contains(rec.Endpoint, "@"):
		return nil, fmt.Errorf("journal target binding encode: field \"endpoint\" carries an \"@\", which can only be endpoint userinfo; the binding records the destination, never credentials, so supply the endpoint without credentials")
	case rec.Database == "":
		return nil, fmt.Errorf("journal target binding encode: field \"database\" is required and empty; supply the resolved database or graph namespace before writing")
	case rec.Routing == "":
		return nil, fmt.Errorf("journal target binding encode: field \"routing\" is required and empty; supply the versioned group-routing scheme before writing")
	case rec.CreatedAt.IsZero():
		return nil, fmt.Errorf("journal target binding encode: field \"created_at\" is required and zero; supply the binding timestamp before writing")
	case rec.UpdatedAt.IsZero():
		return nil, fmt.Errorf("journal target binding encode: field \"updated_at\" is required and zero; supply the update timestamp before writing")
	}

	data, err := json.Marshal(journalTargetWire{
		Version:   new(rec.Version),
		Provider:  new(rec.Provider),
		Endpoint:  new(rec.Endpoint),
		Database:  new(rec.Database),
		Routing:   new(rec.Routing),
		CreatedAt: formatJournalTime(rec.CreatedAt),
		UpdatedAt: formatJournalTime(rec.UpdatedAt),
	})
	if err != nil {
		return nil, fmt.Errorf("journal target binding: JSON encoding failed: %s", err)
	}
	return data, nil
}

// DecodeJournalTarget parses a stored record. The version gate runs
// before any other validation so an unknown version wins even when other
// fields are also broken; structurally incomplete records surface the
// corrupt error; otherwise a fully populated record.
func DecodeJournalTarget(raw []byte) (JournalTargetRecord, error) {
	var wire journalTargetWire
	unmarshalErr := json.Unmarshal(raw, &wire)

	corrupt := func(reason string) (JournalTargetRecord, error) {
		return JournalTargetRecord{}, &CorruptJournalTargetError{Reason: reason}
	}

	if wire.Version != nil && *wire.Version != JournalTargetEntryVersion {
		return JournalTargetRecord{}, &UnknownJournalTargetVersionError{Version: *wire.Version}
	}
	if unmarshalErr != nil {
		return corrupt(fmt.Sprintf("invalid JSON: %s", unmarshalErr))
	}
	if wire.Version == nil {
		return corrupt("required field \"version\" is missing")
	}
	if wire.Provider == nil || *wire.Provider == "" {
		return corrupt("required field \"provider\" is missing or empty")
	}
	if wire.Endpoint == nil || *wire.Endpoint == "" {
		return corrupt("required field \"endpoint\" is missing or empty")
	}
	if strings.Contains(*wire.Endpoint, "@") {
		return corrupt("field \"endpoint\" carries an \"@\", which can only be endpoint userinfo; a binding never stores credentials")
	}
	if wire.Database == nil || *wire.Database == "" {
		return corrupt("required field \"database\" is missing or empty")
	}
	if wire.Routing == nil || *wire.Routing == "" {
		return corrupt("required field \"routing\" is missing or empty")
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

	return JournalTargetRecord{
		Version:   *wire.Version,
		Provider:  *wire.Provider,
		Endpoint:  *wire.Endpoint,
		Database:  *wire.Database,
		Routing:   *wire.Routing,
		CreatedAt: createdAt,
		UpdatedAt: updatedAt,
	}, nil
}

// GetJournalTarget reads the binding record. An absent bucket or key is
// ErrJournalTargetNotBound (matched with errors.Is) wrapped with the
// bucket and key that were looked for; undecodable records surface their
// typed errors and are never treated as absent.
func (r *Repository) GetJournalTarget() (JournalTargetRecord, error) {
	var rec JournalTargetRecord
	err := r.DB.View(func(tx *bbolt.Tx) error {
		bucket := tx.Bucket([]byte(JournalTargetBucketName))
		if bucket == nil {
			return journalTargetNotBound("the bucket does not exist")
		}
		raw := bucket.Get([]byte(journalTargetKey))
		if raw == nil {
			return journalTargetNotBound("the bucket holds no record under the binding key")
		}
		var decodeErr error
		rec, decodeErr = DecodeJournalTarget(raw)
		return decodeErr
	})
	if err != nil {
		return JournalTargetRecord{}, err
	}
	return rec, nil
}

// journalTargetNotBound builds the not-bound error for one lookup
// outcome: it names the bucket and key searched and wraps the sentinel so
// errors.Is still identifies the absence, while the text stays
// self-contained for an operator reading it without the source.
func journalTargetNotBound(outcome string) error {
	return fmt.Errorf(
		"journal storage target is not bound: looked for the binding record in bucket %q under key %q and %s; a journal namespace without a binding is bound automatically on the next start only when it holds no unresolved rows: %w",
		JournalTargetBucketName, journalTargetKey, outcome, ErrJournalTargetNotBound)
}

// PutJournalTarget stores the binding record under the single fixed key,
// creating the bucket if absent. It is policy-blind: the decision to
// write a binding belongs to the memory service, which only ever writes
// one on an empty or safely drained namespace, so this method overwrites
// whatever is stored without consulting it.
func (r *Repository) PutJournalTarget(rec JournalTargetRecord) error {
	encoded, err := EncodeJournalTarget(rec)
	if err != nil {
		return err
	}
	return r.DB.Update(func(tx *bbolt.Tx) error {
		bucket, err := tx.CreateBucketIfNotExists([]byte(JournalTargetBucketName))
		if err != nil {
			return fmt.Errorf(
				"storing the journal storage target binding failed: could not create bucket %q: %s; verify the database is writable and retry",
				JournalTargetBucketName, err)
		}
		if err := bucket.Put([]byte(journalTargetKey), encoded); err != nil {
			return fmt.Errorf(
				"storing the journal storage target binding failed: could not write key %q in bucket %q: %s; verify the database is writable and retry",
				journalTargetKey, JournalTargetBucketName, err)
		}
		return nil
	})
}
