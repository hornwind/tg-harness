package bboltstor

import (
	"encoding/json"
	"errors"
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func testRow(uuid string) JournalRow {
	return JournalRow{
		Version:           JournalEntryVersion,
		UUID:              uuid,
		Group:             "123",
		Sequence:          7,
		Name:              "episode name",
		Content:           "episode content",
		SourceDescription: "source description",
		ReferenceTime:     time.Date(2026, 1, 2, 3, 4, 5, 500000000, time.UTC),
		Actor:             JournalActor{Kind: "character", ID: "123"},
		State:             JournalStatePending,
		MutationStarted:   new(false),
		AttemptCount:      0,
		NextAttemptAt:     time.Time{},
		LastErrorKind:     "",
		LastErrorMessage:  "",
		CreatedAt:         time.Date(2026, 1, 2, 3, 4, 5, 500000000, time.UTC),
		UpdatedAt:         time.Date(2026, 1, 2, 3, 4, 5, 500000000, time.UTC),
	}
}

func assertRowsEqual(t *testing.T, want, got JournalRow) {
	t.Helper()
	assert.Equal(t, want.Version, got.Version)
	assert.Equal(t, want.UUID, got.UUID)
	assert.Equal(t, want.Group, got.Group)
	assert.Equal(t, want.Sequence, got.Sequence)
	assert.Equal(t, want.Name, got.Name)
	assert.Equal(t, want.Content, got.Content)
	assert.Equal(t, want.SourceDescription, got.SourceDescription)
	assert.True(t, want.ReferenceTime.Equal(got.ReferenceTime), "reference_time: want %s, got %s", want.ReferenceTime, got.ReferenceTime)
	assert.Equal(t, want.Actor, got.Actor)
	assert.Equal(t, want.State, got.State)
	if want.MutationStarted == nil {
		assert.Nil(t, got.MutationStarted, "mutation_started must stay nil")
	} else {
		require.NotNil(t, got.MutationStarted, "mutation_started must not be nil")
		assert.Equal(t, *want.MutationStarted, *got.MutationStarted)
	}
	assert.Equal(t, want.AttemptCount, got.AttemptCount)
	assert.True(t, want.NextAttemptAt.Equal(got.NextAttemptAt), "next_attempt_at: want %s, got %s", want.NextAttemptAt, got.NextAttemptAt)
	assert.Equal(t, want.LastErrorKind, got.LastErrorKind)
	assert.Equal(t, want.LastErrorMessage, got.LastErrorMessage)
	assert.True(t, want.CreatedAt.Equal(got.CreatedAt), "created_at: want %s, got %s", want.CreatedAt, got.CreatedAt)
	assert.True(t, want.UpdatedAt.Equal(got.UpdatedAt), "updated_at: want %s, got %s", want.UpdatedAt, got.UpdatedAt)
}

func TestJournalRowRoundTrip(t *testing.T) {
	t.Run("marker false", func(t *testing.T) {
		row := testRow("ep-1")
		encoded, err := EncodeJournalRow(row)
		require.NoError(t, err)
		assert.Contains(t, string(encoded), `"mutation_started":false`)
		assert.Contains(t, string(encoded), `"version":1`)

		got, err := DecodeJournalRow("ep-1", encoded)
		require.NoError(t, err)
		assertRowsEqual(t, row, got)
		assert.True(t, got.ReferenceTime.Location() == time.UTC)
	})

	t.Run("marker true with retry fields", func(t *testing.T) {
		row := testRow("ep-2")
		row.State = JournalStateInFlight
		row.MutationStarted = new(true)
		row.AttemptCount = 3
		row.NextAttemptAt = time.Date(2026, 2, 3, 4, 5, 6, 0, time.UTC)
		row.LastErrorKind = "Transport"
		row.LastErrorMessage = "connection refused"
		encoded, err := EncodeJournalRow(row)
		require.NoError(t, err)
		assert.Contains(t, string(encoded), `"mutation_started":true`)

		got, err := DecodeJournalRow("ep-2", encoded)
		require.NoError(t, err)
		assertRowsEqual(t, row, got)
	})

	t.Run("zero next_attempt_at survives as present zero value", func(t *testing.T) {
		row := testRow("ep-3")
		encoded, err := EncodeJournalRow(row)
		require.NoError(t, err)
		assert.Contains(t, string(encoded), `"next_attempt_at":"0001-01-01T00:00:00Z"`)

		got, err := DecodeJournalRow("ep-3", encoded)
		require.NoError(t, err)
		assert.True(t, got.NextAttemptAt.IsZero())
	})

	t.Run("negative group id keeps its sign", func(t *testing.T) {
		row := testRow("ep-4")
		row.Group = "-1001234567890"
		row.Actor = JournalActor{Kind: "character", ID: "-1001234567890"}
		encoded, err := EncodeJournalRow(row)
		require.NoError(t, err)
		assert.Contains(t, string(encoded), `"group":"-1001234567890"`)

		got, err := DecodeJournalRow("ep-4", encoded)
		require.NoError(t, err)
		assert.Equal(t, "-1001234567890", got.Group)
	})
}

func validWireMap() map[string]any {
	return map[string]any{
		"version":            1,
		"uuid":               "ep-1",
		"group":              "123",
		"sequence":           7,
		"name":               "episode name",
		"content":            "episode content",
		"source_description": "source description",
		"reference_time":     "2026-01-02T03:04:05.5Z",
		"actor":              map[string]any{"kind": "character", "id": "123"},
		"state":              "pending",
		"mutation_started":   false,
		"attempt_count":      0,
		"next_attempt_at":    "0001-01-01T00:00:00Z",
		"last_error_kind":    "",
		"last_error_message": "",
		"created_at":         "2026-01-02T03:04:05.5Z",
		"updated_at":         "2026-01-02T03:04:05.5Z",
	}
}

func marshalWire(t *testing.T, m map[string]any) []byte {
	t.Helper()
	data, err := json.Marshal(m)
	require.NoError(t, err)
	return data
}

func TestJournalRowDecodeCorruption(t *testing.T) {
	deleteField := func(m map[string]any, field string) {
		delete(m, field)
	}
	setField := func(m map[string]any, field string, value any) {
		m[field] = value
	}

	tests := []struct {
		name   string
		field  string
		raw    func(t *testing.T) []byte
		verify func(t *testing.T, err error)
	}{
		{name: "missing version", field: "version", raw: func(t *testing.T) []byte {
			m := validWireMap()
			deleteField(m, "version")
			return marshalWire(t, m)
		}},
		{name: "missing uuid", field: "uuid", raw: func(t *testing.T) []byte {
			m := validWireMap()
			deleteField(m, "uuid")
			return marshalWire(t, m)
		}},
		{name: "empty uuid", field: "uuid", raw: func(t *testing.T) []byte {
			m := validWireMap()
			setField(m, "uuid", "")
			return marshalWire(t, m)
		}},
		{name: "missing group", field: "group", raw: func(t *testing.T) []byte {
			m := validWireMap()
			deleteField(m, "group")
			return marshalWire(t, m)
		}},
		{name: "noncanonical group 007", field: "group", raw: func(t *testing.T) []byte {
			m := validWireMap()
			setField(m, "group", "007")
			return marshalWire(t, m)
		}},
		{name: "prefixed group", field: "group", raw: func(t *testing.T) []byte {
			m := validWireMap()
			setField(m, "group", "chat_1")
			return marshalWire(t, m)
		}},
		{name: "missing sequence", field: "sequence", raw: func(t *testing.T) []byte {
			m := validWireMap()
			deleteField(m, "sequence")
			return marshalWire(t, m)
		}},
		{name: "missing name", field: "name", raw: func(t *testing.T) []byte {
			m := validWireMap()
			deleteField(m, "name")
			return marshalWire(t, m)
		}},
		{name: "empty name", field: "name", raw: func(t *testing.T) []byte {
			m := validWireMap()
			setField(m, "name", "")
			return marshalWire(t, m)
		}},
		{name: "missing content", field: "content", raw: func(t *testing.T) []byte {
			m := validWireMap()
			deleteField(m, "content")
			return marshalWire(t, m)
		}},
		{name: "empty content", field: "content", raw: func(t *testing.T) []byte {
			m := validWireMap()
			setField(m, "content", "")
			return marshalWire(t, m)
		}},
		{name: "missing reference_time", field: "reference_time", raw: func(t *testing.T) []byte {
			m := validWireMap()
			deleteField(m, "reference_time")
			return marshalWire(t, m)
		}},
		{name: "zero reference_time", field: "reference_time", raw: func(t *testing.T) []byte {
			m := validWireMap()
			setField(m, "reference_time", "0001-01-01T00:00:00Z")
			return marshalWire(t, m)
		}},
		{name: "malformed reference_time", field: "reference_time", raw: func(t *testing.T) []byte {
			m := validWireMap()
			setField(m, "reference_time", "not-a-timestamp")
			return marshalWire(t, m)
		}},
		{name: "missing actor", field: "actor", raw: func(t *testing.T) []byte {
			m := validWireMap()
			deleteField(m, "actor")
			return marshalWire(t, m)
		}},
		{name: "actor without kind", field: "actor.kind", raw: func(t *testing.T) []byte {
			m := validWireMap()
			setField(m, "actor", map[string]any{"id": "123"})
			return marshalWire(t, m)
		}},
		{name: "missing state", field: "state", raw: func(t *testing.T) []byte {
			m := validWireMap()
			deleteField(m, "state")
			return marshalWire(t, m)
		}},
		{name: "unknown state", field: "state", raw: func(t *testing.T) []byte {
			m := validWireMap()
			setField(m, "state", "bogus")
			return marshalWire(t, m)
		}},
		{name: "missing attempt_count", field: "attempt_count", raw: func(t *testing.T) []byte {
			m := validWireMap()
			deleteField(m, "attempt_count")
			return marshalWire(t, m)
		}},
		{name: "negative attempt_count", field: "attempt_count", raw: func(t *testing.T) []byte {
			m := validWireMap()
			setField(m, "attempt_count", -1)
			return marshalWire(t, m)
		}},
		{name: "missing next_attempt_at", field: "next_attempt_at", raw: func(t *testing.T) []byte {
			m := validWireMap()
			deleteField(m, "next_attempt_at")
			return marshalWire(t, m)
		}},
		{name: "malformed next_attempt_at", field: "next_attempt_at", raw: func(t *testing.T) []byte {
			m := validWireMap()
			setField(m, "next_attempt_at", "tomorrow")
			return marshalWire(t, m)
		}},
		{name: "missing created_at", field: "created_at", raw: func(t *testing.T) []byte {
			m := validWireMap()
			deleteField(m, "created_at")
			return marshalWire(t, m)
		}},
		{name: "zero created_at", field: "created_at", raw: func(t *testing.T) []byte {
			m := validWireMap()
			setField(m, "created_at", "0001-01-01T00:00:00Z")
			return marshalWire(t, m)
		}},
		{name: "missing updated_at", field: "updated_at", raw: func(t *testing.T) []byte {
			m := validWireMap()
			deleteField(m, "updated_at")
			return marshalWire(t, m)
		}},
		{name: "malformed updated_at", field: "updated_at", raw: func(t *testing.T) []byte {
			m := validWireMap()
			setField(m, "updated_at", "31.12.2026")
			return marshalWire(t, m)
		}},
		{name: "truncated json", field: "JSON", raw: func(t *testing.T) []byte {
			return []byte(`{"version":1,"uuid":"ep-1"`)
		}},
		{name: "empty input", field: "JSON", raw: func(t *testing.T) []byte {
			return []byte{}
		}},
		{name: "non-object json", field: "JSON", raw: func(t *testing.T) []byte {
			return []byte(`[1,2,3]`)
		}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			raw := tt.raw(t)
			row, err := DecodeJournalRow("ep-1", raw)
			require.Error(t, err)
			assert.Equal(t, JournalRow{}, row)

			corruptErr, ok := errors.AsType[*CorruptJournalRowError](err)
			require.True(t, ok, "expected *CorruptJournalRowError, got %T", err)
			assert.Equal(t, "ep-1", corruptErr.Key)
			assert.Contains(t, corruptErr.Reason, tt.field)
			assert.Contains(t, corruptErr.Error(), "preserve the row")
		})
	}

	t.Run("corrupt row keeps readable version and sequence", func(t *testing.T) {
		m := validWireMap()
		deleteField(m, "name")
		raw := marshalWire(t, m)

		_, err := DecodeJournalRow("ep-1", raw)
		corruptErr, ok := errors.AsType[*CorruptJournalRowError](err)
		require.True(t, ok)
		require.NotNil(t, corruptErr.Version)
		assert.Equal(t, 1, *corruptErr.Version)
		require.NotNil(t, corruptErr.Sequence)
		assert.Equal(t, uint64(7), *corruptErr.Sequence)
	})

	t.Run("garbage json leaves version and sequence nil", func(t *testing.T) {
		_, err := DecodeJournalRow("ep-1", []byte(`{"uuid":`))
		corruptErr, ok := errors.AsType[*CorruptJournalRowError](err)
		require.True(t, ok)
		assert.Nil(t, corruptErr.Version)
		assert.Nil(t, corruptErr.Sequence)
	})

	t.Run("absent mutation_started decodes to nil marker", func(t *testing.T) {
		m := validWireMap()
		deleteField(m, "mutation_started")
		row, err := DecodeJournalRow("ep-1", marshalWire(t, m))
		require.NoError(t, err)
		assert.Nil(t, row.MutationStarted)
		assert.Equal(t, "ep-1", row.UUID)
	})

	t.Run("explicit false stays false, not nil", func(t *testing.T) {
		m := validWireMap()
		setField(m, "mutation_started", false)
		row, err := DecodeJournalRow("ep-1", marshalWire(t, m))
		require.NoError(t, err)
		require.NotNil(t, row.MutationStarted)
		assert.False(t, *row.MutationStarted)
	})

	t.Run("absent optional fields decode to empty without error", func(t *testing.T) {
		m := validWireMap()
		deleteField(m, "source_description")
		deleteField(m, "last_error_kind")
		deleteField(m, "last_error_message")
		row, err := DecodeJournalRow("ep-1", marshalWire(t, m))
		require.NoError(t, err)
		assert.Equal(t, "", row.SourceDescription)
		assert.Equal(t, "", row.LastErrorKind)
		assert.Equal(t, "", row.LastErrorMessage)
	})

	t.Run("unknown version wins over other broken fields", func(t *testing.T) {
		m := validWireMap()
		setField(m, "version", 7)
		deleteField(m, "state")
		setField(m, "reference_time", "garbage")

		_, err := DecodeJournalRow("ep-1", marshalWire(t, m))
		versionErr, ok := errors.AsType[*UnknownJournalRowVersionError](err)
		require.True(t, ok, "expected *UnknownJournalRowVersionError, got %T", err)
		assert.Equal(t, 7, versionErr.Version)
		assert.Equal(t, "ep-1", versionErr.Key)
	})

	t.Run("decode never mutates raw bytes", func(t *testing.T) {
		raw := marshalWire(t, validWireMap())
		before := string(raw)
		_, err := DecodeJournalRow("ep-1", raw)
		require.NoError(t, err)
		assert.Equal(t, before, string(raw))
	})
}

func TestJournalRowEncodeValidation(t *testing.T) {
	tests := []struct {
		name  string
		field string
		mutat func(row *JournalRow)
	}{
		{name: "wrong version", field: "version", mutat: func(row *JournalRow) { row.Version = 2 }},
		{name: "zero version", field: "version", mutat: func(row *JournalRow) { row.Version = 0 }},
		{name: "empty uuid", field: "uuid", mutat: func(row *JournalRow) { row.UUID = "" }},
		{name: "noncanonical group", field: "group", mutat: func(row *JournalRow) { row.Group = "007" }},
		{name: "prefixed group", field: "group", mutat: func(row *JournalRow) { row.Group = "chat_1" }},
		{name: "empty name", field: "name", mutat: func(row *JournalRow) { row.Name = "" }},
		{name: "empty content", field: "content", mutat: func(row *JournalRow) { row.Content = "" }},
		{name: "empty actor kind", field: "actor.kind", mutat: func(row *JournalRow) { row.Actor.Kind = "" }},
		{name: "unknown state", field: "state", mutat: func(row *JournalRow) { row.State = "bogus" }},
		{name: "nil marker", field: "mutation_started", mutat: func(row *JournalRow) { row.MutationStarted = nil }},
		{name: "negative attempt count", field: "attempt_count", mutat: func(row *JournalRow) { row.AttemptCount = -1 }},
		{name: "zero reference time", field: "reference_time", mutat: func(row *JournalRow) { row.ReferenceTime = time.Time{} }},
		{name: "zero created at", field: "created_at", mutat: func(row *JournalRow) { row.CreatedAt = time.Time{} }},
		{name: "zero updated at", field: "updated_at", mutat: func(row *JournalRow) { row.UpdatedAt = time.Time{} }},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			row := testRow("ep-1")
			tt.mutat(&row)

			encoded, err := EncodeJournalRow(row)
			require.Error(t, err)
			assert.Nil(t, encoded)
			assert.Contains(t, err.Error(), tt.field)
			assert.NotContains(t, err.Error(), "episode content")
		})
	}

	t.Run("zero next_attempt_at is legal", func(t *testing.T) {
		row := testRow("ep-1")
		row.NextAttemptAt = time.Time{}
		_, err := EncodeJournalRow(row)
		assert.NoError(t, err)
	})

	t.Run("all five states encode", func(t *testing.T) {
		for _, state := range []string{
			JournalStatePending,
			JournalStateInFlight,
			JournalStateCompletedCleanup,
			JournalStateFailed,
			JournalStateNeedsReconciliation,
		} {
			row := testRow(fmt.Sprintf("ep-%s", state))
			row.State = state
			_, err := EncodeJournalRow(row)
			assert.NoError(t, err, "state %s must encode", state)
		}
	})
}

func TestParseCanonicalChatID(t *testing.T) {
	tests := []struct {
		name string
		in   string
		want int64
		ok   bool
	}{
		{name: "positive", in: "123", want: 123, ok: true},
		{name: "negative group", in: "-1001234567890", want: -1001234567890, ok: true},
		{name: "int64 min edge", in: "-9223372036854775808", want: -9223372036854775808, ok: true},
		{name: "int64 max edge", in: "9223372036854775807", want: 9223372036854775807, ok: true},
		{name: "zero", in: "0", ok: false},
		{name: "negative zero", in: "-0", ok: false},
		{name: "leading zeros", in: "007", ok: false},
		{name: "plus sign", in: "+5", ok: false},
		{name: "leading space", in: " 5", ok: false},
		{name: "trailing space", in: "5 ", ok: false},
		{name: "letters", in: "abc", ok: false},
		{name: "reserved root", in: "tool_summaries", ok: false},
		{name: "twenty digit overflow", in: "99999999999999999999", ok: false},
		{name: "empty", in: "", ok: false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := ParseCanonicalChatID(tt.in)
			assert.Equal(t, tt.ok, ok)
			if tt.ok {
				assert.Equal(t, tt.want, got)
			}
		})
	}
}
