package graphtools

import (
	"encoding/json"
	"fmt"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/memory"
)

// mustRaw decodes one JSON object through the package's own front door so
// the temporal tests exercise the same decode path as production.
func mustRaw(t *testing.T, input string) map[string]json.RawMessage {
	t.Helper()
	raw, reason := parseToolObject(input, testLimits().MaxRawArgsBytes)
	require.Empty(t, reason)
	return raw
}

// requireInstant pins the downstream contract: the instant is present,
// equal to want, in UTC, and microsecond-aligned.
func requireInstant(t *testing.T, got *time.Time, want time.Time) {
	t.Helper()
	require.NotNil(t, got)
	assert.True(t, got.Equal(want), "got %s, want %s", got.Format(time.RFC3339Nano), want.Format(time.RFC3339Nano))
	assert.Equal(t, time.UTC, got.Location())
	assert.Zero(t, got.Nanosecond()%int(time.Microsecond))
}

// assertTemporalRejection checks the pinned error shape: the parameter
// name, the accepted-grammar hint, and the quoted echo of the value.
func assertTemporalRejection(t *testing.T, reason, key, wantEcho string) {
	t.Helper()
	assert.NotEmpty(t, reason)
	assert.Contains(t, reason, key)
	assert.Contains(t, reason, "accepted forms")
	assert.Contains(t, reason, wantEcho)
}

func TestParseTemporalInstantGrammar(t *testing.T) {
	tests := []struct {
		name  string
		value string
		want  time.Time
	}{
		{
			name:  "uppercase Z",
			value: "2026-01-02T03:04:05Z",
			want:  time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC),
		},
		{
			name:  "lowercase z normalizes like Z",
			value: "2026-01-02T03:04:05z",
			want:  time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC),
		},
		{
			name:  "positive offset resolves to UTC",
			value: "2026-01-02T08:34:05+05:30",
			want:  time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC),
		},
		{
			name:  "negative offset resolves to UTC",
			value: "2026-01-02T11:04:05-08:00",
			want:  time.Date(2026, 1, 2, 19, 4, 5, 0, time.UTC),
		},
		{
			name:  "naive value is UTC",
			value: "2026-01-02T03:04:05",
			want:  time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC),
		},
		{
			name:  "single space may replace T",
			value: "2026-01-02 03:04:05",
			want:  time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC),
		},
		{
			name:  "date only is midnight UTC",
			value: "2026-01-02",
			want:  time.Date(2026, 1, 2, 0, 0, 0, 0, time.UTC),
		},
		{
			name:  "space separator with fraction and offset",
			value: "2026-01-02 04:04:05.25+01:00",
			want:  time.Date(2026, 1, 2, 3, 4, 5, 250000000, time.UTC),
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			raw := mustRaw(t, fmt.Sprintf(`{"valid_at_after":%q}`, tt.value))
			got, reason := parseTemporalInstant(raw, "valid_at_after")
			require.Empty(t, reason)
			requireInstant(t, got, tt.want)
		})
	}
}

func TestParseTemporalInstantPrecision(t *testing.T) {
	tests := []struct {
		name     string
		value    string
		want     time.Time
		rejected bool
	}{
		{
			name:  "one fraction digit",
			value: "2026-01-02T03:04:05.5",
			want:  time.Date(2026, 1, 2, 3, 4, 5, 500000000, time.UTC),
		},
		{
			name:  "six fraction digits preserved",
			value: "2026-01-02T03:04:05.123456",
			want:  time.Date(2026, 1, 2, 3, 4, 5, 123456000, time.UTC),
		},
		{
			name:  "seven digits truncated to six",
			value: "2026-01-02T03:04:05.1234567",
			want:  time.Date(2026, 1, 2, 3, 4, 5, 123456000, time.UTC),
		},
		{
			name:  "nine digits truncated to six",
			value: "2026-01-02T03:04:05.123456789",
			want:  time.Date(2026, 1, 2, 3, 4, 5, 123456000, time.UTC),
		},
		{
			name:  "truncation never rounds",
			value: "2026-01-02T03:04:05.9999999",
			want:  time.Date(2026, 1, 2, 3, 4, 5, 999999000, time.UTC),
		},
		{
			name:  "whole second has zero nanoseconds",
			value: "2026-01-02T03:04:05",
			want:  time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC),
		},
		{
			name:     "ten fraction digits are malformed",
			value:    "2026-01-02T03:04:05.1234567890",
			rejected: true,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			raw := mustRaw(t, fmt.Sprintf(`{"as_of":%q}`, tt.value))
			got, reason := parseTemporalInstant(raw, "as_of")
			if tt.rejected {
				assert.Nil(t, got)
				assertTemporalRejection(t, reason, "as_of", fmt.Sprintf("%q", tt.value))
				return
			}
			require.Empty(t, reason)
			requireInstant(t, got, tt.want)
		})
	}
}

func TestParseTemporalInstantDomain(t *testing.T) {
	accepts := []struct {
		name  string
		value string
		want  time.Time
	}{
		{
			name:  "last instant of year 9999",
			value: "9999-12-31T23:59:59Z",
			want:  time.Date(9999, 12, 31, 23, 59, 59, 0, time.UTC),
		},
		{
			name:  "day after the zero sentinel is a real instant",
			value: "0001-01-02T00:00:00Z",
			want:  time.Date(1, 1, 2, 0, 0, 0, 0, time.UTC),
		},
	}
	for _, tt := range accepts {
		t.Run(tt.name, func(t *testing.T) {
			raw := mustRaw(t, fmt.Sprintf(`{"as_of":%q}`, tt.value))
			got, reason := parseTemporalInstant(raw, "as_of")
			require.Empty(t, reason)
			requireInstant(t, got, tt.want)
		})
	}

	rejects := []struct {
		name   string
		value  string
		phrase string
	}{
		{"zero-time sentinel verbatim", "0001-01-01T00:00:00Z", "reserved zero time"},
		{"date-only first day of year 1 is the zero sentinel", "0001-01-01", "reserved zero time"},
		{"zero-time via offset", "0001-01-01T01:00:00+01:00", "reserved zero time"},
		{"sub-microsecond above zero truncates into the sentinel", "0001-01-01T00:00:00.0000009Z", "reserved zero time"},
		{"offset crosses below year 1", "0001-01-01T00:30:00+01:00", "outside years 0001-9999"},
		{"explicit year zero", "0000-12-31T23:59:59Z", "outside years 0001-9999"},
		{"offset crosses above year 9999", "9999-12-31T23:59:59-01:00", "outside years 0001-9999"},
		{"five-digit year is not grammatical", "10000-01-01T00:00:00Z", "accepted forms"},
		{"zero-via-offset shape without seconds fails the grammar first", "0001-01-01T01:00+01:00", "accepted forms"},
		{"year-zero shape without seconds fails the grammar first", "0001-01-01T00:30+01:00", "accepted forms"},
	}
	for _, tt := range rejects {
		t.Run(tt.name, func(t *testing.T) {
			raw := mustRaw(t, fmt.Sprintf(`{"as_of":%q}`, tt.value))
			got, reason := parseTemporalInstant(raw, "as_of")
			assert.Nil(t, got)
			assertTemporalRejection(t, reason, "as_of", fmt.Sprintf("%q", tt.value))
			assert.Contains(t, reason, tt.phrase)
		})
	}
}

func TestParseTemporalInstantMalformed(t *testing.T) {
	tests := []struct {
		name     string
		field    string // raw JSON of the value
		wantEcho string // quoted echo the rejection must carry
	}{
		{name: "empty string", field: `""`, wantEcho: `""`},
		{name: "garbage", field: `"garbage"`, wantEcho: `"garbage"`},
		{name: "february 30", field: `"2026-02-30T00:00:00Z"`, wantEcho: `"2026-02-30T00:00:00Z"`},
		{name: "hour 24", field: `"2026-01-02T24:00:00Z"`, wantEcho: `"2026-01-02T24:00:00Z"`},
		{name: "leap second 60", field: `"2026-01-02T03:04:60Z"`, wantEcho: `"2026-01-02T03:04:60Z"`},
		{name: "bare offset ±HH", field: `"2026-01-02T03:04:05+05"`, wantEcho: `"2026-01-02T03:04:05+05"`},
		{name: "compact offset ±HHMM", field: `"2026-01-02T03:04:05+0530"`, wantEcho: `"2026-01-02T03:04:05+0530"`},
		{name: "offset minutes out of range", field: `"2026-01-02T03:04:05+05:99"`, wantEcho: `"2026-01-02T03:04:05+05:99"`},
		{name: "named zone", field: `"2026-01-02T03:04:05 UTC"`, wantEcho: `"2026-01-02T03:04:05 UTC"`},
		{name: "leading space is never trimmed", field: `" 2026-01-02T03:04:05Z"`, wantEcho: `" 2026-01-02T03:04:05Z"`},
		{name: "json number", field: `123`, wantEcho: `"123"`},
		{name: "json boolean", field: `true`, wantEcho: `"true"`},
		{name: "json object", field: `{"a":1}`, wantEcho: `"{\"a\":1}"`},
		{name: "json array", field: `[]`, wantEcho: `"[]"`},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			raw := mustRaw(t, fmt.Sprintf(`{"as_of":%s}`, tt.field))
			got, reason := parseTemporalInstant(raw, "as_of")
			assert.Nil(t, got)
			assertTemporalRejection(t, reason, "as_of", tt.wantEcho)
		})
	}
}

func TestParseTemporalAbsentNull(t *testing.T) {
	keys := []string{
		"valid_at_after",
		"valid_at_before",
		"invalid_at_after",
		"invalid_at_before",
		"created_at_after",
		"created_at_before",
		"as_of",
		"before",
		"after",
		"reference_time",
	}
	for _, key := range keys {
		t.Run(key, func(t *testing.T) {
			absent := mustRaw(t, `{}`)
			got, reason := parseTemporalInstant(absent, key)
			assert.Nil(t, got)
			assert.Empty(t, reason)

			nullRaw := mustRaw(t, fmt.Sprintf(`{%q:null}`, key))
			got, reason = parseTemporalInstant(nullRaw, key)
			assert.Nil(t, got)
			assert.Empty(t, reason)

			// Divergence guard: the shared string decoder rejects the same
			// explicit null; temporal keys deliberately read it as absent.
			_, present, decReason := decodeStringArg(nullRaw, key, "the timestamp", 64, blankAllowed)
			assert.True(t, present)
			assert.NotEmpty(t, decReason)
		})
	}
}

func TestParseIncludeInvalidatedType(t *testing.T) {
	tests := []struct {
		name    string
		field   string // empty means the key is absent
		want    bool
		wantRej bool
		wantIn  string
	}{
		{name: "absent means false", field: ``, want: false},
		{name: "null means false", field: `null`, want: false},
		{name: "true", field: `true`, want: true},
		{name: "false", field: `false`, want: false},
		{name: "string true is rejected", field: `"true"`, wantRej: true, wantIn: "include_invalidated"},
		{name: "number is rejected", field: `1`, wantRej: true, wantIn: "JSON true or false"},
		{name: "array is rejected", field: `[]`, wantRej: true, wantIn: "include_invalidated"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			input := `{}`
			if tt.field != "" {
				input = fmt.Sprintf(`{"include_invalidated":%s}`, tt.field)
			}
			raw := mustRaw(t, input)
			got, reason := parseIncludeInvalidatedFlag(raw)
			if tt.wantRej {
				assert.False(t, got)
				assert.NotEmpty(t, reason)
				assert.Contains(t, reason, tt.wantIn)
				return
			}
			assert.Empty(t, reason)
			assert.Equal(t, tt.want, got)
		})
	}
}

func TestParseFactSearchTemporalBoundary(t *testing.T) {
	t.Run("all keys absent yield the zero group", func(t *testing.T) {
		group, reason := parseFactSearchTemporal(mustRaw(t, `{}`))
		require.Empty(t, reason)
		assert.Equal(t, memory.FactSearchTemporal{}, group)
	})

	t.Run("explicit null on every key yields the zero group", func(t *testing.T) {
		input := `{"valid_at_after":null,"valid_at_before":null,"invalid_at_after":null,"invalid_at_before":null,"created_at_after":null,"created_at_before":null,"as_of":null,"include_invalidated":null}`
		group, reason := parseFactSearchTemporal(mustRaw(t, input))
		require.Empty(t, reason)
		assert.Equal(t, memory.FactSearchTemporal{}, group)
	})

	t.Run("fills exactly the supplied fields", func(t *testing.T) {
		input := `{"valid_at_after":"2026-01-02T03:04:05Z","created_at_before":"2026-06-01","as_of":"2026-03-15T12:00:00+02:00","include_invalidated":true}`
		group, reason := parseFactSearchTemporal(mustRaw(t, input))
		require.Empty(t, reason)
		requireInstant(t, group.ValidAtAfter, time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC))
		requireInstant(t, group.CreatedAtBefore, time.Date(2026, 6, 1, 0, 0, 0, 0, time.UTC))
		requireInstant(t, group.AsOf, time.Date(2026, 3, 15, 10, 0, 0, 0, time.UTC))
		assert.Nil(t, group.ValidAtBefore)
		assert.Nil(t, group.InvalidAtAfter)
		assert.Nil(t, group.InvalidAtBefore)
		assert.Nil(t, group.CreatedAtAfter)
		assert.True(t, group.IncludeInvalidated)
	})

	t.Run("one malformed key rejects the whole group", func(t *testing.T) {
		input := `{"valid_at_after":"2026-01-02T03:04:05Z","invalid_at_before":"garbage"}`
		group, reason := parseFactSearchTemporal(mustRaw(t, input))
		assertTemporalRejection(t, reason, "invalid_at_before", `"garbage"`)
		assert.Equal(t, memory.FactSearchTemporal{}, group)
	})

	t.Run("non-boolean include_invalidated rejects the group", func(t *testing.T) {
		group, reason := parseFactSearchTemporal(mustRaw(t, `{"include_invalidated":"true"}`))
		assert.NotEmpty(t, reason)
		assert.Contains(t, reason, "include_invalidated")
		assert.Equal(t, memory.FactSearchTemporal{}, group)
	})

	t.Run("reversed validity pair passes the boundary stage", func(t *testing.T) {
		input := `{"valid_at_after":"2027-06-01T00:00:00Z","valid_at_before":"2026-06-01T00:00:00Z"}`
		group, reason := parseFactSearchTemporal(mustRaw(t, input))
		require.Empty(t, reason)
		requireInstant(t, group.ValidAtAfter, time.Date(2027, 6, 1, 0, 0, 0, 0, time.UTC))
		requireInstant(t, group.ValidAtBefore, time.Date(2026, 6, 1, 0, 0, 0, 0, time.UTC))
	})
}

func TestParseEpisodeWindowBoundary(t *testing.T) {
	t.Run("absent and null keys yield the zero window", func(t *testing.T) {
		window, reason := parseEpisodeWindow(mustRaw(t, `{}`))
		require.Empty(t, reason)
		assert.Equal(t, memory.EpisodeWindow{}, window)

		window, reason = parseEpisodeWindow(mustRaw(t, `{"before":null,"after":null}`))
		require.Empty(t, reason)
		assert.Equal(t, memory.EpisodeWindow{}, window)
	})

	t.Run("fills before and after", func(t *testing.T) {
		input := `{"before":"2026-05-01T00:00:00Z","after":"2026-01-02 03:04:05Z"}`
		window, reason := parseEpisodeWindow(mustRaw(t, input))
		require.Empty(t, reason)
		requireInstant(t, window.Before, time.Date(2026, 5, 1, 0, 0, 0, 0, time.UTC))
		requireInstant(t, window.After, time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC))
	})

	t.Run("one malformed key rejects the whole window", func(t *testing.T) {
		window, reason := parseEpisodeWindow(mustRaw(t, `{"before":"2026-05-01T00:00:00Z","after":"junk"}`))
		assertTemporalRejection(t, reason, "after", `"junk"`)
		assert.Equal(t, memory.EpisodeWindow{}, window)
	})

	t.Run("reversed window passes the boundary stage", func(t *testing.T) {
		input := `{"before":"2026-01-01T00:00:00Z","after":"2027-01-01T00:00:00Z"}`
		window, reason := parseEpisodeWindow(mustRaw(t, input))
		require.Empty(t, reason)
		requireInstant(t, window.Before, time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC))
		requireInstant(t, window.After, time.Date(2027, 1, 1, 0, 0, 0, 0, time.UTC))
	})
}
