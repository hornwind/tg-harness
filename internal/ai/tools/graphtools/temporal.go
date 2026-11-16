package graphtools

import (
	"encoding/json"
	"fmt"
	"regexp"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/memory"
)

// temporalGrammarHint is the accepted-grammar sentence every malformed
// temporal rejection carries, so the grammar is described in one place.
const temporalGrammarHint = "accepted forms are YYYY-MM-DD (midnight UTC) or YYYY-MM-DDTHH:MM:SS[.1-9 digits][Z|z|±HH:MM] (a single space may replace T; no offset means UTC; years 0001-9999)"

// temporalInstantRe pins the whole accepted shape before time.Parse runs.
// The anchored pattern is load-bearing: Go's parse layouts silently accept
// fractions longer than nine digits and bare ±HH or ±HHMM offsets, so
// those forms are rejected here by shape instead of by layout semantics.
// Submatch 1 is the date/time separator, submatch 2 the zone. Values are
// matched exactly as they arrive — never trimmed or pre-normalized.
var temporalInstantRe = regexp.MustCompile(
	`^\d{4}-\d{2}-\d{2}(?:([T ])\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?(Z|z|[+-]\d{2}:\d{2})?)?$`)

// parseTemporalInstant reads one optional instant key from the raw tool
// object. Absent key and explicit JSON null both return (nil, "") — a
// deliberate divergence from decodeStringArg, which rejects null. A
// present value must be a non-empty string matching the pinned grammar;
// the returned instant is UTC and microsecond-aligned.
func parseTemporalInstant(raw map[string]json.RawMessage, key string) (*time.Time, string) {
	field, ok := raw[key]
	if !ok || isJSONNull(field) {
		return nil, ""
	}
	var s string
	if err := json.Unmarshal(field, &s); err != nil {
		return nil, fmt.Sprintf(
			"%s %q is not a valid timestamp: the value must be a JSON string; %s. Supply a valid ISO-8601 timestamp or omit the parameter",
			key, boundedEcho(string(field)), temporalGrammarHint)
	}
	return parseTemporalValue(key, s)
}

// parseTemporalValue applies the pinned grammar to one string value and
// returns the normalized instant: UTC, truncated (never rounded) to
// microsecond precision — the single truncation point every downstream
// consumer sees. Domain checks run on the truncated instant so a value
// that would truncate into the zero-time sentinel is rejected here
// rather than at storage time.
func parseTemporalValue(key, s string) (*time.Time, string) {
	m := temporalInstantRe.FindStringSubmatch(s)
	if m == nil {
		return nil, malformedTemporal(key, s)
	}
	sep, zone := m[1], m[2]
	layout := "2006-01-02"
	if sep != "" {
		layout = fmt.Sprintf("2006-01-02%s15:04:05.999999999", sep)
		if zone != "" {
			layout = fmt.Sprintf("%sZ07:00", layout)
		}
	}
	value := s
	if zone == "z" {
		// Go layouts accept only an uppercase Z; the anchored pattern
		// already pinned this z as the offset, so the swap cannot touch
		// any other byte of the value.
		if rest, ok := strings.CutSuffix(value, "z"); ok {
			value = fmt.Sprintf("%sZ", rest)
		}
	}
	t, err := time.Parse(layout, value)
	if err != nil {
		return nil, malformedTemporal(key, s)
	}
	u := t.UTC().Truncate(time.Microsecond)
	switch {
	case u.IsZero():
		return nil, fmt.Sprintf(
			"%s %q is not a valid timestamp: it normalizes to the reserved zero time 0001-01-01T00:00:00Z, which is not a storable instant; %s. Supply a real instant or omit the parameter",
			key, boundedEcho(s), temporalGrammarHint)
	case u.Year() < 1 || u.Year() > 9999:
		return nil, fmt.Sprintf(
			"%s %q is not a valid timestamp: after its offset resolves to UTC the instant falls outside years 0001-9999; %s. Supply a valid ISO-8601 timestamp or omit the parameter",
			key, boundedEcho(s), temporalGrammarHint)
	}
	return &u, ""
}

// malformedTemporal is the shared rejection for values that fail the
// grammar or the calendar/clock checks: parameter, accepted grammar, and
// a bounded echo of the offending value.
func malformedTemporal(key, value string) string {
	return fmt.Sprintf(
		"%s %q is not a valid timestamp: %s. Supply a valid ISO-8601 timestamp or omit the parameter",
		key, boundedEcho(value), temporalGrammarHint)
}

// parseIncludeInvalidatedFlag reads the optional include_invalidated
// boolean. Absent key and explicit JSON null both mean false; a present
// value must be a JSON boolean.
func parseIncludeInvalidatedFlag(raw map[string]json.RawMessage) (bool, string) {
	field, ok := raw["include_invalidated"]
	if !ok || isJSONNull(field) {
		return false, ""
	}
	var b bool
	if err := json.Unmarshal(field, &b); err != nil {
		return false, fmt.Sprintf(
			"include_invalidated %q is not a boolean: pass JSON true or false; omitting the parameter or passing null means false",
			boundedEcho(string(field)))
	}
	return b, ""
}

// parseFactSearchTemporal runs the unconditional boundary stage over the
// eight fact-search keys and returns the group. Semantic checks (pairs,
// as_of combinations) are NOT here — they run at rule resolution, so a
// reversed pair passes this stage.
func parseFactSearchTemporal(raw map[string]json.RawMessage) (memory.FactSearchTemporal, string) {
	var group memory.FactSearchTemporal
	slots := []struct {
		key string
		dst **time.Time
	}{
		{"valid_at_after", &group.ValidAtAfter},
		{"valid_at_before", &group.ValidAtBefore},
		{"invalid_at_after", &group.InvalidAtAfter},
		{"invalid_at_before", &group.InvalidAtBefore},
		{"created_at_after", &group.CreatedAtAfter},
		{"created_at_before", &group.CreatedAtBefore},
		{"as_of", &group.AsOf},
	}
	for _, slot := range slots {
		t, reason := parseTemporalInstant(raw, slot.key)
		if reason != "" {
			return memory.FactSearchTemporal{}, reason
		}
		*slot.dst = t
	}
	include, reason := parseIncludeInvalidatedFlag(raw)
	if reason != "" {
		return memory.FactSearchTemporal{}, reason
	}
	group.IncludeInvalidated = include
	return group, ""
}

// parseEpisodeWindow runs the boundary stage over before/after. The
// reversed-window check (after later than before) is semantic and belongs
// to the shaping layer, so a reversed window passes here.
func parseEpisodeWindow(raw map[string]json.RawMessage) (memory.EpisodeWindow, string) {
	var window memory.EpisodeWindow
	before, reason := parseTemporalInstant(raw, "before")
	if reason != "" {
		return memory.EpisodeWindow{}, reason
	}
	after, reason := parseTemporalInstant(raw, "after")
	if reason != "" {
		return memory.EpisodeWindow{}, reason
	}
	window.Before = before
	window.After = after
	return window, ""
}
