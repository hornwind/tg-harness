package utils

import (
	"cmp"
	"encoding/json"
	"fmt"
	"os"
	"regexp"
	"strings"
	"testing"
	"time"
)

type parseCase struct {
	Input  string  `json:"input"`
	Parsed *string `json:"parsed"`
	Err    *string `json:"error"`
}

func loadParseCases(t *testing.T) []parseCase {
	t.Helper()
	raw, err := os.ReadFile("../testdata/parity/temporal/parse.json")
	if err != nil {
		t.Fatalf("read fixture: %s", err)
	}
	var env struct {
		Cases []parseCase `json:"cases"`
	}
	if err := json.Unmarshal(raw, &env); err != nil {
		t.Fatalf("decode fixture: %s", err)
	}
	return env.Cases
}

// runParseCases runs the fixture cases selected by keep: success cases must
// parse and re-render to the fixture's normalized string, error cases must
// fail to parse.
func runParseCases(t *testing.T, keep func(c parseCase) bool) {
	t.Helper()
	for _, c := range loadParseCases(t) {
		if !keep(c) {
			continue
		}
		t.Run(c.Input, func(t *testing.T) {
			t.Parallel()
			got, err := ParseFlexible(c.Input)
			if c.Err != nil {
				if err == nil {
					t.Fatalf("expected parse error, parsed as %s", FormatPythonISO(got))
				}
				return
			}
			if err != nil {
				t.Fatal(err)
			}
			if s := FormatPythonISO(got); s != *c.Parsed {
				t.Errorf("normalization mismatch:\n got: %s\nwant: %s", s, *c.Parsed)
			}
		})
	}
}

func TestParseFlexibleNaiveAsUTC(t *testing.T) {
	t.Parallel()
	runParseCases(t, func(c parseCase) bool {
		// naive = no zone suffix: a bare date or a datetime without Z/offset
		return !strings.ContainsAny(c.Input[min(11, len(c.Input)):], "Zz+")
	})
}

func TestParseFlexibleZNormalization(t *testing.T) {
	t.Parallel()
	runParseCases(t, func(c parseCase) bool {
		return strings.HasSuffix(c.Input, "Z") || strings.HasSuffix(c.Input, "z")
	})
}

func TestParseFlexibleOffsetConversion(t *testing.T) {
	t.Parallel()
	runParseCases(t, func(c parseCase) bool {
		return strings.Contains(c.Input[min(11, len(c.Input)):], "+")
	})
}

func TestFormatPythonISO(t *testing.T) {
	t.Parallel()
	cases := []struct {
		in   time.Time
		want string
	}{
		{time.Date(2026, 2, 1, 8, 30, 0, 0, time.UTC), "2026-02-01T08:30:00+00:00"},
		{time.Date(2026, 2, 1, 8, 30, 0, 123456000, time.UTC), "2026-02-01T08:30:00.123456+00:00"},
		// a nonzero microsecond part keeps all six digits, trailing zeros included
		{time.Date(2026, 2, 1, 8, 30, 0, 100000000, time.UTC), "2026-02-01T08:30:00.100000+00:00"},
		// a zero microsecond part with nonzero nanoseconds still prints whole seconds
		{time.Date(2026, 2, 1, 8, 30, 0, 999, time.UTC), "2026-02-01T08:30:00+00:00"},
		// non-UTC zones convert to UTC first
		{time.Date(2026, 1, 20, 11, 30, 0, 0, time.FixedZone("", 2*60*60)), "2026-01-20T09:30:00+00:00"},
	}
	for _, c := range cases {
		if got := FormatPythonISO(c.in); got != c.want {
			t.Errorf("FormatPythonISO(%v) = %s, want %s", c.in, got, c.want)
		}
	}
}

type futureCase struct {
	Fact        string  `json:"fact"`
	Ref         *string `json:"reference_time"`
	Valid       *string `json:"valid_at"`
	Invalid     *string `json:"invalid_at"`
	ValidIn     *string `json:"valid_at_input"`
	InvalidIn   *string `json:"invalid_at_input"`
	WantValid   *string `json:"expected_valid_at"`
	WantInvalid *string `json:"expected_invalid_at"`
}

// the two temporal fixtures spell the input bounds differently: direct
// bounds in future_bounds.json, _input-suffixed extracted strings in
// apply_timestamps.json
func (c futureCase) validInput() *string {
	return cmp.Or(c.Valid, c.ValidIn)
}

func (c futureCase) invalidInput() *string {
	return cmp.Or(c.Invalid, c.InvalidIn)
}

func loadFutureCases(t *testing.T, filename string) []futureCase {
	t.Helper()
	raw, err := os.ReadFile(fmt.Sprintf("../testdata/parity/temporal/%s", filename))
	if err != nil {
		t.Fatalf("read fixture: %s", err)
	}
	var env struct {
		Cases []futureCase `json:"cases"`
	}
	if err := json.Unmarshal(raw, &env); err != nil {
		t.Fatalf("decode fixture: %s", err)
	}
	return env.Cases
}

func asTime(t *testing.T, s *string) *time.Time {
	t.Helper()
	if s == nil {
		return nil
	}
	tm, err := ParseFlexible(*s)
	if err != nil {
		t.Fatalf("fixture timestamp %q does not parse: %s", *s, err)
	}
	return &tm
}

// parseOrNull parses an extracted timestamp the way the pipeline does: a
// parse failure leaves the bound unset (logged and skipped upstream).
func parseOrNull(t *testing.T, s *string) *time.Time {
	t.Helper()
	if s == nil {
		return nil
	}
	tm, err := ParseFlexible(*s)
	if err != nil {
		return nil
	}
	return &tm
}

func assertBound(t *testing.T, name string, got *time.Time, want *string) {
	t.Helper()
	switch {
	case want == nil && got == nil:
	case want == nil:
		t.Errorf("%s: want unset, got %s", name, FormatPythonISO(*got))
	case got == nil:
		t.Errorf("%s: want %s, got unset", name, *want)
	case FormatPythonISO(*got) != *want:
		t.Errorf("%s mismatch:\n got: %s\nwant: %s", name, FormatPythonISO(*got), *want)
	}
}

func TestFutureTenseDetection(t *testing.T) {
	t.Parallel()
	for _, c := range loadFutureCases(t, "future_bounds.json") {
		t.Run(c.Fact, func(t *testing.T) {
			t.Parallel()
			gotValid, gotInvalid := NormalizeFutureBounds(c.Fact, asTime(t, c.Ref), asTime(t, c.Valid), asTime(t, c.Invalid))
			assertBound(t, "valid_at", gotValid, c.WantValid)
			assertBound(t, "invalid_at", gotInvalid, c.WantInvalid)
		})
	}
	// word-level detection table read off the pinned patterns
	assertWords(t, "future assertion", futureAssertionRe, []wordCase{
		{"Lin Zhao will move to Utrecht", true},
		{"You shall pass", true},
		{"is going to fail", true},
		{"They are going to win", true},
		{"She plans to leave", true},
		{"He planned to leave", true},
		{"planning to leave", true},
		{"intends to stay", true},
		{"intended to stay", true},
		{"expects to arrive", true},
		{"expected to arrive", true},
		{"promised to call", true},
		{"promises to call", true},
		{"scheduled to deploy", true},
		{"is scheduled to restart", true},
		{"are scheduled to restart", true},
		{"The release is set to ship", true},
		{"aims to finish", true},
		{"aimed to finish", true},
		{"committed to deliver", true},
		{"She'll present the results", true},
		{"They'll arrive soon", true},
		{"Lin Zhao parked her bicycle at Vondelpark", false},
		// bare "plans" without "to" is not a future assertion
		{"Plans were made", false},
		{"The plan was approved", false},
	})
	assertWords(t, "deadline", deadlineRe, []wordCase{
		{"complete by July 30", true},
		{"arrive before noon", true},
		{"no later than March", true},
		{"the deadline is tight", true},
		{"due by Friday", true},
		{"due on Monday", true},
		{"bypass the filter", false},
		{"abyss", false},
	})
	assertWords(t, "ongoing-state end", ongoingStateEndRe, []wordCase{
		{"works at Acme until January", true},
		{"open through December", true},
		{"thru the weekend", true},
		{"the permit expires", true},
		{"the lease expired", true},
		{"the contract ends", true},
		{"ended yesterday", true},
		{"ending soon", true},
		{"production stops", true},
		{"stopped working", true},
		{"service ceases", true},
		{"ceased operations", true},
		{"no longer active", true},
		{"endless loop", false},
	})
}

func TestApplyExtractedTimestamps(t *testing.T) {
	t.Parallel()
	for _, c := range loadFutureCases(t, "apply_timestamps.json") {
		t.Run(c.Fact, func(t *testing.T) {
			t.Parallel()
			v := parseOrNull(t, c.validInput())
			i := parseOrNull(t, c.invalidInput())
			gotValid, gotInvalid := NormalizeFutureBounds(c.Fact, asTime(t, c.Ref), v, i)
			assertBound(t, "valid_at", gotValid, c.WantValid)
			assertBound(t, "invalid_at", gotInvalid, c.WantInvalid)
		})
	}
}

type wordCase struct {
	fact string
	want bool
}

func assertWords(t *testing.T, name string, re *regexp.Regexp, cases []wordCase) {
	t.Helper()
	for _, c := range cases {
		if got := re.MatchString(c.fact); got != c.want {
			t.Errorf("%s pattern: MatchString(%q) = %v, want %v", name, c.fact, got, c.want)
		}
	}
}
