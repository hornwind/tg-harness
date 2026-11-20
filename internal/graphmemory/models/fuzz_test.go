package models_test

import (
	"errors"
	"regexp"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// maxFuzzLen caps mutation-amplified inputs: the regex checks are linear
// in input length, so unbounded strings would slow brief fuzz runs
// without adding coverage beyond the committed 10KB seeds.
const maxFuzzLen = 1 << 16

// specLabelPattern and specGroupPattern are compiled from the spec's
// identifier regex text, not from the validators' own patterns: the spec
// is the oracle, so a validator that drifts from the spec fails the fuzz
// targets instead of agreeing with itself. The group oracle honors the
// spec-mandated empty-string bypass separately.
var (
	specLabelPattern = regexp.MustCompile(`^[A-Za-z_][A-Za-z0-9_]*$`)
	specGroupPattern = regexp.MustCompile(`^[a-zA-Z0-9_-]+$`)
)

// adversarialSeeds lists the spec's adversarial value classes plus valid
// controls. Duplicated in the driver fuzz test on purpose: fuzz seeding
// is test-local and the two packages deliberately share no test package.
func adversarialSeeds() []string {
	return []string{
		// Valid controls.
		"Entity", "_private", "A9_z", "x",
		// Quote, escape and whitespace payloads.
		"\"", "'", "\\", "quote\"double", "back\\slash",
		"trailing\n", "carriage\r", "tab\tbetween", "space label",
		// NUL and control characters.
		"\x00", "Entity\x00Tail", "\x01", "\x1f", "\x7f",
		// Multi-byte runes.
		"кириллица", "你好", "e\u0301", "😀",
		// Cypher-shaped payloads.
		"MATCH (n) DETACH DELETE n", "Entity} RETURN 1 //",
		"back`tick", "`Entity`", "semi;colon",
		// Templates and near-miss identifiers.
		"${injection}", "1starts-digit", "dash-label", "with.dot", "",
		// Oversized values.
		strings.Repeat("A", 10*1024), strings.Repeat("\x00", 1024),
	}
}

// adversarialGroupIDSeeds lists charset-valid IDs (plus the empty-string
// bypass), charset violations and the shared adversarial payload classes.
func adversarialGroupIDSeeds() []string {
	return []string{
		// Valid charset, including the empty-string bypass.
		"", "g", "Group_1", "a-b_C9", "0-0",
		// Charset violations.
		"a.b", "a b", "a/b", "a:b", "a+b", "a,b", "a=b",
		// Quote, escape and control payloads.
		"\"", "'", "\\", "g\nh", "g\rh",
		"\x00", "\x01", "\x1f", "\x7f",
		// Multi-byte runes.
		"кириллица", "你好", "e\u0301", "😀",
		// Cypher-shaped payloads.
		"MATCH (n) DETACH DELETE n", "back`tick", "${injection}",
		// Oversized values.
		strings.Repeat("g", 10*1024),
	}
}

// fuzzRejection asserts the validators' rejection contract: a
// grapherr.Error of Validation kind carrying actionable detail.
func fuzzRejection(t *testing.T, err error) {
	t.Helper()
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindValidation {
		t.Fatalf("rejection must be a Validation-kind grapherr.Error, got %v", err)
	}
	if ge.Detail == "" && ge.Cause == nil {
		t.Fatalf("rejection must carry actionable detail: %v", err)
	}
}

// FuzzValidateLabel drives the label validator against the spec's own
// regex: exactly the spec-allowed strings pass and every rejection is a
// Validation-kind error with actionable detail.
func FuzzValidateLabel(f *testing.F) {
	for _, seed := range adversarialSeeds() {
		f.Add(seed)
	}
	f.Fuzz(func(t *testing.T, s string) {
		if len(s) > maxFuzzLen {
			t.Skip("input above the size cap")
		}
		err := models.ValidateLabel(s)
		if valid := specLabelPattern.MatchString(s); valid != (err == nil) {
			t.Fatalf("ValidateLabel(%q) = %v, spec oracle says valid=%v", s, err, valid)
		}
		if err != nil {
			fuzzRejection(t, err)
		}
	})
}

// FuzzValidateGroupID drives the group-ID validator against the spec's
// charset plus the empty-string bypass: exactly those strings pass and
// every rejection is a Validation-kind error with actionable detail.
func FuzzValidateGroupID(f *testing.F) {
	for _, seed := range adversarialGroupIDSeeds() {
		f.Add(seed)
	}
	f.Fuzz(func(t *testing.T, s string) {
		if len(s) > maxFuzzLen {
			t.Skip("input above the size cap")
		}
		err := models.ValidateGroupID(s)
		valid := s == "" || specGroupPattern.MatchString(s)
		if valid != (err == nil) {
			t.Fatalf("ValidateGroupID(%q) = %v, spec oracle says valid=%v", s, err, valid)
		}
		if err != nil {
			fuzzRejection(t, err)
		}
	})
}
