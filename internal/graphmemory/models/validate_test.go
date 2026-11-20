package models_test

import (
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

func TestValidateLabelAccepts(t *testing.T) {
	t.Parallel()
	for _, label := range []string{"Entity", "_private", "A1_b", "a", "Z_9"} {
		if err := models.ValidateLabel(label); err != nil {
			t.Errorf("label %q must be accepted: %v", label, err)
		}
	}
}

func TestValidateLabelRejects(t *testing.T) {
	t.Parallel()
	for _, bad := range []string{
		"", "1abc", "has space", "dash-label", "with.dot", "with*star",
		"quote\"", "back\\slash", "semicolon;", "кириллица",
		// Go anchors are end-of-text, so a trailing newline is rejected
		// (Python's $ would match before it; rejecting is the safe
		// direction for query interpolation).
		"trailing\n", "tab\tbetween",
	} {
		if err := models.ValidateLabel(bad); err == nil {
			t.Errorf("label %q must be rejected", bad)
		}
	}
}

func TestValidateGroupIDEmptyBypass(t *testing.T) {
	t.Parallel()
	if err := models.ValidateGroupID(""); err != nil {
		t.Fatalf("empty group ID must pass the validator: %v", err)
	}
}

func TestValidateGroupIDCharset(t *testing.T) {
	t.Parallel()
	for _, id := range []string{"abc", "A-b_C9", "0start", "----", "____", "42"} {
		if err := models.ValidateGroupID(id); err != nil {
			t.Errorf("group ID %q must be accepted: %v", id, err)
		}
	}
	for _, id := range []string{"has space", "with.dot", "slash/id", "col:on", "группа", "star*"} {
		if err := models.ValidateGroupID(id); err == nil {
			t.Errorf("group ID %q must be rejected", id)
		}
	}
}

func TestValidateAttributes(t *testing.T) {
	t.Parallel()
	valid := map[string]models.Attributes{
		"empty":            {},
		"scalars and null": {"s": "text", "b": true, "i": 42, "f": 1.5, "n": nil},
		"json array":       {"arr": []any{1.0, 2.0, 3.0}},
		"empty array":      {"arr": []any{}},
		"typed arrays":     {"strs": []string{"a", "b"}, "floats": []float64{0.1, 0.2}, "ints": []int{1, 2}},
		"bytes":            {"raw": []byte("abc")},
	}
	for name, attrs := range valid {
		if err := models.ValidateAttributes(attrs); err != nil {
			t.Errorf("%s: must be accepted: %v", name, err)
		}
	}
}

func TestValidateAttributesRejectsNested(t *testing.T) {
	t.Parallel()
	// One offending key per bag: ValidateAttributes reports the first key
	// it reaches and map iteration order is random.
	invalid := map[string]models.Attributes{
		"nested map":           {"cfg": map[string]any{"a": 1}},
		"typed map":            {"cfg": map[string]int{"a": 1}},
		"array with null elem": {"arr": []any{1.0, nil}},
		"array of maps":        {"arr": []any{map[string]any{"a": 1}}},
		"nested array":         {"arr": []any{[]any{1}}},
		"mixed array":          {"arr": []any{1.0, "two"}},
		"mixed int widths":     {"arr": []any{int32(1), int64(2)}},
		"struct value":         {"when": time.Now()},
		"typed nested slice":   {"arr": [][]string{{"a"}}},
		"slice of maps":        {"arr": []map[string]any{{"a": 1}}},
		"pointer value":        {"p": new(string)},
	}
	for name, attrs := range invalid {
		err := models.ValidateAttributes(attrs)
		if err == nil {
			t.Errorf("%s: must be rejected", name)
			continue
		}
		var key string
		for k := range attrs {
			key = k
		}
		if !strings.Contains(err.Error(), fmt.Sprintf("%q", key)) {
			t.Errorf("%s: error must name the offending key %q: %v", name, key, err)
		}
	}
}

func TestInvalidIdentifiersAreValidationKind(t *testing.T) {
	t.Parallel()
	for _, err := range []error{
		models.ValidateLabel("bad label"),
		models.ValidateGroupID("bad id"),
		models.ValidateAttributes(models.Attributes{"k": map[string]any{"nested": 1}}),
	} {
		ge, ok := errors.AsType[*grapherr.Error](err)
		if !ok {
			t.Fatalf("%v is not a *grapherr.Error", err)
		}
		if ge.Kind != grapherr.KindValidation {
			t.Errorf("%v has kind %v, want KindValidation", err, ge.Kind)
		}
	}
}

func TestSourceKindValues(t *testing.T) {
	t.Parallel()
	// These strings are persisted and read back as the episode source.
	want := map[models.SourceKind]string{
		models.SourceMessage:    "message",
		models.SourceJSON:       "json",
		models.SourceText:       "text",
		models.SourceFactTriple: "fact_triple",
	}
	for kind, value := range want {
		if string(kind) != value {
			t.Errorf("source kind %q drifted from the upstream wire value %q", kind, value)
		}
	}
}

func TestNodeFieldParity(t *testing.T) {
	t.Parallel()
	raw, err := os.ReadFile("testdata/field_parity.json")
	if err != nil {
		t.Fatalf("read field parity fixture: %v", err)
	}
	var fixture map[string][]string
	if err := json.Unmarshal(raw, &fixture); err != nil {
		t.Fatalf("parse field parity fixture: %v", err)
	}

	got := map[string][]string{
		"EpisodicNode":            structFields[models.EpisodicNode](),
		"EntityNode":              structFields[models.EntityNode](),
		"CommunityNode":           structFields[models.CommunityNode](),
		"SagaNode":                structFields[models.SagaNode](),
		"EntityEdge":              structFields[models.EntityEdge](),
		"MentionsEdge":            structFields[models.MentionsEdge](),
		"CommunityMembershipEdge": structFields[models.CommunityMembershipEdge](),
		"HasEpisodeEdge":          structFields[models.HasEpisodeEdge](),
		"NextEpisodeEdge":         structFields[models.NextEpisodeEdge](),
	}

	for typeName, fields := range got {
		want, ok := fixture[typeName]
		if !ok {
			t.Errorf("%s is missing from the field parity fixture", typeName)
			continue
		}
		assertSameFieldSet(t, typeName, fields, want)
	}
	for typeName := range fixture {
		if strings.HasPrefix(typeName, "_") {
			continue
		}
		if _, ok := got[typeName]; !ok {
			t.Errorf("fixture lists %s, which is not a model type", typeName)
		}
	}
}

func structFields[T any]() []string {
	var fields []string
	for _, f := range reflect.VisibleFields(reflect.TypeFor[T]()) {
		fields = append(fields, f.Name)
	}
	return fields
}

func assertSameFieldSet(t *testing.T, typeName string, got, want []string) {
	t.Helper()
	gotSorted := slices.Clone(got)
	slices.Sort(gotSorted)
	wantSorted := slices.Clone(want)
	slices.Sort(wantSorted)
	if !slices.Equal(gotSorted, wantSorted) {
		t.Errorf("%s field set drifted from the pinned upstream field set: got %v, want %v",
			typeName, gotSorted, wantSorted)
	}
}
