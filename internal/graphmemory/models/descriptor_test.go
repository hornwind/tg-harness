package models_test

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

func mustFieldSet(t *testing.T, fields []models.FieldDescriptor) models.FieldSet {
	t.Helper()
	fs, err := models.NewFieldSet("TestType", fields)
	if err != nil {
		t.Fatalf("construct field set: %v", err)
	}
	return fs
}

func TestFieldSetOrderingPreserved(t *testing.T) {
	t.Parallel()
	fs := mustFieldSet(t, []models.FieldDescriptor{
		{Name: "zeta", Type: models.FieldString},
		{Name: "alpha", Type: models.FieldInt, Required: true},
		{Name: "mid", Type: models.FieldBool},
	})

	var got []string
	for _, f := range fs.Fields {
		got = append(got, f.Name)
	}
	if want := []string{"zeta", "alpha", "mid"}; !slices.Equal(got, want) {
		t.Errorf("fs.Fields order = %v, want declaration order %v", got, want)
	}

	var entries []string
	for _, e := range fs.SchemaEntries() {
		entries = append(entries, e.Name)
	}
	if want := []string{"zeta", "alpha", "mid"}; !slices.Equal(entries, want) {
		t.Errorf("SchemaEntries order = %v, want declaration order %v", entries, want)
	}

	// Validation problems are reported in declaration order, not map or
	// name order.
	fsBoth := mustFieldSet(t, []models.FieldDescriptor{
		{Name: "second", Type: models.FieldInt},
		{Name: "first", Type: models.FieldString},
	})
	err := fsBoth.Validate(models.Attributes{"second": "s", "first": int64(1)})
	if err == nil {
		t.Fatal("both type mismatches must be rejected")
	}
	secondAt := strings.Index(err.Error(), `"second"`)
	firstAt := strings.Index(err.Error(), `"first"`)
	if secondAt < 0 || firstAt < 0 || secondAt > firstAt {
		t.Errorf("error must name both keys in declaration order (second before first): %v", err)
	}
}

func TestRequiredAbsentRejects(t *testing.T) {
	t.Parallel()
	fs := mustFieldSet(t, []models.FieldDescriptor{
		{Name: "priority", Type: models.FieldInt, Required: true},
		{Name: "optional", Type: models.FieldString},
	})

	err := fs.Validate(models.Attributes{"optional": "x"})
	if err == nil {
		t.Fatal("absent required field must be rejected")
	}
	if !strings.Contains(err.Error(), `"priority"`) {
		t.Errorf("error must name the missing key: %v", err)
	}
	assertValidationKind(t, err)

	if err := fs.Validate(models.Attributes{"priority": int64(3)}); err != nil {
		t.Errorf("present required field must pass: %v", err)
	}
}

func TestExplicitNullVsAbsent(t *testing.T) {
	t.Parallel()
	fs := mustFieldSet(t, []models.FieldDescriptor{
		{Name: "opt", Type: models.FieldString, Nullable: true},
		{Name: "strict", Type: models.FieldString},
		{Name: "reqNull", Type: models.FieldString, Required: true, Nullable: true},
	})

	cases := []struct {
		name  string
		attrs models.Attributes
		want  bool
	}{
		{"nullable explicit null passes", models.Attributes{"reqNull": nil, "opt": nil}, true},
		{"nullable absent passes", models.Attributes{"reqNull": nil}, true},
		{"non-nullable explicit null rejects", models.Attributes{"reqNull": nil, "strict": nil}, false},
		{"non-nullable absent passes", models.Attributes{"reqNull": nil}, true},
		// Requiredness is presence; nullability is value-level, so a
		// required nullable field accepts explicit null.
		{"required nullable explicit null passes", models.Attributes{"reqNull": nil}, true},
	}
	for _, tc := range cases {
		err := fs.Validate(tc.attrs)
		if tc.want && err != nil {
			t.Errorf("%s: must pass: %v", tc.name, err)
		}
		if !tc.want {
			if err == nil {
				t.Errorf("%s: must be rejected", tc.name)
				continue
			}
			if !strings.Contains(err.Error(), `"strict"`) {
				t.Errorf("%s: error must name the offending key: %v", tc.name, err)
			}
			assertValidationKind(t, err)
		}
	}
}

func TestDefaultAppliedOnlyWhenAbsent(t *testing.T) {
	t.Parallel()
	fs := mustFieldSet(t, []models.FieldDescriptor{
		{Name: "tier", Type: models.FieldInt, HasDefault: true, Default: int64(2)},
		{Name: "tags", Type: models.FieldStringArray, HasDefault: true, Default: []string{"none"}},
	})

	attrs := models.Attributes{"tier": int64(5)}
	out := fs.ApplyDefaults(attrs)

	if got := out["tier"]; got != int64(5) {
		t.Errorf("present key must keep its value, got %v", got)
	}
	if got, ok := out["tags"].([]string); !ok || !slices.Equal(got, []string{"none"}) {
		t.Errorf("absent key must receive its default, got %v", out["tags"])
	}
	if _, leaked := attrs["tags"]; leaked {
		t.Error("ApplyDefaults must not insert keys into the input map")
	}
}

func TestDefaultNeverOverwritesExplicitNull(t *testing.T) {
	t.Parallel()
	fs := mustFieldSet(t, []models.FieldDescriptor{
		{Name: "tier", Type: models.FieldInt, Nullable: true, HasDefault: true, Default: int64(2)},
	})

	out := fs.ApplyDefaults(models.Attributes{"tier": nil})
	if out["tier"] != nil {
		t.Errorf("explicit null must stay null, got %v; no implicit default substitution", out["tier"])
	}

	// Present-with-null also passes nullable validation: the three states
	// absent, null and default stay distinguishable.
	if err := fs.Validate(out); err != nil {
		t.Errorf("nullable present-with-null must validate: %v", err)
	}
}

func TestCallbackReceivesCopyCannotMutate(t *testing.T) {
	t.Parallel()
	fs := mustFieldSet(t, []models.FieldDescriptor{
		{Name: "priority", Type: models.FieldInt, Required: true},
	})
	attrs := models.Attributes{"priority": int64(3)}
	cb := func(a models.Attributes) error {
		a["priority"] = int64(999) // must not escape
		return nil
	}
	if err := fs.ValidateWithCallbacks(attrs, []models.Callback{cb}); err != nil {
		t.Fatal(err)
	}
	if attrs["priority"] != int64(3) {
		t.Fatalf("callback mutated stored attributes: %v", attrs)
	}
}

func TestCallbackCannotInsertKeys(t *testing.T) {
	t.Parallel()
	fs := mustFieldSet(t, []models.FieldDescriptor{
		{Name: "priority", Type: models.FieldInt, Required: true},
		{Name: "tag", Type: models.FieldStringArray},
	})
	attrs := models.Attributes{"priority": int64(3)}

	mutator := func(a models.Attributes) error {
		a["injected"] = "x"
		a["tag"] = []string{"forged"}
		return nil
	}
	witness := func(a models.Attributes) error {
		// Each callback gets a fresh copy: the mutator's edits must be
		// invisible here too.
		if _, ok := a["injected"]; ok {
			return fmt.Errorf("witness saw an injected key from an earlier callback")
		}
		if got, ok := a["tag"].([]string); ok && len(got) > 0 {
			return fmt.Errorf("witness saw a forged value from an earlier callback: %v", got)
		}
		return nil
	}
	if err := fs.ValidateWithCallbacks(attrs, []models.Callback{mutator, witness}); err != nil {
		t.Fatal(err)
	}

	if _, ok := attrs["injected"]; ok {
		t.Error("callback inserted a key into stored attributes")
	}
	if _, ok := attrs["tag"]; ok {
		t.Error("callback inserted an absent key into stored attributes")
	}
}

func TestCallbackRejectionIsValidationError(t *testing.T) {
	t.Parallel()
	fs := mustFieldSet(t, []models.FieldDescriptor{
		{Name: "priority", Type: models.FieldInt, Required: true},
	})
	sentinel := errors.New("priority must be a fibonacci number")
	cb := func(a models.Attributes) error { return sentinel }

	err := fs.ValidateWithCallbacks(models.Attributes{"priority": int64(4)}, []models.Callback{cb})
	if err == nil {
		t.Fatal("callback rejection must surface as an error")
	}
	assertValidationKind(t, err)
	if !errors.Is(err, sentinel) {
		t.Errorf("callback rejection must wrap the callback's own error: %v", err)
	}
	if !strings.Contains(err.Error(), "fibonacci") {
		t.Errorf("callback rejection must carry the callback message: %v", err)
	}
}

func TestUnknownKeysPassThrough(t *testing.T) {
	t.Parallel()
	fs := mustFieldSet(t, []models.FieldDescriptor{
		{Name: "priority", Type: models.FieldInt},
	})
	// Upstream ignores extra keys (Pydantic extra='ignore'; the node path
	// stores the merged dict directly), so unknown keys are stored
	// untouched; rejecting them would hard-fail ingestion on LLM extra
	// keys.
	attrs := models.Attributes{
		"priority": int64(1),
		"mystery":  "str",
		"extra":    []string{"a"},
		"spare":    nil,
	}
	if err := fs.Validate(attrs); err != nil {
		t.Errorf("unknown keys must pass through validation: %v", err)
	}
	out := fs.ApplyDefaults(attrs)
	for _, k := range []string{"mystery", "extra", "spare"} {
		if _, ok := out[k]; !ok {
			t.Errorf("unknown key %q was dropped by ApplyDefaults", k)
		}
	}
}

func TestEmptyFieldSetShapeOnly(t *testing.T) {
	t.Parallel()
	fs := mustFieldSet(t, nil)
	if err := fs.Validate(models.Attributes{"any": "scalar", "arr": []any{1.0, 2.0}}); err != nil {
		t.Errorf("flat values must pass an empty field set: %v", err)
	}
	if err := fs.Validate(models.Attributes{"nested": map[string]any{"a": 1}}); err == nil {
		t.Error("shape rules must still apply with no descriptors")
	}
	if got := fs.SchemaEntries(); len(got) != 0 {
		t.Errorf("empty field set must expose no schema entries, got %v", got)
	}
}

func TestArrayElementTypeMismatch(t *testing.T) {
	t.Parallel()
	fs := mustFieldSet(t, []models.FieldDescriptor{
		{Name: "ids", Type: models.FieldIntArray},
	})

	valid := map[string]any{
		"typed int64 slice": []int64{1, 2},
	}
	for name, v := range valid {
		if err := fs.Validate(models.Attributes{"ids": v}); err != nil {
			t.Errorf("%s: must be accepted: %v", name, err)
		}
	}

	invalid := map[string]any{
		"interface slice":    []any{int64(1), int64(2)},
		"wrong element kind": []string{"a"},
		"wrong scalar width": []int32{1},
		"mixed elements":     []any{int64(1), "two"},
	}
	for name, v := range invalid {
		err := fs.Validate(models.Attributes{"ids": v})
		if err == nil {
			t.Errorf("%s: must be rejected", name)
			continue
		}
		if !strings.Contains(err.Error(), `"ids"`) {
			t.Errorf("%s: error must name the offending key: %v", name, err)
		}
		assertValidationKind(t, err)
	}
}

func TestFloatNaNRejects(t *testing.T) {
	t.Parallel()
	fs := mustFieldSet(t, []models.FieldDescriptor{
		{Name: "score", Type: models.FieldFloat},
		{Name: "scores", Type: models.FieldFloatArray},
	})

	valid := map[string]models.Attributes{
		"finite scalar": {"score": 1.5},
		"finite array":  {"scores": []float64{1.5, 2.5}},
	}
	for name, attrs := range valid {
		if err := fs.Validate(attrs); err != nil {
			t.Errorf("%s: must be accepted: %v", name, err)
		}
	}

	invalid := map[string]models.Attributes{
		"NaN scalar":    {"score": math.NaN()},
		"Inf scalar":    {"score": math.Inf(1)},
		"NaN in array":  {"scores": []float64{1.5, math.NaN()}},
		"-Inf in array": {"scores": []float64{math.Inf(-1)}},
	}
	for name, attrs := range invalid {
		err := fs.Validate(attrs)
		if err == nil {
			t.Errorf("%s: must be rejected", name)
			continue
		}
		if !strings.Contains(err.Error(), "finite") {
			t.Errorf("%s: error must explain the finiteness rule: %v", name, err)
		}
		assertValidationKind(t, err)
	}
}

func TestNestedValueRejects(t *testing.T) {
	t.Parallel()
	fs := mustFieldSet(t, []models.FieldDescriptor{
		{Name: "cfg", Type: models.FieldString},
	})

	invalid := map[string]models.Attributes{
		"nested map":    {"cfg": map[string]any{"a": 1}},
		"array of maps": {"cfg": []any{map[string]any{"a": 1}}},
		"nested array":  {"cfg": []any{[]any{1}}},
		"struct value":  {"cfg": struct{ v int }{1}},
	}
	for name, attrs := range invalid {
		err := fs.Validate(attrs)
		if err == nil {
			t.Errorf("%s: must be rejected", name)
			continue
		}
		if !strings.Contains(err.Error(), `"cfg"`) {
			t.Errorf("%s: error must name the offending key: %v", name, err)
		}
		// Every shape message states the flat-scalar contract; the
		// never-flattened wording appears on whole-value shape errors.
		if !strings.Contains(err.Error(), "scalar") {
			t.Errorf("%s: error must state the flat-scalar contract: %v", name, err)
		}
		assertValidationKind(t, err)
	}
}

func TestFieldSetConstructionRejectsBadDefaults(t *testing.T) {
	t.Parallel()
	cases := map[string][]models.FieldDescriptor{
		"default without value": {
			{Name: "tier", Type: models.FieldInt, HasDefault: true, Default: nil},
		},
		"default type mismatch": {
			{Name: "tier", Type: models.FieldInt, HasDefault: true, Default: "two"},
		},
		"default value without flag": {
			{Name: "tier", Type: models.FieldInt, Default: int64(2)},
		},
		"required with default": {
			{Name: "tier", Type: models.FieldInt, Required: true, HasDefault: true, Default: int64(2)},
		},
		"NaN default": {
			{Name: "score", Type: models.FieldFloat, HasDefault: true, Default: math.NaN()},
		},
		"NaN in array default": {
			{Name: "scores", Type: models.FieldFloatArray, HasDefault: true, Default: []float64{math.NaN()}},
		},
		"duplicate names": {
			{Name: "tier", Type: models.FieldInt},
			{Name: "tier", Type: models.FieldString},
		},
		"empty name": {
			{Name: "", Type: models.FieldInt},
		},
		"unsupported type": {
			{Name: "tier", Type: models.FieldType(99)},
		},
	}
	for name, fields := range cases {
		fs, err := models.NewFieldSet("TestType", fields)
		if err == nil {
			t.Errorf("%s: must be rejected, got %+v", name, fs)
			continue
		}
		if !strings.Contains(err.Error(), "new-field-set") && !strings.Contains(err.Error(), "label") {
			t.Errorf("%s: error must be self-contained: %v", name, err)
		}
		assertValidationKind(t, err)
	}

	if _, err := models.NewFieldSet("has space", []models.FieldDescriptor{{Name: "a", Type: models.FieldString}}); err == nil {
		t.Error("invalid type name must be rejected as a label")
	}
}

func TestFieldSetConstructionAcceptsAllKinds(t *testing.T) {
	t.Parallel()
	fs := mustFieldSet(t, []models.FieldDescriptor{
		{Name: "s", Type: models.FieldString, HasDefault: true, Default: ""},
		{Name: "i", Type: models.FieldInt, HasDefault: true, Default: int64(0)},
		{Name: "f", Type: models.FieldFloat, HasDefault: true, Default: float64(0)},
		{Name: "b", Type: models.FieldBool, HasDefault: true, Default: false},
		{Name: "sa", Type: models.FieldStringArray, HasDefault: true, Default: []string{}},
		{Name: "ia", Type: models.FieldIntArray, HasDefault: true, Default: []int64{}},
		{Name: "fa", Type: models.FieldFloatArray, HasDefault: true, Default: []float64{}},
		{Name: "ba", Type: models.FieldBoolArray, HasDefault: true, Default: []bool{}},
	})
	// Zero and empty defaults are present defaults, distinct from no
	// default: ApplyDefaults fills them into absent keys.
	out := fs.ApplyDefaults(models.Attributes{})
	for _, name := range []string{"s", "i", "f", "b", "sa", "ia", "fa", "ba"} {
		if _, ok := out[name]; !ok {
			t.Errorf("zero-value default for %q must still fill the absent key", name)
		}
	}
	if err := fs.Validate(out); err != nil {
		t.Errorf("applied zero-value defaults must validate: %v", err)
	}
}

func TestNewFieldSetFreezesInput(t *testing.T) {
	t.Parallel()
	fields := []models.FieldDescriptor{
		{Name: "tags", Type: models.FieldStringArray, HasDefault: true, Default: []string{"none"}},
	}
	fs := mustFieldSet(t, fields)
	fields[0].Name = "mutated"
	fields[0].Default = []string{"forged"}

	if fs.Fields[0].Name != "tags" {
		t.Errorf("field set must be frozen against input mutation, got %q", fs.Fields[0].Name)
	}
	if got, _ := fs.Fields[0].Default.([]string); !slices.Equal(got, []string{"none"}) {
		t.Errorf("field set default must be cloned, got %v", fs.Fields[0].Default)
	}
}

func TestSchemaEntriesReflectsDescriptors(t *testing.T) {
	t.Parallel()
	fs := mustFieldSet(t, []models.FieldDescriptor{
		{Name: "priority", Type: models.FieldInt, Description: "1 highest", Required: true},
		{Name: "note", Type: models.FieldString, Nullable: true, HasDefault: false},
		{Name: "score", Type: models.FieldFloat, HasDefault: true, Default: 0.5},
	})

	want := []models.SchemaEntry{
		{Name: "priority", Type: "integer", Description: "1 highest", Required: true},
		{Name: "note", Type: "string", Nullable: true},
		{Name: "score", Type: "number", HasDefault: true},
	}
	got := fs.SchemaEntries()
	if len(got) != len(want) {
		t.Fatalf("got %d schema entries, want %d", len(got), len(want))
	}
	for i, w := range want {
		g := got[i]
		if g.Name != w.Name || g.Type != w.Type || g.Description != w.Description ||
			g.Required != w.Required || g.Nullable != w.Nullable || g.HasDefault != w.HasDefault {
			t.Errorf("entry %d = %+v, want %+v", i, g, w)
		}
	}

	// Entries are a copy: caller edits must not reach the set.
	got[0].Name = "hacked"
	if fs.SchemaEntries()[0].Name != "priority" {
		t.Error("SchemaEntries must return a fresh slice per call")
	}
}

func assertValidationKind(t *testing.T, err error) {
	t.Helper()
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok {
		t.Fatalf("%v is not a *grapherr.Error", err)
	}
	if ge.Kind != grapherr.KindValidation {
		t.Errorf("%v has kind %v, want KindValidation", err, ge.Kind)
	}
}

// TestSchemaEntriesCarryDefaultValues pins the prompt-facing view of
// defaults: every entry carries its descriptor's default value (scalar
// and typed array alike) as a copy, and fields without defaults carry
// none, keeping absent versus default distinct.
func TestSchemaEntriesCarryDefaultValues(t *testing.T) {
	t.Parallel()
	fs := mustFieldSet(t, []models.FieldDescriptor{
		{Name: "tier", Type: models.FieldInt, HasDefault: true, Default: int64(2)},
		{Name: "tags", Type: models.FieldStringArray, HasDefault: true, Default: []string{"none"}},
		{Name: "note", Type: models.FieldString},
	})
	entries := fs.SchemaEntries()
	if !entries[0].HasDefault || entries[0].Default != int64(2) {
		t.Errorf("tier entry = %#v, want default int64(2)", entries[0])
	}
	if want := []string{"none"}; !slices.Equal(entries[1].Default.([]string), want) {
		t.Errorf("tags entry default = %#v, want %#v", entries[1].Default, want)
	}
	if entries[2].HasDefault || entries[2].Default != nil {
		t.Errorf("note entry = %#v, want no default", entries[2])
	}

	// The default values are copies: caller edits never reach the set.
	entries[1].Default.([]string)[0] = "forged"
	if got := fs.Fields[1].Default.([]string); !slices.Equal(got, []string{"none"}) {
		t.Errorf("schema entry defaults must be cloned, got %v", got)
	}
}
