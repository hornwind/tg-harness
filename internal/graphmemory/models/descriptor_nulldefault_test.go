package models_test

import (
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// A nullable field may declare an explicit null default: absent, explicit
// null and typed default are three distinct states, and the null default
// is exactly the middle one made declarable.
func TestNullableNullDefaultAccepted(t *testing.T) {
	t.Parallel()
	fs := mustFieldSet(t, []models.FieldDescriptor{
		{Name: "nickname", Type: models.FieldString, Nullable: true, HasDefault: true, Default: nil},
		{Name: "note", Type: models.FieldString, Nullable: true},
	})
	entry := fs.SchemaEntries()[0]
	if !entry.HasDefault || entry.Default != nil {
		t.Fatalf("schema entry = %+v, want HasDefault set with the nil default carried through", entry)
	}

	out := fs.ApplyDefaults(models.Attributes{})
	if v, ok := out["nickname"]; !ok || v != nil {
		t.Fatalf("absent key must gain the explicit null default, got present=%v value=%v", ok, v)
	}
	out = fs.ApplyDefaults(models.Attributes{"nickname": nil})
	if v, ok := out["nickname"]; !ok || v != nil {
		t.Fatalf("present explicit null must stay null, got present=%v value=%v", ok, v)
	}
	if _, ok := out["note"]; ok {
		t.Fatal("field without a default must stay absent")
	}
	if err := fs.Validate(out); err != nil {
		t.Fatalf("applied null default must validate: %v", err)
	}
}

// A null default on a non-nullable field stays rejected, with a message
// naming both escape hatches.
func TestNonNullableNullDefaultStillRejects(t *testing.T) {
	t.Parallel()
	_, err := models.NewFieldSet("TestType", []models.FieldDescriptor{
		{Name: "tier", Type: models.FieldInt, HasDefault: true, Default: nil},
	})
	if err == nil {
		t.Fatal("null default on a non-nullable field must be rejected")
	}
	assertValidationKind(t, err)
	for _, want := range []string{"tier", "null", "Nullable"} {
		if !strings.Contains(err.Error(), want) {
			t.Fatalf("error must mention %q so the caller can act on it: %v", want, err)
		}
	}
}

// The dynamic schema emits "default": null exactly for the nullable
// null-defaulted field: never for a merely nullable field, never for a
// field without a default, and as the typed value otherwise.
func TestNullableNullDefaultSchemaJSON(t *testing.T) {
	t.Parallel()
	fs := mustFieldSet(t, []models.FieldDescriptor{
		{Name: "nickname", Type: models.FieldString, Nullable: true, HasDefault: true, Default: nil,
			Description: "Optional nickname"},
		{Name: "note", Type: models.FieldString, Nullable: true, Description: "No default"},
		{Name: "score", Type: models.FieldFloat, HasDefault: true, Default: 0.5},
	})
	got, err := llm.NewDynamicSchema(fs.Type, fs.SchemaEntries()).Serialize()
	if err != nil {
		t.Fatalf("serialize: %v", err)
	}
	wantNullDefault := `{"anyOf": [{"type": "string"}, {"type": "null"}], "default": null, "description": "Optional nickname", "title": "Nickname"}`
	if !strings.Contains(got, wantNullDefault) {
		t.Fatalf("null-defaulted property must emit default: null:\n got  %s\n want substring %s", got, wantNullDefault)
	}
	wantNoDefault := `{"anyOf": [{"type": "string"}, {"type": "null"}], "description": "No default", "title": "Note"}`
	if !strings.Contains(got, wantNoDefault) {
		t.Fatalf("nullable field without a default must emit no default key:\n got  %s\n want substring %s", got, wantNoDefault)
	}
	if !strings.Contains(got, `"default": 0.5`) {
		t.Fatalf("typed default must emit its value: %s", got)
	}
	if n := strings.Count(got, `"default"`); n != 2 {
		t.Fatalf("default key appears %d times, want exactly the null-defaulted and typed-default fields: %s", n, got)
	}
}
