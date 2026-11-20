package models_test

import (
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// Attribute keys share the label identifier grammar: they ride the pinned
// client's parameter header unquoted, exactly like an interpolated label.
func TestValidateAttributeKeyAccepts(t *testing.T) {
	t.Parallel()
	for _, key := range []string{"a", "_x", "A1_b", "group_id", "Z_9", "tags2"} {
		if err := models.ValidateAttributeKey(key); err != nil {
			t.Errorf("attribute key %q must be accepted: %v", key, err)
		}
	}
}

func TestValidateAttributeKeyRejects(t *testing.T) {
	t.Parallel()
	for _, key := range []string{
		"", "1abc", "display-name", "display name", `display"name`, "{brace}",
		"`tick`", "//comment", "nul\x00key", "semi;colon", "кириллица",
		"trailing\n", "with\ttab",
	} {
		if err := models.ValidateAttributeKey(key); err == nil {
			t.Errorf("attribute key %q must be rejected", key)
		} else {
			assertValidationKind(t, err)
		}
	}
}

// ValidateAttributes checks keys, not just values: a well-shaped value under
// an unsafe key is a Validation error naming the key.
func TestValidateAttributesRejectsUnsafeKeys(t *testing.T) {
	t.Parallel()
	err := models.ValidateAttributes(models.Attributes{"display-name": "value"})
	if err == nil {
		t.Fatal("unsafe attribute key must be rejected")
	}
	assertValidationKind(t, err)
	if !strings.Contains(err.Error(), "display-name") {
		t.Fatalf("rejection must name the offending key, got: %v", err)
	}
}

// Field descriptors declare the keys custom attributes may carry, so the
// field-name grammar is enforced at construction; the empty-name case keeps
// its index-naming message.
func TestNewFieldSetRejectsUnsafeFieldName(t *testing.T) {
	t.Parallel()
	_, err := models.NewFieldSet("Person", []models.FieldDescriptor{
		{Name: "display-name", Type: models.FieldString},
	})
	if err == nil {
		t.Fatal("unsafe field name must be rejected at construction")
	}
	assertValidationKind(t, err)
	if !strings.Contains(err.Error(), "display-name") {
		t.Fatalf("rejection must name the offending field, got: %v", err)
	}
	_, err = models.NewFieldSet("Person", []models.FieldDescriptor{
		{Name: "", Type: models.FieldString},
	})
	if err == nil || !strings.Contains(err.Error(), "empty name") {
		t.Fatalf("empty field name keeps its own message, got: %v", err)
	}
}

// FieldSet.Validate inherits the key grammar through ValidateAttributes,
// including on keys the descriptor set does not declare.
func TestFieldSetValidateRejectsUnsafeKey(t *testing.T) {
	t.Parallel()
	set, err := models.NewFieldSet("Person", []models.FieldDescriptor{
		{Name: "tier", Type: models.FieldInt},
	})
	if err != nil {
		t.Fatalf("NewFieldSet: %v", err)
	}
	err = set.Validate(models.Attributes{"tier": int64(1), "has space": "extra"})
	if err == nil {
		t.Fatal("unsafe unknown key must be rejected by field-set validation")
	}
	assertValidationKind(t, err)
	if !strings.Contains(err.Error(), "has space") {
		t.Fatalf("rejection must name the offending key, got: %v", err)
	}
}
