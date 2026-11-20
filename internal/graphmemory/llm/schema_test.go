package llm_test

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

func TestSchemaSerializePinnedShapes(t *testing.T) {
	t.Parallel()
	t.Run("EdgeTimestamps", func(t *testing.T) {
		t.Parallel()
		s := &llm.Schema{
			Name:        "EdgeTimestamps",
			Description: "Temporal bounds extracted from a fact.",
			Properties: []llm.Property{
				{
					Name:        "valid_at",
					Type:        "string",
					Title:       "Valid At",
					Description: "When the fact became true. Future-tense plans/promises use the reference time, not the future occurrence date. ISO 8601 with Z suffix (e.g., 2025-04-30T00:00:00Z)",
					Nullable:    true,
					HasDefault:  true,
				},
				{
					Name:        "invalid_at",
					Type:        "string",
					Title:       "Invalid At",
					Description: "When the fact stopped being true. Soft deadlines are not invalid_at values. ISO 8601 with Z suffix (e.g., 2025-04-30T00:00:00Z)",
					Nullable:    true,
					HasDefault:  true,
				},
			},
		}
		got, err := s.Serialize()
		if err != nil {
			t.Fatalf("Serialize failed: %v", err)
		}
		want := `{"description": "Temporal bounds extracted from a fact.", "properties": {"valid_at": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": null, "description": "When the fact became true. Future-tense plans/promises use the reference time, not the future occurrence date. ISO 8601 with Z suffix (e.g., 2025-04-30T00:00:00Z)", "title": "Valid At"}, "invalid_at": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": null, "description": "When the fact stopped being true. Soft deadlines are not invalid_at values. ISO 8601 with Z suffix (e.g., 2025-04-30T00:00:00Z)", "title": "Invalid At"}}, "title": "EdgeTimestamps", "type": "object"}`
		if got != want {
			t.Fatalf("serialized schema mismatch:\ngot  %s\nwant %s", got, want)
		}
	})
	t.Run("SummarizedEntities", func(t *testing.T) {
		t.Parallel()
		s := &llm.Schema{
			Name: "SummarizedEntities",
			Properties: []llm.Property{
				{
					Name:        "summaries",
					Type:        "array",
					Title:       "Summaries",
					Description: "List of entity summaries. Only include entities that need summary updates.",
					Required:    true,
					Items:       &llm.Items{Ref: "SummarizedEntity"},
				},
			},
			Defs: []llm.Def{
				{
					Name: "SummarizedEntity",
					Properties: []llm.Property{
						{Name: "name", Type: "string", Title: "Name", Description: "Name of the entity being summarized", Required: true},
						{Name: "summary", Type: "string", Title: "Summary", Description: "Updated summary for the entity", Required: true},
					},
				},
			},
		}
		got, err := s.Serialize()
		if err != nil {
			t.Fatalf("Serialize failed: %v", err)
		}
		want := `{"$defs": {"SummarizedEntity": {"properties": {"name": {"description": "Name of the entity being summarized", "title": "Name", "type": "string"}, "summary": {"description": "Updated summary for the entity", "title": "Summary", "type": "string"}}, "required": ["name", "summary"], "title": "SummarizedEntity", "type": "object"}}, "properties": {"summaries": {"description": "List of entity summaries. Only include entities that need summary updates.", "items": {"$ref": "#/$defs/SummarizedEntity"}, "title": "Summaries", "type": "array"}}, "required": ["summaries"], "title": "SummarizedEntities", "type": "object"}`
		if got != want {
			t.Fatalf("serialized schema mismatch:\ngot  %s\nwant %s", got, want)
		}
	})
}

func TestNewDynamicSchemaPinnedShape(t *testing.T) {
	t.Parallel()
	entries := []models.SchemaEntry{
		{Name: "lieu", Type: "string", Description: "Endroit principal, par exemple «café»", Nullable: true, HasDefault: true}, //nolint:misspell // deliberate French sample text
		{Name: "annees", Type: "string[]", Description: "Années couvertes par la fiche", Nullable: true, HasDefault: true},
	}
	s := llm.NewDynamicSchema("NonAsciiDescriptionModel", entries)
	s.Description = "A custom descriptor carrying non-ASCII text in field descriptions."
	got, err := s.Serialize()
	if err != nil {
		t.Fatalf("Serialize failed: %v", err)
	}
	want := `{"description": "A custom descriptor carrying non-ASCII text in field descriptions.", "properties": {"lieu": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": null, "description": "Endroit principal, par exemple \u00abcaf\u00e9\u00bb", "title": "Lieu"}, "annees": {"anyOf": [{"items": {"type": "string"}, "type": "array"}, {"type": "null"}], "default": null, "description": "Ann\u00e9es couvertes par la fiche", "title": "Annees"}}, "title": "NonAsciiDescriptionModel", "type": "object"}` //nolint:misspell // deliberate French sample text
	if got != want {
		t.Fatalf("serialized dynamic schema mismatch:\ngot  %s\nwant %s", got, want)
	}
}

// TestDynamicSchemaDefaultsSerializeAsValues pins default serialization:
// a carried default renders as its real value (zero, false and empty
// included), typed array defaults widen to JSON arrays, and only a nil
// Default renders the pinned explicit-null form. Expected bytes follow
// Python json.dumps of the equivalent pydantic model_json_schema.
func TestDynamicSchemaDefaultsSerializeAsValues(t *testing.T) {
	t.Parallel()
	entries := []models.SchemaEntry{
		{Name: "count", Type: "integer", HasDefault: true, Default: int64(5)},
		{Name: "zero", Type: "integer", HasDefault: true, Default: int64(0)},
		{Name: "ratio", Type: "number", HasDefault: true, Default: float64(0.5)},
		{Name: "origin", Type: "number", HasDefault: true, Default: float64(0)},
		{Name: "active", Type: "boolean", HasDefault: true, Default: false},
		{Name: "tags", Type: "string[]", HasDefault: true, Default: []string{"none"}},
		{Name: "empty", Type: "string[]", HasDefault: true, Default: []string{}},
		{Name: "plain", Type: "string"},
		{Name: "note", Type: "string", Nullable: true, HasDefault: true, Default: "n/a"},
	}
	s := llm.NewDynamicSchema("DefaultsModel", entries)
	got, err := s.Serialize()
	if err != nil {
		t.Fatalf("Serialize failed: %v", err)
	}
	want := `{"properties": {"count": {"default": 5, "title": "Count", "type": "integer"}, "zero": {"default": 0, "title": "Zero", "type": "integer"}, "ratio": {"default": 0.5, "title": "Ratio", "type": "number"}, "origin": {"default": 0.0, "title": "Origin", "type": "number"}, "active": {"default": false, "title": "Active", "type": "boolean"}, "tags": {"default": ["none"], "items": {"type": "string"}, "title": "Tags", "type": "array"}, "empty": {"default": [], "items": {"type": "string"}, "title": "Empty", "type": "array"}, "plain": {"title": "Plain", "type": "string"}, "note": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": "n/a", "title": "Note"}}, "title": "DefaultsModel", "type": "object"}`
	if got != want {
		t.Fatalf("serialized defaults mismatch:\ngot  %s\nwant %s", got, want)
	}
}
