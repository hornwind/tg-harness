package graphmemory

import (
	"reflect"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/prompts"
)

// Exclusion filtering of entityTypesContext: every type is filtered
// individually against the exclusion set, so a custom-only extraction
// configuration (custom types plus an excluded built-in Entity) keeps
// its custom types extractable and the surviving ids stay contiguous.

func TestEntityTypesContextExcludingEntityKeepsCustomTypes(t *testing.T) {
	g := &GraphMemory{
		excluded:    map[string]struct{}{"Entity": {}},
		entityTypes: map[string]models.FieldSet{"Person": {}},
	}
	got := g.entityTypesContext()
	want := []prompts.EntityType{{ID: 0, Name: "Person", Description: ""}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("excluding only Entity must keep Person with id 0:\n got  %#v\n want %#v", got, want)
	}
}

func TestEntityTypesContextExcludingEntityAndOneCustom(t *testing.T) {
	g := &GraphMemory{
		excluded:    map[string]struct{}{"Entity": {}, "Person": {}},
		entityTypes: map[string]models.FieldSet{"Person": {}, "Place": {}},
	}
	got := g.entityTypesContext()
	want := []prompts.EntityType{{ID: 0, Name: "Place", Description: ""}}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("excluding Entity and Person must keep Place with id 0:\n got  %#v\n want %#v", got, want)
	}
}

func TestEntityTypesContextExcludingOneCustomKeepsContiguousIDs(t *testing.T) {
	g := &GraphMemory{
		excluded:    map[string]struct{}{"Place": {}},
		entityTypes: map[string]models.FieldSet{"Person": {}, "Place": {}},
	}
	got := g.entityTypesContext()
	want := []prompts.EntityType{
		{ID: 0, Name: "Entity", Description: defaultEntityDescription},
		{ID: 1, Name: "Person", Description: ""},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("excluding one custom type must leave Entity and the rest with contiguous ids:\n got  %#v\n want %#v", got, want)
	}
}

func TestEntityTypesContextExcludingEveryTypeYieldsEmptyContext(t *testing.T) {
	g := &GraphMemory{
		excluded:    map[string]struct{}{"Entity": {}, "Person": {}},
		entityTypes: map[string]models.FieldSet{"Person": {}},
	}
	if got := g.entityTypesContext(); len(got) != 0 {
		t.Fatalf("excluding every type must yield an empty context so extraction skips generation, got %#v", got)
	}
}

func TestEntityTypesContextWithoutExclusionsOrdersAndNumbersTypes(t *testing.T) {
	g := &GraphMemory{
		excluded:    map[string]struct{}{},
		entityTypes: map[string]models.FieldSet{"Person": {}, "Place": {}},
	}
	got := g.entityTypesContext()
	want := []prompts.EntityType{
		{ID: 0, Name: "Entity", Description: defaultEntityDescription},
		{ID: 1, Name: "Person", Description: ""},
		{ID: 2, Name: "Place", Description: ""},
	}
	if !reflect.DeepEqual(got, want) {
		t.Fatalf("without exclusions Entity comes first and customs follow in name order with contiguous ids:\n got  %#v\n want %#v", got, want)
	}
}
