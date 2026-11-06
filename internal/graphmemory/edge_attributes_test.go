package graphmemory

import (
	"context"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// Scripted scenarios for custom edge attributes: declaration through
// Config.CustomEdgeTypes, the small-tier extraction call between dedupe and
// dating, replace-mode merge of stored attributes, and the no-field-set
// clear. All runs are scripted; no live backend.

// withEdgeAttrTypes declares one custom edge type: a required scalar, a
// nullable string array and a nullable defaulted integer.
func withEdgeAttrTypes(c *Config) {
	c.EdgeTypes = map[string]string{
		"EMPLOYED_BY": "Employment relation between a person and an organization.",
	}
	c.CustomEdgeTypes = map[string][]models.FieldDescriptor{
		"EMPLOYED_BY": {
			{Name: "role", Type: models.FieldString, Description: "job title the person holds", Required: true},
			{Name: "tools", Type: models.FieldStringArray, Description: "tools used on the job", Nullable: true},
			{Name: "level", Type: models.FieldInt, Description: "seniority level", Nullable: true, HasDefault: true, Default: int64(1)},
		},
	}
}

const edgeAttrEntities = `{"extracted_entities":[
	{"name":"Lin Zhao","entity_type_id":0,"episode_indices":[0]},
	{"name":"Acme Corp","entity_type_id":0,"episode_indices":[0]}]}`

const edgeAttrEngineerEdge = `{"edges":[
	{"source_entity_name":"Lin Zhao","target_entity_name":"Acme Corp","relation_type":"EMPLOYED_BY","fact":"Lin Zhao works at Acme Corp as an engineer","episode_indices":[0]}]}`

// schemaCapturingLLM records every response schema so a scenario can assert
// the descriptor-derived schema contents, not just the schema name.
type schemaCapturingLLM struct {
	*scriptedLLM
	mu      sync.Mutex
	schemas []*llm.Schema
}

func (s *schemaCapturingLLM) Generate(ctx context.Context, tier llm.Tier, messages []llm.Message, schema *llm.Schema) (string, error) {
	s.mu.Lock()
	s.schemas = append(s.schemas, schema)
	s.mu.Unlock()
	return s.scriptedLLM.Generate(ctx, tier, messages, schema)
}

func (s *schemaCapturingLLM) schemaByName(name string) *llm.Schema {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, schema := range slices.Backward(s.schemas) {
		if schema.Name == name {
			return schema
		}
	}
	return nil
}

// newEdgeAttrEnv rebuilds the scripted scenario with the schema-capturing
// client so both prompts and response schemas are assertable.
func newEdgeAttrEnv(t *testing.T, mutate func(*Config)) (*scriptedEnv, *schemaCapturingLLM) {
	t.Helper()
	env := newScriptedEnv(t)
	rec := &schemaCapturingLLM{scriptedLLM: env.llm}
	cfg := env.baseConfig()
	if mutate != nil {
		mutate(cfg)
	}
	g, err := New(falkorStorageFor(env.root), rec, env.emb, nil, *cfg)
	requireNoError(t, err)
	env.wire(g)
	env.g = g
	return env, rec
}

// attrCall returns the recorded call carrying the named schema.
func attrCall(t *testing.T, env *scriptedEnv, schema string) llmCall {
	t.Helper()
	for _, call := range env.llm.callList() {
		if call.Schema == schema {
			return call
		}
	}
	t.Fatalf("no LLM call carried schema %q; calls = %v", schema, env.llm.schemaOrder())
	return llmCall{}
}

func TestAddEpisodeEdgeAttributesNewEdge(t *testing.T) {
	t.Parallel()
	env, rec := newEdgeAttrEnv(t, withEdgeAttrTypes)
	env.llm.responses["ExtractedEntities"] = edgeAttrEntities
	env.llm.responses["ExtractedEdges"] = edgeAttrEngineerEdge
	env.llm.responses["EMPLOYED_BY"] = `{"role":"engineer","tools":["Go","Python"],"level":3}`
	env.llm.responses["EdgeTimestamps"] = `{"valid_at":"2026-01-20T00:00:00Z","invalid_at":""}`

	res, err := env.add()
	requireNoError(t, err)

	// A brand-new edge extracts attributes before its timestamps.
	wantOrder := []string{"ExtractedEntities", "ExtractedEdges", "EMPLOYED_BY", "EdgeTimestamps"}
	if got := env.llm.schemaOrder(); !slices.Equal(got, wantOrder) {
		t.Fatalf("LLM call order = %v, want %v", got, wantOrder)
	}
	call := attrCall(t, env, "EMPLOYED_BY")
	if call.Tier != llm.TierSmall {
		t.Fatalf("edge attributes served by tier %d, want the small tier", call.Tier)
	}
	// The prompt carries the fact, the episode reference time and the
	// (empty) existing attributes.
	for _, want := range []string{
		"Lin Zhao works at Acme Corp as an engineer",
		"2026-02-01T08:30:00.123456+00:00",
		"{}",
	} {
		if !strings.Contains(call.User, want) {
			t.Fatalf("edge-attribute prompt misses %q", want)
		}
	}
	// The response schema mirrors the descriptor set: declaration order,
	// types, descriptions, requiredness, nullability and default presence.
	schema := rec.schemaByName("EMPLOYED_BY")
	if schema == nil {
		t.Fatal("no EMPLOYED_BY schema was requested")
	}
	if schema.Description != "Employment relation between a person and an organization." {
		t.Fatalf("schema description = %q, want the edge-type description", schema.Description)
	}
	props := schema.Properties
	if len(props) != 3 || props[0].Name != "role" || props[1].Name != "tools" || props[2].Name != "level" {
		t.Fatalf("schema properties = %+v, want role, tools, level in declaration order", props)
	}
	if props[0].Type != "string" || !props[0].Required || props[0].Nullable || props[0].Description != "job title the person holds" {
		t.Fatalf("role property = %+v, want a required non-nullable string with its description", props[0])
	}
	if props[1].Type != "array" || props[1].Items == nil || props[1].Items.Type != "string" || props[1].Required || !props[1].Nullable {
		t.Fatalf("tools property = %+v, want a nullable non-required string array", props[1])
	}
	if props[2].Type != "integer" || props[2].Required || !props[2].Nullable || !props[2].HasDefault || props[2].Default != int64(1) {
		t.Fatalf("level property = %+v, want a nullable defaulted non-required integer", props[2])
	}
	// Extracted values land on the returned edge in their pinned Go types.
	if len(res.Edges) != 1 {
		t.Fatalf("edges = %d, want the one extracted fact", len(res.Edges))
	}
	wantAttrs := models.Attributes{"role": "engineer", "tools": []string{"Go", "Python"}, "level": int64(3)}
	if !reflect.DeepEqual(res.Edges[0].Attributes, wantAttrs) {
		t.Fatalf("edge attributes = %v, want %v", res.Edges[0].Attributes, wantAttrs)
	}
	stored, ok := env.store.edges[res.Edges[0].UUID]
	if !ok {
		t.Fatal("the attributed edge was not persisted")
	}
	if !reflect.DeepEqual(stored.Attributes, wantAttrs) {
		t.Fatalf("stored edge attributes = %v, want %v", stored.Attributes, wantAttrs)
	}
}

func TestAddEpisodeEdgeAttributesDedupReplace(t *testing.T) {
	t.Parallel()
	env, _ := newEdgeAttrEnv(t, withEdgeAttrTypes)

	janFirst := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	personUUID := "cccc0000-0000-4000-8000-00000000000c"
	orgUUID := "dddd0000-0000-4000-8000-00000000000d"
	for _, node := range []models.EntityNode{
		{UUID: personUUID, GroupID: testGroupID, Name: "Lin Zhao", Labels: []string{"Entity"}, CreatedAt: janFirst},
		{UUID: orgUUID, GroupID: testGroupID, Name: "Acme Corp", Labels: []string{"Entity"}, CreatedAt: janFirst},
	} {
		env.queries.nameCandidates[normalizeNameExact(node.Name)] = []models.EntityNode{node}
	}
	storedEdge := models.EntityEdge{
		UUID: "eeee0000-0000-4000-8000-00000000000e", GroupID: testGroupID,
		SourceNodeUUID: personUUID, TargetNodeUUID: orgUUID,
		Name: "EMPLOYED_BY", Fact: "Lin Zhao works at Acme Corp as an intern",
		Episodes:   []string{"aaaa0000-0000-4000-8000-00000000000a"},
		Attributes: models.Attributes{"role": "intern", "level": int64(3)},
		ValidAt:    &janFirst, CreatedAt: janFirst,
	}
	env.store.edges[storedEdge.UUID] = storedEdge
	env.searcher.candidates = func(_ search.Method, _ search.Query, hasEndpointFilter bool) ([]search.Candidate, error) {
		if hasEndpointFilter {
			return []search.Candidate{{UUID: storedEdge.UUID, Score: 0.9}}, nil
		}
		return nil, nil
	}
	env.llm.responses["ExtractedEntities"] = edgeAttrEntities
	env.llm.responses["ExtractedEdges"] = edgeAttrEngineerEdge
	env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[0],"contradicted_facts":[]}`
	env.llm.responses["EMPLOYED_BY"] = `{"role":"engineer"}`
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`

	res, err := env.add()
	requireNoError(t, err)

	// Dedupe first, then the attribute call over the stored edge; the
	// duplicated edge keeps its bounds, so no timestamps call follows (the
	// stored endpoint nodes carry no new facts, so their summaries refresh
	// last).
	wantOrder := []string{"ExtractedEntities", "ExtractedEdges", "EdgeDuplicate", "EMPLOYED_BY", "SummarizedEntities"}
	if got := env.llm.schemaOrder(); !slices.Equal(got, wantOrder) {
		t.Fatalf("LLM call order = %v, want %v", got, wantOrder)
	}
	call := attrCall(t, env, "EMPLOYED_BY")
	if call.Tier != llm.TierSmall {
		t.Fatalf("edge attributes served by tier %d, want the small tier", call.Tier)
	}
	// Stored attributes reach the prompt as existing values, keyed in
	// sorted order, alongside the resolved (stored) fact.
	for _, want := range []string{`{"level": 3, "role": "intern"}`, "Lin Zhao works at Acme Corp as an intern"} {
		if !strings.Contains(call.User, want) {
			t.Fatalf("edge-attribute prompt misses %q", want)
		}
	}
	// Replace semantics: the omitted level is dropped, role is replaced.
	var resolved models.EntityEdge
	for _, edge := range res.Edges {
		if edge.UUID == storedEdge.UUID {
			resolved = edge
		}
	}
	if resolved.UUID == "" {
		t.Fatal("the stored edge missing from the resolved set")
	}
	wantAttrs := models.Attributes{"role": "engineer"}
	if !reflect.DeepEqual(resolved.Attributes, wantAttrs) {
		t.Fatalf("resolved attributes = %v, want %v", resolved.Attributes, wantAttrs)
	}
	if saved := env.store.edges[storedEdge.UUID]; !reflect.DeepEqual(saved.Attributes, wantAttrs) {
		t.Fatalf("stored edge attributes = %v, want %v", saved.Attributes, wantAttrs)
	}
}

func TestAddEpisodeEdgeAttributesNoFieldSetClears(t *testing.T) {
	t.Parallel()
	// Same duplicate scenario without CustomEdgeTypes: the stored edge's
	// attributes must clear and no attribute call may fire.
	env, _ := newEdgeAttrEnv(t, nil)
	janFirst := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	personUUID := "cccc0000-0000-4000-8000-00000000000c"
	orgUUID := "dddd0000-0000-4000-8000-00000000000d"
	for _, node := range []models.EntityNode{
		{UUID: personUUID, GroupID: testGroupID, Name: "Lin Zhao", Labels: []string{"Entity"}, CreatedAt: janFirst},
		{UUID: orgUUID, GroupID: testGroupID, Name: "Acme Corp", Labels: []string{"Entity"}, CreatedAt: janFirst},
	} {
		env.queries.nameCandidates[normalizeNameExact(node.Name)] = []models.EntityNode{node}
	}
	storedEdge := models.EntityEdge{
		UUID: "eeee0000-0000-4000-8000-00000000000e", GroupID: testGroupID,
		SourceNodeUUID: personUUID, TargetNodeUUID: orgUUID,
		Name: "EMPLOYED_BY", Fact: "Lin Zhao works at Acme Corp as an intern",
		Episodes:   []string{"aaaa0000-0000-4000-8000-00000000000a"},
		Attributes: models.Attributes{"role": "intern"},
		ValidAt:    &janFirst, CreatedAt: janFirst,
	}
	env.store.edges[storedEdge.UUID] = storedEdge
	env.searcher.candidates = func(_ search.Method, _ search.Query, hasEndpointFilter bool) ([]search.Candidate, error) {
		if hasEndpointFilter {
			return []search.Candidate{{UUID: storedEdge.UUID, Score: 0.9}}, nil
		}
		return nil, nil
	}
	env.llm.responses["ExtractedEntities"] = edgeAttrEntities
	env.llm.responses["ExtractedEdges"] = edgeAttrEngineerEdge
	env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[0],"contradicted_facts":[]}`
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`

	res, err := env.add()
	requireNoError(t, err)
	wantOrder := []string{"ExtractedEntities", "ExtractedEdges", "EdgeDuplicate", "SummarizedEntities"}
	if got := env.llm.schemaOrder(); !slices.Equal(got, wantOrder) {
		t.Fatalf("LLM call order = %v, want %v with no attribute call", got, wantOrder)
	}
	for _, edge := range res.Edges {
		if edge.UUID == storedEdge.UUID && len(edge.Attributes) != 0 {
			t.Fatalf("duplicate without a field set kept attributes %v; they must clear", edge.Attributes)
		}
	}
	if saved := env.store.edges[storedEdge.UUID]; len(saved.Attributes) != 0 {
		t.Fatalf("stored duplicate kept attributes %v; they must clear", saved.Attributes)
	}
}

func TestAddEpisodeEdgeAttributesInvalidValues(t *testing.T) {
	// The new-edge path exercises the descriptor validation the node path
	// defines: type mismatches and nulls on non-nullable fields fail the
	// add; unknown keys pass through per the upstream extra-ignore rule.
	scenario := func(t *testing.T, response string) (*AddEpisodeResult, error) {
		t.Helper()
		env, _ := newEdgeAttrEnv(t, withEdgeAttrTypes)
		env.llm.responses["ExtractedEntities"] = edgeAttrEntities
		env.llm.responses["ExtractedEdges"] = edgeAttrEngineerEdge
		env.llm.responses["EMPLOYED_BY"] = response
		env.llm.responses["EdgeTimestamps"] = `{"valid_at":"2026-01-20T00:00:00Z","invalid_at":""}`
		return env.add()
	}

	t.Run("wrong_type_fails", func(t *testing.T) {
		t.Parallel()
		_, err := scenario(t, `{"role":5}`)
		ge := requireValidationError(t, err)
		if !strings.Contains(ge.Error(), "role") {
			t.Fatalf("error must name the offending field: %v", err)
		}
	})

	t.Run("null_for_nonnullable_fails", func(t *testing.T) {
		t.Parallel()
		_, err := scenario(t, `{"role":null}`)
		ge := requireValidationError(t, err)
		if !strings.Contains(ge.Error(), "role") {
			t.Fatalf("error must name the offending field: %v", err)
		}
	})

	t.Run("unknown_key_is_kept", func(t *testing.T) {
		t.Parallel()
		res, err := scenario(t, `{"role":"engineer","bogus":"kept"}`)
		requireNoError(t, err)
		want := models.Attributes{"role": "engineer", "bogus": "kept"}
		if !reflect.DeepEqual(res.Edges[0].Attributes, want) {
			t.Fatalf("edge attributes = %v, want the unknown key retained: %v", res.Edges[0].Attributes, want)
		}
	})
}

func TestBulkEdgeAttributes(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t, withConfig(withEdgeAttrTypes))
	env.llm.responses["CombinedExtraction"] = `{"extracted_entities":[
		{"name":"Lin Zhao","entity_type_id":0},
		{"name":"Acme Corp","entity_type_id":0}],
		"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Acme Corp","relation_type":"EMPLOYED_BY","fact":"Lin Zhao works at Acme Corp as an engineer","episode_indices":[0]}]}`
	env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
	env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
	env.llm.responses["EMPLOYED_BY"] = `{"role":"engineer","tools":["Go"]}`

	res, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("employment content"))
	requireNoError(t, err)
	if len(res.Edges) != 1 {
		t.Fatalf("edges = %d, want the one extracted fact", len(res.Edges))
	}
	wantAttrs := models.Attributes{"role": "engineer", "tools": []string{"Go"}}
	if !reflect.DeepEqual(res.Edges[0].Attributes, wantAttrs) {
		t.Fatalf("bulk edge attributes = %v, want %v", res.Edges[0].Attributes, wantAttrs)
	}
	call := attrCall(t, env, "EMPLOYED_BY")
	if call.Tier != llm.TierSmall {
		t.Fatalf("edge attributes served by tier %d, want the small tier", call.Tier)
	}
	if saved := env.store.edges[res.Edges[0].UUID]; !reflect.DeepEqual(saved.Attributes, wantAttrs) {
		t.Fatalf("stored bulk edge attributes = %v, want %v", saved.Attributes, wantAttrs)
	}
}

func TestNewCustomEdgeTypesValidation(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)

	t.Run("unsafe_label_rejected", func(t *testing.T) {
		t.Parallel()
		cfg := env.baseConfig()
		withEdgeAttrTypes(cfg)
		cfg.CustomEdgeTypes["9bad"] = []models.FieldDescriptor{{Name: "role", Type: models.FieldString}}
		_, err := New(falkorStorageFor(env.root), env.llm, env.emb, nil, *cfg)
		ge := requireValidationError(t, err)
		if !strings.Contains(ge.Error(), "9bad") {
			t.Fatalf("error must name the edge type: %v", err)
		}
	})

	t.Run("invalid_descriptors_rejected", func(t *testing.T) {
		t.Parallel()
		cfg := env.baseConfig()
		withEdgeAttrTypes(cfg)
		cfg.CustomEdgeTypes["EMPLOYED_BY"] = []models.FieldDescriptor{
			{Name: "role", Type: models.FieldString},
			{Name: "role", Type: models.FieldString},
		}
		_, err := New(falkorStorageFor(env.root), env.llm, env.emb, nil, *cfg)
		ge := requireValidationError(t, err)
		if !strings.Contains(ge.Error(), "EMPLOYED_BY") {
			t.Fatalf("error must name the edge type: %v", err)
		}
	})
}
