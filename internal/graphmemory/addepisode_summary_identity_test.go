package graphmemory

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/prompts"
)

type recordedSummaryPrompt struct {
	Schema string
	System string
	User   string
}

type summaryPromptRecorder struct {
	*scriptedLLM
	mu      sync.Mutex
	prompts []recordedSummaryPrompt
}

func (r *summaryPromptRecorder) Generate(ctx context.Context, tier llm.Tier, messages []llm.Message, schema *llm.Schema) (string, error) {
	if schema != nil && schema.Name == "SummarizedEntities" {
		prompt := recordedSummaryPrompt{Schema: schema.Name}
		if len(messages) > 0 {
			prompt.System = messages[0].Text
		}
		if len(messages) > 1 {
			prompt.User = messages[1].Text
		}
		r.mu.Lock()
		r.prompts = append(r.prompts, prompt)
		r.mu.Unlock()
	}
	return r.scriptedLLM.Generate(ctx, tier, messages, schema)
}

func (r *summaryPromptRecorder) summaryPrompts() []recordedSummaryPrompt {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]recordedSummaryPrompt, len(r.prompts))
	copy(out, r.prompts)
	return out
}

func installSummaryRecorder(env *scriptedEnv) *summaryPromptRecorder {
	rec := &summaryPromptRecorder{scriptedLLM: env.llm}
	env.g.gen = rec
	return rec
}

func sameNameEntities() (models.EntityNode, models.EntityNode) {
	created := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	return models.EntityNode{
		UUID:      "11111111-1111-4111-8111-111111111111",
		GroupID:   testGroupID,
		Name:      "Acme",
		Labels:    []string{"Entity"},
		CreatedAt: created,
	}, models.EntityNode{
		UUID:      "22222222-2222-4222-8222-222222222222",
		GroupID:   testGroupID,
		Name:      "ACME",
		Labels:    []string{"Entity"},
		CreatedAt: created,
	}
}

func TestAddEpisodeSummaryFlightsSeparateSameNameEntities(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	recorder := installSummaryRecorder(env)
	nodeA, nodeB := sameNameEntities()
	env.queries.similarity = func([]float32) []models.EntityNode {
		return []models.EntityNode{nodeA, nodeB}
	}
	env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[
		{"name":"Acme Holdings","entity_type_id":0,"episode_indices":[0]},
		{"name":"ACME Incorporated","entity_type_id":0,"episode_indices":[0]}]}`
	env.llm.responses["NodeResolutions"] = `{"entity_resolutions":[
		{"id":0,"name":"Acme Holdings","duplicate_candidate_id":0},
		{"id":1,"name":"ACME Incorporated","duplicate_candidate_id":1}]}`
	env.llm.responses["ExtractedEdges"] = `{"edges":[]}`
	env.llm.respond = func(call llmCall) (string, bool) {
		if call.Schema != "SummarizedEntities" {
			return "", false
		}
		hasA := strings.Contains(call.User, `"Acme"`)
		hasB := strings.Contains(call.User, `"ACME"`)
		switch {
		case hasA && !hasB:
			return `{"summaries":[{"name":"Acme","summary":"summary-A"}]}`, true
		case hasB && !hasA:
			return `{"summaries":[{"name":"ACME","summary":"summary-B"}]}`, true
		default:
			return `{"summaries":[{"name":"Acme","summary":"summary-A"},{"name":"ACME","summary":"summary-B"}]}`, true
		}
	}

	res, err := env.add()
	requireNoError(t, err)
	if got := len(recorder.summaryPrompts()); got != 2 {
		t.Fatalf("summary calls = %d, want one flight per colliding name (2)", got)
	}
	prompts := recorder.summaryPrompts()
	for _, prompt := range prompts {
		if strings.Contains(prompt.User, `"Acme"`) && strings.Contains(prompt.User, `"ACME"`) {
			t.Fatalf("a summary flight still carries both same-name entities: %s", prompt.User)
		}
	}
	summaryByUUID := make(map[string]string, len(res.Nodes))
	for _, node := range res.Nodes {
		summaryByUUID[node.UUID] = node.Summary
	}
	if got := summaryByUUID[nodeA.UUID]; got != "summary-A" {
		t.Fatalf("entity %s summary = %q, want its own summary-A", nodeA.UUID, got)
	}
	if got := summaryByUUID[nodeB.UUID]; got != "summary-B" {
		t.Fatalf("entity %s summary = %q, want its own summary-B", nodeB.UUID, got)
	}
	if got := env.store.entities[nodeA.UUID].Summary; got != "summary-A" {
		t.Fatalf("stored entity %s summary = %q, want summary-A", nodeA.UUID, got)
	}
	if got := env.store.entities[nodeB.UUID].Summary; got != "summary-B" {
		t.Fatalf("stored entity %s summary = %q, want summary-B", nodeB.UUID, got)
	}
}

func TestAddEpisodeOrdinarySummaryFlightsKeepPromptShape(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	recorder := installSummaryRecorder(env)
	env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[
		{"name":"Alpha","entity_type_id":0,"episode_indices":[0]},
		{"name":"Beta","entity_type_id":0,"episode_indices":[0]}]}`
	env.llm.responses["ExtractedEdges"] = `{"edges":[]}`
	env.llm.respond = func(call llmCall) (string, bool) {
		if call.Schema != "SummarizedEntities" {
			return "", false
		}
		// Reversed response order: each summary must still land on the
		// entity its name identifies.
		return `{"summaries":[{"name":"Beta","summary":"beta summary"},{"name":"Alpha","summary":"alpha summary"}]}`, true
	}

	res, err := env.add()
	requireNoError(t, err)
	promptsRecorded := recorder.summaryPrompts()
	if len(promptsRecorded) != 1 {
		t.Fatalf("summary calls = %d, want one flight for ordinary unique names", len(promptsRecorded))
	}
	req := env.request()
	wantSystem, wantUser, err := prompts.RenderSummariesBatch(prompts.SummariesBatchInput{
		PreviousEpisodes: episodeRefs(nil),
		EpisodeContent:   req.Content,
		Entities: []prompts.SummaryEntity{
			{Name: "Alpha"},
			{Name: "Beta"},
		},
	})
	requireNoError(t, err)
	if promptsRecorded[0].System != wantSystem || promptsRecorded[0].User != wantUser {
		t.Fatalf("ordinary summary prompt bytes changed:\n got system=%q\nwant system=%q\n got user=%q\nwant user=%q",
			promptsRecorded[0].System, wantSystem, promptsRecorded[0].User, wantUser)
	}
	summaryByName := make(map[string]string, len(res.Nodes))
	for _, node := range res.Nodes {
		summaryByName[node.Name] = node.Summary
	}
	if summaryByName["Alpha"] != "alpha summary" || summaryByName["Beta"] != "beta summary" {
		t.Fatalf("summaries = %v, want each entity to receive its own summary", summaryByName)
	}
}

func TestAddEpisodeSummaryShortcutPreserved(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	recorder := installSummaryRecorder(env)
	created := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	shortNode := models.EntityNode{
		UUID:      "33333333-3333-4333-8333-333333333333",
		GroupID:   testGroupID,
		Name:      "Short",
		Summary:   "existing short summary",
		Labels:    []string{"Entity"},
		CreatedAt: created,
	}
	env.queries.nameCandidates[normalizeNameExact("Short")] = []models.EntityNode{shortNode}
	env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[
		{"name":"Short","entity_type_id":0,"episode_indices":[0]},
		{"name":"Empty","entity_type_id":0,"episode_indices":[0]}]}`
	env.llm.responses["ExtractedEdges"] = `{"edges":[]}`
	env.llm.respond = func(call llmCall) (string, bool) {
		if call.Schema != "SummarizedEntities" {
			return "", false
		}
		return `{"summaries":[{"name":"Empty","summary":"new summary"}]}`, true
	}

	res, err := env.add()
	requireNoError(t, err)
	recorded := recorder.summaryPrompts()
	if len(recorded) != 1 {
		t.Fatalf("summary calls = %d, want one flight for the single non-shortcut node", len(recorded))
	}
	if strings.Contains(recorded[0].User, `"Short"`) {
		t.Fatalf("shortcut node leaked into the summary prompt: %s", recorded[0].User)
	}
	summaryByName := make(map[string]string, len(res.Nodes))
	for _, node := range res.Nodes {
		summaryByName[node.Name] = node.Summary
	}
	if summaryByName["Short"] != "existing short summary" {
		t.Fatalf("shortcut summary = %q, want unchanged", summaryByName["Short"])
	}
	if summaryByName["Empty"] != "new summary" {
		t.Fatalf("LLM summary = %q, want new summary", summaryByName["Empty"])
	}
}

func TestAddEpisodeSummaryFlightsKeepSizeCapAndConcurrency(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t, withConfig(func(c *Config) {
		c.MaxCoroutines = 2
	}))
	var entities strings.Builder
	entities.WriteString(`{"extracted_entities":[`)
	for i := range 61 {
		if i > 0 {
			entities.WriteString(",")
		}
		fmt.Fprintf(&entities, `{"name":"Entity %02d","entity_type_id":0,"episode_indices":[0]}`, i)
	}
	entities.WriteString(`]}`)
	env.llm.responses["ExtractedEntities"] = entities.String()
	env.llm.responses["ExtractedEdges"] = `{"edges":[]}`
	env.llm.gateSchema = "SummarizedEntities"
	env.llm.gateCount = 2
	env.llm.respond = func(call llmCall) (string, bool) {
		if call.Schema != "SummarizedEntities" {
			return "", false
		}
		return `{"summaries":[]}`, true
	}

	res, err := env.add()
	requireNoError(t, err)
	if len(res.Nodes) != 61 {
		t.Fatalf("nodes = %d, want 61", len(res.Nodes))
	}
	summaryCalls := 0
	for _, call := range env.llm.callList() {
		if call.Schema == "SummarizedEntities" {
			summaryCalls++
		}
	}
	if summaryCalls != 3 {
		t.Fatalf("summary calls = %d, want 3 flights of at most %d entities", summaryCalls, summaryFlightSize)
	}
	if peak := env.llm.peakInFlight(); peak < 2 || peak > 2 {
		t.Fatalf("summary LLM concurrency peak = %d, want it capped at 2", peak)
	}
}
