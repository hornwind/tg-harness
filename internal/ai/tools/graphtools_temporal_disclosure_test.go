package tools

import (
	"context"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// disclosureSeams satisfies every graphtools.Deps seam with no-op methods:
// registration only checks the seams are non-nil and no method ever runs,
// so the snapshot test involves no engine, service, or LLM.
type disclosureSeams struct{}

func (disclosureSeams) Submit(context.Context, memory.SubmitRequest) memory.SubmitResult {
	return memory.SubmitResult{}
}
func (disclosureSeams) BeginCall() error { return nil }
func (disclosureSeams) EndCall()         {}
func (disclosureSeams) OpContext() context.Context {
	return context.Background()
}
func (disclosureSeams) SearchNodes(context.Context, string, string) (string, error) {
	return "", nil
}
func (disclosureSeams) SearchMemoryFacts(context.Context, string, string, *memory.FactSearchTemporal) (string, error) {
	return "", nil
}
func (disclosureSeams) ListEpisodes(context.Context, string, *int, *memory.EpisodeWindow) (string, error) {
	return "", nil
}
func (disclosureSeams) DeleteEntityEdge(context.Context, int64, string) (int, error) {
	return 0, nil
}
func (disclosureSeams) DeleteEntityNode(context.Context, int64, string) (int, error) {
	return 0, nil
}
func (disclosureSeams) GetEpisodeEntities(context.Context, int64, []string) (graphmemory.EpisodeContents, error) {
	return graphmemory.EpisodeContents{}, nil
}
func (disclosureSeams) DeleteEpisode(context.Context, int64, string) (graphmemory.ScopedEpisodeRemovalResult, error) {
	return graphmemory.ScopedEpisodeRemovalResult{}, nil
}
func (disclosureSeams) AddTriplet(context.Context, int64, memory.TripletRequest) (graphmemory.ScopedTripletResult, error) {
	return graphmemory.ScopedTripletResult{}, nil
}

// TestTemporalSchemasInExecutorSnapshot pins the startup-snapshot emission
// path: after the graph tools are registered into a real executor, the
// GetToolSchemas array — the same array startup visibility and deferred
// disclosure read — serves search_memory_facts with the eight optional
// temporal parameters. Binding the registration is the point: building the
// executor alone leaves an empty graph roster, and the exactly-once found
// assertion below fails then, so the test cannot pass vacuously.
func TestTemporalSchemasInExecutorSnapshot(t *testing.T) {
	startupConfig(t, config.ToolSearchConfig{Enabled: false})
	toolsearch.SetActive(nil)
	te, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err)
	t.Cleanup(func() { toolsearch.SetActive(nil) })
	t.Cleanup(func() { _ = te.Close() })
	for _, name := range graphtools.ToolNames() {
		t.Cleanup(func() { _ = te.RemoveTool(name) })
	}

	deps := graphtools.Deps{
		Submitter:           disclosureSeams{},
		Lifecycle:           disclosureSeams{},
		NodeSearcher:        disclosureSeams{},
		FactSearcher:        disclosureSeams{},
		EpisodeLister:       disclosureSeams{},
		EdgeDeleter:         disclosureSeams{},
		NodeDeleter:         disclosureSeams{},
		EpisodeEntityReader: disclosureSeams{},
		EpisodeDeleter:      disclosureSeams{},
		TripletAdder:        disclosureSeams{},
		ResultCaps:          graphtools.ResultCaps{NodeCap: 10, FactsCap: 20, ResultBudgetBytes: 16 * 1024},
		Limits: config.GraphMemoryToolLimitsConfig{
			MaxRawArgsBytes:           16 * 1024,
			MaxNameBytes:              512,
			MaxTextBytes:              16 * 1024,
			MaxSourceDescriptionBytes: 512,
			MaxQueryBytes:             512,
		},
		EpisodeLimits: graphtools.EpisodeLimits{Default: 10, Max: 50},
	}
	require.NoError(t, graphtools.RegisterTools(
		func(tool graphtools.Tool) error { return te.RegisterTool(tool) },
		deps,
	))

	schemas := te.GetToolSchemas()
	matches := 0
	var params map[string]any
	for _, schema := range schemas {
		if schema.Function == nil || schema.Function.Name != graphtools.ToolNameSearchMemoryFacts {
			continue
		}
		matches++
		var ok bool
		params, ok = schema.Function.Parameters.(map[string]any)
		require.True(t, ok, "the snapshot schema parameters must be a map literal")
	}
	require.Equal(t, 1, matches,
		"search_memory_facts must appear exactly once in the executor snapshot; an unregistered graph roster fails here")

	props, ok := params["properties"].(map[string]any)
	require.True(t, ok)
	wantTypes := map[string]string{
		"valid_at_after":      "string",
		"valid_at_before":     "string",
		"invalid_at_after":    "string",
		"invalid_at_before":   "string",
		"created_at_after":    "string",
		"created_at_before":   "string",
		"as_of":               "string",
		"include_invalidated": "boolean",
	}
	for name, want := range wantTypes {
		prop, ok := props[name].(map[string]any)
		require.True(t, ok, "the snapshot must declare parameter %s", name)
		assert.Equal(t, want, prop["type"], "snapshot parameter %s", name)
	}
	require.Contains(t, props, "query", "the required query parameter stays declared in the snapshot")
	assert.Equal(t, []string{"query"}, params["required"], "every temporal parameter stays optional in the snapshot")
	assert.Equal(t, false, params["additionalProperties"], "additionalProperties stays false in the snapshot")
}
