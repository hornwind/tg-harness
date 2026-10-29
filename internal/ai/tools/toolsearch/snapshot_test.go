package toolsearch

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestSnapshotImmuneToRegistryMutation(t *testing.T) {
	params := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"nested": map[string]any{
				"type":     "object",
				"required": []any{"deep_field"},
			},
		},
		"required": []any{"top_field"},
	}
	view := newFakeRegistryView(ftool("mcp_mut_x", "original description", params))
	set := Finalize(enabledCfg(), DeriveCandidates(view, enabledCfg()), ResolvedSummaries{"mcp_mut_x": "summary"}, nil)
	require.NotNil(t, set)

	frozen, ok := set.SnapshotDoc("mcp_mut_x")
	require.True(t, ok)

	// Mutate every registry-held map and slice the snapshot was copied from.
	props := params["properties"].(map[string]any)
	nested := props["nested"].(map[string]any)
	nested["required"] = []any{"MUTATED"}
	delete(props, "nested")
	params["required"].([]any)[0] = "MUTATED_TOP"
	params["type"] = "mutated"

	after, ok := set.SnapshotDoc("mcp_mut_x")
	require.True(t, ok)
	assert.Equal(t, frozen, after)
	stillNested := after.Parameters["properties"].(map[string]any)["nested"].(map[string]any)
	assert.Equal(t, []any{"deep_field"}, stillNested["required"])
	assert.Equal(t, []any{"top_field"}, after.Parameters["required"])
	assert.Equal(t, "object", after.Parameters["type"])

	// Mutating a returned copy must not leak into later reads.
	after.Parameters["properties"] = map[string]any{"injected": true}
	after.Parameters["required"] = []any{"INJECTED"}

	final, ok := set.SnapshotDoc("mcp_mut_x")
	require.True(t, ok)
	assert.Equal(t, frozen, final)
	// Pin the read copy against ground truth rather than value equality:
	// if Get returned aliases of the mutated map, "properties" would hold
	// the injected key and "required" the injected name.
	readProps := final.Parameters["properties"].(map[string]any)
	assert.NotContains(t, readProps, "injected")
	assert.Equal(t, []any{"top_field"}, final.Parameters["required"])
}

func TestSnapshotFactoryCandidatesMaterialized(t *testing.T) {
	view := newFakeRegistryView(ftool("mcp_eager_x", "eager description", simpleSchema))
	view.registerFactory("mcp_lazy_ok", func() (fakeTool, error) {
		return ftool("mcp_lazy_ok", "lazy description", simpleSchema), nil
	})
	view.registerFactory("mcp_lazy_bad", func() (fakeTool, error) {
		return fakeTool{}, fmt.Errorf("dependency unavailable")
	})

	// The succeeding factory is materialized into a candidate; the failing
	// factory is skipped with a warning and its tool stays eager.
	cands := DeriveCandidates(view, enabledCfg())
	assert.Equal(t, []string{"mcp_eager_x", "mcp_lazy_ok"}, candidateNames(cands))

	set := Finalize(enabledCfg(), cands, ResolvedSummaries{}, nil)
	require.NotNil(t, set)
	assert.True(t, set.IsDeferred("mcp_eager_x"))
	assert.True(t, set.IsDeferred("mcp_lazy_ok"))
	assert.False(t, set.IsDeferred("mcp_lazy_bad"))

	meta, ok := set.SnapshotDoc("mcp_lazy_ok")
	require.True(t, ok)
	assert.Equal(t, "lazy description", meta.Description)
}
