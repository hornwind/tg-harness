package toolsearch

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"
)

// fakeTool carries one registered tool's disclosure metadata.
type fakeTool struct {
	name        string
	description string
	params      map[string]any
}

func ftool(name, description string, params map[string]any) fakeTool {
	return fakeTool{name: name, description: description, params: params}
}

// fakeToolView adapts fakeTool to ToolView.
type fakeToolView struct{ tool fakeTool }

func (v fakeToolView) Description() string { return v.tool.description }

func (v fakeToolView) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        v.tool.name,
			Description: v.tool.description,
			Parameters:  v.tool.params,
		},
	}
}

// fakeRegistryView models the registry surface: eagerly registered tools
// plus lazy factories. GetOpenAISchemas resolves every factory and skips
// failures exactly like the real registry; GetToolView materializes one
// name, invoking its factory on first use. ListTools lists every registered
// name, including factory-backed ones, so candidate derivation can see
// them before resolution.
type fakeRegistryView struct {
	tools     map[string]fakeTool
	factories map[string]func() (fakeTool, error)
}

func newFakeRegistryView(tools ...fakeTool) *fakeRegistryView {
	v := &fakeRegistryView{
		tools:     make(map[string]fakeTool, len(tools)),
		factories: make(map[string]func() (fakeTool, error)),
	}
	for _, tool := range tools {
		v.tools[tool.name] = tool
	}
	return v
}

func (v *fakeRegistryView) register(tool fakeTool) { v.tools[tool.name] = tool }

func (v *fakeRegistryView) registerFactory(name string, factory func() (fakeTool, error)) {
	v.factories[name] = factory
}

func (v *fakeRegistryView) ListTools() []string {
	names := make([]string, 0, len(v.tools)+len(v.factories))
	for name := range v.tools {
		names = append(names, name)
	}
	for name := range v.factories {
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}

func (v *fakeRegistryView) GetOpenAISchemas() []llms.Tool {
	for _, name := range v.ListTools() {
		if _, err := v.GetToolView(name); err != nil {
			// The registry skips factories that fail to resolve.
			continue
		}
	}
	names := make([]string, 0, len(v.tools))
	for name := range v.tools {
		names = append(names, name)
	}
	slices.Sort(names)
	schemas := make([]llms.Tool, 0, len(names))
	for _, name := range names {
		schemas = append(schemas, fakeToolView{tool: v.tools[name]}.GetOpenAISchema())
	}
	return schemas
}

func (v *fakeRegistryView) GetToolView(name string) (ToolView, error) {
	if tool, ok := v.tools[name]; ok {
		return fakeToolView{tool: tool}, nil
	}
	if factory, ok := v.factories[name]; ok {
		tool, err := factory()
		if err != nil {
			return nil, fmt.Errorf("factory failed for tool '%s': %w", name, err)
		}
		delete(v.factories, name)
		v.tools[name] = tool
		return fakeToolView{tool: tool}, nil
	}
	return nil, fmt.Errorf("tool not found: %s", name)
}

var simpleSchema = map[string]any{"type": "object"}

func enabledCfg() config.ToolSearchConfig {
	return config.ToolSearchConfig{Enabled: true}
}

func candidateNames(cands []CandidateMeta) []string {
	names := make([]string, 0, len(cands))
	for _, cand := range cands {
		names = append(names, cand.Name)
	}
	return names
}

func mustMarshalEntry(t *testing.T, entry any) []byte {
	t.Helper()
	data, err := json.Marshal(entry)
	require.NoError(t, err)
	return data
}

func TestFinalizeDisabledIsEmptyNoOp(t *testing.T) {
	view := newFakeRegistryView(ftool("mcp_a_b", "does things", simpleSchema))
	cfg := config.ToolSearchConfig{
		Enabled:       false,
		ExtraDeferred: []string{"mcp_a_b"},
	}

	assert.Nil(t, Finalize(cfg, DeriveCandidates(view, cfg), ResolvedSummaries{}, nil))

	// A disabled feature never publishes an active set, and publishing a
	// nil or empty set keeps it nil: disabled and empty-FINAL are the same
	// legacy no-op.
	t.Cleanup(func() { SetActive(nil) })
	SetActive(nil)
	assert.Nil(t, ActiveSet())
	SetActive(&DeferredSet{})
	assert.Nil(t, ActiveSet())
}

func TestFinalizeBothListedStaysEagerWithWarning(t *testing.T) {
	view := newFakeRegistryView(
		ftool("mcp_a_b", "does things", simpleSchema),
		ftool("cold_builtin", "curated", simpleSchema),
	)
	cfg := config.ToolSearchConfig{
		Enabled:       true,
		AlwaysEager:   []string{"mcp_a_b", "cold_builtin"},
		ExtraDeferred: []string{"mcp_a_b", "cold_builtin"},
	}

	cands := DeriveCandidates(view, cfg)
	assert.Empty(t, cands)
	assert.Nil(t, Finalize(cfg, cands, ResolvedSummaries{}, nil))

	// An unlisted candidate is unaffected by the both-listed pair.
	view.register(ftool("mcp_c_d", "other", simpleSchema))
	assert.Equal(t, []string{"mcp_c_d"}, candidateNames(DeriveCandidates(view, cfg)))
}

func TestFinalizeUnknownOverridesWarnIgnored(t *testing.T) {
	view := newFakeRegistryView(ftool("mcp_a_b", "does things", simpleSchema))
	cfg := config.ToolSearchConfig{
		Enabled:       true,
		AlwaysEager:   []string{"ghost_tool"},
		ExtraDeferred: []string{"phantom_tool"},
	}

	cands := DeriveCandidates(view, cfg)
	assert.Equal(t, []string{"mcp_a_b"}, candidateNames(cands))
	set := Finalize(cfg, cands, ResolvedSummaries{}, nil)
	require.NotNil(t, set)
	assert.True(t, set.IsDeferred("mcp_a_b"))
}

func TestFinalizeProtectedOverridesWarnStaysEager(t *testing.T) {
	for _, name := range neverDeferrableTools {
		t.Run(name, func(t *testing.T) {
			view := newFakeRegistryView(
				ftool(name, "protected surface", simpleSchema),
				ftool("mcp_ok_x", "fits", simpleSchema),
			)
			cfg := config.ToolSearchConfig{
				Enabled:       true,
				AlwaysEager:   []string{name},
				ExtraDeferred: []string{name},
			}

			cands := DeriveCandidates(view, cfg)
			assert.NotContains(t, candidateNames(cands), name)
			set := Finalize(cfg, cands, ResolvedSummaries{}, nil)
			require.NotNil(t, set)
			assert.False(t, set.IsDeferred(name))
			assert.True(t, set.IsDeferred("mcp_ok_x"))
		})
	}
}

func TestFinalizeMCPDisabledBuiltinOnlyActive(t *testing.T) {
	view := newFakeRegistryView(ftool("cold_builtin", "curated description", simpleSchema))
	cfg := config.ToolSearchConfig{
		Enabled:       true,
		ExtraDeferred: []string{"cold_builtin"},
	}

	set := Finalize(cfg, DeriveCandidates(view, cfg), ResolvedSummaries{"cold_builtin": "curated"}, nil)
	require.NotNil(t, set)
	assert.True(t, set.IsDeferred("cold_builtin"))
	assert.Equal(t, []string{"cold_builtin"}, set.Eligible(requeststate.ScopeMain))

	meta, ok := set.SnapshotDoc("cold_builtin")
	require.True(t, ok)
	assert.Equal(t, "curated description", meta.Description)
	assert.Equal(t, "curated", set.Summary("cold_builtin"))
}

func TestFinalizeSizeFallbackKeepsNative(t *testing.T) {
	smallSchema := map[string]any{
		"type":       "object",
		"properties": map[string]any{"path": map[string]any{"type": "string"}},
	}
	view := newFakeRegistryView(
		ftool("mcp_a_b", "small", smallSchema),
		ftool("mcp_c_d", strings.Repeat("H", 12000), simpleSchema),
	)

	set := Finalize(enabledCfg(), DeriveCandidates(view, enabledCfg()), ResolvedSummaries{"mcp_a_b": "ok", "mcp_c_d": "ok"}, nil)
	require.NotNil(t, set)
	assert.True(t, set.IsDeferred("mcp_a_b"))
	assert.False(t, set.IsDeferred("mcp_c_d"))
	assert.Equal(t, []string{"mcp_a_b"}, set.Eligible(requeststate.ScopeMain))
	_, ok := set.SnapshotDoc("mcp_c_d")
	assert.False(t, ok, "a size-fallbacked tool must not appear in any deferred view")

	t.Run("equality at the cap fits", func(t *testing.T) {
		solo := newFakeRegistryView(ftool("mcp_a_b", "small", smallSchema))
		detail := mustMarshalEntry(t, detailEntry{Name: "mcp_a_b", Description: "small", Parameters: smallSchema})
		cfg := config.ToolSearchConfig{Enabled: true, SchemaBudgetBytes: len(detail)}
		set := Finalize(cfg, DeriveCandidates(solo, cfg), ResolvedSummaries{"mcp_a_b": "ok"}, nil)
		require.NotNil(t, set)
		assert.True(t, set.IsDeferred("mcp_a_b"))
	})
}

func TestFinalizeSizeFallbackBoundaries(t *testing.T) {
	boundaryTool := ftool("mcp_b_x", "boundary tool", map[string]any{
		"type":       "object",
		"properties": map[string]any{"aVeryLongParameterName": map[string]any{"type": "string"}},
		"required":   []any{"aVeryLongParameterName"},
	})
	shortSummary := "resolved summary"
	longSummary := strings.Repeat("S", 300)

	detailOf := func(tool fakeTool) []byte {
		return mustMarshalEntry(t, detailEntry{Name: tool.name, Description: tool.description, Parameters: tool.params})
	}
	entryOf := func(tool fakeTool, summary string) []byte {
		return mustMarshalEntry(t, summaryEntry{Name: tool.name, Description: summary, Required: topLevelRequired(tool.params)})
	}

	t.Run("detailed one byte below cap fits", func(t *testing.T) {
		detail := detailOf(boundaryTool)
		cfg := config.ToolSearchConfig{Enabled: true, SchemaBudgetBytes: len(detail) + 1}
		set := Finalize(cfg, DeriveCandidates(newFakeRegistryView(boundaryTool), cfg), ResolvedSummaries{"mcp_b_x": shortSummary}, nil)
		require.NotNil(t, set)
		assert.True(t, set.IsDeferred("mcp_b_x"))
	})

	t.Run("detailed at cap fits", func(t *testing.T) {
		detail := detailOf(boundaryTool)
		cfg := config.ToolSearchConfig{Enabled: true, SchemaBudgetBytes: len(detail)}
		set := Finalize(cfg, DeriveCandidates(newFakeRegistryView(boundaryTool), cfg), ResolvedSummaries{"mcp_b_x": shortSummary}, nil)
		require.NotNil(t, set)
		assert.True(t, set.IsDeferred("mcp_b_x"))
	})

	t.Run("detailed one byte over is eager", func(t *testing.T) {
		detail := detailOf(boundaryTool)
		cfg := config.ToolSearchConfig{Enabled: true, SchemaBudgetBytes: len(detail) - 1}
		assert.Nil(t, Finalize(cfg, DeriveCandidates(newFakeRegistryView(boundaryTool), cfg), ResolvedSummaries{"mcp_b_x": shortSummary}, nil))
	})

	t.Run("summary entry at capacity exactly fits", func(t *testing.T) {
		entry := entryOf(boundaryTool, longSummary)
		cfg := config.ToolSearchConfig{
			Enabled:                 true,
			SearchResultBudgetBytes: envelopeReserve() + len(entry),
		}
		set := Finalize(cfg, DeriveCandidates(newFakeRegistryView(boundaryTool), cfg), ResolvedSummaries{"mcp_b_x": longSummary}, nil)
		require.NotNil(t, set)
		assert.True(t, set.IsDeferred("mcp_b_x"))
	})

	t.Run("summary entry one byte over is eager", func(t *testing.T) {
		entry := entryOf(boundaryTool, longSummary)
		cfg := config.ToolSearchConfig{
			Enabled:                 true,
			SearchResultBudgetBytes: envelopeReserve() + len(entry) - 1,
		}
		assert.Nil(t, Finalize(cfg, DeriveCandidates(newFakeRegistryView(boundaryTool), cfg), ResolvedSummaries{"mcp_b_x": longSummary}, nil))
	})

	t.Run("multibyte description is measured in utf8 bytes", func(t *testing.T) {
		cjk := ftool("mcp_b_u", strings.Repeat("写", 200), simpleSchema)
		detail := detailOf(cjk)
		// 200 code points inflate to 600 raw bytes, plus envelope keys: a
		// code-point-based measure would compute less than half of this.
		assert.Greater(t, len(detail), 3*200)

		fits := config.ToolSearchConfig{Enabled: true, SchemaBudgetBytes: len(detail)}
		set := Finalize(fits, DeriveCandidates(newFakeRegistryView(cjk), fits), ResolvedSummaries{"mcp_b_u": shortSummary}, nil)
		require.NotNil(t, set)
		assert.True(t, set.IsDeferred("mcp_b_u"))

		over := config.ToolSearchConfig{Enabled: true, SchemaBudgetBytes: len(detail) - 1}
		assert.Nil(t, Finalize(over, DeriveCandidates(newFakeRegistryView(cjk), over), ResolvedSummaries{"mcp_b_u": shortSummary}, nil))
	})

	t.Run("html escaping inflates the marshaled byte count", func(t *testing.T) {
		marked := ftool("mcp_b_h", strings.Repeat(`<>&"\`, 80), simpleSchema)
		detail := detailOf(marked)
		// json.Marshal escapes <, >, & as six-byte \u sequences and both
		// quote kinds as two bytes, so the marshaled form is several times
		// the raw rune count.
		assert.Greater(t, len(detail), 3*len(marked.description))

		fits := config.ToolSearchConfig{Enabled: true, SchemaBudgetBytes: len(detail)}
		set := Finalize(fits, DeriveCandidates(newFakeRegistryView(marked), fits), ResolvedSummaries{"mcp_b_h": shortSummary}, nil)
		require.NotNil(t, set)
		assert.True(t, set.IsDeferred("mcp_b_h"))

		over := config.ToolSearchConfig{Enabled: true, SchemaBudgetBytes: len(detail) - 1}
		assert.Nil(t, Finalize(over, DeriveCandidates(newFakeRegistryView(marked), over), ResolvedSummaries{"mcp_b_h": shortSummary}, nil))
	})
}

func TestFinalizeAllFallbackIsNoOp(t *testing.T) {
	view := newFakeRegistryView(
		ftool("mcp_a_b", strings.Repeat("H", 6000), simpleSchema),
		ftool("mcp_c_d", strings.Repeat("H", 6000), simpleSchema),
	)
	cfg := config.ToolSearchConfig{Enabled: true, SchemaBudgetBytes: 100}

	// Every candidate falls back to native eager availability: FINAL is
	// empty, so no pair is registered and the feature is a full no-op.
	assert.Nil(t, Finalize(cfg, DeriveCandidates(view, cfg), ResolvedSummaries{}, nil))
}

func TestFinalizeGeneratedSummaryCanPushOverBudget(t *testing.T) {
	tool := ftool("mcp_g_x", "short original", simpleSchema)
	longSummary := strings.Repeat("G", 400)
	detail := mustMarshalEntry(t, detailEntry{Name: tool.name, Description: tool.description, Parameters: tool.params})
	shortEntry := mustMarshalEntry(t, summaryEntry{Name: tool.name, Description: "short original", Required: topLevelRequired(tool.params)})
	longEntry := mustMarshalEntry(t, summaryEntry{Name: tool.name, Description: longSummary, Required: topLevelRequired(tool.params)})

	capacity := len(longEntry) - 1
	cfg := config.ToolSearchConfig{
		Enabled:                 true,
		SearchResultBudgetBytes: envelopeReserve() + capacity,
	}
	// Provable precondition: both the complete detail entry and the short
	// summary fit the capacity, so only a summary measured AFTER resolution
	// can push the candidate out.
	require.LessOrEqual(t, len(detail), capacity)
	require.LessOrEqual(t, len(shortEntry), capacity)

	withShort := Finalize(cfg, DeriveCandidates(newFakeRegistryView(tool), cfg), ResolvedSummaries{"mcp_g_x": "short original"}, nil)
	require.NotNil(t, withShort)
	assert.True(t, withShort.IsDeferred("mcp_g_x"))
	assert.Equal(t, "short original", withShort.Summary("mcp_g_x"))

	withLong := Finalize(cfg, DeriveCandidates(newFakeRegistryView(tool), cfg), ResolvedSummaries{"mcp_g_x": longSummary}, nil)
	assert.Nil(t, withLong, "a generated summary larger than the resolved-summary bound must keep the candidate eager")
}

func TestEnvelopeReserveDerivedFromRealSerializer(t *testing.T) {
	reserve := envelopeReserve()
	require.Positive(t, reserve)

	var lengths []int
	for _, message := range []string{searchMsgNoMatch, searchMsgOmitted, ""} {
		env := searchResultEnvelope{
			OK:           true,
			Tools:        []any{},
			HasMore:      false,
			OmittedCount: math.MaxInt64,
			Message:      message,
		}
		data := mustMarshalEntry(t, env)
		assert.Contains(t, string(data), `"tools":[]`, "an empty tools array must serialize as [] and not null")
		lengths = append(lengths, len(data))
	}
	assert.Equal(t, slices.Max(lengths), reserve)
}

func TestFinalizeResultBudgetAtOrBelowRRestoresDefault(t *testing.T) {
	tool := ftool("mcp_r_x", "fits the default budget", simpleSchema)
	reserve := envelopeReserve()

	for _, budget := range []int{reserve - 10, reserve - 1, reserve} {
		t.Run(fmt.Sprintf("budget %d", budget), func(t *testing.T) {
			cfg := config.ToolSearchConfig{
				Enabled:                 true,
				SearchResultBudgetBytes: budget,
			}
			// The default is restored, so the small candidate is deferred
			// instead of silently failing on a zero capacity.
			set := Finalize(cfg, DeriveCandidates(newFakeRegistryView(tool), cfg), ResolvedSummaries{"mcp_r_x": "ok"}, nil)
			require.NotNil(t, set)
			assert.True(t, set.IsDeferred("mcp_r_x"))
			assert.Equal(t, config.DefaultToolSearchConfig().SearchResultBudgetBytes, set.EffectiveResultBudget(),
				"the restored default must be stored as the set's effective result budget")
		})
	}
}

func TestFinalizeSmallResultBudgetHonoredViaFallback(t *testing.T) {
	tool := ftool("mcp_s_x", "small tool", simpleSchema)
	entry := mustMarshalEntry(t, summaryEntry{Name: tool.name, Description: "ok", Required: topLevelRequired(tool.params)})

	cfg := config.ToolSearchConfig{
		Enabled:                 true,
		SearchResultBudgetBytes: envelopeReserve() + 10,
	}
	require.Greater(t, len(entry), 10)

	// The small positive budget is valid and honored, not replaced: the
	// candidate cannot fit and stays eager, producing an empty FINAL.
	assert.Nil(t, Finalize(cfg, DeriveCandidates(newFakeRegistryView(tool), cfg), ResolvedSummaries{"mcp_s_x": "ok"}, nil))

	// Control: the same candidate is deferred under the default budget.
	set := Finalize(enabledCfg(), DeriveCandidates(newFakeRegistryView(tool), enabledCfg()), ResolvedSummaries{"mcp_s_x": "ok"}, nil)
	require.NotNil(t, set)
	assert.True(t, set.IsDeferred("mcp_s_x"))
}

// sizeFallbackWarnMessage mirrors the warnSizeFallback message so the
// log-capture test fails loudly if the line drifts.
const sizeFallbackWarnMessage = "deferred candidate stays natively eager: disclosure does not fit the byte budgets"

// TestFinalizeSizeFallbackLogsConfiguredBudgets pins the size-fallback
// warning's budget fields: the configured budgets are logged alongside the
// derived caps, and the restore case still shows the configured result
// budget, not the restored default. No t.Parallel: the observer swaps the
// logging singleton.
func TestFinalizeSizeFallbackLogsConfiguredBudgets(t *testing.T) {
	const cfgSchemaBudget = 100
	oversized := ftool("mcp_l_x", strings.Repeat("H", 12000), simpleSchema)

	// fallbackFields finalizes the oversized candidate alone and returns the
	// context map of its single size-fallback warning.
	fallbackFields := func(t *testing.T, cfg config.ToolSearchConfig) map[string]any {
		t.Helper()
		logs := captureToolSearchLogs(t)
		assert.Nil(t, Finalize(cfg, DeriveCandidates(newFakeRegistryView(oversized), cfg), ResolvedSummaries{"mcp_l_x": "ok"}, nil))
		entries := logs.FilterMessage(sizeFallbackWarnMessage).FilterLevelExact(zapcore.WarnLevel).All()
		require.Len(t, entries, 1)
		return entries[0].ContextMap()
	}

	t.Run("honored budgets log configured and derived values", func(t *testing.T) {
		cfg := config.ToolSearchConfig{
			Enabled:                 true,
			SearchResultBudgetBytes: 60000,
			SchemaBudgetBytes:       cfgSchemaBudget,
		}
		fields := fallbackFields(t, cfg)
		assert.Equal(t, int64(60000), fields["configured_result_budget_bytes"])
		assert.Equal(t, int64(cfgSchemaBudget), fields["configured_schema_budget_bytes"])
		assert.Equal(t, int64(cfgSchemaBudget), fields["schema_cap_bytes"])
		assert.Equal(t, int64(60000-envelopeReserve()), fields["result_capacity_bytes"])
	})

	t.Run("restored result budget still logs the configured value", func(t *testing.T) {
		cfg := config.ToolSearchConfig{
			Enabled:                 true,
			SearchResultBudgetBytes: 16,
			SchemaBudgetBytes:       cfgSchemaBudget,
		}
		fields := fallbackFields(t, cfg)
		assert.Equal(t, int64(16), fields["configured_result_budget_bytes"])
		assert.Equal(t, int64(cfgSchemaBudget), fields["configured_schema_budget_bytes"])
		// The derived caps reflect the restore, the configured field does not.
		assert.Equal(t, int64(cfgSchemaBudget), fields["schema_cap_bytes"])
		assert.Equal(t, int64(config.DefaultToolSearchConfig().SearchResultBudgetBytes-envelopeReserve()), fields["result_capacity_bytes"])
	})
}

// TestNeverDeferrableCoversSubagentGuard pins the fork-parity property: the
// guard set is a superset of the leaf exclusion list, and every
// leaf-excluded name offered through extra_deferred is rejected as protected
// by both the candidate derivation and FINAL.
func TestNeverDeferrableCoversSubagentGuard(t *testing.T) {
	for _, name := range lightweight.SubagentExcludedTools {
		assert.Contains(t, neverDeferrableTools, name)
	}

	var tools []fakeTool
	var guarded []string
	for _, name := range lightweight.SubagentExcludedTools {
		tools = append(tools, ftool(name, "guarded surface", simpleSchema))
		guarded = append(guarded, name)
	}
	view := newFakeRegistryView(tools...)
	cfg := config.ToolSearchConfig{Enabled: true, ExtraDeferred: guarded}

	cands := DeriveCandidates(view, cfg)
	assert.Empty(t, cands)
	assert.Nil(t, Finalize(cfg, cands, ResolvedSummaries{}, nil))
}
