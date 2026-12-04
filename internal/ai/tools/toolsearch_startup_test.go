package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

// startupConfig installs a global config carrying the given toolsearch
// configuration, restoring the previous one on cleanup.
func startupConfig(t *testing.T, toolsearch config.ToolSearchConfig) {
	t.Helper()
	prev := config.GetConfig()
	config.SetConfig(&config.Config{ToolSearch: toolsearch})
	t.Cleanup(func() { config.SetConfig(prev) })
}

// newStartupSummaryServer registers a "default" backend whose LLM answers
// every chat completion with the given summary text. Removed on cleanup.
func newStartupSummaryServer(t *testing.T, summary string) {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		_, err := io.Copy(io.Discard, r.Body)
		if err != nil {
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		body := fmt.Sprintf(`{"id":"chatcmpl-s","object":"chat.completion","created":1700000000,"model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":%q},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`, summary)
		_, err = fmt.Fprint(w, body)
		assert.NoError(t, err)
	}))
	t.Cleanup(server.Close)

	fakeLLM, err := openai.New(
		openai.WithModel("test-model"),
		openai.WithBaseURL(server.URL),
		openai.WithToken("test-key"),
	)
	require.NoError(t, err)
	modelCfg := config.ModelConfig{
		Name:          "default",
		Model:         "test-model",
		URL:           server.URL,
		APIKey:        "test-key",
		ContextLength: 100000,
	}
	require.NoError(t, core.GetBackendRegistry().RegisterBackend("default", modelCfg, true, models.ModelPurposeDefault, fakeLLM))
	t.Cleanup(func() { _ = core.GetBackendRegistry().RemoveBackend("default") })
}

// newStartupExecutor builds an executor over its own registry with the given
// mock tools, without running the full initializeTools.
func newStartupExecutor(t *testing.T, toolNames ...string) *ToolExecutor {
	t.Helper()
	te := &ToolExecutor{registry: createTestRegistry(toolNames...)}
	t.Cleanup(func() { toolsearch.SetActive(nil) })
	return te
}

// TestInitializeToolsRegistersPairOnlyWhenFinalNonempty pins the real
// construction path: with the feature enabled and a deferred candidate, the
// pair registers after every ordinary registration (a wiki builtin offered
// through extra_deferred is deferred, which only holds when finalization ran
// after the wiki builtins); disabled, no pair and no active set appear. The
// disabled case runs first so the shared global registry starts clean.
func TestInitializeToolsRegistersPairOnlyWhenFinalNonempty(t *testing.T) {
	t.Run("disabled: no pair, no active set", func(t *testing.T) {
		startupConfig(t, config.ToolSearchConfig{Enabled: false})
		te, err := NewToolExecutor(newMockRepository())
		require.NoError(t, err)
		t.Cleanup(func() { _ = te.Close() })

		assert.Nil(t, toolsearch.ActiveSet(), "a disabled feature must not publish an active set")
		names := te.ListTools()
		assert.NotContains(t, names, "search_tools")
		assert.NotContains(t, names, "call_tool")
	})

	t.Run("enabled with empty FINAL: no pair", func(t *testing.T) {
		startupConfig(t, config.ToolSearchConfig{Enabled: true})
		// No mcp_* names and no extra_deferred override: the candidate list
		// is empty, FINAL is empty, and the pair must not register even
		// though the feature is enabled.
		te := newStartupExecutor(t, "alpha_builtin")

		stats, _ := runToolSearchStartup(te, logging.GetLogger())

		assert.Equal(t, toolsearch.ResolveStats{}, stats, "no candidates means nothing to resolve")
		assert.Nil(t, toolsearch.ActiveSet(), "an empty FINAL publishes no active set")

		for _, name := range []string{"search_tools", "call_tool"} {
			_, err := te.registry.GetTool(name)
			assert.Error(t, err, "%s must not register when FINAL is empty", name)
		}
	})

	t.Run("enabled: pair registered after wiki builtins", func(t *testing.T) {
		startupConfig(t, config.ToolSearchConfig{
			Enabled:       true,
			ExtraDeferred: []string{"wiki_linter"},
		})
		te, err := NewToolExecutor(newMockRepository())
		require.NoError(t, err)
		t.Cleanup(func() { _ = te.Close() })

		set := toolsearch.ActiveSet()
		require.NotNil(t, set, "an enabled feature with a fitting candidate must publish FINAL")

		// wiki_linter registers inside initializeTools only steps before the
		// startup block; it is deferred here, which proves finalization ran
		// after the wiki builtins, not after the MCP loop alone.
		assert.True(t, set.IsDeferred("wiki_linter"),
			"the wiki builtin override must be deferred, proving finalization ran after its registration")

		names := te.ListTools()
		assert.Contains(t, names, "wiki_linter")
		assert.Contains(t, names, "search_tools")
		assert.Contains(t, names, "call_tool")

		schemas := te.GetToolSchemas()
		assert.Equal(t, "search_tools", schemas[len(schemas)-2].Function.Name)
		assert.Equal(t, "call_tool", schemas[len(schemas)-1].Function.Name)
		for _, schema := range schemas {
			if schema.Function != nil && schema.Function.Name == "wiki_linter" {
				t.Fatal("a deferred builtin must be removed from the eager schemas array")
			}
		}
	})
}

// TestStartupSkipsGenerationWhenBackendUnavailable pins the backend
// resolution failure path: generation is skipped with one warning (logged by
// the backend resolver), every candidate serves the deterministic fallback,
// and startup still publishes the set and registers the pair.
func TestStartupSkipsGenerationWhenBackendUnavailable(t *testing.T) {
	startupConfig(t, config.ToolSearchConfig{Enabled: true})
	te := newStartupExecutor(t, "mcp_fit_tool")

	stats, _ := runToolSearchStartup(te, logging.GetLogger())

	assert.Equal(t, toolsearch.ResolveStats{Fallback: 1}, stats,
		"with no default backend the single candidate resolves deterministically")

	set := toolsearch.ActiveSet()
	_, err := te.registry.GetTool("search_tools")
	require.NoError(t, err, "the pair must register even without a generation backend")
	_, err = te.registry.GetTool("call_tool")
	require.NoError(t, err)
	require.NotNil(t, set)
	assert.Equal(t, "mock tool", set.Summary("mcp_fit_tool"),
		"the deterministic fallback extracts the first sentence of the description")
}

// TestStartupLogsGenerationCounts pins the startup log block through the
// extracted seam: an observer-backed logger receives one entry carrying the
// cache-hit/generated/fallback/skipped counts and the duration, and the
// returned stats report the same counts.
func TestStartupLogsGenerationCounts(t *testing.T) {
	startupConfig(t, config.ToolSearchConfig{Enabled: true})
	newStartupSummaryServer(t, "Fake generated summary.")
	te := newStartupExecutor(t, "mcp_gen_tool")

	observedCore, logs := observer.New(zapcore.DebugLevel)
	logger := &logging.Logger{SugaredLogger: zap.New(observedCore).Sugar()}

	stats, elapsed := runToolSearchStartup(te, logger)

	assert.Equal(t, toolsearch.ResolveStats{Generated: 1}, stats)
	assert.GreaterOrEqual(t, elapsed, time.Duration(0))

	entries := logs.FilterMessage("toolsearch startup completed").All()
	require.Len(t, entries, 1, "exactly one startup block entry must be logged")
	fields := map[string]int64{}
	for _, f := range entries[0].Context {
		fields[f.Key] = f.Integer
	}
	assert.Equal(t, int64(0), fields["cache_hit"])
	assert.Equal(t, int64(1), fields["generated"])
	assert.Equal(t, int64(0), fields["fallback"])
	assert.Equal(t, int64(0), fields["skipped"])
	assert.GreaterOrEqual(t, fields["duration_ms"], int64(0))
}

// TestStartupSubReserveBudgetRestoredEndToEnd pins the whole effective-budget
// chain through the production startup path: a configured
// search_result_budget_bytes below the envelope reserve is restored to the
// default before FINAL is sized, and the restored value reaches the runtime
// search tool through the set, so a multi-match query returns non-empty
// results instead of an over-budget empty envelope.
func TestStartupSubReserveBudgetRestoredEndToEnd(t *testing.T) {
	newStartupSummaryServer(t, "Generated summary text.")
	// 16 is far below the runtime envelope reserve (~197), so the restore
	// rule must fire by construction. The two mcp_ tools share the mock
	// description keyword, making the query genuinely multi-match.
	startupConfig(t, config.ToolSearchConfig{
		Enabled:                 true,
		SearchResultBudgetBytes: 16,
	})
	te := newStartupExecutor(t, "mcp_shared_one", "mcp_shared_two")

	runToolSearchStartup(te, logging.GetLogger())

	set := toolsearch.ActiveSet()
	require.NotNil(t, set, "the restore must keep FINAL nonempty")
	assert.True(t, set.IsDeferred("mcp_shared_one"))
	assert.True(t, set.IsDeferred("mcp_shared_two"))

	pair, err := te.registry.GetTool("search_tools")
	require.NoError(t, err, "FINAL is nonempty via the restore, so the pair must register")

	out, err := pair.Call(t.Context(), `{"query":"mock"}`)
	require.NoError(t, err)
	var payload struct {
		OK      bool             `json:"ok"`
		Tools   []map[string]any `json:"tools"`
		HasMore bool             `json:"has_more"`
	}
	require.NoError(t, json.Unmarshal([]byte(out), &payload))
	require.True(t, payload.OK)
	assert.Len(t, payload.Tools, 2,
		"the restored effective budget must let the multi-match query return both entries")
	assert.False(t, payload.HasMore)
}

// TestStartupOverrideWarningsFireOnce pins the single-derivation contract
// across the full startup path: the override-rejection warning for an
// unknown always_eager name fires exactly once, from the one candidate
// derivation; finalization consumes the same list and never re-derives.
func TestStartupOverrideWarningsFireOnce(t *testing.T) {
	startupConfig(t, config.ToolSearchConfig{
		Enabled:       true,
		AlwaysEager:   []string{"nonexistent_tool"},
		ExtraDeferred: []string{"wiki_linter"},
	})

	observedCore, logs := observer.New(zapcore.DebugLevel)
	g := logging.GetLogger()
	orig := g.SugaredLogger
	g.SugaredLogger = zap.New(observedCore).Sugar()
	t.Cleanup(func() { g.SugaredLogger = orig })

	te, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err)
	t.Cleanup(func() { toolsearch.SetActive(nil) })
	t.Cleanup(func() { _ = te.Close() })

	count := 0
	for _, entry := range logs.FilterMessage("toolsearch override rejected").All() {
		for _, field := range entry.Context {
			if field.Key == "tool" && field.String == "nonexistent_tool" {
				count++
			}
		}
	}
	require.Equal(t, 1, count,
		"the override-rejection warning must fire exactly once per startup")
}

// TestInitializeToolsSchemaArrayHasNoDuplicateDeclarations pins the
// production shape: with the feature enabled and the pair registered, the
// no-options GetToolSchemas array contains every schema name exactly once
// and the pair occupies the last two positions.
func TestInitializeToolsSchemaArrayHasNoDuplicateDeclarations(t *testing.T) {
	startupConfig(t, config.ToolSearchConfig{
		Enabled:       true,
		ExtraDeferred: []string{"wiki_linter"},
	})
	te, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err)
	t.Cleanup(func() { _ = te.Close() })

	require.NotNil(t, toolsearch.ActiveSet(), "an enabled feature with a fitting candidate must publish FINAL")

	schemas := te.GetToolSchemas()
	seen := make(map[string]int, len(schemas))
	for _, schema := range schemas {
		if schema.Function == nil {
			continue
		}
		seen[schema.Function.Name]++
	}
	for name, count := range seen {
		assert.Equal(t, 1, count, "schema %q must appear exactly once in the tools array", name)
	}
	assert.Equal(t, "search_tools", schemas[len(schemas)-2].Function.Name)
	assert.Equal(t, "call_tool", schemas[len(schemas)-1].Function.Name)
}

// captureStartupLogs swaps the logging singleton's sugared logger for an
// observer (restored on cleanup) and returns an observer-backed logger built
// from the same core, so both singleton-emitted lines (the continuation's)
// and wrapper-emitted lines (the spawn line) land in one capture. Tests
// using it must not run in parallel.
func captureStartupLogs(t *testing.T) (*logging.Logger, *observer.ObservedLogs) {
	t.Helper()
	core, logs := observer.New(zapcore.DebugLevel)
	g := logging.GetLogger()
	orig := g.SugaredLogger
	g.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() { g.SugaredLogger = orig })
	return &logging.Logger{SugaredLogger: zap.New(core).Sugar()}, logs
}

// TestStartupBackground is the bounded smoke test of the production spawn
// path: with an already-spent startup window both candidates land in the
// Skipped class, runToolSearchStartup spawns exactly one background pass,
// and its completion is observable through the pass-end Debug line within a
// seconds-scale wait. No sleep polling; no goroutine-leak assertions beyond
// completion.
func TestStartupBackground(t *testing.T) {
	startupConfig(t, config.ToolSearchConfig{Enabled: true})
	newStartupSummaryServer(t, "Background generated summary.")
	te := newStartupExecutor(t, "mcp_bg_one", "mcp_bg_two")

	prevDeadline := startupDeadline
	startupDeadline = 0
	t.Cleanup(func() { startupDeadline = prevDeadline })

	logger, logs := captureStartupLogs(t)

	stats, _ := runToolSearchStartup(te, logger)

	assert.Equal(t, toolsearch.ResolveStats{Skipped: 2}, stats,
		"an already-spent window serves deterministic text and reports the skipped set")
	require.Len(t, logs.FilterMessage("toolsearch background continuation spawned").FilterLevelExact(zapcore.DebugLevel).All(), 1,
		"the wrapper must spawn exactly one background pass")

	set := toolsearch.ActiveSet()
	require.NotNil(t, set)
	schemasAtReturn, err := json.Marshal(te.GetToolSchemas())
	require.NoError(t, err)
	catalogAtReturn := set.Catalog(requeststate.ScopeMain)

	require.Eventually(t, func() bool {
		return logs.FilterMessage("summary background done").FilterLevelExact(zapcore.DebugLevel).Len() >= 1
	}, 10*time.Second, 10*time.Millisecond, "the background continuation did not finish within the bounded wait")

	assert.Len(t, logs.FilterMessage("summary background continued").FilterLevelExact(zapcore.DebugLevel).All(), 2)
	// The live feature views never change mid-process: the schema array and
	// the published catalog are byte-identical after the background pass.
	schemasAfter, err := json.Marshal(te.GetToolSchemas())
	require.NoError(t, err)
	assert.Equal(t, string(schemasAtReturn), string(schemasAfter))
	assert.Equal(t, catalogAtReturn, set.Catalog(requeststate.ScopeMain))
}

// TestStartupBackground_NoSpawnWithoutSkippedOrBackend pins the spawn
// condition's two gates: nothing spawns when the skipped list is empty, and
// nothing spawns when no generation backend was resolved, even with a
// nonempty skipped list.
func TestStartupBackground_NoSpawnWithoutSkippedOrBackend(t *testing.T) {
	t.Run("no spawn when the skipped list is empty", func(t *testing.T) {
		startupConfig(t, config.ToolSearchConfig{Enabled: true})
		newStartupSummaryServer(t, "Inline generated summary.")
		te := newStartupExecutor(t, "mcp_bg_none")

		logger, logs := captureStartupLogs(t)

		stats, _ := runToolSearchStartup(te, logger)

		assert.Equal(t, toolsearch.ResolveStats{Generated: 1}, stats,
			"generation succeeds inline, so nothing is deadline-skipped")
		assert.Zero(t, logs.FilterMessage("toolsearch background continuation spawned").Len())
		assert.Zero(t, logs.FilterMessage("summary background continued").Len())
		assert.Zero(t, logs.FilterMessage("summary background done").Len())
	})

	t.Run("no spawn when the generation backend is unresolved", func(t *testing.T) {
		startupConfig(t, config.ToolSearchConfig{Enabled: true})
		te := newStartupExecutor(t, "mcp_bg_nogen")

		prevDeadline := startupDeadline
		startupDeadline = 0
		t.Cleanup(func() { startupDeadline = prevDeadline })

		logger, logs := captureStartupLogs(t)

		stats, _ := runToolSearchStartup(te, logger)

		assert.Equal(t, toolsearch.ResolveStats{Skipped: 1}, stats)
		assert.Zero(t, logs.FilterMessage("toolsearch background continuation spawned").Len(),
			"skipped candidates exist, but without a resolved backend nothing may spawn")
		assert.Zero(t, logs.FilterMessage("summary background done").Len())
	})
}

// nanParamsBuiltin is a registry tool whose schema exposes an arbitrary
// parameter map, so a fixture can plant a value encoding/json rejects (a
// NaN float) and drive the non-serializable-candidate startup path that
// mockTool cannot reach.
type nanParamsBuiltin struct {
	name   string
	params map[string]any
}

func (b *nanParamsBuiltin) Name() string                                           { return b.name }
func (b *nanParamsBuiltin) Description() string                                    { return "mock tool" }
func (b *nanParamsBuiltin) Call(ctx context.Context, input string) (string, error) { return "", nil }
func (b *nanParamsBuiltin) ValidateParameters(params map[string]any) error         { return nil }
func (b *nanParamsBuiltin) HasRequestScopedState() bool                            { return false }

func (b *nanParamsBuiltin) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        b.name,
			Description: "mock tool",
			Parameters:  b.params,
		},
	}
}

// newStartupRecordingSummaryServer is the recording variant of the startup
// summary server: it registers the "default" backend, answers every chat
// completion with the given summary text, and returns a snapshot function
// over the captured request bodies so a test can attribute model calls to
// candidate names. Removed on cleanup.
func newStartupRecordingSummaryServer(t *testing.T, summary string) func() []string {
	t.Helper()
	var mu sync.Mutex
	var bodies []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		data, err := io.ReadAll(r.Body)
		if err != nil {
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		mu.Lock()
		bodies = append(bodies, string(data))
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		body := fmt.Sprintf(`{"id":"chatcmpl-s","object":"chat.completion","created":1700000000,"model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":%q},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`, summary)
		_, err = fmt.Fprint(w, body)
		assert.NoError(t, err)
	}))
	t.Cleanup(server.Close)

	fakeLLM, err := openai.New(
		openai.WithModel("test-model"),
		openai.WithBaseURL(server.URL),
		openai.WithToken("test-key"),
	)
	require.NoError(t, err)
	modelCfg := config.ModelConfig{
		Name:          "default",
		Model:         "test-model",
		URL:           server.URL,
		APIKey:        "test-key",
		ContextLength: 100000,
	}
	require.NoError(t, core.GetBackendRegistry().RegisterBackend("default", modelCfg, true, models.ModelPurposeDefault, fakeLLM))
	t.Cleanup(func() { _ = core.GetBackendRegistry().RemoveBackend("default") })

	return func() []string {
		mu.Lock()
		defer mu.Unlock()
		return slices.Clone(bodies)
	}
}

// TestStartupNonSerializableBuiltinStaysNativeNoPanic pins the startup
// hardening for non-serializable builtin schemas: an extra_deferred
// candidate whose parameter map carries a NaN float (rejected by
// encoding/json) never reaches the model, stays eager through its native
// declaration, and appears on no deferred surface, while a fitting sibling
// candidate defers normally and keeps the feature active. The test body
// completing is itself the no-panic pin.
func TestStartupNonSerializableBuiltinStaysNativeNoPanic(t *testing.T) {
	startupConfig(t, config.ToolSearchConfig{
		Enabled:       true,
		ExtraDeferred: []string{"nan_builtin", "nan_fit_builtin"},
	})
	requestBodies := newStartupRecordingSummaryServer(t, "Fake generated summary.")

	registry := NewLangChainToolRegistry()
	require.NoError(t, registry.RegisterTool(&nanParamsBuiltin{
		name: "nan_builtin",
		params: map[string]any{
			"properties": map[string]any{
				"threshold": map[string]any{"default": math.NaN()},
			},
		},
	}))
	require.NoError(t, registry.RegisterTool(&mockTool{name: "nan_fit_builtin"}))
	te := &ToolExecutor{registry: registry}
	t.Cleanup(func() { toolsearch.SetActive(nil) })

	stats, _ := runToolSearchStartup(te, logging.GetLogger())

	assert.Equal(t, toolsearch.ResolveStats{Generated: 1, Fallback: 1}, stats,
		"the fitting candidate generates; the NaN candidate serves the deterministic fallback")

	bodies := requestBodies()
	require.Len(t, bodies, 1, "exactly one model call may happen, and only for the fitting candidate")
	assert.Contains(t, bodies[0], "nan_fit_builtin",
		"the single model call must carry the fitting candidate's prompt")
	assert.NotContains(t, bodies[0], "nan_builtin",
		"a non-serializable schema fails at prompt build, so its name never reaches the model")

	set := toolsearch.ActiveSet()
	require.NotNil(t, set, "the fitting candidate keeps FINAL nonempty and the feature active")
	assert.True(t, set.IsDeferred("nan_fit_builtin"),
		"the fitting candidate must defer normally")
	assert.False(t, set.IsDeferred("nan_builtin"),
		"the non-serializable candidate must never enter FINAL")
	_, snapshotOK := set.SnapshotDoc("nan_builtin")
	assert.False(t, snapshotOK, "no frozen metadata may exist for the eager builtin")
	assert.NotContains(t, set.Eligible(requeststate.ScopeMain), "nan_builtin",
		"the eager builtin is not eligible on the deferred surfaces")
	catalog := set.Catalog(requeststate.ScopeMain)
	assert.Contains(t, catalog, "nan_fit_builtin")
	assert.NotContains(t, catalog, "nan_builtin")

	nanEager := false
	for _, schema := range te.GetToolSchemas() {
		if schema.Function == nil {
			continue
		}
		switch schema.Function.Name {
		case "nan_builtin":
			nanEager = true
		case "nan_fit_builtin":
			t.Fatal("a deferred builtin must be removed from the eager schemas array")
		}
	}
	assert.True(t, nanEager,
		"the non-serializable builtin must keep its native declaration in the no-options tools array")
	names := te.ListTools()
	assert.Contains(t, names, "search_tools")
	assert.Contains(t, names, "call_tool")
}

// newVisibilityFixture builds the pure listing inputs through the production
// finalize path: an executor whose registry holds two deferred candidates
// with pre-resolved summaries, one deferred candidate without (fallback
// territory), and one eager native. The set is published on the executor so
// the no-options schema path applies the real deferral split.
func newVisibilityFixture(t *testing.T) (*ToolExecutor, *toolsearch.DeferredSet) {
	t.Helper()
	te := newStartupExecutor(t, "mcp_defer_b", "mcp_defer_a", "mcp_fallback_c", "native_tool")

	cfg := config.ToolSearchConfig{Enabled: true}
	cands := toolsearch.DeriveCandidates(te, cfg)
	resolved := toolsearch.ResolvedSummaries{
		"mcp_defer_a": "Summary A.",
		"mcp_defer_b": "Summary B.",
	}
	set := toolsearch.Finalize(cfg, cands, resolved, nil)
	require.NotNil(t, set, "the three fitting candidates must form a nonempty FINAL")

	te.activeSet.Store(set)
	return te, set
}

// TestVisibilityEntriesActiveMirrorsServedArray pins that the active block is
// exactly the served no-options schema array's names, name-sorted: the
// discovery pair included, FINAL members absent.
func TestVisibilityEntriesActiveMirrorsServedArray(t *testing.T) {
	te, set := newVisibilityFixture(t)

	schemas := te.GetToolSchemas()
	entries := visibilityEntries(schemas, set)

	served := make([]string, 0, len(schemas))
	for _, schema := range schemas {
		if schema.Function == nil {
			continue
		}
		served = append(served, schema.Function.Name)
	}
	slices.Sort(served)

	active := make([]string, 0, len(served))
	for _, entry := range entries {
		if entry.kind == visibilityActive {
			active = append(active, entry.name)
		}
	}
	assert.Equal(t, served, active, "the active block must equal the served array names, sorted")
	assert.Contains(t, active, "search_tools")
	assert.Contains(t, active, "call_tool")
	assert.NotContains(t, active, "mcp_defer_a")
	assert.NotContains(t, active, "mcp_defer_b")
	assert.NotContains(t, active, "mcp_fallback_c")
}

// TestVisibilityEntriesDeferredSortedWithSummaries pins the deferred block:
// name-sorted FINAL names, each carrying the resolved summary served for it.
func TestVisibilityEntriesDeferredSortedWithSummaries(t *testing.T) {
	te, set := newVisibilityFixture(t)

	entries := visibilityEntries(te.GetToolSchemas(), set)

	deferred := make([]visibilityEntry, 0, 3)
	for _, entry := range entries {
		if entry.kind == visibilityDeferred {
			deferred = append(deferred, entry)
		}
	}
	require.Len(t, deferred, 3)
	assert.Equal(t, "mcp_defer_a", deferred[0].name)
	assert.Equal(t, "Summary A.", deferred[0].summary)
	assert.Equal(t, "mcp_defer_b", deferred[1].name)
	assert.Equal(t, "Summary B.", deferred[1].summary)
	assert.Equal(t, "mcp_fallback_c", deferred[2].name)
}

// TestVisibilityEntriesFallbackSummaryWithoutResolution pins the fallback
// path: a FINAL name absent from the resolved summaries carries the
// deterministic extraction of its frozen description, not an empty summary.
func TestVisibilityEntriesFallbackSummaryWithoutResolution(t *testing.T) {
	te, set := newVisibilityFixture(t)

	entries := visibilityEntries(te.GetToolSchemas(), set)

	var fallback visibilityEntry
	found := false
	for _, entry := range entries {
		if entry.kind == visibilityDeferred && entry.name == "mcp_fallback_c" {
			fallback = entry
			found = true
		}
	}
	require.True(t, found, "the fallback candidate must be a deferred entry")
	assert.Equal(t, "mock tool", fallback.summary,
		"the deterministic fallback extracts the first sentence of the mock description")
}

// TestVisibilityEntriesActiveBlockPrecedesDeferred pins the block ordering:
// every active entry comes before every deferred entry with no interleaving.
func TestVisibilityEntriesActiveBlockPrecedesDeferred(t *testing.T) {
	te, set := newVisibilityFixture(t)

	entries := visibilityEntries(te.GetToolSchemas(), set)

	kinds := make([]visibilityKind, 0, len(entries))
	for _, entry := range entries {
		kinds = append(kinds, entry.kind)
	}
	assert.Equal(t, []visibilityKind{
		visibilityActive, visibilityActive, visibilityActive,
		visibilityDeferred, visibilityDeferred, visibilityDeferred,
	}, kinds, "the active block (native plus pair) must precede the deferred block")
}

// TestStartupVisibilityListingEmitted pins the emission wiring through the
// production startup path: after the counts event the seam logs one Info line
// per tool - the name-sorted active block (native tools plus the discovery
// pair), then the name-sorted deferred block with each member's resolved
// summary - every line carrying the toolsearch component field.
func TestStartupVisibilityListingEmitted(t *testing.T) {
	startupConfig(t, config.ToolSearchConfig{Enabled: true})
	newStartupSummaryServer(t, "Generated summary text.")
	te := newStartupExecutor(t, "mcp_defer_b", "mcp_defer_a", "native_tool")

	logger, logs := captureStartupLogs(t)

	stats, _ := runToolSearchStartup(te, logger)
	assert.Equal(t, toolsearch.ResolveStats{Generated: 2}, stats,
		"both deferred candidates must resolve through the scripted backend")

	all := logs.All()
	countsIdx := -1
	var listingIdx []int
	for i, entry := range all {
		switch entry.Message {
		case "toolsearch startup completed":
			countsIdx = i
		case "active tool", "deferred tool":
			listingIdx = append(listingIdx, i)
		}
	}
	require.NotEqual(t, -1, countsIdx, "the counts event must stay at the seam")
	require.NotEmpty(t, listingIdx, "a nonempty FINAL must emit the per-tool listing")
	require.Less(t, countsIdx, listingIdx[0], "the listing starts after the counts event")

	expected := []struct {
		message string
		name    string
		summary string
	}{
		{"active tool", "call_tool", ""},
		{"active tool", "native_tool", ""},
		{"active tool", "search_tools", ""},
		{"deferred tool", "mcp_defer_a", "Generated summary text."},
		{"deferred tool", "mcp_defer_b", "Generated summary text."},
	}
	require.Len(t, listingIdx, len(expected),
		"three active lines (native plus pair), then two deferred lines")
	for i, want := range expected {
		entry := all[listingIdx[i]]
		assert.Equal(t, want.message, entry.Message)
		assert.Equal(t, zapcore.InfoLevel, entry.Level)
		fields := map[string]string{}
		for _, f := range entry.Context {
			fields[f.Key] = f.String
		}
		assert.Equal(t, "toolsearch", fields["component"])
		assert.Equal(t, want.name, fields["name"])
		if want.summary == "" {
			assert.NotContains(t, fields, "summary", "active lines carry no summary field")
		} else {
			assert.Equal(t, want.summary, fields["summary"])
		}
	}
}

// TestStartupVisibilityListingPrecedesBackgroundSpawn pins the placement
// relative to the background continuation: with deadline-skipped candidates
// and a resolved backend, every listing line is logged before the spawn
// marker of the background pass.
func TestStartupVisibilityListingPrecedesBackgroundSpawn(t *testing.T) {
	startupConfig(t, config.ToolSearchConfig{Enabled: true})
	newStartupSummaryServer(t, "Background summary text.")
	te := newStartupExecutor(t, "mcp_list_bg")

	prevDeadline := startupDeadline
	startupDeadline = 0
	t.Cleanup(func() { startupDeadline = prevDeadline })

	logger, logs := captureStartupLogs(t)

	runToolSearchStartup(te, logger)

	all := logs.All()
	lastListingIdx := -1
	spawnIdx := -1
	for i, entry := range all {
		switch entry.Message {
		case "active tool", "deferred tool":
			lastListingIdx = i
		case "toolsearch background continuation spawned":
			spawnIdx = i
		}
	}
	require.NotEqual(t, -1, lastListingIdx, "a nonempty FINAL must emit the listing")
	require.NotEqual(t, -1, spawnIdx,
		"a skipped candidate with a resolved backend must spawn the continuation")
	assert.Less(t, lastListingIdx, spawnIdx,
		"the whole listing precedes the background spawn")

	// The continuation shares the swapped singleton logger, so wait for its
	// completion marker before cleanup restores the logger.
	require.Eventually(t, func() bool {
		return logs.FilterMessage("summary background done").Len() >= 1
	}, 10*time.Second, 10*time.Millisecond, "the background continuation did not finish within the bounded wait")
}

// TestStartupVisibilityListingGatedOffWhenFinalEmpty pins the empty-FINAL
// gate through the production startup path: with the feature enabled but no
// deferred candidates, no per-tool line is emitted while the counts event
// still fires with all-zero count fields. Completing the run against the nil
// published set is itself the no-panic pin for the gate.
func TestStartupVisibilityListingGatedOffWhenFinalEmpty(t *testing.T) {
	startupConfig(t, config.ToolSearchConfig{Enabled: true})
	// A native-only registry derives no candidates, so Finalize publishes nil.
	te := newStartupExecutor(t, "alpha_builtin")

	logger, logs := captureStartupLogs(t)

	stats, _ := runToolSearchStartup(te, logger)

	assert.Equal(t, toolsearch.ResolveStats{}, stats,
		"no candidates means nothing to resolve")
	assert.Zero(t, logs.FilterMessage("active tool").Len(),
		"an empty FINAL must not emit active lines")
	assert.Zero(t, logs.FilterMessage("deferred tool").Len(),
		"an empty FINAL must not emit deferred lines")

	entries := logs.FilterMessage("toolsearch startup completed").All()
	require.Len(t, entries, 1, "the counts event must keep firing on an empty FINAL")
	fields := map[string]int64{}
	for _, f := range entries[0].Context {
		fields[f.Key] = f.Integer
	}
	assert.Equal(t, int64(0), fields["cache_hit"])
	assert.Equal(t, int64(0), fields["generated"])
	assert.Equal(t, int64(0), fields["fallback"])
	assert.Equal(t, int64(0), fields["skipped"])
	assert.GreaterOrEqual(t, fields["duration_ms"], int64(0))
}

// TestStartupVisibilityListingSkippedWhenDisabled pins the disabled paths:
// the early return precedes the counts event and the listing entirely, so a
// registry holding a deferred candidate still produces no toolsearch startup
// logs. The nil config root takes the same early return one branch earlier.
func TestStartupVisibilityListingSkippedWhenDisabled(t *testing.T) {
	assertNoStartupLogs := func(t *testing.T, logs *observer.ObservedLogs) {
		t.Helper()
		assert.Zero(t, logs.FilterMessage("toolsearch startup completed").Len(),
			"the early return must precede the counts event")
		assert.Zero(t, logs.FilterMessage("active tool").Len())
		assert.Zero(t, logs.FilterMessage("deferred tool").Len())
	}

	t.Run("feature disabled", func(t *testing.T) {
		startupConfig(t, config.ToolSearchConfig{Enabled: false})
		te := newStartupExecutor(t, "mcp_defer_tool")

		logger, logs := captureStartupLogs(t)

		stats, _ := runToolSearchStartup(te, logger)

		assert.Equal(t, toolsearch.ResolveStats{}, stats)
		assertNoStartupLogs(t, logs)
	})

	t.Run("config root nil", func(t *testing.T) {
		prev := config.GetConfig()
		config.SetConfig(nil)
		t.Cleanup(func() { config.SetConfig(prev) })

		te := newStartupExecutor(t, "mcp_defer_tool")

		logger, logs := captureStartupLogs(t)

		stats, _ := runToolSearchStartup(te, logger)

		assert.Equal(t, toolsearch.ResolveStats{}, stats)
		assertNoStartupLogs(t, logs)
	})
}

// TestStartupVisibilityFallbackSummaryEmitted pins the fallback content at
// the emission level: with a deferred candidate but no generation backend,
// the deferred-tool line carries the deterministic extraction of the tool's
// own description, derived here through the same exported fallback function
// the published set uses.
func TestStartupVisibilityFallbackSummaryEmitted(t *testing.T) {
	startupConfig(t, config.ToolSearchConfig{Enabled: true})
	// No summary server is installed, so no default backend resolves and the
	// candidate serves the deterministic fallback.
	te := newStartupExecutor(t, "mcp_fallback_tool")

	tool, err := te.registry.GetTool("mcp_fallback_tool")
	require.NoError(t, err)
	want := toolsearch.DeterministicSummary(tool.Description())

	logger, logs := captureStartupLogs(t)

	stats, _ := runToolSearchStartup(te, logger)
	assert.Equal(t, toolsearch.ResolveStats{Fallback: 1}, stats,
		"without a backend the single candidate resolves deterministically")

	entries := logs.FilterMessage("deferred tool").FilterLevelExact(zapcore.InfoLevel).All()
	require.Len(t, entries, 1, "exactly one deferred line must be emitted for the candidate")
	fields := map[string]string{}
	for _, f := range entries[0].Context {
		fields[f.Key] = f.String
	}
	assert.Equal(t, "mcp_fallback_tool", fields["name"])
	assert.Equal(t, want, fields["summary"],
		"the deferred line must carry the deterministic fallback summary")
}
