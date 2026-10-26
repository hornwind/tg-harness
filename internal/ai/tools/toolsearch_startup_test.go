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
		Url:           server.URL,
		ApiKey:        "test-key",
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
		Url:           server.URL,
		ApiKey:        "test-key",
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
