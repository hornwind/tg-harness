package query_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/wiki/query"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
)

// wikiChatID is the chat whose wiki directory the round reads.
const wikiChatID = int64(12345)

// wikiCompletionBody is a minimal valid non-streaming completion: one text
// choice, no tool calls, so the spawned agent finishes in a single round.
const wikiCompletionBody = `{"id":"chatcmpl-w","object":"chat.completion","created":1700000000,"model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`

// wikiRepoStub is the minimal storage surface the tool executor needs.
type wikiRepoStub struct{}

func (wikiRepoStub) CreateBucket(string) error      { return nil }
func (wikiRepoStub) DeleteBucket(string) error      { return nil }
func (wikiRepoStub) InitContextBucket(string) error { return nil }
func (wikiRepoStub) GetCtxBucket(string) (models.ContextBucket, error) {
	return nil, fmt.Errorf("context buckets are unsupported by the wiki adapter test repository")
}
func (wikiRepoStub) GetRunBucket(string) (models.RunBucket, error) {
	return nil, fmt.Errorf("run buckets are unsupported by the wiki adapter test repository")
}
func (wikiRepoStub) GetBuckets() ([]string, error)   { return nil, nil }
func (wikiRepoStub) GetTgBuckets() ([]string, error) { return nil, nil }
func (wikiRepoStub) Close()                          {}

// mcpFixtureTool is an MCP-shaped registry fixture.
type mcpFixtureTool struct {
	name string
}

func (f *mcpFixtureTool) Name() string { return f.name }
func (f *mcpFixtureTool) Description() string {
	return fmt.Sprintf("Fixture tool %s performs a read-only operation.", f.name)
}
func (f *mcpFixtureTool) Call(_ context.Context, _ string) (string, error) {
	return "ok", nil
}
func (f *mcpFixtureTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        f.name,
			Description: f.Description(),
			Parameters: map[string]any{
				"type":       "object",
				"properties": map[string]any{},
			},
		},
	}
}
func (f *mcpFixtureTool) ValidateParameters(_ map[string]any) error { return nil }
func (f *mcpFixtureTool) HasRequestScopedState() bool               { return false }

// wikiPairCore is the execution surface both discovery-pair tools expose.
type wikiPairCore interface {
	Name() string
	Description() string
	Call(ctx context.Context, input string) (string, error)
	GetOpenAISchema() llms.Tool
}

// wikiPairTool adds the two extended registry methods around a pair core,
// which does not carry them itself.
type wikiPairTool struct {
	inner wikiPairCore
}

func (p *wikiPairTool) Name() string        { return p.inner.Name() }
func (p *wikiPairTool) Description() string { return p.inner.Description() }
func (p *wikiPairTool) Call(ctx context.Context, input string) (string, error) {
	return p.inner.Call(ctx, input)
}
func (p *wikiPairTool) GetOpenAISchema() llms.Tool                { return p.inner.GetOpenAISchema() }
func (p *wikiPairTool) ValidateParameters(_ map[string]any) error { return nil }
func (p *wikiPairTool) HasRequestScopedState() bool               { return false }

// wikiPairResolver answers the call_tool bridge's registry-membership check
// over the live registry's resolved name list.
type wikiPairResolver struct {
	executor *tools.ToolExecutor
}

func (r wikiPairResolver) Resolve(name string) bool {
	return slices.Contains(r.executor.ListTools(), name)
}

// captureWikiAgentBackend registers an agent-purpose backend whose LLM posts
// to a capture server: every chat-completion request body is recorded and the
// minimal plain completion is returned. The wiki query resolves its model by
// agent purpose, so this is the backend the real spawn wiring uses.
func captureWikiAgentBackend(t *testing.T, backendName string) func() []string {
	t.Helper()
	var mu sync.Mutex
	var bodies []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		mu.Lock()
		bodies = append(bodies, string(body))
		mu.Unlock()

		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, wikiCompletionBody)
	}))
	t.Cleanup(server.Close)

	fakeLLM, err := openai.New(
		openai.WithModel("test-model"),
		openai.WithBaseURL(server.URL),
		openai.WithToken("test-key"),
	)
	require.NoError(t, err)
	modelCfg := config.ModelConfig{
		Name:          backendName,
		Model:         "test-model",
		URL:           server.URL,
		APIKey:        "test-key",
		ContextLength: 100000,
	}
	require.NoError(t, core.GetBackendRegistry().RegisterBackend(backendName, modelCfg, true, models.ModelPurposeAgent, fakeLLM))
	t.Cleanup(func() { _ = core.GetBackendRegistry().RemoveBackend(backendName) })

	return func() []string {
		mu.Lock()
		defer mu.Unlock()
		return append([]string(nil), bodies...)
	}
}

// declaredToolNames extracts the function names of the tools block from one
// captured chat-completion request body.
func declaredToolNames(t *testing.T, body string) []string {
	t.Helper()
	var req struct {
		Tools []struct {
			Function struct {
				Name string `json:"name"`
			} `json:"function"`
		} `json:"tools"`
	}
	require.NoError(t, json.Unmarshal([]byte(body), &req))
	names := make([]string, 0, len(req.Tools))
	for _, tool := range req.Tools {
		names = append(names, tool.Function.Name)
	}
	return names
}

// isolateRegistryTool snapshots one global registry entry, removes it for the
// duration of the test, and restores the prior state on cleanup.
func isolateRegistryTool(t *testing.T, registry *tools.LangChainToolRegistry, name string) {
	t.Helper()
	prior, priorErr := registry.GetTool(name)
	if priorErr == nil {
		require.NoError(t, registry.RemoveTool(name))
	}
	t.Cleanup(func() {
		if priorErr == nil {
			assert.NoError(t, registry.RegisterTool(prior))
			return
		}
		_ = registry.RemoveTool(name)
	})
}

// newWikiAdapterWorld builds the production shape around a real tool
// executor: a readable chat wiki on disk, the executor constructed with the
// deferred-tool feature disabled (a no-op startup) and host shell enabled so
// the native shell tools register, two MCP-shaped fixtures registered, a
// nonempty deferred set activated holding both fixtures, and the discovery
// pair registered after finalization exactly like production startup wiring.
// The wiki tool provider global is left at whatever the executor construction
// installed, so a round observes the production wiring.
func newWikiAdapterWorld(t *testing.T) *tools.ToolExecutor {
	t.Helper()

	registry := tools.GetLangChainToolRegistry()
	for _, name := range []string{"execute_command", "shell_info"} {
		isolateRegistryTool(t, registry, name)
	}

	wikiRoot := t.TempDir()
	chatDir := filepath.Join(wikiRoot, fmt.Sprintf("%d", wikiChatID))
	require.NoError(t, os.MkdirAll(filepath.Join(chatDir, "concepts"), 0755))
	index := "| Page | Summary | Updated |\n|------|---------|--------|\n| [[concepts/sample]] | Sample page | 2026-01-01 |\n"
	require.NoError(t, os.WriteFile(filepath.Join(chatDir, "index.md"), []byte(index), 0644))
	require.NoError(t, os.WriteFile(filepath.Join(chatDir, "concepts", "sample.md"), []byte("Sample content."), 0644))

	shellConfig := config.DefaultShellConfig()
	shellConfig.Enabled = true
	shellConfig.Shell = "sh"
	shellConfig.Environments = map[string]config.ShellEnvironmentConfig{
		"host": {
			Runtime: "host",
			Host:    config.ShellHostConfig{WorkingDir: t.TempDir()},
		},
	}

	prevCfg := config.GetConfig()
	config.SetConfig(&config.Config{
		ChatWiki: config.ChatWikiConfig{
			WikiDir:         wikiRoot,
			SparseThreshold: 50,
		},
		Shell: shellConfig,
	})
	t.Cleanup(func() { config.SetConfig(prevCfg) })

	executor, err := tools.NewToolExecutor(wikiRepoStub{})
	require.NoError(t, err)
	t.Cleanup(func() { _ = executor.Close() })
	require.Contains(t, executor.ListTools(), "execute_command",
		"the enabled host shell fixture must register the native shell tools")
	require.Contains(t, executor.ListTools(), "shell_info",
		"the enabled host shell fixture must register the native shell tools")

	fixtures := []string{"mcp_fake__reader", "mcp_lightpanda_goto"}
	for _, name := range fixtures {
		require.NoError(t, executor.RegisterTool(&mcpFixtureTool{name: name}))
	}
	t.Cleanup(func() {
		for _, name := range slices.Concat([]string{"search_tools", "call_tool"}, fixtures) {
			_ = registry.RemoveTool(name)
		}
	})

	t.Cleanup(func() { toolsearch.SetActive(nil) })
	cfg := config.ToolSearchConfig{Enabled: true}
	set := toolsearch.Finalize(cfg, toolsearch.DeriveCandidates(executor, cfg), toolsearch.ResolvedSummaries{}, nil)
	require.NotNil(t, set)
	require.True(t, set.IsDeferred("mcp_fake__reader"))
	require.True(t, set.IsDeferred("mcp_lightpanda_goto"))
	toolsearch.SetActive(set)

	require.NoError(t, executor.RegisterTool(&wikiPairTool{inner: toolsearch.NewSearchTool(set, toolsearch.NewLexicalSearcher(), cfg, set.EffectiveResultBudget())}))
	require.NoError(t, executor.RegisterTool(&wikiPairTool{inner: toolsearch.NewCallTool(set, executor, wikiPairResolver{executor: executor})}))

	return executor
}

// runEagerVisibilityRound invokes the real query wiring end to end and
// asserts the tools block actually delivered to the model: a deferred member
// outside the wiki exclusions is declared eagerly, while the excluded member
// and the discovery pair never appear.
func runEagerVisibilityRound(t *testing.T, backendName string) {
	t.Helper()
	bodies := captureWikiAgentBackend(t, backendName)

	ctx := requeststate.SetRequestIDInContext(t.Context(), requeststate.GenerateRequestID(wikiChatID))
	result, err := query.NewQuery().Call(ctx, `{"question": "What does the sample page say?"}`)
	require.NoError(t, err)
	assert.Equal(t, "ok", result)

	captured := bodies()
	require.NotEmpty(t, captured, "the spawned agent must have issued at least one model request")
	names := declaredToolNames(t, captured[len(captured)-1])

	assert.Contains(t, names, "mcp_fake__reader",
		"a deferred member outside the wiki exclusions must reach the model's tools block as an eager declaration")
	assert.NotContains(t, names, "mcp_lightpanda_goto",
		"a name in the wiki exclusions must never reach the tools block")
	assert.NotContains(t, names, "execute_command",
		"the native shell tool must never reach the wiki tools block")
	assert.NotContains(t, names, "shell_info",
		"the native shell tool must never reach the wiki tools block")
	assert.NotContains(t, names, "search_tools",
		"the discovery pair must never reach the wiki tools block")
	assert.NotContains(t, names, "call_tool",
		"the discovery pair must never reach the wiki tools block")
}

// TestWikiQueryProductionAdapter_EagerVisibilityThroughSpawnWiring pins the
// wiki query surface's eager visibility through the production spawn wiring
// with a capture fake model. Reverting the wiki wiring in the tools package
// to inject the bare executor makes this fail: with an active deferred set
// the executor's filtered view drops every FINAL member before the tools
// block is built, so mcp_fake__reader never reaches the model.
func TestWikiQueryProductionAdapter_EagerVisibilityThroughSpawnWiring(t *testing.T) {
	executor := newWikiAdapterWorld(t)

	t.Run("production wiring serves deferred members eagerly", func(t *testing.T) {
		runEagerVisibilityRound(t, "wiki-query-adapter-pin-a")
	})

	t.Run("explicit adapter injection yields the same eager declarations", func(t *testing.T) {
		// The same injection initializeTools performs, applied explicitly:
		// the declarations reaching the model must be identical in shape,
		// independent of how the provider global was populated.
		query.SetToolProvider(tools.NewWikiQueryProvider(executor))
		t.Cleanup(func() { query.SetToolProvider(nil) })

		runEagerVisibilityRound(t, "wiki-query-adapter-pin-b")
	})
}
