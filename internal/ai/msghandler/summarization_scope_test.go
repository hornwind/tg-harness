package msghandler

import (
	"context"
	"fmt"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendsticker"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

const summarizationScopeProbeName = "summarization_scope_probe"

type summarizationScopeObservation struct {
	scope        requeststate.ToolScope
	scopePresent bool
	graphGrant   bool
}

// summarizationScopeProbe records the context every invocation observes so
// the summarization scope stamp and grant withdrawal are directly visible.
type summarizationScopeProbe struct {
	mu           sync.Mutex
	observations []summarizationScopeObservation
}

func (p *summarizationScopeProbe) Name() string { return summarizationScopeProbeName }
func (p *summarizationScopeProbe) Description() string {
	return "Test helper that records the execution scope and graph grant."
}

func (p *summarizationScopeProbe) Call(ctx context.Context, _ string) (string, error) {
	scope, present := requeststate.ToolScopeFromContext(ctx)
	p.mu.Lock()
	p.observations = append(p.observations, summarizationScopeObservation{
		scope:        scope,
		scopePresent: present,
		graphGrant:   requeststate.GraphToolsGrantFromContext(ctx),
	})
	p.mu.Unlock()
	return "{}", nil
}

func (p *summarizationScopeProbe) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        summarizationScopeProbeName,
			Description: p.Description(),
			Parameters:  map[string]any{"type": "object", "properties": map[string]any{}},
		},
	}
}

func (p *summarizationScopeProbe) ValidateParameters(_ map[string]any) error { return nil }
func (p *summarizationScopeProbe) HasRequestScopedState() bool               { return false }

func (p *summarizationScopeProbe) reset() {
	p.mu.Lock()
	p.observations = nil
	p.mu.Unlock()
}

func (p *summarizationScopeProbe) recorded() []summarizationScopeObservation {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]summarizationScopeObservation(nil), p.observations...)
}

func preserveSummarizationRegistryTool(t *testing.T, registry *tools.LangChainToolRegistry, name string) {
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

func newSummarizationScopeHandler(t *testing.T) (*MessageHandler, *tools.ToolExecutor, *summarizationScopeProbe) {
	t.Helper()

	registry := tools.GetLangChainToolRegistry()
	for _, name := range []string{
		"execute_command",
		"shell_info",
		"image_generation",
		"send_sticker",
		summarizationScopeProbeName,
	} {
		preserveSummarizationRegistryTool(t, registry, name)
	}

	rawShell := config.DefaultShellConfig()
	rawShell.Enabled = true
	rawShell.Shell = "sh"
	rawShell.Timeout = "10s"
	rawShell.MaxOutputBytes = 4096
	rawShell.Environments = map[string]config.ShellEnvironmentConfig{
		"host": {
			Runtime: "host",
			Host:    config.ShellHostConfig{WorkingDir: t.TempDir()},
		},
	}

	prevCfg := config.GetConfig()
	config.SetConfig(&config.Config{
		ImageGeneration: config.ImageGenerationConfig{
			Enabled:  true,
			Endpoint: "https://127.0.0.1:18080",
			Model:    "qwen-image-3.0",
		},
		ImagesDir:           t.TempDir(),
		Shell:               rawShell,
		SummarizationPrompt: "Summarize the conversation.",
	})
	t.Cleanup(func() { config.SetConfig(prevCfg) })

	prevDeferred := toolsearch.ActiveSet()
	toolsearch.SetActive(nil)
	t.Cleanup(func() { toolsearch.SetActive(prevDeferred) })

	executor, err := tools.NewToolExecutor(NewMockRepository())
	require.NoError(t, err)
	t.Cleanup(func() { _ = executor.Close() })
	require.NoError(t, executor.RegisterTool(sendsticker.New(nil)))
	for _, name := range []string{"execute_command", "shell_info", "image_generation", "send_sticker"} {
		require.Contains(t, executor.ListTools(), name,
			"the enabled fixture must register %s so the exclusions are observable", name)
	}

	probe := &summarizationScopeProbe{}
	require.NoError(t, executor.RegisterTool(probe))

	handler := &MessageHandler{
		storage:      NewMockRepository(),
		toolExecutor: executor,
		stateManager: requeststate.NewDefaultRequestStateManager(),
	}
	return handler, executor, probe
}

func summarizationProbeToolCallScript(callID, toolName string) string {
	return fmt.Sprintf(
		`{"id":"chatcmpl-summary-scope","object":"chat.completion","created":1700000000,"model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":%q,"type":"function","function":{"name":%q,"arguments":"{}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`,
		callID, toolName,
	)
}

// TestSummarizationSchemasExcludeNativeShellTools pins both summarize routes
// against real registered shell and image-generation tools: neither request
// advertises the native shell tools or the pre-existing excluded tools, while
// ordinary tools stay visible.
func TestSummarizationSchemasExcludeNativeShellTools(t *testing.T) {
	handler, executor, _ := newSummarizationScopeHandler(t)
	require.Contains(t, executor.ListTools(), "sequentialthinking")
	require.Contains(t, executor.ListTools(), "send_message")
	require.Contains(t, executor.ListTools(), "send_sticker")

	server, captured := newStatusCaptureServer(t,
		fmt.Sprintf(statusPlainBody, "summary one", 15),
		fmt.Sprintf(statusPlainBody, "summary two", 15),
	)
	registerStatusBackend(t, "summarization-schema-scope", models.ModelPurposeSummarization, server.URL, 100000)

	messages := []*models.Message{{Role: "user", Text: "hello"}}

	summary, err := handler.summarizeMessages(t.Context(), 990101, "summarize", messages)
	require.NoError(t, err)
	assert.NotEmpty(t, summary)

	summary, err = handler.summarizeMessagesWithInstructions(t.Context(), 990102, messages, "focus on decisions")
	require.NoError(t, err)
	assert.NotEmpty(t, summary)

	bodies := captured()
	require.Len(t, bodies, 2)
	for i, body := range bodies {
		names := requestToolNames(t, body)
		assert.Contains(t, names, "sequentialthinking", "request %d must carry non-excluded tools", i)
		assert.Contains(t, names, summarizationScopeProbeName, "request %d must carry non-excluded tools", i)
		for _, excluded := range []string{
			"execute_command",
			"shell_info",
			"send_message",
			"send_sticker",
			"image_generation",
		} {
			assert.NotContains(t, names, excluded,
				"summarization request %d must not advertise %s", i, excluded)
		}
	}
}

// TestSummarizationStampsScopeAndWithdrawsGrant pins that both summarization
// routes overwrite every inherited scope and withdraw any inherited graph
// grant before tool execution, verified through a probe tool invoked during
// summarization.
func TestSummarizationStampsScopeAndWithdrawsGrant(t *testing.T) {
	handler, _, probe := newSummarizationScopeHandler(t)
	messages := []*models.Message{{Role: "user", Text: "hello"}}

	type route struct {
		name string
		run  func(context.Context) (string, error)
	}
	routes := []route{
		{
			name: "summarizeMessages",
			run: func(ctx context.Context) (string, error) {
				return handler.summarizeMessages(ctx, 990201, "summarize", messages)
			},
		},
		{
			name: "summarizeMessagesWithInstructions",
			run: func(ctx context.Context) (string, error) {
				return handler.summarizeMessagesWithInstructions(ctx, 990202, messages, "focus")
			},
		},
	}

	type inherited struct {
		name         string
		ctx          func(*testing.T) context.Context
		present      bool
		scope        requeststate.ToolScope
		initialGrant bool
	}
	scoped := func(scope requeststate.ToolScope) func(*testing.T) context.Context {
		return func(t *testing.T) context.Context {
			return requeststate.WithGraphToolsGrant(requeststate.WithToolScope(t.Context(), scope))
		}
	}
	inheritedCases := []inherited{
		{
			name:         "missing scope",
			ctx:          func(t *testing.T) context.Context { return requeststate.WithGraphToolsGrant(t.Context()) },
			initialGrant: true,
		},
		{name: "Main", ctx: scoped(requeststate.ScopeMain), present: true, scope: requeststate.ScopeMain, initialGrant: true},
		{name: "SubagentLeaf", ctx: scoped(requeststate.ScopeSubagentLeaf), present: true, scope: requeststate.ScopeSubagentLeaf, initialGrant: true},
		{name: "Orchestrator", ctx: scoped(requeststate.ScopeOrchestrator), present: true, scope: requeststate.ScopeOrchestrator, initialGrant: true},
		{name: "Cron", ctx: scoped(requeststate.ScopeCron), present: true, scope: requeststate.ScopeCron, initialGrant: true},
		{name: "Wiki", ctx: scoped(requeststate.ScopeWiki), present: true, scope: requeststate.ScopeWiki, initialGrant: true},
		{name: "Dreaming", ctx: scoped(requeststate.ScopeDreaming), present: true, scope: requeststate.ScopeDreaming, initialGrant: true},
		{
			name: "Main without grant",
			ctx: func(t *testing.T) context.Context {
				return requeststate.WithToolScope(t.Context(), requeststate.ScopeMain)
			},
			present:      true,
			scope:        requeststate.ScopeMain,
			initialGrant: false,
		},
	}

	for routeIdx, r := range routes {
		for inheritedIdx, tc := range inheritedCases {
			t.Run(fmt.Sprintf("%s/%s", r.name, tc.name), func(t *testing.T) {
				probe.reset()
				server, captured := newStatusCaptureServer(t,
					summarizationProbeToolCallScript("call-probe", summarizationScopeProbeName),
					fmt.Sprintf(statusPlainBody, "summary text", 15),
				)
				registerStatusBackend(t,
					fmt.Sprintf("summarization-scope-%d-%d", routeIdx, inheritedIdx),
					models.ModelPurposeSummarization,
					server.URL,
					100000,
				)

				ctx := tc.ctx(t)
				assert.Equal(t, tc.initialGrant, requeststate.GraphToolsGrantFromContext(ctx),
					"fixture must start with the expected inherited grant")
				inheritedScope, inheritedPresent := requeststate.ToolScopeFromContext(ctx)
				assert.Equal(t, tc.present, inheritedPresent)
				if tc.present {
					assert.Equal(t, tc.scope, inheritedScope)
				}

				summary, err := r.run(ctx)
				require.NoError(t, err)
				assert.Equal(t, "summary text", summary)
				require.Len(t, captured(), 2, "a tool-call round and its continuation must reach the backend")

				observations := probe.recorded()
				require.Len(t, observations, 1, "the probe tool must be invoked during summarization")
				assert.True(t, observations[0].scopePresent)
				assert.Equal(t, requeststate.ScopeSummarization, observations[0].scope)
				assert.False(t, observations[0].graphGrant,
					"summarization must withdraw any inherited graph-tools grant")
			})
		}
	}
}
