package tools

import (
	"context"
	"errors"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// setAletheiaWiringConfig installs a global config carrying the given Aletheia
// settings and a valid compaction policy, restoring the previous config on
// cleanup. It initializes the global config first so the test outcome does not
// depend on test order.
func setAletheiaWiringConfig(t *testing.T, cfg config.AletheiaConfig) {
	t.Helper()
	setupTestConfig()
	prev := config.GetConfig()
	next := config.Config{}
	if prev != nil {
		next = *prev
	}
	next.Aletheia = cfg
	next.Orchestrator.Compaction = config.DefaultOrchestratorConfig().Compaction
	next.Orchestrator.Compaction.ArchiveDir = t.TempDir()
	config.SetConfig(&next)
	t.Cleanup(func() { config.SetConfig(prev) })
}

// registerAletheiaBackend registers a local-client backend usable by the
// constructor and removes it on cleanup.
func registerAletheiaBackend(t *testing.T, name string) *core.Backend {
	t.Helper()
	modelCfg := config.ModelConfig{
		Name:          name,
		URL:           "http://127.0.0.1:0/v1",
		APIKey:        "test-key",
		Model:         "test-model",
		Purpose:       models.ModelPurposeChat,
		ContextLength: 20000,
		MaxTokens:     500,
	}
	client, err := openai.New(
		openai.WithModel(modelCfg.Model),
		openai.WithBaseURL(modelCfg.URL),
		openai.WithToken(modelCfg.APIKey),
	)
	require.NoError(t, err)
	registry := core.GetBackendRegistry()
	require.NoError(t, registry.RegisterBackend(name, modelCfg, true, modelCfg.Purpose, client))
	t.Cleanup(func() { _ = registry.RemoveBackend(name) })
	backend, err := registry.GetBackend(name)
	require.NoError(t, err)
	return backend
}

// clearAletheiaRegistration removes any pre-existing aletheia registration
// before a test and restores the prior registry state on cleanup.
func clearAletheiaRegistration(t *testing.T) {
	t.Helper()
	registry := GetLangChainToolRegistry()
	prior, priorErr := registry.GetTool("aletheia")
	if priorErr == nil {
		require.NoError(t, registry.RemoveTool("aletheia"))
	}
	t.Cleanup(func() {
		if priorErr == nil {
			assert.NoError(t, registry.RegisterTool(prior))
			return
		}
		_ = registry.RemoveTool("aletheia")
	})
}

type closeFunc func() error

func (f closeFunc) Close() error { return f() }

func TestAletheiaRegistration_Disabled(t *testing.T) {
	clearAletheiaRegistration(t)
	// The zero config is sufficient because the Enabled gate runs before tool
	// construction, settings validation, and backend resolution.
	setAletheiaWiringConfig(t, config.AletheiaConfig{Enabled: false})

	executor, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err)
	require.NotNil(t, executor)
	t.Cleanup(func() { _ = executor.Close() })

	assert.Nil(t, executor.aletheiaShutdown, "disabled feature must not store a shutdown handle")
	_, err = executor.GetTool("aletheia")
	assert.ErrorIs(t, err, ErrToolNotFound)
	assert.NotContains(t, executor.ListTools(), "aletheia")
	assert.NotContains(t, schemaNames(executor.GetToolSchemas()), "aletheia")
	require.NoError(t, executor.Close())
}

func TestAletheiaRegistration_Enabled(t *testing.T) {
	clearAletheiaRegistration(t)
	registerAletheiaBackend(t, "aletheia-registration-test")
	cfg := config.DefaultAletheiaConfig()
	cfg.Enabled = true
	cfg.GeneratorBackend = "aletheia-registration-test"
	cfg.VerifierBackend = ""
	cfg.ReviserBackend = ""
	setAletheiaWiringConfig(t, cfg)

	executor, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err)
	t.Cleanup(func() { _ = executor.Close() })

	tool, err := executor.GetTool("aletheia")
	require.NoError(t, err)
	assert.Equal(t, "aletheia", tool.Name())
	assert.False(t, tool.HasRequestScopedState())
	schema := tool.GetOpenAISchema()
	require.NotNil(t, schema.Function)
	assert.Equal(t, "aletheia", schema.Function.Name)
	assert.NotEmpty(t, schema.Function.Description)
	params, ok := schema.Function.Parameters.(map[string]any)
	require.True(t, ok, "schema parameters must be an object")
	properties, ok := params["properties"].(map[string]any)
	require.True(t, ok, "schema properties must be an object")
	assert.Contains(t, properties, "problem")
	assert.Contains(t, properties, "mode")
	require.NotNil(t, executor.aletheiaShutdown)

	_, err = executor.GetTool("aletheia_verify")
	assert.ErrorIs(t, err, ErrToolNotFound, "no separate verify tool is registered")

	require.NoError(t, executor.Close())
}

func TestAletheiaRegistration_UnknownBackendFailsStartup(t *testing.T) {
	clearAletheiaRegistration(t)
	cfg := config.DefaultAletheiaConfig()
	cfg.Enabled = true
	cfg.GeneratorBackend = "aletheia-missing-backend"
	cfg.VerifierBackend = ""
	cfg.ReviserBackend = ""
	setAletheiaWiringConfig(t, cfg)

	executor, err := NewToolExecutor(newMockRepository())
	require.Error(t, err)
	assert.Nil(t, executor)
	assert.Contains(t, err.Error(), "generator")
	assert.Contains(t, err.Error(), "aletheia-missing-backend")
	_, lookupErr := GetLangChainToolRegistry().GetTool("aletheia")
	assert.ErrorIs(t, lookupErr, ErrToolNotFound)
}

// typedNilTool reports a name from a nil receiver, allowing it to be stored in
// the registry as a typed-nil interface value.
type typedNilTool struct{}

func (*typedNilTool) Name() string                            { return "aletheia_typed_nil_tool" }
func (*typedNilTool) Description() string                     { return "typed-nil fixture" }
func (*typedNilTool) GetOpenAISchema() llms.Tool              { return llms.Tool{} }
func (*typedNilTool) ValidateParameters(map[string]any) error { return nil }
func (*typedNilTool) HasRequestScopedState() bool             { return false }
func (*typedNilTool) Call(context.Context, string) (string, error) {
	return "", nil
}

func TestAletheiaToolSource_RejectsTypedNilTool(t *testing.T) {
	registry := GetLangChainToolRegistry()
	const name = "aletheia_typed_nil_tool"
	require.NoError(t, registry.RegisterTool((*typedNilTool)(nil)))
	t.Cleanup(func() { _ = registry.RemoveTool(name) })

	source := aletheiaToolSource{te: &ToolExecutor{registry: registry}}
	tool, err := source.GetTool(name)
	require.Error(t, err)
	assert.ErrorIs(t, err, ErrToolNotFound)
	assert.True(t, tool == nil, "a typed-nil registry entry must not surface as a non-nil RoleTool")
}

func TestToolExecutorClose_AletheiaShutdownOrderAndErrors(t *testing.T) {
	t.Run("aletheia drains before shell and mcp close", func(t *testing.T) {
		entered := make(chan struct{})
		release := make(chan struct{})
		var order []string
		var shutdownCalls, shellCalls, mcpCalls atomic.Int32
		var deadline time.Time
		hasDeadline := false
		executor := &ToolExecutor{
			aletheiaShutdown: func(ctx context.Context) error {
				shutdownCalls.Add(1)
				order = append(order, "aletheia")
				deadline, hasDeadline = ctx.Deadline()
				close(entered)
				<-release
				return nil
			},
			shellCloser: closeFunc(func() error {
				shellCalls.Add(1)
				order = append(order, "shell")
				return nil
			}),
		}
		stubShellRegistrationMCPClose(t, func() error {
			mcpCalls.Add(1)
			order = append(order, "mcp")
			return nil
		})

		result := make(chan error, 1)
		go func() { result <- executor.Close() }()

		<-entered
		assert.Zero(t, shellCalls.Load(), "shell must not close while Aletheia drains")
		assert.Zero(t, mcpCalls.Load(), "MCP must not close while Aletheia drains")
		require.True(t, hasDeadline, "Aletheia shutdown must receive a drain deadline")
		remaining := time.Until(deadline)
		assert.Greater(t, remaining, time.Duration(0))
		assert.LessOrEqual(t, remaining, 10*time.Second)

		close(release)
		require.NoError(t, <-result)
		assert.Equal(t, int32(1), shutdownCalls.Load())
		assert.Equal(t, int32(1), shellCalls.Load())
		assert.Equal(t, int32(1), mcpCalls.Load())
		assert.Equal(t, []string{"aletheia", "shell", "mcp"}, order)
	})

	t.Run("all closer errors are joined and every closer runs once", func(t *testing.T) {
		aletheiaErr := errors.New("aletheia shutdown sentinel")
		shellErr := errors.New("shell closer sentinel")
		mcpErr := errors.New("mcp closer sentinel")
		var order []string
		var shutdownCalls, shellCalls, mcpCalls atomic.Int32
		executor := &ToolExecutor{
			aletheiaShutdown: func(context.Context) error {
				shutdownCalls.Add(1)
				order = append(order, "aletheia")
				return aletheiaErr
			},
			shellCloser: closeFunc(func() error {
				shellCalls.Add(1)
				order = append(order, "shell")
				return shellErr
			}),
		}
		stubShellRegistrationMCPClose(t, func() error {
			mcpCalls.Add(1)
			order = append(order, "mcp")
			return mcpErr
		})

		err := executor.Close()
		require.ErrorIs(t, err, aletheiaErr)
		require.ErrorIs(t, err, shellErr)
		require.ErrorIs(t, err, mcpErr)
		assert.Equal(t, int32(1), shutdownCalls.Load())
		assert.Equal(t, int32(1), shellCalls.Load())
		assert.Equal(t, int32(1), mcpCalls.Load())
		assert.Equal(t, []string{"aletheia", "shell", "mcp"}, order)
		assert.Contains(t, err.Error(), aletheiaErr.Error())
		assert.Contains(t, err.Error(), shellErr.Error())
		assert.Contains(t, err.Error(), mcpErr.Error())
	})

	t.Run("aletheia error alone still closes shell and mcp", func(t *testing.T) {
		aletheiaErr := errors.New("aletheia shutdown sentinel")
		shellCloser := &shellRegistrationCloser{}
		mcpCalls := 0
		stubShellRegistrationMCPClose(t, func() error {
			mcpCalls++
			return nil
		})
		executor := &ToolExecutor{
			aletheiaShutdown: func(context.Context) error { return aletheiaErr },
			shellCloser:      shellCloser,
		}

		err := executor.Close()
		require.ErrorIs(t, err, aletheiaErr)
		assert.Equal(t, 1, shellCloser.calls)
		assert.Equal(t, 1, mcpCalls)
	})

	t.Run("nil shutdown keeps existing close behavior", func(t *testing.T) {
		shellCloser := &shellRegistrationCloser{}
		mcpCalls := 0
		stubShellRegistrationMCPClose(t, func() error {
			mcpCalls++
			return nil
		})
		executor := &ToolExecutor{shellCloser: shellCloser}

		require.NoError(t, executor.Close())
		assert.Equal(t, 1, shellCloser.calls)
		assert.Equal(t, 1, mcpCalls)
	})
}
