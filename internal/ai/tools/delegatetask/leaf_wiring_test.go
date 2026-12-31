package delegatetask

import (
	"context"
	"regexp"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

// leafWiringMockLLM satisfies llms.Model for the compactor constructor; the
// instrument never calls it during construction.
type leafWiringMockLLM struct{}

func (m *leafWiringMockLLM) GenerateContent(ctx context.Context, messages []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	return &llms.ContentResponse{}, nil
}

func (m *leafWiringMockLLM) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	return "", nil
}

// setDelegateTaskConfig installs a global config carrying the given
// delegate_task timeout and restores the previous config on cleanup.
func setDelegateTaskConfig(t *testing.T, timeout string) {
	t.Helper()
	prev := config.GetConfig()
	config.SetConfig(&config.Config{
		DelegateTask: config.DelegateTaskConfig{Timeout: timeout},
	})
	t.Cleanup(func() { config.SetConfig(prev) })
}

func TestResolveTimeout(t *testing.T) {
	tests := []struct {
		name      string
		timeout   string
		nilConfig bool
		want      time.Duration
		wantWarn  bool
	}{
		{name: "default", timeout: "70m", want: 70 * time.Minute},
		{name: "valid above floor", timeout: "90m", want: 90 * time.Minute},
		{name: "below floor falls back", timeout: "20m", want: 70 * time.Minute},
		{name: "garbage falls back with warn", timeout: "not-a-duration", want: 70 * time.Minute, wantWarn: true},
		{name: "empty selects default", timeout: "", want: 70 * time.Minute},
		{name: "nil config falls back", nilConfig: true, want: 70 * time.Minute},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			if tc.nilConfig {
				prev := config.GetConfig()
				config.SetConfig(nil)
				t.Cleanup(func() { config.SetConfig(prev) })
			} else {
				setDelegateTaskConfig(t, tc.timeout)
			}

			core, obs := observer.New(zapcore.DebugLevel)
			logger := &logging.Logger{SugaredLogger: zap.New(core).Sugar()}

			got := resolveTimeout(logger)
			assert.Equal(t, tc.want, got)

			warned := false
			for _, e := range obs.FilterLevelExact(zapcore.WarnLevel).All() {
				if e.Message == "configured delegate_task timeout is invalid; falling back to the 70m default" {
					warned = true
				}
			}
			assert.Equal(t, tc.wantWarn, warned)
		})
	}
}

// TestBuildAgentTask_CarriesTimeout: the pool task carries the same timeout
// as the tool cap - the two deadline wraps move together.
func TestBuildAgentTask_CarriesTimeout(t *testing.T) {
	agent := lightweight.New(&leafWiringMockLLM{}, nil)
	history := []llms.MessageContent{}

	task := buildAgentTask(agent, &history, nil, 45*time.Minute)

	require.NotNil(t, task)
	assert.Equal(t, 45*time.Minute, task.Timeout)
	assert.Same(t, agent, task.Agent)
}

func TestNewLeafIdentity(t *testing.T) {
	pattern := regexp.MustCompile(`^leaf_\d+_\d+$`)

	first := newLeafIdentity(42)
	second := newLeafIdentity(42)
	assert.Regexp(t, pattern, first)
	assert.NotEqual(t, first, second, "leaf identities must be unique across rapid builds")
}

// setLeafEnabled installs a global config with the leaf-compaction flag set
// as requested, restoring the previous config on cleanup.
func setLeafEnabled(t *testing.T, enabled bool) {
	t.Helper()
	prev := config.GetConfig()
	orch := config.DefaultOrchestratorConfig()
	orch.Compaction.LeafEnabled = enabled
	config.SetConfig(&config.Config{Orchestrator: orch})
	t.Cleanup(func() { config.SetConfig(prev) })
}

// captureLeafLogs swaps the logging singleton's zap core for an observer.
func captureLeafLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, obs := observer.New(zapcore.DebugLevel)
	g := logging.GetLogger()
	orig := g.SugaredLogger
	g.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() { g.SugaredLogger = orig })
	return obs
}

func TestLeafCompactionSession_DisabledByDefault(t *testing.T) {
	setLeafEnabled(t, false)
	backend := mockLeafBackend{name: "default", contextLength: 1000}
	assert.False(t, leafCompactionEnabled(config.GetConfig()), "leaf compaction off must not be enabled")

	session, err := leafCompactionSession(config.GetConfig(), backend, 7, nil, logging.GetLogger(), sessioncompact.NewMinimalLayout(0), true)
	require.Error(t, err)
	assert.Nil(t, session, "disabled leaf compaction must not build session state")
	assert.Contains(t, err.Error(), "disabled")
}

func TestLeafCompactionSession_Enabled(t *testing.T) {
	setLeafEnabled(t, true)
	appLogger := logging.GetLogger()
	obs := captureLeafLogs(t)
	ctx := config.GetConfig()
	ctx.AgentPool = config.DefaultAgentPoolConfig()
	coreBackend := registerLeafCoreBackend(t, "leaf-meta-backend", 1000, 800)
	backend := mockLeafBackend{
		name:          "leaf-meta-backend",
		contextLength: 1000,
		maxTokens:     800,
		coreBackend:   coreBackend,
	}

	tools := []llms.Tool{
		{Type: "function", Function: &llms.FunctionDefinition{Name: "read_file"}},
	}
	session, err := leafCompactionSession(ctx, backend, 7, tools, appLogger, sessioncompact.NewMinimalLayout(0), true)
	require.NoError(t, err)
	assert.NotNil(t, session, "leaf compaction on must wire a fresh session")
	assert.NotNil(t, session.Session)
	assert.NotNil(t, session.Rewriter)

	// The non-zero max_tokens hint must reach limit planning: 800 leaves the
	// default 1000-token window unusable and triggers the documented
	// correction warning (1000 target 500, corrected reserve 250).
	entries := obs.FilterMessage("automatic generation reserve corrected").All()
	require.Len(t, entries, 1)
	fields := entries[0].ContextMap()
	assert.Equal(t, "leaf-meta-backend", fields["backend"])
	assert.Equal(t, int64(1000), fields["capacity"])
	assert.Equal(t, int64(800), fields["original_reserve"])
	assert.Equal(t, int64(250), fields["corrected_reserve"])
}

func registerLeafCoreBackend(t *testing.T, name string, contextLength, maxTokens int) *core.Backend {
	t.Helper()
	registry := core.GetBackendRegistry()
	cfg := config.ModelConfig{
		Name:          name,
		Purpose:       models.ModelPurposeAgent,
		ContextLength: contextLength,
		MaxTokens:     maxTokens,
	}
	require.NoError(t, registry.RegisterBackend(name, cfg, true, models.ModelPurposeAgent, nil))
	t.Cleanup(func() { _ = registry.RemoveBackend(name) })
	backend, err := registry.GetBackend(name)
	require.NoError(t, err)
	return backend
}

// TestLeafCompactionSession_FileReadWarning: the warning fires when the
// wired leaf toolset cannot read archives back, and stays silent when it
// can.
func TestLeafCompactionSession_FileReadWarning(t *testing.T) {
	t.Run("no file-read tool warns", func(t *testing.T) {
		setLeafEnabled(t, true)
		obs := captureLeafLogs(t)

		tools := []llms.Tool{
			{Type: "function", Function: &llms.FunctionDefinition{Name: "websearch"}},
		}
		appCfg := config.GetConfig()
		appCfg.AgentPool = config.DefaultAgentPoolConfig()
		session, err := leafCompactionSession(appCfg, mockLeafBackend{name: "default", contextLength: 1000}, 7, tools, logging.GetLogger(), sessioncompact.NewMinimalLayout(0), true)
		require.NoError(t, err)
		require.NotNil(t, session)

		warned := false
		for _, e := range obs.FilterLevelExact(zapcore.WarnLevel).All() {
			if e.Message == "leaf compaction is enabled but the leaf toolset has no file-read tool; the leaf cannot read compaction archives back" {
				warned = true
			}
		}
		assert.True(t, warned, "a leaf without file-read capability must be flagged at start")
	})

	t.Run("mcp-prefixed read tool counts", func(t *testing.T) {
		setLeafEnabled(t, true)
		obs := captureLeafLogs(t)

		tools := []llms.Tool{
			{Type: "function", Function: &llms.FunctionDefinition{Name: "mcp_filesystem_read_file"}},
		}
		appCfg := config.GetConfig()
		appCfg.AgentPool = config.DefaultAgentPoolConfig()
		session, err := leafCompactionSession(appCfg, mockLeafBackend{name: "default", contextLength: 1000}, 7, tools, logging.GetLogger(), sessioncompact.NewMinimalLayout(0), true)
		require.NoError(t, err)
		require.NotNil(t, session)

		for _, e := range obs.FilterLevelExact(zapcore.WarnLevel).All() {
			assert.NotContains(t, e.Message, "no file-read tool",
				"an MCP-prefixed file-read tool satisfies read-back capability")
		}
	})
}
