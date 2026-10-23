package delegatetask

import (
	"context"
	"regexp"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/pkg/config"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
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

func TestLeafCompactionHook_DisabledByDefault(t *testing.T) {
	setLeafEnabled(t, false)
	logger := &logging.Logger{}

	hook := leafCompactionHook(&leafWiringMockLLM{}, 1000, 7, nil, logger, llms.ThinkingModeXHigh)
	assert.Nil(t, hook, "leaf compaction off must yield a nil hook - no compactor is built")
}

func TestLeafCompactionHook_Enabled(t *testing.T) {
	setLeafEnabled(t, true)
	logger := &logging.Logger{}

	tools := []llms.Tool{
		{Type: "function", Function: &llms.FunctionDefinition{Name: "read_text_file"}},
	}
	hook := leafCompactionHook(&leafWiringMockLLM{}, 1000, 7, tools, logger, llms.ThinkingModeXHigh)
	assert.NotNil(t, hook, "leaf compaction on must wire the hook")
}

// TestLeafCompactionHook_FileReadWarning: the FR-32 warning fires when the
// wired leaf toolset cannot read archives back, and stays silent when it
// can.
func TestLeafCompactionHook_FileReadWarning(t *testing.T) {
	t.Run("no file-read tool warns", func(t *testing.T) {
		setLeafEnabled(t, true)
		obs := captureLeafLogs(t)

		tools := []llms.Tool{
			{Type: "function", Function: &llms.FunctionDefinition{Name: "websearch"}},
		}
		hook := leafCompactionHook(&leafWiringMockLLM{}, 1000, 7, tools, logging.GetLogger(), llms.ThinkingModeXHigh)
		require.NotNil(t, hook)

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
			{Type: "function", Function: &llms.FunctionDefinition{Name: "mcp_filesystem_read_text_file"}},
		}
		hook := leafCompactionHook(&leafWiringMockLLM{}, 1000, 7, tools, logging.GetLogger(), llms.ThinkingModeXHigh)
		require.NotNil(t, hook)

		for _, e := range obs.FilterLevelExact(zapcore.WarnLevel).All() {
			assert.NotContains(t, e.Message, "no file-read tool",
				"an MCP-prefixed file-read tool satisfies read-back capability")
		}
	})
}
