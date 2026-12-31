package aletheia

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/google/uuid"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/sessionrewrite"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

func runnerApplyOptions(opts []llms.CallOption) llms.CallOptions {
	var applied llms.CallOptions
	for _, opt := range opts {
		opt(&applied)
	}
	return applied
}

type runnerScriptedModel struct {
	mu        sync.Mutex
	responses []*llms.ContentResponse
	calls     int
}

func (m *runnerScriptedModel) GenerateContent(context.Context, []llms.MessageContent, ...llms.CallOption) (*llms.ContentResponse, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	index := m.calls
	m.calls++
	if index >= len(m.responses) {
		return nil, fmt.Errorf("unexpected model call %d", index+1)
	}
	return m.responses[index], nil
}

func (m *runnerScriptedModel) Call(context.Context, string, ...llms.CallOption) (string, error) {
	return "", errors.New("unexpected scalar model call")
}

type runnerStepCompactor struct {
	mu          sync.Mutex
	beforeCalls int
	commits     int
	commitOn    int
}

func (c *runnerStepCompactor) BeforeRequest(context.Context, *[]llms.MessageContent) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.beforeCalls++
	if c.beforeCalls == c.commitOn {
		c.commits++
	}
	return nil
}

func (c *runnerStepCompactor) ObserveResponse(context.Context, lightweight.ResponseObservation) error {
	return nil
}

func (c *runnerStepCompactor) CompactionCount() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.commits
}

func TestBaseRoleCallOptions(t *testing.T) {
	registry := &core.BackendRegistry{}
	backend := runnerRegisterBackend(t, registry, "runner-options", "http://127.0.0.1:0/v1", "gpt-4", func(cfg *config.ModelConfig) {
		cfg.Temperature = 0.25
		cfg.TopP = 0.5
		cfg.FrequencyPenalty = 0.125
		cfg.PresencePenalty = 0.375
		cfg.ThinkingMode = "medium"
	})
	format := runnerSimpleFormat(t, backend)
	cfg := roleConfig{
		name:    "generator",
		backend: backend,
		tools:   []llms.Tool{simpleTool("first"), simpleTool("second")},
		format:  format,
	}

	baseOpts := baseRoleCallOptions(cfg)
	require.Len(t, baseOpts, 7)
	base := runnerApplyOptions(baseOpts)
	assert.InDelta(t, 0.25, base.Temperature, 1e-6)
	assert.InDelta(t, 0.5, base.TopP, 1e-6)
	assert.InDelta(t, 0.125, base.FrequencyPenalty, 1e-6)
	assert.InDelta(t, 0.375, base.PresencePenalty, 1e-6)
	thinking := llms.GetThinkingConfig(&base)
	require.NotNil(t, thinking)
	assert.Equal(t, llms.ThinkingModeMedium, thinking.Mode)
	assert.True(t, thinking.ReturnThinking)
	assert.Zero(t, thinking.BudgetTokens)
	assert.Equal(t, `{"type":"json_object"}`, string(base.RawResponseFormat))
	assert.Zero(t, base.MaxTokens)
	assert.Nil(t, base.ToolChoice)
	assert.Nil(t, base.Functions)
	assert.Empty(t, base.Tools)
	assert.Empty(t, base.Model)

	workingOpts := workingRoleCallOptions(cfg)
	require.Len(t, workingOpts, 8)
	working := runnerApplyOptions(workingOpts)
	assert.Equal(t, []string{"first", "second"}, toolNames(working.Tools))
	assert.InDelta(t, base.Temperature, working.Temperature, 1e-9)
	assert.InDelta(t, base.TopP, working.TopP, 1e-9)
	assert.InDelta(t, base.FrequencyPenalty, working.FrequencyPenalty, 1e-9)
	assert.InDelta(t, base.PresencePenalty, working.PresencePenalty, 1e-9)
	assert.Equal(t, string(base.RawResponseFormat), string(working.RawResponseFormat))
	assert.Zero(t, working.MaxTokens)
	assert.Nil(t, working.ToolChoice)
	assert.Nil(t, working.Functions)
	workingThinking := llms.GetThinkingConfig(&working)
	require.NotNil(t, workingThinking)
	assert.Equal(t, llms.ThinkingModeMedium, workingThinking.Mode)
	assert.True(t, workingThinking.ReturnThinking)
	assert.Zero(t, workingThinking.BudgetTokens)

	assert.Len(t, baseOpts, 7)
	assert.Empty(t, runnerApplyOptions(baseOpts).Tools)
	assert.NotSame(t, &baseOpts[0], &workingOpts[0])
	baseAgain := baseRoleCallOptions(cfg)
	workingAgain := workingRoleCallOptions(cfg)
	assert.NotSame(t, &baseOpts[0], &baseAgain[0])
	assert.NotSame(t, &workingOpts[0], &workingAgain[0])
	assert.Len(t, baseAgain, 7)
	assert.Len(t, workingAgain, 8)

	noTools := cfg
	noTools.tools = nil
	noToolsOpts := workingRoleCallOptions(noTools)
	assert.Len(t, noToolsOpts, 7)
	assert.Empty(t, runnerApplyOptions(noToolsOpts).Tools)
}

func TestTerminalChoiceClassification(t *testing.T) {
	cases := []struct {
		name    string
		resp    *llms.ContentResponse
		wantErr error
	}{
		{name: "nil response", resp: nil, wantErr: errRoleNoResponse},
		{name: "no choices", resp: &llms.ContentResponse{}, wantErr: errRoleNoChoices},
		{name: "nil first choice", resp: &llms.ContentResponse{Choices: []*llms.ContentChoice{nil}}, wantErr: errRoleNilChoice},
	}
	messages := make(map[string]struct{}, len(cases))
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			choice, err := terminalChoice(tc.resp)
			assert.Nil(t, choice)
			require.ErrorIs(t, err, tc.wantErr)
			messages[err.Error()] = struct{}{}
		})
	}
	assert.Len(t, messages, len(cases), "each classification must have a distinct message")
	assert.NotErrorIs(t, errRoleNoResponse, errRoleNoChoices)
	assert.NotErrorIs(t, errRoleNoChoices, errRoleNilChoice)

	valid := &llms.ContentChoice{Content: "final"}
	choice, err := terminalChoice(&llms.ContentResponse{Choices: []*llms.ContentChoice{valid}})
	require.NoError(t, err)
	assert.Same(t, valid, choice)
}

func TestRoleUsageSnapshotAndAddTo(t *testing.T) {
	collector := &lightweight.UsageCollector{}
	model := &runnerScriptedModel{responses: []*llms.ContentResponse{
		{Choices: []*llms.ContentChoice{{
			GenerationInfo: map[string]any{"PromptTokens": 1, "CompletionTokens": 2, "TotalTokens": 3},
			ToolCalls: []llms.ToolCall{{
				ID:           "call_usage",
				Type:         "function",
				FunctionCall: &llms.FunctionCall{Name: "probe", Arguments: "{}"},
			}},
		}}},
		{Choices: []*llms.ContentChoice{{
			Content:        "done",
			GenerationInfo: map[string]any{"PromptTokens": 4, "CompletionTokens": 5, "TotalTokens": 6},
		}}},
	}}
	compactor := &runnerStepCompactor{commitOn: 2}
	agent := lightweight.New(model, &runnerExecutor{},
		lightweight.WithSessionCompactor(compactor),
		lightweight.WithUsageCollector(collector),
	)
	history := lightweight.BuildHistory("sys", "task", nil)
	resp, err := agent.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.NotNil(t, resp)

	snap := snapshotRoleUsage(collector, nil)
	assert.Equal(t, lightweight.ExecutionUsage{
		Compacted: lightweight.TokenUsage{PromptTokens: 1, CompletionTokens: 2, TotalTokens: 3},
		Current:   lightweight.TokenUsage{PromptTokens: 4, CompletionTokens: 5, TotalTokens: 6},
	}, snap.working)
	assert.Zero(t, snap.summary)

	// A returned snapshot is a detached value; later observations only change
	// the live collector.
	collector.Observe(map[string]any{"TotalTokens": int64(99)})
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 4, CompletionTokens: 5, TotalTokens: 6}, snap.working.Current)
	later := snapshotRoleUsage(collector, nil)
	assert.Equal(t, lightweight.TokenUsage{TotalTokens: 99}, later.working.Current)

	registry := &core.BackendRegistry{}
	backend := runnerRegisterBackend(t, registry, "runner-usage-session", "http://127.0.0.1:0/v1", "gpt-4", nil)
	pool := agentpool.New(agentpool.WithMaxWorkers(1))
	t.Cleanup(pool.StopAndWait)
	appSession, err := sessionrewrite.NewSession(sessionrewrite.SessionParams{
		Compaction: config.CompactionConfig{
			TargetRatio:       0.5,
			TriggerRatio:      0.75,
			GenerationReserve: 200,
			ArchiveDir:        t.TempDir(),
		},
		Registry:      registry,
		Pool:          pool,
		Running:       backend,
		BackendName:   backend.GetName(),
		ContextTokens: backend.GetContextLength(),
		Layout:        sessioncompact.NewMinimalLayout(2),
		Identity:      "runner-usage",
		Logger:        roleLogger("generator"),
	})
	require.NoError(t, err)
	withSession := snapshotRoleUsage(collector, appSession)
	assert.Equal(t, lightweight.TokenUsage{TotalTokens: 99}, withSession.working.Current)
	assert.Zero(t, withSession.summary)

	value := roleUsageSnapshot{
		working: lightweight.ExecutionUsage{
			Compacted: lightweight.TokenUsage{PromptTokens: 1, CompletionTokens: 2, TotalTokens: 3},
			Current:   lightweight.TokenUsage{PromptTokens: 4, CompletionTokens: 5, TotalTokens: 6},
		},
		summary: lightweight.TokenUsage{PromptTokens: 7, CompletionTokens: 8, TotalTokens: 9},
	}
	roleTotal := lightweight.TokenUsage{PromptTokens: 10, CompletionTokens: 20, TotalTokens: 30}
	compactionTotal := lightweight.TokenUsage{PromptTokens: 100, CompletionTokens: 200, TotalTokens: 300}
	value.addTo(&roleTotal, &compactionTotal)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 15, CompletionTokens: 27, TotalTokens: 39}, roleTotal)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 107, CompletionTokens: 208, TotalTokens: 309}, compactionTotal)

	value.addTo(nil, nil)
	roleOnly := lightweight.TokenUsage{}
	value.addTo(&roleOnly, nil)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 5, CompletionTokens: 7, TotalTokens: 9}, roleOnly)
	compactionOnly := lightweight.TokenUsage{}
	value.addTo(nil, &compactionOnly)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 7, CompletionTokens: 8, TotalTokens: 9}, compactionOnly)
}

func TestRoleIdentityAndLogger(t *testing.T) {
	first := newRoleIdentity("generator")
	second := newRoleIdentity("generator")
	assert.NotEqual(t, first, second)
	assert.Regexp(t, runnerUUIDIdentityPattern, first)
	assert.Regexp(t, runnerUUIDIdentityPattern, second)
	suffix := strings.TrimPrefix(first, "generator_")
	_, err := uuid.Parse(suffix)
	require.NoError(t, err)

	logger := roleLogger("generator")
	require.NotNil(t, logger)
	other := roleLogger("reviser")
	require.NotNil(t, other)
	assert.NotSame(t, logger, other)
}

func TestBuildRoleHistory(t *testing.T) {
	t.Run("missing builder", func(t *testing.T) {
		_, err := buildRoleHistory(roleConfig{}, runState{})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "role history builder is not configured")
	})

	t.Run("builder error preserves identity", func(t *testing.T) {
		sentinel := errors.New("history build failure")
		cfg := roleConfig{history: func(runState) ([]llms.MessageContent, error) {
			return nil, sentinel
		}}
		_, err := buildRoleHistory(cfg, runState{})
		require.ErrorIs(t, err, sentinel)
		assert.Contains(t, err.Error(), "build role history")
	})

	t.Run("empty history", func(t *testing.T) {
		cfg := roleConfig{history: func(runState) ([]llms.MessageContent, error) {
			return []llms.MessageContent{}, nil
		}}
		_, err := buildRoleHistory(cfg, runState{})
		require.ErrorIs(t, err, errRoleEmptyHistory)
	})

	t.Run("fresh slice per call", func(t *testing.T) {
		calls := 0
		cfg := roleConfig{history: func(in runState) ([]llms.MessageContent, error) {
			calls++
			return []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, in.problem)}, nil
		}}
		first, err := buildRoleHistory(cfg, runState{problem: "first-problem"})
		require.NoError(t, err)
		second, err := buildRoleHistory(cfg, runState{problem: "second-problem"})
		require.NoError(t, err)
		assert.Equal(t, 2, calls)
		require.Len(t, first, 1)
		require.Len(t, second, 1)
		assert.Equal(t, "first-problem", roleProtocolMessageText(t, first[0]))
		assert.Equal(t, "second-problem", roleProtocolMessageText(t, second[0]))
		assert.NotSame(t, &first[0], &second[0])
	})
}

func TestEmptyDeclarationsDropExecutor(t *testing.T) {
	server := newRunnerServer(t,
		runnerToolReply(runnerCall("call_e1", "probe", `{}`)),
		runnerTextReply("MUST-NOT-RUN", nil),
	)
	registry := &core.BackendRegistry{}
	backend := runnerRegisterBackend(t, registry, "runner-empty-tools", server.URL(), "gpt-4", nil)
	pool := runnerNewPool(t, 0)
	solver := &Solver{deps: Dependencies{
		Backend:    backend,
		Registry:   registry,
		Pool:       pool,
		Compaction: runnerEdgePolicy(t.TempDir()),
	}}
	executor := &runnerExecutor{}
	decodeCalls := 0
	cfg := runnerConfigFor(t, backend,
		runnerStaticHistory("sys", "task"), nil, executor,
		func(raw string) (reply, error) {
			decodeCalls++
			return reply{content: raw}, nil
		})
	require.NotNil(t, cfg.executor)

	got, err := solver.runRole(t.Context(), cfg, runState{})
	require.ErrorIs(t, err, lightweight.ErrUnexpectedToolCalls)
	assert.Empty(t, got.content)
	assert.Zero(t, executor.callCount())
	assert.Zero(t, decodeCalls)
	assert.Equal(t, 1, server.requestCount())
	assert.Empty(t, runnerApplyOptions(workingRoleCallOptions(cfg)).Tools)
	assert.False(t, server.requests()[0].hasField("tools"))
}
