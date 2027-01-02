package aletheia

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/graph"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/structuredoutput"
)

const (
	runnerCorrectionRawBlank     = `{"decision":"propose","content":"   "}`
	runnerCorrectionRawBogus     = `{"decision":"bogus","content":"x"}`
	runnerCorrectionRawMalformed = "not-json"
)

func runnerCorrectionValidation(t *testing.T, protocol *roleProtocol, raw string) *structuredoutput.ValidationError {
	t.Helper()
	_, err := protocol.decodeGenerator(raw)
	require.Error(t, err)
	validation, ok := errors.AsType[*structuredoutput.ValidationError](err)
	require.True(t, ok, "expected validation error for %q, got %T: %v", raw, err, err)
	return validation
}

func runnerProtocolDecode(protocol *roleProtocol) func(string) (reply, error) {
	return func(raw string) (reply, error) {
		decoded, err := protocol.decodeGenerator(raw)
		if err != nil {
			return reply{}, err
		}
		return reply{decision: decoded.Decision, content: decoded.Content}, nil
	}
}

func runnerCorrectionDeps(t *testing.T, serverURL, model string, mutate func(*config.ModelConfig)) (Dependencies, *core.Backend) {
	t.Helper()
	registry := &core.BackendRegistry{}
	backend := runnerRegisterBackend(t, registry, "runner-correction", serverURL, model, mutate)
	pool := runnerNewPool(t, 0)
	return Dependencies{
		Backend:    backend,
		Registry:   registry,
		Pool:       pool,
		Compaction: runnerEdgePolicy(t.TempDir()),
	}, backend
}

func runnerCorrectionSolver(t *testing.T, deps Dependencies) *Solver {
	t.Helper()
	return &Solver{deps: deps, cfg: solverSettings{maxValidationRetries: 2}}
}

func runnerNewCorrectionSolver(t *testing.T, serverURL string, opts ...Option) (*Solver, *core.Backend) {
	t.Helper()
	deps, backend := runnerCorrectionDeps(t, serverURL, "gpt-4", nil)
	solver, err := New(deps, opts...)
	require.NoError(t, err)
	return solver, backend
}

func runnerCorrectionCompactionFixture(
	t *testing.T,
	archiveDir string,
	working, summaries *runnerServer,
	retries int,
) (*Solver, *core.Backend) {
	t.Helper()
	registry := &core.BackendRegistry{}
	backend := runnerRegisterBackend(t, registry, "runner-correction-work", working.URL(), "gpt-4", func(cfg *config.ModelConfig) {
		cfg.ContextLength = 1400
	})
	runnerRegisterBackend(t, registry, "runner-correction-summary", summaries.URL(), "gpt-4", func(cfg *config.ModelConfig) {
		cfg.Purpose = models.ModelPurposeSummarization
		cfg.ContextLength = 8000
	})
	pool := runnerNewPool(t, 0)
	return &Solver{
		deps: Dependencies{
			Backend:    backend,
			Registry:   registry,
			Pool:       pool,
			Compaction: runnerCompactionPolicy(archiveDir),
		},
		cfg: solverSettings{maxValidationRetries: retries},
	}, backend
}

func runnerWireAssistantContentCount(req runnerWireRequest, content string) int {
	count := 0
	for _, msg := range req.Messages {
		if msg.Role == "assistant" && len(msg.ToolCalls) == 0 && msg.Content == content {
			count++
		}
	}
	return count
}

func runnerAssertNoToolRequest(t *testing.T, req runnerWireRequest, label string) {
	t.Helper()
	assert.False(t, req.hasField("tools"), label)
	assert.False(t, req.hasField("functions"), label)
	assert.False(t, req.hasField("tool_choice"), label)
	assert.Empty(t, req.Tools, label)
	assert.Empty(t, req.Functions, label)
	assert.Empty(t, req.ToolChoice, label)
	assert.False(t, req.hasField("max_tokens"), label)
	assert.False(t, req.hasField("max_completion_tokens"), label)
}

func runnerAssertSameWireSettings(t *testing.T, first, other runnerWireRequest, label string) {
	t.Helper()
	assert.Equal(t, first.Model, other.Model, label)
	assert.Equal(t, string(first.ResponseFormat), string(other.ResponseFormat), label)
	assert.Equal(t, first.Temperature, other.Temperature, label)
	assert.Equal(t, first.TopP, other.TopP, label)
	assert.Equal(t, first.FrequencyPenalty, other.FrequencyPenalty, label)
	assert.Equal(t, first.PresencePenalty, other.PresencePenalty, label)
	assert.Equal(t, first.ReasoningEffort, other.ReasoningEffort, label)
	assert.Equal(t, first.MaxTokens, other.MaxTokens, label)
	assert.Equal(t, first.MaxCompletionTokens, other.MaxCompletionTokens, label)
}

func TestRoleCorrection_TwoRejectionsThenSuccess(t *testing.T) {
	protocol := mustRoleProtocol(t, "", nil)
	rawA := runnerCorrectionRawBlank
	rawB := runnerCorrectionRawBogus
	rawC := roleProtocolRawJSON(t, "propose", "final")
	server := newRunnerServer(t,
		&runnerResponse{content: rawA, reasoning: "reason-A", usage: runnerTotalUsage(10)},
		&runnerResponse{content: rawB, reasoning: "reason-B", usage: runnerTotalUsage(11)},
		&runnerResponse{content: rawC, reasoning: "reason-C", usage: runnerTotalUsage(12)},
	)
	deps, backend := runnerCorrectionDeps(t, server.URL(), "gpt-4", nil)
	solver := runnerCorrectionSolver(t, deps)
	cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "CORRECTION-PROBLEM"}, nil, nil)

	got, err := solver.runRole(t.Context(), cfg, runState{problem: "CORRECTION-PROBLEM"})
	require.NoError(t, err)
	assert.Equal(t, generatorPropose, got.decision)
	assert.Equal(t, "final", got.content)
	assert.NotContains(t, got.content, "reason-C")
	assert.Equal(t, lightweight.ExecutionUsage{
		Current: lightweight.TokenUsage{TotalTokens: 12},
	}, got.usage.working)
	assert.Zero(t, got.usage.summary)

	assert.Equal(t, 3, server.requestCount())
	assert.Equal(t, uint64(3), solver.deps.Pool.Stats().SubmittedTasks)

	expectedA := runnerCorrectionValidation(t, protocol, rawA).CorrectionMessage()
	expectedB := runnerCorrectionValidation(t, protocol, rawB).CorrectionMessage()
	assert.NotEqual(t, expectedA, expectedB)

	requests := server.requests()
	require.Len(t, requests, 3)
	first, second, third := requests[0], requests[1], requests[2]

	require.Len(t, first.Messages, 2)
	assert.Equal(t, "system", first.Messages[0].Role)
	assert.Equal(t, "user", first.Messages[1].Role)
	assert.Contains(t, first.Messages[1].Content, "CORRECTION-PROBLEM")
	runnerAssertNoToolRequest(t, first, "working request")

	require.Len(t, second.Messages, 4)
	assert.Equal(t, first.Messages[0].Content, second.Messages[0].Content)
	assert.Equal(t, first.Messages[1].Content, second.Messages[1].Content)
	assert.Equal(t, "assistant", second.Messages[2].Role)
	assert.Equal(t, rawA, second.Messages[2].Content)
	assert.Equal(t, "reason-A", second.Messages[2].ReasoningContent)
	assert.Empty(t, second.Messages[2].ToolCalls)
	assert.Equal(t, "user", second.Messages[3].Role)
	assert.Equal(t, expectedA, second.Messages[3].Content)
	assert.Equal(t, 1, runnerWireAssistantContentCount(second, rawA))
	assert.NotContains(t, second.Messages[3].Content, "scripted provider failure")
	assert.NotContains(t, second.Messages[3].Content, "reason-A")
	assert.Equal(t, 1, strings.Count(second.Messages[3].Content, "Validation failed:"))
	assert.Contains(t, second.Messages[3].Content, "Return one complete corrected JSON object matching the schema, without commentary or Markdown fences.")
	runnerAssertNoToolRequest(t, second, "first correction request")
	runnerAssertSameWireSettings(t, first, second, "first correction request settings")

	require.Len(t, third.Messages, 6)
	assert.Equal(t, second.Messages[0].Content, third.Messages[0].Content)
	assert.Equal(t, rawA, third.Messages[2].Content)
	assert.Equal(t, "reason-A", third.Messages[2].ReasoningContent)
	assert.Equal(t, expectedA, third.Messages[3].Content)
	assert.Equal(t, "assistant", third.Messages[4].Role)
	assert.Equal(t, rawB, third.Messages[4].Content)
	assert.Equal(t, "reason-B", third.Messages[4].ReasoningContent)
	assert.Equal(t, "user", third.Messages[5].Role)
	assert.Equal(t, expectedB, third.Messages[5].Content)
	assert.Equal(t, 1, runnerWireAssistantContentCount(third, rawA))
	assert.Equal(t, 1, runnerWireAssistantContentCount(third, rawB))
	runnerAssertNoToolRequest(t, third, "second correction request")
	runnerAssertSameWireSettings(t, first, third, "second correction request settings")
}

func TestRoleCorrection_EmptyCorrectionContentRetries(t *testing.T) {
	protocol := mustRoleProtocol(t, "", nil)
	rawA := runnerCorrectionRawBlank
	rawC := roleProtocolRawJSON(t, "propose", "after-empty")
	server := newRunnerServer(t,
		&runnerResponse{content: rawA, reasoning: "reason-A", usage: runnerTotalUsage(10)},
		&runnerResponse{content: "", reasoning: "r-empty", usage: runnerTotalUsage(11)},
		&runnerResponse{content: rawC, reasoning: "reason-C", usage: runnerTotalUsage(12)},
	)
	deps, backend := runnerCorrectionDeps(t, server.URL(), "gpt-4", nil)
	solver := runnerCorrectionSolver(t, deps)
	cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "EMPTY-CORRECTION"}, nil, nil)

	got, err := solver.runRole(t.Context(), cfg, runState{problem: "EMPTY-CORRECTION"})
	require.NoError(t, err)
	assert.Equal(t, generatorPropose, got.decision)
	assert.Equal(t, "after-empty", got.content)
	assert.Equal(t, lightweight.ExecutionUsage{
		Current: lightweight.TokenUsage{TotalTokens: 12},
	}, got.usage.working)

	requests := server.requests()
	require.Len(t, requests, 3)
	third := requests[2]
	require.Len(t, third.Messages, 6)
	assert.Equal(t, rawA, third.Messages[2].Content)
	assert.Equal(t, runnerCorrectionValidation(t, protocol, rawA).CorrectionMessage(), third.Messages[3].Content)
	assert.Equal(t, "assistant", third.Messages[4].Role)
	assert.Equal(t, "", third.Messages[4].Content)
	assert.Equal(t, "r-empty", third.Messages[4].ReasoningContent)
	assert.Empty(t, third.Messages[4].ToolCalls)
	assert.Equal(t, "user", third.Messages[5].Role)
	assert.Equal(t, runnerCorrectionValidation(t, protocol, "").CorrectionMessage(), third.Messages[5].Content)
	assert.Equal(t, 1, runnerWireAssistantContentCount(third, ""))
	runnerAssertNoToolRequest(t, third, "empty correction retry request")
}

func TestRoleCorrection_ToolRoundThenTwoCorrections(t *testing.T) {
	protocol := mustRoleProtocol(t, "", nil)
	rawA := runnerCorrectionRawBlank
	rawB := runnerCorrectionRawBogus
	rawC := roleProtocolRawJSON(t, "propose", "final-after-tool")
	working := newRunnerServer(t,
		&runnerResponse{
			toolCalls: []runnerToolCall{runnerCall("call-1", "probe", `{"q":"x"}`)},
			reasoning: "r-tool",
			usage:     runnerTotalUsage(10),
		},
		&runnerResponse{content: rawA, reasoning: "r-A", usage: runnerTotalUsage(11)},
		&runnerResponse{content: rawB, reasoning: "r-B", usage: runnerTotalUsage(12)},
		&runnerResponse{content: rawC, reasoning: "r-C", usage: runnerTotalUsage(13)},
	)
	summaries := newRunnerServer(t)
	archiveDir := t.TempDir()
	solver, backend := runnerCorrectionCompactionFixture(t, archiveDir, working, summaries, 2)
	executor := &runnerExecutor{process: func(context.Context, llms.ToolCall) (any, error) {
		return map[string]any{"status": "ok", "items": []string{"a", "b"}}, nil
	}}
	cfg := runnerConfigFor(t, backend,
		runnerStaticHistory(runnerFixedWidth(runnerSystemMarker, 50), runnerFixedWidth(runnerTaskMarker, 200)),
		[]llms.Tool{simpleTool("probe")}, executor, runnerProtocolDecode(protocol))

	got, err := solver.runRole(t.Context(), cfg, runState{})
	require.NoError(t, err)
	assert.Equal(t, generatorPropose, got.decision)
	assert.Equal(t, "final-after-tool", got.content)
	assert.NotContains(t, got.content, "r-C")
	assert.Equal(t, lightweight.ExecutionUsage{
		Current: lightweight.TokenUsage{TotalTokens: 13},
	}, got.usage.working)
	assert.Zero(t, got.usage.summary)
	assert.Equal(t, 1, executor.callCount())
	calls := executor.callsCopy()
	require.Len(t, calls, 1)
	assert.Equal(t, "call-1", calls[0].ID)
	require.NotNil(t, calls[0].FunctionCall)
	assert.Equal(t, "probe", calls[0].FunctionCall.Name)

	assert.Equal(t, 4, working.requestCount())
	assert.Zero(t, summaries.requestCount())
	assert.Empty(t, runnerArchiveDirs(t, archiveDir))
	assert.Equal(t, uint64(3), solver.deps.Pool.Stats().SubmittedTasks)

	requests := working.requests()
	require.Len(t, requests, 4)
	first, second, third, fourth := requests[0], requests[1], requests[2], requests[3]

	assert.Equal(t, []string{"probe"}, first.toolNames())
	require.Len(t, first.Messages, 2)

	assert.Equal(t, []string{"probe"}, second.toolNames())
	require.Len(t, second.Messages, 4)
	assert.Equal(t, "assistant", second.Messages[2].Role)
	assert.Equal(t, "r-tool", second.Messages[2].ReasoningContent)
	require.Len(t, second.Messages[2].ToolCalls, 1)
	assert.Equal(t, "call-1", second.Messages[2].ToolCalls[0].ID)
	assert.Equal(t, "probe", second.Messages[2].ToolCalls[0].Function.Name)
	assert.Equal(t, `{"q":"x"}`, second.Messages[2].ToolCalls[0].Function.Arguments)
	assert.Equal(t, "tool", second.Messages[3].Role)
	assert.Equal(t, "call-1", second.Messages[3].ToolCallID)
	assert.JSONEq(t, `{"status":"ok","items":["a","b"]}`, second.Messages[3].Content)
	runnerAssertSameWireSettings(t, first, second, "working continuation settings")

	expectedA := runnerCorrectionValidation(t, protocol, rawA).CorrectionMessage()
	expectedB := runnerCorrectionValidation(t, protocol, rawB).CorrectionMessage()

	require.Len(t, third.Messages, 6)
	assert.Equal(t, "assistant", third.Messages[2].Role)
	require.Len(t, third.Messages[2].ToolCalls, 1)
	assert.Equal(t, "call-1", third.Messages[2].ToolCalls[0].ID)
	assert.Equal(t, "r-tool", third.Messages[2].ReasoningContent)
	assert.Equal(t, "tool", third.Messages[3].Role)
	assert.Equal(t, "call-1", third.Messages[3].ToolCallID)
	assert.Equal(t, "assistant", third.Messages[4].Role)
	assert.Equal(t, rawA, third.Messages[4].Content)
	assert.Equal(t, "r-A", third.Messages[4].ReasoningContent)
	assert.Empty(t, third.Messages[4].ToolCalls)
	assert.Equal(t, "user", third.Messages[5].Role)
	assert.Equal(t, expectedA, third.Messages[5].Content)
	assert.Equal(t, 1, runnerWireAssistantContentCount(third, rawA))
	runnerAssertNoToolRequest(t, third, "first tool correction request")
	runnerAssertSameWireSettings(t, first, third, "first tool correction settings")

	require.Len(t, fourth.Messages, 8)
	assert.Equal(t, "assistant", fourth.Messages[2].Role)
	require.Len(t, fourth.Messages[2].ToolCalls, 1)
	assert.Equal(t, "tool", fourth.Messages[3].Role)
	assert.Equal(t, rawA, fourth.Messages[4].Content)
	assert.Equal(t, "r-A", fourth.Messages[4].ReasoningContent)
	assert.Equal(t, expectedA, fourth.Messages[5].Content)
	assert.Equal(t, "assistant", fourth.Messages[6].Role)
	assert.Equal(t, rawB, fourth.Messages[6].Content)
	assert.Equal(t, "r-B", fourth.Messages[6].ReasoningContent)
	assert.Equal(t, "user", fourth.Messages[7].Role)
	assert.Equal(t, expectedB, fourth.Messages[7].Content)
	assert.Equal(t, 1, runnerWireAssistantContentCount(fourth, rawA))
	assert.Equal(t, 1, runnerWireAssistantContentCount(fourth, rawB))
	runnerAssertNoToolRequest(t, fourth, "second tool correction request")
	runnerAssertSameWireSettings(t, first, fourth, "second tool correction settings")
}

type runnerCorrectionGraphState struct {
	accepted string
	result   reply
}

func runnerCorrectionGraph(t *testing.T, node func(context.Context) (reply, error)) *graph.Graph[runnerCorrectionGraphState] {
	t.Helper()
	b := graph.NewBuilder[runnerCorrectionGraphState](graph.WithName("role-correction"))
	b.AddNode("generator", func(ctx context.Context, st runnerCorrectionGraphState) (runnerCorrectionGraphState, error) {
		var err error
		st.result, err = node(ctx)
		return st, err
	})
	b.AddEdge(graph.Start, "generator")
	b.AddEdge("generator", graph.End)
	compiled, err := b.Compile()
	require.NoError(t, err)
	return compiled
}

func TestRoleCorrection_NoExtraGraphSteps(t *testing.T) {
	protocol := mustRoleProtocol(t, "", nil)

	t.Run("two corrections stay within one graph step", func(t *testing.T) {
		rawA := runnerCorrectionRawBlank
		rawB := runnerCorrectionRawBogus
		rawC := roleProtocolRawJSON(t, "propose", "graph-final")
		server := newRunnerServer(t,
			&runnerResponse{content: rawA, usage: runnerTotalUsage(10)},
			&runnerResponse{content: rawB, usage: runnerTotalUsage(11)},
			&runnerResponse{content: rawC, usage: runnerTotalUsage(12)},
		)
		deps, backend := runnerCorrectionDeps(t, server.URL(), "gpt-4", nil)
		solver := runnerCorrectionSolver(t, deps)
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "GRAPH-CORRECTION"}, nil, nil)
		workflow := runnerCorrectionGraph(t, func(ctx context.Context) (reply, error) {
			return solver.runRole(ctx, cfg, runState{problem: "GRAPH-CORRECTION"})
		})

		got, err := workflow.Run(t.Context(), runnerCorrectionGraphState{accepted: "PRIOR"}, graph.WithMaxSteps(1))
		require.NoError(t, err)
		assert.Equal(t, 1, got.Steps)
		assert.Equal(t, "PRIOR", got.State.accepted)
		assert.Equal(t, generatorPropose, got.State.result.decision)
		assert.Equal(t, "graph-final", got.State.result.content)
		assert.Equal(t, 3, server.requestCount())
		assert.Equal(t, uint64(3), solver.deps.Pool.Stats().SubmittedTasks)
	})

	t.Run("exhaustion preserves prior state and typed cause", func(t *testing.T) {
		rawA := runnerCorrectionRawBlank
		rawB := runnerCorrectionRawBogus
		rawC := runnerCorrectionRawMalformed
		server := newRunnerServer(t,
			&runnerResponse{content: rawA, usage: runnerTotalUsage(10)},
			&runnerResponse{content: rawB, usage: runnerTotalUsage(11)},
			&runnerResponse{content: rawC, usage: runnerTotalUsage(12)},
		)
		deps, backend := runnerCorrectionDeps(t, server.URL(), "gpt-4", nil)
		solver := runnerCorrectionSolver(t, deps)
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "GRAPH-EXHAUSTION"}, nil, nil)
		var lastReply reply
		workflow := runnerCorrectionGraph(t, func(ctx context.Context) (reply, error) {
			got, err := solver.runRole(ctx, cfg, runState{problem: "GRAPH-EXHAUSTION"})
			lastReply = got
			return got, err
		})

		got, err := workflow.Run(t.Context(), runnerCorrectionGraphState{accepted: "PRIOR"}, graph.WithMaxSteps(1))
		require.Error(t, err)
		execution, ok := errors.AsType[*graph.ExecutionError](err)
		require.True(t, ok, "expected graph execution error, got %T: %v", err, err)
		assert.Equal(t, graph.PhaseNode, execution.Phase)
		validation, ok := errors.AsType[*structuredoutput.ValidationError](err)
		require.True(t, ok, "expected typed validation cause, got %T: %v", err, err)
		assert.Equal(t, runnerCorrectionValidation(t, protocol, rawC).Error(), validation.Error())
		assert.Equal(t, 1, got.Steps)
		assert.Equal(t, "PRIOR", got.State.accepted)
		assert.Nil(t, lastReply.decision)
		assert.Empty(t, lastReply.content)
		assert.Equal(t, 3, server.requestCount())
		assert.Equal(t, uint64(3), solver.deps.Pool.Stats().SubmittedTasks)
	})
}

func TestRoleCorrection_RejectsToolCallResponse(t *testing.T) {
	protocol := mustRoleProtocol(t, "", nil)

	t.Run("unsolicited tool calls are a protocol failure", func(t *testing.T) {
		rawA := runnerCorrectionRawBlank
		server := newRunnerServer(t,
			&runnerResponse{content: rawA, reasoning: "r-A", usage: runnerTotalUsage(10)},
			&runnerResponse{
				content:   roleProtocolRawJSON(t, "propose", "must-not-be-accepted"),
				reasoning: "r-bad",
				toolCalls: []runnerToolCall{runnerCall("call-correction", "probe", `{}`)},
				usage:     runnerTotalUsage(12),
			},
		)
		deps, backend := runnerCorrectionDeps(t, server.URL(), "gpt-4", nil)
		solver := runnerCorrectionSolver(t, deps)
		executor := &runnerExecutor{}
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "TOOL-REJECT"}, []llms.Tool{simpleTool("probe")}, executor)

		got, err := solver.runRole(t.Context(), cfg, runState{problem: "TOOL-REJECT"})
		require.ErrorIs(t, err, lightweight.ErrUnexpectedToolCalls)
		_, isValidation := errors.AsType[*structuredoutput.ValidationError](err)
		assert.False(t, isValidation)
		assert.Nil(t, got.decision)
		assert.Empty(t, got.content)
		assert.Zero(t, executor.callCount())
		assert.Equal(t, lightweight.ExecutionUsage{
			Current: lightweight.TokenUsage{TotalTokens: 10},
		}, got.usage.working)
		assert.Equal(t, 2, server.requestCount())
		assert.Equal(t, uint64(2), solver.deps.Pool.Stats().SubmittedTasks)
		runnerAssertNoToolRequest(t, server.requests()[1], "rejected correction request")
	})

	t.Run("empty choices on correction are technical", func(t *testing.T) {
		rawA := runnerCorrectionRawBlank
		server := newRunnerServer(t,
			&runnerResponse{content: rawA, usage: runnerTotalUsage(10)},
			&runnerResponse{rawBody: `{"id":"chatcmpl-empty","object":"chat.completion","created":1,"model":"gpt-4","choices":[]}`},
		)
		deps, backend := runnerCorrectionDeps(t, server.URL(), "gpt-4", nil)
		solver := runnerCorrectionSolver(t, deps)
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "EMPTY-CORRECTION-RESPONSE"}, nil, nil)

		got, err := solver.runRole(t.Context(), cfg, runState{problem: "EMPTY-CORRECTION-RESPONSE"})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "role correction generation failed")
		assert.Contains(t, err.Error(), "empty response")
		_, isValidation := errors.AsType[*structuredoutput.ValidationError](err)
		assert.False(t, isValidation)
		assert.Nil(t, got.decision)
		assert.Empty(t, got.content)
		assert.Equal(t, lightweight.ExecutionUsage{
			Current: lightweight.TokenUsage{TotalTokens: 10},
		}, got.usage.working)
		assert.Equal(t, 2, server.requestCount())
		assert.Equal(t, uint64(2), solver.deps.Pool.Stats().SubmittedTasks)
	})
}

func TestRoleCorrection_RetryBudgets(t *testing.T) {
	rawA := runnerCorrectionRawBlank
	rawB := runnerCorrectionRawBogus
	rawC := runnerCorrectionRawMalformed
	rawD := roleProtocolRawJSON(t, "propose", "would-only-appear-with-extra-budget")

	cases := []struct {
		name        string
		opts        []Option
		script      []*runnerResponse
		wantReqs    int
		wantRaw     string
		wantCurrent int64
		wantWrapped bool
	}{
		{
			name: "default budget allows two corrections",
			script: []*runnerResponse{
				{content: rawA, usage: runnerTotalUsage(10)},
				{content: rawB, usage: runnerTotalUsage(11)},
				{content: rawC, usage: runnerTotalUsage(12)},
				{content: rawD, usage: runnerTotalUsage(13)},
			},
			wantReqs:    3,
			wantRaw:     rawC,
			wantCurrent: 12,
			wantWrapped: true,
		},
		{
			name: "configured zero disables corrections",
			opts: []Option{WithMaxValidationRetries(0)},
			script: []*runnerResponse{
				{content: rawA, usage: runnerTotalUsage(10)},
			},
			wantReqs:    1,
			wantRaw:     rawA,
			wantCurrent: 10,
			wantWrapped: false,
		},
		{
			name: "explicit one correction",
			opts: []Option{WithMaxValidationRetries(1)},
			script: []*runnerResponse{
				{content: rawA, usage: runnerTotalUsage(10)},
				{content: rawB, usage: runnerTotalUsage(11)},
				{content: rawD, usage: runnerTotalUsage(13)},
			},
			wantReqs:    2,
			wantRaw:     rawB,
			wantCurrent: 11,
			wantWrapped: true,
		},
		{
			name: "explicit two corrections",
			opts: []Option{WithMaxValidationRetries(2)},
			script: []*runnerResponse{
				{content: rawA, usage: runnerTotalUsage(10)},
				{content: rawB, usage: runnerTotalUsage(11)},
				{content: rawC, usage: runnerTotalUsage(12)},
				{content: rawD, usage: runnerTotalUsage(13)},
			},
			wantReqs:    3,
			wantRaw:     rawC,
			wantCurrent: 12,
			wantWrapped: true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			protocol := mustRoleProtocol(t, "", nil)
			server := newRunnerServer(t, tc.script...)
			solver, backend := runnerNewCorrectionSolver(t, server.URL(), tc.opts...)
			cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "BUDGET-PROBLEM"}, nil, nil)
			decodeCalls := 0
			inner := cfg.decode
			cfg.decode = func(raw string) (reply, error) {
				decodeCalls++
				return inner(raw)
			}

			got, err := solver.runRole(t.Context(), cfg, runState{problem: "BUDGET-PROBLEM"})
			require.Error(t, err)
			expected := runnerCorrectionValidation(t, protocol, tc.wantRaw)
			validation, ok := errors.AsType[*structuredoutput.ValidationError](err)
			require.True(t, ok, "expected typed validation cause, got %T: %v", err, err)
			assert.Equal(t, expected.Error(), validation.Error())
			if tc.wantWrapped {
				assert.Contains(t, err.Error(), fmt.Sprintf("failed after %d correction attempt(s)", tc.wantReqs-1))
			} else {
				assert.Equal(t, expected.Error(), err.Error())
				assert.NotContains(t, err.Error(), "correction attempt(s)")
			}
			assert.Equal(t, tc.wantReqs, decodeCalls)
			assert.Equal(t, tc.wantReqs, server.requestCount())
			assert.Equal(t, uint64(tc.wantReqs), solver.deps.Pool.Stats().SubmittedTasks)
			assert.Nil(t, got.decision)
			assert.Empty(t, got.content)
			assert.Equal(t, lightweight.ExecutionUsage{
				Current: lightweight.TokenUsage{TotalTokens: tc.wantCurrent},
			}, got.usage.working)
			assert.Zero(t, got.usage.summary)
			var roleTotal lightweight.TokenUsage
			got.usage.addTo(&roleTotal, nil)
			assert.Equal(t, lightweight.TokenUsage{TotalTokens: tc.wantCurrent}, roleTotal)
		})
	}

	t.Run("budget resets across sequential invocations", func(t *testing.T) {
		protocol := mustRoleProtocol(t, "", nil)
		rawFinal := roleProtocolRawJSON(t, "propose", "first-invocation")
		rawUnused := roleProtocolRawJSON(t, "propose", "must-not-be-requested")
		server := newRunnerServer(t,
			&runnerResponse{content: rawA, usage: runnerTotalUsage(10)},
			&runnerResponse{content: rawFinal, usage: runnerTotalUsage(11)},
			&runnerResponse{content: rawA, usage: runnerTotalUsage(12)},
			&runnerResponse{content: rawB, usage: runnerTotalUsage(13)},
			&runnerResponse{content: rawUnused, usage: runnerTotalUsage(14)},
		)
		solver, backend := runnerNewCorrectionSolver(t, server.URL(), WithMaxValidationRetries(1))
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "RESET-PROBLEM"}, nil, nil)

		first, err := solver.runRole(t.Context(), cfg, runState{problem: "RESET-PROBLEM"})
		require.NoError(t, err)
		assert.Equal(t, generatorPropose, first.decision)
		assert.Equal(t, "first-invocation", first.content)
		assert.Equal(t, lightweight.ExecutionUsage{
			Current: lightweight.TokenUsage{TotalTokens: 11},
		}, first.usage.working)
		assert.Equal(t, 2, server.requestCount())

		second, err := solver.runRole(t.Context(), cfg, runState{problem: "RESET-PROBLEM"})
		require.Error(t, err)
		expectedB := runnerCorrectionValidation(t, protocol, rawB)
		validation, ok := errors.AsType[*structuredoutput.ValidationError](err)
		require.True(t, ok, "expected typed validation cause, got %T: %v", err, err)
		assert.Equal(t, expectedB.Error(), validation.Error())
		assert.Contains(t, err.Error(), "failed after 1 correction attempt(s)")
		assert.Nil(t, second.decision)
		assert.Empty(t, second.content)
		assert.Equal(t, lightweight.ExecutionUsage{
			Current: lightweight.TokenUsage{TotalTokens: 13},
		}, second.usage.working)
		assert.Equal(t, 4, server.requestCount())
		assert.Equal(t, uint64(4), solver.deps.Pool.Stats().SubmittedTasks)
		require.Len(t, server.requests()[2].Messages, 2)
	})
}

func TestRoleCorrection_ErrorClassification(t *testing.T) {
	protocol := mustRoleProtocol(t, "", nil)

	t.Run("integration decode error is not corrected", func(t *testing.T) {
		sentinel := errors.New("correction decode integration failure")
		server := newRunnerServer(t, &runnerResponse{content: roleProtocolRawJSON(t, "propose", "valid"), usage: runnerTotalUsage(10)})
		deps, backend := runnerCorrectionDeps(t, server.URL(), "gpt-4", nil)
		solver := runnerCorrectionSolver(t, deps)
		decodeCalls := 0
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "INTEGRATION-DECODE"}, nil, nil)
		cfg.decode = func(string) (reply, error) {
			decodeCalls++
			return reply{}, sentinel
		}

		got, err := solver.runRole(t.Context(), cfg, runState{problem: "INTEGRATION-DECODE"})
		require.ErrorIs(t, err, sentinel)
		assert.Nil(t, got.decision)
		assert.Empty(t, got.content)
		assert.Equal(t, 1, decodeCalls)
		assert.Equal(t, 1, server.requestCount())
		assert.Equal(t, uint64(1), solver.deps.Pool.Stats().SubmittedTasks)
	})

	t.Run("working provider error is not corrected", func(t *testing.T) {
		server := newRunnerServer(t, runnerErrorReply(http.StatusBadRequest))
		deps, backend := runnerCorrectionDeps(t, server.URL(), "gpt-4", nil)
		solver := runnerCorrectionSolver(t, deps)
		decodeCalls := 0
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "WORKING-PROVIDER"}, nil, nil)
		cfg.decode = func(string) (reply, error) {
			decodeCalls++
			return reply{}, nil
		}

		got, err := solver.runRole(t.Context(), cfg, runState{problem: "WORKING-PROVIDER"})
		require.Error(t, err)
		providerErr, ok := errors.AsType[*openai.APIStatusError](err)
		require.True(t, ok, "expected provider status error, got %T: %v", err, err)
		assert.Equal(t, http.StatusBadRequest, providerErr.StatusCode)
		_, isValidation := errors.AsType[*structuredoutput.ValidationError](err)
		assert.False(t, isValidation)
		assert.Zero(t, decodeCalls)
		assert.Nil(t, got.decision)
		assert.Empty(t, got.content)
		assert.Equal(t, 1, server.requestCount())
		assert.Equal(t, uint64(1), solver.deps.Pool.Stats().SubmittedTasks)
	})

	t.Run("correction pool error is technical and not retried", func(t *testing.T) {
		rawA := runnerCorrectionRawBlank
		server := newRunnerServer(t,
			&runnerResponse{content: rawA, usage: runnerTotalUsage(10)},
			&runnerResponse{content: roleProtocolRawJSON(t, "propose", "must-not-run")},
		)
		deps, backend := runnerCorrectionDeps(t, server.URL(), "gpt-4", nil)
		solver := runnerCorrectionSolver(t, deps)
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "POOL-ERROR"}, nil, nil)
		decodeCalls := 0
		inner := cfg.decode
		cfg.decode = func(raw string) (reply, error) {
			decodeCalls++
			if decodeCalls == 1 {
				solver.deps.Pool.StopAndWait()
			}
			return inner(raw)
		}

		got, err := solver.runRole(t.Context(), cfg, runState{problem: "POOL-ERROR"})
		require.ErrorIs(t, err, agentpool.ErrPoolStopped)
		assert.Contains(t, err.Error(), "role correction generation failed")
		_, isValidation := errors.AsType[*structuredoutput.ValidationError](err)
		assert.False(t, isValidation)
		assert.Nil(t, got.decision)
		assert.Empty(t, got.content)
		assert.Equal(t, 1, decodeCalls)
		assert.Equal(t, 1, server.requestCount())
		assert.Equal(t, uint64(1), solver.deps.Pool.Stats().SubmittedTasks)
		assert.Equal(t, lightweight.ExecutionUsage{
			Current: lightweight.TokenUsage{TotalTokens: 10},
		}, got.usage.working)
	})

	t.Run("correction provider overflow is technical and retains usage", func(t *testing.T) {
		rawA := runnerCorrectionRawBlank
		server := newRunnerServer(t,
			&runnerResponse{content: rawA, usage: runnerTotalUsage(10)},
			runnerErrorReply(http.StatusBadRequest),
		)
		deps, backend := runnerCorrectionDeps(t, server.URL(), "gpt-4", nil)
		solver := runnerCorrectionSolver(t, deps)
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "CORRECTION-PROVIDER"}, nil, nil)

		got, err := solver.runRole(t.Context(), cfg, runState{problem: "CORRECTION-PROVIDER"})
		require.Error(t, err)
		providerErr, ok := errors.AsType[*openai.APIStatusError](err)
		require.True(t, ok, "expected provider status error, got %T: %v", err, err)
		assert.Equal(t, http.StatusBadRequest, providerErr.StatusCode)
		assert.Contains(t, err.Error(), "role correction generation failed")
		_, isValidation := errors.AsType[*structuredoutput.ValidationError](err)
		assert.False(t, isValidation)
		assert.Nil(t, got.decision)
		assert.Empty(t, got.content)
		assert.Equal(t, lightweight.ExecutionUsage{
			Current: lightweight.TokenUsage{TotalTokens: 10},
		}, got.usage.working)
		assert.Equal(t, 2, server.requestCount())
		assert.Equal(t, uint64(2), solver.deps.Pool.Stats().SubmittedTasks)
		var roleTotal lightweight.TokenUsage
		got.usage.addTo(&roleTotal, nil)
		assert.Equal(t, lightweight.TokenUsage{TotalTokens: 10}, roleTotal)
	})

	t.Run("cancellation during correction preserves identity and snapshot", func(t *testing.T) {
		rawA := runnerCorrectionRawBlank
		started := make(chan struct{})
		release := make(chan struct{})
		var releaseOnce sync.Once
		releaseFn := func() { releaseOnce.Do(func() { close(release) }) }
		t.Cleanup(releaseFn)
		server := newRunnerServer(t,
			&runnerResponse{content: rawA, usage: runnerTotalUsage(10)},
			&runnerResponse{
				content: roleProtocolRawJSON(t, "propose", "late-reply"),
				started: started,
				release: release,
				usage:   runnerTotalUsage(12),
			},
		)
		deps, backend := runnerCorrectionDeps(t, server.URL(), "gpt-4", nil)
		solver := runnerCorrectionSolver(t, deps)
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "CANCEL-CORRECTION"}, nil, nil)
		ctx, cancel := context.WithCancel(t.Context())

		type outcome struct {
			result reply
			err    error
		}
		outCh := make(chan outcome, 1)
		go func() {
			result, err := solver.runRole(ctx, cfg, runState{problem: "CANCEL-CORRECTION"})
			outCh <- outcome{result: result, err: err}
		}()
		select {
		case <-started:
		case <-time.After(5 * time.Second):
			cancel()
			t.Fatal("correction request did not start")
		}
		cancel()
		var out outcome
		select {
		case out = <-outCh:
		case <-time.After(5 * time.Second):
			t.Fatal("runRole did not return after cancellation")
		}
		require.ErrorIs(t, out.err, context.Canceled)
		assert.Nil(t, out.result.decision)
		assert.Empty(t, out.result.content)
		assert.Equal(t, lightweight.ExecutionUsage{
			Current: lightweight.TokenUsage{TotalTokens: 10},
		}, out.result.usage.working)
		recorded := out.result.usage

		releaseFn()
		solver.deps.Pool.StopAndWait()
		assert.Equal(t, recorded, out.result.usage)
		assert.Equal(t, 2, server.requestCount())
		assert.Equal(t, uint64(2), solver.deps.Pool.Stats().SubmittedTasks)
	})
}

func TestRoleCorrection_CanceledBeforeCorrection(t *testing.T) {
	protocol := mustRoleProtocol(t, "", nil)
	rawA := runnerCorrectionRawBlank
	server := newRunnerServer(t)
	deps, backend := runnerCorrectionDeps(t, server.URL(), "gpt-4", nil)
	solver := runnerCorrectionSolver(t, deps)
	cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "CANCEL-BEFORE"}, nil, nil)
	history, err := buildRoleHistory(cfg, runState{problem: "CANCEL-BEFORE"})
	require.NoError(t, err)
	appendRoleAssistantResponse(&history, rawA, "reason-A")
	collector := &lightweight.UsageCollector{}
	collector.Observe(map[string]any{"TotalTokens": 10})
	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	got, err := solver.validateAndCorrectRoleResponse(ctx, cfg, &history, collector, rawA)
	require.ErrorIs(t, err, context.Canceled)
	assert.Nil(t, got.decision)
	assert.Empty(t, got.content)
	require.Len(t, history, 3)
	assert.Equal(t, llms.ChatMessageTypeAI, history[2].Role)
	assert.Equal(t, lightweight.ExecutionUsage{
		Current: lightweight.TokenUsage{TotalTokens: 10},
	}, collector.Snapshot())
	assert.Zero(t, server.requestCount())
	assert.Zero(t, solver.deps.Pool.Stats().SubmittedTasks)
}

func TestRoleCorrection_DirectHelperAppendsAcceptedReplyOnce(t *testing.T) {
	protocol := mustRoleProtocol(t, "", nil)
	rawA := runnerCorrectionRawBlank
	rawB := runnerCorrectionRawBogus
	rawC := roleProtocolRawJSON(t, "propose", "accepted")
	server := newRunnerServer(t,
		&runnerResponse{content: rawB, reasoning: "reason-B", usage: runnerTotalUsage(11)},
		&runnerResponse{content: rawC, reasoning: "reason-C", usage: runnerTotalUsage(12)},
	)
	deps, backend := runnerCorrectionDeps(t, server.URL(), "gpt-4", nil)
	solver := runnerCorrectionSolver(t, deps)
	cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "HELPER-APPEND"}, nil, nil)
	history, err := buildRoleHistory(cfg, runState{problem: "HELPER-APPEND"})
	require.NoError(t, err)
	appendRoleAssistantResponse(&history, rawA, "reason-A")
	collector := &lightweight.UsageCollector{}
	collector.Observe(map[string]any{"TotalTokens": 10})
	expectedA := runnerCorrectionValidation(t, protocol, rawA).CorrectionMessage()
	expectedB := runnerCorrectionValidation(t, protocol, rawB).CorrectionMessage()

	got, err := solver.validateAndCorrectRoleResponse(t.Context(), cfg, &history, collector, rawA)
	require.NoError(t, err)
	assert.Equal(t, generatorPropose, got.decision)
	assert.Equal(t, "accepted", got.content)

	require.Len(t, history, 7)
	roles := []llms.ChatMessageType{
		llms.ChatMessageTypeSystem,
		llms.ChatMessageTypeHuman,
		llms.ChatMessageTypeAI,
		llms.ChatMessageTypeHuman,
		llms.ChatMessageTypeAI,
		llms.ChatMessageTypeHuman,
		llms.ChatMessageTypeAI,
	}
	for i, role := range roles {
		assert.Equal(t, role, history[i].Role, "message %d", i)
	}
	assert.Equal(t, rawA, roleProtocolMessageText(t, history[2]))
	assert.Equal(t, "reason-A", history[2].ReasoningContent)
	assert.Equal(t, expectedA, roleProtocolMessageText(t, history[3]))
	assert.Equal(t, rawB, roleProtocolMessageText(t, history[4]))
	assert.Equal(t, "reason-B", history[4].ReasoningContent)
	assert.Equal(t, expectedB, roleProtocolMessageText(t, history[5]))
	assert.Equal(t, rawC, roleProtocolMessageText(t, history[6]))
	assert.Equal(t, "reason-C", history[6].ReasoningContent)

	requests := server.requests()
	require.Len(t, requests, 2)
	firstReq, secondReq := requests[0], requests[1]
	require.Len(t, firstReq.Messages, 4)
	assert.Equal(t, rawA, firstReq.Messages[2].Content)
	assert.Equal(t, "reason-A", firstReq.Messages[2].ReasoningContent)
	assert.Equal(t, expectedA, firstReq.Messages[3].Content)
	assert.Equal(t, 1, runnerWireAssistantContentCount(firstReq, rawA))
	require.Len(t, secondReq.Messages, 6)
	assert.Equal(t, rawB, secondReq.Messages[4].Content)
	assert.Equal(t, "reason-B", secondReq.Messages[4].ReasoningContent)
	assert.Equal(t, expectedB, secondReq.Messages[5].Content)
	assert.Equal(t, 1, runnerWireAssistantContentCount(secondReq, rawA))
	assert.Equal(t, 1, runnerWireAssistantContentCount(secondReq, rawB))

	assert.Equal(t, lightweight.ExecutionUsage{
		Current: lightweight.TokenUsage{TotalTokens: 12},
	}, collector.Snapshot())
}

func TestRoleCorrection_CancellationDoesNotAppendLateReply(t *testing.T) {
	protocol := mustRoleProtocol(t, "", nil)
	rawA := runnerCorrectionRawBlank
	rawC := roleProtocolRawJSON(t, "propose", "late-reply")
	started := make(chan struct{})
	release := make(chan struct{})
	var releaseOnce sync.Once
	releaseFn := func() { releaseOnce.Do(func() { close(release) }) }
	t.Cleanup(releaseFn)
	server := newRunnerServer(t, &runnerResponse{
		content:   rawC,
		reasoning: "late",
		started:   started,
		release:   release,
		usage:     runnerTotalUsage(12),
	})
	deps, backend := runnerCorrectionDeps(t, server.URL(), "gpt-4", nil)
	solver := runnerCorrectionSolver(t, deps)
	cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "DIRECT-CANCEL"}, nil, nil)
	history, err := buildRoleHistory(cfg, runState{problem: "DIRECT-CANCEL"})
	require.NoError(t, err)
	appendRoleAssistantResponse(&history, rawA, "reason-A")
	collector := &lightweight.UsageCollector{}
	collector.Observe(map[string]any{"TotalTokens": 10})
	ctx, cancel := context.WithCancel(t.Context())

	type outcome struct {
		result reply
		err    error
	}
	outCh := make(chan outcome, 1)
	go func() {
		result, err := solver.validateAndCorrectRoleResponse(ctx, cfg, &history, collector, rawA)
		outCh <- outcome{result: result, err: err}
	}()
	select {
	case <-started:
	case <-time.After(5 * time.Second):
		cancel()
		t.Fatal("direct correction request did not start")
	}
	cancel()
	var out outcome
	select {
	case out = <-outCh:
	case <-time.After(5 * time.Second):
		t.Fatal("correction helper did not return after cancellation")
	}
	require.ErrorIs(t, out.err, context.Canceled)
	assert.Nil(t, out.result.decision)
	assert.Empty(t, out.result.content)
	require.Len(t, history, 4)
	assert.Equal(t, llms.ChatMessageTypeAI, history[2].Role)
	assert.Equal(t, rawA, roleProtocolMessageText(t, history[2]))
	assert.Equal(t, llms.ChatMessageTypeHuman, history[3].Role)
	assert.Equal(t, runnerCorrectionValidation(t, protocol, rawA).CorrectionMessage(), roleProtocolMessageText(t, history[3]))
	assert.Equal(t, lightweight.ExecutionUsage{
		Current: lightweight.TokenUsage{TotalTokens: 10},
	}, collector.Snapshot())
	assert.Equal(t, 1, server.requestCount())

	releaseFn()
	solver.deps.Pool.StopAndWait()
	assert.Len(t, history, 4)
	assert.Equal(t, 1, server.requestCount())
	assert.Equal(t, lightweight.ExecutionUsage{
		Current: lightweight.TokenUsage{TotalTokens: 10},
	}, collector.Snapshot())
}

func TestRoleCorrection_SameWireSettings(t *testing.T) {
	protocol := mustRoleProtocol(t, "", nil)

	t.Run("json schema backend preserves mode and settings", func(t *testing.T) {
		rawA := runnerCorrectionRawBlank
		rawC := roleProtocolRawJSON(t, "propose", "schema-wire")
		server := newRunnerServer(t,
			&runnerResponse{content: rawA, reasoning: "reason-A", usage: runnerTotalUsage(10)},
			&runnerResponse{content: rawC, reasoning: "reason-C", usage: runnerTotalUsage(11)},
		)
		deps, backend := runnerCorrectionDeps(t, server.URL(), "gpt-4", func(cfg *config.ModelConfig) {
			cfg.JSONSchemaResponseFormat = true
		})
		solver := runnerCorrectionSolver(t, deps)
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "SCHEMA-WIRE"}, nil, nil)

		got, err := solver.runRole(t.Context(), cfg, runState{problem: "SCHEMA-WIRE"})
		require.NoError(t, err)
		assert.Equal(t, "schema-wire", got.content)
		requests := server.requests()
		require.Len(t, requests, 2)
		first, second := requests[0], requests[1]
		runnerAssertSameWireSettings(t, first, second, "schema correction settings")
		runnerAssertNoToolRequest(t, first, "schema working request")
		runnerAssertNoToolRequest(t, second, "schema correction request")
		assert.Equal(t, "json_schema", runnerResponseFormat(t, first)["type"])
		format := runnerResponseFormat(t, second)
		assert.Equal(t, "json_schema", format["type"])
		schema, ok := format["json_schema"].(map[string]any)
		require.True(t, ok)
		assert.Equal(t, generatorSchemaName, schema["name"])
		assert.Equal(t, false, schema["strict"])
		assert.Equal(t, first.Messages[0].Content, second.Messages[0].Content)
		assert.Zero(t, strings.Count(second.Messages[0].Content, `"additionalProperties":false`))
		assert.Equal(t, "reason-A", second.Messages[2].ReasoningContent)
	})

	t.Run("json object reasoning backend preserves mode and settings", func(t *testing.T) {
		rawA := runnerCorrectionRawBlank
		rawC := roleProtocolRawJSON(t, "propose", "object-wire")
		server := newRunnerServer(t,
			&runnerResponse{content: rawA, reasoning: "reason-A", usage: runnerTotalUsage(10)},
			&runnerResponse{content: rawC, reasoning: "reason-C", usage: runnerTotalUsage(11)},
		)
		deps, backend := runnerCorrectionDeps(t, server.URL(), "gpt-5", nil)
		solver := runnerCorrectionSolver(t, deps)
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "OBJECT-WIRE"}, nil, nil)

		got, err := solver.runRole(t.Context(), cfg, runState{problem: "OBJECT-WIRE"})
		require.NoError(t, err)
		assert.Equal(t, "object-wire", got.content)
		requests := server.requests()
		require.Len(t, requests, 2)
		first, second := requests[0], requests[1]
		runnerAssertSameWireSettings(t, first, second, "object correction settings")
		runnerAssertNoToolRequest(t, first, "object working request")
		runnerAssertNoToolRequest(t, second, "object correction request")
		assert.Equal(t, "json_object", runnerResponseFormat(t, first)["type"])
		assert.Equal(t, "json_object", runnerResponseFormat(t, second)["type"])
		assert.Equal(t, "high", first.ReasoningEffort)
		assert.Equal(t, "high", second.ReasoningEffort)
		assert.False(t, first.hasField("temperature"))
		assert.False(t, second.hasField("temperature"))
		require.NotNil(t, first.FrequencyPenalty)
		require.NotNil(t, second.FrequencyPenalty)
		assert.InDelta(t, 0.2, *first.FrequencyPenalty, 1e-6)
		assert.InDelta(t, 0.2, *second.FrequencyPenalty, 1e-6)
		require.NotNil(t, first.PresencePenalty)
		require.NotNil(t, second.PresencePenalty)
		assert.InDelta(t, 0.4, *first.PresencePenalty, 1e-6)
		assert.InDelta(t, 0.4, *second.PresencePenalty, 1e-6)
		assert.Equal(t, first.Messages[0].Content, second.Messages[0].Content)
		assert.Equal(t, 1, strings.Count(second.Messages[0].Content, `"additionalProperties":false`))
		assert.Equal(t, "reason-A", second.Messages[2].ReasoningContent)
	})

	t.Run("provider rejection on correction keeps selected mode", func(t *testing.T) {
		rawA := runnerCorrectionRawBlank
		server := newRunnerServer(t,
			&runnerResponse{content: rawA, usage: runnerTotalUsage(10)},
			runnerErrorReply(http.StatusBadRequest),
		)
		deps, backend := runnerCorrectionDeps(t, server.URL(), "gpt-4", func(cfg *config.ModelConfig) {
			cfg.JSONSchemaResponseFormat = true
		})
		solver := runnerCorrectionSolver(t, deps)
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "SCHEMA-REJECT"}, nil, nil)

		got, err := solver.runRole(t.Context(), cfg, runState{problem: "SCHEMA-REJECT"})
		require.Error(t, err)
		providerErr, ok := errors.AsType[*openai.APIStatusError](err)
		require.True(t, ok, "expected provider status error, got %T: %v", err, err)
		assert.Equal(t, http.StatusBadRequest, providerErr.StatusCode)
		_, isValidation := errors.AsType[*structuredoutput.ValidationError](err)
		assert.False(t, isValidation)
		assert.Nil(t, got.decision)
		assert.Empty(t, got.content)
		requests := server.requests()
		require.Len(t, requests, 2)
		for i, req := range requests {
			assert.Equal(t, "json_schema", runnerResponseFormat(t, req)["type"], "request %d", i)
		}
		runnerAssertNoToolRequest(t, requests[1], "rejected correction request")
	})
}

func TestRoleCorrection_WorkedExampleUsage(t *testing.T) {
	protocol := mustRoleProtocol(t, "", nil)
	working := newRunnerServer(t,
		runnerToolReplyWithUsage(runnerTotalUsage(10), runnerCall("call_w1", "probe", `{}`)),
		runnerToolReplyWithUsage(runnerTotalUsage(15), runnerCall("call_w2", "probe", `{}`)),
		&runnerResponse{content: runnerCorrectionRawBlank, usage: runnerTotalUsage(8)},
		&runnerResponse{content: roleProtocolRawJSON(t, "propose", "FINAL-CORRECTED"), usage: runnerTotalUsage(9)},
	)
	summaries := newRunnerServer(t, runnerTextReply("SUMMARY-USAGE", runnerUsageMap(3, 4, 7)))
	archiveDir := t.TempDir()
	solver, backend := runnerCorrectionCompactionFixture(t, archiveDir, working, summaries, 2)
	executor := &runnerExecutor{process: func(_ context.Context, call llms.ToolCall) (any, error) {
		if call.ID == "call_w1" {
			return []byte(runnerFixedWidth("USAGE-ROUND-1", 650)), nil
		}
		return []byte(runnerFixedWidth("USAGE-ROUND-2", 100)), nil
	}}
	cfg := runnerConfigFor(t, backend,
		runnerStaticHistory(runnerFixedWidth(runnerSystemMarker, 50), runnerFixedWidth(runnerTaskMarker, 200)),
		[]llms.Tool{simpleTool("probe")}, executor, runnerProtocolDecode(protocol))

	got, err := solver.runRole(t.Context(), cfg, runState{})
	require.NoError(t, err)
	assert.Equal(t, generatorPropose, got.decision)
	assert.Equal(t, "FINAL-CORRECTED", got.content)
	assert.Equal(t, lightweight.ExecutionUsage{
		Compacted: lightweight.TokenUsage{TotalTokens: 15},
		Current:   lightweight.TokenUsage{TotalTokens: 9},
	}, got.usage.working)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 3, CompletionTokens: 4, TotalTokens: 7}, got.usage.summary)

	var roleTotal, compactionTotal lightweight.TokenUsage
	got.usage.addTo(&roleTotal, &compactionTotal)
	assert.Equal(t, lightweight.TokenUsage{TotalTokens: 24}, roleTotal)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 3, CompletionTokens: 4, TotalTokens: 7}, compactionTotal)

	requests := working.requests()
	require.Len(t, requests, 4)
	for i := 0; i < 3; i++ {
		assert.Equal(t, []string{"probe"}, requests[i].toolNames(), "working request %d", i)
	}
	correctionReq := requests[3]
	runnerAssertSameWireSettings(t, requests[0], correctionReq, "usage correction settings")
	runnerAssertNoToolRequest(t, correctionReq, "usage correction request")
	require.Len(t, correctionReq.Messages, 7)
	assert.Equal(t, "system", correctionReq.Messages[0].Role)
	assert.Contains(t, correctionReq.Messages[0].Content, runnerSystemMarker)
	assert.Contains(t, correctionReq.Messages[1].Content, runnerTaskMarker)
	assert.Equal(t, "user", correctionReq.Messages[2].Role)
	assert.Contains(t, correctionReq.Messages[2].Content, "SUMMARY-USAGE")
	assert.Equal(t, "assistant", correctionReq.Messages[3].Role)
	assert.Equal(t, "tool", correctionReq.Messages[4].Role)
	assert.Equal(t, "assistant", correctionReq.Messages[5].Role)
	assert.Equal(t, runnerCorrectionRawBlank, correctionReq.Messages[5].Content)
	assert.Equal(t, "user", correctionReq.Messages[6].Role)
	assert.Equal(t, runnerCorrectionValidation(t, protocol, runnerCorrectionRawBlank).CorrectionMessage(), correctionReq.Messages[6].Content)
	assert.Equal(t, 1, summaries.requestCount(), "corrections must not request a summary")
	assert.Len(t, runnerArchiveDirs(t, archiveDir), 1)
}

func TestRoleCorrection_MissingCorrectionUsage(t *testing.T) {
	protocol := mustRoleProtocol(t, "", nil)
	server := newRunnerServer(t,
		&runnerResponse{content: runnerCorrectionRawBlank, usage: runnerTotalUsage(8)},
		&runnerResponse{content: roleProtocolRawJSON(t, "propose", "final-no-usage"), reasoning: "reason-C"},
	)
	deps, backend := runnerCorrectionDeps(t, server.URL(), "gpt-4", nil)
	solver := runnerCorrectionSolver(t, deps)
	cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "MISSING-USAGE"}, nil, nil)

	got, err := solver.runRole(t.Context(), cfg, runState{problem: "MISSING-USAGE"})
	require.NoError(t, err)
	assert.Equal(t, "final-no-usage", got.content)
	assert.Equal(t, lightweight.ExecutionUsage{
		Current: lightweight.TokenUsage{TotalTokens: 8},
	}, got.usage.working)
	assert.Zero(t, got.usage.summary)
	var roleTotal lightweight.TokenUsage
	got.usage.addTo(&roleTotal, nil)
	assert.Equal(t, lightweight.TokenUsage{TotalTokens: 8}, roleTotal)
	assert.Equal(t, 2, server.requestCount())
}

func TestAppendRoleAssistantResponse(t *testing.T) {
	t.Run("content and reasoning stay separate", func(t *testing.T) {
		var history []llms.MessageContent
		appendRoleAssistantResponse(&history, "payload", "thinking")
		require.Len(t, history, 1)
		msg := history[0]
		assert.Equal(t, llms.ChatMessageTypeAI, msg.Role)
		assert.Equal(t, "thinking", msg.ReasoningContent)
		require.Len(t, msg.Parts, 1)
		text, ok := msg.Parts[0].(llms.TextContent)
		require.True(t, ok)
		assert.Equal(t, "payload", text.Text)
		assert.NotContains(t, text.Text, "thinking")
	})

	t.Run("empty content appends empty parts", func(t *testing.T) {
		var history []llms.MessageContent
		appendRoleAssistantResponse(&history, "", "only-reasoning")
		require.Len(t, history, 1)
		assert.Equal(t, llms.ChatMessageTypeAI, history[0].Role)
		assert.Empty(t, history[0].Parts)
		assert.Equal(t, "only-reasoning", history[0].ReasoningContent)
	})

	t.Run("two appends produce two messages", func(t *testing.T) {
		var history []llms.MessageContent
		appendRoleAssistantResponse(&history, "first", "r1")
		appendRoleAssistantResponse(&history, "second", "r2")
		require.Len(t, history, 2)
		assert.Equal(t, "first", roleProtocolMessageText(t, history[0]))
		assert.Equal(t, "r1", history[0].ReasoningContent)
		assert.Equal(t, "second", roleProtocolMessageText(t, history[1]))
		assert.Equal(t, "r2", history[1].ReasoningContent)
	})
}

func TestRoleCorrectionOptionsReuse(t *testing.T) {
	registry := &core.BackendRegistry{}
	backend := runnerRegisterBackend(t, registry, "runner-correction-options", "http://127.0.0.1:0/v1", "gpt-4", func(cfg *config.ModelConfig) {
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

	workingOpts := workingRoleCallOptions(cfg)
	workingBefore := runnerApplyOptions(workingOpts)
	assert.Equal(t, []string{"first", "second"}, toolNames(workingBefore.Tools))

	correctionOpts := baseRoleCallOptions(cfg)
	correction := runnerApplyOptions(correctionOpts)
	assert.Empty(t, correction.Tools)
	assert.Nil(t, correction.Functions)
	assert.Nil(t, correction.ToolChoice)
	assert.Zero(t, correction.MaxTokens)
	assert.Equal(t, string(workingBefore.RawResponseFormat), string(correction.RawResponseFormat))
	assert.InDelta(t, workingBefore.Temperature, correction.Temperature, 1e-9)
	assert.InDelta(t, workingBefore.TopP, correction.TopP, 1e-9)
	assert.InDelta(t, workingBefore.FrequencyPenalty, correction.FrequencyPenalty, 1e-9)
	assert.InDelta(t, workingBefore.PresencePenalty, correction.PresencePenalty, 1e-9)
	workingThinking := llms.GetThinkingConfig(&workingBefore)
	correctionThinking := llms.GetThinkingConfig(&correction)
	require.NotNil(t, workingThinking)
	require.NotNil(t, correctionThinking)
	assert.Equal(t, llms.ThinkingModeMedium, correctionThinking.Mode)
	assert.True(t, correctionThinking.ReturnThinking)
	assert.Zero(t, correctionThinking.BudgetTokens)

	workingAfter := runnerApplyOptions(workingOpts)
	assert.Equal(t, []string{"first", "second"}, toolNames(workingAfter.Tools))
	assert.Equal(t, workingBefore.Temperature, workingAfter.Temperature)
	assert.Equal(t, workingBefore.TopP, workingAfter.TopP)
	assert.Equal(t, workingBefore.FrequencyPenalty, workingAfter.FrequencyPenalty)
	assert.Equal(t, workingBefore.PresencePenalty, workingAfter.PresencePenalty)
	assert.Equal(t, string(workingBefore.RawResponseFormat), string(workingAfter.RawResponseFormat))
	assert.Len(t, workingOpts, 8)
	assert.Len(t, correctionOpts, 7)

	fresh := baseRoleCallOptions(cfg)
	assert.NotSame(t, &correctionOpts[0], &fresh[0])
	assert.Empty(t, runnerApplyOptions(fresh).Tools)
	assert.Len(t, fresh, 7)
}
