package aletheia

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/pkg/graph"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/structuredoutput"
)

type entryEventRecorder struct {
	events []graph.Event
}

func (r *entryEventRecorder) observe(_ context.Context, event graph.Event) {
	r.events = append(r.events, event)
}

func entryHistoryText(history []llms.MessageContent) string {
	var builder strings.Builder
	for _, message := range history {
		for _, part := range message.Parts {
			if text, ok := part.(llms.TextContent); ok {
				builder.WriteString(text.Text)
				builder.WriteByte('\n')
			}
		}
	}
	return builder.String()
}

func entryEventKinds(events []graph.Event) []graph.EventKind {
	kinds := make([]graph.EventKind, len(events))
	for i, event := range events {
		kinds[i] = event.Kind
	}
	return kinds
}

func entryFormatMatches(t *testing.T, got, want structuredoutput.Format) {
	t.Helper()
	assert.Equal(t, want.Instructions, got.Instructions)
	var gotOpts, wantOpts llms.CallOptions
	got.Option(&gotOpts)
	want.Option(&wantOpts)
	assert.Equal(t, string(wantOpts.RawResponseFormat), string(gotOpts.RawResponseFormat))
}

func TestEntry_CompileOnceAndRepeatedRuns(t *testing.T) {
	generator := newRunnerServer(t,
		runnerTextReply(roleProtocolRawJSON(t, "propose", "CANDIDATE-ONE"), runnerTotalUsage(10)),
	)
	verifier := newRunnerServer(t,
		runnerTextReply(roleProtocolRawJSON(t, "approve", "OK-ONE"), runnerTotalUsage(20)),
		runnerTextReply(roleProtocolRawJSON(t, "approve", "OK-TWO"), runnerTotalUsage(21)),
	)
	reviser := newRunnerServer(t)
	registry := &core.BackendRegistry{}
	genBackend := runnerRegisterBackend(t, registry, "entry-gen", generator.URL(), "generator-model", nil)
	verBackend := runnerRegisterBackend(t, registry, "entry-ver", verifier.URL(), "verifier-model", nil)
	revBackend := runnerRegisterBackend(t, registry, "entry-rev", reviser.URL(), "reviser-model", nil)
	pool := runnerNewPool(t, 0)
	deps := Dependencies{
		Backend:    genBackend,
		Registry:   registry,
		Pool:       pool,
		Compaction: runnerEdgePolicy(t.TempDir()),
	}
	recorder := &entryEventRecorder{}
	solver, err := New(deps,
		WithInstructions("ENTRY-COMMON-INSTRUCTIONS"),
		WithGeneratorTools(Toolset{Tools: []llms.Tool{simpleTool("alpha")}, Executor: &stubExecutor{}}),
		WithVerifierBackend(verBackend),
		WithReviserBackend(revBackend),
		WithGraphOptions(graph.WithDefaultObserver(recorder.observe)),
	)
	require.NoError(t, err)
	require.NotNil(t, solver.protocol)
	require.NotNil(t, solver.graph)
	assert.Equal(t, "aletheia", solver.graph.Topology().Name)
	require.Len(t, solver.roles, 3)
	assert.Empty(t, recorder.events, "construction must not execute observers")

	expectedBackends := map[roleID]*core.Backend{
		roleGenerator: genBackend,
		roleVerifier:  verBackend,
		roleReviser:   revBackend,
	}
	expectedTools := map[roleID][]string{
		roleGenerator: {"alpha"},
		roleVerifier:  {},
		roleReviser:   {},
	}
	for id, backend := range expectedBackends {
		roleCfg, ok := solver.roles[id]
		require.True(t, ok, "missing role config for %s", id)
		assert.Equal(t, string(id), roleCfg.name)
		assert.Equal(t, backend, roleCfg.backend)
		assert.NotNil(t, roleCfg.history)
		assert.NotNil(t, roleCfg.decode)
		if id == roleGenerator {
			assert.NotNil(t, roleCfg.executor)
		} else {
			assert.Nil(t, roleCfg.executor)
		}
		assert.Equal(t, expectedTools[id], toolNames(roleCfg.tools))
		_, wantFormat, err := solver.protocol.formatFor(id, backend)
		require.NoError(t, err)
		entryFormatMatches(t, roleCfg.format, wantFormat)
	}

	graphBefore := solver.graph
	protocolBefore := solver.protocol
	runOne, err := solver.Solve(t.Context(), Request{Problem: "entry compile once"})
	require.NoError(t, err)
	assert.Equal(t, Approved, runOne.Status)
	assert.Equal(t, 2, runOne.Steps)
	require.NotNil(t, runOne.Candidate)
	assert.Equal(t, "CANDIDATE-ONE", runOne.Candidate.Content)
	assert.Equal(t, []graph.EventKind{
		graph.RunStarted,
		graph.Transition,
		graph.NodeStarted,
		graph.NodeFinished,
		graph.Transition,
		graph.NodeStarted,
		graph.NodeFinished,
		graph.Transition,
		graph.RunFinished,
	}, entryEventKinds(recorder.events))
	assert.Same(t, graphBefore, solver.graph)
	assert.Same(t, protocolBefore, solver.protocol)

	recorder.events = nil
	runTwo, err := solver.Verify(t.Context(), Request{
		Problem:   "entry compile once",
		Candidate: &Candidate{Content: "VERIFY-CANDIDATE"},
	})
	require.NoError(t, err)
	assert.Equal(t, Approved, runTwo.Status)
	assert.Equal(t, 1, runTwo.Steps)
	require.NotNil(t, runTwo.Candidate)
	assert.Equal(t, "VERIFY-CANDIDATE", runTwo.Candidate.Content)
	assert.Equal(t, &Verification{Verdict: Approve, Feedback: "OK-TWO"}, runTwo.Verification)
	assert.Equal(t, []graph.EventKind{
		graph.RunStarted,
		graph.Transition,
		graph.NodeStarted,
		graph.NodeFinished,
		graph.Transition,
		graph.RunFinished,
	}, entryEventKinds(recorder.events))
	assert.Same(t, graphBefore, solver.graph)
	assert.Same(t, protocolBefore, solver.protocol)
	assert.Equal(t, 1, generator.requestCount())
	assert.Equal(t, 2, verifier.requestCount())

	_, err = New(deps, WithGraphOptions(graph.WithDefaultMaxSteps(0)))
	require.Error(t, err)
	compErr, ok := errors.AsType[*graph.CompilationError](err)
	require.True(t, ok, "error %v does not wrap *graph.CompilationError", err)
	assert.NotNil(t, compErr)
	assert.Contains(t, err.Error(), "compile solver graph")

	_, err = New(deps, WithGraphOptions(nil))
	require.Error(t, err)
	_, ok = errors.AsType[*graph.CompilationError](err)
	assert.True(t, ok)
}

func TestEntry_RoleConfigClosures(t *testing.T) {
	env := newTestEnv(t)
	solver, err := New(env.deps,
		WithInstructions("COMMON-PROMPT-MARKER"),
		WithGeneratorPrompt(RolePrompt{Instructions: "GENERATOR-PROMPT-MARKER"}),
		WithVerifierPrompt(RolePrompt{Instructions: "VERIFIER-PROMPT-MARKER"}),
		WithReviserPrompt(RolePrompt{Instructions: "REVISER-PROMPT-MARKER"}),
		WithGeneratorTools(Toolset{
			Tools:    []llms.Tool{simpleTool("search_tools")},
			Executor: &stubExecutor{},
			Catalog:  "GENERATOR-CATALOG-MARKER",
		}),
	)
	require.NoError(t, err)

	baseState, err := initialRunState(Request{
		Problem:  "PROBLEM-MARKER",
		Context:  "CONTEXT-MARKER",
		Criteria: "CRITERIA-MARKER",
	}, modeSolve)
	require.NoError(t, err)

	genHistory, err := solver.roles[roleGenerator].history(baseState)
	require.NoError(t, err)
	genText := entryHistoryText(genHistory)
	assert.Contains(t, genText, "You are the generator")
	assert.Contains(t, genText, "COMMON-PROMPT-MARKER")
	assert.Contains(t, genText, "GENERATOR-PROMPT-MARKER")
	assert.Contains(t, genText, "GENERATOR-CATALOG-MARKER")
	assert.Contains(t, genText, "PROBLEM-MARKER")
	assert.Contains(t, genText, "CONTEXT-MARKER")
	assert.Contains(t, genText, "CRITERIA-MARKER")
	assert.NotContains(t, genText, "restart_reason")

	restartState := baseState
	restartState.restartReason = "RESTART-REASON-MARKER"
	restartHistory, err := solver.roles[roleGenerator].history(restartState)
	require.NoError(t, err)
	assert.Contains(t, entryHistoryText(restartHistory), "RESTART-REASON-MARKER")

	_, err = solver.roles[roleVerifier].history(baseState)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "verifier requires a candidate")

	candidateState, err := initialRunState(Request{
		Problem:   "PROBLEM-MARKER",
		Context:   "CONTEXT-MARKER",
		Criteria:  "CRITERIA-MARKER",
		Candidate: &Candidate{Content: "CANDIDATE-MARKER"},
	}, modeSolve)
	require.NoError(t, err)
	verHistory, err := solver.roles[roleVerifier].history(candidateState)
	require.NoError(t, err)
	verText := entryHistoryText(verHistory)
	assert.Contains(t, verText, "You are the verifier")
	assert.Contains(t, verText, "COMMON-PROMPT-MARKER")
	assert.Contains(t, verText, "VERIFIER-PROMPT-MARKER")
	assert.Contains(t, verText, "CANDIDATE-MARKER")
	assert.NotContains(t, verText, "GENERATOR-CATALOG-MARKER")

	_, err = solver.roles[roleReviser].history(candidateState)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "reviser requires verification feedback")

	verificationState, err := candidateState.acceptVerification(Revise, "FEEDBACK-MARKER")
	require.NoError(t, err)
	revHistory, err := solver.roles[roleReviser].history(verificationState)
	require.NoError(t, err)
	revText := entryHistoryText(revHistory)
	assert.Contains(t, revText, "You are the reviser")
	assert.Contains(t, revText, "REVISER-PROMPT-MARKER")
	assert.Contains(t, revText, "CANDIDATE-MARKER")
	assert.Contains(t, revText, "FEEDBACK-MARKER")

	genReply, err := solver.roles[roleGenerator].decode(roleProtocolRawJSON(t, "propose", "CONTENT-X"))
	require.NoError(t, err)
	assert.Equal(t, generatorPropose, genReply.decision)
	assert.Equal(t, "CONTENT-X", genReply.content)

	verReply, err := solver.roles[roleVerifier].decode(roleProtocolRawJSON(t, "approve", "CONTENT-Y"))
	require.NoError(t, err)
	assert.Equal(t, verifierApprove, verReply.decision)
	assert.Equal(t, "CONTENT-Y", verReply.content)

	revReply, err := solver.roles[roleReviser].decode(roleProtocolRawJSON(t, "restart", "CONTENT-Z"))
	require.NoError(t, err)
	assert.Equal(t, reviserRestart, revReply.decision)
	assert.Equal(t, "CONTENT-Z", revReply.content)

	invalidReply, err := solver.roles[roleGenerator].decode("not-json")
	require.Error(t, err)
	validationErr, ok := errors.AsType[*structuredoutput.ValidationError](err)
	require.True(t, ok, "expected validation error, got %T: %v", err, err)
	assert.NotNil(t, validationErr)
	assert.Equal(t, reply{}, invalidReply)

	_, err = roleHistory(solver.protocol, roleID("unknown"), solver.cfg.generator.backend, "")(baseState)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "unknown role")

	_, err = roleDecoder(solver.protocol, roleID("unknown"))("{}")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "unknown role")
}

func TestEntry_NodeEntryCancellation(t *testing.T) {
	t.Run("direct node entry checks", func(t *testing.T) {
		env := newTestEnv(t)
		solver, err := New(env.deps)
		require.NoError(t, err)
		ctx, cancel := context.WithCancel(t.Context())
		cancel()

		genState, err := initialRunState(Request{Problem: "P"}, modeSolve)
		require.NoError(t, err)
		genNext, err := solver.generate(ctx, genState)
		assert.Equal(t, context.Canceled, err)
		assert.Equal(t, genState, genNext)
		assert.Equal(t, Usage{}, *genNext.usage)

		verState, err := initialRunState(Request{Problem: "P", Candidate: &Candidate{Content: "A"}}, modeSolve)
		require.NoError(t, err)
		verNext, err := solver.verify(ctx, verState)
		assert.Equal(t, context.Canceled, err)
		assert.Equal(t, verState, verNext)
		assert.Same(t, verState.candidate, verNext.candidate)
		assert.Equal(t, Usage{}, *verNext.usage)

		revState, err := verState.acceptVerification(Revise, "F")
		require.NoError(t, err)
		revNext, err := solver.revise(ctx, revState)
		assert.Equal(t, context.Canceled, err)
		assert.Equal(t, revState, revNext)
		assert.Same(t, revState.candidate, revNext.candidate)
		assert.Same(t, revState.verification, revNext.verification)
		assert.Equal(t, Usage{}, *revNext.usage)

		assert.Zero(t, env.pool.Stats().SubmittedTasks)
	})

	t.Run("node started observer cancellation", func(t *testing.T) {
		generator := newRunnerServer(t,
			runnerTextReply(roleProtocolRawJSON(t, "propose", "CANDIDATE-A"), runnerTotalUsage(10)),
		)
		verifier := newRunnerServer(t)
		registry := &core.BackendRegistry{}
		genBackend := runnerRegisterBackend(t, registry, "entry-node-gen", generator.URL(), "generator-model", nil)
		verBackend := runnerRegisterBackend(t, registry, "entry-node-ver", verifier.URL(), "verifier-model", nil)
		pool := runnerNewPool(t, 0)
		deps := Dependencies{
			Backend:    genBackend,
			Registry:   registry,
			Pool:       pool,
			Compaction: runnerEdgePolicy(t.TempDir()),
		}
		solver, err := New(deps, WithVerifierBackend(verBackend))
		require.NoError(t, err)

		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		observer := func(_ context.Context, event graph.Event) {
			if event.Kind == graph.NodeStarted && event.Node == "verifier" {
				cancel()
			}
		}
		result, err := solver.Solve(ctx, Request{Problem: "node started cancel"}, graph.WithObserver(observer))
		require.Error(t, err)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Empty(t, result.Status)
		assert.Equal(t, 2, result.Steps)
		require.NotNil(t, result.Candidate)
		assert.Equal(t, "CANDIDATE-A", result.Candidate.Content)
		assert.Nil(t, result.Verification)
		assert.Equal(t, 1, generator.requestCount())
		assert.Zero(t, verifier.requestCount())
		assert.Equal(t, uint64(1), pool.Stats().SubmittedTasks)
	})
}
