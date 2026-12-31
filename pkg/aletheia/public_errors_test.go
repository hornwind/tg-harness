package aletheia_test

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/pkg/aletheia"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/graph"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/structuredoutput"
)

func assertEventsKinds(t *testing.T, recorder *eventRecorder, want ...graph.EventKind) {
	t.Helper()
	var got []graph.EventKind
	for _, record := range recorder.snapshot() {
		if record.Observer == "" || record.Observer == "default" || record.Observer == "call" {
			got = append(got, record.Kind)
		}
	}
	assert.Equal(t, want, got)
}

func TestValidation_InvalidInputsStartNoWork(t *testing.T) {
	executor := &scriptedExecutor{}
	fixture := newRoleFixture(t,
		[]*scriptedResponse{roleResponse(t, "propose", "MUST-NOT-RUN", totalUsage(10))},
		[]*scriptedResponse{roleResponse(t, "approve", "MUST-NOT-RUN", totalUsage(20))},
		[]*scriptedResponse{roleResponse(t, "propose", "MUST-NOT-RUN", totalUsage(30))},
	)
	compileRecorder := &eventRecorder{}
	solver := fixture.solver(t,
		aletheia.WithGraphOptions(graph.WithDefaultObserver(compileRecorder.observer("default"))),
		aletheia.WithGeneratorTools(aletheia.Toolset{Tools: testTools("alpha"), Executor: executor}),
	)
	var nilCtx context.Context

	type invalidCase struct {
		name string
		call func(t *testing.T, opts ...graph.RunOption) (aletheia.Result, error)
	}
	cases := []invalidCase{
		{"solve nil context", func(t *testing.T, opts ...graph.RunOption) (aletheia.Result, error) {
			return solver.Solve(nilCtx, aletheia.Request{Problem: "valid problem"}, opts...)
		}},
		{"verify nil context", func(t *testing.T, opts ...graph.RunOption) (aletheia.Result, error) {
			return solver.Verify(nilCtx, aletheia.Request{Problem: "valid problem", Candidate: &aletheia.Candidate{Content: "answer"}}, opts...)
		}},
		{"solve blank problem", func(t *testing.T, opts ...graph.RunOption) (aletheia.Result, error) {
			return solver.Solve(t.Context(), aletheia.Request{}, opts...)
		}},
		{"solve whitespace problem", func(t *testing.T, opts ...graph.RunOption) (aletheia.Result, error) {
			return solver.Solve(t.Context(), aletheia.Request{Problem: " \t\n "}, opts...)
		}},
		{"verify blank problem", func(t *testing.T, opts ...graph.RunOption) (aletheia.Result, error) {
			return solver.Verify(t.Context(), aletheia.Request{Candidate: &aletheia.Candidate{Content: "answer"}}, opts...)
		}},
		{"verify whitespace problem", func(t *testing.T, opts ...graph.RunOption) (aletheia.Result, error) {
			return solver.Verify(t.Context(), aletheia.Request{Problem: "  ", Candidate: &aletheia.Candidate{Content: "answer"}}, opts...)
		}},
		{"solve blank candidate", func(t *testing.T, opts ...graph.RunOption) (aletheia.Result, error) {
			return solver.Solve(t.Context(), aletheia.Request{Problem: "p", Candidate: &aletheia.Candidate{Content: ""}}, opts...)
		}},
		{"solve whitespace candidate", func(t *testing.T, opts ...graph.RunOption) (aletheia.Result, error) {
			return solver.Solve(t.Context(), aletheia.Request{Problem: "p", Candidate: &aletheia.Candidate{Content: " \n\t "}}, opts...)
		}},
		{"verify blank candidate", func(t *testing.T, opts ...graph.RunOption) (aletheia.Result, error) {
			return solver.Verify(t.Context(), aletheia.Request{Problem: "p", Candidate: &aletheia.Candidate{Content: ""}}, opts...)
		}},
		{"verify whitespace candidate", func(t *testing.T, opts ...graph.RunOption) (aletheia.Result, error) {
			return solver.Verify(t.Context(), aletheia.Request{Problem: "p", Candidate: &aletheia.Candidate{Content: " \n\t "}}, opts...)
		}},
		{"verify missing candidate", func(t *testing.T, opts ...graph.RunOption) (aletheia.Result, error) {
			return solver.Verify(t.Context(), aletheia.Request{Problem: "p"}, opts...)
		}},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			callRecorder := &eventRecorder{}
			res, err := tc.call(t, graph.WithObserver(callRecorder.observer("call")))
			require.Error(t, err)
			assert.Equal(t, aletheia.Result{}, res)
			assert.Zero(t, fixture.generator.count())
			assert.Zero(t, fixture.verifier.count())
			assert.Zero(t, fixture.reviser.count())
			assert.Zero(t, executor.count())
			assert.Zero(t, fixture.pool.Stats().SubmittedTasks)
			assert.Empty(t, compileRecorder.snapshot())
			assert.Empty(t, callRecorder.snapshot())
		})
	}

	t.Run("supplied candidate pointers stay unchanged", func(t *testing.T) {
		valid := &aletheia.Candidate{Content: "entry-content"}
		if _, err := solver.Solve(t.Context(), aletheia.Request{Problem: "  ", Candidate: valid}); err == nil {
			t.Fatal("Solve accepted blank problem")
		}
		assert.Equal(t, "entry-content", valid.Content)

		blank := &aletheia.Candidate{Content: " \t "}
		if _, err := solver.Solve(t.Context(), aletheia.Request{Problem: "p", Candidate: blank}); err == nil {
			t.Fatal("Solve accepted blank candidate")
		}
		assert.Equal(t, " \t ", blank.Content)

		if _, err := solver.Verify(t.Context(), aletheia.Request{Problem: "p", Candidate: blank}); err == nil {
			t.Fatal("Verify accepted blank candidate")
		}
		assert.Equal(t, " \t ", blank.Content)
	})
}

func TestValidation_InvalidRunOptionsStartNoRole(t *testing.T) {
	executor := &scriptedExecutor{}
	fixture := newRoleFixture(t,
		[]*scriptedResponse{roleResponse(t, "propose", "MUST-NOT-RUN", totalUsage(10))},
		[]*scriptedResponse{roleResponse(t, "approve", "MUST-NOT-RUN", totalUsage(20))},
		[]*scriptedResponse{roleResponse(t, "propose", "MUST-NOT-RUN", totalUsage(30))},
	)
	compileRecorder := &eventRecorder{}
	solver := fixture.solver(t,
		aletheia.WithGraphOptions(graph.WithDefaultObserver(compileRecorder.observer("default"))),
		aletheia.WithGeneratorTools(aletheia.Toolset{Tools: testTools("alpha"), Executor: executor}),
	)

	type optionCase struct {
		name      string
		badOption graph.RunOption
		wantMsg   string
	}
	optionCases := []optionCase{
		{"nil option", nil, "nil option"},
		{"zero steps", graph.WithMaxSteps(0), "step limit must be positive"},
		{"nil observer", graph.WithObserver(nil), "nil observer"},
	}
	calls := []struct {
		name        string
		useVerify   bool
		withCand    bool
		wantCand    string
		wantNilCand bool
	}{
		{"solve from scratch", false, false, "", true},
		{"solve with candidate", false, true, "entry-candidate", false},
		{"verify with candidate", true, true, "entry-candidate", false},
	}
	for _, call := range calls {
		for _, tc := range optionCases {
			t.Run(fmt.Sprintf("%s/%s", call.name, tc.name), func(t *testing.T) {
				callRecorder := &eventRecorder{}
				opts := []graph.RunOption{
					graph.WithObserver(callRecorder.observer("call")),
					tc.badOption,
				}
				var caller *aletheia.Candidate
				if call.withCand {
					caller = &aletheia.Candidate{Content: "entry-candidate"}
				}
				req := aletheia.Request{Problem: "valid problem", Candidate: caller}
				var (
					res aletheia.Result
					err error
				)
				if call.useVerify {
					res, err = solver.Verify(t.Context(), req, opts...)
				} else {
					res, err = solver.Solve(t.Context(), req, opts...)
				}
				require.Error(t, err)
				assert.Contains(t, err.Error(), tc.wantMsg)
				assert.Empty(t, res.Status)
				assert.NotEqual(t, aletheia.Exhausted, res.Status)
				assert.Zero(t, res.Steps)
				assert.Empty(t, res.Explanation)
				assert.Nil(t, res.Verification)
				assert.Zero(t, res.Usage)
				assert.Nil(t, res.ObserverErrors)
				if call.wantNilCand {
					assert.Nil(t, res.Candidate)
				} else {
					require.NotNil(t, res.Candidate)
					assert.Equal(t, call.wantCand, res.Candidate.Content)
					assert.NotSame(t, caller, res.Candidate)
				}
				_, isExecErr := errors.AsType[*graph.ExecutionError](err)
				assert.False(t, isExecErr)
				if caller != nil {
					assert.Equal(t, "entry-candidate", caller.Content)
				}
				assert.Zero(t, fixture.generator.count())
				assert.Zero(t, fixture.verifier.count())
				assert.Zero(t, fixture.reviser.count())
				assert.Zero(t, executor.count())
				assert.Zero(t, fixture.pool.Stats().SubmittedTasks)
				assert.Empty(t, compileRecorder.snapshot())
				assert.Empty(t, callRecorder.snapshot())
			})
		}
	}
}

func TestCancellation_BeforeStart(t *testing.T) {
	cases := []struct {
		name     string
		call     func(*aletheia.Solver, context.Context, ...graph.RunOption) (aletheia.Result, error)
		wantCand string
	}{
		{
			name: "solve from scratch",
			call: func(solver *aletheia.Solver, ctx context.Context, opts ...graph.RunOption) (aletheia.Result, error) {
				return solver.Solve(ctx, aletheia.Request{Problem: "cancel before start"}, opts...)
			},
		},
		{
			name:     "solve with candidate",
			wantCand: "ENTRY-CANDIDATE",
			call: func(solver *aletheia.Solver, ctx context.Context, opts ...graph.RunOption) (aletheia.Result, error) {
				return solver.Solve(ctx, aletheia.Request{Problem: "cancel before start", Candidate: &aletheia.Candidate{Content: "ENTRY-CANDIDATE"}}, opts...)
			},
		},
		{
			name:     "verify with candidate",
			wantCand: "ENTRY-CANDIDATE",
			call: func(solver *aletheia.Solver, ctx context.Context, opts ...graph.RunOption) (aletheia.Result, error) {
				return solver.Verify(ctx, aletheia.Request{Problem: "cancel before start", Candidate: &aletheia.Candidate{Content: "ENTRY-CANDIDATE"}}, opts...)
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			executor := &scriptedExecutor{}
			fixture := newRoleFixture(t,
				[]*scriptedResponse{roleResponse(t, "propose", "MUST-NOT-RUN", totalUsage(10))},
				[]*scriptedResponse{roleResponse(t, "approve", "MUST-NOT-RUN", totalUsage(20))},
				[]*scriptedResponse{roleResponse(t, "propose", "MUST-NOT-RUN", totalUsage(30))},
			)
			compileRecorder := &eventRecorder{}
			solver := fixture.solver(t,
				aletheia.WithGraphOptions(graph.WithDefaultObserver(compileRecorder.observer("default"))),
				aletheia.WithGeneratorTools(aletheia.Toolset{Tools: testTools("alpha"), Executor: executor}),
			)
			callRecorder := &eventRecorder{}
			ctx, cancel := context.WithCancel(t.Context())
			cancel()

			result, err := tc.call(solver, ctx, graph.WithObserver(callRecorder.observer("call")))
			require.Error(t, err)
			assert.ErrorIs(t, err, context.Canceled)
			assert.Empty(t, result.Status)
			assert.Zero(t, result.Steps)
			assert.Nil(t, result.Verification)
			assert.Empty(t, result.Explanation)
			assert.Zero(t, result.Usage)
			assert.Nil(t, result.ObserverErrors)
			if tc.wantCand == "" {
				assert.Nil(t, result.Candidate)
			} else {
				require.NotNil(t, result.Candidate)
				assert.Equal(t, tc.wantCand, result.Candidate.Content)
			}
			assertEventsKinds(t, compileRecorder, graph.RunStarted, graph.RunFinished)
			assert.ErrorIs(t, compileRecorder.lastEvent().Err, context.Canceled)
			assertEventsKinds(t, callRecorder, graph.RunStarted, graph.RunFinished)
			assert.Zero(t, fixture.generator.count())
			assert.Zero(t, fixture.verifier.count())
			assert.Zero(t, fixture.reviser.count())
			assert.Zero(t, executor.count())
			assert.Zero(t, fixture.pool.Stats().SubmittedTasks)
		})
	}
}

func TestCancellation_AfterProposal(t *testing.T) {
	t.Run("transition observer cancels", func(t *testing.T) {
		fixture := newRoleFixture(t,
			[]*scriptedResponse{roleResponse(t, "propose", "CANDIDATE-A", totalUsage(10))},
			[]*scriptedResponse{roleResponse(t, "approve", "MUST-NOT-RUN", totalUsage(20))},
			nil,
		)
		solver := fixture.solver(t)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		recorder := &eventRecorder{}
		observer := func(_ context.Context, event graph.Event) {
			if event.Kind == graph.Transition && event.Node == "generator" && event.Label == "propose" {
				cancel()
			}
		}
		result, err := solver.Solve(ctx, aletheia.Request{Problem: "cancel after proposal"},
			graph.WithObserver(recorder.observer("call")),
			graph.WithObserver(observer),
		)
		require.Error(t, err)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Empty(t, result.Status)
		assert.Equal(t, 1, result.Steps)
		require.NotNil(t, result.Candidate)
		assert.Equal(t, "CANDIDATE-A", result.Candidate.Content)
		assert.Nil(t, result.Verification)
		assert.Empty(t, result.Explanation)
		assert.Equal(t, lightweight.TokenUsage{TotalTokens: 10}, result.Usage.Generator)
		assert.Equal(t, 1, recorder.countKind(graph.NodeStarted))
		assert.Equal(t, 1, recorder.countKind(graph.NodeFinished))
		assert.ErrorIs(t, recorder.lastEvent().Err, context.Canceled)

		gen, ver, rev := fixture.requestCounts()
		assert.Equal(t, 1, gen)
		assert.Equal(t, 0, ver)
		assert.Equal(t, 0, rev)
		assert.Equal(t, uint64(1), fixture.pool.Stats().SubmittedTasks)
	})

	t.Run("verifier blocked during http and caller cancels", func(t *testing.T) {
		started := make(chan struct{})
		release := make(chan struct{})
		blocked := roleResponse(t, "approve", "DELAYED-APPROVAL", totalUsage(20))
		blocked.started = started
		blocked.release = release
		fixture := newRoleFixture(t,
			[]*scriptedResponse{roleResponse(t, "propose", "CANDIDATE-A", totalUsage(10))},
			[]*scriptedResponse{blocked},
			nil,
		)
		solver := fixture.solver(t)
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		defer cancel()
		type outcome struct {
			result aletheia.Result
			err    error
		}
		done := make(chan outcome, 1)
		go func() {
			result, err := solver.Solve(ctx, aletheia.Request{Problem: "cancel blocked verifier"})
			done <- outcome{result: result, err: err}
		}()
		select {
		case <-started:
		case <-time.After(5 * time.Second):
			cancel()
			t.Fatal("verifier request did not start")
		}
		cancel()
		var out outcome
		select {
		case out = <-done:
		case <-time.After(5 * time.Second):
			t.Fatal("Solve did not return after cancellation")
		}
		require.Error(t, out.err)
		assert.ErrorIs(t, out.err, context.Canceled)
		assert.Empty(t, out.result.Status)
		assert.Equal(t, 2, out.result.Steps)
		require.NotNil(t, out.result.Candidate)
		assert.Equal(t, "CANDIDATE-A", out.result.Candidate.Content)
		assert.Nil(t, out.result.Verification)
		assert.Empty(t, out.result.Explanation)
		gen, ver, rev := fixture.requestCounts()
		assert.Equal(t, 1, gen)
		assert.Equal(t, 1, ver)
		assert.Equal(t, 0, rev)

		snapshot := out.result
		blocked.unblock()
		fixture.pool.StopAndWait()
		assert.Equal(t, snapshot, out.result)
		assert.Equal(t, "CANDIDATE-A", out.result.Candidate.Content)
		assert.Nil(t, out.result.Verification)
		assert.Empty(t, out.result.Status)
	})
}

func TestCancellation_DuringCorrection(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	blocked := roleResponse(t, "propose", "LATE-CANDIDATE", totalUsage(12))
	blocked.started = started
	blocked.release = release
	fixture := newRoleFixture(t,
		[]*scriptedResponse{
			rawResponse(roleContent(t, "propose", "   "), totalUsage(10)),
			blocked,
		},
		nil,
		nil,
	)
	solver := fixture.solver(t)
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	defer cancel()
	type outcome struct {
		result aletheia.Result
		err    error
	}
	done := make(chan outcome, 1)
	go func() {
		result, err := solver.Solve(ctx, aletheia.Request{Problem: "cancel correction"})
		done <- outcome{result: result, err: err}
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
	case out = <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("Solve did not return after cancellation during correction")
	}
	require.Error(t, out.err)
	assert.ErrorIs(t, out.err, context.Canceled)
	assert.Empty(t, out.result.Status)
	assert.Equal(t, 1, out.result.Steps)
	assert.Nil(t, out.result.Candidate)
	assert.Nil(t, out.result.Verification)
	assert.Empty(t, out.result.Explanation)
	assert.Equal(t, lightweight.TokenUsage{TotalTokens: 10}, out.result.Usage.Generator)
	execErr, ok := errors.AsType[*graph.ExecutionError](out.err)
	require.True(t, ok)
	assert.Equal(t, graph.PhaseNode, execErr.Phase)
	assert.Equal(t, graph.NodeID("generator"), execErr.Node)
	assert.Equal(t, 1, execErr.Step)

	gen, ver, rev := fixture.requestCounts()
	assert.Equal(t, 2, gen)
	assert.Equal(t, 0, ver)
	assert.Equal(t, 0, rev)

	snapshot := out.result
	blocked.unblock()
	fixture.pool.StopAndWait()
	assert.Equal(t, snapshot, out.result)
	assert.Nil(t, out.result.Candidate)
	assert.Equal(t, uint64(2), fixture.pool.Stats().SubmittedTasks)
}

func TestCorrectionFailure_PreservesAcceptedState(t *testing.T) {
	t.Run("corrections exhausted", func(t *testing.T) {
		const feedback = "REVISE-FEEDBACK"
		fixture := newRoleFixture(t,
			nil,
			[]*scriptedResponse{roleResponse(t, "revise", feedback, totalUsage(20))},
			[]*scriptedResponse{
				rawResponse(roleContent(t, "propose", "   "), totalUsage(30)),
				rawResponse("not-json", totalUsage(31)),
				rawResponse(roleContent(t, "bogus", "x"), totalUsage(32)),
			},
		)
		solver := fixture.solver(t)
		caller := &aletheia.Candidate{Content: "ENTRY-CANDIDATE"}
		result, recorder, err := solveObserved(t, solver, aletheia.Request{
			Problem:   "correction exhaustion",
			Candidate: caller,
		})
		require.Error(t, err)
		assert.Empty(t, result.Status)
		assert.Equal(t, 2, result.Steps)
		require.NotNil(t, result.Candidate)
		assert.Equal(t, "ENTRY-CANDIDATE", result.Candidate.Content)
		assert.NotSame(t, caller, result.Candidate)
		assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Revise, Feedback: feedback}, result.Verification)
		assert.Empty(t, result.Explanation)
		assert.Equal(t, lightweight.TokenUsage{TotalTokens: 20}, result.Usage.Verifier)
		assert.Equal(t, lightweight.TokenUsage{TotalTokens: 32}, result.Usage.Reviser)
		assert.Zero(t, result.Usage.Generator)
		assert.Zero(t, result.Usage.Compaction)
		assert.Equal(t, 2, recorder.countKind(graph.NodeStarted))
		assert.Equal(t, 2, recorder.countKind(graph.NodeFinished))
		assert.Equal(t, "ENTRY-CANDIDATE", caller.Content)

		validationErr, ok := errors.AsType[*structuredoutput.ValidationError](err)
		require.True(t, ok, "expected validation error, got %T: %v", err, err)
		assert.NotNil(t, validationErr)
		assert.Contains(t, err.Error(), "role response validation failed after 2 correction attempt(s)")
		execErr, ok := errors.AsType[*graph.ExecutionError](err)
		require.True(t, ok)
		assert.Equal(t, graph.PhaseNode, execErr.Phase)
		assert.Equal(t, graph.NodeID("reviser"), execErr.Node)
		assert.Equal(t, 2, execErr.Step)

		gen, ver, rev := fixture.requestCounts()
		assert.Equal(t, 0, gen)
		assert.Equal(t, 1, ver)
		assert.Equal(t, 3, rev)
		assert.Equal(t, uint64(4), fixture.pool.Stats().SubmittedTasks)
	})

	t.Run("correction technical error", func(t *testing.T) {
		const feedback = "REVISE-FEEDBACK-TECH"
		fixture := newRoleFixture(t,
			nil,
			[]*scriptedResponse{roleResponse(t, "revise", feedback, totalUsage(15))},
			[]*scriptedResponse{
				rawResponse(roleContent(t, "propose", "   "), totalUsage(30)),
				errorResponse(http.StatusBadRequest),
			},
		)
		solver := fixture.solver(t)
		result, recorder, err := solveObserved(t, solver, aletheia.Request{
			Problem:   "correction technical",
			Candidate: &aletheia.Candidate{Content: "ENTRY-CANDIDATE"},
		})
		require.Error(t, err)
		assert.Empty(t, result.Status)
		assert.Equal(t, 2, result.Steps)
		require.NotNil(t, result.Candidate)
		assert.Equal(t, "ENTRY-CANDIDATE", result.Candidate.Content)
		assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Revise, Feedback: feedback}, result.Verification)
		assert.Empty(t, result.Explanation)
		assert.Equal(t, lightweight.TokenUsage{TotalTokens: 15}, result.Usage.Verifier)
		assert.Equal(t, lightweight.TokenUsage{TotalTokens: 30}, result.Usage.Reviser)
		assert.Equal(t, 2, recorder.countKind(graph.NodeStarted))
		_, isValidation := errors.AsType[*structuredoutput.ValidationError](err)
		assert.False(t, isValidation)
		providerErr, ok := errors.AsType[*openai.APIStatusError](err)
		require.True(t, ok, "expected provider error, got %T: %v", err, err)
		assert.Equal(t, http.StatusBadRequest, providerErr.StatusCode)
		execErr, ok := errors.AsType[*graph.ExecutionError](err)
		require.True(t, ok)
		assert.Equal(t, graph.NodeID("reviser"), execErr.Node)
		assert.Equal(t, 2, execErr.Step)
		gen, ver, rev := fixture.requestCounts()
		assert.Equal(t, 0, gen)
		assert.Equal(t, 1, ver)
		assert.Equal(t, 2, rev)
	})
}

func TestCancellation_BeforeEnd(t *testing.T) {
	fixture := newRoleFixture(t,
		[]*scriptedResponse{roleResponse(t, "propose", "CANDIDATE-A", totalUsage(10))},
		[]*scriptedResponse{roleResponse(t, "approve", "APPROVAL-BEFORE-CANCEL", totalUsage(20))},
		nil,
	)
	solver := fixture.solver(t)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	recorder := &eventRecorder{}
	observer := func(_ context.Context, event graph.Event) {
		if event.Kind == graph.Transition && event.Node == "verifier" && event.Next == graph.End && event.Label == "approve" {
			cancel()
		}
	}
	result, err := solver.Solve(ctx, aletheia.Request{Problem: "cancel before end"},
		graph.WithObserver(recorder.observer("call")),
		graph.WithObserver(observer),
	)
	require.Error(t, err)
	assert.ErrorIs(t, err, context.Canceled)
	assert.Empty(t, result.Status)
	assert.Equal(t, 2, result.Steps)
	require.NotNil(t, result.Candidate)
	assert.Equal(t, "CANDIDATE-A", result.Candidate.Content)
	assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: "APPROVAL-BEFORE-CANCEL"}, result.Verification)
	assert.Empty(t, result.Explanation)
	assert.Equal(t, 2, recorder.countKind(graph.NodeStarted))
	assert.Equal(t, 2, recorder.countKind(graph.NodeFinished))
	assert.ErrorIs(t, recorder.lastEvent().Err, context.Canceled)

	gen, ver, rev := fixture.requestCounts()
	assert.Equal(t, 1, gen)
	assert.Equal(t, 1, ver)
	assert.Equal(t, 0, rev)
	assert.Equal(t, uint64(2), fixture.pool.Stats().SubmittedTasks)
}

type expectedEvent struct {
	kind      graph.EventKind
	node      graph.NodeID
	nodeLabel string
	next      graph.NodeID
	label     string
	step      int
}

func successRunEvents() []expectedEvent {
	return []expectedEvent{
		{kind: graph.RunStarted},
		{kind: graph.Transition, node: graph.Start, nodeLabel: "start", next: graph.NodeID("generator"), label: "start_generator"},
		{kind: graph.NodeStarted, node: graph.NodeID("generator"), nodeLabel: "generator", step: 1},
		{kind: graph.NodeFinished, node: graph.NodeID("generator"), nodeLabel: "generator", step: 1},
		{kind: graph.Transition, node: graph.NodeID("generator"), nodeLabel: "generator", next: graph.NodeID("verifier"), label: "propose", step: 1},
		{kind: graph.NodeStarted, node: graph.NodeID("verifier"), nodeLabel: "verifier", step: 2},
		{kind: graph.NodeFinished, node: graph.NodeID("verifier"), nodeLabel: "verifier", step: 2},
		{kind: graph.Transition, node: graph.NodeID("verifier"), nodeLabel: "verifier", next: graph.End, label: "approve", step: 2},
		{kind: graph.RunFinished, node: graph.NodeID("verifier"), nodeLabel: "verifier", step: 2},
	}
}

func assertEventRecord(t *testing.T, record recordedEvent, want expectedEvent) {
	t.Helper()
	assert.Equal(t, "aletheia", record.GraphName)
	assert.Equal(t, want.kind, record.Kind)
	assert.Equal(t, want.node, record.Node)
	assert.Equal(t, want.nodeLabel, record.NodeLabel)
	assert.Equal(t, want.next, record.Next)
	assert.Equal(t, want.label, record.Label)
	assert.Equal(t, want.step, record.Step)
	assert.NoError(t, record.Err)
}

func TestObservers_OrderingMetadataAndPanicIsolation(t *testing.T) {
	const (
		problemMarker   = "SECRET-PROBLEM-MARKER"
		contextMarker   = "SECRET-CONTEXT-MARKER"
		criteriaMarker  = "SECRET-CRITERIA-MARKER"
		candidateMarker = "SECRET-CANDIDATE-MARKER"
		feedbackMarker  = "SECRET-FEEDBACK-MARKER"
		reasoningMarker = "SECRET-REASONING-MARKER"
		toolArgMarker   = "SECRET-TOOL-ARG-MARKER"
		secretMarker    = "SECRET-SECRET-VALUE"
		panicValue      = "SECRET-PANIC-VALUE-MARKER"
		panicCallValue  = "SECRET-PANIC-CALL-MARKER"
	)
	tool := testTool("secret_tool")
	tool.Function.Description = toolArgMarker
	fixture := newRoleFixture(t,
		[]*scriptedResponse{
			{content: roleContent(t, "propose", candidateMarker), reasoning: reasoningMarker, usage: totalUsage(10)},
			{content: roleContent(t, "propose", candidateMarker), reasoning: reasoningMarker, usage: totalUsage(11)},
		},
		[]*scriptedResponse{
			{content: roleContent(t, "approve", feedbackMarker), reasoning: reasoningMarker, usage: totalUsage(20)},
			{content: roleContent(t, "approve", feedbackMarker), reasoning: reasoningMarker, usage: totalUsage(21)},
		},
		nil,
	)
	orderRecorder := &eventRecorder{}
	panicDefault := func(context.Context, graph.Event) { panic(panicValue) }
	panicCall := func(context.Context, graph.Event) { panic(panicCallValue) }
	solver := fixture.solver(t,
		aletheia.WithGeneratorTools(aletheia.Toolset{Tools: []llms.Tool{tool}, Executor: &scriptedExecutor{}}),
		aletheia.WithGraphOptions(
			graph.WithDefaultObserver(orderRecorder.observer("D1")),
			graph.WithDefaultObserver(panicDefault),
			graph.WithDefaultObserver(orderRecorder.observer("D2")),
		),
	)
	req := aletheia.Request{
		Problem:  fmt.Sprintf("%s %s", problemMarker, secretMarker),
		Context:  contextMarker,
		Criteria: criteriaMarker,
	}

	result, err := solver.Solve(t.Context(), req,
		graph.WithObserver(orderRecorder.observer("C1")),
		graph.WithObserver(panicCall),
		graph.WithObserver(orderRecorder.observer("C2")),
	)
	require.NoError(t, err)
	assert.Equal(t, aletheia.Approved, result.Status)
	assert.Equal(t, 2, result.Steps)
	assert.Equal(t, candidateMarker, result.Candidate.Content)
	assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: feedbackMarker}, result.Verification)

	expected := successRunEvents()
	snapshot := orderRecorder.snapshot()
	require.Len(t, snapshot, len(expected)*4)
	for i, want := range expected {
		group := snapshot[i*4 : i*4+4]
		assert.Equal(t, []string{"D1", "D2", "C1", "C2"}, []string{group[0].Observer, group[1].Observer, group[2].Observer, group[3].Observer})
		for _, record := range group {
			assertEventRecord(t, record, want)
		}
	}

	require.Len(t, result.ObserverErrors, 2)
	wantErrors := []struct {
		index int
		kind  graph.EventKind
	}{
		{1, graph.RunStarted},
		{4, graph.RunStarted},
	}
	for i, want := range wantErrors {
		observerErr, ok := errors.AsType[*graph.ObserverError](result.ObserverErrors[i])
		require.True(t, ok, "observer error %d is %T", i, result.ObserverErrors[i])
		assert.Equal(t, want.index, observerErr.Index)
		assert.Equal(t, want.kind, observerErr.Kind)
		panicErr, ok := errors.AsType[*graph.PanicError](observerErr.Err)
		require.True(t, ok, "observer error %d cause is %T", i, observerErr.Err)
		assert.Equal(t, "graph callback panicked", panicErr.Error())
	}

	markers := []string{
		problemMarker, contextMarker, criteriaMarker, candidateMarker, feedbackMarker,
		reasoningMarker, toolArgMarker, secretMarker, panicValue, panicCallValue,
	}
	assertNoSensitiveMarkers(t, orderRecorder.eventText(), markers...)
	var observerErrText strings.Builder
	for _, observerErr := range result.ObserverErrors {
		observerErrText.WriteString(observerErr.Error())
		observerErrText.WriteByte('\n')
	}
	assertNoSensitiveMarkers(t, observerErrText.String(), markers...)

	orderRecorder.reset()
	result, err = solver.Solve(t.Context(), req)
	require.NoError(t, err)
	assert.Equal(t, aletheia.Approved, result.Status)
	assert.Equal(t, 2, result.Steps)
	require.Len(t, result.ObserverErrors, 1)
	observerErr, ok := errors.AsType[*graph.ObserverError](result.ObserverErrors[0])
	require.True(t, ok)
	assert.Equal(t, 1, observerErr.Index)
	assert.Equal(t, graph.RunStarted, observerErr.Kind)
	_, isPanic := errors.AsType[*graph.PanicError](observerErr.Err)
	assert.True(t, isPanic)

	snapshot = orderRecorder.snapshot()
	require.Len(t, snapshot, len(expected)*2)
	for i, want := range expected {
		group := snapshot[i*2 : i*2+2]
		assert.Equal(t, []string{"D1", "D2"}, []string{group[0].Observer, group[1].Observer})
		for _, record := range group {
			assertEventRecord(t, record, want)
		}
	}
}

func TestObservers_RawFailureSemantics(t *testing.T) {
	t.Run("admission failure visible raw", func(t *testing.T) {
		fixture := newRoleFixture(t,
			[]*scriptedResponse{roleResponse(t, "propose", "CANDIDATE-A", totalUsage(10))},
			nil,
			nil,
		)
		solver := fixture.solver(t)
		result, recorder, err := solveObserved(t, solver, aletheia.Request{Problem: "raw admission"}, graph.WithMaxSteps(1))
		require.NoError(t, err)
		assert.Equal(t, aletheia.Exhausted, result.Status)
		assert.Equal(t, 1, result.Steps)

		records := recorder.snapshot()
		finished := records[len(records)-1]
		assert.Equal(t, graph.RunFinished, finished.Kind)
		execErr, ok := errors.AsType[*graph.ExecutionError](finished.Err)
		require.True(t, ok, "expected raw execution error, got %T: %v", finished.Err, finished.Err)
		assert.Equal(t, graph.PhaseAdmission, execErr.Phase)
		assert.Equal(t, graph.NodeID("verifier"), execErr.Node)
		assert.Equal(t, 2, execErr.Step)
		assert.Equal(t, graph.ErrMaxStepsExceeded, execErr.Err)
		assert.Equal(t, []string{"generator"}, recorder.nodeEvents())
	})

	t.Run("node failure visible raw", func(t *testing.T) {
		fixture := newRoleFixture(t, []*scriptedResponse{errorResponse(http.StatusInternalServerError)}, nil, nil)
		solver := fixture.solver(t)
		result, recorder, err := solveObserved(t, solver, aletheia.Request{Problem: "raw node failure"})
		require.Error(t, err)
		assert.Empty(t, result.Status)
		assert.Equal(t, 1, result.Steps)

		var nodeFinished, runFinished *recordedEvent
		for _, record := range recorder.snapshot() {
			switch record.Kind {
			case graph.NodeFinished:
				record := record
				nodeFinished = &record
			case graph.RunFinished:
				record := record
				runFinished = &record
			}
		}
		require.NotNil(t, nodeFinished)
		require.NotNil(t, runFinished)
		nodeErr, ok := errors.AsType[*graph.ExecutionError](nodeFinished.Err)
		require.True(t, ok)
		assert.Equal(t, graph.PhaseNode, nodeErr.Phase)
		assert.Equal(t, graph.NodeID("generator"), nodeErr.Node)
		assert.Equal(t, 1, nodeErr.Step)
		providerErr, ok := errors.AsType[*openai.APIStatusError](nodeErr)
		require.True(t, ok)
		assert.Equal(t, http.StatusInternalServerError, providerErr.StatusCode)
		runErr, ok := errors.AsType[*graph.ExecutionError](runFinished.Err)
		require.True(t, ok)
		assert.Equal(t, graph.PhaseNode, runErr.Phase)
		assert.Equal(t, nodeErr.Node, runErr.Node)
		assert.NotContains(t, nodeFinished.Err.Error(), "aletheia: run failed")
		assert.Contains(t, err.Error(), "aletheia: run failed")
		_, publicExecErr := errors.AsType[*graph.ExecutionError](err)
		assert.True(t, publicExecErr)
	})
}

func TestObservers_NodeStartedCancellation(t *testing.T) {
	fixture := newRoleFixture(t,
		[]*scriptedResponse{roleResponse(t, "propose", "CANDIDATE-A", totalUsage(10))},
		[]*scriptedResponse{roleResponse(t, "approve", "MUST-NOT-RUN", totalUsage(20))},
		nil,
	)
	solver := fixture.solver(t)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	recorder := &eventRecorder{}
	observer := func(_ context.Context, event graph.Event) {
		if event.Kind == graph.NodeStarted && event.Node == "verifier" {
			cancel()
		}
	}
	result, err := solver.Solve(ctx, aletheia.Request{Problem: "cancel at node start"},
		graph.WithObserver(recorder.observer("call")),
		graph.WithObserver(observer),
	)
	require.Error(t, err)
	assert.ErrorIs(t, err, context.Canceled)
	assert.Empty(t, result.Status)
	assert.Equal(t, 2, result.Steps)
	require.NotNil(t, result.Candidate)
	assert.Equal(t, "CANDIDATE-A", result.Candidate.Content)
	assert.Nil(t, result.Verification)
	assert.Empty(t, result.Explanation)
	assert.Equal(t, lightweight.TokenUsage{TotalTokens: 10}, result.Usage.Generator)
	assert.Zero(t, result.Usage.Verifier)
	assert.Equal(t, []string{"generator", "verifier"}, recorder.nodeEvents())
	assert.Equal(t, 2, recorder.countKind(graph.NodeFinished))
	assert.ErrorIs(t, recorder.lastEvent().Err, context.Canceled)

	gen, ver, rev := fixture.requestCounts()
	assert.Equal(t, 1, gen)
	assert.Equal(t, 0, ver)
	assert.Equal(t, 0, rev)
	assert.Equal(t, uint64(1), fixture.pool.Stats().SubmittedTasks)

	execErr, ok := errors.AsType[*graph.ExecutionError](err)
	require.True(t, ok)
	assert.Equal(t, graph.PhaseNode, execErr.Phase)
	assert.Equal(t, graph.NodeID("verifier"), execErr.Node)
	assert.Equal(t, 2, execErr.Step)
}

func TestProviderFormatRejection_NoFallback(t *testing.T) {
	registry := &core.BackendRegistry{}
	generator := newScriptedServer(t, errorResponse(http.StatusBadRequest))
	verifier := newScriptedServer(t, roleResponse(t, "approve", "MUST-NOT-RUN", totalUsage(20)))
	genBackend := generator.backend(t, registry, "no-fallback-generator", "generator-model", func(cfg *config.ModelConfig) {
		cfg.JSONSchemaResponseFormat = true
	})
	verBackend := verifier.backend(t, registry, "no-fallback-verifier", "verifier-model", nil)
	pool := newTestPool(t, 1)
	compaction := validCompactionConfig(t)
	solver := newTestSolver(t, aletheia.Dependencies{
		Backend:    genBackend,
		Registry:   registry,
		Pool:       pool,
		Compaction: compaction,
	}, aletheia.WithVerifierBackend(verBackend))

	const payloadMarker = "SECRET-PROBLEM-PAYLOAD"
	recorder := &eventRecorder{}
	result, err := solver.Solve(t.Context(), aletheia.Request{Problem: fmt.Sprintf("%s solve", payloadMarker)},
		graph.WithObserver(recorder.observer("call")))
	require.Error(t, err)
	assert.Empty(t, result.Status)
	assert.Equal(t, 1, result.Steps)
	assert.Nil(t, result.Candidate)
	assert.Nil(t, result.Verification)
	assert.Empty(t, result.Explanation)
	assert.Zero(t, result.Usage)
	assert.Nil(t, result.ObserverErrors)

	execErr, ok := errors.AsType[*graph.ExecutionError](err)
	require.True(t, ok, "expected graph execution error, got %T: %v", err, err)
	assert.Equal(t, graph.PhaseNode, execErr.Phase)
	assert.Equal(t, graph.NodeID("generator"), execErr.Node)
	assert.Equal(t, 1, execErr.Step)
	providerErr, ok := errors.AsType[*openai.APIStatusError](err)
	require.True(t, ok, "expected provider error, got %T: %v", err, err)
	assert.Equal(t, http.StatusBadRequest, providerErr.StatusCode)
	_, isValidation := errors.AsType[*structuredoutput.ValidationError](err)
	assert.False(t, isValidation)
	assert.False(t, errors.Is(err, context.Canceled))
	assert.NotContains(t, err.Error(), payloadMarker)

	assert.Equal(t, 1, generator.count())
	assert.Equal(t, 0, verifier.count())
	assert.Equal(t, "json_schema", generator.requests()[0].responseFormat(t)["type"])
	assert.Equal(t, "generator-model", generator.requests()[0].Model)
	assert.Equal(t, uint64(1), pool.Stats().SubmittedTasks)
}

func TestVerifyRejectsLegacyFunctionCall(t *testing.T) {
	for _, stage := range []string{"working", "correction"} {
		t.Run(stage, func(t *testing.T) {
			approval := roleResponse(t, "approve", "ok", totalUsage(10))
			approval.legacyCall = true
			responses := []*scriptedResponse{approval}
			if stage == "correction" {
				responses = []*scriptedResponse{rawResponse("invalid", totalUsage(5)), approval}
			}
			f := newRoleFixture(t, nil, responses, nil)
			result, err := f.solver(t).Verify(t.Context(), aletheia.Request{Problem: "test", Candidate: &aletheia.Candidate{Content: "sample"}})
			require.ErrorIs(t, err, lightweight.ErrUnexpectedToolCalls)
			assert.Empty(t, result.Status)
			assert.Nil(t, result.Verification)
			assert.Equal(t, len(responses), f.verifier.count())
		})
	}
}
