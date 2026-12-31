package aletheia

import (
	"context"
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/graph"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

type workflowTestError struct {
	message string
}

func (e *workflowTestError) Error() string { return e.message }

func TestMapResult_SuccessFields(t *testing.T) {
	t.Run("approved state", func(t *testing.T) {
		candidate := &Candidate{Content: "A"}
		verification := &Verification{Verdict: Approve, Feedback: "ok"}
		usage := &Usage{
			Generator: lightweight.TokenUsage{PromptTokens: 1, CompletionTokens: 2, TotalTokens: 3},
			Verifier:  lightweight.TokenUsage{TotalTokens: 7},
		}
		observerCause := errors.New("observer failure")
		observerErr := &graph.ObserverError{Index: 0, Kind: graph.NodeStarted, Err: observerCause}
		state := runState{
			candidate:    candidate,
			verification: verification,
			status:       Approved,
			usage:        usage,
		}
		raw := graph.Result[runState]{
			State:          state,
			Steps:          7,
			ObserverErrors: []error{observerErr},
		}

		mapped, err := mapResult(raw, nil)
		require.NoError(t, err)
		require.Same(t, candidate, mapped.Candidate)
		require.Same(t, verification, mapped.Verification)
		require.Equal(t, Approved, mapped.Status)
		require.Empty(t, mapped.Explanation)
		require.Equal(t, 7, mapped.Steps)
		require.Len(t, mapped.ObserverErrors, 1)
		gotObserver, ok := errors.AsType[*graph.ObserverError](mapped.ObserverErrors[0])
		require.True(t, ok)
		require.Same(t, observerErr, gotObserver)
		require.Equal(t, Usage{
			Generator: lightweight.TokenUsage{PromptTokens: 1, CompletionTokens: 2, TotalTokens: 3},
			Verifier:  lightweight.TokenUsage{TotalTokens: 7},
		}, mapped.Usage)

		usage.Verifier.TotalTokens = 999
		assert.Equal(t, int64(7), mapped.Usage.Verifier.TotalTokens)
		mapped.Usage.Generator.TotalTokens = 555
		assert.Equal(t, int64(3), usage.Generator.TotalTokens)
		assert.Equal(t, int64(999), usage.Verifier.TotalTokens)
	})

	t.Run("unsolved state", func(t *testing.T) {
		candidate := &Candidate{Content: "A"}
		verification := &Verification{Verdict: Revise, Feedback: "fix X"}
		state := runState{
			candidate:    candidate,
			verification: verification,
			status:       Unsolved,
			explanation:  "cannot determine",
			usage:        &Usage{},
		}
		mapped, err := mapResult(graph.Result[runState]{State: state, Steps: 2}, nil)
		require.NoError(t, err)
		require.Equal(t, Unsolved, mapped.Status)
		require.Equal(t, "cannot determine", mapped.Explanation)
		require.NotContains(t, mapped.Explanation, "fix X")
		require.Same(t, candidate, mapped.Candidate)
		require.Same(t, verification, mapped.Verification)
		require.Equal(t, 2, mapped.Steps)
	})

	t.Run("verify rejected state", func(t *testing.T) {
		candidate := &Candidate{Content: "A"}
		verification := &Verification{Verdict: Revise, Feedback: "reject-marker"}
		state := runState{
			candidate:    candidate,
			verification: verification,
			status:       Rejected,
			usage:        &Usage{},
		}
		mapped, err := mapResult(graph.Result[runState]{State: state, Steps: 1}, nil)
		require.NoError(t, err)
		require.Equal(t, Rejected, mapped.Status)
		require.Empty(t, mapped.Explanation)
		require.NotContains(t, mapped.Explanation, "reject-marker")
		require.Same(t, candidate, mapped.Candidate)
		require.Same(t, verification, mapped.Verification)
		require.NotNil(t, mapped.Verification)
		require.Equal(t, Revise, mapped.Verification.Verdict)
		require.Equal(t, "reject-marker", mapped.Verification.Feedback)
		require.Equal(t, 1, mapped.Steps)
	})

	t.Run("nil usage and observers", func(t *testing.T) {
		mapped, err := mapResult(graph.Result[runState]{State: runState{}}, nil)
		require.NoError(t, err)
		require.Equal(t, Usage{}, mapped.Usage)
		require.Nil(t, mapped.ObserverErrors)
		require.Nil(t, mapped.Candidate)
		require.Nil(t, mapped.Verification)
		require.Empty(t, mapped.Status)
		require.Empty(t, mapped.Explanation)
		require.Equal(t, 0, mapped.Steps)
	})
}

func TestMapResult_ExhaustionExplanation(t *testing.T) {
	exhausted := &graph.ExecutionError{
		Node:  nodeGenerator,
		Phase: graph.PhaseAdmission,
		Step:  3,
		Err:   graph.ErrMaxStepsExceeded,
	}
	for _, tc := range []struct {
		name   string
		reason string
		want   string
	}{
		{name: "no reason", reason: "", want: exhaustedExplanation},
		{name: "whitespace reason", reason: " \t\n", want: exhaustedExplanation},
		{name: "verbatim reason", reason: "  pick another approach  ", want: "  pick another approach  "},
	} {
		t.Run(tc.name, func(t *testing.T) {
			candidate := &Candidate{Content: "A"}
			state := runState{
				candidate:     candidate,
				restartReason: tc.reason,
				status:        Unsolved,
				explanation:   "uncommitted explanation",
				usage:         &Usage{},
			}
			mapped, err := mapResult(graph.Result[runState]{State: state, Steps: 2}, exhausted)
			require.NoError(t, err)
			require.Equal(t, Exhausted, mapped.Status)
			require.Equal(t, tc.want, mapped.Explanation)
			require.Same(t, candidate, mapped.Candidate)
			require.Nil(t, mapped.Verification)
			require.Equal(t, 2, mapped.Steps)
		})
	}
}

func TestMapResult_ErrorPrecedence(t *testing.T) {
	t.Run("cancellation after approval before end", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		initial := workflowInitial(t, Request{
			Problem:   "problem",
			Candidate: &Candidate{Content: "A"},
		}, modeVerify)
		workflow, err := buildGraph(scriptedNodes(t, workflowScript{
			verifier: []verifierStep{{verdict: Approve, feedback: "approved-feedback"}},
		}))
		require.NoError(t, err)
		raw, runErr := workflow.Run(ctx, initial, graph.WithMaxSteps(1), graph.WithObserver(func(_ context.Context, event graph.Event) {
			if event.Kind == graph.NodeFinished && event.Node == nodeVerifier {
				cancel()
			}
		}))
		require.ErrorIs(t, runErr, context.Canceled)
		require.Equal(t, 1, raw.Steps)
		require.Equal(t, Approved, raw.State.status)
		require.NotNil(t, raw.State.candidate)
		require.Equal(t, "A", raw.State.candidate.Content)
		require.NotNil(t, raw.State.verification)
		require.Equal(t, Approve, raw.State.verification.Verdict)
		require.Equal(t, "approved-feedback", raw.State.verification.Feedback)

		mapped, mapErr := mapResult(raw, runErr)
		require.Error(t, mapErr)
		require.Empty(t, mapped.Status)
		require.Empty(t, mapped.Explanation)
		require.NotEqual(t, Approved, mapped.Status)
		require.NotNil(t, mapped.Candidate)
		require.Equal(t, "A", mapped.Candidate.Content)
		require.NotNil(t, mapped.Verification)
		require.Equal(t, Approve, mapped.Verification.Verdict)
		require.Equal(t, "approved-feedback", mapped.Verification.Feedback)
		require.Equal(t, 1, mapped.Steps)
		require.ErrorIs(t, mapErr, context.Canceled)
	})

	t.Run("cancellation after unsolved before end", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
		workflow, err := buildGraph(scriptedNodes(t, workflowScript{
			generator: []generatorStep{{content: "unsolved-explanation"}},
		}))
		require.NoError(t, err)
		raw, runErr := workflow.Run(ctx, initial, graph.WithObserver(func(_ context.Context, event graph.Event) {
			if event.Kind == graph.NodeFinished && event.Node == nodeGenerator {
				cancel()
			}
		}))
		require.ErrorIs(t, runErr, context.Canceled)
		require.Equal(t, 1, raw.Steps)
		require.Equal(t, Unsolved, raw.State.status)
		require.Equal(t, "unsolved-explanation", raw.State.explanation)

		mapped, mapErr := mapResult(raw, runErr)
		require.Error(t, mapErr)
		require.Empty(t, mapped.Status)
		require.Empty(t, mapped.Explanation)
		require.Nil(t, mapped.Candidate)
		require.Nil(t, mapped.Verification)
		require.Equal(t, 1, mapped.Steps)
		require.ErrorIs(t, mapErr, context.Canceled)
	})

	t.Run("node error keeps accepted state and diagnostic usage", func(t *testing.T) {
		initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
		sentinel := &workflowTestError{message: "verifier failed"}
		workflow, err := buildGraph(scriptedNodes(t, workflowScript{
			generator: []generatorStep{{content: "A", propose: true}},
			verifier: []verifierStep{{
				err: sentinel,
				before: func(state *runState) {
					state.usage.Verifier.TotalTokens = 7
					state.candidate = &Candidate{Content: "B"}
					state.verification = &Verification{Verdict: Approve, Feedback: "uncommitted"}
					state.status = Approved
					state.explanation = "uncommitted"
				},
			}},
		}))
		require.NoError(t, err)
		raw, runErr := workflow.Run(t.Context(), initial)
		require.ErrorIs(t, runErr, sentinel)
		require.Equal(t, 2, raw.Steps)
		require.NotNil(t, raw.State.candidate)
		require.Equal(t, "A", raw.State.candidate.Content)
		require.Nil(t, raw.State.verification)
		require.Empty(t, raw.State.status)
		require.Empty(t, raw.State.explanation)
		require.Same(t, initial.usage, raw.State.usage)
		require.Equal(t, int64(7), initial.usage.Verifier.TotalTokens)

		mapped, mapErr := mapResult(raw, runErr)
		require.Error(t, mapErr)
		require.Empty(t, mapped.Status)
		require.Empty(t, mapped.Explanation)
		require.NotNil(t, mapped.Candidate)
		require.Equal(t, "A", mapped.Candidate.Content)
		require.Nil(t, mapped.Verification)
		require.Equal(t, 2, mapped.Steps)
		require.Equal(t, int64(7), mapped.Usage.Verifier.TotalTokens)
		require.ErrorIs(t, mapErr, sentinel)
		typed, ok := errors.AsType[*workflowTestError](mapErr)
		require.True(t, ok)
		require.Same(t, sentinel, typed)
	})

	t.Run("node error after accepted verification", func(t *testing.T) {
		initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
		sentinel := &workflowTestError{message: "reviser failed"}
		workflow, err := buildGraph(scriptedNodes(t, workflowScript{
			generator: []generatorStep{{content: "A", propose: true}},
			verifier:  []verifierStep{{verdict: Revise, feedback: "revise-feedback"}},
			reviser: []reviserStep{{
				err: sentinel,
				before: func(state *runState) {
					state.usage.Reviser.CompletionTokens = 5
					state.candidate = &Candidate{Content: "uncommitted"}
				},
			}},
		}))
		require.NoError(t, err)
		raw, runErr := workflow.Run(t.Context(), initial)
		require.ErrorIs(t, runErr, sentinel)
		require.Equal(t, 3, raw.Steps)

		mapped, mapErr := mapResult(raw, runErr)
		require.Error(t, mapErr)
		require.Empty(t, mapped.Status)
		require.Empty(t, mapped.Explanation)
		require.NotNil(t, mapped.Candidate)
		require.Equal(t, "A", mapped.Candidate.Content)
		require.NotNil(t, mapped.Verification)
		require.Equal(t, Revise, mapped.Verification.Verdict)
		require.Equal(t, "revise-feedback", mapped.Verification.Feedback)
		require.Equal(t, 3, mapped.Steps)
		require.Equal(t, int64(5), mapped.Usage.Reviser.CompletionTokens)
		require.ErrorIs(t, mapErr, sentinel)
	})

	t.Run("technical failure after replacement", func(t *testing.T) {
		initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
		sentinel := &workflowTestError{message: "second verifier failed"}
		workflow, err := buildGraph(scriptedNodes(t, workflowScript{
			generator: []generatorStep{{content: "A", propose: true}},
			verifier: []verifierStep{
				{verdict: Revise, feedback: "feedback1"},
				{
					err: sentinel,
					before: func(state *runState) {
						state.usage.Verifier.PromptTokens = 9
						state.verification = &Verification{Verdict: Approve, Feedback: "uncommitted"}
					},
				},
			},
			reviser: []reviserStep{{content: "B", propose: true}},
		}))
		require.NoError(t, err)
		raw, runErr := workflow.Run(t.Context(), initial)
		require.ErrorIs(t, runErr, sentinel)
		require.Equal(t, 4, raw.Steps)
		require.NotNil(t, raw.State.candidate)
		require.Equal(t, "B", raw.State.candidate.Content)
		require.Nil(t, raw.State.verification)

		mapped, mapErr := mapResult(raw, runErr)
		require.Error(t, mapErr)
		require.Empty(t, mapped.Status)
		require.Empty(t, mapped.Explanation)
		require.NotNil(t, mapped.Candidate)
		require.Equal(t, "B", mapped.Candidate.Content)
		require.Nil(t, mapped.Verification)
		require.Equal(t, 4, mapped.Steps)
		require.Equal(t, int64(9), mapped.Usage.Verifier.PromptTokens)
		require.ErrorIs(t, mapErr, sentinel)
	})

	t.Run("node panic", func(t *testing.T) {
		initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
		workflow, err := buildGraph(scriptedNodes(t, workflowScript{
			generator: []generatorStep{{content: "A", propose: true}},
			verifier:  []verifierStep{{verdict: Revise, feedback: "revise-feedback"}},
			reviser: []reviserStep{{
				before: func(*runState) { panic("simulated node failure") },
			}},
		}))
		require.NoError(t, err)
		raw, runErr := workflow.Run(t.Context(), initial)
		require.Error(t, runErr)
		require.Equal(t, 3, raw.Steps)
		execution, ok := errors.AsType[*graph.ExecutionError](runErr)
		require.True(t, ok)
		require.Equal(t, graph.PhaseNode, execution.Phase)
		require.Equal(t, nodeReviser, execution.Node)
		panicErr, ok := errors.AsType[*graph.PanicError](runErr)
		require.True(t, ok)
		require.NotNil(t, panicErr)

		mapped, mapErr := mapResult(raw, runErr)
		require.Error(t, mapErr)
		require.Empty(t, mapped.Status)
		require.Empty(t, mapped.Explanation)
		require.NotNil(t, mapped.Candidate)
		require.Equal(t, "A", mapped.Candidate.Content)
		require.NotNil(t, mapped.Verification)
		require.Equal(t, Revise, mapped.Verification.Verdict)
		require.Equal(t, "revise-feedback", mapped.Verification.Feedback)
		require.Equal(t, 3, mapped.Steps)
		mappedExecution, ok := errors.AsType[*graph.ExecutionError](mapErr)
		require.True(t, ok)
		require.Equal(t, graph.PhaseNode, mappedExecution.Phase)
		mappedPanic, ok := errors.AsType[*graph.PanicError](mapErr)
		require.True(t, ok)
		require.NotNil(t, mappedPanic)
	})

	t.Run("observer panic on success", func(t *testing.T) {
		initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
		workflow, err := buildGraph(scriptedNodes(t, workflowScript{
			generator: []generatorStep{{content: "A", propose: true}},
			verifier:  []verifierStep{{verdict: Approve, feedback: "ok"}},
		}))
		require.NoError(t, err)
		raw, runErr := workflow.Run(t.Context(), initial, graph.WithObserver(func(_ context.Context, event graph.Event) {
			if event.Kind == graph.NodeStarted {
				panic("observer failed")
			}
		}))
		require.NoError(t, runErr)
		require.Equal(t, Approved, raw.State.status)
		require.Len(t, raw.ObserverErrors, 1)
		observerErr, ok := errors.AsType[*graph.ObserverError](raw.ObserverErrors[0])
		require.True(t, ok)
		panicErr, ok := errors.AsType[*graph.PanicError](raw.ObserverErrors[0])
		require.True(t, ok)
		require.NotNil(t, panicErr)

		mapped, mapErr := mapResult(raw, runErr)
		require.NoError(t, mapErr)
		require.Equal(t, Approved, mapped.Status)
		require.Equal(t, "A", mapped.Candidate.Content)
		require.NotNil(t, mapped.Verification)
		require.Equal(t, Approve, mapped.Verification.Verdict)
		require.Equal(t, raw.ObserverErrors, mapped.ObserverErrors)
		require.Len(t, mapped.ObserverErrors, 1)
		mappedObserver, ok := errors.AsType[*graph.ObserverError](mapped.ObserverErrors[0])
		require.True(t, ok)
		require.Same(t, observerErr, mappedObserver)
	})

	t.Run("routing failure", func(t *testing.T) {
		t.Run("unknown internal route with accepted verification", func(t *testing.T) {
			initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
			nodes := roleNodes{
				generator: func(_ context.Context, in runState) (runState, error) {
					return in.acceptGeneratorProposal("A"), nil
				},
				verifier: func(_ context.Context, in runState) (runState, error) {
					next, err := in.acceptVerification(Approve, "ok")
					if err != nil {
						return in, err
					}
					next.next = route("bogus")
					return next, nil
				},
				reviser: workflowNoopNode,
			}
			workflow, err := buildGraph(nodes)
			require.NoError(t, err)
			raw, runErr := workflow.Run(t.Context(), initial)
			require.Error(t, runErr)
			execution, ok := errors.AsType[*graph.ExecutionError](runErr)
			require.True(t, ok)
			require.Equal(t, graph.PhaseRouting, execution.Phase)
			require.Equal(t, nodeVerifier, execution.Node)
			require.Equal(t, 2, raw.Steps)
			require.Equal(t, Approved, raw.State.status)

			mapped, mapErr := mapResult(raw, runErr)
			require.Error(t, mapErr)
			require.Empty(t, mapped.Status)
			require.Empty(t, mapped.Explanation)
			require.NotEqual(t, Exhausted, mapped.Status)
			require.NotNil(t, mapped.Candidate)
			require.Equal(t, "A", mapped.Candidate.Content)
			require.NotNil(t, mapped.Verification)
			require.Equal(t, Approve, mapped.Verification.Verdict)
			require.Equal(t, "ok", mapped.Verification.Feedback)
			require.Equal(t, 2, mapped.Steps)
			mappedExecution, ok := errors.AsType[*graph.ExecutionError](mapErr)
			require.True(t, ok)
			require.Equal(t, graph.PhaseRouting, mappedExecution.Phase)
		})

		t.Run("wrong source route preserves unknown branch", func(t *testing.T) {
			initial := workflowInitial(t, Request{Problem: "problem"}, modeSolve)
			nodes := roleNodes{
				generator: func(_ context.Context, in runState) (runState, error) {
					next := in.acceptGeneratorProposal("A")
					next.next = routeApprove
					return next, nil
				},
				verifier: workflowNoopNode,
				reviser:  workflowNoopNode,
			}
			workflow, err := buildGraph(nodes)
			require.NoError(t, err)
			raw, runErr := workflow.Run(t.Context(), initial)
			require.Error(t, runErr)
			require.ErrorIs(t, runErr, graph.ErrUnknownBranch)
			execution, ok := errors.AsType[*graph.ExecutionError](runErr)
			require.True(t, ok)
			require.Equal(t, graph.PhaseRouting, execution.Phase)
			require.Equal(t, nodeGenerator, execution.Node)

			mapped, mapErr := mapResult(raw, runErr)
			require.Error(t, mapErr)
			require.ErrorIs(t, mapErr, graph.ErrUnknownBranch)
			require.Empty(t, mapped.Status)
			require.Empty(t, mapped.Explanation)
			require.NotNil(t, mapped.Candidate)
			require.Equal(t, "A", mapped.Candidate.Content)
			require.Nil(t, mapped.Verification)
			require.Equal(t, 1, mapped.Steps)
			mappedExecution, ok := errors.AsType[*graph.ExecutionError](mapErr)
			require.True(t, ok)
			require.Equal(t, graph.PhaseRouting, mappedExecution.Phase)
		})
	})

	t.Run("cancellation before start", func(t *testing.T) {
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		initial := workflowInitial(t, Request{
			Problem:   "problem",
			Candidate: &Candidate{Content: "A"},
		}, modeSolve)
		workflow, err := buildGraph(scriptedNodes(t, workflowScript{
			verifier: []verifierStep{{verdict: Approve, feedback: "must not run"}},
		}))
		require.NoError(t, err)
		raw, runErr := workflow.Run(ctx, initial)
		require.ErrorIs(t, runErr, context.Canceled)
		require.Equal(t, 0, raw.Steps)
		require.Same(t, initial.candidate, raw.State.candidate)
		require.Same(t, initial.usage, raw.State.usage)

		mapped, mapErr := mapResult(raw, runErr)
		require.Error(t, mapErr)
		require.Empty(t, mapped.Status)
		require.Empty(t, mapped.Explanation)
		require.NotNil(t, mapped.Candidate)
		require.Equal(t, "A", mapped.Candidate.Content)
		require.Nil(t, mapped.Verification)
		require.Equal(t, 0, mapped.Steps)
		require.Equal(t, Usage{}, mapped.Usage)
		require.ErrorIs(t, mapErr, context.Canceled)
	})

	t.Run("wrapper text excludes state text", func(t *testing.T) {
		cause := errors.New("plain-failure")
		observerErr := &workflowTestError{message: "observer-marker-xyz"}
		result := graph.Result[runState]{
			State: runState{
				problem:       "problem-marker-xyz",
				contextText:   "context-marker-xyz",
				criteria:      "criteria-marker-xyz",
				candidate:     &Candidate{Content: "candidate-marker-xyz"},
				verification:  &Verification{Verdict: Revise, Feedback: "feedback-marker-xyz"},
				restartReason: "restart-marker-xyz",
				explanation:   "explanation-marker-xyz",
				status:        Approved,
				usage:         &Usage{},
			},
			Steps:          4,
			ObserverErrors: []error{observerErr},
		}
		mapped, mapErr := mapResult(result, cause)
		require.Error(t, mapErr)
		require.EqualError(t, mapErr, "aletheia: run failed: plain-failure")
		require.ErrorIs(t, mapErr, cause)
		for _, marker := range []string{
			"problem-marker-xyz",
			"context-marker-xyz",
			"criteria-marker-xyz",
			"candidate-marker-xyz",
			"feedback-marker-xyz",
			"restart-marker-xyz",
			"explanation-marker-xyz",
		} {
			require.NotContains(t, mapErr.Error(), marker)
		}
		require.Empty(t, mapped.Status)
		require.Empty(t, mapped.Explanation)
		require.NotNil(t, mapped.Candidate)
		require.Equal(t, "candidate-marker-xyz", mapped.Candidate.Content)
		require.Equal(t, 4, mapped.Steps)
		require.Len(t, mapped.ObserverErrors, 1)
		require.Same(t, observerErr, mapped.ObserverErrors[0])
	})

	t.Run("wrapped error identity", func(t *testing.T) {
		custom := &workflowTestError{message: "custom failure"}
		exec := &graph.ExecutionError{Node: nodeVerifier, Phase: graph.PhaseNode, Step: 3, Err: custom}
		result := graph.Result[runState]{State: runState{usage: &Usage{}}, Steps: 3}
		mapped, mapErr := mapResult(result, exec)
		require.Error(t, mapErr)
		require.ErrorIs(t, mapErr, custom)
		require.Empty(t, mapped.Status)
		require.Empty(t, mapped.Explanation)
		require.Equal(t, 3, mapped.Steps)
		gotCustom, ok := errors.AsType[*workflowTestError](mapErr)
		require.True(t, ok)
		require.Same(t, custom, gotCustom)
		gotExec, ok := errors.AsType[*graph.ExecutionError](mapErr)
		require.True(t, ok)
		require.Same(t, exec, gotExec)
		require.Equal(t, graph.PhaseNode, gotExec.Phase)
		require.Equal(t, nodeVerifier, gotExec.Node)
		require.Equal(t, 3, gotExec.Step)
	})
}
