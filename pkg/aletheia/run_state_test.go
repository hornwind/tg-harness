package aletheia

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestInitialRunState_EntrySelection(t *testing.T) {
	t.Run("solve without candidate", func(t *testing.T) {
		req := Request{
			Problem:  "  problem with spaces\nsecond line  ",
			Context:  "context {\"json\": true}\n",
			Criteria: " \tcriteria with tabs ",
		}
		state, err := initialRunState(req, modeSolve)
		require.NoError(t, err)
		require.Equal(t, routeStartGenerator, state.next)
		require.False(t, state.verifyOnly)
		require.Nil(t, state.candidate)
		require.Nil(t, state.verification)
		require.Empty(t, state.status)
		require.Empty(t, state.explanation)
		require.Empty(t, state.restartReason)
		require.NotNil(t, state.usage)
		require.Equal(t, Usage{}, *state.usage)
		require.Equal(t, req.Problem, state.problem)
		require.Equal(t, req.Context, state.contextText)
		require.Equal(t, req.Criteria, state.criteria)
	})

	t.Run("solve with candidate", func(t *testing.T) {
		original := &Candidate{Content: "A"}
		req := Request{
			Problem:   "problem",
			Context:   "context",
			Criteria:  "criteria",
			Candidate: original,
		}
		state, err := initialRunState(req, modeSolve)
		require.NoError(t, err)
		require.Equal(t, routeStartVerifier, state.next)
		require.False(t, state.verifyOnly)
		require.NotNil(t, state.candidate)
		require.NotSame(t, original, state.candidate)
		require.Equal(t, "A", state.candidate.Content)
		require.Nil(t, state.verification)
		require.Empty(t, state.status)
		require.Empty(t, state.explanation)
		require.Empty(t, state.restartReason)
		require.NotNil(t, state.usage)
		require.Equal(t, Usage{}, *state.usage)
		require.Equal(t, req.Problem, state.problem)
		require.Equal(t, req.Context, state.contextText)
		require.Equal(t, req.Criteria, state.criteria)

		original.Content = "mutated"
		require.Equal(t, "A", state.candidate.Content)
		require.Equal(t, "mutated", original.Content)
	})

	t.Run("verify with candidate", func(t *testing.T) {
		original := &Candidate{Content: "candidate copy"}
		req := Request{Problem: "problem", Candidate: original}
		state, err := initialRunState(req, modeVerify)
		require.NoError(t, err)
		require.Equal(t, routeStartVerifier, state.next)
		require.True(t, state.verifyOnly)
		require.NotNil(t, state.candidate)
		require.NotSame(t, original, state.candidate)
		require.Equal(t, "candidate copy", state.candidate.Content)
		require.Nil(t, state.verification)
		require.Empty(t, state.status)
		require.Empty(t, state.explanation)
		require.Empty(t, state.restartReason)
		require.NotNil(t, state.usage)
		require.Equal(t, Usage{}, *state.usage)

		original.Content = "changed"
		require.Equal(t, "candidate copy", state.candidate.Content)
		require.Equal(t, "changed", original.Content)
	})

	t.Run("verify without candidate", func(t *testing.T) {
		state, err := initialRunState(Request{Problem: "problem"}, modeVerify)
		require.Error(t, err)
		require.Equal(t, runState{}, state)
		require.Nil(t, state.usage)
	})

	t.Run("unknown mode", func(t *testing.T) {
		state, err := initialRunState(Request{Problem: "problem", Candidate: &Candidate{Content: "A"}}, runMode(99))
		require.Error(t, err)
		require.Equal(t, runState{}, state)
	})

	t.Run("fresh usage pointer per run", func(t *testing.T) {
		first, err := initialRunState(Request{Problem: "problem"}, modeSolve)
		require.NoError(t, err)
		second, err := initialRunState(Request{Problem: "problem"}, modeSolve)
		require.NoError(t, err)
		require.NotNil(t, first.usage)
		require.NotNil(t, second.usage)
		require.NotSame(t, first.usage, second.usage)
	})
}

func TestRunState_ProposalReplacementClearsState(t *testing.T) {
	for _, tc := range []struct {
		name       string
		transition func(runState) runState
	}{
		{
			name:       "generator proposal",
			transition: func(state runState) runState { return state.acceptGeneratorProposal("A") },
		},
		{
			name:       "reviser proposal",
			transition: func(state runState) runState { return state.acceptReviserProposal("A") },
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			oldCandidate := &Candidate{Content: "A"}
			oldVerification := &Verification{Verdict: Revise, Feedback: "fix X"}
			usage := &Usage{}
			usage.Verifier.TotalTokens = 3
			input := runState{
				problem:       "problem",
				contextText:   "context",
				criteria:      "criteria",
				verifyOnly:    true,
				candidate:     oldCandidate,
				verification:  oldVerification,
				restartReason: "old reason",
				explanation:   "stale",
				status:        Approved,
				next:          routeRevise,
				usage:         usage,
			}

			got := tc.transition(input)

			require.NotNil(t, got.candidate)
			require.NotSame(t, oldCandidate, got.candidate)
			require.Equal(t, "A", got.candidate.Content)
			require.Nil(t, got.verification)
			require.Empty(t, got.explanation)
			require.Empty(t, got.restartReason)
			require.Empty(t, got.status)
			require.Equal(t, routePropose, got.next)
			require.Equal(t, "problem", got.problem)
			require.Equal(t, "context", got.contextText)
			require.Equal(t, "criteria", got.criteria)
			require.True(t, got.verifyOnly)
			require.Same(t, usage, got.usage)
			require.Equal(t, int64(3), got.usage.Verifier.TotalTokens)

			require.Same(t, oldCandidate, input.candidate)
			require.Same(t, oldVerification, input.verification)
			require.Equal(t, "A", oldCandidate.Content)
			require.Equal(t, Revise, oldVerification.Verdict)
			require.Equal(t, "fix X", oldVerification.Feedback)
			assert.Equal(t, "old reason", input.restartReason)
			assert.Equal(t, "stale", input.explanation)
		})
	}

	t.Run("proposal from scratch", func(t *testing.T) {
		usage := &Usage{}
		input := runState{problem: "problem", usage: usage}
		got := input.acceptGeneratorProposal("fresh")

		require.NotNil(t, got.candidate)
		require.Equal(t, "fresh", got.candidate.Content)
		require.Nil(t, got.verification)
		require.Empty(t, got.explanation)
		require.Empty(t, got.restartReason)
		require.Empty(t, got.status)
		require.Equal(t, routePropose, got.next)
		require.Same(t, usage, got.usage)
	})
}

func TestRunState_GeneratorUnsolved(t *testing.T) {
	t.Run("from scratch", func(t *testing.T) {
		usage := &Usage{}
		input := runState{problem: "problem", usage: usage}
		got := input.acceptGeneratorUnsolved("cannot determine X")

		require.Nil(t, got.candidate)
		require.Nil(t, got.verification)
		require.Equal(t, "cannot determine X", got.explanation)
		require.Equal(t, Unsolved, got.status)
		require.Equal(t, routeUnsolved, got.next)
		require.Empty(t, got.restartReason)
		require.Same(t, usage, got.usage)
	})

	t.Run("after restart preserves candidate and verification", func(t *testing.T) {
		candidate := &Candidate{Content: "A"}
		verification := &Verification{Verdict: Revise, Feedback: "fix X"}
		usage := &Usage{}
		input := runState{
			problem:       "problem",
			contextText:   "context",
			criteria:      "criteria",
			candidate:     candidate,
			verification:  verification,
			restartReason: "fresh approach",
			explanation:   "old explanation",
			usage:         usage,
		}

		got := input.acceptGeneratorUnsolved("cannot determine X")

		require.Same(t, candidate, got.candidate)
		require.Same(t, verification, got.verification)
		require.Equal(t, Revise, got.verification.Verdict)
		require.Equal(t, "fix X", got.verification.Feedback)
		require.Equal(t, "cannot determine X", got.explanation)
		require.NotContains(t, got.explanation, "fix X")
		require.Equal(t, Unsolved, got.status)
		require.Equal(t, routeUnsolved, got.next)
		require.Empty(t, got.restartReason)
		require.Same(t, usage, got.usage)
		require.Equal(t, "problem", got.problem)
		require.Equal(t, "context", got.contextText)
		require.Equal(t, "criteria", got.criteria)
	})

	t.Run("after verifier restart preserves restart verification", func(t *testing.T) {
		candidate := &Candidate{Content: "A"}
		usage := &Usage{}
		input := runState{candidate: candidate, next: routeStartVerifier, usage: usage}
		restarted, err := input.acceptVerification(Restart, "different approach")
		require.NoError(t, err)
		require.Equal(t, "different approach", restarted.restartReason)

		got := restarted.acceptGeneratorUnsolved("new unsolved text")

		require.Same(t, candidate, got.candidate)
		require.NotNil(t, got.verification)
		require.Same(t, restarted.verification, got.verification)
		require.Equal(t, Restart, got.verification.Verdict)
		require.Equal(t, "different approach", got.verification.Feedback)
		require.Equal(t, "new unsolved text", got.explanation)
		require.NotContains(t, got.explanation, "different approach")
		require.Equal(t, Unsolved, got.status)
		require.Equal(t, routeUnsolved, got.next)
		require.Empty(t, got.restartReason)
		require.Same(t, usage, got.usage)
	})
}

func TestRunState_VerifierOutcomes(t *testing.T) {
	const feedback = "verifier feedback"

	for _, tc := range []struct {
		name              string
		verifyOnly        bool
		verdict           Verdict
		wantStatus        Status
		wantNext          route
		wantRestartReason string
	}{
		{
			name:       "solve approve",
			verdict:    Approve,
			wantStatus: Approved,
			wantNext:   routeApprove,
		},
		{
			name:       "solve revise",
			verdict:    Revise,
			wantStatus: "",
			wantNext:   routeRevise,
		},
		{
			name:              "solve restart",
			verdict:           Restart,
			wantStatus:        "",
			wantNext:          routeRestart,
			wantRestartReason: feedback,
		},
		{
			name:       "solve inconclusive",
			verdict:    InconclusiveVerdict,
			wantStatus: Inconclusive,
			wantNext:   routeInconclusive,
		},
		{
			name:       "verify approve",
			verifyOnly: true,
			verdict:    Approve,
			wantStatus: Approved,
			wantNext:   routeApprove,
		},
		{
			name:       "verify revise",
			verifyOnly: true,
			verdict:    Revise,
			wantStatus: Rejected,
			wantNext:   routeRejectRevise,
		},
		{
			name:       "verify restart",
			verifyOnly: true,
			verdict:    Restart,
			wantStatus: Rejected,
			wantNext:   routeRejectRestart,
		},
		{
			name:       "verify inconclusive",
			verifyOnly: true,
			verdict:    InconclusiveVerdict,
			wantStatus: Inconclusive,
			wantNext:   routeInconclusive,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			candidate := &Candidate{Content: "A"}
			oldVerification := &Verification{Verdict: Revise, Feedback: "old feedback"}
			usage := &Usage{}
			input := runState{
				problem:       "problem",
				contextText:   "context",
				criteria:      "criteria",
				verifyOnly:    tc.verifyOnly,
				candidate:     candidate,
				verification:  oldVerification,
				restartReason: "stale reason",
				explanation:   "stale explanation",
				status:        Unsolved,
				next:          routeUnsolved,
				usage:         usage,
			}

			got, err := input.acceptVerification(tc.verdict, feedback)
			require.NoError(t, err)

			require.NotNil(t, got.verification)
			require.NotSame(t, oldVerification, got.verification)
			require.Equal(t, tc.verdict, got.verification.Verdict)
			require.Equal(t, feedback, got.verification.Feedback)
			require.Same(t, candidate, got.candidate)
			require.Equal(t, tc.wantStatus, got.status)
			require.Equal(t, tc.wantNext, got.next)
			require.Equal(t, tc.wantRestartReason, got.restartReason)
			require.Empty(t, got.explanation)
			require.Equal(t, tc.verifyOnly, got.verifyOnly)
			require.Same(t, usage, got.usage)
			require.Equal(t, "problem", got.problem)
			require.Equal(t, "context", got.contextText)
			require.Equal(t, "criteria", got.criteria)

			require.Same(t, oldVerification, input.verification)
			require.Equal(t, Revise, oldVerification.Verdict)
			require.Equal(t, "old feedback", oldVerification.Feedback)
			require.Equal(t, "A", candidate.Content)

			if tc.verifyOnly && (tc.verdict == Revise || tc.verdict == Restart) {
				require.NotEqual(t, routeRevise, got.next)
				require.NotEqual(t, routeRestart, got.next)
			}
		})
	}

	require.NotEqual(t, routeRejectRevise, routeRejectRestart)
	require.NotEqual(t, routeRejectRevise, routeRevise)
	require.NotEqual(t, routeRejectRevise, routeRestart)
	require.NotEqual(t, routeRejectRestart, routeRevise)
	require.NotEqual(t, routeRejectRestart, routeRestart)

	for _, tc := range []struct {
		name    string
		verdict Verdict
	}{
		{name: "score", verdict: Verdict("score")},
		{name: "empty", verdict: Verdict("")},
	} {
		t.Run(fmt.Sprintf("unknown verdict %s", tc.name), func(t *testing.T) {
			candidate := &Candidate{Content: "A"}
			oldVerification := &Verification{Verdict: Revise, Feedback: "old feedback"}
			usage := &Usage{}
			input := runState{
				candidate:     candidate,
				verification:  oldVerification,
				restartReason: "keep reason",
				explanation:   "keep explanation",
				status:        Approved,
				next:          routeRevise,
				usage:         usage,
			}

			got, err := input.acceptVerification(tc.verdict, "feedback")
			require.Error(t, err)
			require.Equal(t, routeRevise, got.next)
			require.Equal(t, Approved, got.status)
			require.Same(t, candidate, got.candidate)
			require.Same(t, oldVerification, got.verification)
			require.Equal(t, "keep reason", got.restartReason)
			require.Equal(t, "keep explanation", got.explanation)
			require.Same(t, usage, got.usage)
		})
	}
}

func TestRunState_ReviserRestartPreservesVerifierVerdict(t *testing.T) {
	newRevisedState := func(t *testing.T) (runState, *Candidate, *Verification) {
		t.Helper()
		candidate := &Candidate{Content: "A"}
		usage := &Usage{}
		initial := runState{
			problem:     "problem",
			contextText: "context",
			criteria:    "criteria",
			candidate:   candidate,
			next:        routeStartVerifier,
			usage:       usage,
		}
		revised, err := initial.acceptVerification(Revise, "feedback-marker")
		require.NoError(t, err)
		require.NotNil(t, revised.verification)
		require.Equal(t, Revise, revised.verification.Verdict)
		require.Equal(t, "feedback-marker", revised.verification.Feedback)
		return revised, candidate, revised.verification
	}

	t.Run("restart preserves candidate and verifier verdict", func(t *testing.T) {
		state, candidate, verification := newRevisedState(t)
		state.explanation = "stale explanation"
		state.status = Approved
		state.restartReason = "stale reason"

		restarted := state.acceptReviserRestart("reason-marker")

		require.Same(t, candidate, restarted.candidate)
		require.Same(t, verification, restarted.verification)
		require.Equal(t, Revise, restarted.verification.Verdict)
		require.Equal(t, "feedback-marker", restarted.verification.Feedback)
		require.Equal(t, "reason-marker", restarted.restartReason)
		require.NotEqual(t, "feedback-marker", restarted.restartReason)
		require.Empty(t, restarted.status)
		require.Empty(t, restarted.explanation)
		require.Equal(t, routeRestart, restarted.next)
		require.Same(t, state.usage, restarted.usage)
		require.Equal(t, "problem", restarted.problem)
		require.Equal(t, "context", restarted.contextText)
		require.Equal(t, "criteria", restarted.criteria)
	})

	t.Run("followed by generator proposal", func(t *testing.T) {
		state, candidate, verification := newRevisedState(t)
		restarted := state.acceptReviserRestart("reason-marker")
		require.Equal(t, "reason-marker", restarted.restartReason)

		proposed := restarted.acceptGeneratorProposal("B")

		require.NotNil(t, proposed.candidate)
		require.NotSame(t, candidate, proposed.candidate)
		require.Equal(t, "B", proposed.candidate.Content)
		require.Nil(t, proposed.verification)
		require.Empty(t, proposed.restartReason)
		require.Empty(t, proposed.explanation)
		require.Empty(t, proposed.status)
		require.Equal(t, routePropose, proposed.next)
		require.Same(t, candidate, state.candidate)
		require.Equal(t, "A", candidate.Content)
		require.Same(t, verification, state.verification)
		require.Equal(t, Revise, verification.Verdict)
		require.Equal(t, "feedback-marker", verification.Feedback)
	})

	t.Run("followed by generator unsolved", func(t *testing.T) {
		state, candidate, verification := newRevisedState(t)
		state.explanation = "stale explanation"
		state.status = Approved
		restarted := state.acceptReviserRestart("reason-marker")

		unsolved := restarted.acceptGeneratorUnsolved("new explanation")

		require.Same(t, candidate, unsolved.candidate)
		require.Same(t, verification, unsolved.verification)
		require.Equal(t, Revise, unsolved.verification.Verdict)
		require.Equal(t, "feedback-marker", unsolved.verification.Feedback)
		require.Equal(t, "new explanation", unsolved.explanation)
		require.NotContains(t, unsolved.explanation, "feedback-marker")
		require.Equal(t, Unsolved, unsolved.status)
		require.Empty(t, unsolved.restartReason)
		require.Equal(t, routeUnsolved, unsolved.next)
	})
}
