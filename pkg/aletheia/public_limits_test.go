package aletheia_test

import (
	"errors"
	"net/http"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/aletheia"
	"github.com/hornwind/tg-harness/pkg/graph"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

const (
	limitsCandidateA = "CANDIDATE-A"
	limitsFeedbackR  = "REVISE-FEEDBACK-R"
	limitsCandidateB = "CANDIDATE-B"
	limitsApproval   = "FINAL-APPROVAL"
)

func solveObserved(t *testing.T, solver *aletheia.Solver, req aletheia.Request, opts ...graph.RunOption) (aletheia.Result, *eventRecorder, error) {
	t.Helper()
	recorder := &eventRecorder{}
	options := append([]graph.RunOption{graph.WithObserver(recorder.observer(""))}, opts...)
	result, err := solver.Solve(t.Context(), req, options...)
	return result, recorder, err
}

func verifyObserved(t *testing.T, solver *aletheia.Solver, req aletheia.Request, opts ...graph.RunOption) (aletheia.Result, *eventRecorder, error) {
	t.Helper()
	recorder := &eventRecorder{}
	options := append([]graph.RunOption{graph.WithObserver(recorder.observer(""))}, opts...)
	result, err := solver.Verify(t.Context(), req, options...)
	return result, recorder, err
}

func assertNodeEventCounts(t *testing.T, recorder *eventRecorder, steps int) {
	t.Helper()
	assert.Equal(t, steps, recorder.countKind(graph.NodeStarted))
	assert.Equal(t, steps, recorder.countKind(graph.NodeFinished))
	for _, record := range recorder.snapshot() {
		assert.Equal(t, "aletheia", record.GraphName)
	}
}

func TestLimits_ProposalExhaustion(t *testing.T) {
	fixture := newRoleFixture(t,
		[]*scriptedResponse{roleResponse(t, "propose", limitsCandidateA, totalUsage(10))},
		nil,
		nil,
	)
	solver := fixture.solver(t)
	result, recorder, err := solveObserved(t, solver, aletheia.Request{Problem: "limits proposal"}, graph.WithMaxSteps(1))
	require.NoError(t, err)
	assert.Equal(t, aletheia.Exhausted, result.Status)
	assert.Equal(t, 1, result.Steps)
	require.NotNil(t, result.Candidate)
	assert.Equal(t, limitsCandidateA, result.Candidate.Content)
	assert.Nil(t, result.Verification)
	assert.NotEmpty(t, result.Explanation)
	assert.Contains(t, result.Explanation, "step limit")
	assert.NotContains(t, result.Explanation, limitsCandidateA)
	assert.Equal(t, lightweight.TokenUsage{TotalTokens: 10}, result.Usage.Generator)
	assertNodeEventCounts(t, recorder, 1)

	gen, ver, rev := fixture.requestCounts()
	assert.Equal(t, 1, gen)
	assert.Equal(t, 0, ver)
	assert.Equal(t, 0, rev)
	assert.Equal(t, uint64(1), fixture.pool.Stats().SubmittedTasks)
}

func TestLimits_ReviseExhaustion(t *testing.T) {
	fixture := newRoleFixture(t,
		[]*scriptedResponse{roleResponse(t, "propose", limitsCandidateA, totalUsage(10))},
		[]*scriptedResponse{roleResponse(t, "revise", limitsFeedbackR, totalUsage(20))},
		nil,
	)
	solver := fixture.solver(t)
	result, recorder, err := solveObserved(t, solver, aletheia.Request{Problem: "limits revise"}, graph.WithMaxSteps(2))
	require.NoError(t, err)
	assert.Equal(t, aletheia.Exhausted, result.Status)
	assert.Equal(t, 2, result.Steps)
	require.NotNil(t, result.Candidate)
	assert.Equal(t, limitsCandidateA, result.Candidate.Content)
	assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Revise, Feedback: limitsFeedbackR}, result.Verification)
	assert.NotEmpty(t, result.Explanation)
	assert.NotContains(t, result.Explanation, limitsFeedbackR)
	assertNodeEventCounts(t, recorder, 2)

	gen, ver, rev := fixture.requestCounts()
	assert.Equal(t, 1, gen)
	assert.Equal(t, 1, ver)
	assert.Equal(t, 0, rev)
	assert.Equal(t, uint64(2), fixture.pool.Stats().SubmittedTasks)
}

func TestLimits_LastStepApproval(t *testing.T) {
	fixture := newRoleFixture(t,
		[]*scriptedResponse{roleResponse(t, "propose", limitsCandidateA, totalUsage(10))},
		[]*scriptedResponse{roleResponse(t, "approve", limitsApproval, totalUsage(20))},
		nil,
	)
	solver := fixture.solver(t)
	result, recorder, err := solveObserved(t, solver, aletheia.Request{Problem: "limits approval"}, graph.WithMaxSteps(2))
	require.NoError(t, err)
	assert.Equal(t, aletheia.Approved, result.Status)
	assert.Equal(t, 2, result.Steps)
	require.NotNil(t, result.Candidate)
	assert.Equal(t, limitsCandidateA, result.Candidate.Content)
	assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: limitsApproval}, result.Verification)
	assert.Empty(t, result.Explanation)
	assertNodeEventCounts(t, recorder, 2)

	gen, ver, rev := fixture.requestCounts()
	assert.Equal(t, 1, gen)
	assert.Equal(t, 1, ver)
	assert.Equal(t, 0, rev)
	assert.Equal(t, uint64(2), fixture.pool.Stats().SubmittedTasks)
}

func TestLimits_ProposalReplacementExhaustion(t *testing.T) {
	variants := []struct {
		name    string
		content string
	}{
		{"different text", limitsCandidateB},
		{"identical text", limitsCandidateA},
	}
	for _, variant := range variants {
		t.Run(variant.name, func(t *testing.T) {
			fixture := newRoleFixture(t,
				[]*scriptedResponse{roleResponse(t, "propose", limitsCandidateA, totalUsage(10))},
				[]*scriptedResponse{roleResponse(t, "revise", limitsFeedbackR, totalUsage(20))},
				[]*scriptedResponse{roleResponse(t, "propose", variant.content, totalUsage(30))},
			)
			solver := fixture.solver(t)
			result, recorder, err := solveObserved(t, solver, aletheia.Request{Problem: "limits replacement"}, graph.WithMaxSteps(3))
			require.NoError(t, err)
			assert.Equal(t, aletheia.Exhausted, result.Status)
			assert.Equal(t, 3, result.Steps)
			require.NotNil(t, result.Candidate)
			assert.Equal(t, variant.content, result.Candidate.Content)
			assert.Nil(t, result.Verification, "replacement must invalidate prior verification")
			assert.NotEmpty(t, result.Explanation)
			assert.NotContains(t, result.Explanation, limitsFeedbackR)
			assertNodeEventCounts(t, recorder, 3)

			gen, ver, rev := fixture.requestCounts()
			assert.Equal(t, 1, gen)
			assert.Equal(t, 1, ver)
			assert.Equal(t, 1, rev)
			assert.Equal(t, uint64(3), fixture.pool.Stats().SubmittedTasks)
		})
	}
}

func TestLimits_FullApproval(t *testing.T) {
	fixture := newRoleFixture(t,
		[]*scriptedResponse{roleResponse(t, "propose", limitsCandidateA, totalUsage(10))},
		[]*scriptedResponse{
			roleResponse(t, "revise", limitsFeedbackR, totalUsage(20)),
			roleResponse(t, "approve", limitsApproval, totalUsage(30)),
		},
		[]*scriptedResponse{roleResponse(t, "propose", limitsCandidateB, totalUsage(40))},
	)
	solver := fixture.solver(t)
	result, recorder, err := solveObserved(t, solver, aletheia.Request{Problem: "limits full"}, graph.WithMaxSteps(4))
	require.NoError(t, err)
	assert.Equal(t, aletheia.Approved, result.Status)
	assert.Equal(t, 4, result.Steps)
	require.NotNil(t, result.Candidate)
	assert.Equal(t, limitsCandidateB, result.Candidate.Content)
	assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: limitsApproval}, result.Verification)
	assert.Empty(t, result.Explanation)
	assertNodeEventCounts(t, recorder, 4)

	gen, ver, rev := fixture.requestCounts()
	assert.Equal(t, 1, gen)
	assert.Equal(t, 2, ver)
	assert.Equal(t, 1, rev)
	assert.Equal(t, uint64(4), fixture.pool.Stats().SubmittedTasks)
	verReqs := fixture.verifier.requests()
	require.Len(t, verReqs, 2)
	secondHuman := verReqs[1].Messages[len(verReqs[1].Messages)-1].Content
	assert.Contains(t, secondHuman, limitsCandidateB)
	assert.NotContains(t, secondHuman, limitsCandidateA)
}

func TestLimits_VerifyOnlyAlwaysOneStep(t *testing.T) {
	cases := []struct {
		decision string
		feedback string
		status   aletheia.Status
		verdict  aletheia.Verdict
	}{
		{"approve", "VERIFY-OK", aletheia.Approved, aletheia.Approve},
		{"revise", "VERIFY-REVISE", aletheia.Rejected, aletheia.Revise},
		{"restart", "VERIFY-RESTART", aletheia.Rejected, aletheia.Restart},
		{"inconclusive", "VERIFY-INCONCLUSIVE", aletheia.Inconclusive, aletheia.InconclusiveVerdict},
	}
	for _, tc := range cases {
		t.Run(tc.decision, func(t *testing.T) {
			fixture := newRoleFixture(t,
				nil,
				[]*scriptedResponse{roleResponse(t, tc.decision, tc.feedback, totalUsage(10))},
				nil,
			)
			solver := fixture.solver(t)
			result, recorder, err := verifyObserved(t, solver, aletheia.Request{
				Problem:   "limits verify",
				Candidate: &aletheia.Candidate{Content: limitsCandidateA},
			}, graph.WithMaxSteps(10))
			require.NoError(t, err)
			assert.Equal(t, tc.status, result.Status)
			assert.Equal(t, 1, result.Steps)
			assert.Equal(t, limitsCandidateA, result.Candidate.Content)
			assert.Equal(t, &aletheia.Verification{Verdict: tc.verdict, Feedback: tc.feedback}, result.Verification)
			assert.Empty(t, result.Explanation)
			assertNodeEventCounts(t, recorder, 1)

			gen, ver, rev := fixture.requestCounts()
			assert.Equal(t, 0, gen)
			assert.Equal(t, 1, ver)
			assert.Equal(t, 0, rev)
			assert.Equal(t, uint64(1), fixture.pool.Stats().SubmittedTasks)
		})
	}
}

func TestLimits_TechnicalFailureNoStaleVerdict(t *testing.T) {
	fixture := newRoleFixture(t,
		[]*scriptedResponse{roleResponse(t, "propose", limitsCandidateA, totalUsage(10))},
		[]*scriptedResponse{
			roleResponse(t, "revise", limitsFeedbackR, totalUsage(20)),
			errorResponse(http.StatusInternalServerError),
		},
		[]*scriptedResponse{roleResponse(t, "propose", limitsCandidateA, totalUsage(30))},
	)
	solver := fixture.solver(t)
	result, recorder, err := solveObserved(t, solver, aletheia.Request{Problem: "limits technical"}, graph.WithMaxSteps(4))
	require.Error(t, err)
	assert.Empty(t, result.Status)
	assert.Equal(t, 4, result.Steps)
	require.NotNil(t, result.Candidate)
	assert.Equal(t, limitsCandidateA, result.Candidate.Content)
	assert.Nil(t, result.Verification, "no stale verification may survive a failed replacement")
	assert.Empty(t, result.Explanation)
	assertNodeEventCounts(t, recorder, 4)

	gen, ver, rev := fixture.requestCounts()
	assert.Equal(t, 1, gen)
	assert.Equal(t, 2, ver)
	assert.Equal(t, 1, rev)
	assert.Equal(t, uint64(4), fixture.pool.Stats().SubmittedTasks)

	providerErr, ok := errors.AsType[*openai.APIStatusError](err)
	require.True(t, ok, "expected provider error, got %T: %v", err, err)
	assert.Equal(t, http.StatusInternalServerError, providerErr.StatusCode)
	execErr, ok := errors.AsType[*graph.ExecutionError](err)
	require.True(t, ok)
	assert.Equal(t, graph.PhaseNode, execErr.Phase)
	assert.Equal(t, graph.NodeID("verifier"), execErr.Node)
	assert.Equal(t, 4, execErr.Step)
}

func TestLimits_RestartExhaustionReason(t *testing.T) {
	const restartReason = "RESTART-REASON-FOR-EXHAUSTION"
	fixture := newRoleFixture(t,
		[]*scriptedResponse{roleResponse(t, "propose", limitsCandidateA, totalUsage(10))},
		[]*scriptedResponse{roleResponse(t, "restart", restartReason, totalUsage(20))},
		nil,
	)
	solver := fixture.solver(t)
	result, recorder, err := solveObserved(t, solver, aletheia.Request{Problem: "limits restart"}, graph.WithMaxSteps(2))
	require.NoError(t, err)
	assert.Equal(t, aletheia.Exhausted, result.Status)
	assert.Equal(t, 2, result.Steps)
	require.NotNil(t, result.Candidate)
	assert.Equal(t, limitsCandidateA, result.Candidate.Content)
	assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Restart, Feedback: restartReason}, result.Verification)
	assert.Equal(t, restartReason, result.Explanation)
	assertNodeEventCounts(t, recorder, 2)

	gen, ver, rev := fixture.requestCounts()
	assert.Equal(t, 1, gen)
	assert.Equal(t, 1, ver)
	assert.Equal(t, 0, rev)
	assert.Equal(t, uint64(2), fixture.pool.Stats().SubmittedTasks)
}

func TestLimits_ReviserRestartExhaustionReason(t *testing.T) {
	const reviserReason = "REVISER-RESTART-REASON-FOR-EXHAUSTION"
	fixture := newRoleFixture(t,
		[]*scriptedResponse{roleResponse(t, "propose", limitsCandidateA, totalUsage(10))},
		[]*scriptedResponse{roleResponse(t, "revise", limitsFeedbackR, totalUsage(20))},
		[]*scriptedResponse{roleResponse(t, "restart", reviserReason, totalUsage(30))},
	)
	solver := fixture.solver(t)
	result, recorder, err := solveObserved(t, solver, aletheia.Request{Problem: "limits reviser restart"}, graph.WithMaxSteps(3))
	require.NoError(t, err)
	assert.Equal(t, aletheia.Exhausted, result.Status)
	assert.Equal(t, 3, result.Steps)
	require.NotNil(t, result.Candidate)
	assert.Equal(t, limitsCandidateA, result.Candidate.Content)
	assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Revise, Feedback: limitsFeedbackR}, result.Verification)
	assert.Equal(t, reviserReason, result.Explanation)
	assertNodeEventCounts(t, recorder, 3)

	gen, ver, rev := fixture.requestCounts()
	assert.Equal(t, 1, gen)
	assert.Equal(t, 1, ver)
	assert.Equal(t, 1, rev)
	assert.Equal(t, uint64(3), fixture.pool.Stats().SubmittedTasks)
}

func TestLimits_UnlimitedOverridesDefault(t *testing.T) {
	fixture := newRoleFixture(t,
		[]*scriptedResponse{roleResponse(t, "propose", limitsCandidateA, totalUsage(10))},
		[]*scriptedResponse{
			roleResponse(t, "revise", limitsFeedbackR, totalUsage(20)),
			roleResponse(t, "approve", limitsApproval, totalUsage(30)),
		},
		[]*scriptedResponse{roleResponse(t, "propose", limitsCandidateB, totalUsage(40))},
	)
	solver := fixture.solver(t, aletheia.WithGraphOptions(graph.WithDefaultMaxSteps(1)))
	result, recorder, err := solveObserved(t, solver, aletheia.Request{Problem: "limits unlimited"}, graph.WithUnlimitedSteps())
	require.NoError(t, err)
	assert.Equal(t, aletheia.Approved, result.Status)
	assert.Equal(t, 4, result.Steps)
	require.NotNil(t, result.Candidate)
	assert.Equal(t, limitsCandidateB, result.Candidate.Content)
	assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: limitsApproval}, result.Verification)
	assertNodeEventCounts(t, recorder, 4)

	gen, ver, rev := fixture.requestCounts()
	assert.Equal(t, 1, gen)
	assert.Equal(t, 2, ver)
	assert.Equal(t, 1, rev)
	assert.Equal(t, uint64(4), fixture.pool.Stats().SubmittedTasks)
}

func TestLimits_OutsideEnd(t *testing.T) {
	cases := []struct {
		decision string
		status   aletheia.Status
		verdict  aletheia.Verdict
	}{
		{"approve", aletheia.Approved, aletheia.Approve},
		{"revise", aletheia.Rejected, aletheia.Revise},
	}
	for _, tc := range cases {
		t.Run(tc.decision, func(t *testing.T) {
			fixture := newRoleFixture(t,
				nil,
				[]*scriptedResponse{roleResponse(t, tc.decision, "OUTSIDE-END-FEEDBACK", totalUsage(10))},
				nil,
			)
			solver := fixture.solver(t)
			result, recorder, err := verifyObserved(t, solver, aletheia.Request{
				Problem:   "limits end",
				Candidate: &aletheia.Candidate{Content: limitsCandidateA},
			}, graph.WithMaxSteps(1))
			require.NoError(t, err)
			assert.Equal(t, tc.status, result.Status)
			assert.Equal(t, 1, result.Steps)
			assert.Equal(t, &aletheia.Verification{Verdict: tc.verdict, Feedback: "OUTSIDE-END-FEEDBACK"}, result.Verification)
			assertNodeEventCounts(t, recorder, 1)

			gen, ver, rev := fixture.requestCounts()
			assert.Equal(t, 0, gen)
			assert.Equal(t, 1, ver)
			assert.Equal(t, 0, rev)
		})
	}
}
