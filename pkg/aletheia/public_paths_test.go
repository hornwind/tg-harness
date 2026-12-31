package aletheia_test

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/aletheia"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/graph"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

func TestSolve_FromScratchApproveAndUnsolved(t *testing.T) {
	t.Run("approve", func(t *testing.T) {
		fixture := newRoleFixture(t,
			[]*scriptedResponse{roleResponse(t, "propose", "CANDIDATE-ALPHA", usageMap(10, 5, 15))},
			[]*scriptedResponse{roleResponse(t, "approve", "FEEDBACK-OK", usageMap(20, 6, 26))},
			nil,
		)
		solver := fixture.solver(t, aletheia.WithInstructions(harnessSystemInstructions))
		recorder := &eventRecorder{}

		result, err := solver.Solve(t.Context(), aletheia.Request{
			Problem:  fmt.Sprintf("%s solve", harnessProblemMarker),
			Context:  fmt.Sprintf("%s context", harnessContextMarker),
			Criteria: fmt.Sprintf("%s criteria", harnessCriteriaMarker),
		}, graph.WithObserver(recorder.observer("")))
		require.NoError(t, err)
		assert.Equal(t, aletheia.Approved, result.Status)
		assert.Equal(t, 2, result.Steps)
		require.NotNil(t, result.Candidate)
		assert.Equal(t, "CANDIDATE-ALPHA", result.Candidate.Content)
		assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: "FEEDBACK-OK"}, result.Verification)
		assert.Empty(t, result.Explanation)
		assert.Nil(t, result.ObserverErrors)
		assert.Equal(t, lightweight.TokenUsage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15}, result.Usage.Generator)
		assert.Equal(t, lightweight.TokenUsage{PromptTokens: 20, CompletionTokens: 6, TotalTokens: 26}, result.Usage.Verifier)
		assert.Zero(t, result.Usage.Reviser)
		assert.Zero(t, result.Usage.Compaction)

		gen, ver, rev := fixture.requestCounts()
		assert.Equal(t, 1, gen)
		assert.Equal(t, 1, ver)
		assert.Equal(t, 0, rev)
		assert.Equal(t, 2, recorder.countKind(graph.NodeStarted))
		assert.Equal(t, []string{"generator", "verifier"}, recorder.nodeEvents())
		for _, record := range recorder.snapshot() {
			assert.Equal(t, "aletheia", record.GraphName)
		}
		assert.NoError(t, recorder.lastEvent().Err)

		genReq := fixture.generator.requests()[0]
		require.Len(t, genReq.Messages, 2)
		assert.Contains(t, genReq.Messages[0].Content, "You are the generator")
		assert.Contains(t, genReq.Messages[0].Content, harnessSystemInstructions)
		assert.Contains(t, genReq.Messages[0].Content, "Response contract")
		assert.Contains(t, genReq.Messages[1].Content, harnessProblemMarker)
		assert.Contains(t, genReq.Messages[1].Content, harnessContextMarker)
		assert.Contains(t, genReq.Messages[1].Content, harnessCriteriaMarker)
		assertKeys(t, humanJSON(t, genReq), "problem", "context", "criteria")

		verReq := fixture.verifier.requests()[0]
		require.Len(t, verReq.Messages, 2)
		assert.Contains(t, verReq.Messages[0].Content, "You are the verifier")
		assert.Contains(t, verReq.Messages[1].Content, harnessProblemMarker)
		assert.Contains(t, verReq.Messages[1].Content, harnessContextMarker)
		assert.Contains(t, verReq.Messages[1].Content, harnessCriteriaMarker)
		assert.Contains(t, verReq.Messages[1].Content, "CANDIDATE-ALPHA")
		assertKeys(t, humanJSON(t, verReq), "problem", "context", "criteria", "candidate")
	})

	t.Run("unsolved", func(t *testing.T) {
		fixture := newRoleFixture(t,
			[]*scriptedResponse{roleResponse(t, "unsolved", "CANNOT-SOLVE-REASON", usageMap(11, 3, 14))},
			nil,
			nil,
		)
		solver := fixture.solver(t)
		recorder := &eventRecorder{}

		result, err := solver.Solve(t.Context(), aletheia.Request{
			Problem:  fmt.Sprintf("%s unsolved", harnessProblemMarker),
			Context:  harnessContextMarker,
			Criteria: harnessCriteriaMarker,
		}, graph.WithObserver(recorder.observer("")))
		require.NoError(t, err)
		assert.Equal(t, aletheia.Unsolved, result.Status)
		assert.Equal(t, 1, result.Steps)
		assert.Nil(t, result.Candidate)
		assert.Nil(t, result.Verification)
		assert.Equal(t, "CANNOT-SOLVE-REASON", result.Explanation)
		assert.Equal(t, lightweight.TokenUsage{PromptTokens: 11, CompletionTokens: 3, TotalTokens: 14}, result.Usage.Generator)

		gen, ver, rev := fixture.requestCounts()
		assert.Equal(t, 1, gen)
		assert.Equal(t, 0, ver)
		assert.Equal(t, 0, rev)
		assert.Equal(t, 1, recorder.countKind(graph.NodeStarted))
		assert.Equal(t, []string{"generator"}, recorder.nodeEvents())
	})
}

func TestSolve_WithInputCandidate(t *testing.T) {
	t.Run("revise path", func(t *testing.T) {
		fixture := newRoleFixture(t,
			nil,
			[]*scriptedResponse{
				roleResponse(t, "revise", "FIX-X", usageMap(10, 2, 12)),
				roleResponse(t, "approve", "B-OK", usageMap(20, 3, 23)),
			},
			[]*scriptedResponse{roleResponse(t, "propose", "CANDIDATE-B", usageMap(15, 4, 19))},
		)
		solver := fixture.solver(t)
		caller := &aletheia.Candidate{Content: "CANDIDATE-A"}
		result, err := solver.Solve(t.Context(), aletheia.Request{
			Problem:   harnessProblemMarker,
			Context:   harnessContextMarker,
			Criteria:  harnessCriteriaMarker,
			Candidate: caller,
		})
		require.NoError(t, err)
		assert.Equal(t, aletheia.Approved, result.Status)
		assert.Equal(t, 3, result.Steps)
		require.NotNil(t, result.Candidate)
		assert.Equal(t, "CANDIDATE-B", result.Candidate.Content)
		assert.NotSame(t, caller, result.Candidate)
		assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: "B-OK"}, result.Verification)
		assert.Empty(t, result.Explanation)
		assert.Equal(t, "CANDIDATE-A", caller.Content, "caller candidate must not be mutated")

		gen, ver, rev := fixture.requestCounts()
		assert.Equal(t, 0, gen)
		assert.Equal(t, 2, ver)
		assert.Equal(t, 1, rev)

		verReqs := fixture.verifier.requests()
		firstVer := verReqs[0]
		assert.Contains(t, firstVer.Messages[0].Content, "You are the verifier")
		assert.Contains(t, firstVer.Messages[1].Content, "CANDIDATE-A")
		assert.NotContains(t, firstVer.Messages[1].Content, "CANDIDATE-B")
		assertKeys(t, humanJSON(t, firstVer), "problem", "context", "criteria", "candidate")

		revReq := fixture.reviser.requests()[0]
		assert.Contains(t, revReq.Messages[0].Content, "You are the reviser")
		revHuman := revReq.Messages[len(revReq.Messages)-1].Content
		assert.Contains(t, revHuman, "CANDIDATE-A")
		assert.Contains(t, revHuman, "FIX-X")
		assertKeys(t, humanJSON(t, revReq), "problem", "context", "criteria", "candidate", "feedback")

		secondVer := verReqs[1]
		secondHuman := secondVer.Messages[len(secondVer.Messages)-1].Content
		assert.Contains(t, secondHuman, "CANDIDATE-B")
		assert.NotContains(t, secondHuman, "CANDIDATE-A")
		assert.NotContains(t, secondHuman, "FIX-X")
		assert.Equal(t, "CANDIDATE-B", humanJSON(t, secondVer)["candidate"])
	})

	t.Run("restart path", func(t *testing.T) {
		fixture := newRoleFixture(t,
			[]*scriptedResponse{roleResponse(t, "propose", "CANDIDATE-B", usageMap(15, 4, 19))},
			[]*scriptedResponse{
				roleResponse(t, "restart", "TRY-OTHER", usageMap(10, 2, 12)),
				roleResponse(t, "approve", "B-OK", usageMap(20, 3, 23)),
			},
			nil,
		)
		solver := fixture.solver(t)
		caller := &aletheia.Candidate{Content: "CANDIDATE-A"}
		result, err := solver.Solve(t.Context(), aletheia.Request{
			Problem:   harnessProblemMarker,
			Candidate: caller,
		})
		require.NoError(t, err)
		assert.Equal(t, aletheia.Approved, result.Status)
		assert.Equal(t, 3, result.Steps)
		require.NotNil(t, result.Candidate)
		assert.Equal(t, "CANDIDATE-B", result.Candidate.Content)
		assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: "B-OK"}, result.Verification)

		gen, ver, rev := fixture.requestCounts()
		assert.Equal(t, 1, gen)
		assert.Equal(t, 2, ver)
		assert.Equal(t, 0, rev)

		genReq := fixture.generator.requests()[0]
		genHuman := genReq.Messages[len(genReq.Messages)-1].Content
		assert.Contains(t, genHuman, harnessProblemMarker)
		assert.Contains(t, genHuman, "TRY-OTHER")
		assert.NotContains(t, genHuman, "CANDIDATE-A")
		assert.Equal(t, "TRY-OTHER", humanJSON(t, genReq)["restart_reason"])
		assertKeys(t, humanJSON(t, genReq), "problem", "restart_reason")

		secondVer := fixture.verifier.requests()[1]
		secondHuman := secondVer.Messages[len(secondVer.Messages)-1].Content
		assert.Contains(t, secondHuman, "CANDIDATE-B")
		assert.NotContains(t, secondHuman, "CANDIDATE-A")
		assert.NotContains(t, secondHuman, "TRY-OTHER")
	})
}

func TestVerify_FourVerdicts(t *testing.T) {
	cases := []struct {
		decision string
		feedback string
		status   aletheia.Status
		verdict  aletheia.Verdict
	}{
		{"approve", "APPROVE-FEEDBACK", aletheia.Approved, aletheia.Approve},
		{"revise", "REVISE-FEEDBACK", aletheia.Rejected, aletheia.Revise},
		{"restart", "RESTART-FEEDBACK", aletheia.Rejected, aletheia.Restart},
		{"inconclusive", "INCONCLUSIVE-FEEDBACK", aletheia.Inconclusive, aletheia.InconclusiveVerdict},
	}
	for _, tc := range cases {
		t.Run(tc.decision, func(t *testing.T) {
			fixture := newRoleFixture(t,
				nil,
				[]*scriptedResponse{roleResponse(t, tc.decision, tc.feedback, usageMap(10, 4, 14))},
				nil,
			)
			solver := fixture.solver(t)
			caller := &aletheia.Candidate{Content: "ENTRY-CANDIDATE"}
			result, err := solver.Verify(t.Context(), aletheia.Request{
				Problem:   harnessProblemMarker,
				Context:   harnessContextMarker,
				Criteria:  harnessCriteriaMarker,
				Candidate: caller,
			})
			require.NoError(t, err)
			assert.Equal(t, tc.status, result.Status)
			assert.Equal(t, 1, result.Steps)
			require.NotNil(t, result.Candidate)
			assert.Equal(t, "ENTRY-CANDIDATE", result.Candidate.Content)
			assert.NotSame(t, caller, result.Candidate)
			assert.Equal(t, &aletheia.Verification{Verdict: tc.verdict, Feedback: tc.feedback}, result.Verification)
			assert.Empty(t, result.Explanation)

			gen, ver, rev := fixture.requestCounts()
			assert.Equal(t, 0, gen)
			assert.Equal(t, 1, ver)
			assert.Equal(t, 0, rev)
			verReq := fixture.verifier.requests()[0]
			require.Len(t, verReq.Messages, 2)
			assert.Contains(t, verReq.Messages[0].Content, "You are the verifier")
			assert.Contains(t, verReq.Messages[1].Content, "ENTRY-CANDIDATE")
			assertKeys(t, humanJSON(t, verReq), "problem", "context", "criteria", "candidate")

			caller.Content = "LATER-CALLER-MUTATION"
			assert.Equal(t, "ENTRY-CANDIDATE", result.Candidate.Content)
		})
	}
}

func TestRestartIsolation_WireTranscriptMarkers(t *testing.T) {
	t.Run("reviser restart transcript excludes prior material", func(t *testing.T) {
		const (
			oldDraft        = "OLD-DRAFT-A-MARKER"
			verFeedback     = "VERIFIER-FEEDBACK-ONE-MARKER"
			verReasoning    = "VERIFIER-PRIVATE-REASONING-MARKER"
			revReason       = "REVISER-RESTART-REASON-TWO-MARKER"
			revReasoning    = "REVISER-PRIVATE-REASONING-MARKER"
			revToolArg      = "REVISER-TOOL-ARG-MARKER"
			revToolOutput   = "REVISER-TOOL-OUTPUT-MARKER"
			revCatalog      = "REVISER-TOOL-CATALOG-MARKER"
			newDraft        = "FRESH-DRAFT-B-MARKER"
			genReasoning    = "GENERATOR-PRIVATE-REASONING-MARKER"
			approval        = "FINAL-APPROVAL-MARKER"
			reviserToolName = "call_tool"
		)
		executor := &scriptedExecutor{process: func(context.Context, llms.ToolCall) (any, error) {
			return []byte(revToolOutput), nil
		}}
		reviserCatalog := revCatalog
		fixture := newRoleFixture(t,
			[]*scriptedResponse{{
				content:   roleContent(t, "propose", newDraft),
				reasoning: genReasoning,
				usage:     totalUsage(12),
			}},
			[]*scriptedResponse{
				{
					content:   roleContent(t, "revise", verFeedback),
					reasoning: verReasoning,
					usage:     totalUsage(10),
				},
				roleResponse(t, "approve", approval, totalUsage(20)),
			},
			[]*scriptedResponse{
				toolResponse(totalUsage(14), harnessCall("call-rev-1", reviserToolName, fmt.Sprintf(`{"secret":"%s"}`, revToolArg))),
				{
					content:   roleContent(t, "restart", revReason),
					reasoning: revReasoning,
					usage:     totalUsage(15),
				},
			},
		)
		solver := fixture.solver(t,
			aletheia.WithInstructions(harnessSystemInstructions),
			aletheia.WithReviserTools(aletheia.Toolset{
				Tools:    testTools(reviserToolName),
				Executor: executor,
				Catalog:  reviserCatalog,
			}),
		)
		recorder := &eventRecorder{}
		result, err := solver.Solve(t.Context(), aletheia.Request{
			Problem:   fmt.Sprintf("%s isolation", harnessProblemMarker),
			Context:   harnessContextMarker,
			Criteria:  harnessCriteriaMarker,
			Candidate: &aletheia.Candidate{Content: oldDraft},
		}, graph.WithObserver(recorder.observer("")))
		require.NoError(t, err)
		assert.Equal(t, aletheia.Approved, result.Status)
		assert.Equal(t, 4, result.Steps)
		require.NotNil(t, result.Candidate)
		assert.Equal(t, newDraft, result.Candidate.Content)
		assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: approval}, result.Verification)
		assert.Empty(t, result.Explanation)
		assert.Equal(t, 4, recorder.countKind(graph.NodeStarted))
		assert.Equal(t, []string{"verifier", "reviser", "generator", "verifier"}, recorder.nodeEvents())

		gen, ver, rev := fixture.requestCounts()
		assert.Equal(t, 1, gen)
		assert.Equal(t, 2, ver)
		assert.Equal(t, 2, rev)
		assert.Equal(t, 1, executor.count())
		assert.Equal(t, []string{"call-rev-1"}, executor.callIDs())
		require.Len(t, executor.callsCopy(), 1)
		require.NotNil(t, executor.callsCopy()[0].FunctionCall)
		assert.Contains(t, executor.callsCopy()[0].FunctionCall.Arguments, revToolArg)

		excludedEverywhere := []string{
			oldDraft, verFeedback, verReasoning, revReason, revReasoning,
			revToolArg, revToolOutput, revCatalog, newDraft, genReasoning, approval, reviserToolName,
		}

		verReqs := fixture.verifier.requests()
		require.Len(t, verReqs, 2)
		firstVer := verReqs[0]
		firstVerHuman := firstVer.Messages[len(firstVer.Messages)-1].Content
		assert.Contains(t, firstVerHuman, harnessProblemMarker)
		assert.Contains(t, firstVerHuman, harnessContextMarker)
		assert.Contains(t, firstVerHuman, harnessCriteriaMarker)
		assert.Contains(t, firstVerHuman, oldDraft)
		assertKeys(t, humanJSON(t, firstVer), "problem", "context", "criteria", "candidate")
		assertNoToolRequest(t, firstVer, "verifier request")
		assertNoSensitiveMarkers(t, firstVer.allContent(), verFeedback, verReasoning, revReason, revReasoning, revToolArg, revToolOutput, revCatalog, newDraft, genReasoning, approval)

		revReqs := fixture.reviser.requests()
		require.Len(t, revReqs, 2)
		revWorking := revReqs[0]
		revHuman := revWorking.Messages[len(revWorking.Messages)-1].Content
		assert.Contains(t, revHuman, harnessProblemMarker)
		assert.Contains(t, revHuman, oldDraft)
		assert.Contains(t, revHuman, verFeedback)
		assertKeys(t, humanJSON(t, revWorking), "problem", "context", "criteria", "candidate", "feedback")
		assert.Equal(t, []string{reviserToolName}, revWorking.toolNames())
		require.GreaterOrEqual(t, len(revWorking.systemTexts()), 2)
		assert.Contains(t, strings.Join(revWorking.systemTexts(), "\n"), revCatalog)
		assertNoSensitiveMarkers(t, revWorking.allContent(), revReason, revReasoning, revToolArg, revToolOutput, newDraft, genReasoning, approval)
		assert.NotContains(t, strings.Join(revWorking.systemTexts(), "\n"), harnessProblemMarker)

		revContinuation := revReqs[1]
		assert.Contains(t, revContinuation.allContent(), revToolOutput)
		assert.Contains(t, revContinuation.allContent(), revToolArg)
		assert.Equal(t, []string{reviserToolName}, revContinuation.toolNames())

		genReq := fixture.generator.requests()[0]
		genHuman := genReq.Messages[len(genReq.Messages)-1].Content
		assert.Contains(t, genHuman, harnessProblemMarker)
		assert.Contains(t, genHuman, harnessContextMarker)
		assert.Contains(t, genHuman, harnessCriteriaMarker)
		assert.Contains(t, genHuman, revReason)
		assertKeys(t, humanJSON(t, genReq), "problem", "context", "criteria", "restart_reason")
		assertNoToolRequest(t, genReq, "restarted generator request")
		assertNoSensitiveMarkers(t, genReq.allContent(), oldDraft, verFeedback, verReasoning, revReasoning, revToolArg, revToolOutput, revCatalog, newDraft, genReasoning, approval, reviserToolName)

		secondVer := verReqs[1]
		secondHuman := secondVer.Messages[len(secondVer.Messages)-1].Content
		assert.Contains(t, secondHuman, harnessProblemMarker)
		assert.Contains(t, secondHuman, harnessContextMarker)
		assert.Contains(t, secondHuman, harnessCriteriaMarker)
		assert.Contains(t, secondHuman, newDraft)
		assertKeys(t, humanJSON(t, secondVer), "problem", "context", "criteria", "candidate")
		assertNoSensitiveMarkers(t, secondVer.allContent(), oldDraft, verFeedback, verReasoning, revReason, revReasoning, revToolArg, revToolOutput, revCatalog, genReasoning, approval, reviserToolName)

		assertNoSensitiveMarkers(t, recorder.eventText(), excludedEverywhere...)
	})

	t.Run("unsolved after restart retains candidate and verification", func(t *testing.T) {
		const (
			oldCandidate  = "RETAINED-CANDIDATE-MARKER"
			restartReason = "RESTART-REASON-UNSOLVED-MARKER"
			explanation   = "UNSOLVED-EXPLANATION-MARKER"
		)
		fixture := newRoleFixture(t,
			[]*scriptedResponse{roleResponse(t, "unsolved", explanation, totalUsage(9))},
			[]*scriptedResponse{roleResponse(t, "restart", restartReason, totalUsage(8))},
			nil,
		)
		solver := fixture.solver(t)
		result, err := solver.Solve(t.Context(), aletheia.Request{
			Problem:   harnessProblemMarker,
			Candidate: &aletheia.Candidate{Content: oldCandidate},
		})
		require.NoError(t, err)
		assert.Equal(t, aletheia.Unsolved, result.Status)
		assert.Equal(t, 2, result.Steps)
		require.NotNil(t, result.Candidate)
		assert.Equal(t, oldCandidate, result.Candidate.Content)
		assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Restart, Feedback: restartReason}, result.Verification)
		assert.Equal(t, explanation, result.Explanation)
		assert.NotEqual(t, restartReason, result.Explanation)

		gen, ver, rev := fixture.requestCounts()
		assert.Equal(t, 1, gen)
		assert.Equal(t, 1, ver)
		assert.Equal(t, 0, rev)
		genReq := fixture.generator.requests()[0]
		assert.Equal(t, restartReason, humanJSON(t, genReq)["restart_reason"])
		assertKeys(t, humanJSON(t, genReq), "problem", "restart_reason")
		assert.NotContains(t, genReq.allContent(), oldCandidate)
	})
}

func TestWireModes_PerRoleVariationAndProviderRejection(t *testing.T) {
	t.Run("per role formats and settings", func(t *testing.T) {
		registry := &core.BackendRegistry{}
		generator := newScriptedServer(t,
			rawResponse(roleContent(t, "propose", "   "), totalUsage(10)),
			roleResponse(t, "propose", "WIRE-CANDIDATE", totalUsage(11)),
		)
		verifier := newScriptedServer(t,
			roleResponse(t, "approve", "WIRE-FEEDBACK", totalUsage(20)),
		)
		reviser := newScriptedServer(t)
		genBackend := generator.backend(t, registry, "wire-generator", "generator-model", func(cfg *config.ModelConfig) {
			cfg.JSONSchemaResponseFormat = true
			cfg.Temperature = 0.1
			cfg.TopP = 0.8
			cfg.FrequencyPenalty = 0.05
			cfg.PresencePenalty = 0.15
		})
		verBackend := verifier.backend(t, registry, "wire-verifier", "verifier-model", func(cfg *config.ModelConfig) {
			cfg.JSONSchemaResponseFormat = false
			cfg.Temperature = 0.6
			cfg.TopP = 0.7
			cfg.FrequencyPenalty = 0.25
			cfg.PresencePenalty = 0.35
		})
		revBackend := reviser.backend(t, registry, "wire-reviser", "reviser-model", nil)
		pool := newTestPool(t, 1)
		compaction := validCompactionConfig(t)
		solver := newTestSolver(t, aletheia.Dependencies{
			Backend:    genBackend,
			Registry:   registry,
			Pool:       pool,
			Compaction: compaction,
		},
			aletheia.WithInstructions(harnessSystemInstructions),
			aletheia.WithVerifierBackend(verBackend),
			aletheia.WithReviserBackend(revBackend),
			aletheia.WithGeneratorTools(aletheia.Toolset{Tools: testTools("alpha"), Executor: &scriptedExecutor{}}),
			aletheia.WithVerifierTools(aletheia.Toolset{Tools: testTools("beta"), Executor: &scriptedExecutor{}}),
		)

		result, err := solver.Solve(t.Context(), aletheia.Request{Problem: harnessProblemMarker})
		require.NoError(t, err)
		assert.Equal(t, aletheia.Approved, result.Status)
		assert.Equal(t, 2, result.Steps)
		assert.Equal(t, "WIRE-CANDIDATE", result.Candidate.Content)
		assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: "WIRE-FEEDBACK"}, result.Verification)
		assert.Equal(t, 2, generator.count())
		assert.Equal(t, 1, verifier.count())
		assert.Equal(t, 0, reviser.count())

		genReqs := generator.requests()
		working := genReqs[0]
		assert.Equal(t, "generator-model", working.Model)
		assert.Equal(t, []string{"alpha"}, working.toolNames())
		require.NotNil(t, working.Temperature)
		assert.InDelta(t, 0.1, *working.Temperature, 1e-6)
		require.NotNil(t, working.FrequencyPenalty)
		assert.InDelta(t, 0.05, *working.FrequencyPenalty, 1e-6)
		require.NotNil(t, working.PresencePenalty)
		assert.InDelta(t, 0.15, *working.PresencePenalty, 1e-6)
		assert.False(t, working.hasField("top_p"))
		assert.False(t, working.hasField("max_tokens"))
		assert.False(t, working.hasField("max_completion_tokens"))

		schemaFormat := working.responseFormat(t)
		assert.Equal(t, "json_schema", schemaFormat["type"])
		require.Contains(t, schemaFormat, "json_schema")
		schemaMeta, ok := schemaFormat["json_schema"].(map[string]any)
		require.True(t, ok)
		assert.Equal(t, "aletheia_generator", schemaMeta["name"])
		assert.Equal(t, false, schemaMeta["strict"])
		assert.Contains(t, schemaMeta, "schema")
		genSystem := working.Messages[0].Content
		assert.Contains(t, genSystem, harnessSystemInstructions)
		assert.NotContains(t, genSystem, `"additionalProperties":false`)
		assert.NotContains(t, genSystem, "matching the following schema")
		assert.NotContains(t, genSystem, "aletheia_generator")

		correction := genReqs[1]
		assertSameWireSettings(t, working, correction, "correction settings")
		assert.Equal(t, "json_schema", correction.responseFormat(t)["type"])
		assertNoToolRequest(t, correction, "correction request")

		verReq := verifier.requests()[0]
		assert.Equal(t, "verifier-model", verReq.Model)
		assert.Equal(t, []string{"beta"}, verReq.toolNames())
		require.NotNil(t, verReq.Temperature)
		assert.InDelta(t, 0.6, *verReq.Temperature, 1e-6)
		require.NotNil(t, verReq.FrequencyPenalty)
		assert.InDelta(t, 0.25, *verReq.FrequencyPenalty, 1e-6)
		require.NotNil(t, verReq.PresencePenalty)
		assert.InDelta(t, 0.35, *verReq.PresencePenalty, 1e-6)
		assert.False(t, verReq.hasField("top_p"))
		objectFormat := verReq.responseFormat(t)
		assert.Equal(t, "json_object", objectFormat["type"])
		assert.NotContains(t, objectFormat, "json_schema")
		verSystem := verReq.Messages[0].Content
		assert.Contains(t, verSystem, "You are the verifier")
		assert.Contains(t, verSystem, "matching the following schema")
		assert.Contains(t, verSystem, `"additionalProperties":false`)
		assert.Contains(t, verSystem, `"approve"`)
		assert.NotEqual(t, working.Model, verReq.Model)
	})

	t.Run("provider rejects selected format", func(t *testing.T) {
		registry := &core.BackendRegistry{}
		generator := newScriptedServer(t, errorResponse(http.StatusBadRequest))
		verifier := newScriptedServer(t, roleResponse(t, "approve", "MUST-NOT-RUN", totalUsage(20)))
		genBackend := generator.backend(t, registry, "reject-generator", "generator-model", func(cfg *config.ModelConfig) {
			cfg.JSONSchemaResponseFormat = true
		})
		verBackend := verifier.backend(t, registry, "reject-verifier", "verifier-model", nil)
		pool := newTestPool(t, 1)
		compaction := validCompactionConfig(t)
		solver := newTestSolver(t, aletheia.Dependencies{
			Backend:    genBackend,
			Registry:   registry,
			Pool:       pool,
			Compaction: compaction,
		}, aletheia.WithVerifierBackend(verBackend))

		result, err := solver.Solve(t.Context(), aletheia.Request{Problem: "PROVIDER-REJECTION-PROBLEM"})
		require.Error(t, err)
		assert.Empty(t, result.Status)
		assert.Equal(t, 1, result.Steps)
		assert.Nil(t, result.Candidate)
		assert.Nil(t, result.Verification)
		assert.Equal(t, 1, generator.count())
		assert.Equal(t, 0, verifier.count())
		providerErr, ok := errors.AsType[*openai.APIStatusError](err)
		require.True(t, ok, "expected provider error, got %T: %v", err, err)
		assert.Equal(t, http.StatusBadRequest, providerErr.StatusCode)
	})

	t.Run("provider rejection does not fall back", func(t *testing.T) {
		registry := &core.BackendRegistry{}
		generator := newScriptedServer(t, errorResponse(http.StatusBadRequest))
		verifier := newScriptedServer(t, roleResponse(t, "approve", "MUST-NOT-RUN", totalUsage(20)))
		genBackend := generator.backend(t, registry, "fallback-generator", "generator-model", func(cfg *config.ModelConfig) {
			cfg.JSONSchemaResponseFormat = true
		})
		verBackend := verifier.backend(t, registry, "fallback-verifier", "verifier-model", nil)
		pool := newTestPool(t, 1)
		compaction := validCompactionConfig(t)
		solver := newTestSolver(t, aletheia.Dependencies{
			Backend:    genBackend,
			Registry:   registry,
			Pool:       pool,
			Compaction: compaction,
		}, aletheia.WithVerifierBackend(verBackend))

		result, err := solver.Solve(t.Context(), aletheia.Request{Problem: "NO-FALLBACK-PROBLEM"})
		require.Error(t, err)
		assert.Empty(t, result.Status)
		assert.Equal(t, 1, generator.count())
		assert.Equal(t, 0, verifier.count())
		assert.Equal(t, "json_schema", generator.requests()[0].responseFormat(t)["type"])
	})
}

func TestUsage_GraphAggregationAndSnapshots(t *testing.T) {
	t.Run("aggregates across restarts, corrections and summaries", func(t *testing.T) {
		archiveDir := t.TempDir()
		compaction := config.CompactionConfig{
			Enabled:           false,
			LeafEnabled:       false,
			TargetRatio:       0.30,
			TriggerRatio:      0.40,
			GenerationReserve: 500,
			ArchiveDir:        archiveDir,
		}
		working := newScriptedServer(t,
			toolResponse(usageMap(6, 4, 10), harnessCall("call_usage_1", "probe", `{"q":"x"}`)),
			toolResponse(usageMap(9, 6, 15), harnessCall("call_usage_2", "probe", `{"q":"y"}`)),
			rawResponse(roleContent(t, "propose", "   "), totalUsage(8)),
			roleResponse(t, "propose", "USAGE-CANDIDATE-A", totalUsage(9)),
			roleResponse(t, "restart", "USAGE-RESTART-REASON", usageMap(10, 5, 15)),
			roleResponse(t, "propose", "USAGE-CANDIDATE-B", totalUsage(30)),
			roleResponse(t, "approve", "USAGE-APPROVAL", usageMap(20, 10, 30)),
		)
		summaries := newScriptedServer(t, textResponse("USAGE-SUMMARY", usageMap(3, 4, 7)))
		registry := &core.BackendRegistry{}
		workBackend := working.backend(t, registry, "usage-work", "gpt-4", func(cfg *config.ModelConfig) {
			cfg.ContextLength = 3000
		})
		summaries.backend(t, registry, "usage-summary", "gpt-4", func(cfg *config.ModelConfig) {
			cfg.Purpose = models.ModelPurposeSummarization
			cfg.ContextLength = 8000
		})
		pool := newTestPool(t, 1)
		executor := &scriptedExecutor{process: func(_ context.Context, call llms.ToolCall) (any, error) {
			if call.ID == "call_usage_1" {
				return []byte(fixedWidth("USAGE-TOOL-RESULT-MARKER", 1200)), nil
			}
			return []byte("small-tool-result"), nil
		}}
		solver := newTestSolver(t, aletheia.Dependencies{
			Backend:    workBackend,
			Registry:   registry,
			Pool:       pool,
			Compaction: compaction,
		}, aletheia.WithGeneratorTools(aletheia.Toolset{Tools: testTools("probe"), Executor: executor}))

		recorder := &eventRecorder{}
		result, err := solver.Solve(t.Context(), aletheia.Request{Problem: harnessProblemMarker}, graph.WithObserver(recorder.observer("")))
		require.NoError(t, err)
		assert.Equal(t, aletheia.Approved, result.Status)
		assert.Equal(t, 4, result.Steps)
		require.NotNil(t, result.Candidate)
		assert.Equal(t, "USAGE-CANDIDATE-B", result.Candidate.Content)
		assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: "USAGE-APPROVAL"}, result.Verification)
		assert.Equal(t, lightweight.TokenUsage{PromptTokens: 9, CompletionTokens: 6, TotalTokens: 54}, result.Usage.Generator)
		assert.Equal(t, lightweight.TokenUsage{PromptTokens: 30, CompletionTokens: 15, TotalTokens: 45}, result.Usage.Verifier)
		assert.Zero(t, result.Usage.Reviser)
		assert.Equal(t, lightweight.TokenUsage{PromptTokens: 3, CompletionTokens: 4, TotalTokens: 7}, result.Usage.Compaction)
		assert.Equal(t, 4, recorder.countKind(graph.NodeStarted))
		assert.Equal(t, []string{"generator", "verifier", "generator", "verifier"}, recorder.nodeEvents())
		assert.Equal(t, 7, working.count())
		assert.Equal(t, 1, summaries.count())
		assert.Equal(t, 2, executor.count())

		firstSnapshot := result
		firstSnapshot.Usage.Generator.TotalTokens = 999999
		assert.Equal(t, lightweight.TokenUsage{PromptTokens: 9, CompletionTokens: 6, TotalTokens: 54}, result.Usage.Generator)

		working.push(
			roleResponse(t, "propose", "USAGE-SECOND-CANDIDATE", totalUsage(5)),
			roleResponse(t, "approve", "USAGE-SECOND-APPROVAL", totalUsage(6)),
		)
		second, err := solver.Solve(t.Context(), aletheia.Request{Problem: harnessProblemMarker})
		require.NoError(t, err)
		assert.Equal(t, aletheia.Approved, second.Status)
		assert.Equal(t, 2, second.Steps)
		assert.Equal(t, "USAGE-SECOND-CANDIDATE", second.Candidate.Content)
		assert.Equal(t, lightweight.TokenUsage{TotalTokens: 5}, second.Usage.Generator)
		assert.Equal(t, lightweight.TokenUsage{TotalTokens: 6}, second.Usage.Verifier)
		assert.Zero(t, second.Usage.Compaction)
	})

	t.Run("failed invocation keeps usage and partial state", func(t *testing.T) {
		fixture := newRoleFixture(t,
			nil,
			[]*scriptedResponse{roleResponse(t, "revise", "USAGE-FEEDBACK", usageMap(10, 5, 15))},
			[]*scriptedResponse{
				rawResponse(roleContent(t, "propose", "   "), totalUsage(30)),
				errorResponse(http.StatusInternalServerError),
			},
		)
		solver := fixture.solver(t)
		recorder := &eventRecorder{}
		caller := &aletheia.Candidate{Content: "USAGE-ENTRY-CANDIDATE"}
		result, err := solver.Solve(t.Context(), aletheia.Request{
			Problem:   harnessProblemMarker,
			Candidate: caller,
		}, graph.WithObserver(recorder.observer("")))
		require.Error(t, err)
		assert.Empty(t, result.Status)
		assert.Equal(t, 2, result.Steps)
		require.NotNil(t, result.Candidate)
		assert.Equal(t, "USAGE-ENTRY-CANDIDATE", result.Candidate.Content)
		assert.NotSame(t, caller, result.Candidate)
		assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Revise, Feedback: "USAGE-FEEDBACK"}, result.Verification)
		assert.Empty(t, result.Explanation)
		assert.Zero(t, result.Usage.Generator)
		assert.Equal(t, lightweight.TokenUsage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15}, result.Usage.Verifier)
		assert.Equal(t, lightweight.TokenUsage{TotalTokens: 30}, result.Usage.Reviser)
		assert.Zero(t, result.Usage.Compaction)
		assert.Equal(t, 2, recorder.countKind(graph.NodeStarted))
		gen, ver, rev := fixture.requestCounts()
		assert.Equal(t, 0, gen)
		assert.Equal(t, 1, ver)
		assert.Equal(t, 2, rev)
		providerErr, ok := errors.AsType[*openai.APIStatusError](err)
		require.True(t, ok, "expected provider error, got %T: %v", err, err)
		assert.Equal(t, http.StatusInternalServerError, providerErr.StatusCode)
		execErr, ok := errors.AsType[*graph.ExecutionError](err)
		require.True(t, ok)
		assert.Equal(t, graph.PhaseNode, execErr.Phase)
		assert.Equal(t, graph.NodeID("reviser"), execErr.Node)
		assert.Equal(t, 2, execErr.Step)
	})
}

func TestToolRounds_CorrectionsAndSummariesAddNoSteps(t *testing.T) {
	executor := &scriptedExecutor{process: func(context.Context, llms.ToolCall) (any, error) {
		return []byte("tool-result-marker"), nil
	}}
	fixture := newRoleFixture(t,
		[]*scriptedResponse{
			toolResponse(totalUsage(10), harnessCall("call_tool_1", "alpha", `{"arg":"tool-arg"}`)),
			rawResponse(roleContent(t, "propose", "   "), totalUsage(11)),
			roleResponse(t, "propose", "TOOL-CANDIDATE", totalUsage(12)),
		},
		[]*scriptedResponse{roleResponse(t, "approve", "TOOL-APPROVED", totalUsage(20))},
		nil,
	)
	solver := fixture.solver(t, aletheia.WithGeneratorTools(aletheia.Toolset{
		Tools:    testTools("alpha", "beta"),
		Executor: executor,
	}))
	recorder := &eventRecorder{}
	result, err := solver.Solve(t.Context(), aletheia.Request{
		Problem:  harnessProblemMarker,
		Context:  harnessContextMarker,
		Criteria: harnessCriteriaMarker,
	}, graph.WithObserver(recorder.observer("")))
	require.NoError(t, err)
	assert.Equal(t, aletheia.Approved, result.Status)
	assert.Equal(t, 2, result.Steps)
	assert.Equal(t, "TOOL-CANDIDATE", result.Candidate.Content)
	assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: "TOOL-APPROVED"}, result.Verification)
	assert.Equal(t, 2, recorder.countKind(graph.NodeStarted))
	assert.Equal(t, 2, recorder.countKind(graph.NodeFinished))
	assert.Equal(t, []string{"generator", "verifier"}, recorder.nodeEvents())
	assert.Equal(t, 1, executor.count())
	assert.Equal(t, []string{"call_tool_1"}, executor.callIDs())
	assert.Equal(t, lightweight.TokenUsage{TotalTokens: 12}, result.Usage.Generator)
	assert.Equal(t, lightweight.TokenUsage{TotalTokens: 20}, result.Usage.Verifier)
	assert.Zero(t, result.Usage.Compaction)

	gen, ver, rev := fixture.requestCounts()
	assert.Equal(t, 3, gen)
	assert.Equal(t, 1, ver)
	assert.Equal(t, 0, rev)
	genReqs := fixture.generator.requests()
	require.Len(t, genReqs, 3)
	assert.Equal(t, []string{"alpha", "beta"}, genReqs[0].toolNames())
	assert.Equal(t, []string{"alpha", "beta"}, genReqs[1].toolNames())
	assertNoToolRequest(t, genReqs[2], "correction request")
	assert.Contains(t, genReqs[1].allContent(), "tool-result-marker")
	assert.Contains(t, genReqs[1].allContent(), "tool-arg")
	assert.Contains(t, genReqs[2].allContent(), "Validation failed")
	assertNoToolRequest(t, fixture.verifier.requests()[0], "verifier request")
}
