package aletheia_test

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/aletheia"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/graph"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

func compactionTestPolicy(archiveDir string) config.CompactionConfig {
	return config.CompactionConfig{
		Enabled:           false,
		LeafEnabled:       false,
		TargetRatio:       0.30,
		TriggerRatio:      0.40,
		GenerationReserve: 500,
		ArchiveDir:        archiveDir,
	}
}

func compactionTestBackends(
	t *testing.T,
	working, summaries *scriptedServer,
	policy config.CompactionConfig,
) aletheia.Dependencies {
	t.Helper()
	registry := &core.BackendRegistry{}
	workBackend := working.backend(t, registry, "compaction-work", "gpt-4", func(cfg *config.ModelConfig) {
		cfg.ContextLength = 3000
	})
	summaries.backend(t, registry, "compaction-summary", "gpt-4", func(cfg *config.ModelConfig) {
		cfg.Purpose = models.ModelPurposeSummarization
		cfg.ContextLength = 8000
	})
	pool := newTestPool(t, 1)
	return aletheia.Dependencies{
		Backend:    workBackend,
		Registry:   registry,
		Pool:       pool,
		Compaction: policy,
	}
}

func TestCompaction_ToolHeavyRunAcrossRestarts(t *testing.T) {
	const (
		inv1BigOutput   = "TOOL-OUTPUT-INV1-BIG-MARKER"
		inv1SmallOutput = "TOOL-OUTPUT-INV1-SMALL-MARKER"
		inv2BigOutput   = "TOOL-OUTPUT-INV2-BIG-MARKER"
		inv2SmallOutput = "TOOL-OUTPUT-INV2-SMALL-MARKER"
		proposalA       = "PROPOSAL-A-MARKER"
		proposalB       = "PROPOSAL-B-MARKER"
		restartReason   = "RESTART-REASON-MARKER"
		summary1        = "SUMMARY-MARKER-ONE"
		summary2        = "SUMMARY-MARKER-TWO"
	)
	archiveDir := t.TempDir()
	policy := compactionTestPolicy(archiveDir)
	working := newScriptedServer(t,
		toolResponse(usageMap(6, 4, 10), harnessCall("g1-call1", "probe", `{"q":"INV1-CALL-1-ARGS"}`)),
		toolResponse(usageMap(9, 6, 15), harnessCall("g1-call2", "probe", `{"q":"INV1-CALL-2-ARGS"}`)),
		roleResponse(t, "propose", proposalA, usageMap(5, 3, 8)),
		roleResponse(t, "restart", restartReason, usageMap(10, 5, 15)),
		toolResponse(usageMap(6, 4, 10), harnessCall("g2-call1", "probe", `{"q":"INV2-CALL-1-ARGS"}`)),
		toolResponse(usageMap(9, 6, 15), harnessCall("g2-call2", "probe", `{"q":"INV2-CALL-2-ARGS"}`)),
		roleResponse(t, "propose", proposalB, usageMap(5, 3, 8)),
		roleResponse(t, "approve", "FINAL-APPROVAL-MARKER", usageMap(10, 5, 15)),
	)
	summaries := newScriptedServer(t,
		textResponse(summary1, usageMap(3, 4, 7)),
		textResponse(summary2, usageMap(3, 4, 7)),
	)
	deps := compactionTestBackends(t, working, summaries, policy)
	executor := &scriptedExecutor{process: func(_ context.Context, call llms.ToolCall) (any, error) {
		switch call.ID {
		case "g1-call1":
			return []byte(fixedWidth(inv1BigOutput, 1200)), nil
		case "g1-call2":
			return []byte(fixedWidth(inv1SmallOutput, 100)), nil
		case "g2-call1":
			return []byte(fixedWidth(inv2BigOutput, 1200)), nil
		default:
			return []byte(fixedWidth(inv2SmallOutput, 100)), nil
		}
	}}
	solver := newTestSolver(t, deps,
		aletheia.WithInstructions(harnessSystemInstructions),
		aletheia.WithGeneratorTools(aletheia.Toolset{Tools: testTools("probe"), Executor: executor}),
	)
	ctx, cancel := context.WithTimeout(t.Context(), 15*time.Second)
	defer cancel()
	recorder := &eventRecorder{}
	result, err := solver.Solve(ctx, aletheia.Request{
		Problem:  fmt.Sprintf("%s compaction", harnessProblemMarker),
		Context:  harnessContextMarker,
		Criteria: harnessCriteriaMarker,
	}, graph.WithObserver(recorder.observer("")))
	require.NoError(t, err)
	assert.Equal(t, aletheia.Approved, result.Status)
	assert.Equal(t, 4, result.Steps)
	require.NotNil(t, result.Candidate)
	assert.Equal(t, proposalB, result.Candidate.Content)
	assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: "FINAL-APPROVAL-MARKER"}, result.Verification)
	assert.Empty(t, result.Explanation)
	assert.Equal(t, 4, recorder.countKind(graph.NodeStarted))
	assert.Equal(t, []string{"generator", "verifier", "generator", "verifier"}, recorder.nodeEvents())
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 28, CompletionTokens: 18, TotalTokens: 46}, result.Usage.Generator)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 20, CompletionTokens: 10, TotalTokens: 30}, result.Usage.Verifier)
	assert.Zero(t, result.Usage.Reviser)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 6, CompletionTokens: 8, TotalTokens: 14}, result.Usage.Compaction)

	workingReqs := working.requests()
	require.Len(t, workingReqs, 8)
	assert.Equal(t, 2, summaries.count())
	assert.Equal(t, 4, executor.count())
	assert.Equal(t, []string{"g1-call1", "g1-call2", "g2-call1", "g2-call2"}, executor.callIDs())

	summaryReqs := summaries.requests()
	require.Len(t, summaryReqs, 2)
	assertNoToolRequest(t, summaryReqs[0], "summary request 1")
	assertNoToolRequest(t, summaryReqs[1], "summary request 2")
	assert.Contains(t, summaryReqs[0].allContent(), inv1BigOutput)
	assert.NotContains(t, summaryReqs[0].allContent(), inv2BigOutput)
	assert.Contains(t, summaryReqs[1].allContent(), inv2BigOutput)
	assert.NotContains(t, summaryReqs[1].allContent(), inv1BigOutput)

	inv1Continuation := workingReqs[2]
	require.GreaterOrEqual(t, len(inv1Continuation.Messages), 3)
	assert.Equal(t, "system", inv1Continuation.Messages[0].Role)
	assert.Contains(t, inv1Continuation.Messages[0].Content, harnessSystemInstructions)
	assert.Equal(t, "user", inv1Continuation.Messages[1].Role)
	assert.Contains(t, inv1Continuation.Messages[1].Content, harnessProblemMarker)
	assert.Contains(t, inv1Continuation.Messages[1].Content, harnessContextMarker)
	assert.Contains(t, inv1Continuation.Messages[1].Content, harnessCriteriaMarker)
	assert.Contains(t, inv1Continuation.allContent(), summary1)
	assert.Contains(t, inv1Continuation.allContent(), inv1SmallOutput)
	assert.NotContains(t, inv1Continuation.allContent(), inv1BigOutput)
	assert.Contains(t, inv1Continuation.toolNames(), "probe")

	verifierOne := workingReqs[3]
	require.Len(t, verifierOne.Messages, 2)
	assert.Contains(t, verifierOne.Messages[1].Content, proposalA)
	assert.NotContains(t, verifierOne.allContent(), summary1)
	assert.NotContains(t, verifierOne.allContent(), inv1BigOutput)
	assertNoToolRequest(t, verifierOne, "verifier request 1")

	inv2Start := workingReqs[4]
	require.Len(t, inv2Start.Messages, 2)
	assert.Contains(t, inv2Start.Messages[0].Content, harnessSystemInstructions)
	assert.Contains(t, inv2Start.Messages[1].Content, harnessProblemMarker)
	assert.Contains(t, inv2Start.Messages[1].Content, harnessContextMarker)
	assert.Contains(t, inv2Start.Messages[1].Content, harnessCriteriaMarker)
	assert.Contains(t, inv2Start.Messages[1].Content, restartReason)
	assert.NotContains(t, inv2Start.allContent(), proposalA)
	assert.NotContains(t, inv2Start.allContent(), summary1)
	assert.NotContains(t, inv2Start.allContent(), inv1BigOutput)
	assert.NotContains(t, inv2Start.allContent(), inv1SmallOutput)

	inv2Continuation := workingReqs[6]
	require.GreaterOrEqual(t, len(inv2Continuation.Messages), 3)
	assert.Contains(t, inv2Continuation.Messages[0].Content, harnessSystemInstructions)
	assert.Contains(t, inv2Continuation.Messages[1].Content, harnessProblemMarker)
	assert.Contains(t, inv2Continuation.Messages[1].Content, restartReason)
	assert.Contains(t, inv2Continuation.allContent(), summary2)
	assert.Contains(t, inv2Continuation.allContent(), inv2SmallOutput)
	assert.NotContains(t, inv2Continuation.allContent(), inv2BigOutput)
	assert.NotContains(t, inv2Continuation.allContent(), summary1)
	assert.NotContains(t, inv2Continuation.allContent(), inv1BigOutput)

	verifierTwo := workingReqs[7]
	require.Len(t, verifierTwo.Messages, 2)
	assert.Contains(t, verifierTwo.Messages[1].Content, proposalB)
	assert.NotContains(t, verifierTwo.allContent(), proposalA)
	assert.NotContains(t, verifierTwo.allContent(), summary2)
	assertNoSensitiveMarkers(t, verifierTwo.allContent(), inv1BigOutput, inv2BigOutput, restartReason, summary1, summary2)

	dirs := archiveDirs(t, archiveDir)
	require.Len(t, dirs, 2)
	assert.NotEqual(t, dirs[0], dirs[1])
	for _, dir := range dirs {
		assert.Regexp(t, generatorIdentityPattern, dir)
		assert.NotContains(t, dir, harnessProblemMarker)
		assert.NotContains(t, dir, proposalA)
		assert.NotContains(t, dir, proposalB)
	}
	contents := []string{
		archiveContents(t, filepath.Join(archiveDir, dirs[0])),
		archiveContents(t, filepath.Join(archiveDir, dirs[1])),
	}
	combined := strings.Join(contents, "\n")
	assert.Contains(t, combined, inv1BigOutput)
	assert.Contains(t, combined, inv2BigOutput)
	inv1Index, inv2Index := 0, 1
	if strings.Contains(contents[1], inv1BigOutput) {
		inv1Index, inv2Index = 1, 0
	}
	assert.Contains(t, contents[inv1Index], inv1BigOutput)
	assert.NotContains(t, contents[inv1Index], inv2BigOutput)
	assert.Contains(t, contents[inv2Index], inv2BigOutput)
	assert.NotContains(t, contents[inv2Index], inv1BigOutput)
}

func TestCompaction_ColdCalibrationAcrossRestarts(t *testing.T) {
	t.Run("approval", func(t *testing.T) {
		const (
			proposal  = "COLD-CANDIDATE-A"
			approval  = "COLD-APPROVAL"
			hugeUsage = 2500
		)
		archiveDir := t.TempDir()
		policy := compactionTestPolicy(archiveDir)
		working := newScriptedServer(t,
			roleResponse(t, "propose", proposal, usageMap(hugeUsage, 10, hugeUsage+10)),
			roleResponse(t, "approve", approval, usageMap(50, 5, 55)),
		)
		summaries := newScriptedServer(t)
		deps := compactionTestBackends(t, working, summaries, policy)
		solver := newTestSolver(t, deps)
		recorder := &eventRecorder{}
		result, err := solver.Solve(t.Context(), aletheia.Request{
			Problem:  harnessProblemMarker,
			Context:  harnessContextMarker,
			Criteria: harnessCriteriaMarker,
		}, graph.WithObserver(recorder.observer("")))
		require.NoError(t, err)
		assert.Equal(t, aletheia.Approved, result.Status)
		assert.Equal(t, 2, result.Steps)
		assert.Equal(t, proposal, result.Candidate.Content)
		assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: approval}, result.Verification)
		assert.Equal(t, lightweight.TokenUsage{PromptTokens: hugeUsage, CompletionTokens: 10, TotalTokens: hugeUsage + 10}, result.Usage.Generator)
		assert.Equal(t, lightweight.TokenUsage{PromptTokens: 50, CompletionTokens: 5, TotalTokens: 55}, result.Usage.Verifier)
		assert.Zero(t, result.Usage.Compaction)
		assert.Equal(t, 2, recorder.countKind(graph.NodeStarted))

		assert.Equal(t, 2, working.count())
		assert.Zero(t, summaries.count())
		assert.Empty(t, archiveDirs(t, archiveDir))
		requests := working.requests()
		for i, req := range requests {
			require.Len(t, req.Messages, 2, "request %d must carry a fresh two-message history", i)
			assert.Equal(t, "system", req.Messages[0].Role)
			assert.Equal(t, "user", req.Messages[1].Role)
		}
		assert.Contains(t, requests[0].Messages[1].Content, harnessProblemMarker)
		assert.NotContains(t, requests[0].allContent(), proposal)
		assert.Contains(t, requests[1].Messages[1].Content, proposal)
		assert.Contains(t, requests[1].Messages[1].Content, harnessProblemMarker)
	})

	t.Run("restart", func(t *testing.T) {
		const (
			candidateA    = "COLD-CANDIDATE-A"
			candidateB    = "COLD-CANDIDATE-B"
			restartReason = "COLD-RESTART-REASON"
			approval      = "COLD-APPROVAL-B"
			hugeUsage     = 2500
		)
		archiveDir := t.TempDir()
		policy := compactionTestPolicy(archiveDir)
		working := newScriptedServer(t,
			roleResponse(t, "propose", candidateA, usageMap(hugeUsage, 10, hugeUsage+10)),
			roleResponse(t, "restart", restartReason, usageMap(70, 6, 76)),
			roleResponse(t, "propose", candidateB, usageMap(60, 5, 65)),
			roleResponse(t, "approve", approval, usageMap(80, 7, 87)),
		)
		summaries := newScriptedServer(t)
		deps := compactionTestBackends(t, working, summaries, policy)
		solver := newTestSolver(t, deps)
		recorder := &eventRecorder{}
		result, err := solver.Solve(t.Context(), aletheia.Request{
			Problem:  harnessProblemMarker,
			Context:  harnessContextMarker,
			Criteria: harnessCriteriaMarker,
		}, graph.WithObserver(recorder.observer("")))
		require.NoError(t, err)
		assert.Equal(t, aletheia.Approved, result.Status)
		assert.Equal(t, 4, result.Steps)
		assert.Equal(t, candidateB, result.Candidate.Content)
		assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: approval}, result.Verification)
		assert.Equal(t, lightweight.TokenUsage{PromptTokens: hugeUsage + 60, CompletionTokens: 15, TotalTokens: hugeUsage + 75}, result.Usage.Generator)
		assert.Equal(t, lightweight.TokenUsage{PromptTokens: 150, CompletionTokens: 13, TotalTokens: 163}, result.Usage.Verifier)
		assert.Zero(t, result.Usage.Compaction)
		assert.Equal(t, 4, recorder.countKind(graph.NodeStarted))

		assert.Equal(t, 4, working.count())
		assert.Zero(t, summaries.count())
		assert.Empty(t, archiveDirs(t, archiveDir))
		requests := working.requests()
		for i, req := range requests {
			require.Len(t, req.Messages, 2, "request %d must carry a fresh two-message history", i)
			assert.Equal(t, "system", req.Messages[0].Role)
			assert.Equal(t, "user", req.Messages[1].Role)
		}
		assert.Contains(t, requests[0].Messages[1].Content, harnessProblemMarker)
		assert.NotContains(t, requests[0].allContent(), candidateA)
		assert.Contains(t, requests[0].allContent(), harnessCriteriaMarker)
		assert.Contains(t, requests[1].Messages[1].Content, candidateA)
		assert.Contains(t, requests[1].Messages[1].Content, harnessProblemMarker)
		assert.NotContains(t, requests[1].allContent(), restartReason)
		assert.Contains(t, requests[2].Messages[1].Content, restartReason)
		assert.Contains(t, requests[2].Messages[1].Content, harnessProblemMarker)
		assert.Contains(t, requests[2].Messages[1].Content, harnessContextMarker)
		assert.Contains(t, requests[2].Messages[1].Content, harnessCriteriaMarker)
		assert.NotContains(t, requests[2].allContent(), candidateA)
		assert.Contains(t, requests[3].Messages[1].Content, candidateB)
		assert.NotContains(t, requests[3].allContent(), candidateA)
		assert.NotContains(t, requests[3].allContent(), restartReason)
	})
}
