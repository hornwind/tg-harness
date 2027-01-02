package sessioncompact

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

func allReportedUsage(prompt, completion, total int64) SummaryUsage {
	return SummaryUsage{
		PromptTokens:       prompt,
		CompletionTokens:   completion,
		TotalTokens:        total,
		PromptReported:     true,
		CompletionReported: true,
		TotalReported:      true,
	}
}

func TestSessionCompactionCount_CommittedOnly(t *testing.T) {
	t.Run("zero before any work and below trigger", func(t *testing.T) {
		limits := sessionTestLimits(t)
		state := coldState()
		planner := mustPlanner(t, limits, state, RequestShape{})
		history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)-1)
		calls := 0
		session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			calls++
			return RewriteResult{}, nil
		}))
		assert.Equal(t, 0, session.CompactionCount())
		require.NoError(t, session.BeforeRequest(t.Context(), &history))
		assert.Equal(t, 0, calls)
		assert.Equal(t, 0, session.CompactionCount())
	})

	t.Run("failed and rejected rewrites do not count", func(t *testing.T) {
		limits := sessionTestLimits(t)
		state := coldState()
		planner := mustPlanner(t, limits, state, RequestShape{})

		t.Run("rewrite error", func(t *testing.T) {
			history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)+10)
			session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
				return RewriteResult{}, errors.New("summary backend unavailable")
			}))
			require.NoError(t, session.BeforeRequest(t.Context(), &history))
			assert.Equal(t, 0, session.CompactionCount())
		})

		t.Run("empty result", func(t *testing.T) {
			history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)+10)
			session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
				return RewriteResult{}, nil
			}))
			require.NoError(t, session.BeforeRequest(t.Context(), &history))
			assert.Equal(t, 0, session.CompactionCount())
		})

		t.Run("nonshrinking candidate", func(t *testing.T) {
			history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)+10)
			growth, growthLayout := historyAtSafe(t, planner, int64(limits.InputLimitTokens))
			session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
				return resultFromHistory(growth, growthLayout), nil
			}))
			require.NoError(t, session.BeforeRequest(t.Context(), &history))
			assert.Equal(t, 0, session.CompactionCount())
		})

		t.Run("deferred attempt", func(t *testing.T) {
			history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens))
			session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
				return RewriteResult{}, &deferredAttemptError{reason: "pool_busy", message: "summary deferred"}
			}))
			require.NoError(t, session.BeforeRequest(t.Context(), &history))
			assert.Equal(t, 0, session.CompactionCount())
		})
	})

	t.Run("committed replacement counts once", func(t *testing.T) {
		limits := sessionTestLimits(t)
		state := coldState()
		planner := mustPlanner(t, limits, state, RequestShape{})
		history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)+150)
		candidate, candidateLayout := historyAtSafe(t, planner, int64(limits.TargetTokens))
		original := cloneMessages(history)
		session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			return resultFromHistory(candidate, candidateLayout), nil
		}))
		require.NoError(t, session.BeforeRequest(t.Context(), &history))
		assert.Equal(t, 1, session.CompactionCount())
		assert.Equal(t, candidate, history)
		assert.NotEqual(t, original, history)
	})

	t.Run("commit below desired reduction counts", func(t *testing.T) {
		limits := sessionTestLimits(t)
		state := coldState()
		planner := mustPlanner(t, limits, state, RequestShape{})
		history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)+150)
		candidate, candidateLayout := historyAtSafe(t, planner, int64(limits.TargetTokens)+10)
		candidateProjection, err := planner.Project(ProjectionInput{
			History: candidate, Layout: candidateLayout, UnseenStart: len(candidate),
		})
		require.NoError(t, err)
		require.Greater(t, candidateProjection.Forecast.SafeTokens, int64(limits.TargetTokens),
			"candidate must remain above the soft target to exercise a missed-target commit")
		session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			return resultFromHistory(candidate, candidateLayout), nil
		}))
		require.NoError(t, session.BeforeRequest(t.Context(), &history))
		assert.Equal(t, 1, session.CompactionCount())
		assert.Equal(t, candidate, history)
	})

	t.Run("commit retaining message count counts", func(t *testing.T) {
		limits := sessionTestLimits(t)
		state := coldState()
		planner := mustPlanner(t, limits, state, RequestShape{})
		history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)+150)
		candidate := cloneMessages(history)
		originalText := candidate[2].Parts[0].(llms.TextContent).Text
		shrunkText := fixedWidth("SHRUNK", len(originalText)/2)
		candidate[2] = human(shrunkText)
		require.Equal(t, len(history), len(candidate))
		require.Less(t, len(shrunkText), len(originalText))
		session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			return resultFromHistory(candidate, layout), nil
		}))
		require.NoError(t, session.BeforeRequest(t.Context(), &history))
		assert.Equal(t, 1, session.CompactionCount())
		assert.Equal(t, candidate, history)
	})

	t.Run("two committed replacements in sequence", func(t *testing.T) {
		limits := sessionTestLimits(t)
		state := coldState()
		planner := mustPlanner(t, limits, state, RequestShape{})
		history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)+150)
		firstCandidate, firstLayout := historyAtSafe(t, planner, int64(limits.TargetTokens))

		width := 64
		var expanded []llms.MessageContent
		for {
			expanded = append(cloneMessages(firstCandidate),
				aiToolCalls("follow", "read"),
				toolResp("follow-0", "read", fixedWidth("FOLLOW-RESULT", width)),
			)
			projection, err := planner.Project(ProjectionInput{
				History: expanded, Layout: firstLayout, UnseenStart: len(expanded),
			})
			require.NoError(t, err)
			if limits.Triggered(projection.Forecast.SafeTokens) {
				require.True(t, limits.Fits(projection.Forecast.SafeTokens),
					"expanded fixture must fit the input limit, safe=%d", projection.Forecast.SafeTokens)
				break
			}
			width *= 2
			require.Less(t, width, 1<<20)
		}
		secondCandidate := cloneMessages(expanded)
		expandedText := secondCandidate[2].Parts[0].(llms.TextContent).Text
		secondCandidate[2] = human(fixedWidth("SECOND-SHORT", len(expandedText)/2))

		calls := 0
		session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			calls++
			if calls == 1 {
				return resultFromHistory(firstCandidate, firstLayout), nil
			}
			return resultFromHistory(secondCandidate, firstLayout), nil
		}))
		require.NoError(t, session.BeforeRequest(t.Context(), &history))
		require.Equal(t, 1, calls)
		require.Equal(t, 1, session.CompactionCount())
		require.Equal(t, firstCandidate, history)

		require.NoError(t, session.ObserveResponse(t.Context(), lightweight.ResponseObservation{
			SubmittedLen: len(history),
		}))
		history = expanded
		require.NoError(t, session.BeforeRequest(t.Context(), &history))
		assert.Equal(t, 2, calls)
		assert.Equal(t, 2, session.CompactionCount())
		assert.Equal(t, secondCandidate, history)
	})
}

func TestSessionSummaryUsage_MappingAndPartialReporting(t *testing.T) {
	t.Run("no calls returns zero and stays stable", func(t *testing.T) {
		session := newSessionForTest(t, sessionTestLimits(t), coldState(), NewMinimalLayout(2), nil)
		assert.Equal(t, SummaryUsage{}, session.SummaryUsage())
		assert.Equal(t, SummaryUsage{}, session.SummaryUsage())
	})

	t.Run("worked example accumulation", func(t *testing.T) {
		session := newSessionForTest(t, sessionTestLimits(t), coldState(), NewMinimalLayout(2), nil)
		session.accumulateResult(RewriteResult{SummaryCalls: 1, SummaryUsage: allReportedUsage(600, 100, 700)})
		assert.Equal(t, allReportedUsage(600, 100, 700), session.SummaryUsage())
		session.accumulateResult(RewriteResult{SummaryCalls: 1, SummaryUsage: allReportedUsage(900, 200, 1100)})
		assert.Equal(t, allReportedUsage(1500, 300, 1800), session.SummaryUsage())
	})

	t.Run("mixed reporting clears only omitted flags", func(t *testing.T) {
		session := newSessionForTest(t, sessionTestLimits(t), coldState(), NewMinimalLayout(2), nil)
		session.accumulateResult(RewriteResult{
			SummaryCalls: 1,
			SummaryUsage: SummaryUsage{
				PromptTokens:   10,
				TotalTokens:    10,
				PromptReported: true,
				TotalReported:  true,
			},
		})
		session.accumulateResult(RewriteResult{SummaryCalls: 1, SummaryUsage: allReportedUsage(5, 2, 7)})
		assert.Equal(t, SummaryUsage{
			PromptTokens:       15,
			CompletionTokens:   2,
			TotalTokens:        17,
			PromptReported:     true,
			CompletionReported: false,
			TotalReported:      true,
		}, session.SummaryUsage())
	})

	t.Run("partial sum keeps values with false flags", func(t *testing.T) {
		session := newSessionForTest(t, sessionTestLimits(t), coldState(), NewMinimalLayout(2), nil)
		session.accumulateResult(RewriteResult{
			SummaryCalls: 2,
			SummaryUsage: SummaryUsage{PromptTokens: 4, TotalTokens: 4},
		})
		assert.Equal(t, SummaryUsage{PromptTokens: 4, TotalTokens: 4}, session.SummaryUsage())
	})

	t.Run("zero calls ignore usage fallback and result files", func(t *testing.T) {
		session := newSessionForTest(t, sessionTestLimits(t), coldState(), NewMinimalLayout(2), nil)
		session.accumulateResult(RewriteResult{
			SummaryCalls:     0,
			FallbackAttempts: 3,
			ResultFiles:      2,
			SummaryUsage:     allReportedUsage(500, 100, 600),
		})
		assert.Equal(t, SummaryUsage{}, session.SummaryUsage())
		session.accumulateResult(RewriteResult{SummaryCalls: 1, SummaryUsage: allReportedUsage(10, 2, 12)})
		assert.Equal(t, allReportedUsage(10, 2, 12), session.SummaryUsage(),
			"an uncounted result must not start the completeness flags")
	})

	t.Run("all counters missing reports zero and missing status", func(t *testing.T) {
		limits := sessionTestLimits(t)
		state := coldState()
		planner := mustPlanner(t, limits, state, RequestShape{})
		history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)+150)
		candidate, candidateLayout := historyAtSafe(t, planner, int64(limits.TargetTokens))
		logger, logs := observedDebugLogger()
		session, err := NewSession(SessionConfig{
			Limits:      limits,
			Calibration: state,
			Layout:      layout,
			Shape:       RequestShape{},
			Rewriter: rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
				return RewriteResult{
					History:      cloneHistoryForRewrite(candidate),
					Layout:       candidateLayout,
					UnseenStart:  len(candidate),
					SummaryCalls: 2,
				}, nil
			}),
			Logger:   logger,
			Identity: "missing-usage",
			ChatID:   7,
		})
		require.NoError(t, err)
		require.NoError(t, session.BeforeRequest(t.Context(), &history))
		session.FinalizeExecution()

		assert.Equal(t, SummaryUsage{}, session.SummaryUsage())
		totals := logs.FilterMessage(eventCompactionTotals).All()
		require.Len(t, totals, 1)
		fields := totals[0].ContextMap()
		assert.Equal(t, int64(0), fields["summary_prompt_tokens"])
		assert.Equal(t, int64(0), fields["summary_completion_tokens"])
		assert.Equal(t, int64(0), fields["summary_total_tokens"])
		assert.Equal(t, "missing", fields["summary_prompt_status"])
		assert.Equal(t, "missing", fields["summary_completion_status"])
		assert.Equal(t, "missing", fields["summary_total_status"])
	})
}

func TestSessionSummaryUsage_AccumulatesAcrossAttemptOutcomes(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	triggered := int64(limits.EffectiveTriggerTokens) + 150
	usage := allReportedUsage(21, 9, 30)

	t.Run("ineffective rewrite retains usage", func(t *testing.T) {
		history, layout := historyAtSafe(t, planner, triggered)
		session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			return RewriteResult{SummaryCalls: 1, SummaryUsage: usage}, errors.New("summary backend unavailable")
		}))
		require.NoError(t, session.BeforeRequest(t.Context(), &history))
		assert.Equal(t, usage, session.SummaryUsage())
		assert.Equal(t, 0, session.CompactionCount())
		assert.Equal(t, 1, session.ineffectiveAttempts)
	})

	t.Run("invalidated candidate retains usage", func(t *testing.T) {
		history, layout := historyAtSafe(t, planner, triggered)
		growth, growthLayout := historyAtSafe(t, planner, int64(limits.InputLimitTokens))
		session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			return RewriteResult{
				History:      cloneHistoryForRewrite(growth),
				Layout:       growthLayout,
				UnseenStart:  len(growth),
				SummaryCalls: 1,
				SummaryUsage: usage,
			}, nil
		}))
		require.NoError(t, session.BeforeRequest(t.Context(), &history))
		assert.Equal(t, usage, session.SummaryUsage())
		assert.Equal(t, 0, session.CompactionCount())
		assert.Equal(t, 1, session.ineffectiveAttempts)
	})

	t.Run("storage failure preserves error and usage", func(t *testing.T) {
		history, layout := historyAtSafe(t, planner, triggered)
		session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			return RewriteResult{SummaryCalls: 1, SummaryUsage: usage},
				errors.Join(lightweight.ErrCompactionStorageFailed, errors.New("disk full"))
		}))
		err := session.BeforeRequest(t.Context(), &history)
		require.ErrorIs(t, err, lightweight.ErrCompactionStorageFailed)
		assert.Equal(t, usage, session.SummaryUsage())
		assert.Equal(t, 0, session.CompactionCount())
	})

	t.Run("cancellation retains usage", func(t *testing.T) {
		history, layout := historyAtSafe(t, planner, triggered)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			cancel()
			return RewriteResult{SummaryCalls: 1, SummaryUsage: usage}, nil
		}))
		err := session.BeforeRequest(ctx, &history)
		require.ErrorIs(t, err, context.Canceled)
		require.ErrorIs(t, err, lightweight.ErrContextCancelled)
		assert.Equal(t, usage, session.SummaryUsage())
		assert.Equal(t, 0, session.CompactionCount())
	})

	t.Run("two ineffective attempts sum usage before storm", func(t *testing.T) {
		history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)+10)
		growth, growthLayout := historyAtSafe(t, planner, int64(limits.InputLimitTokens))
		calls := 0
		session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			calls++
			return RewriteResult{
				History:      cloneHistoryForRewrite(growth),
				Layout:       growthLayout,
				UnseenStart:  len(growth),
				SummaryCalls: 1,
				SummaryUsage: usage,
			}, nil
		}))
		require.NoError(t, session.BeforeRequest(t.Context(), &history))
		require.Equal(t, 1, calls)
		require.Equal(t, 1, session.ineffectiveAttempts)
		require.NoError(t, session.ObserveResponse(t.Context(), lightweight.ResponseObservation{
			SubmittedLen: len(history),
		}))
		history = append(history,
			aiToolCalls("new", "read"),
			toolResp("new-0", "read", fixedWidth("NEW-RESULT", 40)),
		)
		require.NoError(t, session.BeforeRequest(t.Context(), &history))
		require.Equal(t, 1, calls)
		require.NoError(t, session.ObserveResponse(t.Context(), lightweight.ResponseObservation{
			SubmittedLen: len(history),
		}))
		err := session.BeforeRequest(t.Context(), &history)
		require.ErrorIs(t, err, lightweight.ErrCompactionStorm)
		assert.Equal(t, 2, calls)
		assert.Equal(t, allReportedUsage(42, 18, 60), session.SummaryUsage())
		assert.Equal(t, 0, session.CompactionCount())
	})
}

func TestSessionSummaryUsage_RetryFallbackThroughRewriter(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	history := []llms.MessageContent{
		sys("SYSTEM-STATIC"),
		human("TASK-PROTECTED"),
		human(rwTestTagged("removed-region-", "REMOVED", 2600)),
		assistantText(rwTestTagged("retained-assistant-", "TAIL", 80)),
		human("retained-recent"),
	}
	layout := NewMinimalLayout(2)
	input, _, _ := rwTestInput(t, limits, state, RequestShape{}, PlanInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	op := &rwTestOperation{
		targets: []SummaryTarget{
			{Name: "primary-sum", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500},
			{Name: "fallback-sum", Source: "session", Capacity: 5000, MaxTokens: 500},
		},
		handler: func(op *rwTestOperation, _ context.Context, target SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
			if target.Name == "primary-sum" {
				return SummaryResult{}, op.failCurrent(SummaryFailureGeneration, allReportedUsage(600, 100, 700))
			}
			return SummaryResult{Text: "FALLBACK SUMMARY", Usage: allReportedUsage(900, 200, 1100)}, nil
		},
	}
	runner := &rwTestRunner{op: func() SummaryOperation { return op }}
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: runner,
		CleanupPrompt: "PROMPT",
		ArchiveDir:    shortTempDir(t),
		Identity:      "fallback-usage",
	})
	require.NoError(t, err)
	session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(ctx context.Context, _ RewriteInput) (RewriteResult, error) {
		return rewriter.Rewrite(ctx, input)
	}))

	original := cloneMessages(history)
	require.NoError(t, session.BeforeRequest(t.Context(), &history))
	assert.Equal(t, 1, session.CompactionCount())
	assert.Equal(t, allReportedUsage(1500, 300, 1800), session.SummaryUsage())
	assert.Equal(t, 2, session.summaryCalls)
	assert.Equal(t, 1, session.fallbackAttempts, "fallback attempts must not count as summary calls")
	assert.NotEqual(t, original, history)
	assert.Contains(t, renderTranscript(history), "FALLBACK SUMMARY")
	require.Len(t, op.requests, 2)
	assert.Equal(t, "primary-sum", op.requests[0].target.Name)
	assert.Equal(t, "fallback-sum", op.requests[1].target.Name)
	assert.Equal(t, 1, runner.begins)
}

func TestSessionGet_MatchesDiagnosticsAndSingleTotals(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)+150)
	candidate, candidateLayout := historyAtSafe(t, planner, int64(limits.TargetTokens))
	logger, logs := observedDebugLogger()
	session, err := NewSession(SessionConfig{
		Limits:      limits,
		Calibration: state,
		Layout:      layout,
		Shape:       RequestShape{},
		Rewriter: rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			return RewriteResult{
				History:          cloneHistoryForRewrite(candidate),
				Layout:           candidateLayout,
				UnseenStart:      len(candidate),
				SummaryCalls:     2,
				FallbackAttempts: 1,
				ResultFiles:      1,
				SummaryUsage:     allReportedUsage(15, 6, 21),
			}, nil
		}),
		Logger:   logger,
		Identity: "usage-totals",
		ChatID:   7,
	})
	require.NoError(t, err)
	require.NoError(t, session.BeforeRequest(t.Context(), &history))
	beforeFinalize := session.SummaryUsage()
	beforeCount := session.CompactionCount()
	session.FinalizeExecution()

	totals := logs.FilterMessage(eventCompactionTotals).All()
	require.Len(t, totals, 1)
	fields := totals[0].ContextMap()
	usage := session.SummaryUsage()
	assert.Equal(t, beforeCount, session.CompactionCount())
	assert.Equal(t, beforeFinalize, usage)
	assert.Equal(t, int64(session.CompactionCount()), fields["effective_attempts"])
	assert.Equal(t, int64(1), fields["effective_attempts"])
	assert.Equal(t, 1, session.CompactionCount())
	assert.Equal(t, usage.PromptTokens, fields["summary_prompt_tokens"])
	assert.Equal(t, usage.CompletionTokens, fields["summary_completion_tokens"])
	assert.Equal(t, usage.TotalTokens, fields["summary_total_tokens"])
	assert.Equal(t, summaryUsageStatus(2, usage.PromptReported, usage.PromptTokens), fields["summary_prompt_status"])
	assert.Equal(t, summaryUsageStatus(2, usage.CompletionReported, usage.CompletionTokens), fields["summary_completion_status"])
	assert.Equal(t, summaryUsageStatus(2, usage.TotalReported, usage.TotalTokens), fields["summary_total_status"])

	logsBefore := logs.Len()
	for range 5 {
		session.FinalizeExecution()
		assert.Equal(t, 1, session.CompactionCount())
		assert.Equal(t, usage, session.SummaryUsage())
	}
	assert.Equal(t, logsBefore, logs.Len(), "getters and repeated finalization must not emit logs")
	assert.Len(t, logs.FilterMessage(eventCompactionTotals).All(), 1, "finalization must emit one totals event")

	t.Run("idle session emits no totals", func(t *testing.T) {
		idleLogger, idleLogs := observedDebugLogger()
		idleHistory, idleLayout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)-1)
		idle, err := NewSession(SessionConfig{
			Limits:      limits,
			Calibration: state,
			Layout:      idleLayout,
			Shape:       RequestShape{},
			Rewriter: rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
				return RewriteResult{}, errors.New("must not run")
			}),
			Logger:   idleLogger,
			Identity: "idle-usage",
			ChatID:   7,
		})
		require.NoError(t, err)
		require.NoError(t, idle.BeforeRequest(t.Context(), &idleHistory))
		assert.Equal(t, SummaryUsage{}, idle.SummaryUsage())
		assert.Equal(t, 0, idle.CompactionCount())
		idle.FinalizeExecution()
		assert.Empty(t, idleLogs.FilterMessage(eventCompactionTotals).All())
		assert.Equal(t, SummaryUsage{}, idle.SummaryUsage())
	})

	t.Run("partial usage matches totals", func(t *testing.T) {
		partialHistory, partialLayout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)+150)
		partialCandidate, partialCandidateLayout := historyAtSafe(t, planner, int64(limits.TargetTokens))
		partialLogger, partialLogs := observedDebugLogger()
		partial, err := NewSession(SessionConfig{
			Limits:      limits,
			Calibration: state,
			Layout:      partialLayout,
			Shape:       RequestShape{},
			Rewriter: rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
				return RewriteResult{
					History:      cloneHistoryForRewrite(partialCandidate),
					Layout:       partialCandidateLayout,
					UnseenStart:  len(partialCandidate),
					SummaryCalls: 2,
					SummaryUsage: SummaryUsage{PromptTokens: 4, TotalTokens: 4},
				}, nil
			}),
			Logger:   partialLogger,
			Identity: "partial-usage",
			ChatID:   7,
		})
		require.NoError(t, err)
		require.NoError(t, partial.BeforeRequest(t.Context(), &partialHistory))
		partial.FinalizeExecution()

		want := SummaryUsage{PromptTokens: 4, TotalTokens: 4}
		assert.Equal(t, want, partial.SummaryUsage())
		partialTotals := partialLogs.FilterMessage(eventCompactionTotals).All()
		require.Len(t, partialTotals, 1)
		partialFields := partialTotals[0].ContextMap()
		assert.Equal(t, want.PromptTokens, partialFields["summary_prompt_tokens"])
		assert.Equal(t, want.CompletionTokens, partialFields["summary_completion_tokens"])
		assert.Equal(t, want.TotalTokens, partialFields["summary_total_tokens"])
		assert.Equal(t, summaryUsageStatus(2, want.PromptReported, want.PromptTokens), partialFields["summary_prompt_status"])
		assert.Equal(t, summaryUsageStatus(2, want.CompletionReported, want.CompletionTokens), partialFields["summary_completion_status"])
		assert.Equal(t, summaryUsageStatus(2, want.TotalReported, want.TotalTokens), partialFields["summary_total_status"])
		assert.Equal(t, "partial", partialFields["summary_prompt_status"])
		assert.Equal(t, "missing", partialFields["summary_completion_status"])
		assert.Equal(t, "partial", partialFields["summary_total_status"])
	})
}

func TestSessionGet_ConcurrentReaders(t *testing.T) {
	t.Run("summary accumulation writer", func(t *testing.T) {
		const calls = 100
		const readers = 4
		session := newSessionForTest(t, sessionTestLimits(t), coldState(), NewMinimalLayout(2), nil)
		perCall := allReportedUsage(7, 3, 10)
		whole := map[SummaryUsage]bool{{}: true}
		for i := 1; i <= calls; i++ {
			whole[allReportedUsage(int64(7*i), int64(3*i), int64(10*i))] = true
		}
		start := make(chan struct{})
		done := make(chan struct{})
		ready := make(chan struct{}, readers)
		bad := make([]string, readers)
		var wg sync.WaitGroup
		for i := range readers {
			wg.Go(func() {
				<-start
				first := true
				for {
					select {
					case <-done:
						return
					default:
					}
					got := session.SummaryUsage()
					if first {
						first = false
						ready <- struct{}{}
					}
					if !whole[got] {
						bad[i] = fmt.Sprintf("torn summary usage: %+v", got)
						return
					}
				}
			})
		}
		close(start)
		for range readers {
			<-ready
		}
		for range calls {
			session.accumulateResult(RewriteResult{SummaryCalls: 1, SummaryUsage: perCall})
		}
		close(done)
		wg.Wait()
		for _, msg := range bad {
			assert.Empty(t, msg)
		}
		assert.Equal(t, allReportedUsage(7*calls, 3*calls, 10*calls), session.SummaryUsage())
	})

	t.Run("committed lifecycle writer", func(t *testing.T) {
		const readers = 4
		limits := sessionTestLimits(t)
		state := coldState()
		planner := mustPlanner(t, limits, state, RequestShape{})
		history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)+150)
		candidate, candidateLayout := historyAtSafe(t, planner, int64(limits.TargetTokens))
		finalUsage := allReportedUsage(15, 6, 21)
		logger, logs := observedDebugLogger()
		started := make(chan struct{})
		release := make(chan struct{})
		rewriter := rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			close(started)
			<-release
			return RewriteResult{
				History:      cloneHistoryForRewrite(candidate),
				Layout:       candidateLayout,
				UnseenStart:  len(candidate),
				SummaryCalls: 1,
				SummaryUsage: finalUsage,
			}, nil
		})
		session, err := NewSession(SessionConfig{
			Limits:      limits,
			Calibration: state,
			Layout:      layout,
			Shape:       RequestShape{},
			Rewriter:    rewriter,
			Logger:      logger,
			Identity:    "concurrent-get",
			ChatID:      7,
		})
		require.NoError(t, err)

		var ownerErr error
		ownerDone := make(chan struct{})
		go func() {
			defer close(ownerDone)
			ownerErr = session.BeforeRequest(t.Context(), &history)
			session.FinalizeExecution()
		}()
		select {
		case <-started:
		case <-time.After(5 * time.Second):
			t.Fatal("rewriter did not start")
		}

		done := make(chan struct{})
		ready := make(chan struct{}, readers)
		bad := make([]string, readers)
		var wg sync.WaitGroup
		for i := range readers {
			wg.Go(func() {
				first := true
				for {
					select {
					case <-done:
						return
					default:
					}
					count := session.CompactionCount()
					usage := session.SummaryUsage()
					if first {
						first = false
						ready <- struct{}{}
					}
					valid := false
					switch count {
					case 0:
						valid = usage == (SummaryUsage{}) || usage == finalUsage
					case 1:
						valid = usage == finalUsage
					}
					if !valid {
						bad[i] = fmt.Sprintf("torn session getters: count=%d usage=%+v", count, usage)
						return
					}
				}
			})
		}
		for range readers {
			<-ready
		}
		close(release)
		<-ownerDone
		close(done)
		wg.Wait()
		for _, msg := range bad {
			assert.Empty(t, msg)
		}
		require.NoError(t, ownerErr)
		assert.Equal(t, 1, session.CompactionCount())
		assert.Equal(t, finalUsage, session.SummaryUsage())
		assert.Len(t, logs.FilterMessage(eventCompactionTotals).All(), 1)
	})
}
