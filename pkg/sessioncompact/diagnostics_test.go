package sessioncompact

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

func observedDebugLogger() (*logging.Logger, *observer.ObservedLogs) {
	core, logs := observer.New(zapcore.DebugLevel)
	return &logging.Logger{SugaredLogger: zap.New(core).Sugar()}, logs
}

func observedLogsContain(logs *observer.ObservedLogs, canaries ...string) bool {
	for _, entry := range logs.All() {
		var sb strings.Builder
		sb.WriteString(entry.Message)
		for _, field := range entry.Context {
			fmt.Fprintf(&sb, " %s=%v", field.Key, field.Interface)
		}
		text := sb.String()
		for _, canary := range canaries {
			if strings.Contains(text, canary) {
				return true
			}
		}
	}
	return false
}

func finalAnswerModel(text string) *recordingSessionModel {
	return &recordingSessionModel{replies: []scriptedReply{{
		response: textContentResponse(text),
	}}}
}

func TestSessionDiagnostics_ObservationLogsPriorForecastAndUsageDistinction(t *testing.T) {
	limits := sessionTestLimits(t)
	layout := NewMinimalLayout(2)
	history := []llms.MessageContent{sys("SYSTEM"), human("TASK")}
	logger, logs := observedDebugLogger()
	session, err := NewSession(SessionConfig{
		Limits:      limits,
		Calibration: coldState(),
		Layout:      layout,
		Shape:       RequestShape{},
		Logger:      logger,
		Identity:    "observation",
		ChatID:      7,
	})
	require.NoError(t, err)

	observe := func(info map[string]any) map[string]any {
		t.Helper()
		require.NoError(t, session.BeforeRequest(t.Context(), &history))
		prior := session.pending.forecast
		require.NoError(t, session.ObserveResponse(t.Context(), lightweight.ResponseObservation{
			SubmittedLen:   len(history),
			GenerationInfo: info,
		}))
		entries := logs.FilterMessage(eventCompactionObservation).All()
		require.NotEmpty(t, entries)
		fields := entries[len(entries)-1].ContextMap()
		assert.Equal(t, prior.SafeTokens, fields["forecast_safe_tokens"], "the pre-update forecast must be reported")
		assert.Equal(t, prior.CentralTokens, fields["forecast_central_tokens"])
		return fields
	}

	missing := observe(nil)
	assert.Equal(t, "missing", missing["outcome"])
	assert.Equal(t, "usage_missing", missing["sample_reason"])
	assert.Equal(t, false, missing["pre_has_anchor"])
	assert.Equal(t, false, missing["usage_present"])
	assert.Equal(t, false, missing["prompt_valid"])
	assert.Equal(t, int64(0), missing["actual_prompt_tokens"])
	_, hasError := missing["actual_minus_predicted_tokens"]
	assert.False(t, hasError, "missing usage must not report a comparison error")

	zero := observe(map[string]any{"PromptTokens": 0})
	assert.Equal(t, "invalid", zero["outcome"])
	assert.Equal(t, "usage_invalid", zero["sample_reason"])
	assert.Equal(t, true, zero["usage_present"], "a present zero-prompt usage map is not missing usage")
	assert.Equal(t, false, zero["prompt_valid"])
	assert.Equal(t, int64(0), zero["actual_prompt_tokens"])
	assert.Equal(t, "prompt_tokens", zero["usage_source"])

	derived := observe(map[string]any{"TotalTokens": 120, "CompletionTokens": 40})
	assert.Equal(t, "total_minus_completion", derived["usage_source"])
	assert.Equal(t, true, derived["usage_present"])
	assert.Equal(t, true, derived["prompt_valid"])
	assert.Equal(t, int64(80), derived["actual_prompt_tokens"])
	assert.Equal(t, "anchor", derived["outcome"])
	assert.Equal(t, "initial_anchor", derived["sample_reason"])
	assert.Equal(t, false, derived["pre_has_anchor"])
	assert.Equal(t, int64(0), derived["pre_anchor_bytes"])
	assert.Equal(t, int64(0), derived["pre_anchor_tokens"])
	assert.Equal(t, true, derived["sample_accepted"])
	_, hasComparison := derived["actual_minus_predicted_tokens"]
	assert.True(t, hasComparison)
	_, hasRelative := derived["relative_prediction_error"]
	assert.True(t, hasRelative, "relative error requires a positive predicted denominator")
	assert.NotZero(t, derived["pre_density"])
	assert.NotZero(t, derived["density"])
	assert.NotZero(t, derived["variance"])
	assert.Equal(t, int64(limits.InputLimitTokens), derived["input_limit_tokens"])

	direct := observe(map[string]any{"PromptTokens": 80})
	assert.Equal(t, "prompt_tokens", direct["usage_source"])
	assert.Equal(t, true, direct["prompt_valid"])
	assert.Equal(t, int64(80), direct["actual_prompt_tokens"])
	assert.Equal(t, "anchor", direct["outcome"])
	assert.Equal(t, "anchor_refresh", direct["sample_reason"])
	assert.Equal(t, true, direct["pre_has_anchor"])
	assert.Equal(t, int64(80), direct["pre_anchor_tokens"])
	assert.Greater(t, direct["pre_anchor_bytes"], int64(0))
	assert.NotZero(t, direct["uncertainty_stddev"])
}

func TestSessionDiagnostics_AttemptReportsAndSingleTotals(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)+150)
	candidate, candidateLayout := historyAtSafe(t, planner, int64(limits.TargetTokens))
	result := RewriteResult{
		History:          candidate,
		Layout:           candidateLayout,
		UnseenStart:      len(candidate),
		SummaryCalls:     2,
		FallbackAttempts: 1,
		ResultFiles:      1,
		ArchivedMessages: 3,
		RetainedMessages: len(candidate),
		SummaryBytes:     42,
		SummaryBackend:   "session",
		SummarySource:    "session",
		SummaryUsage: SummaryUsage{
			PromptTokens:       15,
			CompletionTokens:   6,
			TotalTokens:        21,
			PromptReported:     true,
			CompletionReported: true,
			TotalReported:      true,
		},
	}
	logger, logs := observedDebugLogger()
	session, err := NewSession(SessionConfig{
		Limits:      limits,
		Calibration: state,
		Layout:      layout,
		Shape:       RequestShape{},
		Rewriter: rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			out := result
			out.History = cloneHistoryForRewrite(candidate)
			return out, nil
		}),
		Logger:   logger,
		Identity: "success",
		ChatID:   7,
	})
	require.NoError(t, err)
	ag := lightweight.New(
		finalAnswerModel("done"),
		&testToolExecutor{},
		lightweight.WithSessionCompactor(session),
		lightweight.WithLogger(logger),
	)
	resp, err := ag.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.Equal(t, "done", resp.Choices[0].Content)
	session.FinalizeExecution()

	started := logs.FilterMessage(eventCompactionStarted).All()
	require.Len(t, started, 1)
	decisionFields := started[0].ContextMap()
	assert.Equal(t, int64(limits.EffectiveTriggerTokens), decisionFields["effective_trigger_tokens"])
	assert.Equal(t, int64(limits.TargetTokens), decisionFields["target_tokens"])
	assert.Equal(t, int64(limits.InputLimitTokens), decisionFields["input_limit_tokens"])
	assert.Equal(t, int64(limits.ReserveTokens), decisionFields["reserve_tokens"])
	assert.Equal(t, "effective_trigger", decisionFields["trigger_source"])
	assert.Equal(t, int64(1), decisionFields["attempt"])
	assert.NotContains(t, decisionFields, "outcome")
	assert.Contains(t, decisionFields, "plan_outcome")

	committed := logs.FilterMessage(eventCompactionCommitted).All()
	require.Len(t, committed, 1)
	committedFields := committed[0].ContextMap()
	assert.Equal(t, "committed", committedFields["attempt_outcome"])
	assert.Equal(t, int64(15), committedFields["summary_prompt_tokens"])
	assert.Equal(t, int64(6), committedFields["summary_completion_tokens"])
	assert.Equal(t, int64(21), committedFields["summary_total_tokens"])
	assert.Equal(t, "complete", committedFields["summary_prompt_status"])
	assert.Equal(t, "complete", committedFields["summary_completion_status"])
	assert.Equal(t, "complete", committedFields["summary_total_status"])
	assert.Equal(t, int64(1), committedFields["fallback_attempts"])
	assert.Equal(t, int64(1), committedFields["result_files"])
	assert.Equal(t, int64(42), committedFields["summary_size_bytes"])
	assert.Equal(t, "session", committedFields["summary_backend"])
	assert.Equal(t, true, committedFields["attempt_effective"])
	assert.Equal(t, int64(1), committedFields["attempt"])
	assert.Equal(t, true, committedFields["target_reached"])
	assert.NotContains(t, committedFields, "outcome")
	assert.Empty(t, logs.FilterMessage("session compaction missed target").All())

	totals := logs.FilterMessage(eventCompactionTotals).All()
	require.Len(t, totals, 1, "finalization must emit exactly one totals event")
	fields := totals[0].ContextMap()
	assert.Equal(t, int64(1), fields["attempts"])
	assert.Equal(t, int64(1), fields["effective_attempts"])
	assert.Equal(t, int64(0), fields["ineffective_attempts"])
	assert.Equal(t, int64(0), fields["deferred_attempts"])
	assert.Equal(t, int64(2), fields["summary_calls"])
	assert.Equal(t, int64(1), fields["fallback_attempts"])
	assert.Equal(t, int64(1), fields["result_files"])
	assert.Equal(t, int64(15), fields["summary_prompt_tokens"])
	assert.Equal(t, int64(6), fields["summary_completion_tokens"])
	assert.Equal(t, int64(21), fields["summary_total_tokens"])
	assert.Equal(t, "complete", fields["summary_prompt_status"])
	assert.Equal(t, "complete", fields["summary_completion_status"])
	assert.Equal(t, "complete", fields["summary_total_status"])
	assert.GreaterOrEqual(t, fields["elapsed_ms"], int64(0))
	assert.Equal(t, "success", fields["session_id"])
}

func TestSessionDiagnostics_NoTotalsWhenIdle(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)-1)
	logger, logs := observedDebugLogger()
	session, err := NewSession(SessionConfig{
		Limits:      limits,
		Calibration: state,
		Layout:      layout,
		Shape:       RequestShape{},
		Rewriter: rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			return RewriteResult{}, errors.New("must not run")
		}),
		Logger:   logger,
		Identity: "idle",
		ChatID:   7,
	})
	require.NoError(t, err)
	ag := lightweight.New(
		finalAnswerModel("done"),
		&testToolExecutor{},
		lightweight.WithSessionCompactor(session),
	)
	_, err = ag.Execute(t.Context(), &history)
	require.NoError(t, err)
	assert.Empty(t, logs.FilterMessage(eventCompactionTotals).All(), "a session without compaction activity emits no totals event")
}

func TestSessionDiagnostics_TerminalErrorAndCancellationStillEmitTotals(t *testing.T) {
	const secretCanary = "SECRET-TOKEN-CANARY-9e1a"
	const payloadCanary = "PAYLOAD-CONTENT-CANARY-4c22"
	limits := sessionTestLimits(t)
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})

	cases := []struct {
		name         string
		rewrite      func(context.Context) (RewriteResult, error)
		wantTerminal string
		wantOutcome  string
		wantErr      error
	}{
		{
			name: "storage error containing canary",
			rewrite: func(context.Context) (RewriteResult, error) {
				return RewriteResult{
					SummaryCalls: 1,
					SummaryUsage: SummaryUsage{},
				}, fmt.Errorf(
					"provider error %s prompt %s: %w",
					secretCanary, payloadCanary, lightweight.ErrCompactionStorageFailed,
				)
			},
			wantTerminal: "storage_failure",
			wantOutcome:  "terminal_failure",
			wantErr:      lightweight.ErrCompactionStorageFailed,
		},
		{
			name: "cancellation during rewrite",
			rewrite: func(context.Context) (RewriteResult, error) {
				return RewriteResult{
					SummaryCalls: 1,
					SummaryUsage: SummaryUsage{
						PromptTokens: 9, CompletionTokens: 3, TotalTokens: 12,
						PromptReported: true, CompletionReported: true, TotalReported: true,
					},
				}, nil
			},
			wantTerminal: "cancellation",
			wantOutcome:  "canceled",
			wantErr:      context.Canceled,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)+150)
			logger, logs := observedDebugLogger()
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			session, err := NewSession(SessionConfig{
				Limits:      limits,
				Calibration: state,
				Layout:      layout,
				Shape:       RequestShape{},
				Rewriter: rewriteFunc(func(_ context.Context, _ RewriteInput) (RewriteResult, error) {
					if tc.wantErr == context.Canceled {
						cancel()
					}
					return tc.rewrite(ctx)
				}),
				Logger:   logger,
				Identity: "terminal",
				ChatID:   7,
			})
			require.NoError(t, err)
			ag := lightweight.New(
				finalAnswerModel("must not run"),
				&testToolExecutor{},
				lightweight.WithSessionCompactor(session),
				lightweight.WithLogger(logger),
			)
			_, err = ag.Execute(ctx, &history)
			require.Error(t, err)
			assert.ErrorIs(t, err, tc.wantErr)
			assert.NotContains(t, err.Error(), secretCanary)
			assert.NotContains(t, err.Error(), payloadCanary)
			assert.False(t, observedLogsContain(logs, secretCanary, payloadCanary),
				"logs at every level must not contain raw errors or payloads")

			results := logs.FilterMessage(eventCompactionAttemptResult).All()
			require.Len(t, results, 1)
			resultFields := results[0].ContextMap()
			assert.Equal(t, tc.wantOutcome, resultFields["attempt_outcome"])
			assert.Equal(t, tc.wantTerminal, resultFields["reason"])
			assert.Equal(t, int64(1), resultFields["attempt"])

			terminated := logs.FilterMessage(eventCompactionTerminated).All()
			require.Len(t, terminated, 1)
			assert.Equal(t, tc.wantTerminal, terminated[0].ContextMap()["terminal_reason"])
			assert.Equal(t, tc.wantTerminal, terminated[0].ContextMap()["error_category"])
			assert.Equal(t, int64(1), terminated[0].ContextMap()["attempt"])

			totals := logs.FilterMessage(eventCompactionTotals).All()
			require.Len(t, totals, 1)
			fields := totals[0].ContextMap()
			assert.Equal(t, tc.wantTerminal, fields["terminal_reason"])
			assert.Equal(t, int64(1), fields["attempts"])
			assert.Equal(t, int64(1), fields["summary_calls"])
			if tc.wantOutcome == "terminal_failure" {
				assert.Equal(t, "missing", fields["summary_prompt_status"])
			} else {
				assert.Equal(t, int64(9), fields["summary_prompt_tokens"])
				assert.Equal(t, "complete", fields["summary_prompt_status"])
			}
		})
	}
}

func TestSessionDiagnostics_ConcurrentSessionsAreIsolated(t *testing.T) {
	const sessions = 4
	limits := sessionTestLimits(t)
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	logger, logs := observedDebugLogger()

	var wg sync.WaitGroup
	errCh := make(chan error, sessions)
	histories := make([][]llms.MessageContent, sessions)
	layouts := make([]Layout, sessions)
	candidates := make([][]llms.MessageContent, sessions)
	candidateLayouts := make([]Layout, sessions)
	for i := range sessions {
		histories[i], layouts[i] = historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)+150)
		candidates[i], candidateLayouts[i] = historyAtSafe(t, planner, int64(limits.TargetTokens))
	}
	for i := range sessions {
		wg.Add(1)
		go func(id int) {
			defer wg.Done()
			candidate := candidates[id]
			candidateLayout := candidateLayouts[id]
			session, err := NewSession(SessionConfig{
				Limits:      limits,
				Calibration: state,
				Layout:      layouts[id],
				Shape:       RequestShape{},
				Rewriter: rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
					return RewriteResult{
						History:      cloneHistoryForRewrite(candidate),
						Layout:       candidateLayout,
						UnseenStart:  len(candidate),
						SummaryCalls: id + 1,
						SummaryUsage: SummaryUsage{
							PromptTokens:       int64((id + 1) * 10),
							CompletionTokens:   int64((id + 1) * 2),
							TotalTokens:        int64((id + 1) * 12),
							PromptReported:     true,
							CompletionReported: true,
							TotalReported:      true,
						},
					}, nil
				}),
				Logger:   logger,
				Identity: fmt.Sprintf("concurrent-%d", id),
				ChatID:   int64(100 + id),
			})
			if err != nil {
				errCh <- err
				return
			}
			ag := lightweight.New(
				finalAnswerModel("done"),
				&testToolExecutor{},
				lightweight.WithSessionCompactor(session),
			)
			if _, err := ag.Execute(t.Context(), &histories[id]); err != nil {
				errCh <- err
			}
		}(i)
	}
	wg.Wait()
	close(errCh)
	for err := range errCh {
		require.NoError(t, err)
	}

	totals := logs.FilterMessage(eventCompactionTotals).All()
	require.Len(t, totals, sessions)
	seen := make(map[string]int, sessions)
	for _, entry := range totals {
		fields := entry.ContextMap()
		id, ok := fields["session_id"].(string)
		require.True(t, ok)
		seen[id]++
		assert.Equal(t, int64(1), fields["attempts"])
	}
	for i := range sessions {
		id := fmt.Sprintf("concurrent-%d", i)
		assert.Equal(t, 1, seen[id], "session %s must emit exactly one isolated totals event", id)
	}
}

func TestSessionDiagnostics_CancellationAfterActivityRecordsTerminalReason(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)+150)
	candidate, candidateLayout := historyAtSafe(t, planner, int64(limits.TargetTokens))
	logger, logs := observedDebugLogger()
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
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
				SummaryCalls: 1,
			}, nil
		}),
		Logger:   logger,
		Identity: "cancel-after-activity",
		ChatID:   7,
	})
	require.NoError(t, err)
	require.NoError(t, session.BeforeRequest(ctx, &history))
	cancel()
	err = session.BeforeRequest(ctx, &history)
	require.ErrorIs(t, err, context.Canceled)
	session.FinalizeExecution()

	terminated := logs.FilterMessage(eventCompactionTerminated).All()
	require.Len(t, terminated, 1)
	assert.Equal(t, "cancellation", terminated[0].ContextMap()["terminal_reason"])
	totals := logs.FilterMessage(eventCompactionTotals).All()
	require.Len(t, totals, 1)
	fields := totals[0].ContextMap()
	assert.Equal(t, "cancellation", fields["terminal_reason"])
	assert.Equal(t, int64(1), fields["attempts"])
	assert.Equal(t, "committed", fields["last_outcome"])
}

func TestSessionDiagnostics_SampleRejectionCauseIsDerivable(t *testing.T) {
	limits := sessionTestLimits(t)
	logger, logs := observedDebugLogger()
	session, err := NewSession(SessionConfig{
		Limits:      limits,
		Calibration: fixedDensityState(0.5),
		Layout:      NewMinimalLayout(2),
		Shape:       RequestShape{},
		Logger:      logger,
		Identity:    "sample-reason",
		ChatID:      7,
	})
	require.NoError(t, err)
	history := []llms.MessageContent{sys("S"), human(strings.Repeat("a", 100))}

	lastObservation := func() map[string]any {
		t.Helper()
		entries := logs.FilterMessage(eventCompactionObservation).All()
		require.NotEmpty(t, entries)
		return entries[len(entries)-1].ContextMap()
	}
	observe := func(promptTokens int64) map[string]any {
		t.Helper()
		require.NoError(t, session.ObserveResponse(t.Context(), lightweight.ResponseObservation{
			SubmittedLen:   len(history),
			GenerationInfo: map[string]any{"PromptTokens": promptTokens},
		}))
		return lastObservation()
	}

	require.NoError(t, session.BeforeRequest(t.Context(), &history))
	firstPrompt := int64(float64(session.pending.size.TotalBytes) * 0.5)
	if firstPrompt < 1 {
		firstPrompt = 1
	}
	first := observe(firstPrompt)
	assert.Equal(t, "anchor", first["outcome"])
	assert.Equal(t, "initial_anchor", first["sample_reason"])
	firstAnchor := session.estimator.State()

	history[1] = human(strings.Repeat("a", 500))
	require.NoError(t, session.BeforeRequest(t.Context(), &history))
	require.GreaterOrEqual(t, session.pending.size.TotalBytes-firstAnchor.AnchorBytes, int64(256))
	second := observe(firstAnchor.AnchorTokens)
	assert.Equal(t, "sample_rejected", second["outcome"])
	assert.Equal(t, "non_positive_prompt_delta", second["sample_reason"])
	assert.Equal(t, firstAnchor.AnchorBytes, second["pre_anchor_bytes"])
	assert.Equal(t, firstAnchor.AnchorTokens, second["pre_anchor_tokens"])
	secondAnchor := session.estimator.State()

	history[1] = human(strings.Repeat("a", 850))
	require.NoError(t, session.BeforeRequest(t.Context(), &history))
	deltaBytes := session.pending.size.TotalBytes - secondAnchor.AnchorBytes
	require.GreaterOrEqual(t, deltaBytes, int64(256))
	thirdPrompt := secondAnchor.AnchorTokens + 2*deltaBytes + 1
	require.LessOrEqual(t, float64(thirdPrompt), 2*float64(session.pending.size.TotalBytes))
	third := observe(thirdPrompt)
	assert.Equal(t, "sample_rejected", third["outcome"])
	assert.Equal(t, "implausible_density", third["sample_reason"])
	assert.Equal(t, secondAnchor.AnchorBytes, third["pre_anchor_bytes"])
	assert.Equal(t, secondAnchor.AnchorTokens, third["pre_anchor_tokens"])
}

func TestSessionDiagnostics_MissedTargetWarnsWithActualTargetField(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	planner := mustPlanner(t, limits, state, RequestShape{})
	history, layout := historyAtSafe(t, planner, int64(limits.EffectiveTriggerTokens)+150)
	candidate, candidateLayout := historyAtSafe(t, planner, int64(limits.TargetTokens)+10)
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
				SummaryCalls: 1,
			}, nil
		}),
		Logger:   logger,
		Identity: "missed-target",
		ChatID:   7,
	})
	require.NoError(t, err)
	ag := lightweight.New(
		finalAnswerModel("done"),
		&testToolExecutor{},
		lightweight.WithSessionCompactor(session),
		lightweight.WithLogger(logger),
	)
	_, err = ag.Execute(t.Context(), &history)
	require.NoError(t, err)

	committed := logs.FilterMessage(eventCompactionCommitted).All()
	require.Len(t, committed, 1)
	committedFields := committed[0].ContextMap()
	assert.Equal(t, false, committedFields["target_reached"])
	assert.Equal(t, int64(1), committedFields["attempt"])

	warnings := logs.FilterMessage("session compaction missed target").All()
	require.Len(t, warnings, 1)
	warningFields := warnings[0].ContextMap()
	assert.Equal(t, false, warningFields["target_reached"])
	assert.Equal(t, "missed_target", warningFields["reason"])
	assert.Equal(t, int64(1), warningFields["attempt"])
}

func TestSessionDiagnostics_PartialSummaryUsageStatus(t *testing.T) {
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
				SummaryUsage: SummaryUsage{
					PromptTokens: 4,
					TotalTokens:  4,
				},
			}, nil
		}),
		Logger:   logger,
		Identity: "partial",
		ChatID:   7,
	})
	require.NoError(t, err)
	require.NoError(t, session.BeforeRequest(t.Context(), &history))
	session.FinalizeExecution()

	committed := logs.FilterMessage(eventCompactionCommitted).All()
	require.Len(t, committed, 1)
	committedFields := committed[0].ContextMap()
	assert.Equal(t, int64(1), committedFields["attempt"])
	assert.Equal(t, "partial", committedFields["summary_prompt_status"])
	assert.Equal(t, "missing", committedFields["summary_completion_status"])
	assert.Equal(t, "partial", committedFields["summary_total_status"])

	totals := logs.FilterMessage(eventCompactionTotals).All()
	require.Len(t, totals, 1)
	fields := totals[0].ContextMap()
	assert.Equal(t, int64(2), fields["summary_calls"])
	assert.Equal(t, int64(4), fields["summary_prompt_tokens"])
	assert.Equal(t, int64(4), fields["summary_total_tokens"])
	assert.Equal(t, "partial", fields["summary_prompt_status"])
	assert.Equal(t, "missing", fields["summary_completion_status"])
	assert.Equal(t, "partial", fields["summary_total_status"])
}

func TestSessionDiagnostics_BudgetExhaustedDoesNotWarnIneffective(t *testing.T) {
	limits := sessionTestLimits(t)
	state := fixedDensityState(0.45)
	planner := mustPlanner(t, limits, state, RequestShape{})
	history, layout := historyAtSafe(t, planner, int64(limits.InputLimitTokens)+300)
	logger, logs := observedDebugLogger()
	session, err := NewSession(SessionConfig{
		Limits:      limits,
		Calibration: state,
		Layout:      layout,
		Shape:       RequestShape{},
		Rewriter: rewriteFunc(func(context.Context, RewriteInput) (RewriteResult, error) {
			return RewriteResult{}, nil
		}),
		Logger:   logger,
		Identity: "budget-warn",
		ChatID:   7,
	})
	require.NoError(t, err)
	session.coldStart = false
	err = session.BeforeRequest(t.Context(), &history)
	require.ErrorIs(t, err, lightweight.ErrMandatoryBudgetExceeded)
	assert.Empty(t, logs.FilterMessage("session compaction attempt ineffective; history left untouched").All(),
		"budget impossibility must not emit the ineffective-attempt warning")
	results := logs.FilterMessage(eventCompactionAttemptResult).All()
	require.Len(t, results, 1)
	assert.Equal(t, "budget_exhausted", results[0].ContextMap()["attempt_outcome"])
}
