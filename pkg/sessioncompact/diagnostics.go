package sessioncompact

import (
	"fmt"
	"math"
	"time"

	"github.com/hornwind/tg-harness/pkg/contextestimator"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

const (
	eventCompactionDecision      = "session compaction decision"
	eventCompactionStarted       = "session compaction started"
	eventCompactionCommitted     = "session compaction committed"
	eventCompactionAttemptResult = "session compaction attempt result"
	eventCompactionObservation   = "session compaction observation"
	eventCompactionTerminated    = "session compaction terminated"
	eventCompactionTotals        = "session compaction totals"
)

func triggerSource(plan Plan) string {
	if !plan.FitsInputLimit {
		return "input_limit"
	}
	if plan.Triggered {
		return "effective_trigger"
	}
	return "none"
}

func (s *Session) limitsFields(log *logging.Logger) *logging.Logger {
	return log.
		WithInt("context_tokens", s.limits.ContextTokens).
		WithInt("target_tokens", s.limits.TargetTokens).
		WithInt("trigger_tokens", s.limits.TriggerTokens).
		WithInt("effective_trigger_tokens", s.limits.EffectiveTriggerTokens).
		WithInt("input_limit_tokens", s.limits.InputLimitTokens).
		WithInt("reserve_tokens", s.limits.ReserveTokens).
		WithString("reserve_source", string(s.limits.ReserveSource))
}

func projectionFields(log *logging.Logger, prefix string, projection Projection) *logging.Logger {
	return log.
		WithInt64(fmt.Sprintf("%s_safe_tokens", prefix), projection.Forecast.SafeTokens).
		WithFloat64(fmt.Sprintf("%s_central_tokens", prefix), projection.Forecast.CentralTokens).
		WithFloat64(fmt.Sprintf("%s_margin_tokens", prefix), projection.Forecast.MarginTokens).
		WithInt64(fmt.Sprintf("%s_total_bytes", prefix), projection.TotalBytes).
		WithInt64(fmt.Sprintf("%s_protected_bytes", prefix), projection.ProtectedBytes)
}

func (s *Session) logDecision(plan Plan, historyLen int, suppressed, canAttempt bool, reason string) {
	state := s.estimator.State()
	log := s.limitsFields(s.log()).
		WithString("plan_outcome", string(plan.Outcome)).
		WithString("blocker", string(plan.Blocker)).
		WithString("trigger_source", triggerSource(plan)).
		WithBool("triggered", plan.Triggered).
		WithBool("fits_input_limit", plan.FitsInputLimit).
		WithBool("suppressed", suppressed).
		WithBool("can_attempt", canAttempt).
		WithInt("history_length", historyLen).
		WithInt("unseen_start", s.unseenStart).
		WithFloat64("density", state.Density).
		WithFloat64("variance", state.Variance).
		WithBool("has_anchor", state.HasAnchor)
	log = projectionFields(log, "before", plan.Before)
	if reason != "" {
		log = log.WithString("reason", reason)
	}
	log.Debug(eventCompactionDecision)
}

func (s *Session) logAttemptStarted(plan Plan, historyLen int) {
	state := s.estimator.State()
	log := s.limitsFields(s.log()).
		WithString("plan_outcome", string(plan.Outcome)).
		WithString("blocker", string(plan.Blocker)).
		WithString("trigger_source", triggerSource(plan)).
		WithBool("triggered", plan.Triggered).
		WithBool("fits_input_limit", plan.FitsInputLimit).
		WithInt("attempt", s.attempts).
		WithInt("history_length", historyLen).
		WithInt("unseen_start", s.unseenStart).
		WithInt("region_count", len(plan.Regions)).
		WithInt("ineffective_streak", s.ineffective).
		WithFloat64("density", state.Density).
		WithFloat64("variance", state.Variance).
		WithBool("has_anchor", state.HasAnchor)
	var removedTokens, summaryBudgetTokens, replacementBytes int64
	for _, region := range plan.Regions {
		removedTokens += region.RemovedTokens
		summaryBudgetTokens += region.SummaryBudgetTokens
		replacementBytes += region.ReplacementBytes
	}
	log = log.
		WithInt64("planned_removed_tokens", removedTokens).
		WithInt64("planned_summary_budget_tokens", summaryBudgetTokens).
		WithInt64("planned_replacement_bytes", replacementBytes)
	log = projectionFields(log, "before", plan.Before)
	log = projectionFields(log, "planned", plan.Planned)
	log.Info(eventCompactionStarted)
}

func (s *Session) attemptResultLogger(
	plan Plan,
	attemptOutcome, reason string,
	historyLen int,
	result RewriteResult,
	elapsed time.Duration,
	after *Projection,
	targetReached *bool,
) *logging.Logger {
	log := s.limitsFields(s.log()).
		WithString("plan_outcome", string(plan.Outcome)).
		WithString("attempt_outcome", attemptOutcome).
		WithString("blocker", string(plan.Blocker)).
		WithString("trigger_source", triggerSource(plan)).
		WithInt("attempt", s.attempts).
		WithInt("history_length", historyLen).
		WithInt("ineffective_streak", s.ineffective).
		WithBool("attempt_effective", attemptOutcome == "committed").
		WithInt("summary_calls", result.SummaryCalls).
		WithInt("fallback_attempts", result.FallbackAttempts).
		WithInt("result_files", result.ResultFiles).
		WithInt("archived_messages", result.ArchivedMessages).
		WithInt("retained_messages", result.RetainedMessages).
		WithInt64("summary_size_bytes", result.SummaryBytes).
		WithString("summary_backend", result.SummaryBackend).
		WithString("summary_source", result.SummarySource).
		WithInt64("summary_prompt_tokens", result.SummaryUsage.PromptTokens).
		WithInt64("summary_completion_tokens", result.SummaryUsage.CompletionTokens).
		WithInt64("summary_total_tokens", result.SummaryUsage.TotalTokens).
		WithString("summary_prompt_status", attemptUsageStatus(result.SummaryCalls, result.SummaryUsage.PromptReported, result.SummaryUsage.PromptTokens)).
		WithString("summary_completion_status", attemptUsageStatus(result.SummaryCalls, result.SummaryUsage.CompletionReported, result.SummaryUsage.CompletionTokens)).
		WithString("summary_total_status", attemptUsageStatus(result.SummaryCalls, result.SummaryUsage.TotalReported, result.SummaryUsage.TotalTokens)).
		WithInt64("duration_ms", elapsed.Milliseconds())
	if reason != "" {
		log = log.WithString("reason", reason)
	}
	if targetReached != nil {
		log = log.WithBool("target_reached", *targetReached)
	}
	log = projectionFields(log, "before", plan.Before)
	if after != nil {
		log = projectionFields(log, "after", *after)
		log = log.WithInt64("released_tokens", plan.Before.Forecast.SafeTokens-after.Forecast.SafeTokens)
	}
	return log
}

func attemptUsageStatus(calls int, reported bool, tokens int64) string {
	if calls == 0 {
		return "missing"
	}
	if reported {
		return "complete"
	}
	if tokens > 0 {
		return "partial"
	}
	return "missing"
}

func (s *Session) logAttemptResult(
	plan Plan,
	attemptOutcome, reason string,
	historyLen int,
	result RewriteResult,
	elapsed time.Duration,
	after *Projection,
	targetReached *bool,
) {
	s.lastOutcome = attemptOutcome
	s.attemptResultLogger(plan, attemptOutcome, reason, historyLen, result, elapsed, after, targetReached).
		Info(eventCompactionAttemptResult)
}

func (s *Session) logTerminated(reason string, cause error) {
	s.terminalReason = reason
	log := s.log().
		WithString("terminal_reason", reason).
		WithString("attempt_outcome", "terminal_failure").
		WithInt("attempt", s.attempts).
		WithInt("attempts", s.attempts)
	if cause != nil {
		log = log.WithString("error_category", lightweight.SafeErrorCategory(cause))
	}
	if reason == "cancellation" {
		log.Info(eventCompactionTerminated)
		return
	}
	log.Error(eventCompactionTerminated)
}

func (s *Session) accumulateResult(result RewriteResult) {
	s.statsMu.Lock()
	defer s.statsMu.Unlock()
	s.summaryCalls += result.SummaryCalls
	s.fallbackAttempts += result.FallbackAttempts
	s.resultFiles += result.ResultFiles
	if result.SummaryCalls == 0 {
		return
	}
	if !s.summaryUsageSeen {
		s.summaryPromptComplete = true
		s.summaryCompletionComplete = true
		s.summaryTotalComplete = true
		s.summaryUsageSeen = true
	}
	s.summaryPromptTokens += result.SummaryUsage.PromptTokens
	s.summaryCompletionTokens += result.SummaryUsage.CompletionTokens
	s.summaryTotalTokens += result.SummaryUsage.TotalTokens
	if !result.SummaryUsage.PromptReported {
		s.summaryPromptComplete = false
	}
	if !result.SummaryUsage.CompletionReported {
		s.summaryCompletionComplete = false
	}
	if !result.SummaryUsage.TotalReported {
		s.summaryTotalComplete = false
	}
}

// FinalizeExecution emits one INFO totals event when this session performed
// at least one compaction attempt. It is invoked by the working execution
// owner at execution completion, including error and cancellation paths.
func (s *Session) FinalizeExecution() {
	s.finalizeOnce.Do(func() {
		if s.attempts == 0 {
			return
		}
		// elapsed_ms is the accumulated rewrite duration; session_elapsed_ms
		// spans session creation to finalization including model/tool time.
		log := s.limitsFields(s.log()).
			WithInt("attempts", s.attempts).
			WithInt("effective_attempts", s.effectiveAttempts).
			WithInt("ineffective_attempts", s.ineffectiveAttempts).
			WithInt("deferred_attempts", s.deferredAttempts).
			WithInt("summary_calls", s.summaryCalls).
			WithInt("fallback_attempts", s.fallbackAttempts).
			WithInt("result_files", s.resultFiles).
			WithInt64("elapsed_ms", s.attemptElapsed.Milliseconds()).
			WithInt64("session_elapsed_ms", time.Since(s.createdAt).Milliseconds()).
			WithInt64("summary_prompt_tokens", s.summaryPromptTokens).
			WithInt64("summary_completion_tokens", s.summaryCompletionTokens).
			WithInt64("summary_total_tokens", s.summaryTotalTokens).
			WithString("summary_prompt_status", summaryUsageStatus(s.summaryCalls, s.summaryPromptComplete, s.summaryPromptTokens)).
			WithString("summary_completion_status", summaryUsageStatus(s.summaryCalls, s.summaryCompletionComplete, s.summaryCompletionTokens)).
			WithString("summary_total_status", summaryUsageStatus(s.summaryCalls, s.summaryTotalComplete, s.summaryTotalTokens))
		if s.lastOutcome != "" {
			log = log.WithString("last_outcome", s.lastOutcome)
		}
		if s.terminalReason != "" {
			log = log.WithString("terminal_reason", s.terminalReason)
		}
		log.Info(eventCompactionTotals)
	})
}

func summaryUsageStatus(calls int, complete bool, tokens int64) string {
	if calls == 0 {
		return "missing"
	}
	if complete {
		return "complete"
	}
	if tokens > 0 {
		return "partial"
	}
	return "missing"
}

func usageSource(info map[string]any) (string, bool) {
	if len(info) == 0 {
		return "missing", false
	}
	if _, ok := info["PromptTokens"]; ok {
		return "prompt_tokens", true
	}
	if _, ok := info["TotalTokens"]; ok {
		if _, completion := info["CompletionTokens"]; completion {
			return "total_minus_completion", true
		}
	}
	return "unrecognized_usage_fields", true
}

func observationSampleReason(result contextestimator.ObservationResult, preState contextestimator.State) string {
	switch result.Outcome {
	case contextestimator.OutcomeMissing:
		return "usage_missing"
	case contextestimator.OutcomeInvalid:
		return "usage_invalid"
	case contextestimator.OutcomeSampleRejected:
		if result.PromptTokens-preState.AnchorTokens <= 0 {
			return "non_positive_prompt_delta"
		}
		return "implausible_density"
	case contextestimator.OutcomeAnchor:
		if !preState.HasAnchor {
			return "initial_anchor"
		}
		return "anchor_refresh"
	case contextestimator.OutcomeTrained:
		return "density_trained"
	default:
		return "unknown"
	}
}

func (s *Session) logObservation(
	observation lightweight.ResponseObservation,
	preState contextestimator.State,
	postState contextestimator.State,
	priorForecast contextestimator.Forecast,
	result contextestimator.ObservationResult,
) {
	source, usagePresent := usageSource(observation.GenerationInfo)
	predicted := priorForecast
	diagnostic := result.Diagnostic
	if diagnostic != nil {
		predicted = diagnostic.Forecast
	}
	log := s.limitsFields(s.log()).
		WithString("outcome", result.Outcome.String()).
		WithString("sample_reason", observationSampleReason(result, preState)).
		WithBool("sample_accepted", result.Outcome == contextestimator.OutcomeAnchor || result.Outcome == contextestimator.OutcomeTrained).
		WithString("usage_source", source).
		WithBool("usage_present", usagePresent).
		WithBool("prompt_valid", result.PromptValid).
		WithInt64("actual_prompt_tokens", result.PromptTokens).
		WithFloat64("forecast_central_tokens", predicted.CentralTokens).
		WithFloat64("forecast_margin_tokens", predicted.MarginTokens).
		WithInt64("forecast_safe_tokens", predicted.SafeTokens).
		WithFloat64("pre_density", preState.Density).
		WithFloat64("pre_variance", preState.Variance).
		WithBool("pre_has_anchor", preState.HasAnchor).
		WithInt64("pre_anchor_bytes", preState.AnchorBytes).
		WithInt64("pre_anchor_tokens", preState.AnchorTokens).
		WithFloat64("density", postState.Density).
		WithFloat64("variance", postState.Variance).
		WithFloat64("uncertainty_stddev", math.Sqrt(postState.Variance)).
		WithBool("has_anchor", postState.HasAnchor).
		WithInt("submitted_length", observation.SubmittedLen).
		WithInt64("request_total_bytes", s.pending.size.TotalBytes).
		WithInt64("request_protected_bytes", s.pending.size.ProtectedBytes)
	if diagnostic != nil {
		// Signed as actual minus prediction: positive means the forecast
		// underestimated the actual prompt token count.
		log = log.
			WithFloat64("actual_minus_predicted_tokens", diagnostic.CentralErrorTokens).
			WithInt64("actual_minus_safe_tokens", diagnostic.SafeErrorTokens)
		if diagnostic.Forecast.CentralTokens > 0 {
			log = log.WithFloat64("relative_prediction_error", diagnostic.CentralErrorTokens/diagnostic.Forecast.CentralTokens)
		}
	}
	log.Debug(eventCompactionObservation)
}
