package sessioncompact

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"time"

	"go.uber.org/zap"

	"github.com/hornwind/tg-harness/pkg/contextestimator"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// RewriteInput carries the frozen planning decision and detached history to a
// rewrite executor. History and Layout are copies; the executor must return a
// detached candidate.
type RewriteInput struct {
	coldStart              bool
	previews               map[int]bool
	History                []llms.MessageContent
	Layout                 Layout
	Plan                   Plan
	Shape                  RequestShape
	InheritedSummary       bool
	WorkingSummary         bool
	UnseenStart            int
	InheritedReminderBytes int64
	WorkingReminderBytes   int64
	// Attempt is the 1-based session attempt index; zero leaves rewrite logs unattributed.
	Attempt int
}

// RewriteResult is one assembled candidate ready for immediate progress
// evaluation. A nil History means no candidate was assembled and no attempt
// was made. SummaryCalls and SummaryUsage aggregate the cleanup model calls
// attempted for this result, including fallback candidates. The remaining
// counters describe work performed while assembling this result for safe
// operational reporting.
type RewriteResult struct {
	removedAnchorBytes int64
	previews           map[int]bool
	History            []llms.MessageContent
	Layout             Layout
	UnseenStart        int
	InheritedSummary   bool
	WorkingSummary     bool
	SummaryCalls       int
	SummaryUsage       SummaryUsage
	FallbackAttempts   int
	ResultFiles        int
	ArchivedMessages   int
	RetainedMessages   int
	SummaryBytes       int64
	SummaryBackend     string
	SummarySource      string
}

// Rewriter assembles a detached candidate from a planning decision.
type Rewriter interface {
	Rewrite(ctx context.Context, input RewriteInput) (RewriteResult, error)
}

// SessionConfig supplies the immutable basis and rewrite capability for one
// session's adaptive compaction lifecycle.
type SessionConfig struct {
	Limits                 Limits
	Calibration            contextestimator.State
	Layout                 Layout
	Shape                  RequestShape
	Rewriter               Rewriter
	Logger                 *logging.Logger
	Identity               string
	ChatID                 int64
	InheritedSummary       bool
	WorkingSummary         bool
	InheritedReminderBytes int64
	WorkingReminderBytes   int64
}

// Session owns one session's estimator, progress state and compaction
// lifecycle. Its lifecycle still has a single writer and a Session must not be
// shared across independent sessions; CompactionCount and SummaryUsage are
// safe to read concurrently while that writer runs.
type Session struct {
	previews               map[int]bool
	limits                 Limits
	shape                  RequestShape
	layout                 Layout
	inheritedSummary       bool
	workingSummary         bool
	inheritedReminderBytes int64
	workingReminderBytes   int64
	estimator              *contextestimator.Estimator
	rewriter               Rewriter
	logger                 *logging.Logger
	identity               string
	chatID                 int64

	initialized  bool
	unseenStart  int
	pending      pendingRequest
	coldStart    bool
	ineffective  int
	suppressed   bool
	suppressedAt eligibleWork

	createdAt                 time.Time
	attempts                  int
	effectiveAttempts         int
	ineffectiveAttempts       int
	deferredAttempts          int
	summaryCalls              int
	fallbackAttempts          int
	resultFiles               int
	summaryPromptTokens       int64
	summaryCompletionTokens   int64
	summaryTotalTokens        int64
	summaryPromptComplete     bool
	summaryCompletionComplete bool
	summaryTotalComplete      bool
	summaryUsageSeen          bool
	statsMu                   sync.Mutex // guards effectiveAttempts and summary accumulators for concurrent getters
	attemptElapsed            time.Duration
	lastOutcome               string
	terminalReason            string
	finalizeOnce              sync.Once
}

type pendingRequest struct {
	valid      bool
	historyLen int
	size       contextestimator.RequestSize
	forecast   contextestimator.Forecast
}

type eligibleWork struct {
	inheritedGroups int
	workingGroups   int
	inheritedEnd    int
	workingEnd      int
}

// NewSession validates the planning basis and creates a fresh per-session
// lifecycle. The estimator state is owned by the session from this point.
func NewSession(cfg SessionConfig) (*Session, error) {
	if err := validateLimits(cfg.Limits); err != nil {
		return nil, fmt.Errorf("invalid session compaction limits: %w", err)
	}
	if _, err := NewPlanner(cfg.Limits, cfg.Calibration, cfg.Shape); err != nil {
		return nil, fmt.Errorf("invalid session planner basis: %w", err)
	}
	if len(cfg.Layout.Segments) == 0 {
		return nil, fmt.Errorf("session compaction requires a construction layout")
	}
	if cfg.InheritedReminderBytes < 0 {
		return nil, fmt.Errorf("inherited reminder bytes must be nonnegative, got %d", cfg.InheritedReminderBytes)
	}
	if cfg.WorkingReminderBytes < 0 {
		return nil, fmt.Errorf("working reminder bytes must be nonnegative, got %d", cfg.WorkingReminderBytes)
	}
	estimator, err := contextestimator.NewFromState(cfg.Calibration)
	if err != nil {
		return nil, fmt.Errorf("invalid session calibration snapshot: %w", err)
	}
	shape := cfg.Shape
	shape.Tools = slices.Clone(cfg.Shape.Tools)
	return &Session{
		limits:                 cfg.Limits,
		shape:                  shape,
		layout:                 cloneLayout(cfg.Layout),
		inheritedSummary:       cfg.InheritedSummary,
		workingSummary:         cfg.WorkingSummary,
		inheritedReminderBytes: cfg.InheritedReminderBytes,
		workingReminderBytes:   cfg.WorkingReminderBytes,
		estimator:              estimator,
		rewriter:               cfg.Rewriter,
		logger:                 cfg.Logger,
		identity:               cfg.Identity,
		chatID:                 cfg.ChatID,
		coldStart:              !cfg.Calibration.HasAnchor,
		createdAt:              time.Now(),
	}, nil
}

// BeforeRequest runs preflight before the initial working generation and a
// fresh planning decision after every completed tool batch. It mutates history
// only after a candidate passes the frozen-basis progress check.
func (s *Session) BeforeRequest(ctx context.Context, history *[]llms.MessageContent) error {
	if err := ctx.Err(); err != nil {
		return s.cancelWithTermination(err)
	}
	if history == nil {
		return fmt.Errorf("session compaction received a nil history pointer")
	}
	s.pending = pendingRequest{}
	if !s.initialized {
		s.unseenStart = len(*history)
		s.initialized = true
	}
	planner, err := NewPlanner(s.limits, s.estimator.State(), s.shape)
	if err != nil {
		return fmt.Errorf("create session planner: %w", err)
	}
	input := s.planInput(*history)
	plan, err := planner.Plan(input)
	if err != nil {
		return fmt.Errorf("plan session compaction: %w", err)
	}
	if !plan.Triggered {
		s.logDecision(plan, len(*history), false, false, "below_trigger")
		return s.dispatch(plan.Before, len(*history))
	}

	var work eligibleWork
	workKnown := false
	if s.suppressed {
		work, err = planner.eligibleWork(input)
		if err != nil {
			return fmt.Errorf("check eligible session work: %w", err)
		}
		workKnown = true
		if work == s.suppressedAt && s.limits.Fits(plan.Before.Forecast.SafeTokens) {
			s.logDecision(plan, len(*history), true, false, "unchanged_suppressed_work")
			return s.dispatch(plan.Before, len(*history))
		}
		s.suppressed = false
	}

	canAttempt := plan.Outcome == PlanTargetReached ||
		plan.Outcome == PlanPartialReduction ||
		!plan.FitsInputLimit
	attempted := false
	var lastResult RewriteResult
	var lastElapsed time.Duration
	if canAttempt && s.rewriter != nil {
		if !workKnown {
			work, err = planner.eligibleWork(input)
			if err != nil {
				return fmt.Errorf("check eligible session work: %w", err)
			}
		}
		if err := ctx.Err(); err != nil {
			s.logDecision(plan, len(*history), false, false, "cancellation")
			return s.cancelWithTermination(err)
		}
		s.logDecision(plan, len(*history), false, true, "")
		attempted = true
		s.attempts++
		s.logAttemptStarted(plan, len(*history))
		attemptStart := time.Now()
		result, rewriteErr := s.rewriter.Rewrite(ctx, s.rewriteInput(*history, input, plan))
		elapsed := time.Since(attemptStart)
		s.attemptElapsed += elapsed
		lastResult = result
		lastElapsed = elapsed
		s.accumulateResult(result)
		if err := ctx.Err(); err != nil {
			s.logAttemptResult(plan, "canceled", "cancellation", len(*history), result, elapsed, nil, nil)
			s.logTerminated("cancellation", err)
			return sessionCanceledError(err)
		}
		if rewriteErr != nil {
			if terminal := terminalRewriteError(rewriteErr); terminal != nil {
				allowColdStartFallback := errors.Is(rewriteErr, lightweight.ErrMandatoryBudgetExceeded) &&
					s.canUseColdStart(plan.Before)
				if !allowColdStartFallback {
					reason := terminalReason(rewriteErr)
					s.logAttemptResult(plan, "terminal_failure", reason, len(*history), result, elapsed, nil, nil)
					s.logTerminated(reason, rewriteErr)
					return terminal
				}
			} else {
				var deferred *deferredAttemptError
				if errors.As(rewriteErr, &deferred) {
					return s.deferAttempt(len(*history), plan, work, deferred.suppressionReason(), rewriteErr, result, elapsed)
				}
				return s.failAttempt(len(*history), plan, work, "rewrite_error", rewriteErr, result, elapsed)
			}
		}
		if result.History != nil {
			decision, accepted, err := s.evaluateCandidate(planner, plan, result)
			if err != nil {
				return s.failAttempt(len(*history), plan, work, "candidate_rejected", err, result, elapsed)
			}
			if accepted {
				fits := decision.estimate.Fits(s.limits)
				cold := !fits && s.canUseColdStart(decision.estimate)
				if !fits && !cold {
					s.logAttemptResult(plan, "budget_exhausted", "ordinary_compaction_above_input_limit", len(*history), result, elapsed, &decision.estimate, &decision.targetReached)
					return s.budgetFailure(decision.estimate, "ordinary compaction left the request above the input limit")
				}
				if err := s.commitCandidate(ctx, history, result, plan, decision, elapsed); err != nil {
					return err
				}
				return nil
			}
			return s.failAttempt(len(*history), plan, work, decision.reason, nil, result, elapsed)
		}
	}

	if s.limits.Fits(plan.Before.Forecast.SafeTokens) {
		if attempted {
			s.logAttemptResult(plan, "no_candidate", "", len(*history), lastResult, lastElapsed, &plan.Before, nil)
		} else {
			s.logDecision(plan, len(*history), false, false, "no_rewrite_capability")
		}
		return s.dispatch(plan.Before, len(*history))
	}
	if s.canUseColdStart(plan.Before) {
		if !workKnown {
			work, err = planner.eligibleWork(input)
			if err != nil {
				return fmt.Errorf("check eligible session work: %w", err)
			}
		}
		s.suppressed = true
		s.suppressedAt = work
		if attempted {
			s.logAttemptResult(plan, "no_candidate", "cold_start_fallback", len(*history), lastResult, lastElapsed, &plan.Before, nil)
		} else {
			s.logDecision(plan, len(*history), true, false, "cold_start_fallback")
		}
		return s.dispatch(plan.Before, len(*history))
	}
	if attempted {
		s.logAttemptResult(plan, "budget_exhausted", "input_above_limit", len(*history), lastResult, lastElapsed, &plan.Before, nil)
	} else {
		s.logDecision(plan, len(*history), false, false, "input_above_limit")
	}
	return s.budgetFailure(plan.Before, "input remains above the limit after ordinary compaction")
}

// ObserveResponse pairs the returned usage with the submitted request before
// the agent appends this response's assistant and tool messages, and marks the
// submitted boundary as seen.
func (s *Session) ObserveResponse(ctx context.Context, observation lightweight.ResponseObservation) error {
	if err := ctx.Err(); err != nil {
		return s.cancelWithTermination(err)
	}
	if !s.pending.valid {
		return fmt.Errorf("session compaction observed a response without a submitted request")
	}
	if observation.SubmittedLen != s.pending.historyLen {
		return fmt.Errorf(
			"session compaction response submitted length %d does not match pending request length %d",
			observation.SubmittedLen, s.pending.historyLen,
		)
	}
	preState := s.estimator.State()
	priorForecast := s.pending.forecast
	result, err := s.estimator.Observe(contextestimator.Observation{
		Request: s.pending.size,
		Usage:   contextestimator.Usage(observation.GenerationInfo),
	})
	if err != nil {
		return fmt.Errorf("observe working response usage: %w", err)
	}
	s.logObservation(observation, preState, s.estimator.State(), priorForecast, result)
	s.unseenStart = observation.SubmittedLen
	s.pending = pendingRequest{}
	return nil
}

func (s *Session) planInput(history []llms.MessageContent) PlanInput {
	return PlanInput{
		History:                history,
		Layout:                 cloneLayout(s.layout),
		InheritedSummary:       s.inheritedSummary,
		WorkingSummary:         s.workingSummary,
		UnseenStart:            s.unseenStart,
		InheritedReminderBytes: s.inheritedReminderBytes,
		WorkingReminderBytes:   s.workingReminderBytes,
	}
}

func (s *Session) rewriteInput(history []llms.MessageContent, input PlanInput, plan Plan) RewriteInput {
	shape := s.shape
	shape.Tools = slices.Clone(s.shape.Tools)
	return RewriteInput{
		coldStart: s.coldStart, previews: s.previews,
		History:                cloneHistoryForRewrite(history),
		Layout:                 cloneLayout(input.Layout),
		Plan:                   plan,
		Shape:                  shape,
		InheritedSummary:       input.InheritedSummary,
		WorkingSummary:         input.WorkingSummary,
		UnseenStart:            input.UnseenStart,
		InheritedReminderBytes: input.InheritedReminderBytes,
		WorkingReminderBytes:   input.WorkingReminderBytes,
		Attempt:                s.attempts,
	}
}

type candidateDecision struct {
	estimate      Projection
	reason        string
	targetReached bool
}

func (s *Session) evaluateCandidate(planner *Planner, plan Plan, result RewriteResult) (candidateDecision, bool, error) {
	resolved, err := resolveLayout(result.Layout, len(result.History))
	if err != nil {
		return candidateDecision{reason: "malformed_candidate"}, false, fmt.Errorf("invalid candidate layout: %w", err)
	}
	if err := validateSummaryOwnershipState(resolved, result.InheritedSummary, result.WorkingSummary); err != nil {
		return candidateDecision{reason: "malformed_candidate"}, false, fmt.Errorf("invalid candidate summary ownership: %w", err)
	}
	check, err := planner.Recheck(plan, ProjectionInput{
		removedAnchorBytes: result.removedAnchorBytes,
		History:            result.History,
		Layout:             result.Layout,
		UnseenStart:        result.UnseenStart,
	})
	if err != nil {
		return candidateDecision{reason: "malformed_candidate"}, false, fmt.Errorf("recheck candidate: %w", err)
	}
	if !check.Shrunk {
		return candidateDecision{reason: "nonshrinking_candidate"}, false, nil
	}
	if check.TargetReached {
		return candidateDecision{estimate: check.Estimate, targetReached: true}, true, nil
	}
	if !usefulReduction(plan.Before, check.Estimate, s.limits) && !s.canUseColdStart(check.Estimate) {
		return candidateDecision{reason: "negligible_reduction"}, false, nil
	}
	return candidateDecision{estimate: check.Estimate, targetReached: check.TargetReached}, true, nil
}

func usefulReduction(before, after Projection, limits Limits) bool {
	beforeSafe := before.Forecast.SafeTokens
	afterSafe := after.Forecast.SafeTokens
	if afterSafe < int64(limits.EffectiveTriggerTokens) {
		return true
	}
	minRelease := int64(ceilDivInt(limits.ContextTokens, 20))
	if beforeSafe-afterSafe >= minRelease {
		return true
	}
	return beforeSafe > int64(limits.InputLimitTokens) && afterSafe <= int64(limits.InputLimitTokens)
}

func (s *Session) commitCandidate(
	ctx context.Context,
	history *[]llms.MessageContent,
	result RewriteResult,
	plan Plan,
	decision candidateDecision,
	elapsed time.Duration,
) error {
	requestSize := contextestimator.RequestSize{
		RemovedAnchorBytes: decision.estimate.removedAnchorBytes,
		TotalBytes:         decision.estimate.TotalBytes,
		ProtectedBytes:     decision.estimate.ProtectedBytes,
	}
	next := *s.estimator
	forecast, err := next.Forecast(requestSize)
	if err != nil {
		return fmt.Errorf("forecast committed candidate: %w", err)
	}
	if err := next.Invalidate(); err != nil {
		return fmt.Errorf("reset estimator after rebuild: %w", err)
	}
	if err := ctx.Err(); err != nil {
		return s.cancelWithTermination(err)
	}
	*s.estimator = next
	s.previews = result.previews
	*history = result.History
	s.layout = cloneLayout(result.Layout)
	s.inheritedSummary = result.InheritedSummary
	s.workingSummary = result.WorkingSummary
	s.unseenStart = result.UnseenStart
	s.pending = pendingRequest{valid: true, historyLen: len(*history), size: requestSize, forecast: forecast}
	s.coldStart = false
	s.ineffective = 0
	s.suppressed = false
	s.suppressedAt = eligibleWork{}
	s.statsMu.Lock()
	s.effectiveAttempts++
	s.statsMu.Unlock()
	s.lastOutcome = "committed"
	s.terminalReason = ""
	s.attemptResultLogger(plan, "committed", "", len(*history), result, elapsed, &decision.estimate, &decision.targetReached).
		Info(eventCompactionCommitted)
	if !decision.targetReached {
		s.attemptResultLogger(plan, "committed", "missed_target", len(*history), result, elapsed, &decision.estimate, &decision.targetReached).
			Warn("session compaction missed target")
	}
	return nil
}

func (s *Session) deferAttempt(
	historyLen int,
	plan Plan,
	work eligibleWork,
	reason string,
	cause error,
	result RewriteResult,
	elapsed time.Duration,
) error {
	s.deferredAttempts++
	s.lastOutcome = "deferred"
	log := s.log().
		WithString("reason", reason).
		WithString("plan_outcome", string(plan.Outcome)).
		WithInt64("before_safe_tokens", plan.Before.Forecast.SafeTokens)
	if cause != nil {
		log = log.WithString("error_category", lightweight.SafeErrorCategory(cause))
	}
	log.Warn("session compaction attempt deferred; history left untouched")
	s.logAttemptResult(plan, "deferred", reason, historyLen, result, elapsed, nil, nil)
	if !s.limits.Fits(plan.Before.Forecast.SafeTokens) && !s.canUseColdStart(plan.Before) {
		return s.budgetFailure(plan.Before, reason)
	}
	s.suppressed = true
	s.suppressedAt = work
	return s.dispatch(plan.Before, historyLen)
}

func (s *Session) failAttempt(
	historyLen int,
	plan Plan,
	work eligibleWork,
	reason string,
	cause error,
	result RewriteResult,
	elapsed time.Duration,
) error {
	log := s.log().
		WithString("reason", reason).
		WithString("plan_outcome", string(plan.Outcome)).
		WithInt64("before_safe_tokens", plan.Before.Forecast.SafeTokens)
	if cause != nil {
		log = log.WithString("error_category", lightweight.SafeErrorCategory(cause))
	}
	if !s.limits.Fits(plan.Before.Forecast.SafeTokens) && !s.canUseColdStart(plan.Before) {
		s.logAttemptResult(plan, "budget_exhausted", reason, historyLen, result, elapsed, nil, nil)
		return s.budgetFailure(plan.Before, reason)
	}
	log.Warn("session compaction attempt ineffective; history left untouched")
	s.ineffective++
	s.ineffectiveAttempts++
	s.suppressed = true
	s.suppressedAt = work
	if s.ineffective >= 2 {
		s.logAttemptResult(plan, "storm", reason, historyLen, result, elapsed, nil, nil)
		s.logTerminated("compaction_storm", cause)
		return fmt.Errorf("%w: %d consecutive ineffective session compaction attempts", lightweight.ErrCompactionStorm, s.ineffective)
	}
	s.logAttemptResult(plan, "ineffective", reason, historyLen, result, elapsed, nil, nil)
	return s.dispatch(plan.Before, historyLen)
}

func (s *Session) dispatch(projection Projection, historyLen int) error {
	requestSize := contextestimator.RequestSize{
		TotalBytes:     projection.TotalBytes,
		ProtectedBytes: projection.ProtectedBytes,
	}
	forecast, err := s.estimator.Forecast(requestSize)
	if err != nil {
		return fmt.Errorf("forecast submitted session request: %w", err)
	}
	s.pending = pendingRequest{valid: true, historyLen: historyLen, size: requestSize, forecast: forecast}
	s.coldStart = false
	return nil
}

func (s *Session) canUseColdStart(projection Projection) bool {
	if !s.coldStart || s.estimator.State().HasAnchor {
		return false
	}
	inputLimit := int64(s.limits.InputLimitTokens)
	return projection.Forecast.SafeTokens > inputLimit &&
		projection.Forecast.CentralTokens <= float64(inputLimit)
}

func (s *Session) budgetFailure(projection Projection, reason string) error {
	s.log().
		WithString("reason", reason).
		WithString("terminal_reason", "mandatory_budget").
		WithInt64("safe_tokens", projection.Forecast.SafeTokens).
		WithFloat64("central_tokens", projection.Forecast.CentralTokens).
		WithInt("input_limit_tokens", s.limits.InputLimitTokens).
		WithInt("context_tokens", s.limits.ContextTokens).
		Error("session compaction budget exhausted")
	s.logTerminated("mandatory_budget", nil)
	return fmt.Errorf(
		"%w: reason=%s estimated=%d tokens central=%.0f input_limit=%d context=%d; %s",
		lightweight.ErrMandatoryBudgetExceeded,
		reason,
		projection.Forecast.SafeTokens,
		projection.Forecast.CentralTokens,
		s.limits.InputLimitTokens,
		s.limits.ContextTokens,
		budgetAdvice(reason),
	)
}

func budgetAdvice(reason string) string {
	if reason == "cleanup_deadline" {
		return "cleanup deadline expired before a fitting rewrite completed"
	}
	return "reduce protected instructions or task size, or use a larger-context model"
}

func terminalReason(err error) string {
	switch {
	case errors.Is(err, lightweight.ErrMandatoryBudgetExceeded):
		return "mandatory_budget"
	case errors.Is(err, lightweight.ErrCompactionStorageFailed):
		return "storage_failure"
	case errors.Is(err, lightweight.ErrCompactionStorm):
		return "compaction_storm"
	case errors.Is(err, lightweight.ErrContextCancelled),
		errors.Is(err, context.Canceled),
		errors.Is(err, context.DeadlineExceeded):
		return "cancellation"
	default:
		return "execution_error"
	}
}

// safeWrappedError keeps a typed cause available to errors.Is/errors.As while
// returning only fixed outward text, because provider and storage causes may
// echo prompts, tool data or credential-bearing payloads.
type safeWrappedError struct {
	message string
	cause   error
}

func (e *safeWrappedError) Error() string {
	return e.message
}

func (e *safeWrappedError) Unwrap() error {
	return e.cause
}

func wrapSafeError(message string, cause error) error {
	return &safeWrappedError{message: message, cause: cause}
}

func terminalRewriteError(err error) error {
	switch {
	case errors.Is(err, lightweight.ErrMandatoryBudgetExceeded):
		return wrapSafeError(
			"session compaction could not fit mandatory content; reduce protected instructions or task size, or use a larger-context model",
			err,
		)
	case errors.Is(err, lightweight.ErrCompactionStorageFailed):
		return wrapSafeError(
			"session compaction could not persist required archive storage; check orchestrator.compaction.archive_dir permissions and available disk space",
			err,
		)
	case errors.Is(err, lightweight.ErrCompactionStorm):
		return wrapSafeError("session compaction aborted after repeated ineffective attempts", err)
	case errors.Is(err, lightweight.ErrContextCancelled),
		errors.Is(err, context.Canceled),
		errors.Is(err, context.DeadlineExceeded):
		return sessionCanceledError(err)
	default:
		return nil
	}
}

func sessionCanceledError(err error) error {
	return wrapSafeError("session compaction canceled", errors.Join(lightweight.ErrContextCancelled, err))
}

func (s *Session) cancelWithTermination(err error) error {
	if s.attempts > 0 {
		s.logTerminated("cancellation", err)
	}
	return sessionCanceledError(err)
}

func (p *Planner) eligibleWork(input PlanInput) (eligibleWork, error) {
	measured, err := p.measureHistory(input.History, input.Layout, input.UnseenStart)
	if err != nil {
		return eligibleWork{}, err
	}
	if err := validateSummaryOwnershipState(measured.resolved, input.InheritedSummary, input.WorkingSummary); err != nil {
		return eligibleWork{}, err
	}
	inherited, err := p.inheritedMaterial(input, measured)
	if err != nil {
		return eligibleWork{}, err
	}
	working, err := p.workingMaterial(input, measured)
	if err != nil {
		return eligibleWork{}, err
	}
	return eligibleWork{
		inheritedGroups: len(inherited.eligible),
		workingGroups:   len(working.eligible),
		inheritedEnd:    lastGroupEnd(inherited.eligible),
		workingEnd:      lastGroupEnd(working.eligible),
	}, nil
}

func lastGroupEnd(groups []groupSpan) int {
	if len(groups) == 0 {
		return 0
	}
	return groups[len(groups)-1].end
}

func cloneHistoryForRewrite(history []llms.MessageContent) []llms.MessageContent {
	cloned := make([]llms.MessageContent, len(history))
	for i, message := range history {
		cloned[i] = message
		cloned[i].Parts = make([]llms.ContentPart, len(message.Parts))
		for j, part := range message.Parts {
			cloned[i].Parts[j] = cloneContentPart(part)
		}
	}
	return cloned
}

func cloneContentPart(part llms.ContentPart) llms.ContentPart {
	switch typed := part.(type) {
	case llms.ToolCall:
		cloned := typed
		if typed.FunctionCall != nil {
			function := *typed.FunctionCall
			cloned.FunctionCall = &function
		}
		return cloned
	case llms.BinaryContent:
		typed.Data = slices.Clone(typed.Data)
		return typed
	case llms.CachedContent:
		typed.ContentPart = cloneContentPart(typed.ContentPart)
		if typed.CacheControl != nil {
			control := *typed.CacheControl
			typed.CacheControl = &control
		}
		return typed
	default:
		return part
	}
}

var nopLogger = &logging.Logger{SugaredLogger: zap.NewNop().Sugar()}

func (s *Session) log() *logging.Logger {
	if s.logger == nil {
		return nopLogger
	}
	log := s.logger.WithString("component", "sessioncompact")
	if s.identity != "" {
		log = log.WithString("session_id", s.identity)
	}
	if s.chatID != 0 {
		log = log.WithInt64("chat_id", s.chatID)
	}
	return log
}

// BeforeRequestWithSingleGeneration binds cleanup to this synchronous hook.
func (s *Session) BeforeRequestWithSingleGeneration(ctx context.Context, history *[]llms.MessageContent, operation lightweight.SingleGenerationOperation) error {
	if binder, ok := s.rewriter.(interface {
		BindSingleGeneration(lightweight.SingleGenerationOperation)
	}); ok {
		binder.BindSingleGeneration(operation)
		defer binder.BindSingleGeneration(nil)
	}
	return s.BeforeRequest(ctx, history)
}
