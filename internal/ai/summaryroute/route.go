// Package summaryroute resolves summary backend candidates from the
// application backend registry and executes each attempt through the shared
// agent pool's synchronous single-generation operation.
//
// Selection follows configuration order and is snapshotted once per
// Operation. A new compaction creates a new Operation so availability and
// registry changes are re-evaluated without sticky fallback.
package summaryroute

import (
	"context"
	"errors"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

var (
	// ErrExhausted is returned by Generate when no candidate remains.
	ErrExhausted = errors.New("all summary backend candidates are exhausted")

	// ErrPoolUnavailable is returned by Generate when the resolver has no
	// agent pool to execute the call.
	ErrPoolUnavailable = errors.New("summary generation is unavailable: the agent pool is not configured")

	// ErrEmptyOutput is recorded when a backend responds without usable text.
	ErrEmptyOutput = errors.New("summary backend returned empty output")
)

// Source identifies why a backend appears in the summary candidate chain.
type Source string

const (
	// SourceConfiguredSummarization is the first available configured
	// backend whose purpose is summarization.
	SourceConfiguredSummarization Source = "configured_summarization"

	// SourceSession is the backend actually running the working session.
	SourceSession Source = "session"

	// SourceDefault is the registry backend named "default".
	SourceDefault Source = "default"
)

// SkipReason explains why a considered backend did not become a candidate.
type SkipReason string

const (
	SkipUnavailable     SkipReason = "unavailable"
	SkipMissingClient   SkipReason = "missing_client"
	SkipInvalidCapacity SkipReason = "invalid_capacity"
	SkipDuplicate       SkipReason = "duplicate"
)

// FailureKind classifies a backend-local failure that permits advancing to
// the next distinct candidate.
type FailureKind string

const (
	// FailureGeneration is a provider, transport or model failure.
	FailureGeneration FailureKind = "generation"

	// FailureTimeout is an expired per-attempt backend timeout while the
	// caller context remained active.
	FailureTimeout FailureKind = "timeout"

	// FailureEmptyOutput is a successful response without usable text.
	FailureEmptyOutput FailureKind = "empty_output"

	// FailureWindow is a caller-reported fit failure: the planned content
	// cannot be sent within the selected target's capacity.
	FailureWindow FailureKind = "window"
)

// Usage is the token usage reported by one model call. Each Reported flag is
// true only for a positive observed value: provider adapters may populate
// absent usage fields with zero, so zero is treated as a missing observation.
type Usage struct {
	PromptTokens       int64
	CompletionTokens   int64
	TotalTokens        int64
	PromptReported     bool
	CompletionReported bool
	TotalReported      bool
}

// Target is one selected summary backend snapshot. Callers plan chunk and
// merge sizes against Capacity and pass Options and Timeout through Generate.
type Target struct {
	// Name is the backend's registry key.
	Name string

	// Source identifies the candidate's place in the fallback chain.
	Source Source

	// Capacity is the backend's configured context window in tokens.
	Capacity int

	// MaxTokens is the configured maximum-token planning hint. Zero means
	// unset. It is used for reserve planning and must never override actual
	// generation parameters.
	MaxTokens int

	// Options are the backend's configured generation settings, including
	// its thinking mode.
	Options []llms.CallOption

	// Timeout is the backend's configured per-request timeout.
	Timeout time.Duration
}

// Result is one successful summary generation.
type Result struct {
	Target   Target
	Text     string
	Response *llms.ContentResponse
	Usage    Usage
}

// AttemptFailure records why one candidate did not produce a usable summary.
// Err may carry provider error text and must not be logged verbatim.
type AttemptFailure struct {
	Backend string
	Source  Source
	Kind    FailureKind
	Err     error
	Usage   Usage
}

// AttemptError reports a backend-local failure that permitted advancing to
// the next distinct candidate. Exhausted is true when no candidate remains;
// the full AttemptFailure list is available from the Operation.
type AttemptError struct {
	Failure   AttemptFailure
	Exhausted bool
}

func (e *AttemptError) Error() string {
	if e == nil {
		return "<nil>"
	}
	if e.Failure.Err != nil {
		return fmt.Sprintf("summary backend %q failed (%s): %v", e.Failure.Backend, e.Failure.Kind, e.Failure.Err)
	}
	return fmt.Sprintf("summary backend %q failed (%s)", e.Failure.Backend, e.Failure.Kind)
}

func (e *AttemptError) Unwrap() error {
	if e == nil {
		return nil
	}
	return e.Failure.Err
}

// SkippedCandidate records a backend that was considered for summary use but
// was not added to the chain.
type SkippedCandidate struct {
	Backend string
	Source  Source
	Reason  SkipReason
}

// Resolver snapshots summary candidates and executes attempts through the
// shared agent pool.
type Resolver struct {
	registry *core.BackendRegistry
	pool     *agentpool.AgentPool
}

// NewResolver creates a resolver over the application registry and shared
// pool. A nil registry yields empty operations; a nil pool makes Generate
// return ErrPoolUnavailable.
func NewResolver(registry *core.BackendRegistry, pool *agentpool.AgentPool) *Resolver {
	return &Resolver{registry: registry, pool: pool}
}

// Begin snapshots the candidate chain for one compaction operation:
// the first available configured summarization backend in configuration
// order, then the running session backend, then default. Unusable and
// duplicate-origin candidates are skipped.
func (r *Resolver) Begin(running *core.Backend) *Operation {
	op := &Operation{}
	if r == nil {
		return op
	}
	op.pool = r.pool
	if r.registry == nil {
		return op
	}

	ordered := r.registry.OrderedBackends()
	seenOrigins := make(map[string]struct{}, 3)
	consideredOrigins := make(map[string]struct{}, 3)
	addCandidate := func(backend *core.Backend, source Source) bool {
		if backend == nil {
			return false
		}
		origin := backendOrigin(backend)
		if _, duplicate := seenOrigins[origin]; duplicate {
			op.skipped = append(op.skipped, SkippedCandidate{
				Backend: backend.GetName(),
				Source:  source,
				Reason:  SkipDuplicate,
			})
			return false
		}
		if source != SourceDefault {
			consideredOrigins[origin] = struct{}{}
		}
		name := backend.GetName()
		if !backend.IsAvailable() {
			op.skipped = append(op.skipped, SkippedCandidate{Backend: name, Source: source, Reason: SkipUnavailable})
			return false
		}
		llm := backend.GetLLM()
		if llm == nil {
			op.skipped = append(op.skipped, SkippedCandidate{Backend: name, Source: source, Reason: SkipMissingClient})
			return false
		}
		capacity := backend.GetContextLength()
		if capacity <= 0 {
			op.skipped = append(op.skipped, SkippedCandidate{Backend: name, Source: source, Reason: SkipInvalidCapacity})
			return false
		}

		seenOrigins[origin] = struct{}{}
		op.candidates = append(op.candidates, candidate{
			target: Target{
				Name:      name,
				Source:    source,
				Capacity:  capacity,
				MaxTokens: backend.GetMaxTokens(),
				Options:   targetOptions(backend),
				Timeout:   backend.GetRequestTimeout(),
			},
			model: llm,
		})
		return true
	}

	for _, backend := range ordered {
		if backend == nil || backend.GetPurpose() != models.ModelPurposeSummarization {
			continue
		}
		if addCandidate(backend, SourceConfiguredSummarization) {
			break
		}
	}
	if running != nil {
		addCandidate(running, SourceSession)
	}
	for _, backend := range ordered {
		if backend == nil || backend.GetName() != "default" {
			continue
		}
		if backend.IsAutomaticAlias() {
			if _, considered := consideredOrigins[backendOrigin(backend)]; considered {
				op.skipped = append(op.skipped, SkippedCandidate{
					Backend: backend.GetName(),
					Source:  SourceDefault,
					Reason:  SkipDuplicate,
				})
				break
			}
		}
		addCandidate(backend, SourceDefault)
		break
	}

	return op
}

type candidate struct {
	target Target
	model  llms.Model
}

// Operation is one summary candidate chain snapshot. It is owned by a single
// compaction flow and must not be used concurrently.
type Operation struct {
	pool       *agentpool.AgentPool
	candidates []candidate
	index      int
	failures   []AttemptFailure
	skipped    []SkippedCandidate
}

// Current returns the candidate to attempt next without advancing. The
// returned Target owns a copy of its option slice.
func (o *Operation) Current() (Target, bool) {
	if o == nil || o.index >= len(o.candidates) {
		return Target{}, false
	}
	target := o.candidates[o.index].target
	target.Options = slices.Clone(target.Options)
	return target, true
}

// Exhausted reports whether every candidate has been attempted or rejected.
func (o *Operation) Exhausted() bool {
	return o == nil || o.index >= len(o.candidates)
}

// Generate runs one tool-free single generation against the current
// candidate through the shared pool.
//
// Generate requires ctx to be the parent-derived shared cleanup context.
// Parent-deadline versus per-attempt-timeout classification relies on checking
// ctx.Err before and after the call; a detached context with an unrelated
// deadline could misclassify a parent deadline as a backend timeout.
//
// On success it returns the result and nil. A backend-local failure
// (provider error, expired per-attempt timeout while the caller context is
// active, or empty output) records an AttemptFailure, advances exactly once
// and returns *AttemptError. Parent cancellation or deadline and pool
// infrastructure errors are terminal: they are returned without advancing so
// callers never switch backends because of an unavailable pool.
func (o *Operation) Generate(ctx context.Context, messages []llms.MessageContent, inline lightweight.SingleGenerationOperation) (Result, error) {
	if o == nil || o.index >= len(o.candidates) {
		return Result{}, ErrExhausted
	}
	if err := ctx.Err(); err != nil {
		return Result{}, err
	}
	if o.pool == nil {
		return Result{}, ErrPoolUnavailable
	}

	current := o.candidates[o.index]
	target := current.target
	target.Options = slices.Clone(target.Options)

	request := agentpool.SingleGenerationRequest{
		Model:    current.model,
		Messages: messages,
		Options:  target.Options,
		Timeout:  target.Timeout,
	}
	var response *llms.ContentResponse
	var err error
	if inline != nil {
		response, err = inline.Generate(ctx, request)
	} else {
		response, err = o.pool.RunSingleGeneration(ctx, request, nil)
	}

	if ctxErr := ctx.Err(); ctxErr != nil {
		return Result{}, ctxErr
	}
	if err != nil {
		if terminal := terminalAttemptError(err); terminal != nil {
			return Result{}, terminal
		}
		kind := classifyAttemptFailure(err)
		failureErr := err
		if kind == FailureEmptyOutput && !errors.Is(err, ErrEmptyOutput) {
			failureErr = fmt.Errorf("%w: %w", ErrEmptyOutput, err)
		}
		return Result{}, o.recordFailure(AttemptFailure{
			Backend: target.Name,
			Source:  target.Source,
			Kind:    kind,
			Err:     failureErr,
		})
	}

	usage := usageFromResponse(response)
	if response == nil || len(response.Choices) == 0 || response.Choices[0] == nil ||
		strings.TrimSpace(response.Choices[0].Content) == "" || response.Choices[0].StopReason == "length" || response.Choices[0].StopReason == "content_filter" {
		return Result{}, o.recordFailure(AttemptFailure{
			Backend: target.Name,
			Source:  target.Source,
			Kind:    FailureEmptyOutput,
			Err:     ErrEmptyOutput,
			Usage:   usage,
		})
	}

	return Result{
		Target:   target,
		Text:     response.Choices[0].Content,
		Response: response,
		Usage:    usage,
	}, nil
}

// RejectCurrent records a caller-selected backend-local failure for the
// current candidate and advances once. Callers use FailureWindow when the
// planned content cannot fit the current target's capacity.
func (o *Operation) RejectCurrent(kind FailureKind, cause error) {
	if o == nil || o.index >= len(o.candidates) {
		return
	}
	if kind == "" {
		kind = FailureWindow
	}
	current := o.candidates[o.index].target
	o.failures = append(o.failures, AttemptFailure{
		Backend: current.Name,
		Source:  current.Source,
		Kind:    kind,
		Err:     cause,
	})
	o.index++
}

// Failures returns a copy of the recorded backend-local failures in attempt
// order.
func (o *Operation) Failures() []AttemptFailure {
	if o == nil {
		return nil
	}
	return slices.Clone(o.failures)
}

// Skipped returns a copy of the candidates skipped during Begin, in
// consideration order.
func (o *Operation) Skipped() []SkippedCandidate {
	if o == nil {
		return nil
	}
	return slices.Clone(o.skipped)
}

func (o *Operation) recordFailure(failure AttemptFailure) error {
	o.failures = append(o.failures, failure)
	o.index++
	return &AttemptError{
		Failure:   failure,
		Exhausted: o.index >= len(o.candidates),
	}
}

func backendOrigin(backend *core.Backend) string {
	if origin := backend.ConfigurationOrigin(); origin != "" {
		return origin
	}
	if name := backend.GetName(); name != "" {
		return name
	}
	return fmt.Sprintf("backend:%p", backend)
}

func targetOptions(backend *core.Backend) []llms.CallOption {
	return []llms.CallOption{
		llms.WithTemperature(float64(backend.GetTemperature())),
		llms.WithTopP(float64(backend.GetTopP())),
		llms.WithFrequencyPenalty(float64(backend.GetFrequencyPenalty())),
		llms.WithPresencePenalty(float64(backend.GetPresencePenalty())),
		llms.WithThinkingMode(backend.GetThinkingMode()),
	}
}

// terminalAttemptError classifies failures that must stop the candidate
// chain instead of advancing it.
func terminalAttemptError(err error) error {
	switch {
	case errors.Is(err, agentpool.ErrGenerationContextEnded),
		errors.Is(err, agentpool.ErrPoolStopped),
		errors.Is(err, agentpool.ErrPoolFull),
		errors.Is(err, agentpool.ErrInlineUnavailable),
		errors.Is(err, agentpool.ErrInlineInProgress),
		errors.Is(err, agentpool.ErrInvalidSingleGeneration):
		return fmt.Errorf("summary generation could not use the agent pool: %w", err)
	case errors.Is(err, context.Canceled):
		return fmt.Errorf("summary generation was canceled before completion: %w", err)
	default:
		return nil
	}
}

func classifyAttemptFailure(err error) FailureKind {
	if errors.Is(err, lightweight.ErrNoContent) || errors.Is(err, openai.ErrEmptyResponse) {
		return FailureEmptyOutput
	}
	if isTimeoutError(err) {
		return FailureTimeout
	}
	return FailureGeneration
}

type timeoutError interface {
	error
	Timeout() bool
}

func isTimeoutError(err error) bool {
	if errors.Is(err, context.DeadlineExceeded) || errors.Is(err, agentpool.ErrTaskTimeout) {
		return true
	}
	timeoutErr, ok := errors.AsType[timeoutError](err)
	return ok && timeoutErr.Timeout()
}

func usageFromResponse(response *llms.ContentResponse) Usage {
	if response == nil || len(response.Choices) == 0 || response.Choices[0] == nil {
		return Usage{}
	}
	info := response.Choices[0].GenerationInfo
	if len(info) == 0 {
		return Usage{}
	}

	var usage Usage
	usage.PromptTokens, usage.PromptReported = generationInfoInt64(info, "PromptTokens")
	usage.CompletionTokens, usage.CompletionReported = generationInfoInt64(info, "CompletionTokens")
	usage.TotalTokens, usage.TotalReported = generationInfoInt64(info, "TotalTokens")
	return usage
}

func generationInfoInt64(info map[string]any, key string) (int64, bool) {
	raw, present := info[key]
	if !present {
		return 0, false
	}
	switch value := raw.(type) {
	case int:
		return positiveInt64(int64(value))
	case int8:
		return positiveInt64(int64(value))
	case int16:
		return positiveInt64(int64(value))
	case int32:
		return positiveInt64(int64(value))
	case int64:
		return positiveInt64(value)
	case uint:
		return positiveUint64(uint64(value))
	case uint8:
		return positiveUint64(uint64(value))
	case uint16:
		return positiveUint64(uint64(value))
	case uint32:
		return positiveUint64(uint64(value))
	case uint64:
		return positiveUint64(value)
	case float32:
		return positiveFloat64(float64(value))
	case float64:
		return positiveFloat64(value)
	case string:
		parsed, err := strconv.ParseInt(strings.TrimSpace(value), 10, 64)
		if err != nil {
			return 0, false
		}
		return positiveInt64(parsed)
	default:
		return 0, false
	}
}

func positiveInt64(value int64) (int64, bool) {
	if value <= 0 {
		return 0, false
	}
	return value, true
}

func positiveUint64(value uint64) (int64, bool) {
	if value == 0 || value > math.MaxInt64 {
		return 0, false
	}
	return int64(value), true
}

func positiveFloat64(value float64) (int64, bool) {
	if math.IsNaN(value) || math.IsInf(value, 0) || value <= 0 || value > math.MaxInt64 {
		return 0, false
	}
	return int64(value), true
}

// ResetRegion restores the ordered snapshot for an independent region.
func (o *Operation) ResetRegion() {
	if o != nil {
		o.index = 0
	}
}
