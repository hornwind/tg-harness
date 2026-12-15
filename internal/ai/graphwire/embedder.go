package graphwire

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/embedders"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/hornwind/tg-harness/pkg/logging"
)

const (
	opEmbedBatch = "embedder-batch"

	// embedderMaxAttempts is the total attempt budget (FR-11): one initial
	// try plus two retries, spent on Transport-kind failures only.
	embedderMaxAttempts = 3

	// Retry waits are randomized exponential, clamped to 1-10 s (FR-11).
	embedderMinWait  = 1 * time.Second
	embedderMaxWait  = 10 * time.Second
	embedderWaitBase = 2 * time.Second
)

// embedderWaitFunc sleeps for d, returning early with the ctx error when
// the context finishes first.
type embedderWaitFunc func(ctx context.Context, d time.Duration) error

// embedderOptions collects the injectable seams; zero values select the
// production defaults (real sleep, real rand).
type embedderOptions struct {
	wait   embedderWaitFunc
	rand   func() float64
	logger *logging.Logger
}

// EmbedderOption customizes an EmbedderAdapter at construction time.
type EmbedderOption func(*embedderOptions)

// WithEmbedderWait overrides the retry wait seam. A nil function (and no
// option at all) selects the real sleep; tests inject an instant
// recorder.
func WithEmbedderWait(fn func(ctx context.Context, d time.Duration) error) EmbedderOption {
	return func(o *embedderOptions) { o.wait = fn }
}

// WithEmbedderRand overrides the backoff jitter source. A nil function
// (and no option at all) selects the real rand; tests inject a constant.
func WithEmbedderRand(fn func() float64) EmbedderOption {
	return func(o *embedderOptions) { o.rand = fn }
}

// WithEmbedderLogger sets the audit logger. A nil logger (and no option
// at all) means silent, matching LLMAdapterConfig.Logger.
func WithEmbedderLogger(logger *logging.Logger) EmbedderOption {
	return func(o *embedderOptions) { o.logger = logger }
}

// EmbedderAdapter implements embedder.Embedder over one registry entry's
// dedicated langchaingo OpenAI client (FR-10/FR-11): one whole-batch POST
// per attempt, adapter-owned bounded Transport retry, and strict
// vector-shape rejection with no partial output. Unlike the library's
// bundled client, THIS adapter owns retry policy (Decision 6).
type EmbedderAdapter struct {
	reg    embedders.Registered
	logger *logging.Logger
	wait   embedderWaitFunc
	rand   func() float64
}

var _ embedder.Embedder = (*EmbedderAdapter)(nil)

// NewEmbedderAdapter wraps one registered embedder entry and its
// dedicated client as a library embedder.Embedder. The entry's Timeout is
// the whole-invocation deadline covering every retry and wait; its
// Dimensions is the strict response width; its Name appears in rejection
// messages only (never the API key).
func NewEmbedderAdapter(reg embedders.Registered, opts ...EmbedderOption) embedder.Embedder {
	o := embedderOptions{}
	for _, opt := range opts {
		opt(&o)
	}
	if o.wait == nil {
		o.wait = sleepFor
	}
	if o.rand == nil {
		o.rand = rand.Float64
	}
	return &EmbedderAdapter{reg: reg, logger: o.logger, wait: o.wait, rand: o.rand}
}

// EmbedBatch embeds the whole text slice with one POST per attempt.
// Empty input returns a non-nil empty slice without any HTTP request.
// The entry's request timeout bounds the WHOLE invocation, including
// every retry wait; while it holds, only retryable failures (connection
// failures, client-transport timeouts, HTTP 5xx, and any unrecognized
// failure, which the classifier treats as transport) consume the
// three-attempt budget. HTTP 4xx statuses (429 and 408 included),
// corrupt index metadata and shape violations are terminal, and
// cancellation always wins at the attempt boundary.
func (a *EmbedderAdapter) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	if len(texts) == 0 {
		return [][]float32{}, nil
	}
	invCtx, cancel := context.WithTimeout(ctx, a.reg.Entry.Timeout)
	defer cancel()

	var lastErr error
	for attempt := range embedderMaxAttempts {
		if ctxErr := invCtx.Err(); ctxErr != nil {
			return nil, grapherr.NewCancelledError(opEmbedBatch, ctxErr)
		}
		started := time.Now()
		vectors, err := a.reg.Client.CreateEmbedding(invCtx, texts)
		if err == nil {
			if validationErr := validateVectors(vectors, len(texts), a.reg.Entry.Dimensions, a.reg.Entry.Name); validationErr != nil {
				err = validationErr
			}
		}
		metrics.RecordGraphMemoryDependency("embedding", len(texts), started, err)
		if err == nil {
			return vectors, nil
		}
		if verr, ok := errors.AsType[*grapherr.Error](err); ok && verr.Kind == grapherr.KindValidation {
			a.logValidation(verr)
			return nil, verr
		}
		// The invocation deadline can expire while the request is in
		// flight and surface as a sanitized transport-timeout error:
		// cancellation wins at the boundary, before the class is trusted.
		if ctxErr := invCtx.Err(); ctxErr != nil {
			return nil, grapherr.NewCancelledError(opEmbedBatch, ctxErr)
		}
		classified, retryable := classifyEmbeddingFailure(err)
		if !retryable {
			return nil, classified
		}
		lastErr = classified
		if attempt == embedderMaxAttempts-1 {
			break
		}
		if ctxErr := a.wait(invCtx, a.backoffDuration(attempt)); ctxErr != nil {
			return nil, grapherr.NewCancelledError(opEmbedBatch, ctxErr)
		}
	}
	a.logExhaustion(lastErr)
	return nil, grapherr.NewTransportError(opEmbedBatch, fmt.Errorf("embedding failed after %d attempts: %w", embedderMaxAttempts, lastErr))
}

// logExhaustion emits the audit-log record for retry exhaustion; nil
// logger means silent.
func (a *EmbedderAdapter) logExhaustion(lastErr error) {
	if a.logger != nil {
		a.logger.
			WithString("component", "graphwire").
			WithString("embedder", a.reg.Entry.Name).
			WithInt("attempts", embedderMaxAttempts).
			WithError(lastErr).
			Error("graphmemory embedding failed: retry budget exhausted")
	}
}

// logValidation emits the audit-log record for a whole-batch shape
// rejection (spec Security Assessment); nil logger means silent. Never
// logs input texts or vector data.
func (a *EmbedderAdapter) logValidation(verr *grapherr.Error) {
	if a.logger != nil {
		a.logger.
			WithString("component", "graphwire").
			WithString("embedder", a.reg.Entry.Name).
			WithError(verr).
			Error("graphmemory embedding response rejected: batch shape validation failed")
	}
}

// validateVectors enforces the strict shape contract (FR-10) on top of
// the vendored client's index reorder: exact count, exact per-vector
// width and finite coordinates. The first violation rejects the whole
// batch; a partially aligned slice never escapes.
func validateVectors(vectors [][]float32, wantCount, wantWidth int, embedderName string) *grapherr.Error {
	if len(vectors) != wantCount {
		return grapherr.NewValidationError(opEmbedBatch, fmt.Sprintf(
			"embedding response rejected: got %d vector(s) for %d input text(s); the whole batch is discarded; retry the request",
			len(vectors), wantCount))
	}
	for i, vec := range vectors {
		if len(vec) != wantWidth {
			return grapherr.NewValidationError(opEmbedBatch, fmt.Sprintf(
				"embedding response rejected: vector %d has width %d, embedder %q serves width %d; the whole batch is discarded; check the entry's dimensions setting",
				i, len(vec), embedderName, wantWidth))
		}
		for j, val := range vec {
			if math.IsNaN(float64(val)) || math.IsInf(float64(val), 0) {
				return grapherr.NewValidationError(opEmbedBatch, fmt.Sprintf(
					"embedding response rejected: vector %d coordinate %d is not a finite number (NaN or Inf); the whole batch is discarded; retry the request",
					i, j))
			}
		}
	}
	return nil
}

// classifyEmbeddingFailure maps one CreateEmbedding failure onto the
// grapherr taxonomy structurally, never by parsing message text. The
// bool reports whether the failure consumes retry budget: connection and
// transport-timeout failures, HTTP 5xx, and failures no known shape
// matches. An unrecognized failure is assumed retryable: it most often
// originates in the response body or the transport, and the bounded
// attempt budget caps what a terminal cause can cost. Every 4xx status
// (429 and 408 included) and corrupt index metadata stay terminal.
func classifyEmbeddingFailure(err error) (*grapherr.Error, bool) {
	if errors.Is(err, openai.ErrInvalidEmbeddingIndex) {
		return grapherr.NewValidationErrorWithCause(opEmbedBatch,
			"embedding response index metadata is invalid or incomplete; the whole batch is discarded; retry the request", err), false
	}
	if statusErr, ok := errors.AsType[*openai.APIStatusError](err); ok {
		if statusErr.HTTPStatusCode() >= 500 {
			return grapherr.NewTransportError(opEmbedBatch, err), true
		}
		return grapherr.QueryError(opEmbedBatch, err), false
	}
	if _, ok := errors.AsType[*openai.TransportError](err); ok {
		return grapherr.NewTransportError(opEmbedBatch, err), true
	}
	return grapherr.NewTransportError(opEmbedBatch, err), true
}

// backoffDuration computes the wait after the n-th failed attempt
// (zero-based): the base doubled n times, clamped to
// [embedderMinWait, embedderMaxWait]; the wait is uniform random in
// [base/2, base], so a sample always lands inside the clamp bounds even
// at the rand endpoints 0 and 1.
func (a *EmbedderAdapter) backoffDuration(n int) time.Duration {
	base := min(embedderWaitBase, embedderMaxWait)
	for range n {
		if base > embedderMaxWait/2 {
			base = embedderMaxWait
			break
		}
		base *= 2
	}
	base = max(base, embedderMinWait)
	half := base / 2
	return half + time.Duration(a.rand()*float64(half))
}
