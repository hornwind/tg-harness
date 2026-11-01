package llm

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math/rand"
	"net/http"
	"time"
)

// maxAttempts is the total attempt budget shared by every failure
// class: one initial try plus three retries, with HTTP-level and
// content-level failures spending the same budget.
const maxAttempts = 4

// statusBodyLimit caps the response excerpt preserved in StatusError so
// a large error page cannot balloon memory.
const statusBodyLimit = 1024

// StatusError carries a non-2xx HTTP status through sanitizers. It is
// deliberately NOT a net.Error: the generation client's transport-error
// rewriting replaces network-shaped errors with plain strings, while
// this distinct struct type passes through untouched. Callers read the
// integer; there is no string-parsing API.
type StatusError struct {
	StatusCode int
	Body       string // truncated response excerpt for diagnostics
}

func (e *StatusError) Error() string {
	return fmt.Sprintf(
		"generation endpoint returned HTTP %d (body: %q); a 4xx status means the server rejected the request itself, a 5xx status is a server failure that may succeed on retry",
		e.StatusCode, e.Body)
}

// WaitFunc sleeps for d, returning early with the ctx error when the
// context finishes first.
type WaitFunc func(ctx context.Context, d time.Duration) error

// RandFunc returns a float in [0,1) for backoff jitter.
type RandFunc func() float64

// statusDoer converts non-2xx responses to typed errors and closes
// their bodies; 2xx responses pass through untouched.
type statusDoer struct {
	inner Doer
}

// NewStatusDoer wraps a Doer: a non-2xx response gets its body CLOSED
// and converts to *StatusError. The result is the Doer handed to the
// generation client, so every non-2xx exchange surfaces as a typed
// status the caller can branch on.
func NewStatusDoer(inner Doer) Doer {
	return &statusDoer{inner: inner}
}

func (d *statusDoer) Do(req *http.Request) (*http.Response, error) {
	resp, err := d.inner.Do(req)
	if err != nil {
		return nil, err
	}
	if resp.StatusCode < 200 || resp.StatusCode > 299 {
		// A read or close failure on an already-failed response carries
		// no actionable signal; a partial excerpt still names the code.
		body, _ := io.ReadAll(io.LimitReader(resp.Body, statusBodyLimit))
		_ = resp.Body.Close()
		return nil, &StatusError{StatusCode: resp.StatusCode, Body: string(body)}
	}
	return resp, nil
}

// retryPolicy holds the attempt-budget configuration with injected
// wait and randomness seams so tests run without sleeping.
type retryPolicy struct {
	wait       WaitFunc
	rand       RandFunc
	minBackoff time.Duration
	maxBackoff time.Duration
	multiplier time.Duration
}

// prodWait is the production wait used by every adapter the package
// constructs. It is a package variable solely so the test binary can
// substitute an instant, cancellation-faithful fake before any adapter
// runs; production always uses the real clock.
var prodWait WaitFunc = sleepFor

// newRetryPolicy returns the production policy: four total attempts and
// randomized exponential backoff bounded to 5-120 seconds with a
// 10-second multiplier, on the real clock and real randomness.
func newRetryPolicy() *retryPolicy {
	return &retryPolicy{
		wait:       prodWait,
		rand:       rand.Float64,
		minBackoff: 5 * time.Second,
		maxBackoff: 120 * time.Second,
		multiplier: 10 * time.Second,
	}
}

// sleepFor blocks for d unless ctx finishes first.
func sleepFor(ctx context.Context, d time.Duration) error {
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return ctx.Err()
	case <-timer.C:
		return nil
	}
}

// Run executes the whole generation ATTEMPT up to four total times. The
// closure does request + content read + JSON decode together, so
// HTTP-level and content-level failures share ONE budget. Retryable:
// HTTP 429, HTTP 5xx, empty content, undecodable content; everything
// else returns after the first attempt. Before returning any failure,
// the ctx error wins: the generation client's sanitizer replaces
// cancellation with a plain non-wrapping error, and this re-check keeps
// cancellation matchable without string parsing.
func (p *retryPolicy) Run(ctx context.Context, attempt func(ctx context.Context) (string, error)) (string, error) {
	var lastErr error
	for i := range maxAttempts {
		if err := ctx.Err(); err != nil {
			return "", err
		}
		result, err := attempt(ctx)
		if err == nil {
			return result, nil
		}
		lastErr = err
		if !isRetryable(err) {
			return "", preferCtx(ctx, err)
		}
		if i == maxAttempts-1 {
			break
		}
		if err := p.wait(ctx, p.backoffDuration(i)); err != nil {
			return "", err
		}
	}
	return "", preferCtx(ctx, fmt.Errorf("generation failed after %d attempts: %w", maxAttempts, lastErr))
}

// preferCtx returns the ctx error when the context is done, so callers
// see the real cancellation instead of a sanitized transport failure.
func preferCtx(ctx context.Context, err error) error {
	if cerr := ctx.Err(); cerr != nil {
		return cerr
	}
	return err
}

// isRetryable reports whether a failed attempt belongs to a transient
// class worth spending the remaining budget on. Only 429 among the 4xx
// statuses retries; every other non-5xx status means the server
// rejected the request itself and would reject it again.
func isRetryable(err error) bool {
	if errors.Is(err, errEmptyResponse) || errors.Is(err, errJSONDecode) {
		return true
	}
	if se, ok := errors.AsType[*StatusError](err); ok {
		return se.StatusCode == http.StatusTooManyRequests || se.StatusCode >= 500
	}
	return false
}

// backoffDuration computes the wait after the n-th failed attempt
// (zero-based): base is the multiplier doubled n times, clamped to
// [minBackoff, maxBackoff]; the wait is uniform random in [base/2,
// base] via RandFunc, so the sample inherits the clamp bounds. The
// doubling loop clamps at the ceiling as it goes, which cannot
// overflow and yields the same result as exponentiating first.
func (p *retryPolicy) backoffDuration(n int) time.Duration {
	base := min(p.multiplier, p.maxBackoff)
	for range n {
		if base > p.maxBackoff/2 {
			base = p.maxBackoff
			break
		}
		base *= 2
	}
	base = max(base, p.minBackoff)
	half := base / 2
	return half + time.Duration(p.rand()*float64(half))
}
