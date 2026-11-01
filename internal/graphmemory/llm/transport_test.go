package llm

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// TestMain swaps the production sleep for an instant fake that still
// honors cancellation, so every adapter-level test in this binary -
// including the frozen adapter suite, whose scripted doers repeat one
// retryable failure forever - exhausts the four-attempt budget without
// real backoff delays.
func TestMain(m *testing.M) {
	prodWait = func(ctx context.Context, _ time.Duration) error { return ctx.Err() }
	os.Exit(m.Run())
}

const validTestContent = `{"name": "Rijksmuseum", "count": 2}`

// closeBody records Close calls on a canned response body.
type closeBody struct {
	io.Reader
	closes int
}

func (b *closeBody) Close() error { b.closes++; return nil }

type scriptedResponse struct {
	status int
	body   string
}

// scriptedDoer answers each call with the next scripted response and
// gives every response its own close-recording body. Calls beyond the
// script answer 400 and set the overflow flag so a runaway retry loop
// is observable instead of silently repeating the last response.
type scriptedDoer struct {
	mu       sync.Mutex
	script   []scriptedResponse
	bodies   []*closeBody
	overflow bool
}

func newScriptedDoer(script ...scriptedResponse) *scriptedDoer {
	return &scriptedDoer{script: script}
}

func (d *scriptedDoer) Do(_ *http.Request) (*http.Response, error) {
	d.mu.Lock()
	defer d.mu.Unlock()
	i := len(d.bodies)
	resp := scriptedResponse{status: http.StatusBadRequest, body: "script exhausted"}
	if i < len(d.script) {
		resp = d.script[i]
	} else {
		d.overflow = true
	}
	b := &closeBody{Reader: strings.NewReader(resp.body)}
	d.bodies = append(d.bodies, b)
	return &http.Response{StatusCode: resp.status, Header: make(http.Header), Body: b}, nil
}

func (d *scriptedDoer) attempts() int {
	d.mu.Lock()
	defer d.mu.Unlock()
	return len(d.bodies)
}

func (d *scriptedDoer) recordedBodies() []*closeBody {
	d.mu.Lock()
	defer d.mu.Unlock()
	return append([]*closeBody(nil), d.bodies...)
}

func (d *scriptedDoer) overflowed() bool {
	d.mu.Lock()
	defer d.mu.Unlock()
	return d.overflow
}

// recordingWait captures the durations the policy requests without
// sleeping, honoring cancellation like the production sleeper does.
type recordingWait struct {
	mu        sync.Mutex
	durations []time.Duration
}

func (w *recordingWait) wait(ctx context.Context, d time.Duration) error {
	w.mu.Lock()
	w.durations = append(w.durations, d)
	w.mu.Unlock()
	return ctx.Err()
}

// seqRand returns a RandFunc walking a fixed sample sequence.
func seqRand(vals ...float64) RandFunc {
	i := 0
	return func() float64 {
		v := vals[min(i, len(vals)-1)]
		i++
		return v
	}
}

// prodBounds returns a policy with the production bounds and an instant
// wait, ready for a per-case rand injection.
func prodBounds(wait WaitFunc) *retryPolicy {
	return &retryPolicy{
		wait:       wait,
		minBackoff: 5 * time.Second,
		maxBackoff: 120 * time.Second,
		multiplier: 10 * time.Second,
	}
}

func chatCompletionBody(t *testing.T, content string) string {
	t.Helper()
	encoded, err := json.Marshal(content)
	if err != nil {
		t.Fatalf("marshaling the canned content failed: %v", err)
	}
	return fmt.Sprintf(`{"choices":[{"message":{"content":%s}}]}`, encoded)
}

func mustTestAdapter(t *testing.T, doer Doer) LLMClient {
	t.Helper()
	cl, err := NewAdapter(AdapterConfig{
		DefaultModel: "default-m",
		SmallModel:   "small-m",
		BaseURL:      "https://llm.test/v1",
		APIKey:       "test-key",
		Doer:         doer,
	})
	if err != nil {
		t.Fatalf("NewAdapter failed: %v", err)
	}
	return cl
}

func oneTestMessage() []Message {
	return []Message{{Role: RoleUser, Text: "extract"}}
}

func testResponseSchema() *Schema {
	return &Schema{
		Name: "TestResponse",
		Properties: []Property{
			{Name: "name", Type: "string", Required: true, Title: "Name"},
			{Name: "count", Type: "integer", Title: "Count"},
		},
	}
}

func TestRetryExhaustionFourTotalAttempts(t *testing.T) {
	t.Parallel()
	// Each sequence puts ONE retryable class at the leading position and
	// repeats it; that class alone must consume the full budget of
	// exactly four attempts.
	classes := []struct {
		name string
		fail func() error
	}{
		{"rate limit 429", func() error { return &StatusError{StatusCode: http.StatusTooManyRequests} }},
		{"server error 5xx", func() error { return &StatusError{StatusCode: http.StatusInternalServerError} }},
		{"empty content", func() error { return grapherr.NewTransportError(opGenerate, errEmptyResponse) }},
		{"json decode failure", func() error {
			return grapherr.NewTransportError(opGenerate, fmt.Errorf("%w: trailing prose", errJSONDecode))
		}},
	}
	for _, class := range classes {
		t.Run(class.name, func(t *testing.T) {
			t.Parallel()
			w := &recordingWait{}
			p := prodBounds(w.wait)
			p.rand = seqRand(0.5)
			attempts := 0
			_, err := p.Run(t.Context(), func(context.Context) (string, error) {
				attempts++
				return "", class.fail()
			})
			if err == nil {
				t.Fatal("exhaustion must fail")
			}
			if attempts != maxAttempts {
				t.Fatalf("attempts = %d, want exactly %d", attempts, maxAttempts)
			}
			if got := len(w.durations); got != maxAttempts-1 {
				t.Fatalf("waits = %d, want exactly %d", got, maxAttempts-1)
			}
			if !strings.Contains(err.Error(), "4 attempts") {
				t.Fatalf("the exhaustion error must name the attempt count: %v", err)
			}
		})
	}
	t.Run("different retryable class on the final attempt", func(t *testing.T) {
		t.Parallel()
		// The budget is class-agnostic: three 5xx failures then a 429
		// still exhaust, and the reported error wraps the LAST failure.
		p := prodBounds(func(context.Context, time.Duration) error { return nil })
		p.rand = seqRand(0.5)
		attempts := 0
		_, err := p.Run(t.Context(), func(context.Context) (string, error) {
			attempts++
			if attempts < maxAttempts {
				return "", &StatusError{StatusCode: http.StatusInternalServerError}
			}
			return "", &StatusError{StatusCode: http.StatusTooManyRequests}
		})
		if attempts != maxAttempts {
			t.Fatalf("attempts = %d, want exactly %d", attempts, maxAttempts)
		}
		se, ok := errors.AsType[*StatusError](err)
		if !ok || se.StatusCode != http.StatusTooManyRequests {
			t.Fatalf("the exhaustion error must wrap the last attempt's failure: %v", err)
		}
	})
}

func TestRetrySuccessStopsEarly(t *testing.T) {
	t.Parallel()
	w := &recordingWait{}
	p := prodBounds(w.wait)
	p.rand = seqRand(0.5)
	attempts := 0
	out, err := p.Run(t.Context(), func(context.Context) (string, error) {
		attempts++
		if attempts < 3 {
			return "", &StatusError{StatusCode: http.StatusTooManyRequests}
		}
		return validTestContent, nil
	})
	if err != nil {
		t.Fatalf("a retryable sequence followed by success must succeed: %v", err)
	}
	if out != validTestContent {
		t.Fatalf("result = %q, want the successful attempt's output", out)
	}
	if attempts != 3 {
		t.Fatalf("attempts = %d, want 3 (stop at the first success)", attempts)
	}
	if got := len(w.durations); got != 2 {
		t.Fatalf("waits = %d, want exactly 2 (no wait after success)", got)
	}
}

func TestNonRetryable4xxSingleAttempt(t *testing.T) {
	t.Parallel()
	// Every 4xx other than 429 means the server rejected the request
	// itself; one attempt, query kind, typed status preserved.
	for _, status := range []int{
		http.StatusBadRequest,
		http.StatusUnauthorized,
		http.StatusNotFound,
		http.StatusRequestTimeout,
		http.StatusUnprocessableEntity,
	} {
		t.Run(fmt.Sprintf("HTTP %d", status), func(t *testing.T) {
			t.Parallel()
			doer := newScriptedDoer(scriptedResponse{
				status: status,
				body:   `{"error":{"message":"the server rejected this request"}}`,
			})
			cl := mustTestAdapter(t, doer)
			_, err := cl.Generate(t.Context(), TierDefault, oneTestMessage(), testResponseSchema())
			if err == nil {
				t.Fatal("a non-retryable 4xx must fail the call")
			}
			if got := doer.attempts(); got != 1 {
				t.Fatalf("attempts = %d, want exactly 1", got)
			}
			gerr, ok := errors.AsType[*grapherr.Error](err)
			if !ok || gerr.Kind != grapherr.KindQuery {
				t.Fatalf("a non-retryable 4xx must classify as a query failure: %v", err)
			}
			se, ok := errors.AsType[*StatusError](err)
			if !ok || se.StatusCode != status {
				t.Fatalf("the status must survive as a typed error: %v", err)
			}
		})
	}
}

func TestSchemaValidationMismatchDoesNotRetry(t *testing.T) {
	t.Parallel()
	// A valid 200 carrying JSON that fails the local schema check is not
	// a transport class: validation runs once, after the attempt path
	// concludes, and never spends retry budget.
	doer := newScriptedDoer(scriptedResponse{status: http.StatusOK, body: chatCompletionBody(t, `{"count": 1}`)})
	cl := mustTestAdapter(t, doer)
	_, err := cl.Generate(t.Context(), TierDefault, oneTestMessage(), testResponseSchema())
	if err == nil {
		t.Fatal("content missing a required property must fail validation")
	}
	if got := doer.attempts(); got != 1 {
		t.Fatalf("attempts = %d, want exactly 1 (a schema mismatch never retries)", got)
	}
	gerr, ok := errors.AsType[*grapherr.Error](err)
	if !ok || gerr.Kind != grapherr.KindValidation {
		t.Fatalf("a schema mismatch must classify as validation: %v", err)
	}
}

func TestStatusSurvivesAsTypedError(t *testing.T) {
	t.Parallel()
	// The full path - status wrapper through the in-tree generation
	// client, whose error sanitizer rewrites network-shaped errors with
	// plain strings - must deliver the typed status intact.
	doer := newScriptedDoer(scriptedResponse{
		status: http.StatusUnauthorized,
		body:   `{"error":{"message":"bad key"}}`,
	})
	cl := mustTestAdapter(t, doer)
	_, err := cl.Generate(t.Context(), TierDefault, oneTestMessage(), testResponseSchema())
	se, ok := errors.AsType[*StatusError](err)
	if !ok {
		t.Fatalf("the error does not carry a typed status after the generation client path: %v", err)
	}
	if se.StatusCode != http.StatusUnauthorized {
		t.Fatalf("status = %d, want %d", se.StatusCode, http.StatusUnauthorized)
	}
	if !strings.Contains(se.Body, "bad key") {
		t.Fatalf("the response body excerpt was lost: %q", se.Body)
	}
	if got := doer.attempts(); got != 1 {
		t.Fatalf("attempts = %d, want 1", got)
	}
}

// blockingDoer holds each request in flight until its context finishes,
// mirroring a real transport call interrupted mid-exchange.
type blockingDoer struct {
	entered chan struct{}
	once    sync.Once
}

func newBlockingDoer() *blockingDoer {
	return &blockingDoer{entered: make(chan struct{})}
}

func (d *blockingDoer) Do(req *http.Request) (*http.Response, error) {
	d.once.Do(func() { close(d.entered) })
	<-req.Context().Done()
	return nil, req.Context().Err()
}

func TestSanitizerDoesNotEraseCancellation(t *testing.T) {
	t.Parallel()
	// The in-tree client's sanitizer replaces context.Canceled with a
	// plain non-wrapping error. A mid-flight cancellation must still
	// surface as the real ctx error through the adapter-boundary
	// re-check, on the full generation-client path.
	doer := newBlockingDoer()
	cl := mustTestAdapter(t, doer)
	ctx, cancel := context.WithCancel(t.Context())
	done := make(chan error, 1)
	go func() {
		_, err := cl.Generate(ctx, TierDefault, oneTestMessage(), testResponseSchema())
		done <- err
	}()
	select {
	case <-doer.entered:
	case <-time.After(5 * time.Second):
		t.Fatal("the request never reached the transport")
	}
	cancel()
	err := <-done
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("the returned error does not match context.Canceled: %v", err)
	}
	gerr, ok := errors.AsType[*grapherr.Error](err)
	if !ok || gerr.Kind != grapherr.KindCancelled {
		t.Fatalf("a canceled call must classify as canceled: %v", err)
	}
}

// cancelingDoer cancels the call context and then answers with a 5xx,
// so the retryable transport failure and the cancellation race.
type cancelingDoer struct {
	cancel func()
	calls  int
}

func (d *cancelingDoer) Do(*http.Request) (*http.Response, error) {
	d.calls++
	d.cancel()
	b := &closeBody{Reader: strings.NewReader("upstream down")}
	return &http.Response{StatusCode: http.StatusBadGateway, Header: make(http.Header), Body: b}, nil
}

func TestCancellationPreservedOverTransportError(t *testing.T) {
	t.Parallel()
	// A retryable 5xx racing a cancellation must report the
	// cancellation, never the 5xx, and the transport must see exactly
	// one request.
	ctx, cancel := context.WithCancel(t.Context())
	doer := &cancelingDoer{cancel: cancel}
	cl := mustTestAdapter(t, doer)
	_, err := cl.Generate(ctx, TierDefault, oneTestMessage(), testResponseSchema())
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("cancellation must win over the transport error: %v", err)
	}
	if _, ok := errors.AsType[*StatusError](err); ok {
		t.Fatalf("the 5xx must not be the reported failure once canceled: %v", err)
	}
	if doer.calls != 1 {
		t.Fatalf("transport requests = %d, want 1 (no retries after cancellation)", doer.calls)
	}
}

func TestCancellationDuringBackoffWait(t *testing.T) {
	t.Parallel()
	// The wait is interrupted by a cancellation: the second attempt must
	// never fire and the returned error matches context.Canceled.
	ctx, cancel := context.WithCancel(t.Context())
	w := &recordingWait{}
	p := prodBounds(func(ctx context.Context, d time.Duration) error {
		_ = w.wait(ctx, d)
		cancel()
		return ctx.Err()
	})
	p.rand = seqRand(0.5)
	attempts := 0
	_, err := p.Run(ctx, func(context.Context) (string, error) {
		attempts++
		return "", &StatusError{StatusCode: http.StatusTooManyRequests}
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("the returned error does not match context.Canceled: %v", err)
	}
	if attempts != 1 {
		t.Fatalf("attempts = %d, want 1 (the second attempt must never fire)", attempts)
	}
	if got := len(w.durations); got != 1 {
		t.Fatalf("waits = %d, want 1", got)
	}
}

func TestNoRetryLoopWhenWaitCancelled(t *testing.T) {
	t.Parallel()
	// A wait reporting cancellation terminates Run with that error even
	// though Run's own context is still alive: the loop must trust the
	// wait seam and stop instead of dispatching another attempt.
	w := &recordingWait{}
	p := prodBounds(func(ctx context.Context, d time.Duration) error {
		_ = w.wait(ctx, d)
		return context.Canceled
	})
	p.rand = seqRand(0.5)
	attempts := 0
	_, err := p.Run(t.Context(), func(context.Context) (string, error) {
		attempts++
		return "", &StatusError{StatusCode: http.StatusInternalServerError}
	})
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("the returned error does not match context.Canceled: %v", err)
	}
	if attempts != 1 {
		t.Fatalf("attempts = %d, want 1 (the loop must stop at the first canceled wait)", attempts)
	}
	if got := len(w.durations); got != 1 {
		t.Fatalf("waits = %d, want 1", got)
	}
}

func TestBackoffSequencePinned(t *testing.T) {
	t.Parallel()
	t.Run("formula", func(t *testing.T) {
		t.Parallel()
		// base = clamp(multiplier*2^n, min, max); wait = base/2 + rand*(base/2),
		// exactly the definition the policy owns.
		cases := []struct {
			n    int
			r    float64
			want time.Duration
		}{
			{0, 0, 5 * time.Second},
			{0, 0.25, 6250 * time.Millisecond},
			{0, 0.5, 7500 * time.Millisecond},
			{0, 0.75, 8750 * time.Millisecond},
			{1, 0, 10 * time.Second},
			{1, 0.25, 12500 * time.Millisecond},
			{2, 0.5, 30 * time.Second},
			{2, 0.75, 35 * time.Second},
			{3, 0.5, 60 * time.Second},
			{4, 0, 60 * time.Second}, // 10s*2^4 = 160s clamps to 120s
			{4, 0.5, 90 * time.Second},
			{5, 0.75, 105 * time.Second},
			{10, 0.5, 90 * time.Second}, // saturated at the ceiling
		}
		for _, c := range cases {
			p := prodBounds(func(context.Context, time.Duration) error { return nil })
			p.rand = seqRand(c.r)
			if got := p.backoffDuration(c.n); got != c.want {
				t.Fatalf("backoffDuration(%d) with rand %v = %v, want %v", c.n, c.r, got, c.want)
			}
		}
	})
	t.Run("min backoff lifts a small multiplier", func(t *testing.T) {
		t.Parallel()
		p := prodBounds(func(context.Context, time.Duration) error { return nil })
		p.multiplier = time.Second
		p.rand = seqRand(0.5)
		// n=0: base 1s clamps up to 5s; wait = 2.5s + 1.25s.
		if got := p.backoffDuration(0); got != 3750*time.Millisecond {
			t.Fatalf("backoffDuration(0) = %v, want 3.75s", got)
		}
		// n=3: base 8s exceeds the floor; wait = 4s + 2s.
		if got := p.backoffDuration(3); got != 6*time.Second {
			t.Fatalf("backoffDuration(3) = %v, want 6s", got)
		}
	})
	t.Run("run requests the pinned sequence between attempts", func(t *testing.T) {
		t.Parallel()
		w := &recordingWait{}
		p := prodBounds(w.wait)
		p.rand = seqRand(0.5, 0, 0.75)
		attempts := 0
		_, err := p.Run(t.Context(), func(context.Context) (string, error) {
			attempts++
			return "", &StatusError{StatusCode: http.StatusTooManyRequests}
		})
		if err == nil {
			t.Fatal("exhaustion must fail")
		}
		want := []time.Duration{7500 * time.Millisecond, 10 * time.Second, 35 * time.Second}
		if len(w.durations) != len(want) {
			t.Fatalf("requested waits = %v, want %v", w.durations, want)
		}
		for i := range want {
			if w.durations[i] != want[i] {
				t.Fatalf("wait %d = %v, want %v (full sequence %v)", i, w.durations[i], want[i], w.durations)
			}
		}
	})
}

func TestResponseBodyClosedOncePerAttempt(t *testing.T) {
	t.Parallel()
	t.Run("failed attempts close exactly once each", func(t *testing.T) {
		t.Parallel()
		// 500 (closed by the status wrapper), 200 with empty content
		// (closed by the generation client after decoding), 429 and 503
		// (status wrapper) - then exhaustion.
		doer := newScriptedDoer(
			scriptedResponse{status: http.StatusInternalServerError, body: "boom"},
			scriptedResponse{status: http.StatusOK, body: chatCompletionBody(t, "")},
			scriptedResponse{status: http.StatusTooManyRequests, body: "slow down"},
			scriptedResponse{status: http.StatusServiceUnavailable, body: "down"},
		)
		cl := mustTestAdapter(t, doer)
		_, err := cl.Generate(t.Context(), TierDefault, oneTestMessage(), testResponseSchema())
		if err == nil {
			t.Fatal("the sequence must exhaust and fail")
		}
		if got := doer.attempts(); got != maxAttempts {
			t.Fatalf("attempts = %d, want %d", got, maxAttempts)
		}
		for i, b := range doer.recordedBodies() {
			if b.closes != 1 {
				t.Fatalf("attempt %d body closed %d times, want exactly 1", i+1, b.closes)
			}
		}
	})
	t.Run("success closes exactly once", func(t *testing.T) {
		t.Parallel()
		doer := newScriptedDoer(
			scriptedResponse{status: http.StatusTooManyRequests, body: "slow down"},
			scriptedResponse{status: http.StatusOK, body: chatCompletionBody(t, validTestContent)},
		)
		cl := mustTestAdapter(t, doer)
		if _, err := cl.Generate(t.Context(), TierDefault, oneTestMessage(), testResponseSchema()); err != nil {
			t.Fatalf("the second attempt must succeed: %v", err)
		}
		for i, b := range doer.recordedBodies() {
			if b.closes != 1 {
				t.Fatalf("attempt %d body closed %d times, want exactly 1", i+1, b.closes)
			}
		}
		if doer.overflowed() {
			t.Fatal("a success must stop the retry loop; extra requests were made")
		}
	})
}

func TestAdapterExhaustionKindSplit(t *testing.T) {
	t.Parallel()
	// Status under 500 (429 included) keeps query kind even on
	// exhaustion; 5xx stays transport. The retry loop owns retrying,
	// the kind owns classification.
	t.Run("429 exhaustion classifies as query", func(t *testing.T) {
		t.Parallel()
		doer := newScriptedDoer(
			scriptedResponse{status: http.StatusTooManyRequests, body: "slow down"},
			scriptedResponse{status: http.StatusTooManyRequests, body: "slow down"},
			scriptedResponse{status: http.StatusTooManyRequests, body: "slow down"},
			scriptedResponse{status: http.StatusTooManyRequests, body: "slow down"},
		)
		cl := mustTestAdapter(t, doer)
		_, err := cl.Generate(t.Context(), TierDefault, oneTestMessage(), testResponseSchema())
		gerr, ok := errors.AsType[*grapherr.Error](err)
		if !ok || gerr.Kind != grapherr.KindQuery {
			t.Fatalf("429 exhaustion must classify as a query failure: %v", err)
		}
		if got := doer.attempts(); got != maxAttempts {
			t.Fatalf("attempts = %d, want %d", got, maxAttempts)
		}
	})
	t.Run("5xx exhaustion classifies as transport", func(t *testing.T) {
		t.Parallel()
		doer := newScriptedDoer(
			scriptedResponse{status: http.StatusInternalServerError, body: "boom"},
			scriptedResponse{status: http.StatusBadGateway, body: "boom"},
			scriptedResponse{status: http.StatusServiceUnavailable, body: "down"},
			scriptedResponse{status: http.StatusGatewayTimeout, body: "down"},
		)
		cl := mustTestAdapter(t, doer)
		_, err := cl.Generate(t.Context(), TierDefault, oneTestMessage(), testResponseSchema())
		gerr, ok := errors.AsType[*grapherr.Error](err)
		if !ok || gerr.Kind != grapherr.KindTransport {
			t.Fatalf("5xx exhaustion must classify as a transport failure: %v", err)
		}
		if got := doer.attempts(); got != maxAttempts {
			t.Fatalf("attempts = %d, want %d", got, maxAttempts)
		}
	})
}

func TestProductionRetryDefaults(t *testing.T) {
	t.Parallel()
	p := newRetryPolicy()
	if p.multiplier != 10*time.Second || p.minBackoff != 5*time.Second || p.maxBackoff != 120*time.Second {
		t.Fatalf(
			"production bounds = multiplier %v, min %v, max %v; want 10s/5s/120s",
			p.multiplier, p.minBackoff, p.maxBackoff)
	}
	if p.wait == nil {
		t.Fatal("the production policy must carry a wait seam")
	}
	if r := p.rand(); r < 0 || r >= 1 {
		t.Fatalf("the production rand returned %v, want a sample in [0,1)", r)
	}
}
