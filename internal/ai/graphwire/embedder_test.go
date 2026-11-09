package graphwire

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/embedders"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// embedItem and embedResp mirror the OpenAI embeddings response shape
// the vendored client decodes.
type embedItem struct {
	Object    string    `json:"object"`
	Embedding []float32 `json:"embedding"`
	Index     int       `json:"index"`
}

type embedResp struct {
	Object string      `json:"object"`
	Data   []embedItem `json:"data"`
	Model  string      `json:"model"`
}

// embedResponse builds a response whose result position p carries index
// indexes[p] and a width-wide vector whose every coordinate is
// float32(index)+1, making the position-to-index mapping observable in
// the decoded vectors.
func embedResponse(t *testing.T, indexes []int, width int) string {
	t.Helper()
	data := make([]embedItem, 0, len(indexes))
	for _, idx := range indexes {
		vec := make([]float32, width)
		for j := range vec {
			vec[j] = float32(idx) + 1
		}
		data = append(data, embedItem{Object: "embedding", Embedding: vec, Index: idx})
	}
	body, err := json.Marshal(embedResp{Object: "list", Data: data, Model: "test-embedding-model"})
	require.NoError(t, err)
	return string(body)
}

// embedReply is one scripted embeddings response; status 0 means 200 and
// delay optionally holds the reply past a caller deadline.
type embedReply struct {
	status int
	body   string
	delay  time.Duration
}

// embedServer serves the script in order (the last reply repeats) and
// exposes the request counter plus the last captured request body. The
// real vendored client issues the POSTs against it.
func embedServer(t *testing.T, script ...embedReply) (*httptest.Server, *atomic.Int32, *bodyCapture) {
	t.Helper()
	var hits atomic.Int32
	capture := &bodyCapture{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		idx := min(int(hits.Add(1))-1, len(script)-1)
		if body, readErr := io.ReadAll(r.Body); readErr == nil {
			capture.set(body)
		}
		reply := script[idx]
		if reply.delay > 0 {
			time.Sleep(reply.delay)
		}
		w.Header().Set("Content-Type", "application/json")
		if reply.status != 0 {
			w.WriteHeader(reply.status)
		}
		_, _ = w.Write([]byte(reply.body))
	}))
	t.Cleanup(srv.Close)
	return srv, &hits, capture
}

// registerTestEmbedder builds a real-registry Registered entry aimed at
// baseURL with a fixed small dimension; the registry constructs the real
// dedicated client.
func registerTestEmbedder(t *testing.T, baseURL string, timeout time.Duration) embedders.Registered {
	t.Helper()
	registry := embedders.NewRegistry()
	require.NoError(t, registry.Register(embedders.Entry{
		Name:       "test-embedder",
		BaseURL:    baseURL,
		APIKey:     "test-key",
		Model:      "test-embedding-model",
		Dimensions: 4,
		Timeout:    timeout,
	}))
	reg, err := registry.Get("test-embedder")
	require.NoError(t, err)
	return reg
}

// waitRecorder captures backoff waits and completes them instantly.
type waitRecorder struct {
	waits []time.Duration
}

func (w *waitRecorder) wait(_ context.Context, d time.Duration) error {
	w.waits = append(w.waits, d)
	return nil
}

// requireErrKind asserts the error is a *grapherr.Error of the wanted
// kind.
func requireErrKind(t *testing.T, err error, want grapherr.Kind) {
	t.Helper()
	require.Error(t, err)
	gerr, ok := errors.AsType[*grapherr.Error](err)
	require.True(t, ok, "error is not a *grapherr.Error: %v", err)
	assert.Equal(t, want, gerr.Kind)
}

// halfRand is the deterministic jitter sample: attempt 0 waits 1.5 s,
// attempt 1 waits 3 s.
func halfRand() float64 { return 0.5 }

func TestEmbedBatchEmptyInputNoRequest(t *testing.T) {
	srv, hits, _ := embedServer(t, embedReply{body: embedResponse(t, []int{0}, 4)})
	reg := registerTestEmbedder(t, srv.URL, 30*time.Second)
	emb := NewEmbedderAdapter(reg)

	for _, input := range [][]string{nil, {}} {
		got, err := emb.EmbedBatch(t.Context(), input)
		require.NoError(t, err)
		require.NotNil(t, got)
		assert.Empty(t, got)
	}
	assert.Equal(t, int32(0), hits.Load())
}

func TestEmbedBatchOnePostPerAttempt(t *testing.T) {
	srv, hits, bodies := embedServer(t, embedReply{body: embedResponse(t, []int{0, 1}, 4)})
	reg := registerTestEmbedder(t, srv.URL, 30*time.Second)
	emb := NewEmbedderAdapter(reg)

	got, err := emb.EmbedBatch(t.Context(), []string{"alpha", "beta"})
	require.NoError(t, err)
	require.Len(t, got, 2)
	assert.Equal(t, int32(1), hits.Load())

	var payload struct {
		Model      string   `json:"model"`
		Input      []string `json:"input"`
		Dimensions int      `json:"dimensions"`
	}
	require.NoError(t, json.Unmarshal(bodies.get(), &payload))
	assert.Equal(t, "test-embedding-model", payload.Model)
	assert.Equal(t, []string{"alpha", "beta"}, payload.Input)
	assert.Equal(t, 4, payload.Dimensions)
}

func TestEmbedBatchRestoresOrder(t *testing.T) {
	// Result positions carry shuffled indexes [1, 0, 2]; the vendored
	// client must deliver the vectors back in input order.
	srv, hits, _ := embedServer(t, embedReply{body: embedResponse(t, []int{1, 0, 2}, 4)})
	reg := registerTestEmbedder(t, srv.URL, 30*time.Second)
	emb := NewEmbedderAdapter(reg)

	got, err := emb.EmbedBatch(t.Context(), []string{"one", "two", "three"})
	require.NoError(t, err)
	require.Len(t, got, 3)
	for i, vec := range got {
		require.Len(t, vec, 4)
		for _, val := range vec {
			assert.Equal(t, float32(i)+1, val)
		}
	}
	assert.Equal(t, int32(1), hits.Load())
}

func TestEmbedBatchRejectsMalformed(t *testing.T) {
	cases := []struct {
		name         string
		respBody     string
		wantSentinel bool
	}{
		{"duplicate index", embedResponse(t, []int{0, 0}, 4), true},
		{"missing index", embedResponse(t, []int{0}, 4), true},
		{"out of range index", embedResponse(t, []int{0, 5}, 4), true},
		{"wrong width", embedResponse(t, []int{0, 1}, 3), false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			srv, hits, _ := embedServer(t, embedReply{body: tc.respBody})
			reg := registerTestEmbedder(t, srv.URL, 30*time.Second)
			emb := NewEmbedderAdapter(reg)

			got, err := emb.EmbedBatch(t.Context(), []string{"a", "b"})
			requireErrKind(t, err, grapherr.KindValidation)
			assert.Empty(t, got)
			// Shape and index failures are terminal: exactly one attempt.
			assert.Equal(t, int32(1), hits.Load())
			if tc.wantSentinel {
				assert.ErrorIs(t, err, openai.ErrInvalidEmbeddingIndex)
			} else {
				assert.NotErrorIs(t, err, openai.ErrInvalidEmbeddingIndex)
			}
		})
	}

	t.Run("non finite coordinates", func(t *testing.T) {
		// JSON cannot carry NaN or Inf, so the finiteness gate is
		// verified directly on the validator.
		nanVec := []float32{1, float32(math.NaN()), 3, 4}
		infVec := []float32{1, 2, 3, float32(math.Inf(1))}
		for _, vec := range [][]float32{nanVec, infVec} {
			err := validateVectors([][]float32{vec}, 1, 4, "test-embedder")
			requireErrKind(t, err, grapherr.KindValidation)
		}
		// Count gate, likewise direct: through the real client a count
		// mismatch always surfaces as invalid index metadata first.
		err := validateVectors([][]float32{{1, 2, 3, 4}}, 2, 4, "test-embedder")
		requireErrKind(t, err, grapherr.KindValidation)
	})
}

func TestClassifyEmbeddingFailureKinds(t *testing.T) {
	cases := []struct {
		name      string
		err       error
		want      grapherr.Kind
		wantRetry bool
	}{
		{
			name:      "invalid index metadata is terminal validation",
			err:       fmt.Errorf("wrapped sentinel: %w", openai.ErrInvalidEmbeddingIndex),
			want:      grapherr.KindValidation,
			wantRetry: false,
		},
		{
			name:      "http 400 is terminal query",
			err:       &openai.APIStatusError{StatusCode: http.StatusBadRequest},
			want:      grapherr.KindQuery,
			wantRetry: false,
		},
		{
			name:      "http 408 is terminal query",
			err:       &openai.APIStatusError{StatusCode: http.StatusRequestTimeout},
			want:      grapherr.KindQuery,
			wantRetry: false,
		},
		{
			name:      "http 429 is terminal query",
			err:       &openai.APIStatusError{StatusCode: http.StatusTooManyRequests},
			want:      grapherr.KindQuery,
			wantRetry: false,
		},
		{
			name:      "http 500 is retryable transport",
			err:       &openai.APIStatusError{StatusCode: http.StatusInternalServerError},
			want:      grapherr.KindTransport,
			wantRetry: true,
		},
		{
			name:      "http 503 is retryable transport",
			err:       &openai.APIStatusError{StatusCode: http.StatusServiceUnavailable},
			want:      grapherr.KindTransport,
			wantRetry: true,
		},
		{
			name:      "unrecognized failure is retryable transport",
			err:       errors.New("decode response: invalid character '{'"),
			want:      grapherr.KindTransport,
			wantRetry: true,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			classified, retryable := classifyEmbeddingFailure(tc.err)
			requireErrKind(t, classified, tc.want)
			assert.Equal(t, tc.wantRetry, retryable)
			assert.ErrorIs(t, classified, tc.err, "the classified error must keep wrapping its cause")
		})
	}
}

func TestEmbedBatchRetryTransportOnly(t *testing.T) {
	t.Run("connection refused exhausts budget", func(t *testing.T) {
		// Port 1 on loopback has no listener: every dial is refused,
		// a Transport failure, while the invocation stays live.
		reg := registerTestEmbedder(t, "http://127.0.0.1:1", 30*time.Second)
		rec := &waitRecorder{}
		emb := NewEmbedderAdapter(reg, WithEmbedderWait(rec.wait), WithEmbedderRand(halfRand))

		got, err := emb.EmbedBatch(t.Context(), []string{"a", "b"})
		requireErrKind(t, err, grapherr.KindTransport)
		assert.Empty(t, got)
		assert.Contains(t, err.Error(), "after 3 attempts")
		// Two waits prove three total attempts (last attempt does not wait).
		assert.Equal(t, []time.Duration{1500 * time.Millisecond, 3 * time.Second}, rec.waits)
		for _, d := range rec.waits {
			assert.GreaterOrEqual(t, d, embedderMinWait)
			assert.LessOrEqual(t, d, embedderMaxWait)
		}
	})

	t.Run("http 500 retries then succeeds", func(t *testing.T) {
		srv, hits, _ := embedServer(t,
			embedReply{status: 500},
			embedReply{status: 500},
			embedReply{body: embedResponse(t, []int{0, 1}, 4)},
		)
		reg := registerTestEmbedder(t, srv.URL, 30*time.Second)
		rec := &waitRecorder{}
		emb := NewEmbedderAdapter(reg, WithEmbedderWait(rec.wait), WithEmbedderRand(halfRand))

		got, err := emb.EmbedBatch(t.Context(), []string{"a", "b"})
		require.NoError(t, err)
		require.Len(t, got, 2)
		assert.Equal(t, int32(3), hits.Load())
		assert.Equal(t, []time.Duration{1500 * time.Millisecond, 3 * time.Second}, rec.waits)
	})

	t.Run("backoff clamp", func(t *testing.T) {
		for _, tc := range []struct {
			name string
			rand float64
		}{{"rand zero", 0}, {"rand one", 1}} {
			t.Run(tc.name, func(t *testing.T) {
				a := &EmbedderAdapter{rand: func() float64 { return tc.rand }}
				for n := range 6 {
					d := a.backoffDuration(n)
					assert.GreaterOrEqual(t, d, embedderMinWait)
					assert.LessOrEqual(t, d, embedderMaxWait)
				}
			})
		}
	})
}

func TestEmbedBatchUnrecognizedFailureRetriesToExhaustion(t *testing.T) {
	// A 200 whose body is not JSON takes the unrecognized branch of the
	// classifier: the vendored client reports the decode failure without a
	// typed wrapper.
	srv, hits, _ := embedServer(t, embedReply{body: "{not json"})
	reg := registerTestEmbedder(t, srv.URL, 30*time.Second)
	rec := &waitRecorder{}
	emb := NewEmbedderAdapter(reg, WithEmbedderWait(rec.wait), WithEmbedderRand(halfRand))

	got, err := emb.EmbedBatch(t.Context(), []string{"a", "b"})
	requireErrKind(t, err, grapherr.KindTransport)
	assert.Empty(t, got, "a failed batch must not return partial vectors")
	assert.Equal(t, int32(3), hits.Load(), "an unrecognized failure consumes the full three-attempt budget")
	assert.Equal(t, []time.Duration{1500 * time.Millisecond, 3 * time.Second}, rec.waits,
		"two waits prove three attempts; halfRand fixes the ladder")
	assert.Contains(t, err.Error(), "after 3 attempts")
}

func TestEmbedBatchTerminalStatuses(t *testing.T) {
	for _, status := range []int{http.StatusTooManyRequests, http.StatusRequestTimeout} {
		t.Run(fmt.Sprintf("status_%d", status), func(t *testing.T) {
			srv, hits, _ := embedServer(t, embedReply{status: status})
			reg := registerTestEmbedder(t, srv.URL, 30*time.Second)
			rec := &waitRecorder{}
			emb := NewEmbedderAdapter(reg, WithEmbedderWait(rec.wait), WithEmbedderRand(halfRand))

			got, err := emb.EmbedBatch(t.Context(), []string{"a"})
			requireErrKind(t, err, grapherr.KindQuery)
			assert.Empty(t, got)
			assert.Equal(t, int32(1), hits.Load())
			assert.Empty(t, rec.waits)
		})
	}
}

func TestEmbedBatchInvocationDeadline(t *testing.T) {
	// The entry timeout bounds the whole invocation and equals the
	// per-roundtrip http.Client timeout (production shape): the reply is
	// held past both, so the invocation context is expired at the
	// boundary and cancellation wins over the transport-looking failure.
	srv, hits, _ := embedServer(t, embedReply{status: 500, delay: 200 * time.Millisecond})
	reg := registerTestEmbedder(t, srv.URL, 25*time.Millisecond)
	rec := &waitRecorder{}
	emb := NewEmbedderAdapter(reg, WithEmbedderWait(rec.wait), WithEmbedderRand(halfRand))

	got, err := emb.EmbedBatch(t.Context(), []string{"a"})
	requireErrKind(t, err, grapherr.KindCancelled)
	assert.ErrorIs(t, err, context.DeadlineExceeded)
	assert.Empty(t, got)
	// Not retried: at most one attempt and zero waits.
	assert.LessOrEqual(t, hits.Load(), int32(1))
	assert.Empty(t, rec.waits)
}

func TestEmbedBatchParentCancel(t *testing.T) {
	srv, hits, _ := embedServer(t, embedReply{status: 500})
	reg := registerTestEmbedder(t, srv.URL, 30*time.Second)
	parentCtx, parentCancel := context.WithCancel(t.Context())
	var waits atomic.Int32
	// The wait seam mirrors the real sleep: the caller cancels during the
	// backoff window and the wait returns the context error.
	emb := NewEmbedderAdapter(reg,
		WithEmbedderWait(func(c context.Context, _ time.Duration) error {
			waits.Add(1)
			parentCancel()
			return c.Err()
		}),
		WithEmbedderRand(halfRand),
	)

	got, err := emb.EmbedBatch(parentCtx, []string{"a"})
	requireErrKind(t, err, grapherr.KindCancelled)
	assert.ErrorIs(t, err, context.Canceled)
	assert.Empty(t, got)
	assert.Equal(t, int32(1), hits.Load())
	assert.Equal(t, int32(1), waits.Load())
}
