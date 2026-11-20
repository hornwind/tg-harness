package embedder_test

import (
	"context"
	"encoding/json"
	"errors"
	"io"
	"net"
	"net/http"
	"os"
	"syscall"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// fakeBody serves its bytes first, then fails every further read with
// readErr (io.EOF when nil); it records Close so tests can prove the
// response body is never leaked, whatever the failure.
type fakeBody struct {
	data    string
	readErr error
	closed  bool
}

func (b *fakeBody) Read(p []byte) (int, error) {
	if b.data != "" {
		n := copy(p, b.data)
		b.data = b.data[n:]
		return n, nil
	}
	if b.readErr != nil {
		return 0, b.readErr
	}
	return 0, io.EOF
}

func (b *fakeBody) Close() error {
	b.closed = true
	return nil
}

// resetByPeer is the canonical connection-class read failure.
func resetByPeer() error {
	return &net.OpError{Op: "read", Net: "tcp", Err: os.NewSyscallError("read", syscall.ECONNRESET)}
}

// embedderVia returns a client whose HTTP traffic goes through f, so the
// tests drive the post-headers body path without a live listener.
func embedderVia(t *testing.T, f transportFunc) embedder.Embedder {
	t.Helper()
	emb, err := embedder.New(embedder.Config{
		BaseURL:    "http://embed.local/v1",
		Model:      "m",
		Dimension:  2,
		HTTPClient: &http.Client{Transport: f},
	})
	if err != nil {
		t.Fatal(err)
	}
	return emb
}

// respondWith builds a response with the given status and body.
func respondWith(status int, body io.ReadCloser) *http.Response {
	return &http.Response{
		StatusCode: status,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       body,
	}
}

// TestEmbedBatchBodyFailureClassification pins the taxonomy for failures
// hit while reading or decoding the 2xx response body: cancellation and
// deadline causes keep their kind instead of sinking into a validation
// error, and a malformed payload stays Validation with a matchable cause.
// The transport fires the caller cancellation or deadline after the
// pre-flight guard has passed, so the failure lands in the body-read
// branch, not the request guard.
func TestEmbedBatchBodyFailureClassification(t *testing.T) {
	t.Parallel()
	t.Run("caller canceled mid-body", func(t *testing.T) {
		t.Parallel()
		body := &fakeBody{readErr: context.Canceled}
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		emb := embedderVia(t, transportFunc(func(*http.Request) (*http.Response, error) {
			cancel() // headers arrived; the caller cancels as the body streams
			return respondWith(http.StatusOK, body), nil
		}))
		_, err := emb.EmbedBatch(ctx, []string{"x"})
		_ = wantKind(t, err, grapherr.KindCancelled)
		if !errors.Is(err, context.Canceled) {
			t.Errorf("the cancellation cause must stay matchable: %v", err)
		}
		if !body.closed {
			t.Error("the response body must be closed on every failure path")
		}
	})
	t.Run("caller deadline mid-body", func(t *testing.T) {
		t.Parallel()
		body := &fakeBody{readErr: context.DeadlineExceeded}
		ctx, cancel := context.WithTimeout(t.Context(), 20*time.Millisecond)
		defer cancel()
		emb := embedderVia(t, transportFunc(func(*http.Request) (*http.Response, error) {
			<-ctx.Done() // the caller deadline fires while the body streams
			return respondWith(http.StatusOK, body), nil
		}))
		_, err := emb.EmbedBatch(ctx, []string{"x"})
		_ = wantKind(t, err, grapherr.KindCancelled)
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("the deadline cause must stay matchable: %v", err)
		}
		if !body.closed {
			t.Error("the response body must be closed on every failure path")
		}
	})
	t.Run("transport deadline mid-body", func(t *testing.T) {
		t.Parallel()
		body := &fakeBody{readErr: context.DeadlineExceeded}
		emb := embedderVia(t, transportFunc(func(*http.Request) (*http.Response, error) {
			return respondWith(http.StatusOK, body), nil
		}))
		_, err := emb.EmbedBatch(t.Context(), []string{"x"})
		_ = wantKind(t, err, grapherr.KindTransport)
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("the deadline cause must stay matchable: %v", err)
		}
		if !body.closed {
			t.Error("the response body must be closed on every failure path")
		}
	})
	t.Run("connection reset mid-body", func(t *testing.T) {
		t.Parallel()
		body := &fakeBody{readErr: resetByPeer()}
		emb := embedderVia(t, transportFunc(func(*http.Request) (*http.Response, error) {
			return respondWith(http.StatusOK, body), nil
		}))
		_, err := emb.EmbedBatch(t.Context(), []string{"x"})
		_ = wantKind(t, err, grapherr.KindTransport)
		if !errors.Is(err, syscall.ECONNRESET) {
			t.Errorf("the reset cause must stay matchable: %v", err)
		}
		var opErr *net.OpError
		if !errors.As(err, &opErr) {
			t.Errorf("the net.OpError cause must stay reachable via errors.As: %v", err)
		}
		if !body.closed {
			t.Error("the response body must be closed on every failure path")
		}
	})
	t.Run("malformed payload", func(t *testing.T) {
		t.Parallel()
		body := &fakeBody{data: "not json"}
		emb := embedderVia(t, transportFunc(func(*http.Request) (*http.Response, error) {
			return respondWith(http.StatusOK, body), nil
		}))
		_, err := emb.EmbedBatch(t.Context(), []string{"x"})
		_ = wantKind(t, err, grapherr.KindValidation)
		var se *json.SyntaxError
		if !errors.As(err, &se) {
			t.Errorf("the decode cause must stay reachable via errors.As: %v", err)
		}
		if !body.closed {
			t.Error("the response body must be closed on every failure path")
		}
	})
}

// TestEmbedBatchErrorBodyReadFailure pins that a failure while reading a
// non-2xx error body is classified by its cause: a reset under a 4xx must
// not downgrade to the unretryable status kind, and cancellation wins over
// the status line.
func TestEmbedBatchErrorBodyReadFailure(t *testing.T) {
	t.Parallel()
	t.Run("reset during 422 error body", func(t *testing.T) {
		t.Parallel()
		body := &fakeBody{readErr: resetByPeer()}
		emb := embedderVia(t, transportFunc(func(*http.Request) (*http.Response, error) {
			return respondWith(http.StatusUnprocessableEntity, body), nil
		}))
		_, err := emb.EmbedBatch(t.Context(), []string{"x"})
		_ = wantKind(t, err, grapherr.KindTransport)
		if !errors.Is(err, syscall.ECONNRESET) {
			t.Errorf("the reset cause must stay matchable: %v", err)
		}
		if !body.closed {
			t.Error("the response body must be closed on every failure path")
		}
	})
	t.Run("cancel during 500 error body", func(t *testing.T) {
		t.Parallel()
		body := &fakeBody{readErr: context.Canceled}
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		emb := embedderVia(t, transportFunc(func(*http.Request) (*http.Response, error) {
			cancel() // the status line arrived; the caller cancels before the body
			return respondWith(http.StatusInternalServerError, body), nil
		}))
		_, err := emb.EmbedBatch(ctx, []string{"x"})
		_ = wantKind(t, err, grapherr.KindCancelled)
		if !errors.Is(err, context.Canceled) {
			t.Errorf("the cancellation cause must stay matchable: %v", err)
		}
		if !body.closed {
			t.Error("the response body must be closed on every failure path")
		}
	})
}
