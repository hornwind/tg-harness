package crossencoder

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

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// transportFunc lets tests drive the post-headers body path without a
// live listener.
type transportFunc func(*http.Request) (*http.Response, error)

func (f transportFunc) RoundTrip(r *http.Request) (*http.Response, error) { return f(r) }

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

// deadlineBody fails its first read with the request context error once
// that context deadline fires, exactly like a body cut by the reranker's
// own per-call timeout.
type deadlineBody struct {
	reqCtx context.Context
	closed bool
}

func (b *deadlineBody) Read([]byte) (int, error) {
	<-b.reqCtx.Done()
	return 0, b.reqCtx.Err()
}

func (b *deadlineBody) Close() error {
	b.closed = true
	return nil
}

// resetByPeer is the canonical connection-class read failure.
func resetByPeer() error {
	return &net.OpError{Op: "read", Net: "tcp", Err: os.NewSyscallError("read", syscall.ECONNRESET)}
}

// ceVia returns a reranker whose HTTP traffic goes through f.
func ceVia(t *testing.T, f transportFunc, timeout time.Duration) CrossEncoder {
	t.Helper()
	ce, err := New(Config{BaseURL: "http://tei.local:8080", Timeout: timeout, HTTP: &http.Client{Transport: f}})
	if err != nil {
		t.Fatal(err)
	}
	return ce
}

// respondWith builds a response with the given status and body.
func respondWith(status int, body io.ReadCloser) *http.Response {
	return &http.Response{
		StatusCode: status,
		Header:     http.Header{"Content-Type": []string{"application/json"}},
		Body:       body,
	}
}

// TestRerankBodyFailureClassification pins the taxonomy for failures hit
// while reading or decoding the 2xx response body: caller cancellation
// and deadline stay KindCancelled, the reranker's own per-call deadline stays
// timeout-class Transport, connection failures stay Transport with a
// matchable cause, and a malformed payload stays Validation carrying the
// decode error. The transport fires the caller cancellation or deadline
// after the request guard has passed, so the failure lands in the
// body-read branch, not the pre-flight guard.
func TestRerankBodyFailureClassification(t *testing.T) {
	t.Parallel()
	t.Run("caller canceled mid-body", func(t *testing.T) {
		t.Parallel()
		body := &fakeBody{readErr: context.Canceled}
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		ce := ceVia(t, transportFunc(func(*http.Request) (*http.Response, error) {
			cancel() // headers arrived; the caller cancels as the body streams
			return respondWith(http.StatusOK, body), nil
		}), 10*time.Second)
		_, err := ce.Rerank(ctx, "q", []string{"a"})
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
		ce := ceVia(t, transportFunc(func(*http.Request) (*http.Response, error) {
			<-ctx.Done() // the caller deadline fires while the body streams
			return respondWith(http.StatusOK, body), nil
		}), 10*time.Second)
		_, err := ce.Rerank(ctx, "q", []string{"a"})
		_ = wantKind(t, err, grapherr.KindCancelled)
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("the deadline cause must stay matchable: %v", err)
		}
		if !body.closed {
			t.Error("the response body must be closed on every failure path")
		}
	})
	t.Run("adapter timeout mid-body", func(t *testing.T) {
		t.Parallel()
		body := &deadlineBody{}
		ce := ceVia(t, transportFunc(func(r *http.Request) (*http.Response, error) {
			body.reqCtx = r.Context() // the per-call deadline governs the body
			return respondWith(http.StatusOK, body), nil
		}), 20*time.Millisecond)
		_, err := ce.Rerank(t.Context(), "q", []string{"a"})
		_ = wantKind(t, err, grapherr.KindTransport)
		if !errors.Is(err, context.DeadlineExceeded) {
			t.Errorf("the adapter-timeout cause must stay matchable: %v", err)
		}
		if !body.closed {
			t.Error("the response body must be closed on every failure path")
		}
	})
	t.Run("connection reset mid-body", func(t *testing.T) {
		t.Parallel()
		body := &fakeBody{readErr: resetByPeer()}
		ce := ceVia(t, transportFunc(func(*http.Request) (*http.Response, error) {
			return respondWith(http.StatusOK, body), nil
		}), 10*time.Second)
		_, err := ce.Rerank(t.Context(), "q", []string{"a"})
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
		body := &fakeBody{data: "rerank later"}
		ce := ceVia(t, transportFunc(func(*http.Request) (*http.Response, error) {
			return respondWith(http.StatusOK, body), nil
		}), 10*time.Second)
		_, err := ce.Rerank(t.Context(), "q", []string{"a"})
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

// TestRerankErrorBodyReadFailure pins that a failure while reading a
// non-2xx error body is classified by its cause: a reset under a 422 must
// not downgrade to the unretryable status kind, and cancellation wins over
// the status line.
func TestRerankErrorBodyReadFailure(t *testing.T) {
	t.Parallel()
	t.Run("reset during 422 error body", func(t *testing.T) {
		t.Parallel()
		body := &fakeBody{readErr: resetByPeer()}
		ce := ceVia(t, transportFunc(func(*http.Request) (*http.Response, error) {
			return respondWith(http.StatusUnprocessableEntity, body), nil
		}), 10*time.Second)
		_, err := ce.Rerank(t.Context(), "q", []string{"a"})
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
		ce := ceVia(t, transportFunc(func(*http.Request) (*http.Response, error) {
			cancel() // the status line arrived; the caller cancels before the body
			return respondWith(http.StatusInternalServerError, body), nil
		}), 10*time.Second)
		_, err := ce.Rerank(ctx, "q", []string{"a"})
		_ = wantKind(t, err, grapherr.KindCancelled)
		if !errors.Is(err, context.Canceled) {
			t.Errorf("the cancellation cause must stay matchable: %v", err)
		}
		if !body.closed {
			t.Error("the response body must be closed on every failure path")
		}
	})
}
