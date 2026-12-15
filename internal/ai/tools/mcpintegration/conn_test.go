package mcpintegration

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"syscall"
	"testing"

	"github.com/mark3labs/mcp-go/client"
	"github.com/mark3labs/mcp-go/client/transport"
)

// TestStdioConnSatisfiesClientConn is the interface-contract test: the
// real adapter type must satisfy ClientConn. Guarded by a compile-time
// assertion in conn.go; this test makes the intent explicit and
// prevents accidental drift in method sets.
func TestStdioConnSatisfiesClientConn(t *testing.T) {
	var _ ClientConn = (*stdioConn)(nil)
	// Dynamic check: the concrete pointer must be assignable to the
	// interface (a non-nil interface value).
	var c ClientConn = &stdioConn{client: &client.Client{}}
	if fmt.Sprintf("%T", c) != "*mcpintegration.stdioConn" {
		t.Fatalf("stdioConn does not satisfy ClientConn: got %T", c)
	}
}

// TestNewStdioConnFactoryValidates exercises the real factory's
// input-validation paths without spawning a subprocess. Invalid inputs
// must fail before NewStdioMCPClient is reached.
func TestNewStdioConnFactoryValidates(t *testing.T) {
	f := NewStdioConnFactory()
	ctx := context.Background()

	if _, err := f(ctx, "", &MCPServerConfig{Command: "echo"}); err == nil {
		t.Error("expected error for empty name, got nil")
	}
	if _, err := f(ctx, "srv", nil); err == nil {
		t.Error("expected error for nil config, got nil")
	}
	// Invalid config: empty command.
	if _, err := f(ctx, "srv", &MCPServerConfig{}); err == nil {
		t.Error("expected error for invalid config, got nil")
	}
}

// TestClassifyDownSignal is a table-driven test for the down-signal
// classifier. It exercises every positive category (io.EOF, io.ErrClosedPipe,
// transport.ErrTransportClosed, *os.PathError, substring matches) and the
// negative categories
// (context.DeadlineExceeded, context.Canceled, arbitrary errors, nil).
//
// For positive cases it also asserts the returned Error() message is
// plain-language: raw io.EOF / *os.PathError / "file already closed" text
// must not leak verbatim.
func TestClassifyDownSignal(t *testing.T) {
	// Raw leak markers we never want to see verbatim in the user-facing
	// message. "broken pipe" is allowed because it is itself a plain-language
	// cause; the others are Go-internal phrasing that is opaque to the LLM.
	rawLeakSubstrings := []string{
		"io.EOF",
		"os.PathError",
		"file already closed",
		"use of closed file",
		"use of closed connection",
	}

	posPathErr := &os.PathError{Op: "write", Path: "|1", Err: syscall.EPIPE}
	wrappedEOF := fmt.Errorf("calltool failed: %w", io.EOF)
	wrappedPathErr := fmt.Errorf("listtools failed: %w", posPathErr)

	tests := []struct {
		name     string
		err      error
		wantDown bool
	}{
		// --- Positive: structural ---
		{"bare io.EOF", io.EOF, true},
		{"io.ErrClosedPipe", io.ErrClosedPipe, true},
		{"bare *os.PathError (broken pipe from stdin.Write)", posPathErr, true},
		{"wrapped io.EOF (errors.Is unwraps)", wrappedEOF, true},
		{"wrapped *os.PathError (errors.AsType unwraps)", wrappedPathErr, true},
		{"bare transport.ErrTransportClosed (v0.57.0 dead-child sentinel)", transport.ErrTransportClosed, true},
		{"wrapped transport.ErrTransportClosed (real client wrapper shape)", transport.NewError(transport.ErrTransportClosed), true},

		// --- Positive: substring heuristic within a transport error ---
		{"substring 'broken pipe'", transport.NewError(errors.New("write |1: broken pipe")), true},
		{"substring 'file already closed'", transport.NewError(errors.New("close: file already closed")), true},
		{"substring 'use of closed file'", transport.NewError(errors.New("use of closed file")), true},
		{"substring 'use of closed connection'", transport.NewError(errors.New("use of closed connection")), true},
		{"substring matches when wrapped", fmt.Errorf("outer: %w", transport.NewError(errors.New("inner: broken pipe"))), true},

		// --- Negative: application errors without transport provenance ---
		{"application broken pipe", errors.New("write |1: broken pipe"), false},
		{"application file already closed", errors.New("close: file already closed"), false},
		{"application use of closed file", errors.New("use of closed file"), false},
		{"application use of closed connection", errors.New("use of closed connection"), false},
		{"wrapped application broken pipe", fmt.Errorf("RPC error: %w", errors.New("inner: broken pipe")), false},

		// --- Negative: NOT down-signals ---
		{"nil error", nil, false},
		{"context.DeadlineExceeded", context.DeadlineExceeded, false},
		{"context.Canceled", context.Canceled, false},
		{"wrapped context.DeadlineExceeded", fmt.Errorf("call: %w", context.DeadlineExceeded), false},
		{"wrapped context.Canceled", fmt.Errorf("call: %w", context.Canceled), false},
		{"arbitrary error", errors.New("boom"), false},
		{"network timeout (unrelated text)", errors.New("dial tcp: i/o timeout"), false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := classifyDownSignal(tt.err)
			if ok != tt.wantDown {
				t.Fatalf("classifyDownSignal(%v) down = %v, want %v", tt.err, ok, tt.wantDown)
			}
			if !tt.wantDown {
				if got != nil {
					t.Fatalf("expected nil result for non-down error, got %+v", got)
				}
				return
			}

			// Positive: result must be present, with Err preserved and
			// a plain-language message.
			if got == nil {
				t.Fatal("expected non-nil *ErrConnectionFailed for down error, got nil")
			}
			if got.Err == nil {
				t.Error("ErrConnectionFailed.Err must preserve the original signal")
			}
			if got.Cause == "" {
				t.Error("ErrConnectionFailed.Cause must be non-empty")
			}

			// Round-trip Unwrap: errors.Is must still see the original.
			if !errors.Is(got, tt.err) && !errors.Is(got.Unwrap(), errors.Unwrap(tt.err)) && got.Err != tt.err {
				// For wrapped inputs the chain still must end in the same target.
				if !errors.Is(got, errors.Unwrap(tt.err)) && !sameErr(got.Err, tt.err) {
					t.Errorf("ErrConnectionFailed does not preserve the signal chain; got.Err=%v, input=%v", got.Err, tt.err)
				}
			}

			// No raw leak of opaque Go-internal error text.
			msg := got.Error()
			lower := strings.ToLower(msg)
			for _, leak := range rawLeakSubstrings {
				if strings.Contains(lower, strings.ToLower(leak)) {
					t.Errorf("Error() message leaks raw Go-internal text %q: %q", leak, msg)
				}
			}
			// Cause must also be free of the raw leak substrings.
			causeLower := strings.ToLower(got.Cause)
			for _, leak := range rawLeakSubstrings {
				if strings.Contains(causeLower, strings.ToLower(leak)) {
					t.Errorf("Cause leaks raw Go-internal text %q: %q", leak, got.Cause)
				}
			}
		})
	}
}

// sameErr reports whether a and b are the same error by identity. Used only
// for the wrapped-input cases where errors.Is chain comparison is already
// exhaustive above; this is a defensive fallback.
func sameErr(a, b error) bool {
	return a == b
}

// TestClassifyDownSignal_ErrorWithServer verifies the caller can fill in the
// server name after classification and get a plain-language message that
// includes the server context.
func TestClassifyDownSignal_ErrorWithServer(t *testing.T) {
	got, ok := classifyDownSignal(io.EOF)
	if !ok || got == nil {
		t.Fatalf("expected down classification for io.EOF, got ok=%v", ok)
	}
	got.Server = "my-mcp"

	msg := got.Error()
	if !strings.Contains(msg, "my-mcp") {
		t.Errorf("Error() should include server name; got %q", msg)
	}
	if !strings.Contains(msg, "connection lost") {
		t.Errorf("Error() should be plain-language 'connection lost'; got %q", msg)
	}
}

// TestClassifyDownSignal_NilErrorIsSafe locks in the contract that nil input
// returns (nil, false) without panicking.
func TestClassifyDownSignal_NilErrorIsSafe(t *testing.T) {
	t.Cleanup(func() {
		if r := recover(); r != nil {
			t.Fatalf("classifyDownSignal(nil) panicked: %v", r)
		}
	})
	got, ok := classifyDownSignal(nil)
	if ok || got != nil {
		t.Errorf("classifyDownSignal(nil) = (%+v, %v), want (nil, false)", got, ok)
	}
}
