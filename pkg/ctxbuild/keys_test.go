package ctxbuild

import (
	"errors"
	"math"
	"strings"
	"testing"
)

// TestEncodeDecodeContextLength verifies that encoding then decoding a token
// count round-trips to the original value. Covers zero, a typical size, and
// the maximum representable value (cycle 1).
func TestEncodeDecodeContextLength(t *testing.T) {
	t.Parallel()
	cases := []int{0, 512, math.MaxInt64}
	for _, want := range cases {
		encoded := encodeContextLength(want)
		got, err := decodeContextLength(encoded)
		if err != nil {
			t.Fatalf("decodeContextLength(%d) returned unexpected error: %v", want, err)
		}
		if got != want {
			t.Fatalf("round-trip mismatch: encoded %d, decoded %d", want, got)
		}
	}
}

// TestDecodeContextLengthShortSlice asserts the error for a short byte slice
// mentions the expected length and gives a recovery recommendation (cycle 2).
func TestDecodeContextLengthShortSlice(t *testing.T) {
	t.Parallel()
	short := []byte{0x01, 0x02, 0x03}
	_, err := decodeContextLength(short)
	if err == nil {
		t.Fatal("expected error for short byte slice, got nil")
	}
	msg := err.Error()
	if !strings.Contains(msg, "expected 8 bytes") {
		t.Fatalf("error message must mention %q, got: %s", "expected 8 bytes", msg)
	}
	// Recovery recommendation: prompt the caller toward resetting/corrupted state.
	if !strings.Contains(strings.ToLower(msg), "corrupt") && !strings.Contains(strings.ToLower(msg), "reset") {
		t.Fatalf("error message must give a recovery recommendation (corrupted/resetting), got: %s", msg)
	}
}

// TestErrorBuildersActionable asserts the three actionable error builders
// (bucketError, rulesLoadError, storeError) produce self-contained messages
// containing the operation, identifier, cause, and a pinned recovery substring.
// See .claude/rules/tool-error-messages.md (what failed / why / what to do).
func TestErrorBuildersActionable(t *testing.T) {
	t.Parallel()

	// bucketError: must contain operation, chat ID, cause, and "Ensure".
	got := bucketError("context build", 123, errors.New("permission denied")).Error()
	for _, want := range []string{"context build", "123", "permission denied", "Ensure"} {
		if !strings.Contains(got, want) {
			t.Fatalf("bucketError message missing %q, got: %s", want, got)
		}
	}

	// rulesLoadError: must contain filename, directory, cause, and "Check".
	got = rulesLoadError("safety.md", "/app/rules", errors.New("permission denied")).Error()
	for _, want := range []string{"safety.md", "/app/rules", "permission denied", "Check"} {
		if !strings.Contains(got, want) {
			t.Fatalf("rulesLoadError message missing %q, got: %s", want, got)
		}
	}

	// storeError: must contain operation, chat ID, key/step, cause, and "Retry".
	got = storeError("commit compaction", 123, "Set compacted_context", "write failed").Error()
	for _, want := range []string{"commit compaction", "123", "Set compacted_context", "write failed", "Retry"} {
		if !strings.Contains(got, want) {
			t.Fatalf("storeError message missing %q, got: %s", want, got)
		}
	}
}

// TestSentinelErrorsActionable asserts the sentinel errors carry messages that
// are self-contained and actionable, including pinned recovery substrings, so
// an LLM or caller can reason about recovery from the text alone (cycle 4).
func TestSentinelErrorsActionable(t *testing.T) {
	t.Parallel()

	// ErrEmptySystemPrompt: mentions "system prompt", "empty", recovery "Provide".
	msg := ErrEmptySystemPrompt.Error()
	for _, want := range []string{"system prompt", "empty", "Provide"} {
		if !strings.Contains(msg, want) {
			t.Fatalf("ErrEmptySystemPrompt missing %q, got: %s", want, msg)
		}
	}

	// ErrInvalidCompactionPercentage: mentions "percentage", "greater than zero", recovery "Provide".
	msg = ErrInvalidCompactionPercentage.Error()
	for _, want := range []string{"percentage", "greater than zero", "Provide"} {
		if !strings.Contains(msg, want) {
			t.Fatalf("ErrInvalidCompactionPercentage missing %q, got: %s", want, msg)
		}
	}
}
