package shell

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func sequenceBytes(seed byte, n int) []byte {
	data := make([]byte, n)
	for i := range data {
		data[i] = seed + byte(i%26)
	}
	return data
}

func omissionMarker(omitted int) string {
	return fmt.Sprintf(
		"\n... [%d bytes omitted by output limit; redirect output to a file for complete output] ...\n",
		omitted,
	)
}

func writeBytes(t *testing.T, w io.Writer, data []byte) {
	t.Helper()
	written, err := w.Write(data)
	require.NoError(t, err)
	assert.Equal(t, len(data), written)
}

func writeChunks(w io.Writer, data []byte, chunkSize int) error {
	for len(data) > 0 {
		n := min(chunkSize, len(data))
		written, err := w.Write(data[:n])
		if err != nil {
			return err
		}
		if written != n {
			return fmt.Errorf("short write: wrote %d of %d bytes", written, n)
		}
		data = data[n:]
	}
	return nil
}

func TestOutputCaptureWithinBudget(t *testing.T) {
	t.Run("both streams short", func(t *testing.T) {
		capture := NewOutputCapture(10)
		writeBytes(t, capture.Stdout(), []byte("hello"))
		writeBytes(t, capture.Stderr(), []byte("world"))
		stdout, stderr, truncated := capture.Finalize()
		assert.Equal(t, "hello", stdout)
		assert.Equal(t, "world", stderr)
		assert.False(t, truncated)
	})

	t.Run("exact total boundary", func(t *testing.T) {
		capture := NewOutputCapture(10)
		writeBytes(t, capture.Stdout(), []byte("abcd"))
		writeBytes(t, capture.Stderr(), []byte("efghij"))
		stdout, stderr, truncated := capture.Finalize()
		assert.Equal(t, "abcd", stdout)
		assert.Equal(t, "efghij", stderr)
		assert.False(t, truncated)
	})

	t.Run("empty streams", func(t *testing.T) {
		capture := NewOutputCapture(10)
		stdout, stderr, truncated := capture.Finalize()
		assert.Equal(t, "", stdout)
		assert.Equal(t, "", stderr)
		assert.False(t, truncated)
	})
}

func TestOutputCaptureDefaultAllocationWithSmallStderr(t *testing.T) {
	const budget = 32768
	stdoutData := sequenceBytes('A', 100*1024)
	stderrData := sequenceBytes('a', 2048)
	capture := NewOutputCapture(budget)
	writeBytes(t, capture.Stdout(), stdoutData)
	writeBytes(t, capture.Stderr(), stderrData)

	stdout, stderr, truncated := capture.Finalize()
	allowance := budget - len(stderrData)
	beginLen := allowance / 2
	endLen := allowance - beginLen
	omitted := len(stdoutData) - allowance
	marker := omissionMarker(omitted)
	expectedStdout := fmt.Sprintf("%s%s%s", stdoutData[:beginLen], marker, stdoutData[len(stdoutData)-endLen:])

	assert.Equal(t, allowance, 30720)
	assert.Equal(t, expectedStdout, stdout)
	assert.Equal(t, string(stderrData), stderr)
	assert.True(t, truncated)
	assert.Len(t, stdout, allowance+len(marker))
}

func TestOutputCaptureBothStreamsOverHalf(t *testing.T) {
	const budget = 32768
	stdoutData := sequenceBytes('A', 40000)
	stderrData := sequenceBytes('a', 50000)
	capture := NewOutputCapture(budget)
	writeBytes(t, capture.Stdout(), stdoutData)
	writeBytes(t, capture.Stderr(), stderrData)

	stdout, stderr, truncated := capture.Finalize()
	allowance := budget / 2
	beginLen := allowance / 2
	endLen := allowance - beginLen
	stdoutMarker := omissionMarker(len(stdoutData) - allowance)
	stderrMarker := omissionMarker(len(stderrData) - allowance)
	expectedStdout := fmt.Sprintf("%s%s%s", stdoutData[:beginLen], stdoutMarker, stdoutData[len(stdoutData)-endLen:])
	expectedStderr := fmt.Sprintf("%s%s%s", stderrData[:beginLen], stderrMarker, stderrData[len(stderrData)-endLen:])

	assert.Equal(t, 16384, allowance)
	assert.Equal(t, expectedStdout, stdout)
	assert.Equal(t, expectedStderr, stderr)
	assert.True(t, truncated)
}

func TestOutputCaptureOddBudgetTailWindow(t *testing.T) {
	t.Run("empty stdout retains full end portion", func(t *testing.T) {
		const budget = 32767
		stderrData := sequenceBytes('a', 40000)
		capture := NewOutputCapture(budget)
		writeBytes(t, capture.Stderr(), stderrData)

		stdout, stderr, truncated := capture.Finalize()
		allowance := budget
		beginLen := allowance / 2
		endLen := allowance - beginLen
		omitted := len(stderrData) - allowance
		expectedStderr := fmt.Sprintf("%s%s%s", stderrData[:beginLen], omissionMarker(omitted), stderrData[len(stderrData)-endLen:])

		assert.Equal(t, "", stdout)
		assert.Equal(t, 16383, beginLen)
		assert.Equal(t, 16384, endLen)
		assert.Equal(t, expectedStderr, stderr)
		assert.True(t, truncated)
	})

	t.Run("exact odd budget boundary", func(t *testing.T) {
		const budget = 32767
		stderrData := sequenceBytes('a', budget)
		capture := NewOutputCapture(budget)
		writeBytes(t, capture.Stderr(), stderrData)

		stdout, stderr, truncated := capture.Finalize()
		assert.Equal(t, "", stdout)
		assert.Equal(t, string(stderrData), stderr)
		assert.False(t, truncated)
	})

	t.Run("one byte over odd budget", func(t *testing.T) {
		const budget = 32767
		stderrData := sequenceBytes('a', budget+1)
		capture := NewOutputCapture(budget)
		writeBytes(t, capture.Stderr(), stderrData)

		stdout, stderr, truncated := capture.Finalize()
		expectedStderr := fmt.Sprintf(
			"%s%s%s",
			stderrData[:16383],
			omissionMarker(1),
			stderrData[len(stderrData)-16384:],
		)
		assert.Equal(t, "", stdout)
		assert.Equal(t, expectedStderr, stderr)
		assert.True(t, truncated)
	})
}

func TestOutputCaptureHalfBoundaryAndZeroAllowance(t *testing.T) {
	t.Run("one stream at half budget stays full", func(t *testing.T) {
		const budget = 10
		stdoutData := sequenceBytes('A', 5)
		stderrData := sequenceBytes('a', 6)
		capture := NewOutputCapture(budget)
		writeBytes(t, capture.Stdout(), stdoutData)
		writeBytes(t, capture.Stderr(), stderrData)

		stdout, stderr, truncated := capture.Finalize()
		allowance := budget - len(stdoutData)
		beginLen := allowance / 2
		endLen := allowance - beginLen
		expectedStderr := fmt.Sprintf(
			"%s%s%s",
			stderrData[:beginLen],
			omissionMarker(len(stderrData)-allowance),
			stderrData[len(stderrData)-endLen:],
		)
		assert.Equal(t, string(stdoutData), stdout)
		assert.Equal(t, expectedStderr, stderr)
		assert.True(t, truncated)
	})

	t.Run("zero allowance emits marker only", func(t *testing.T) {
		const budget = 1
		stdoutData := sequenceBytes('A', 5)
		stderrData := sequenceBytes('a', 5)
		capture := NewOutputCapture(budget)
		writeBytes(t, capture.Stdout(), stdoutData)
		writeBytes(t, capture.Stderr(), stderrData)

		stdout, stderr, truncated := capture.Finalize()
		expectedStderr := fmt.Sprintf("%s%s", omissionMarker(4), stderrData[4:])
		assert.Equal(t, omissionMarker(5), stdout)
		assert.Equal(t, expectedStderr, stderr)
		assert.True(t, truncated)
	})
}

func TestOutputCaptureContinuedDrainingAfterBudget(t *testing.T) {
	const budget = 10
	stdoutData := sequenceBytes('A', 1000)
	capture := NewOutputCapture(budget)
	require.NoError(t, writeChunks(capture.Stdout(), stdoutData, 37))

	stdout, stderr, truncated := capture.Finalize()
	allowance := budget
	beginLen := allowance / 2
	endLen := allowance - beginLen
	expectedStdout := fmt.Sprintf(
		"%s%s%s",
		stdoutData[:beginLen],
		omissionMarker(len(stdoutData)-allowance),
		stdoutData[len(stdoutData)-endLen:],
	)
	assert.Equal(t, expectedStdout, stdout)
	assert.Equal(t, "", stderr)
	assert.True(t, truncated)
}

func TestOutputCaptureRetentionBound(t *testing.T) {
	const budget = 32768
	data := sequenceBytes('x', 1<<20)
	capture := NewOutputCapture(budget)
	require.NoError(t, writeChunks(capture.Stdout(), data, 4096))

	tailCap := budget - budget/2
	assert.Equal(t, len(data), capture.stdout.total)
	assert.Equal(t, data[:budget], capture.stdout.head)
	assert.Equal(t, budget, cap(capture.stdout.head))
	assert.Equal(t, data[len(data)-tailCap:], capture.stdout.tail)
	assert.Equal(t, tailCap, cap(capture.stdout.tail))
	assert.LessOrEqual(t, len(capture.stdout.head)+cap(capture.stdout.tail), budget+tailCap)
	assert.Empty(t, capture.stderr.head)
	assert.Empty(t, capture.stderr.tail)
	assert.Zero(t, capture.stderr.total)

	const oddBudget = 32767
	oddCapture := NewOutputCapture(oddBudget)
	assert.Zero(t, cap(oddCapture.stdout.head), "head capacity must not be allocated before output arrives")
	assert.Zero(t, cap(oddCapture.stdout.tail), "tail capacity must not be allocated before output arrives")
	oddData := sequenceBytes('y', 50000)
	require.NoError(t, writeChunks(oddCapture.Stderr(), oddData, 1024))
	assert.Len(t, oddCapture.stderr.head, oddBudget)
	assert.Equal(t, oddData[len(oddData)-16384:], oddCapture.stderr.tail)
	assert.Equal(t, 16384, cap(oddCapture.stderr.tail))
}

func TestOutputCaptureHugeBudgetAllocatesOnlyOutput(t *testing.T) {
	const hugeBudget = int(^uint(0) >> 1)
	capture := NewOutputCapture(hugeBudget)
	writeBytes(t, capture.Stdout(), []byte("stdout"))
	writeBytes(t, capture.Stderr(), []byte("stderr"))

	stdout, stderr, truncated := capture.Finalize()
	assert.Equal(t, "stdout", stdout)
	assert.Equal(t, "stderr", stderr)
	assert.False(t, truncated)
}

func TestOutputCaptureConcurrentStreams(t *testing.T) {
	const budget = 1024
	stdoutData := sequenceBytes('A', 10000)
	stderrData := sequenceBytes('a', 5000)
	capture := NewOutputCapture(budget)

	var wg sync.WaitGroup
	errs := make(chan error, 2)
	wg.Go(func() {
		errs <- writeChunks(capture.Stdout(), stdoutData, 113)
	})
	wg.Go(func() {
		errs <- writeChunks(capture.Stderr(), stderrData, 97)
	})
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}

	stdout, stderr, truncated := capture.Finalize()
	allowance := budget / 2
	beginLen := allowance / 2
	endLen := allowance - beginLen
	expectedStdout := fmt.Sprintf(
		"%s%s%s",
		stdoutData[:beginLen],
		omissionMarker(len(stdoutData)-allowance),
		stdoutData[len(stdoutData)-endLen:],
	)
	expectedStderr := fmt.Sprintf(
		"%s%s%s",
		stderrData[:beginLen],
		omissionMarker(len(stderrData)-allowance),
		stderrData[len(stderrData)-endLen:],
	)
	assert.Equal(t, expectedStdout, stdout)
	assert.Equal(t, expectedStderr, stderr)
	assert.True(t, truncated)
}

func TestOutputCaptureConcurrentWritesToSameStream(t *testing.T) {
	const budget = 100
	capture := NewOutputCapture(budget)
	dataA := sequenceBytes('a', 500)
	dataB := sequenceBytes('b', 500)

	var wg sync.WaitGroup
	errs := make(chan error, 2)
	wg.Go(func() {
		errs <- writeChunks(capture.Stdout(), dataA, 17)
	})
	wg.Go(func() {
		errs <- writeChunks(capture.Stdout(), dataB, 19)
	})
	wg.Wait()
	close(errs)
	for err := range errs {
		require.NoError(t, err)
	}

	stdout, stderr, truncated := capture.Finalize()
	marker := omissionMarker(900)
	assert.Equal(t, "", stderr)
	assert.True(t, truncated)
	assert.Len(t, stdout, budget+len(marker))
	assert.Equal(t, 1, strings.Count(stdout, marker))
}

func TestOutputCaptureInvalidUTF8(t *testing.T) {
	t.Run("retained bytes survive until JSON encoding", func(t *testing.T) {
		stdoutRaw := []byte{0xff, 'a', 0xc3}
		stderrRaw := []byte("ok\xfe")
		capture := NewOutputCapture(16)
		writeBytes(t, capture.Stdout(), stdoutRaw)
		writeBytes(t, capture.Stderr(), stderrRaw)

		stdout, stderr, truncated := capture.Finalize()
		assert.Equal(t, string(stdoutRaw), stdout)
		assert.Equal(t, string(stderrRaw), stderr)
		assert.False(t, truncated)

		jsonText, err := CompletedResult(0, stdout, stderr, time.Second, truncated, "").JSON()
		require.NoError(t, err)
		var decoded map[string]any
		require.NoError(t, json.Unmarshal([]byte(jsonText), &decoded))
		assert.Equal(t, "\ufffda\ufffd", decoded["stdout"])
		assert.Equal(t, "ok\ufffd", decoded["stderr"])
	})

	t.Run("omitted count uses original bytes", func(t *testing.T) {
		stdoutRaw := []byte{0xff, 0xfe, 0xfd, 0xfc, 0xfb}
		capture := NewOutputCapture(4)
		writeBytes(t, capture.Stdout(), stdoutRaw)

		stdout, stderr, truncated := capture.Finalize()
		expectedRaw := fmt.Sprintf("%s%s%s", stdoutRaw[:2], omissionMarker(1), stdoutRaw[3:])
		assert.Equal(t, expectedRaw, stdout)
		assert.Equal(t, "", stderr)
		assert.True(t, truncated)

		jsonText, err := CompletedResult(0, stdout, stderr, time.Second, truncated, "").JSON()
		require.NoError(t, err)
		var decoded map[string]any
		require.NoError(t, json.Unmarshal([]byte(jsonText), &decoded))
		expectedJSONStdout := fmt.Sprintf("%s%s%s", "\ufffd\ufffd", omissionMarker(1), "\ufffd\ufffd")
		assert.Equal(t, expectedJSONStdout, decoded["stdout"])
		assert.Contains(t, jsonText, "1 bytes omitted by output limit")
	})
}

func TestOutputCaptureTimeoutPartialAllocation(t *testing.T) {
	const budget = 8
	stdoutData := sequenceBytes('A', 14)
	stderrData := sequenceBytes('a', 4)
	capture := NewOutputCapture(budget)
	writeBytes(t, capture.Stdout(), stdoutData)
	writeBytes(t, capture.Stderr(), stderrData)

	stdout, stderr, truncated := capture.Finalize()
	allowance := budget - len(stderrData)
	beginLen := allowance / 2
	endLen := allowance - beginLen
	expectedStdout := fmt.Sprintf(
		"%s%s%s",
		stdoutData[:beginLen],
		omissionMarker(len(stdoutData)-allowance),
		stdoutData[len(stdoutData)-endLen:],
	)
	assert.Equal(t, expectedStdout, stdout)
	assert.Equal(t, string(stderrData), stderr)
	assert.True(t, truncated)

	const message = "the bot stopped waiting at the timeout; the command may still be running in the shared container"
	decoded := decodeResultJSON(t, TimeoutResult(stdout, stderr, 2500*time.Millisecond, truncated, message))
	assertJSONKeys(t, decoded, "status", "stdout", "stderr", "duration_ms", "truncated", "message")
	assert.Equal(t, "timeout", decoded["status"])
	assert.Equal(t, stdout, decoded["stdout"])
	assert.Equal(t, string(stderrData), decoded["stderr"])
	assert.Equal(t, float64(2500), decoded["duration_ms"])
	assert.Equal(t, true, decoded["truncated"])
	assert.Equal(t, message, decoded["message"])
	_, hasExitCode := decoded["exit_code"]
	assert.False(t, hasExitCode)
}

func TestOutputCaptureTimeoutWithinBudget(t *testing.T) {
	capture := NewOutputCapture(16)
	writeBytes(t, capture.Stdout(), []byte("partial"))
	writeBytes(t, capture.Stderr(), []byte("warn"))
	stdout, stderr, truncated := capture.Finalize()
	assert.Equal(t, "partial", stdout)
	assert.Equal(t, "warn", stderr)
	assert.False(t, truncated)
}

func decodeResultJSON(t *testing.T, result Result) map[string]any {
	t.Helper()
	text, err := result.JSON()
	require.NoError(t, err)
	require.True(t, strings.HasPrefix(text, "{"))
	require.True(t, strings.HasSuffix(text, "}"))
	var decoded map[string]any
	require.NoError(t, json.Unmarshal([]byte(text), &decoded))
	return decoded
}

func assertJSONKeys(t *testing.T, decoded map[string]any, want ...string) {
	t.Helper()
	got := slices.Sorted(maps.Keys(decoded))
	slices.Sort(want)
	assert.Equal(t, want, got)
}

func TestCompletedResultJSON(t *testing.T) {
	t.Run("empty streams and no message", func(t *testing.T) {
		decoded := decodeResultJSON(t, CompletedResult(0, "", "", time.Second, false, ""))
		assertJSONKeys(t, decoded, "status", "exit_code", "stdout", "stderr", "duration_ms", "truncated")
		assert.Equal(t, "completed", decoded["status"])
		assert.Equal(t, float64(0), decoded["exit_code"])
		assert.Equal(t, "", decoded["stdout"])
		assert.Equal(t, "", decoded["stderr"])
		assert.Equal(t, float64(1000), decoded["duration_ms"])
		assert.Equal(t, false, decoded["truncated"])
		_, hasMessage := decoded["message"]
		assert.False(t, hasMessage)
	})

	t.Run("signal exit code and wait delay message", func(t *testing.T) {
		message := "shell exited but a descendant kept output open; output may be incomplete"
		decoded := decodeResultJSON(t, CompletedResult(-9, "out", "err", 1500*time.Millisecond, true, message))
		assertJSONKeys(t, decoded, "status", "exit_code", "stdout", "stderr", "duration_ms", "truncated", "message")
		assert.Equal(t, "completed", decoded["status"])
		assert.Equal(t, float64(-9), decoded["exit_code"])
		assert.Equal(t, "out", decoded["stdout"])
		assert.Equal(t, "err", decoded["stderr"])
		assert.Equal(t, float64(1500), decoded["duration_ms"])
		assert.Equal(t, true, decoded["truncated"])
		assert.Equal(t, message, decoded["message"])
	})

	t.Run("negative duration clamps to zero", func(t *testing.T) {
		decoded := decodeResultJSON(t, CompletedResult(0, "", "", -time.Second, false, ""))
		assert.Equal(t, float64(0), decoded["duration_ms"])
	})
}

func TestTimeoutResultJSON(t *testing.T) {
	t.Run("message always present without exit code", func(t *testing.T) {
		decoded := decodeResultJSON(t, TimeoutResult("", "", 0, false, ""))
		assertJSONKeys(t, decoded, "status", "stdout", "stderr", "duration_ms", "truncated", "message")
		assert.Equal(t, "timeout", decoded["status"])
		assert.Equal(t, "", decoded["stdout"])
		assert.Equal(t, "", decoded["stderr"])
		assert.Equal(t, float64(0), decoded["duration_ms"])
		assert.Equal(t, false, decoded["truncated"])
		assert.Equal(t, "", decoded["message"])
		assert.NotContains(t, decoded, "exit_code")
	})
}

func TestStartedResultJSON(t *testing.T) {
	decoded := decodeResultJSON(t, StartedResult(42, "/tmp/log"))
	assertJSONKeys(t, decoded, "status", "pid", "log_file")
	assert.Equal(t, "started", decoded["status"])
	assert.Equal(t, float64(42), decoded["pid"])
	assert.Equal(t, "/tmp/log", decoded["log_file"])
	assert.NotContains(t, decoded, "exit_code")
	assert.NotContains(t, decoded, "stdout")
	assert.NotContains(t, decoded, "stderr")
	assert.NotContains(t, decoded, "duration_ms")
	assert.NotContains(t, decoded, "truncated")
	assert.NotContains(t, decoded, "message")
}

func TestResultEnvironmentJSON(t *testing.T) {
	t.Run("completed adds environment", func(t *testing.T) {
		text, err := CompletedResult(0, "out", "err", time.Second, false, "").environmentJSON("amber")
		require.NoError(t, err)
		var decoded map[string]any
		require.NoError(t, json.Unmarshal([]byte(text), &decoded))
		assert.Equal(t, "amber", decoded["environment"])
		assert.Equal(t, "completed", decoded["status"])
	})

	t.Run("timeout adds environment without exit code", func(t *testing.T) {
		text, err := TimeoutResult("out", "err", time.Second, false, "timed out").environmentJSON("default")
		require.NoError(t, err)
		var decoded map[string]any
		require.NoError(t, json.Unmarshal([]byte(text), &decoded))
		assert.Equal(t, "default", decoded["environment"])
		assert.Equal(t, "timeout", decoded["status"])
		assert.NotContains(t, decoded, "exit_code")
	})

	t.Run("started adds environment and keeps pid and log file", func(t *testing.T) {
		text, err := StartedResult(42, "/tmp/log").environmentJSON("cri")
		require.NoError(t, err)
		var decoded map[string]any
		require.NoError(t, json.Unmarshal([]byte(text), &decoded))
		assert.Equal(t, "cri", decoded["environment"])
		assert.Equal(t, "started", decoded["status"])
		assert.Equal(t, float64(42), decoded["pid"])
		assert.Equal(t, "/tmp/log", decoded["log_file"])
	})

	t.Run("empty payload returns actionable error", func(t *testing.T) {
		_, err := Result{}.environmentJSON("host")
		require.Error(t, err)
		assert.Contains(t, err.Error(), `environment "host"`)
		assert.Contains(t, err.Error(), "unexpected command result")
	})
}

func TestResultJSONConcurrent(t *testing.T) {
	result := CompletedResult(0, "out", "err", time.Second, false, "")
	want, err := result.JSON()
	require.NoError(t, err)

	const workers = 16
	got := make([]string, workers)
	errs := make([]error, workers)
	var wg sync.WaitGroup
	for i := range workers {
		wg.Go(func() {
			got[i], errs[i] = result.JSON()
		})
	}
	wg.Wait()
	for i := range workers {
		require.NoError(t, errs[i])
		assert.Equal(t, want, got[i])
	}
}

type valueExitError struct {
	code int
}

func (e valueExitError) Error() string {
	return fmt.Sprintf("exit status %d", e.code)
}

func (e valueExitError) ExitStatus() int {
	return e.code
}

type codeExitError struct {
	Err  error
	Code int
}

func (e *codeExitError) Error() string {
	if e.Err != nil {
		return e.Err.Error()
	}
	return fmt.Sprintf("command terminated with exit code %d", e.Code)
}

func (e *codeExitError) ExitStatus() int {
	return e.Code
}

func TestClassifyStreamError(t *testing.T) {
	cases := []struct {
		name     string
		err      error
		wantCode int
		wantOK   bool
	}{
		{name: "nil means normal completion", err: nil, wantCode: 0, wantOK: true},
		{name: "typed zero exit", err: &codeExitError{Code: 0}, wantCode: 0, wantOK: true},
		{name: "typed nonzero exit", err: &codeExitError{Code: 1}, wantCode: 1, wantOK: true},
		{name: "typed natural 124", err: &codeExitError{Code: 124}, wantCode: 124, wantOK: true},
		{name: "typed command not found 127", err: &codeExitError{Code: 127}, wantCode: 127, wantOK: true},
		{name: "typed signal exit", err: &codeExitError{Code: -9}, wantCode: -9, wantOK: true},
		{
			name:     "wrapped typed exit",
			err:      fmt.Errorf("stream failed: %w", &codeExitError{Code: 42}),
			wantCode: 42,
			wantOK:   true,
		},
		{name: "value receiver exit error", err: valueExitError{code: 7}, wantCode: 7, wantOK: true},
		{
			name:     "wrapped value receiver exit error",
			err:      fmt.Errorf("wrapped: %w", valueExitError{code: 8}),
			wantCode: 8,
			wantOK:   true,
		},
		{name: "plain error", err: errors.New("connection reset by peer"), wantCode: 0, wantOK: false},
		{
			name:     "wrapped plain error",
			err:      fmt.Errorf("stream broken: %w", errors.New("unexpected EOF")),
			wantCode: 0,
			wantOK:   false,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			code, ok := ClassifyStreamError(tc.err)
			assert.Equal(t, tc.wantCode, code)
			assert.Equal(t, tc.wantOK, ok)
		})
	}
}
