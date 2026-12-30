package shell

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"testing"
	"testing/synctest"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
	runtimeapi "k8s.io/cri-api/pkg/apis/runtime/v1"
)

type criExecutorTestResultPayload struct {
	Status     string `json:"status"`
	ExitCode   *int   `json:"exit_code"`
	Stdout     string `json:"stdout"`
	Stderr     string `json:"stderr"`
	DurationMS *int64 `json:"duration_ms"`
	Truncated  bool   `json:"truncated"`
	Message    string `json:"message"`
	PID        *int   `json:"pid"`
	LogFile    string `json:"log_file"`
}

func criExecutorTestDecodeResult(t *testing.T, result Result) criExecutorTestResultPayload {
	t.Helper()
	raw, err := result.JSON()
	require.NoError(t, err)
	var payload criExecutorTestResultPayload
	require.NoError(t, json.Unmarshal([]byte(raw), &payload))
	return payload
}

func criExecutorTestRunningVerified(
	t *testing.T,
) (*criExecutor, *criLifecycleTestClient, *criLifecycleTestStreamRecorder, config.ShellEffective) {
	t.Helper()
	now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
	effective := criLifecycleTestEffective(t, nil)
	client := &criLifecycleTestClient{}
	executor := criLifecycleTestNewExecutor(t, effective, client, "bot-123")
	executor.clock = func() time.Time { return now }
	criLifecycleTestWireRunning(client, executor, "bot-123", now.Add(-time.Minute))
	recorder := newCRILifecycleTestStreamRecorder()
	recorder.install(executor)
	executor.verifiedContainerID = "container-1"
	return executor, client, recorder, effective
}

func criExecutorTestForegroundRequest(effective config.ShellEffective, command string, timeout time.Duration) Request {
	return Request{
		Command: command,
		Shell:   effective.Shell,
		Timeout: timeout,
	}
}

func criExecutorTestNoWorkloadMutation(t *testing.T, client *criLifecycleTestClient) {
	t.Helper()
	assert.Zero(t, client.callCount("RemovePodSandbox"))
	assert.Zero(t, client.callCount("RemoveContainer"))
	assert.Zero(t, client.callCount("RunPodSandbox"))
	assert.Zero(t, client.callCount("CreateContainer"))
	assert.Zero(t, client.callCount("StartContainer"))
}

type criExecutorTestSequencedReader struct {
	chunks [][]byte
	index  int
	err    error
}

func (r *criExecutorTestSequencedReader) Read(p []byte) (int, error) {
	if r.index < len(r.chunks) {
		chunk := r.chunks[r.index]
		r.index++
		return copy(p, chunk), nil
	}
	if r.err != nil {
		return 0, r.err
	}
	return 0, io.EOF
}

func TestCRIExecutorForegroundCompletedOutcomes(t *testing.T) {
	const originalCommand = "printf '%s\\n' 'hello world'; exit 0"
	tests := []struct {
		name        string
		command     string
		outcome     func(io.Writer, io.Writer) StreamOutcome
		wantExit    int
		wantStdout  string
		wantStderr  string
		wantMessage bool
	}{
		{
			name:    "nil stream error is completed zero",
			command: originalCommand,
			outcome: func(stdout, stderr io.Writer) StreamOutcome {
				_, _ = io.WriteString(stdout, "out-ok\n")
				_, _ = io.WriteString(stderr, "err-ok\n")
				return StreamOutcome{Established: true}
			},
			wantExit:   0,
			wantStdout: "out-ok\n",
			wantStderr: "err-ok\n",
		},
		{
			name:    "typed zero exit is completed zero",
			command: "echo zero",
			outcome: func(stdout, stderr io.Writer) StreamOutcome {
				_, _ = io.WriteString(stdout, "zero-out")
				_, _ = io.WriteString(stderr, "zero-err")
				return StreamOutcome{Established: true, Err: criLifecycleTestExitError{code: 0}}
			},
			wantExit:   0,
			wantStdout: "zero-out",
			wantStderr: "zero-err",
		},
		{
			name:    "typed nonzero exit preserves code and output",
			command: "exit 7",
			outcome: func(stdout, stderr io.Writer) StreamOutcome {
				_, _ = io.WriteString(stdout, "partial")
				_, _ = io.WriteString(stderr, "problem")
				return StreamOutcome{Established: true, Err: criLifecycleTestExitError{code: 7}}
			},
			wantExit:   7,
			wantStdout: "partial",
			wantStderr: "problem",
		},
		{
			name:    "typed 124 125 and 127 are ordinary completed exit codes",
			command: "printf '125\\n'",
			outcome: func(stdout, stderr io.Writer) StreamOutcome {
				_, _ = io.WriteString(stdout, "code")
				return StreamOutcome{Established: true, Err: criLifecycleTestExitError{code: 125}}
			},
			wantExit:   125,
			wantStdout: "code",
		},
		{
			name:    "nonmarker prefix-like output is preserved",
			command: "printf '%s\\n' 'tg-harness-shell:dir-error:other'",
			outcome: func(stdout, stderr io.Writer) StreamOutcome {
				_, _ = io.WriteString(stdout, "tg-harness-shell:dir-error:other\n")
				_, _ = io.WriteString(stderr, "tg-harness-shell:log-error:other\n")
				return StreamOutcome{Established: true, Err: criLifecycleTestExitError{code: 2}}
			},
			wantExit:   2,
			wantStdout: "tg-harness-shell:dir-error:other\n",
			wantStderr: "tg-harness-shell:log-error:other\n",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
				effective.Timeout = 2 * time.Second
			})
			client := &criLifecycleTestClient{}
			executor := criLifecycleTestNewExecutor(t, effective, client, "bot-123")
			now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
			executor.clock = func() time.Time { return now }
			criLifecycleTestWireRunning(client, executor, "bot-123", now.Add(-time.Minute))
			recorder := newCRILifecycleTestStreamRecorder()
			recorder.install(executor)
			executor.verifiedContainerID = "container-1"

			var captureStdout, captureStderr io.Writer
			recorder.setStreamHook(func(
				ctx context.Context,
				open criLifecycleTestOpenCall,
				stdout io.Writer,
				stderr io.Writer,
			) StreamOutcome {
				captureStdout = stdout
				captureStderr = stderr
				deadline, ok := ctx.Deadline()
				assert.True(t, ok)
				assert.LessOrEqual(t, time.Until(deadline), 2*time.Second)
				return tc.outcome(stdout, stderr)
			})

			result, err := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, tc.command, 2*time.Second))
			require.NoError(t, err)
			payload := criExecutorTestDecodeResult(t, result)
			assert.Equal(t, resultStatusCompleted, payload.Status)
			require.NotNil(t, payload.ExitCode)
			assert.Equal(t, tc.wantExit, *payload.ExitCode)
			assert.Equal(t, tc.wantStdout, payload.Stdout)
			assert.Equal(t, tc.wantStderr, payload.Stderr)
			require.NotNil(t, payload.DurationMS)
			assert.GreaterOrEqual(t, *payload.DurationMS, int64(0))
			assert.False(t, payload.Truncated)
			assert.NotNil(t, captureStdout)
			assert.NotNil(t, captureStderr)

			opens := recorder.openCalls()
			require.Len(t, opens, 1)
			open := opens[0]
			assert.Equal(t, "container-1", open.ContainerID)
			require.Len(t, open.Argv, 8)
			assert.Equal(t, effective.Shell, open.Argv[0])
			assert.Equal(t, "-c", open.Argv[1])
			assert.Equal(t, foregroundLauncherScript, open.Argv[2])
			assert.Equal(t, launcherProcessName, open.Argv[3])
			assert.Equal(t, "", open.Argv[4])
			assert.Equal(t, effective.Shell, open.Argv[5])
			assert.Equal(t, tc.command, open.Argv[6])
			assert.Regexp(t, "^[0-9a-f]{32}$", open.Argv[7])
			assert.Equal(t, 1, client.callCount("ListPodSandboxes"))
			criExecutorTestNoWorkloadMutation(t, client)
			assert.Zero(t, client.callCount("ImageStatus"))
			assert.Zero(t, client.callCount("PullImage"))
		})
	}
}

func TestCRIExecutorForegroundPreservesWorkingDirectoryAsPositionalArg(t *testing.T) {
	effective := criLifecycleTestEffective(t, nil)
	client := &criLifecycleTestClient{}
	executor := criLifecycleTestNewExecutor(t, effective, client, "bot-123")
	now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
	executor.clock = func() time.Time { return now }
	criLifecycleTestWireRunning(client, executor, "bot-123", now.Add(-time.Minute))
	recorder := newCRILifecycleTestStreamRecorder()
	recorder.install(executor)
	executor.verifiedContainerID = "container-1"

	directory := "-dashdir with spaces"
	command := "printf '%s' \"$PWD\"; echo \"$1\""
	req := Request{
		Command:    command,
		Shell:      effective.Shell,
		WorkingDir: directory,
		Timeout:    effective.Timeout,
	}
	result, err := executor.Execute(t.Context(), req)
	require.NoError(t, err)
	assert.Equal(t, resultStatusCompleted, criExecutorTestDecodeResult(t, result).Status)
	opens := recorder.openCalls()
	require.Len(t, opens, 1)
	require.Len(t, opens[0].Argv, 8)
	assert.Equal(t, directory, opens[0].Argv[4])
	assert.Equal(t, effective.Shell, opens[0].Argv[5])
	assert.Equal(t, command, opens[0].Argv[6])
	assert.Regexp(t, "^[0-9a-f]{32}$", opens[0].Argv[7])
	criExecutorTestNoWorkloadMutation(t, client)
}

func TestCRIExecutorForegroundMarkerErrors(t *testing.T) {
	t.Run("directory marker fails command without result and hides command body", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
			effective.MaxOutputBytes = 1
		})
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, "bot-123")
		now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
		executor.clock = func() time.Time { return now }
		criLifecycleTestWireRunning(client, executor, "bot-123", now.Add(-time.Minute))
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		executor.verifiedContainerID = "container-1"

		commandSentinel := "secret-command-body"
		directory := "/missing directory"
		recorder.setStreamHook(func(
			_ context.Context,
			open criLifecycleTestOpenCall,
			_ io.Writer,
			stderr io.Writer,
		) StreamOutcome {
			line := fmt.Sprintf("%s%s\n", launcherDirErrorPrefix, open.marker())
			_, _ = io.WriteString(stderr, "noise before\n")
			_, _ = io.WriteString(stderr, line[:5])
			_, _ = io.WriteString(stderr, line[5:])
			return StreamOutcome{Established: true, Err: criLifecycleTestExitError{code: 125}}
		})

		_, err := executor.Execute(t.Context(), Request{
			Command:    commandSentinel,
			Shell:      effective.Shell,
			WorkingDir: directory,
			Timeout:    effective.Timeout,
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "directory stage")
		assert.Contains(t, err.Error(), directory)
		assert.Contains(t, err.Error(), "foreground command was not started")
		assert.Contains(t, err.Error(), "not replayed")
		assert.NotContains(t, err.Error(), commandSentinel)
		assert.Len(t, recorder.openCalls(), 1)
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("directory marker without trailing newline is detected", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		recorder.setStreamHook(func(
			_ context.Context,
			open criLifecycleTestOpenCall,
			_ io.Writer,
			stderr io.Writer,
		) StreamOutcome {
			_, _ = io.WriteString(stderr, fmt.Sprintf("%s%s", launcherDirErrorPrefix, open.marker()))
			return StreamOutcome{Established: true}
		})
		_, err := executor.Execute(
			t.Context(),
			criExecutorTestForegroundRequest(effective, "true", effective.Timeout),
		)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "directory stage")
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("foreground log marker reports log stage failure", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		recorder.setStreamHook(func(
			_ context.Context,
			open criLifecycleTestOpenCall,
			_ io.Writer,
			stderr io.Writer,
		) StreamOutcome {
			_, _ = io.WriteString(stderr, fmt.Sprintf("%s%s\r\n", launcherLogErrorPrefix, open.marker()))
			return StreamOutcome{Established: true}
		})
		_, err := executor.Execute(
			t.Context(),
			criExecutorTestForegroundRequest(effective, "true", effective.Timeout),
		)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "log stage")
		assert.Contains(t, err.Error(), "foreground command")
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("marker line is distinct per call", func(t *testing.T) {
		executor, _, recorder, effective := criExecutorTestRunningVerified(t)
		recorder.setStreamHook(func(
			_ context.Context,
			open criLifecycleTestOpenCall,
			_ io.Writer,
			stderr io.Writer,
		) StreamOutcome {
			if open.command() == "first" {
				_, _ = io.WriteString(stderr, fmt.Sprintf("%s%s\n", launcherDirErrorPrefix, open.marker()))
				return StreamOutcome{Established: true}
			}
			return StreamOutcome{Established: true}
		})
		_, firstErr := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "first", effective.Timeout))
		require.Error(t, firstErr)
		firstMarker := recorder.openCalls()[0].marker()

		result, secondErr := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "second", effective.Timeout))
		require.NoError(t, secondErr)
		assert.Equal(t, resultStatusCompleted, criExecutorTestDecodeResult(t, result).Status)
		opens := recorder.openCalls()
		require.Len(t, opens, 2)
		assert.NotEqual(t, firstMarker, opens[1].marker())
		assert.Regexp(t, "^[0-9a-f]{32}$", opens[1].marker())
	})
}

func TestCRIExecutorForegroundOutputBudget(t *testing.T) {
	effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
		effective.MaxOutputBytes = 16
	})
	client := &criLifecycleTestClient{}
	executor := criLifecycleTestNewExecutor(t, effective, client, "bot-123")
	now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
	executor.clock = func() time.Time { return now }
	criLifecycleTestWireRunning(client, executor, "bot-123", now.Add(-time.Minute))
	recorder := newCRILifecycleTestStreamRecorder()
	recorder.install(executor)
	executor.verifiedContainerID = "container-1"
	recorder.setStreamHook(func(
		_ context.Context,
		_ criLifecycleTestOpenCall,
		stdout io.Writer,
		stderr io.Writer,
	) StreamOutcome {
		_, _ = io.WriteString(stdout, strings.Repeat("a", 100))
		_, _ = io.WriteString(stderr, strings.Repeat("b", 100))
		return StreamOutcome{Established: true, Err: criLifecycleTestExitError{code: 4}}
	})

	result, err := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "noisy", effective.Timeout))
	require.NoError(t, err)
	payload := criExecutorTestDecodeResult(t, result)
	assert.Equal(t, resultStatusCompleted, payload.Status)
	require.NotNil(t, payload.ExitCode)
	assert.Equal(t, 4, *payload.ExitCode)
	assert.True(t, payload.Truncated)
	assert.Contains(t, payload.Stdout, "bytes omitted by output limit")
	assert.Contains(t, payload.Stderr, "bytes omitted by output limit")
	assert.LessOrEqual(t, len(payload.Stdout), 200)
	assert.LessOrEqual(t, len(payload.Stderr), 200)
}

func TestCRIExecutorForegroundTimeoutCancelAndUnknownOutcomes(t *testing.T) {
	t.Run("foreground timeout returns timeout result with partial output and warning", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
			effective.MaxOutputBytes = 8
		})
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, "bot-123")
		now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
		executor.clock = func() time.Time { return now }
		criLifecycleTestWireRunning(client, executor, "bot-123", now.Add(-time.Minute))
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		executor.verifiedContainerID = "container-1"
		recorder.setStreamHook(func(
			ctx context.Context,
			_ criLifecycleTestOpenCall,
			stdout io.Writer,
			stderr io.Writer,
		) StreamOutcome {
			_, _ = io.WriteString(stdout, "partial-stdout-data")
			_, _ = io.WriteString(stderr, "partial-stderr-data")
			<-ctx.Done()
			return StreamOutcome{Established: true, Err: ctx.Err()}
		})

		started := time.Now()
		reqTimeout := 75 * time.Millisecond
		result, err := executor.Execute(
			t.Context(),
			criExecutorTestForegroundRequest(effective, "long-running", reqTimeout),
		)
		require.NoError(t, err)
		assert.GreaterOrEqual(t, time.Since(started), reqTimeout)
		payload := criExecutorTestDecodeResult(t, result)
		assert.Equal(t, resultStatusTimeout, payload.Status)
		assert.Nil(t, payload.ExitCode)
		assert.True(t, payload.Truncated)
		assert.NotEmpty(t, payload.Stdout)
		assert.NotEmpty(t, payload.Stderr)
		assert.Contains(t, payload.Stdout, "bytes omitted by output limit")
		assert.Contains(t, payload.Stderr, "bytes omitted by output limit")
		require.NotNil(t, payload.DurationMS)
		assert.GreaterOrEqual(t, *payload.DurationMS, reqTimeout.Milliseconds())
		assert.Contains(t, payload.Message, "exceeded its foreground timeout")
		assert.Contains(t, payload.Message, "75ms")
		assert.Contains(t, payload.Message, "bot stopped waiting")
		assert.Contains(t, payload.Message, "may still be running in the shared container")
		assert.Contains(t, payload.Message, "not confirmed stopped")
		assert.Contains(t, payload.Message, "not replayed")
		assert.Len(t, recorder.openCalls(), 1)
		assert.Len(t, recorder.streamCalls(), 1)
		assert.Equal(t, 1, client.callCount("ListPodSandboxes"))
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("zero request timeout falls back to effective timeout", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
			effective.Timeout = 75 * time.Millisecond
		})
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, "bot-123")
		now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
		executor.clock = func() time.Time { return now }
		criLifecycleTestWireRunning(client, executor, "bot-123", now.Add(-time.Minute))
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		executor.verifiedContainerID = "container-1"
		recorder.setStreamHook(func(ctx context.Context, _ criLifecycleTestOpenCall, _, _ io.Writer) StreamOutcome {
			<-ctx.Done()
			return StreamOutcome{Established: true, Err: ctx.Err()}
		})
		result, err := executor.Execute(t.Context(), Request{
			Command: "sleep",
			Shell:   effective.Shell,
			Timeout: 0,
		})
		require.NoError(t, err)
		payload := criExecutorTestDecodeResult(t, result)
		assert.Equal(t, resultStatusTimeout, payload.Status)
		assert.Contains(t, payload.Message, "75ms")
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("pre-establishment timeout returns launch error not timeout result", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		recorder.setStreamHook(func(
			ctx context.Context,
			_ criLifecycleTestOpenCall,
			_, _ io.Writer,
		) StreamOutcome {
			<-ctx.Done()
			return StreamOutcome{Established: false, Err: ctx.Err()}
		})
		result, err := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "never-starts", 75*time.Millisecond))
		require.Error(t, err)
		assert.ErrorIs(t, err, context.DeadlineExceeded)
		assert.Contains(t, err.Error(), "before the command stream was established")
		assert.Contains(t, err.Error(), "effective foreground timeout (75ms) expired")
		assert.Contains(t, err.Error(), "not confirmed started")
		assert.Contains(t, err.Error(), "not replayed")
		assert.Contains(t, err.Error(), "increase the timeout or use background: true")
		assert.Empty(t, result.payload)
		assert.Len(t, recorder.openCalls(), 1)
		assert.Len(t, recorder.streamCalls(), 1)
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("synthetic establishment deadline error reports loopback guidance", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		recorder.setStreamHook(func(
			context.Context,
			criLifecycleTestOpenCall,
			io.Writer,
			io.Writer,
		) StreamOutcome {
			return StreamOutcome{Established: false, Err: context.DeadlineExceeded}
		})
		result, err := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "x", effective.Timeout))
		require.Error(t, err)
		assert.ErrorIs(t, err, context.DeadlineExceeded)
		assert.Contains(t, err.Error(), "stream establishment timed out")
		assert.Contains(t, err.Error(), "--streaming-bind-addr=127.0.0.1")
		assert.Contains(t, err.Error(), "not confirmed started")
		assert.Empty(t, result.payload)
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("caller cancellation after establishment is cancellation error not timeout result", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		streamStarted := make(chan struct{})
		recorder.setStreamHook(func(
			ctx context.Context,
			_ criLifecycleTestOpenCall,
			_, _ io.Writer,
		) StreamOutcome {
			close(streamStarted)
			<-ctx.Done()
			return StreamOutcome{Established: true, Err: ctx.Err()}
		})
		callerCtx, cancel := context.WithCancel(t.Context())
		done := make(chan struct {
			result Result
			err    error
		}, 1)
		go func() {
			result, err := executor.Execute(callerCtx, criExecutorTestForegroundRequest(effective, "cancel-me", time.Second))
			done <- struct {
				result Result
				err    error
			}{result: result, err: err}
		}()
		<-streamStarted
		cancel()
		output := criLifecycleTestWaitValue(t, done)
		require.Error(t, output.err)
		assert.ErrorIs(t, output.err, context.Canceled)
		assert.Contains(t, output.err.Error(), "caller canceled the operation")
		assert.Contains(t, output.err.Error(), "may still be running in the shared container")
		assert.Contains(t, output.err.Error(), "outcome is unknown")
		assert.Contains(t, output.err.Error(), "not replayed")
		assert.NotContains(t, output.err.Error(), "status\":\"timeout")
		assert.Empty(t, output.result.payload)
		assert.Len(t, recorder.openCalls(), 1)
		assert.Len(t, recorder.streamCalls(), 1)
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("caller deadline after establishment is error not timeout result", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		recorder.setStreamHook(func(
			ctx context.Context,
			_ criLifecycleTestOpenCall,
			_, _ io.Writer,
		) StreamOutcome {
			<-ctx.Done()
			return StreamOutcome{Established: true, Err: ctx.Err()}
		})
		callerCtx, cancel := context.WithTimeout(t.Context(), 75*time.Millisecond)
		defer cancel()
		result, err := executor.Execute(callerCtx, criExecutorTestForegroundRequest(effective, "deadline-me", time.Second))
		require.Error(t, err)
		assert.ErrorIs(t, err, context.DeadlineExceeded)
		assert.Contains(t, err.Error(), "caller deadline expired")
		assert.Contains(t, err.Error(), "may still be running in the shared container")
		assert.Contains(t, err.Error(), "outcome is unknown")
		assert.Contains(t, err.Error(), "not replayed")
		assert.Empty(t, result.payload)
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("non-typed stream errors after establishment stay unknown and sanitized", func(t *testing.T) {
		cases := []struct {
			name       string
			err        func() error
			wantPhrase string
		}{
			{name: "EOF", err: func() error { return fmt.Errorf("wrapped: %w", io.EOF) }, wantPhrase: "ended unexpectedly (EOF)"},
			{name: "reset", err: func() error { return fmt.Errorf("wrapped: %w", syscall.ECONNRESET) }, wantPhrase: "connection was reset"},
			{name: "net timeout", err: func() error {
				return &net.OpError{Op: "read", Net: "tcp", Err: os.ErrDeadlineExceeded}
			}, wantPhrase: "timed out before completion"},
			{name: "decode", err: func() error { return errors.New("failed to decode protobuf frame") }, wantPhrase: "protocol or decode failure"},
			{name: "generic", err: func() error {
				return errors.New("opaque transport error raw-output-sentinel http://127.0.0.1:1/exec?token=url-sentinel")
			}, wantPhrase: "failed with a transport error"},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				executor, client, recorder, effective := criExecutorTestRunningVerified(t)
				recorder.setStreamHook(func(
					_ context.Context,
					_ criLifecycleTestOpenCall,
					_, _ io.Writer,
				) StreamOutcome {
					return StreamOutcome{Established: true, Err: tc.err()}
				})
				result, err := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "cmd", effective.Timeout))
				require.Error(t, err)
				assert.Empty(t, result.payload)
				assert.Contains(t, err.Error(), tc.wantPhrase)
				if tc.name == "generic" {
					assert.NotContains(t, err.Error(), "raw-output-sentinel")
					assert.NotContains(t, err.Error(), "url-sentinel")
				}
				assert.Contains(t, err.Error(), "may have run or may still be running in the shared container")
				assert.Contains(t, err.Error(), "outcome is unknown")
				assert.Contains(t, err.Error(), "not replayed")
				assert.Len(t, recorder.openCalls(), 1)
				assert.Len(t, recorder.streamCalls(), 1)
				criExecutorTestNoWorkloadMutation(t, client)
			})
		}
	})

	t.Run("unsupported streaming protocol with launch evidence reports unknown outcome", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		recorder.setStreamHook(func(
			context.Context,
			criLifecycleTestOpenCall,
			io.Writer,
			io.Writer,
		) StreamOutcome {
			return StreamOutcome{
				Observed101: true,
				Err:         newCRIUnsupportedStreamProtocolError(),
			}
		})
		result, err := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "cmd", effective.Timeout))
		require.Error(t, err)
		assert.Empty(t, result.payload)
		assert.ErrorIs(t, err, errCRIUnsupportedStreamProtocol)
		assert.Contains(t, err.Error(), "the streaming listener returned a 101 upgrade with an unsupported stream protocol version")
		assert.Contains(t, err.Error(), "CRI stream stage failed after the command stream was established")
		assert.Contains(t, err.Error(), "the command may have run or may still be running in the shared container and the outcome is unknown")
		assert.Contains(t, err.Error(), "inspect the shared workload before deciding whether to retry because retrying may run the command again")
		assert.NotContains(t, err.Error(), "not confirmed started")
		assert.NotContains(t, err.Error(), "before the command stream was established")
		assert.Len(t, recorder.openCalls(), 1)
		assert.Len(t, recorder.streamCalls(), 1)
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("unsupported streaming protocol without launch evidence stays protocol error", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		recorder.setStreamHook(func(
			context.Context,
			criLifecycleTestOpenCall,
			io.Writer,
			io.Writer,
		) StreamOutcome {
			return StreamOutcome{Err: newCRIUnsupportedStreamProtocolError()}
		})
		result, err := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "cmd", effective.Timeout))
		require.Error(t, err)
		assert.Empty(t, result.payload)
		assert.ErrorIs(t, err, errCRIUnsupportedStreamProtocol)
		assert.Contains(t, err.Error(), "the streaming listener returned a 101 upgrade with an unsupported stream protocol version")
		assert.Contains(t, err.Error(), "V5-V1")
		assert.Contains(t, err.Error(), "not confirmed started")
		assert.NotContains(t, err.Error(), "outcome is unknown")
		assert.NotContains(t, err.Error(), "after the command stream was established")
		assert.Len(t, recorder.openCalls(), 1)
		assert.Len(t, recorder.streamCalls(), 1)
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("unsupported protocol phrase in runtime error keeps unknown outcome", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		recorder.setStreamHook(func(
			context.Context,
			criLifecycleTestOpenCall,
			io.Writer,
			io.Writer,
		) StreamOutcome {
			return StreamOutcome{
				Established: true,
				AnyOutput:   true,
				Err:         errors.New("runtime codec error: unsupported stream protocol version"),
			}
		})
		result, err := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "cmd", effective.Timeout))
		require.Error(t, err)
		assert.Empty(t, result.payload)
		assert.NotErrorIs(t, err, errCRIUnsupportedStreamProtocol)
		assert.Contains(t, err.Error(), "CRI stream stage failed after the command stream was established")
		assert.Contains(t, err.Error(), "the command may have run or may still be running in the shared container and the outcome is unknown")
		assert.Contains(t, err.Error(), "inspect the shared workload before deciding whether to retry because retrying may run the command again")
		assert.NotContains(t, err.Error(), "not confirmed started")
		assert.NotContains(t, err.Error(), "before the command stream was established")
		assert.NotContains(t, err.Error(), "no switched-protocol upgrade was observed")
		assert.Len(t, recorder.openCalls(), 1)
		assert.Len(t, recorder.streamCalls(), 1)
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("missing shell after establishment reports configured shell diagnostics with unknown outcome", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		recorder.setStreamHook(func(
			context.Context,
			criLifecycleTestOpenCall,
			io.Writer,
			io.Writer,
		) StreamOutcome {
			return StreamOutcome{
				Established: true,
				Err:         errors.New(`OCI runtime exec failed: exec: "sh": executable file not found in $PATH`),
			}
		})
		result, err := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "cmd", effective.Timeout))
		require.Error(t, err)
		assert.Empty(t, result.payload)
		assert.Contains(t, err.Error(), "the configured shell executable could not be launched")
		assert.Contains(t, err.Error(), "executable file not found in the image")
		assert.Contains(t, err.Error(), "configured shell")
		assert.Contains(t, err.Error(), "shell.environments.cri.cri.image")
		assert.Contains(t, err.Error(), "the command may have run or may still be running in the shared container and the outcome is unknown")
		assert.Contains(t, err.Error(), "not replayed")
		assert.NotContains(t, err.Error(), "OCI runtime")
		assert.NotContains(t, err.Error(), "not found in $PATH")
		assert.Len(t, recorder.openCalls(), 1)
		assert.Len(t, recorder.streamCalls(), 1)
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("late observed 101 or output without established flag reports unknown outcome", func(t *testing.T) {
		cases := []struct {
			name    string
			outcome func() StreamOutcome
		}{
			{
				name: "observed 101",
				outcome: func() StreamOutcome {
					return StreamOutcome{
						Established: false,
						Observed101: true,
						Err:         errors.New("late upgrade failed"),
					}
				},
			},
			{
				name: "any output",
				outcome: func() StreamOutcome {
					return StreamOutcome{
						Established: false,
						AnyOutput:   true,
						Err:         errors.New("stream failed after output"),
					}
				},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				executor, client, recorder, effective := criExecutorTestRunningVerified(t)
				recorder.setStreamHook(func(
					context.Context,
					criLifecycleTestOpenCall,
					io.Writer,
					io.Writer,
				) StreamOutcome {
					return tc.outcome()
				})
				result, err := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "cmd", effective.Timeout))
				require.Error(t, err)
				assert.Empty(t, result.payload)
				assert.Contains(t, err.Error(), "CRI stream stage failed after the command stream was established")
				assert.Contains(t, err.Error(), "may have run or may still be running in the shared container")
				assert.Contains(t, err.Error(), "outcome is unknown")
				assert.Contains(t, err.Error(), "not replayed")
				assert.NotContains(t, err.Error(), "not confirmed started")
				assert.NotContains(t, err.Error(), "before the command stream was established")
				assert.NotContains(t, err.Error(), "no switched-protocol upgrade was observed")
				criExecutorTestNoWorkloadMutation(t, client)
			})
		}
	})
}

func TestCRIExecutorForegroundOpenFailuresAndNoReplay(t *testing.T) {
	t.Run("gRPC NotFound reports vanished container and next call recovers without replaying first command", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, nil)
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, "bot-123")
		now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
		executor.clock = func() time.Time { return now }
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)

		failingOpen := true
		missing := false
		recorder.setOpenHook(func(_ context.Context, containerID string, _ []string) error {
			if containerID == "container-1" && failingOpen {
				return status.Error(codes.NotFound, "container not found")
			}
			return nil
		})

		var stateMu sync.Mutex
		currentContainer := "container-1"
		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			stateMu.Lock()
			gone := missing
			stateMu.Unlock()
			if gone {
				return nil, nil
			}
			return []*runtimeapi.PodSandbox{criLifecycleTestSandbox("sandbox-1", "bot-123")}, nil
		}
		client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
			return &runtimeapi.PodSandboxStatus{Id: "sandbox-1", State: runtimeapi.PodSandboxState_SANDBOX_READY}, nil
		}
		client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
			stateMu.Lock()
			id := currentContainer
			stateMu.Unlock()
			return []*runtimeapi.Container{criLifecycleTestExpectedContainer(id, "bot-123")}, nil
		}
		client.containerStatus = func(_ context.Context, id string) (*runtimeapi.ContainerStatus, error) {
			return criLifecycleTestContainerStatus(
				id,
				executor.model.ConfigHash(),
				runtimeapi.ContainerState_CONTAINER_RUNNING,
				now.Add(-time.Minute),
			), nil
		}
		client.imageStatus = func(context.Context, string) (*runtimeapi.Image, error) {
			return &runtimeapi.Image{}, nil
		}
		client.runPodSandbox = func(context.Context, *runtimeapi.PodSandboxConfig) (string, error) {
			return "sandbox-new", nil
		}
		client.createContainer = func(
			context.Context,
			string,
			*runtimeapi.ContainerConfig,
			*runtimeapi.PodSandboxConfig,
		) (string, error) {
			stateMu.Lock()
			currentContainer = "container-2"
			stateMu.Unlock()
			return "container-2", nil
		}
		executor.verifiedContainerID = "container-1"

		_, err := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "first-command", effective.Timeout))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "workload container vanished or is no longer available")
		assert.Contains(t, err.Error(), "not found during Exec negotiation")
		assert.Contains(t, err.Error(), "command was not started and was not replayed")
		assert.Contains(t, err.Error(), "next authorized execute_command will rediscover")
		opens := recorder.openCalls()
		require.Len(t, opens, 1)
		assert.Equal(t, "first-command", opens[0].command())
		assert.Empty(t, recorder.streamCalls())
		assert.Equal(t, 1, client.callCount("ListPodSandboxes"))
		criExecutorTestNoWorkloadMutation(t, client)

		stateMu.Lock()
		missing = true
		stateMu.Unlock()
		failingOpen = false
		result, err := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "second-command", effective.Timeout))
		require.NoError(t, err)
		payload := criExecutorTestDecodeResult(t, result)
		assert.Equal(t, resultStatusCompleted, payload.Status)
		assert.Equal(t, 1, client.callCount("RunPodSandbox"))
		assert.Equal(t, 1, client.callCount("CreateContainer"))
		assert.Equal(t, 1, client.callCount("StartContainer"))
		allOpens := recorder.openCalls()
		require.Len(t, allOpens, 3)
		assert.Equal(t, "first-command", allOpens[0].command())
		assert.Equal(t, "true", allOpens[1].command())
		assert.Equal(t, "container-2", allOpens[1].ContainerID)
		assert.Equal(t, "second-command", allOpens[2].command())
		assert.Equal(t, "container-2", allOpens[2].ContainerID)
		streams := recorder.streamCalls()
		require.Len(t, streams, 2)
		assert.Equal(t, "true", streams[0].Open.command())
		assert.Equal(t, "second-command", streams[1].Open.command())
		assert.Equal(t, 2, client.callCount("ListPodSandboxes"))
	})

	t.Run("open timeout uses effective foreground timeout and does not return timeout result", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		recorder.setOpenHook(func(ctx context.Context, _ string, _ []string) error {
			<-ctx.Done()
			return ctx.Err()
		})
		result, err := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "open-timeout", 75*time.Millisecond))
		require.Error(t, err)
		assert.ErrorIs(t, err, context.DeadlineExceeded)
		assert.Contains(t, err.Error(), "effective foreground timeout (75ms) expired during Exec negotiation")
		assert.Contains(t, err.Error(), "not confirmed started and was not replayed")
		assert.Contains(t, err.Error(), "increase the timeout or use background: true")
		assert.Empty(t, result.payload)
		assert.Len(t, recorder.openCalls(), 1)
		assert.Empty(t, recorder.streamCalls())
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("open caller cancellation and deadline are reported distinctly", func(t *testing.T) {
		for _, tc := range []struct {
			name     string
			makeCtx  func(*testing.T) (context.Context, context.CancelFunc)
			wantErr  error
			wantText string
		}{
			{
				name: "canceled",
				makeCtx: func(t *testing.T) (context.Context, context.CancelFunc) {
					ctx, cancel := context.WithCancel(t.Context())
					time.AfterFunc(40*time.Millisecond, cancel)
					return ctx, cancel
				},
				wantErr:  context.Canceled,
				wantText: "caller canceled during Exec negotiation",
			},
			{
				name: "deadline",
				makeCtx: func(t *testing.T) (context.Context, context.CancelFunc) {
					return context.WithTimeout(t.Context(), 60*time.Millisecond)
				},
				wantErr:  context.DeadlineExceeded,
				wantText: "caller deadline expired during Exec negotiation",
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				executor, client, recorder, effective := criExecutorTestRunningVerified(t)
				recorder.setOpenHook(func(ctx context.Context, _ string, _ []string) error {
					<-ctx.Done()
					return ctx.Err()
				})
				ctx, cancel := tc.makeCtx(t)
				defer cancel()
				result, err := executor.Execute(ctx, criExecutorTestForegroundRequest(effective, "open-cancel", time.Second))
				require.Error(t, err)
				assert.ErrorIs(t, err, tc.wantErr)
				assert.Contains(t, err.Error(), tc.wantText)
				assert.Contains(t, err.Error(), "not confirmed started and was not replayed")
				assert.Empty(t, result.payload)
				assert.Empty(t, recorder.streamCalls())
				assert.Len(t, recorder.openCalls(), 1)
				criExecutorTestNoWorkloadMutation(t, client)
			})
		}
	})

	t.Run("synthetic open deadline and canceled errors include guidance", func(t *testing.T) {
		for _, tc := range []struct {
			name     string
			openErr  error
			wantText []string
			wantErr  error
		}{
			{
				name:    "deadline",
				openErr: context.DeadlineExceeded,
				wantText: []string{
					"stream negotiation timed out",
					"15-second establishment limit",
					"--streaming-bind-addr=127.0.0.1",
					"not confirmed started and was not replayed",
				},
				wantErr: context.DeadlineExceeded,
			},
			{
				name:    "canceled",
				openErr: context.Canceled,
				wantText: []string{
					"Exec negotiation was canceled",
					"before a switched-protocol upgrade was observed",
					"not confirmed started and was not replayed",
				},
				wantErr: context.Canceled,
			},
		} {
			t.Run(tc.name, func(t *testing.T) {
				executor, client, recorder, effective := criExecutorTestRunningVerified(t)
				recorder.setOpenHook(func(context.Context, string, []string) error {
					return tc.openErr
				})
				result, err := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "x", effective.Timeout))
				require.Error(t, err)
				assert.ErrorIs(t, err, tc.wantErr)
				for _, fragment := range tc.wantText {
					assert.Contains(t, err.Error(), fragment)
				}
				assert.Empty(t, result.payload)
				assert.Empty(t, recorder.streamCalls())
				criExecutorTestNoWorkloadMutation(t, client)
			})
		}
	})

	t.Run("generic open failure redacts command, URL, environment, endpoint and instance", func(t *testing.T) {
		const (
			instanceSentinel = "shell-instance-sentinel"
			envSentinel      = "env-value-sentinel"
			endpointSentinel = "shell-endpoint-value-sentinel"
			commandSentinel  = "secret-command-body"
			urlTokenSentinel = "url-token-sentinel"
		)
		effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
			effective.CRI.RuntimeEndpoint = fmt.Sprintf("unix:///tmp/%s", endpointSentinel)
			effective.CRI.InstanceName = instanceSentinel
			effective.CRI.Env = []config.ShellEnvVar{{Name: "API_TOKEN", Value: envSentinel}}
		})
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, instanceSentinel)
		now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
		executor.clock = func() time.Time { return now }
		criLifecycleTestWireRunning(client, executor, instanceSentinel, now.Add(-time.Minute))
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		executor.verifiedContainerID = "container-1"
		recorder.setOpenHook(func(context.Context, string, []string) error {
			return fmt.Errorf(
				"dial failed for %s with command %s env %s endpoint %s instance %s http://127.0.0.1:99/exec?token=%s",
				commandSentinel,
				commandSentinel,
				envSentinel,
				endpointSentinel,
				instanceSentinel,
				urlTokenSentinel,
			)
		})
		_, err := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, commandSentinel, effective.Timeout))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "CRI launch stage failed while opening the exec command stream")
		assert.Contains(t, err.Error(), "not confirmed started and was not replayed")
		assert.Contains(t, err.Error(), "--streaming-bind-addr=127.0.0.1")
		for _, value := range []string{
			instanceSentinel,
			envSentinel,
			endpointSentinel,
			commandSentinel,
			urlTokenSentinel,
		} {
			assert.NotContains(t, err.Error(), value)
		}
		assert.Empty(t, recorder.streamCalls())
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("foreground token failure executes nothing", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		entropyErr := errors.New("entropy unavailable")
		executor.random = criLifecycleTestFailingReader{err: entropyErr}
		result, err := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "true", effective.Timeout))
		require.Error(t, err)
		assert.ErrorIs(t, err, entropyErr)
		assert.Contains(t, err.Error(), "could not generate the per-call random launcher marker")
		assert.Contains(t, err.Error(), "command was not started and was not replayed")
		assert.Empty(t, result.payload)
		assert.Empty(t, recorder.openCalls())
		assert.Empty(t, recorder.streamCalls())
		criExecutorTestNoWorkloadMutation(t, client)
	})
}

func TestCRIBackgroundLaunchSuccessArgvAndFreshTokens(t *testing.T) {
	effective := criLifecycleTestEffective(t, func(effective *config.ShellEffective) {
		effective.Timeout = 2 * time.Second
	})
	client := &criLifecycleTestClient{}
	executor := criLifecycleTestNewExecutor(t, effective, client, "bot-123")
	now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
	executor.clock = func() time.Time { return now }
	criLifecycleTestWireRunning(client, executor, "bot-123", now.Add(-time.Minute))
	recorder := newCRILifecycleTestStreamRecorder()
	recorder.install(executor)
	executor.verifiedContainerID = "container-1"

	command := "printf '%s\\n' \"$1\";\nprintf 'quoted \"value\" and ;&|()'\nsleep 60"
	directory := "-dashdir with spaces"
	var firstLogPath, firstMarker string
	recorder.setStreamHook(func(
		ctx context.Context,
		open criLifecycleTestOpenCall,
		stdout io.Writer,
		stderr io.Writer,
	) StreamOutcome {
		deadline, ok := ctx.Deadline()
		require.True(t, ok)
		remaining := time.Until(deadline)
		assert.Greater(t, remaining, criBackgroundControlTimeout-5*time.Second)
		assert.LessOrEqual(t, remaining, criBackgroundControlTimeout)
		require.Len(t, open.Argv, 9)
		assert.Equal(t, effective.Shell, open.Argv[0])
		assert.Equal(t, "-c", open.Argv[1])
		assert.Equal(t, backgroundLauncherScript, open.Argv[2])
		assert.Equal(t, launcherProcessName, open.Argv[3])
		assert.Equal(t, directory, open.Argv[4])
		assert.Equal(t, effective.Shell, open.Argv[5])
		assert.Equal(t, command, open.Argv[6])
		assert.Regexp(t, "^/tmp/tg-harness-shell-[0-9a-f]{32}\\.log$", open.Argv[7])
		assert.Regexp(t, "^[0-9a-f]{32}$", open.Argv[8])
		token := strings.TrimSuffix(strings.TrimPrefix(open.Argv[7], "/tmp/tg-harness-shell-"), ".log")
		assert.Len(t, token, 32)
		assert.Equal(t, launcherLogPathForToken(token), open.Argv[7])
		assert.NotEqual(t, token, open.Argv[8])
		if firstLogPath == "" {
			firstLogPath = open.Argv[7]
			firstMarker = open.Argv[8]
		}
		time.Sleep(80 * time.Millisecond)
		_, _ = io.WriteString(stderr, "some non-marker warning\n")
		_, _ = io.WriteString(stdout, "4291\r\n")
		return StreamOutcome{Established: true}
	})

	result, err := executor.Execute(t.Context(), Request{
		Command:    command,
		Shell:      effective.Shell,
		WorkingDir: directory,
		Background: true,
		Timeout:    10 * time.Millisecond,
	})
	require.NoError(t, err)
	payload := criExecutorTestDecodeResult(t, result)
	assert.Equal(t, resultStatusStarted, payload.Status)
	require.NotNil(t, payload.PID)
	assert.Equal(t, 4291, *payload.PID)
	assert.Equal(t, firstLogPath, payload.LogFile)
	assert.Nil(t, payload.ExitCode)
	assert.Nil(t, payload.DurationMS)
	assert.Empty(t, payload.Stdout)
	assert.Empty(t, payload.Stderr)
	assert.Empty(t, payload.Message)
	assert.False(t, payload.Truncated)
	assert.Equal(t, 1, client.callCount("ListPodSandboxes"))
	assert.Len(t, recorder.openCalls(), 1)
	assert.Len(t, recorder.streamCalls(), 1)
	criExecutorTestNoWorkloadMutation(t, client)
	assert.Zero(t, client.callCount("ImageStatus"))
	assert.Zero(t, client.callCount("PullImage"))

	recorder.setStreamHook(func(
		_ context.Context,
		_ criLifecycleTestOpenCall,
		stdout io.Writer,
		_ io.Writer,
	) StreamOutcome {
		_, _ = io.WriteString(stdout, "123\n")
		return StreamOutcome{Established: true, Err: criLifecycleTestExitError{code: 0}}
	})
	result, err = executor.Execute(t.Context(), Request{
		Command:    "second-background",
		Shell:      effective.Shell,
		Background: true,
	})
	require.NoError(t, err)
	payload = criExecutorTestDecodeResult(t, result)
	assert.Equal(t, resultStatusStarted, payload.Status)
	require.NotNil(t, payload.PID)
	secondOpen := recorder.openCalls()[1]
	assert.NotEqual(t, firstLogPath, secondOpen.Argv[7])
	assert.NotEqual(t, firstMarker, secondOpen.Argv[8])
}

func TestCRIBackgroundPIDAndMarkerValidation(t *testing.T) {
	invalidPIDCases := []struct {
		name   string
		stdout string
	}{
		{name: "empty stdout", stdout: ""},
		{name: "non numeric", stdout: "abc\n"},
		{name: "zero", stdout: "0\n"},
		{name: "negative", stdout: "-5\n"},
		{name: "leading space", stdout: " 42\n"},
		{name: "two lines", stdout: "12\n34\n"},
		{name: "integer overflow", stdout: "999999999999999999999999999999\n"},
		{name: "buffer overflow", stdout: fmt.Sprintf("%s0\n", strings.Repeat("1", launcherBackgroundBufferSize))},
	}

	for _, tc := range invalidPIDCases {
		t.Run(fmt.Sprintf("invalid pid %s", tc.name), func(t *testing.T) {
			executor, client, recorder, effective := criExecutorTestRunningVerified(t)
			recorder.setStreamHook(func(
				_ context.Context,
				_ criLifecycleTestOpenCall,
				stdout io.Writer,
				_ io.Writer,
			) StreamOutcome {
				_, _ = io.WriteString(stdout, tc.stdout)
				return StreamOutcome{Established: true}
			})
			result, err := executor.Execute(t.Context(), Request{
				Command:    "bg",
				Shell:      effective.Shell,
				Background: true,
			})
			require.Error(t, err)
			logPath := recorder.openCalls()[0].Argv[7]
			assert.Contains(t, err.Error(), "launcher completed without printing a valid positive integer PID on stdout")
			assert.Contains(t, err.Error(), "background launch outcome is unknown")
			assert.Contains(t, err.Error(), "may have started or may still be starting in the shared container and may still be running")
			assert.Contains(t, err.Error(), "not replayed")
			assert.Contains(t, err.Error(), fmt.Sprintf("inspect the shared container and the background log %q", logPath))
			assert.Empty(t, result.payload)
			assert.Len(t, recorder.openCalls(), 1)
			assert.Len(t, recorder.streamCalls(), 1)
			criExecutorTestNoWorkloadMutation(t, client)
		})
	}

	t.Run("typed nonzero launcher exit without marker reports unknown outcome", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		recorder.setStreamHook(func(
			_ context.Context,
			_ criLifecycleTestOpenCall,
			stdout io.Writer,
			stderr io.Writer,
		) StreamOutcome {
			_, _ = io.WriteString(stdout, "123\n")
			_, _ = io.WriteString(stderr, "launcher failed\n")
			return StreamOutcome{Established: true, Err: criLifecycleTestExitError{code: 125}}
		})
		result, err := executor.Execute(t.Context(), Request{
			Command:    "bg",
			Shell:      effective.Shell,
			Background: true,
		})
		require.Error(t, err)
		logPath := recorder.openCalls()[0].Argv[7]
		assert.Contains(t, err.Error(), "launcher exited with status 125 without a launcher marker")
		assert.Contains(t, err.Error(), logPath)
		assert.Contains(t, err.Error(), "may have started")
		assert.Contains(t, err.Error(), "not replayed")
		assert.Empty(t, result.payload)
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("directory marker is detected before PID and exit success", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		directory := "/missing/bg dir"
		recorder.setStreamHook(func(
			_ context.Context,
			open criLifecycleTestOpenCall,
			stdout io.Writer,
			stderr io.Writer,
		) StreamOutcome {
			_, _ = io.WriteString(stdout, "77\n")
			line := fmt.Sprintf("%s%s\n", launcherDirErrorPrefix, open.marker())
			_, _ = io.WriteString(stderr, line[:7])
			_, _ = io.WriteString(stderr, line[7:])
			return StreamOutcome{Established: true, Err: criLifecycleTestExitError{code: 0}}
		})
		result, err := executor.Execute(t.Context(), Request{
			Command:    "secret-bg-command",
			Shell:      effective.Shell,
			WorkingDir: directory,
			Background: true,
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "directory stage")
		assert.Contains(t, err.Error(), directory)
		assert.Contains(t, err.Error(), "background command was not started")
		assert.Contains(t, err.Error(), "not replayed")
		assert.NotContains(t, err.Error(), "secret-bg-command")
		assert.Empty(t, result.payload)
		assert.Len(t, recorder.openCalls(), 1)
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("log marker reports log stage and path before PID", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		recorder.setStreamHook(func(
			_ context.Context,
			open criLifecycleTestOpenCall,
			stdout io.Writer,
			stderr io.Writer,
		) StreamOutcome {
			_, _ = io.WriteString(stdout, "88\n")
			line := fmt.Sprintf("%s%s\n", launcherLogErrorPrefix, open.marker())
			_, _ = io.WriteString(stderr, line[:9])
			_, _ = io.WriteString(stderr, line[9:])
			return StreamOutcome{Established: true, Err: criLifecycleTestExitError{code: 0}}
		})
		result, err := executor.Execute(t.Context(), Request{
			Command:    "bg",
			Shell:      effective.Shell,
			Background: true,
		})
		require.Error(t, err)
		logPath := recorder.openCalls()[0].Argv[7]
		assert.Contains(t, err.Error(), "log stage")
		assert.Contains(t, err.Error(), "background launch failed")
		assert.Contains(t, err.Error(), logPath)
		assert.Contains(t, err.Error(), "background command was not started")
		assert.Contains(t, err.Error(), "not replayed")
		assert.Contains(t, err.Error(), "writable /tmp")
		assert.Contains(t, err.Error(), "read-only root filesystem")
		assert.Empty(t, result.payload)
		criExecutorTestNoWorkloadMutation(t, client)
	})
}

func TestCRIBackgroundControlAndCallerFailures(t *testing.T) {
	t.Run("synthetic control deadline reports 30 second unknown outcome", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		recorder.setStreamHook(func(
			context.Context,
			criLifecycleTestOpenCall,
			io.Writer,
			io.Writer,
		) StreamOutcome {
			return StreamOutcome{Established: true, Err: context.DeadlineExceeded}
		})
		result, err := executor.Execute(t.Context(), Request{
			Command:    "bg",
			Shell:      effective.Shell,
			Background: true,
		})
		require.Error(t, err)
		assert.ErrorIs(t, err, context.DeadlineExceeded)
		logPath := recorder.openCalls()[0].Argv[7]
		assert.Contains(t, err.Error(), "did not return a PID within 30 seconds")
		assert.Contains(t, err.Error(), "background control deadline")
		assert.Contains(t, err.Error(), logPath)
		assert.Contains(t, err.Error(), "may have started or may still be starting in the shared container and may still be running")
		assert.Contains(t, err.Error(), "not replayed")
		assert.Empty(t, result.payload)
		assert.Len(t, recorder.openCalls(), 1)
		assert.Len(t, recorder.streamCalls(), 1)
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("generic background stream failure hides raw error and reports log path", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		recorder.setStreamHook(func(
			context.Context,
			criLifecycleTestOpenCall,
			io.Writer,
			io.Writer,
		) StreamOutcome {
			return StreamOutcome{
				Established: true,
				Err: errors.New(
					"raw-output-sentinel http://127.0.0.1:9999/exec?token=url-sentinel env-value-sentinel",
				),
			}
		})
		result, err := executor.Execute(t.Context(), Request{
			Command:    "bg",
			Shell:      effective.Shell,
			Background: true,
		})
		require.Error(t, err)
		logPath := recorder.openCalls()[0].Argv[7]
		assert.Contains(t, err.Error(), "launcher stream failed before a PID was observed")
		assert.Contains(t, err.Error(), logPath)
		assert.Contains(t, err.Error(), "may have started")
		assert.Contains(t, err.Error(), "not replayed")
		assert.NotContains(t, err.Error(), "raw-output-sentinel")
		assert.NotContains(t, err.Error(), "url-sentinel")
		assert.NotContains(t, err.Error(), "env-value-sentinel")
		assert.Empty(t, result.payload)
		assert.Len(t, recorder.streamCalls(), 1)
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("pre-establishment stream error is still unknown outcome without retry", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		recorder.setStreamHook(func(
			context.Context,
			criLifecycleTestOpenCall,
			io.Writer,
			io.Writer,
		) StreamOutcome {
			return StreamOutcome{Established: false, Err: errors.New("connection reset by peer")}
		})
		result, err := executor.Execute(t.Context(), Request{
			Command:    "bg",
			Shell:      effective.Shell,
			Background: true,
		})
		require.Error(t, err)
		logPath := recorder.openCalls()[0].Argv[7]
		assert.Contains(t, err.Error(), logPath)
		assert.Contains(t, err.Error(), "background launch outcome is unknown")
		assert.Contains(t, err.Error(), "not replayed")
		assert.Empty(t, result.payload)
		assert.Len(t, recorder.openCalls(), 1)
		assert.Len(t, recorder.streamCalls(), 1)
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("caller cancellation during control reports canceled unknown outcome", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		streamStarted := make(chan struct{})
		recorder.setStreamHook(func(ctx context.Context, _ criLifecycleTestOpenCall, _, _ io.Writer) StreamOutcome {
			close(streamStarted)
			<-ctx.Done()
			return StreamOutcome{Established: true, Err: ctx.Err()}
		})
		callerCtx, cancel := context.WithCancel(t.Context())
		done := make(chan struct {
			result Result
			err    error
		}, 1)
		go func() {
			result, err := executor.Execute(callerCtx, Request{
				Command:    "bg",
				Shell:      effective.Shell,
				Background: true,
			})
			done <- struct {
				result Result
				err    error
			}{result: result, err: err}
		}()
		<-streamStarted
		cancel()
		output := criLifecycleTestWaitValue(t, done)
		require.Error(t, output.err)
		assert.ErrorIs(t, output.err, context.Canceled)
		logPath := recorder.openCalls()[0].Argv[7]
		assert.Contains(t, output.err.Error(), "caller canceled before the launcher returned a PID")
		assert.Contains(t, output.err.Error(), logPath)
		assert.Contains(t, output.err.Error(), "may have started or may still be starting in the shared container and may still be running")
		assert.Contains(t, output.err.Error(), "not replayed")
		assert.Empty(t, output.result.payload)
		assert.Len(t, recorder.streamCalls(), 1)
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("caller deadline during control reports deadline unknown outcome", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		recorder.setStreamHook(func(ctx context.Context, _ criLifecycleTestOpenCall, _, _ io.Writer) StreamOutcome {
			<-ctx.Done()
			return StreamOutcome{Established: true, Err: ctx.Err()}
		})
		callerCtx, cancel := context.WithTimeout(t.Context(), 75*time.Millisecond)
		defer cancel()
		result, err := executor.Execute(callerCtx, Request{
			Command:    "bg",
			Shell:      effective.Shell,
			Background: true,
		})
		require.Error(t, err)
		assert.ErrorIs(t, err, context.DeadlineExceeded)
		logPath := recorder.openCalls()[0].Argv[7]
		assert.Contains(t, err.Error(), "caller deadline expired before the launcher returned a PID")
		assert.Contains(t, err.Error(), logPath)
		assert.Contains(t, err.Error(), "may have started")
		assert.Contains(t, err.Error(), "not replayed")
		assert.Empty(t, result.payload)
		criExecutorTestNoWorkloadMutation(t, client)
	})
}

func TestCRIBackgroundOpenAndTokenFailures(t *testing.T) {
	t.Run("gRPC NotFound open error reports vanished container", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		recorder.setOpenHook(func(context.Context, string, []string) error {
			return status.Error(codes.NotFound, "container not found")
		})
		result, err := executor.Execute(t.Context(), Request{
			Command:    "bg",
			Shell:      effective.Shell,
			Background: true,
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "workload container vanished or is no longer available")
		assert.Contains(t, err.Error(), "background Exec negotiation")
		assert.Contains(t, err.Error(), "background command was not started and was not replayed")
		assert.Contains(t, err.Error(), "next authorized execute_command will rediscover")
		assert.Empty(t, result.payload)
		assert.Len(t, recorder.openCalls(), 1)
		assert.Empty(t, recorder.streamCalls())
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("generic open error reports unknown outcome without leaking detail", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		recorder.setOpenHook(func(context.Context, string, []string) error {
			return errors.New("open failed raw-output-sentinel http://127.0.0.1:1/exec?token=url-sentinel")
		})
		result, err := executor.Execute(t.Context(), Request{
			Command:    "bg",
			Shell:      effective.Shell,
			Background: true,
		})
		require.Error(t, err)
		logPath := recorder.openCalls()[0].Argv[7]
		assert.Contains(t, err.Error(), "the CRI exec session could not be opened before the launcher completed")
		assert.Contains(t, err.Error(), logPath)
		assert.Contains(t, err.Error(), "background launch outcome is unknown")
		assert.Contains(t, err.Error(), "not replayed")
		assert.NotContains(t, err.Error(), "raw-output-sentinel")
		assert.NotContains(t, err.Error(), "url-sentinel")
		assert.Empty(t, result.payload)
		assert.Len(t, recorder.openCalls(), 1)
		assert.Empty(t, recorder.streamCalls())
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("log path token failure executes nothing", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		entropyErr := errors.New("entropy unavailable")
		executor.random = criLifecycleTestFailingReader{err: entropyErr}
		result, err := executor.Execute(t.Context(), Request{
			Command:    "bg",
			Shell:      effective.Shell,
			Background: true,
		})
		require.Error(t, err)
		assert.ErrorIs(t, err, entropyErr)
		assert.Contains(t, err.Error(), "could not generate the per-call random log path token")
		assert.Contains(t, err.Error(), "background command was not started and was not replayed")
		assert.Empty(t, result.payload)
		assert.Empty(t, recorder.openCalls())
		assert.Empty(t, recorder.streamCalls())
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("marker token failure executes nothing", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		entropyErr := errors.New("entropy unavailable after log token")
		executor.random = &criExecutorTestSequencedReader{
			chunks: [][]byte{make([]byte, launcherTokenBytes)},
			err:    entropyErr,
		}
		result, err := executor.Execute(t.Context(), Request{
			Command:    "bg",
			Shell:      effective.Shell,
			Background: true,
		})
		require.Error(t, err)
		assert.ErrorIs(t, err, entropyErr)
		assert.Contains(t, err.Error(), "could not generate the per-call random launcher marker")
		assert.Contains(t, err.Error(), "background command was not started and was not replayed")
		assert.Empty(t, result.payload)
		assert.Empty(t, recorder.openCalls())
		assert.Empty(t, recorder.streamCalls())
		criExecutorTestNoWorkloadMutation(t, client)
	})
}

func TestCRIExecutorEnsureBeforeLaunchAndNoReplay(t *testing.T) {
	t.Run("foreground timeout starts after ensure discovery", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, nil)
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, "bot-123")
		now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
		executor.clock = func() time.Time { return now }
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		executor.verifiedContainerID = "container-1"

		hash := executor.model.ConfigHash()
		var discoveryCtxHadDeadline atomic.Bool
		client.listPodSandboxes = func(ctx context.Context, _ map[string]string) ([]*runtimeapi.PodSandbox, error) {
			if _, ok := ctx.Deadline(); ok {
				discoveryCtxHadDeadline.Store(true)
			}
			time.Sleep(80 * time.Millisecond)
			return []*runtimeapi.PodSandbox{criLifecycleTestSandbox("sandbox-1", "bot-123")}, nil
		}
		client.podSandboxStatus = func(context.Context, string) (*runtimeapi.PodSandboxStatus, error) {
			return &runtimeapi.PodSandboxStatus{Id: "sandbox-1", State: runtimeapi.PodSandboxState_SANDBOX_READY}, nil
		}
		client.listContainers = func(context.Context, string) ([]*runtimeapi.Container, error) {
			return []*runtimeapi.Container{criLifecycleTestExpectedContainer("container-1", "bot-123")}, nil
		}
		client.containerStatus = func(context.Context, string) (*runtimeapi.ContainerStatus, error) {
			return criLifecycleTestContainerStatus(
				"container-1",
				hash,
				runtimeapi.ContainerState_CONTAINER_RUNNING,
				now.Add(-time.Minute),
			), nil
		}
		recorder.setStreamHook(func(
			ctx context.Context,
			_ criLifecycleTestOpenCall,
			_, _ io.Writer,
		) StreamOutcome {
			assert.NoError(t, ctx.Err())
			deadline, ok := ctx.Deadline()
			require.True(t, ok)
			remaining := time.Until(deadline)
			assert.Greater(t, remaining, 20*time.Millisecond)
			assert.LessOrEqual(t, remaining, 60*time.Millisecond)
			return StreamOutcome{Established: true}
		})

		started := time.Now()
		result, err := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "after-slow-ensure", 60*time.Millisecond))
		require.NoError(t, err)
		assert.GreaterOrEqual(t, time.Since(started), 80*time.Millisecond)
		assert.Equal(t, resultStatusCompleted, criExecutorTestDecodeResult(t, result).Status)
		assert.False(t, discoveryCtxHadDeadline.Load())
		assert.Equal(t, 1, client.callCount("ListPodSandboxes"))
		assert.Len(t, recorder.openCalls(), 1)
		assert.Len(t, recorder.streamCalls(), 1)
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("launch failure is not retried and next call streams only new command", func(t *testing.T) {
		executor, client, recorder, effective := criExecutorTestRunningVerified(t)
		failOpen := true
		var commands []string
		recorder.setOpenHook(func(_ context.Context, _ string, argv []string) error {
			commands = append(commands, argv[6])
			if failOpen {
				return errors.New("exec negotiation failed")
			}
			return nil
		})
		recorder.setStreamHook(func(
			_ context.Context,
			open criLifecycleTestOpenCall,
			stdout io.Writer,
			_ io.Writer,
		) StreamOutcome {
			_, _ = io.WriteString(stdout, fmt.Sprintf("done:%s", open.command()))
			return StreamOutcome{Established: true}
		})

		result, err := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "first-failed", effective.Timeout))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "CRI launch stage failed while opening the exec command stream")
		assert.Contains(t, err.Error(), "command was not confirmed started and was not replayed")
		assert.Empty(t, result.payload)
		assert.Equal(t, []string{"first-failed"}, commands)
		assert.Len(t, recorder.openCalls(), 1)
		assert.Empty(t, recorder.streamCalls())
		assert.Equal(t, 1, client.callCount("ListPodSandboxes"))
		criExecutorTestNoWorkloadMutation(t, client)

		failOpen = false
		result, err = executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "second-command", effective.Timeout))
		require.NoError(t, err)
		payload := criExecutorTestDecodeResult(t, result)
		assert.Equal(t, resultStatusCompleted, payload.Status)
		assert.Equal(t, "done:second-command", payload.Stdout)
		assert.Equal(t, []string{"first-failed", "second-command"}, commands)
		assert.Len(t, recorder.openCalls(), 2)
		assert.Len(t, recorder.streamCalls(), 1)
		assert.Equal(t, 2, client.callCount("ListPodSandboxes"))
		criExecutorTestNoWorkloadMutation(t, client)
	})

	t.Run("ensure failure precedes token generation and launch", func(t *testing.T) {
		effective := criLifecycleTestEffective(t, nil)
		client := &criLifecycleTestClient{}
		executor := criLifecycleTestNewExecutor(t, effective, client, "bot-123")
		recorder := newCRILifecycleTestStreamRecorder()
		recorder.install(executor)
		discoveryErr := errors.New("discovery unavailable")
		client.listPodSandboxes = func(context.Context, map[string]string) ([]*runtimeapi.PodSandbox, error) {
			return nil, discoveryErr
		}
		executor.random = criLifecycleTestFailingReader{err: errors.New("entropy unavailable")}
		result, err := executor.Execute(t.Context(), criExecutorTestForegroundRequest(effective, "x", time.Second))
		require.Error(t, err)
		assert.ErrorIs(t, err, discoveryErr)
		assert.NotContains(t, err.Error(), "random")
		assert.Empty(t, result.payload)
		assert.Empty(t, recorder.openCalls())
		assert.Equal(t, 1, client.callCount("ListPodSandboxes"))
		criExecutorTestNoWorkloadMutation(t, client)

		result, err = executor.Execute(t.Context(), Request{
			Command:    "x",
			Shell:      effective.Shell,
			Background: true,
		})
		require.Error(t, err)
		assert.ErrorIs(t, err, discoveryErr)
		assert.NotContains(t, err.Error(), "random")
		assert.Empty(t, result.payload)
		assert.Empty(t, recorder.openCalls())
		assert.Equal(t, 2, client.callCount("ListPodSandboxes"))
	})
}

func TestCRIExecutorTransportDeadlineWhileExecutionActive(t *testing.T) {
	executor, client, recorder, effective := criExecutorTestRunningVerified(t)
	recorder.setStreamHook(func(
		ctx context.Context,
		_ criLifecycleTestOpenCall,
		_, _ io.Writer,
	) StreamOutcome {
		assert.NoError(t, ctx.Err())
		deadline, ok := ctx.Deadline()
		require.True(t, ok)
		assert.Greater(t, time.Until(deadline), time.Second)
		return StreamOutcome{Established: true, Err: context.DeadlineExceeded}
	})

	result, err := executor.Execute(
		t.Context(),
		criExecutorTestForegroundRequest(effective, "transport-deadline", 2*time.Second),
	)
	require.Error(t, err)
	assert.ErrorIs(t, err, context.DeadlineExceeded)
	assert.Empty(t, result.payload)
	assert.Contains(t, err.Error(), "CRI stream stage failed after the command stream was established")
	assert.Contains(t, err.Error(), "the command stream timed out before completion")
	assert.Contains(t, err.Error(), "may have run or may still be running in the shared container")
	assert.Contains(t, err.Error(), "outcome is unknown")
	assert.Contains(t, err.Error(), "not replayed")
	assert.NotContains(t, err.Error(), "exceeded its foreground timeout")
	assert.Len(t, recorder.openCalls(), 1)
	assert.Len(t, recorder.streamCalls(), 1)
	criExecutorTestNoWorkloadMutation(t, client)
}

func TestCRIExecutorDefaultOpenerClientExecURLPolicy(t *testing.T) {
	effective := criLifecycleTestEffective(t, nil)
	client := &criLifecycleTestClient{}
	executor := criLifecycleTestNewExecutor(t, effective, client, "bot-123")
	now := time.Date(2026, 12, 27, 12, 0, 0, 0, time.UTC)
	executor.clock = func() time.Time { return now }
	criLifecycleTestWireRunning(client, executor, "bot-123", now.Add(-time.Minute))
	executor.verifiedContainerID = "container-1"

	execCalls := 0
	var gotContainerID string
	var gotArgv []string
	client.exec = func(_ context.Context, containerID string, argv []string) (string, error) {
		execCalls++
		gotContainerID = containerID
		gotArgv = append([]string(nil), argv...)
		return "http://192.0.2.10:43210/exec/session?token=nonloopback-token-sentinel", nil
	}

	result, err := executor.Execute(
		t.Context(),
		criExecutorTestForegroundRequest(effective, "echo hi", 2*time.Second),
	)
	require.Error(t, err)
	assert.Empty(t, result.payload)
	assert.Equal(t, 1, execCalls)
	assert.Equal(t, 1, client.callCount("Exec"))
	assert.Equal(t, "container-1", gotContainerID)
	require.Len(t, gotArgv, 8)
	assert.Equal(t, effective.Shell, gotArgv[0])
	assert.Equal(t, "-c", gotArgv[1])
	assert.Equal(t, foregroundLauncherScript, gotArgv[2])
	assert.Equal(t, launcherProcessName, gotArgv[3])
	assert.Equal(t, "", gotArgv[4])
	assert.Equal(t, effective.Shell, gotArgv[5])
	assert.Equal(t, "echo hi", gotArgv[6])
	assert.Regexp(t, "^[0-9a-f]{32}$", gotArgv[7])

	execCallLogs := client.callsByName("Exec")
	require.Len(t, execCallLogs, 1)
	assert.Equal(t, "container-1", execCallLogs[0].ContainerID)
	assert.Equal(t, gotArgv, execCallLogs[0].Argv)

	assert.Contains(t, err.Error(), "CRI launch stage failed while opening the exec command stream")
	assert.Contains(t, err.Error(), "CRI exec session URL rejected before dialing")
	assert.Contains(t, err.Error(), "loopback")
	assert.Contains(t, err.Error(), "--streaming-bind-addr=127.0.0.1")
	assert.Contains(t, err.Error(), "not confirmed started and was not replayed")
	assert.Contains(t, err.Error(), "retry")
	assert.NotContains(t, err.Error(), "nonloopback-token-sentinel")
	assert.NotContains(t, err.Error(), "192.0.2.10")
	assert.NotContains(t, err.Error(), "echo hi")
	criExecutorTestNoWorkloadMutation(t, client)
}

func TestCRIExecutorExecNegotiationEstablishmentDeadline(t *testing.T) {
	t.Run("foreground exec negotiation timeout is a launch-stage error without replay", func(t *testing.T) {
		synctest.Test(t, func(t *testing.T) {
			executor, client, recorder, effective := criExecutorTestRunningVerified(t)
			executor.openSession = openExecSession
			client.exec = func(ctx context.Context, _ string, _ []string) (string, error) {
				<-ctx.Done()
				return "", ctx.Err()
			}

			result, err := executor.Execute(
				context.Background(),
				criExecutorTestForegroundRequest(effective, "slow-open", 60*time.Second),
			)
			require.Error(t, err)
			assert.ErrorIs(t, err, context.DeadlineExceeded)
			assert.Contains(t, err.Error(), "Exec negotiation exceeded the 15-second establishment deadline")
			assert.Contains(t, err.Error(), "before the command stream was established")
			assert.Contains(t, err.Error(), "not confirmed started")
			assert.Contains(t, err.Error(), "not replayed")
			assert.Empty(t, result.payload)
			assert.Empty(t, recorder.streamCalls())
			assert.Equal(t, 1, client.callCount("Exec"))
			criExecutorTestNoWorkloadMutation(t, client)
		})
	})
}
