package shell

import (
	"context"
	"errors"
	"fmt"
	"net"
	"time"

	"google.golang.org/grpc/codes"
	"google.golang.org/grpc/status"
)

func (e *criExecutor) Execute(ctx context.Context, req Request) (Result, error) {
	containerID, _, err := e.ensure(ctx)
	if err != nil {
		return Result{}, err
	}
	if req.Background {
		return e.executeBackground(ctx, req, containerID)
	}
	return e.executeForeground(ctx, req, containerID)
}

func (e *criExecutor) executeForeground(ctx context.Context, req Request, containerID string) (Result, error) {
	marker, err := newLauncherToken(e.randomSource())
	if err != nil {
		return Result{}, e.foregroundTokenError(err)
	}
	argv := newForegroundLauncherArgv(e.effective.Shell, req.WorkingDir, req.Command, marker)

	scanner := newLauncherMarkerScanner(marker)
	capture := NewOutputCapture(e.effective.MaxOutputBytes)
	stdoutWriter := capture.Stdout()
	stderrWriter := &launcherScanWriter{dst: capture.Stderr(), scanner: scanner}

	timeout := req.Timeout
	if timeout <= 0 {
		timeout = e.effective.Timeout
	}

	execCtx, cancel := context.WithTimeout(ctx, timeout)
	defer cancel()
	startedAt := time.Now()
	session, openErr := e.openSessionFunc()(execCtx, e.client, containerID, argv)
	if openErr != nil {
		return Result{}, e.foregroundOpenError(ctx, execCtx, req, openErr, timeout)
	}

	outcome := e.streamSessionFunc()(execCtx, session, stdoutWriter, stderrWriter)
	scanner.Finish()
	duration := time.Since(startedAt)

	if stage := scanner.Stage(); stage != launcherMarkerNone {
		return Result{}, newLauncherMarkerError(stage, false, req.WorkingDir, "", e.effective.Name)
	}
	return e.classifyForegroundOutcome(ctx, execCtx, capture, outcome, duration, timeout)
}

func (e *criExecutor) foregroundTokenError(cause error) error {
	return criErrorWithCause(
		"CRI launch stage failed before opening the exec command stream: could not generate the per-call random launcher marker; the command was not started and was not replayed; retry when the system random source is available",
		cause,
	)
}

func (e *criExecutor) foregroundOpenError(
	ctx, execCtx context.Context,
	req Request,
	openErr error,
	timeout time.Duration,
) error {
	if criErrorIndicatesContainerAbsent(openErr) {
		return criErrorWithCause(
			"CRI launch stage failed because the workload container vanished or is no longer available: the CRI runtime reported the container as not found during Exec negotiation, so the command was not started and was not replayed; the next authorized execute_command will rediscover the runtime state and recover the workload, then retry",
			openErr,
		)
	}
	if parentErr := ctx.Err(); parentErr != nil {
		if errors.Is(parentErr, context.DeadlineExceeded) {
			return criErrorWithCause(
				"CRI launch stage failed before the command stream was established: the caller deadline expired during Exec negotiation; the command was not confirmed started and was not replayed; retry with a longer caller deadline or when the caller context is active",
				parentErr,
			)
		}
		return criErrorWithCause(
			"CRI launch stage failed before the command stream was established: the caller canceled during Exec negotiation; the command was not confirmed started and was not replayed; retry when cancellation is no longer requested",
			parentErr,
		)
	}
	if errors.Is(execCtx.Err(), context.DeadlineExceeded) {
		message := fmt.Sprintf(
			"CRI launch stage failed before the command stream was established: the effective foreground timeout (%s) expired during Exec negotiation; the command was not confirmed started and was not replayed; increase the timeout or use background: true for longer-running work, then retry",
			timeout,
		)
		return criErrorWithCause(message, execCtx.Err())
	}
	if errors.Is(openErr, errCRIExecNegotiationEstablishTimeout) {
		return criErrorWithCause(
			"CRI launch stage failed before the command stream was established: Exec negotiation exceeded the 15-second establishment deadline before a switched-protocol upgrade was observed; the command was not confirmed started and was not replayed; verify the workload container is running, the CRI runtime is responsive through shell.cri.runtimeEndpoint, and the loopback streaming listener is bound (for cri-dockerd use --streaming-bind-addr=127.0.0.1) and reachable from the bot, then retry",
			openErr,
		)
	}
	if errors.Is(openErr, context.DeadlineExceeded) {
		message := fmt.Sprintf(
			"CRI launch stage failed before the command stream was established: stream negotiation timed out before a switched-protocol upgrade was observed within the effective foreground timeout (%s) or the 15-second establishment limit; the command was not confirmed started and was not replayed; ensure the loopback streaming listener is bound (for cri-dockerd use --streaming-bind-addr=127.0.0.1) and reachable from the bot, then retry",
			timeout,
		)
		return criErrorWithCause(message, openErr)
	}
	if errors.Is(openErr, context.Canceled) {
		return criErrorWithCause(
			"CRI launch stage failed before the command stream was established: Exec negotiation was canceled before a switched-protocol upgrade was observed; the command was not confirmed started and was not replayed; retry when cancellation is no longer requested",
			openErr,
		)
	}
	return e.wrapError(
		"CRI launch stage failed while opening the exec command stream",
		"the command was not confirmed started and was not replayed; verify the workload container is running, the CRI runtime is reachable through shell.cri.runtimeEndpoint, and the streaming listener is bound to loopback (for cri-dockerd use --streaming-bind-addr=127.0.0.1) and reachable from the bot, then retry",
		openErr,
		req.Command,
	)
}

func (e *criExecutor) classifyForegroundOutcome(
	ctx, execCtx context.Context,
	capture *OutputCapture,
	outcome StreamOutcome,
	duration time.Duration,
	timeout time.Duration,
) (Result, error) {
	if outcome.Err == nil {
		stdout, stderr, truncated := capture.Finalize()
		return CompletedResult(0, stdout, stderr, duration, truncated, ""), nil
	}
	if exitCode, typed := ClassifyStreamError(outcome.Err); typed {
		stdout, stderr, truncated := capture.Finalize()
		return CompletedResult(exitCode, stdout, stderr, duration, truncated, ""), nil
	}
	commandStarted := outcome.CommandStarted()
	if criIsUnsupportedStreamProtocolError(outcome.Err) && !commandStarted {
		return Result{}, newCRIUnsupportedStreamProtocolError()
	}
	if !commandStarted {
		return Result{}, e.foregroundPreEstablishmentError(ctx, execCtx, outcome, timeout)
	}
	if parentErr := ctx.Err(); parentErr != nil {
		return Result{}, e.foregroundCancellationError(parentErr)
	}
	now := time.Now()
	if parentDeadline, ok := ctx.Deadline(); ok && !now.Before(parentDeadline) {
		return Result{}, e.foregroundCancellationError(context.DeadlineExceeded)
	}
	deadlineExpired := errors.Is(execCtx.Err(), context.DeadlineExceeded)
	if !deadlineExpired {
		if deadline, ok := execCtx.Deadline(); ok && !now.Before(deadline) {
			deadlineExpired = true
		}
	}
	contextFailure := errors.Is(outcome.Err, context.DeadlineExceeded) || errors.Is(outcome.Err, context.Canceled)
	if deadlineExpired && contextFailure {
		stdout, stderr, truncated := capture.Finalize()
		message := fmt.Sprintf(
			"CRI command exceeded its foreground timeout (%s); the bot stopped waiting and canceled the stream, and the command may still be running in the shared container; the command was not confirmed stopped and was not replayed",
			timeout,
		)
		return TimeoutResult(stdout, stderr, duration, truncated, message), nil
	}
	return Result{}, e.foregroundUnknownOutcomeError(outcome)
}

func (e *criExecutor) foregroundPreEstablishmentError(
	ctx, execCtx context.Context,
	outcome StreamOutcome,
	timeout time.Duration,
) error {
	if parentErr := ctx.Err(); parentErr != nil {
		if errors.Is(parentErr, context.DeadlineExceeded) {
			return criErrorWithCause(
				"CRI launch stage failed before the command stream was established: the caller deadline expired before a switched-protocol upgrade was observed; the command was not confirmed started and was not replayed; retry with a longer caller deadline or when the caller context is active",
				parentErr,
			)
		}
		return criErrorWithCause(
			"CRI launch stage failed before the command stream was established: the caller canceled before a switched-protocol upgrade was observed; the command was not confirmed started and was not replayed; retry when cancellation is no longer requested",
			parentErr,
		)
	}
	if errors.Is(execCtx.Err(), context.DeadlineExceeded) {
		message := fmt.Sprintf(
			"CRI launch stage failed before the command stream was established: the effective foreground timeout (%s) expired before a switched-protocol upgrade was observed; the command was not confirmed started and was not replayed; increase the timeout or use background: true for longer-running work, then retry",
			timeout,
		)
		return criErrorWithCause(message, execCtx.Err())
	}
	if errors.Is(outcome.Err, context.DeadlineExceeded) {
		return criErrorWithCause(
			"CRI launch stage failed before the command stream was established: stream establishment timed out before a switched-protocol upgrade was observed; the command was not confirmed started and was not replayed; ensure the CRI adapter streaming listener is bound to loopback (for cri-dockerd use --streaming-bind-addr=127.0.0.1) and reachable from the bot, then retry",
			outcome.Err,
		)
	}
	reason := e.criTransportFailureDescription(outcome.Err)
	message := fmt.Sprintf(
		"CRI launch stage failed before the command stream was established: %s before a switched-protocol upgrade was observed; the command was not confirmed started and was not replayed; ensure the CRI adapter streaming listener is bound to loopback (for cri-dockerd use --streaming-bind-addr=127.0.0.1) and reachable from the bot, then retry",
		reason,
	)
	return criErrorWithCause(message, outcome.Err)
}

func (e *criExecutor) foregroundCancellationError(parentErr error) error {
	if errors.Is(parentErr, context.DeadlineExceeded) {
		return criErrorWithCause(
			"CRI stream stage failed after the command stream was established: the caller deadline expired, so the stream was canceled; the command may still be running in the shared container, its outcome is unknown, and the command was not replayed; inspect the shared workload before deciding whether to retry because retrying may run the command again",
			parentErr,
		)
	}
	return criErrorWithCause(
		"CRI stream stage failed after the command stream was established: the caller canceled the operation, so the stream was canceled; the command may still be running in the shared container, its outcome is unknown, and the command was not replayed; inspect the shared workload before deciding whether to retry because retrying may run the command again",
		parentErr,
	)
}

func (e *criExecutor) foregroundUnknownOutcomeError(outcome StreamOutcome) error {
	reason := e.criTransportFailureDescription(outcome.Err)
	message := fmt.Sprintf(
		"CRI stream stage failed after the command stream was established: %s; the command may have run or may still be running in the shared container and the outcome is unknown; the command was not replayed; inspect the shared workload before deciding whether to retry because retrying may run the command again",
		reason,
	)
	return criErrorWithCause(message, outcome.Err)
}

func (e *criExecutor) criTransportFailureDescription(err error) string {
	reason := criTransportReasonFor(err)
	switch reason {
	case criTransportReasonConnectionRefused:
		return "connection to the loopback streaming listener was refused"
	case criTransportReasonRedirectRejected:
		return "the streaming listener redirected the upgrade request, and redirects are rejected and not followed"
	case criTransportReasonUpgradeRejected:
		return "the streaming listener rejected the upgrade request"
	case criTransportReasonFallbackFailed:
		return "the streaming listener rejected the SPDY upgrade and the WebSocket fallback also failed"
	case criTransportReasonTimeout:
		return "the command stream timed out before completion"
	case criTransportReasonConnectionReset:
		return "the command stream connection was reset"
	case criTransportReasonEOF:
		return "the command stream ended unexpectedly (EOF)"
	case criTransportReasonProtocolOrDecode:
		return "the command stream reported a protocol or decode failure"
	case criTransportReasonUnsupportedProtocol:
		return criUnsupportedProtocolReason
	case criTransportReasonExecutableNotFound:
		return fmt.Sprintf("the configured shell executable could not be launched: executable file not found in the image; check the configured shell and shell.environments.%s.cri.image", e.effective.Name)
	default:
		if err != nil && errors.Is(err, context.Canceled) {
			return "the command stream was canceled before completion"
		}
		if err != nil {
			if netErr, matched := errors.AsType[net.Error](err); matched && netErr.Timeout() {
				return "the command stream timed out before completion"
			}
		}
		return "the command stream failed with a transport error"
	}
}

func (e *criExecutor) executeBackground(ctx context.Context, req Request, containerID string) (Result, error) {
	logToken, err := newLauncherToken(e.randomSource())
	if err != nil {
		return Result{}, e.backgroundTokenError(err, "log path token")
	}
	logPath := launcherLogPathForToken(logToken)

	marker, err := newLauncherToken(e.randomSource())
	if err != nil {
		return Result{}, e.backgroundTokenError(err, "launcher marker")
	}
	argv := newBackgroundLauncherArgv(e.effective.Shell, req.WorkingDir, req.Command, logPath, marker)

	control := newCRIBackgroundControlOutput(marker)
	controlCtx, cancel := context.WithTimeout(ctx, criBackgroundControlTimeout)
	defer cancel()

	session, openErr := e.openSessionFunc()(controlCtx, e.client, containerID, argv)
	if openErr != nil {
		return Result{}, e.backgroundOpenError(ctx, controlCtx, openErr, logPath)
	}

	outcome := e.streamSessionFunc()(controlCtx, session, control.stdoutWriter(), control.stderrWriter())
	control.finish()

	if stage := control.stage(); stage != launcherMarkerNone {
		return Result{}, newLauncherMarkerError(stage, true, req.WorkingDir, logPath, e.effective.Name)
	}

	if exitCode, completed := ClassifyStreamError(outcome.Err); completed {
		if exitCode == 0 {
			if pid, found := control.pid(); found {
				return StartedResult(pid, logPath), nil
			}
			return Result{}, e.backgroundUnknownError(
				ctx,
				controlCtx,
				outcome.Err,
				logPath,
				"the launcher completed without printing a valid positive integer PID on stdout",
			)
		}
		return Result{}, e.backgroundUnknownError(
			ctx,
			controlCtx,
			outcome.Err,
			logPath,
			fmt.Sprintf("the launcher exited with status %d without a launcher marker", exitCode),
		)
	}

	return Result{}, e.backgroundUnknownError(ctx, controlCtx, outcome.Err, logPath, "")
}

func (e *criExecutor) backgroundTokenError(cause error, what string) error {
	message := fmt.Sprintf(
		"CRI launch stage failed before opening the background exec stream: could not generate the per-call random %s; the background command was not started and was not replayed; retry when the system random source is available",
		what,
	)
	return criErrorWithCause(message, cause)
}

func (e *criExecutor) backgroundOpenError(
	ctx, controlCtx context.Context,
	openErr error,
	logPath string,
) error {
	if criErrorIndicatesContainerAbsent(openErr) {
		return criErrorWithCause(
			"CRI launch stage failed because the workload container vanished or is no longer available: the CRI runtime reported the container as not found during background Exec negotiation, so the background command was not started and was not replayed; the next authorized execute_command will rediscover the runtime state and recover the workload, then retry",
			openErr,
		)
	}
	if ctx.Err() == nil && errors.Is(openErr, errCRIExecNegotiationEstablishTimeout) {
		return criErrorWithCause(
			"CRI launch stage failed before the background command stream was established: Exec negotiation exceeded the 15-second establishment deadline; the background command was not confirmed started and was not replayed; verify the workload container is running, the CRI runtime is responsive through shell.cri.runtimeEndpoint, and the loopback streaming listener is bound (for cri-dockerd use --streaming-bind-addr=127.0.0.1) and reachable from the bot, then retry",
			openErr,
		)
	}
	return e.backgroundUnknownError(
		ctx,
		controlCtx,
		openErr,
		logPath,
		"the CRI exec session could not be opened before the launcher completed",
	)
}

func (e *criExecutor) backgroundUnknownError(
	parentCtx, controlCtx context.Context,
	cause error,
	logPath, detail string,
) error {
	if parentErr := parentCtx.Err(); parentErr != nil {
		if errors.Is(parentErr, context.DeadlineExceeded) {
			message := fmt.Sprintf(
				"CRI launch stage failed: the background launch outcome is unknown because the caller deadline expired before the launcher returned a PID; the background command may have started or may still be starting in the shared container and may still be running; the command was not replayed; inspect the shared container and the background log %q before deciding whether to retry because retrying may run the command again",
				logPath,
			)
			return criErrorWithCause(message, parentErr)
		}
		message := fmt.Sprintf(
			"CRI launch stage failed: the background launch outcome is unknown because the caller canceled before the launcher returned a PID; the background command may have started or may still be starting in the shared container and may still be running; the command was not replayed; inspect the shared container and the background log %q before deciding whether to retry because retrying may run the command again",
			logPath,
		)
		return criErrorWithCause(message, parentErr)
	}
	if errors.Is(controlCtx.Err(), context.DeadlineExceeded) || errors.Is(cause, context.DeadlineExceeded) {
		seconds := int(criBackgroundControlTimeout / time.Second)
		message := fmt.Sprintf(
			"CRI launch stage failed: the background launch outcome is unknown because the launcher did not return a PID within %d seconds (the background control deadline); the background command may have started or may still be starting in the shared container and may still be running; the command was not replayed; inspect the shared container and the background log %q before deciding whether to retry because retrying may run the command again",
			seconds,
			logPath,
		)
		causeError := cause
		if causeError == nil {
			causeError = controlCtx.Err()
		}
		return criErrorWithCause(message, causeError)
	}
	if detail == "" {
		detail = "the launcher stream failed before a PID was observed"
	}
	message := fmt.Sprintf(
		"CRI launch stage failed: the background launch outcome is unknown because %s; the background command may have started or may still be starting in the shared container and may still be running; the command was not replayed; inspect the shared container and the background log %q before deciding whether to retry because retrying may run the command again",
		detail,
		logPath,
	)
	return criErrorWithCause(message, cause)
}

func criIsGRPCNotFound(err error) bool {
	return status.Code(err) == codes.NotFound
}

func criIsGRPCUnavailable(err error) bool {
	return status.Code(err) == codes.Unavailable
}
