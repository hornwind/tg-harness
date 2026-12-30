package shell

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"os/exec"
	"path/filepath"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
)

const (
	hostWaitDelay    = time.Second
	hostCopyBufSize  = 32 * 1024
	hostLogPattern   = "tg-harness-shell-*.log"
	hostDirExecuteOK = 1 // X_OK on Unix
)

type hostExecutor struct {
	effective config.ShellEffective
}

func newHostExecutor(effective config.ShellEffective) *hostExecutor {
	return &hostExecutor{effective: effective}
}

// Execute runs one validated foreground or background host request.
func (e *hostExecutor) Execute(ctx context.Context, req Request) (Result, error) {
	if err := ctx.Err(); err != nil {
		return Result{}, hostCancellationError(err, false)
	}

	workDir, err := e.resolveHostDirectory(req.WorkingDir)
	if err != nil {
		return Result{}, err
	}
	if err := validateHostDirectory(workDir, e.effective.Name); err != nil {
		return Result{}, err
	}

	shellPath, err := exec.LookPath(req.Shell)
	if err != nil {
		return Result{}, fmt.Errorf(
			"host shell %q configured by shell.shell could not be found on the bot process PATH for execution in directory %q: %w; install the missing shell or fix PATH, or change shell.shell to an installed shell such as \"sh\" or \"bash\", then retry",
			req.Shell,
			workDir,
			err,
		)
	}

	env := e.buildHostEnvironment()
	if req.Background {
		return e.executeBackground(ctx, req, shellPath, workDir, env)
	}
	return e.executeForeground(ctx, req, shellPath, workDir, env)
}

func (e *hostExecutor) resolveHostDirectory(override string) (string, error) {
	if override != "" && filepath.IsAbs(override) {
		return filepath.Clean(override), nil
	}

	configured := e.effective.Host.WorkingDir
	var base string
	if configured != "" && filepath.IsAbs(configured) {
		base = filepath.Clean(configured)
	} else {
		cwd, err := os.Getwd()
		if err != nil {
			return "", fmt.Errorf(
				"could not determine the bot process working directory for host shell execution: %w; ensure the bot process current working directory exists and is accessible, then retry",
				err,
			)
		}
		if configured == "" {
			base = cwd
		} else {
			base = filepath.Join(cwd, configured)
		}
	}

	if override == "" {
		return base, nil
	}
	return filepath.Join(base, override), nil
}

func validateHostDirectory(dir, environment string) error {
	info, err := os.Stat(dir)
	if err != nil {
		return fmt.Errorf(
			"host working directory %q is not accessible: %w; create the directory, correct shell.environments.%s.host.workingDir or the execute_command directory argument, or fix permissions, then retry",
			dir,
			err,
			environment,
		)
	}
	if !info.IsDir() {
		return fmt.Errorf(
			"host working directory %q is not a directory; correct shell.environments.%s.host.workingDir or the execute_command directory argument to point to an existing directory and retry",
			dir,
			environment,
		)
	}
	if err := syscall.Access(dir, hostDirExecuteOK); err != nil {
		return fmt.Errorf(
			"host working directory %q is not accessible to the bot process: %w; fix the directory permissions or choose an accessible directory and retry",
			dir,
			err,
		)
	}
	return nil
}

func (e *hostExecutor) buildHostEnvironment() []string {
	inherited := e.effective.Host.InheritEnv
	staticEntries := e.effective.Host.Env
	env := make([]string, 0, len(inherited)+len(staticEntries))
	indexByName := make(map[string]int, len(inherited)+len(staticEntries))

	set := func(name, value string) {
		entry := fmt.Sprintf("%s=%s", name, value)
		if index, exists := indexByName[name]; exists {
			env[index] = entry
			return
		}
		indexByName[name] = len(env)
		env = append(env, entry)
	}

	for _, name := range inherited {
		if value, present := os.LookupEnv(name); present {
			set(name, value)
		}
	}
	for _, static := range staticEntries {
		set(static.Name, static.Value)
	}
	return env
}

func (e *hostExecutor) executeForeground(ctx context.Context, req Request, shellPath, workDir string, env []string) (Result, error) {
	if err := ctx.Err(); err != nil {
		return Result{}, hostCancellationError(err, false)
	}

	capture := NewOutputCapture(e.effective.MaxOutputBytes)
	stdoutWriter := &hostCaptureWriter{dst: capture.Stdout()}
	stderrWriter := &hostCaptureWriter{dst: capture.Stderr()}

	cmd := exec.Command(shellPath, "-c", "--", req.Command)
	cmd.Dir = workDir
	cmd.Env = env
	cmd.Stdin = nil
	cmd.Stdout = stdoutWriter
	cmd.Stderr = stderrWriter
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}
	cmd.WaitDelay = hostWaitDelay

	startedAt := time.Now()
	if err := cmd.Start(); err != nil {
		_, _, _ = capture.Finalize()
		return Result{}, fmt.Errorf(
			"could not start host command with shell %q in directory %q: %w; verify the shell executable, working directory, and permissions, then retry",
			req.Shell,
			workDir,
			err,
		)
	}

	wait := startForegroundWait(ctx, cmd)
	return e.awaitForeground(ctx, cmd, wait, capture, stdoutWriter, stderrWriter, startedAt, req.Timeout)
}

// foregroundWait records the command completion together with whether the
// caller context was already canceled when cmd.Wait returned, so a later
// cancellation cannot retroactively turn a completed command into a failure.
type foregroundWait struct {
	done        chan struct{}
	err         error
	completedAt time.Time
	ctxErr      error
}

func startForegroundWait(ctx context.Context, cmd *exec.Cmd) *foregroundWait {
	wait := &foregroundWait{done: make(chan struct{})}
	go func() {
		wait.err = cmd.Wait()
		wait.completedAt = time.Now()
		wait.ctxErr = ctx.Err()
		close(wait.done)
	}()
	return wait
}

func (w *foregroundWait) completed() bool {
	select {
	case <-w.done:
		return true
	default:
		return false
	}
}

func (e *hostExecutor) awaitForeground(
	ctx context.Context,
	cmd *exec.Cmd,
	wait *foregroundWait,
	capture *OutputCapture,
	stdoutWriter, stderrWriter *hostCaptureWriter,
	startedAt time.Time,
	timeout time.Duration,
) (Result, error) {
	hasDeadline := timeout > 0
	var deadline time.Time
	var timeoutC <-chan time.Time
	if hasDeadline {
		deadline = startedAt.Add(timeout)
		timer := time.NewTimer(max(time.Until(deadline), time.Duration(0)))
		defer timer.Stop()
		timeoutC = timer.C
	}

	finishCompletedWait := func() (Result, error) {
		switch resolveForegroundOutcome(wait.ctxErr, true, hasDeadline, wait.completedAt, deadline) {
		case foregroundCanceled:
			return e.cancelForeground(cmd, wait.done, capture, wait.ctxErr)
		case foregroundTimedOut:
			return e.timeoutForeground(cmd, wait.done, capture, startedAt, timeout)
		default:
			return e.completeForeground(capture, stdoutWriter, stderrWriter, wait.err, startedAt)
		}
	}

	select {
	case <-wait.done:
		return finishCompletedWait()
	case <-ctx.Done():
		if wait.completed() {
			return finishCompletedWait()
		}
		return e.cancelForeground(cmd, wait.done, capture, ctx.Err())
	case <-timeoutC:
		if wait.completed() {
			return finishCompletedWait()
		}
		if ctxErr := ctx.Err(); ctxErr != nil {
			if wait.completed() {
				return finishCompletedWait()
			}
			return e.cancelForeground(cmd, wait.done, capture, ctxErr)
		}
		return e.timeoutForeground(cmd, wait.done, capture, startedAt, timeout)
	}
}

type foregroundResolution int

const (
	foregroundCompleted foregroundResolution = iota
	foregroundTimedOut
	foregroundCanceled
)

// resolveForegroundOutcome resolves a foreground wait against cancellation
// observed at wait completion and the absolute deadline. Completion at or
// after the deadline is a timeout so simultaneous ready cases resolve
// deterministically. Cancellation observed when the wait completed takes
// precedence over the deadline; completion before later cancellation is kept.
func resolveForegroundOutcome(
	ctxErr error,
	waitCompleted bool,
	hasDeadline bool,
	completedAt time.Time,
	deadline time.Time,
) foregroundResolution {
	if ctxErr != nil {
		return foregroundCanceled
	}
	if !waitCompleted {
		return foregroundTimedOut
	}
	if hasDeadline && !completedAt.Before(deadline) {
		return foregroundTimedOut
	}
	return foregroundCompleted
}

func (e *hostExecutor) completeForeground(capture *OutputCapture, stdoutWriter, stderrWriter *hostCaptureWriter, waitErr error, startedAt time.Time) (Result, error) {
	duration := time.Since(startedAt)

	exitCode, abandoned, err := classifyHostWaitResult(waitErr, stdoutWriter, stderrWriter)
	if err != nil {
		_, _, _ = capture.Finalize()
		return Result{}, fmt.Errorf(
			"host command failed while waiting for completion: %w; verify host resources and retry",
			err,
		)
	}

	stdout, stderr, truncated := capture.Finalize()
	message := ""
	if abandoned {
		message = "the shell exited, but a descendant process kept output open past the 1-second WaitDelay; captured output may be incomplete"
	}
	return CompletedResult(exitCode, stdout, stderr, duration, truncated, message), nil
}

func classifyHostWaitResult(waitErr error, stdoutWriter, stderrWriter *hostCaptureWriter) (int, bool, error) {
	abandoned := stdoutWriter.abandoned.Load() || stderrWriter.abandoned.Load()
	if waitErr == nil {
		return 0, abandoned, nil
	}
	if errors.Is(waitErr, exec.ErrWaitDelay) {
		return 0, true, nil
	}
	if exitErr, matched := errors.AsType[*exec.ExitError](waitErr); matched {
		return exitErr.ExitCode(), abandoned, nil
	}
	return 0, abandoned, waitErr
}

func (e *hostExecutor) timeoutForeground(cmd *exec.Cmd, waitDone <-chan struct{}, capture *OutputCapture, startedAt time.Time, timeout time.Duration) (Result, error) {
	duration := time.Since(startedAt)
	killHostProcessGroup(cmd)
	<-waitDone
	stdout, stderr, truncated := capture.Finalize()
	message := fmt.Sprintf(
		"host command exceeded its foreground timeout (%s); the bot stopped waiting and sent SIGKILL to the command process group, but the command or a descendant may still be running",
		timeout,
	)
	return TimeoutResult(stdout, stderr, duration, truncated, message), nil
}

func (e *hostExecutor) cancelForeground(cmd *exec.Cmd, waitDone <-chan struct{}, capture *OutputCapture, ctxErr error) (Result, error) {
	killHostProcessGroup(cmd)
	<-waitDone
	_, _, _ = capture.Finalize()
	return Result{}, hostCancellationError(ctxErr, true)
}

func hostCancellationError(cause error, started bool) error {
	if started {
		return fmt.Errorf(
			"execute_command was canceled while the host command was running: %w; the host command process group was sent SIGKILL, and the command may have already produced effects; inspect them before retrying",
			cause,
		)
	}
	return fmt.Errorf(
		"execute_command was canceled before the host command started: %w; retry the command when cancellation is no longer requested",
		cause,
	)
}

func killHostProcessGroup(cmd *exec.Cmd) {
	if cmd == nil || cmd.Process == nil {
		return
	}
	if err := syscall.Kill(-cmd.Process.Pid, syscall.SIGKILL); err != nil && !errors.Is(err, syscall.ESRCH) {
		_ = cmd.Process.Kill()
	}
}

func (e *hostExecutor) executeBackground(ctx context.Context, req Request, shellPath, workDir string, env []string) (Result, error) {
	if err := ctx.Err(); err != nil {
		return Result{}, hostCancellationError(err, false)
	}

	logFile, logPath, err := createHostBackgroundLog()
	if err != nil {
		return Result{}, fmt.Errorf(
			"could not prepare background launch with shell %q in directory %q: %w",
			req.Shell,
			workDir,
			err,
		)
	}

	if ctxErr := ctx.Err(); ctxErr != nil {
		cleanupErr := closeAndRemoveHostLog(logFile, logPath)
		if cleanupErr != nil {
			return Result{}, errors.Join(
				hostCancellationError(ctxErr, false),
				fmt.Errorf("failed to clean up temporary background log file %q: %w; remove it manually", logPath, cleanupErr),
			)
		}
		return Result{}, hostCancellationError(ctxErr, false)
	}

	cmd := exec.Command(shellPath, "-c", "--", req.Command)
	cmd.Dir = workDir
	cmd.Env = env
	cmd.Stdin = nil
	cmd.Stdout = logFile
	cmd.Stderr = logFile
	cmd.SysProcAttr = &syscall.SysProcAttr{Setpgid: true}

	if err := cmd.Start(); err != nil {
		cleanupErr := closeAndRemoveHostLog(logFile, logPath)
		if cleanupErr != nil {
			return Result{}, fmt.Errorf(
				"could not start background host command with shell %q in directory %q: %w; temporary log file %q could not be removed (%v); remove it manually and check shell and directory permissions, then retry",
				req.Shell,
				workDir,
				err,
				logPath,
				cleanupErr,
			)
		}
		return Result{}, fmt.Errorf(
			"could not start background host command with shell %q in directory %q: %w; check shell and directory permissions and retry",
			req.Shell,
			workDir,
			err,
		)
	}

	_ = logFile.Close()
	go func() {
		_ = cmd.Wait()
	}()
	return StartedResult(cmd.Process.Pid, logPath), nil
}

func createHostBackgroundLog() (*os.File, string, error) {
	tempDir := os.TempDir()
	if !filepath.IsAbs(tempDir) {
		absoluteTempDir, err := filepath.Abs(tempDir)
		if err != nil {
			return nil, "", fmt.Errorf(
				"could not resolve the host temporary directory for the background log: %w; check the temporary directory configuration and retry",
				err,
			)
		}
		tempDir = absoluteTempDir
	}

	logFile, err := os.CreateTemp(tempDir, hostLogPattern)
	if err != nil {
		return nil, "", fmt.Errorf(
			"could not create the background log file in temporary directory %q: %w; ensure the temporary directory exists and is writable, then retry",
			tempDir,
			err,
		)
	}
	return logFile, logFile.Name(), nil
}

func closeAndRemoveHostLog(file *os.File, path string) error {
	closeErr := file.Close()
	removeErr := os.Remove(path)
	return errors.Join(closeErr, removeErr)
}

type hostCaptureWriter struct {
	dst       io.Writer
	abandoned atomic.Bool
}

func (w *hostCaptureWriter) Write(p []byte) (int, error) {
	return w.dst.Write(p)
}

// ReadFrom observes whether WaitDelay closed the pipe while a descendant still
// held it; os/exec reports only ExitError for nonzero exits in that case.
func (w *hostCaptureWriter) ReadFrom(r io.Reader) (int64, error) {
	buf := make([]byte, hostCopyBufSize)
	var written int64
	for {
		n, readErr := r.Read(buf)
		if n > 0 {
			nw, writeErr := w.dst.Write(buf[:n])
			written += int64(nw)
			if writeErr != nil {
				return written, writeErr
			}
			if nw != n {
				return written, io.ErrShortWrite
			}
		}
		if readErr != nil {
			if errors.Is(readErr, io.EOF) {
				return written, nil
			}
			w.abandoned.Store(true)
			return written, readErr
		}
	}
}
