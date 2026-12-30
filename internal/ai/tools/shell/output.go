package shell

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"sync"
	"time"
)

// OutputCapture retains bounded head and tail windows of each output stream
// while draining to completion. Each stream keeps its first budget bytes and a
// sliding tail window of budget - floor(budget/2) bytes, so an odd budget still
// retains the largest possible end portion after finalization.
type OutputCapture struct {
	budget int
	stdout *captureStream
	stderr *captureStream
}

type captureStream struct {
	mu      sync.Mutex
	total   int
	head    []byte // grows lazily; len is min(total, headCap)
	tail    []byte // grows lazily; len is min(total, tailCap)
	headCap int
	tailCap int
}

// NewOutputCapture creates a bounded capture for a positive shared byte budget.
func NewOutputCapture(budget int) *OutputCapture {
	tailCap := budget - budget/2
	newStream := func() *captureStream {
		return &captureStream{
			headCap: budget,
			tailCap: tailCap,
		}
	}
	return &OutputCapture{
		budget: budget,
		stdout: newStream(),
		stderr: newStream(),
	}
}

// Stdout returns the bounded writer for standard output.
func (c *OutputCapture) Stdout() io.Writer {
	return c.stdout
}

// Stderr returns the bounded writer for standard error.
func (c *OutputCapture) Stderr() io.Writer {
	return c.stderr
}

// Finalize allocates the shared budget between the captured streams and
// returns their retained text and whether either stream was shortened.
func (c *OutputCapture) Finalize() (stdout, stderr string, truncated bool) {
	c.stdout.mu.Lock()
	defer c.stdout.mu.Unlock()
	c.stderr.mu.Lock()
	defer c.stderr.mu.Unlock()

	stdoutTotal := c.stdout.total
	stderrTotal := c.stderr.total
	if stdoutTotal+stderrTotal <= c.budget {
		return string(c.stdout.head), string(c.stderr.head), false
	}

	base := c.budget / 2
	var stdoutAllowance, stderrAllowance int
	switch {
	case stdoutTotal <= base:
		stdoutAllowance = stdoutTotal
		stderrAllowance = c.budget - stdoutTotal
	case stderrTotal <= base:
		stderrAllowance = stderrTotal
		stdoutAllowance = c.budget - stderrTotal
	default:
		stdoutAllowance = base
		stderrAllowance = c.budget - base
	}

	stdout, stdoutShortened := c.stdout.formatAllowance(stdoutAllowance)
	stderr, stderrShortened := c.stderr.formatAllowance(stderrAllowance)
	return stdout, stderr, stdoutShortened || stderrShortened
}

func (s *captureStream) Write(p []byte) (int, error) {
	s.mu.Lock()
	defer s.mu.Unlock()

	s.total += len(p)
	s.head = appendCaptureBytes(s.head, p, s.headCap)

	if s.tailCap > 0 {
		if len(p) >= s.tailCap {
			if cap(s.tail) < s.tailCap {
				s.tail = make([]byte, s.tailCap)
			} else {
				s.tail = s.tail[:s.tailCap]
			}
			copy(s.tail, p[len(p)-s.tailCap:])
		} else {
			overflow := len(s.tail) + len(p) - s.tailCap
			if overflow > 0 {
				copy(s.tail, s.tail[overflow:])
				s.tail = s.tail[:len(s.tail)-overflow]
			}
			s.tail = appendCaptureBytes(s.tail, p, s.tailCap)
		}
	}
	return len(p), nil
}

// appendCaptureBytes appends up to limit bytes, growing capacity only as
// actual output requires.
func appendCaptureBytes(dst, p []byte, limit int) []byte {
	if len(p) == 0 || limit <= 0 || len(dst) >= limit {
		return dst
	}
	if remaining := limit - len(dst); len(p) > remaining {
		p = p[:remaining]
	}
	need := len(dst) + len(p)
	if need <= cap(dst) {
		return append(dst, p...)
	}
	newCap := min(max(cap(dst)*2, need), limit)
	grown := make([]byte, len(dst), newCap)
	copy(grown, dst)
	return append(grown, p...)
}

// formatAllowance returns the retained text for one stream and whether the
// stream was shortened. The omission marker is metadata outside the retained
// byte allowance.
func (s *captureStream) formatAllowance(allowance int) (string, bool) {
	if s.total <= allowance {
		return string(s.head), false
	}
	beginLen := allowance / 2
	endLen := allowance - beginLen
	omitted := s.total - allowance
	begin := s.head[:beginLen]
	end := s.tail[len(s.tail)-endLen:]
	marker := fmt.Sprintf(
		"\n... [%d bytes omitted by output limit; redirect output to a file for complete output] ...\n",
		omitted,
	)
	return fmt.Sprintf("%s%s%s", begin, marker, end), true
}

const (
	resultStatusCompleted = "completed"
	resultStatusTimeout   = "timeout"
	resultStatusStarted   = "started"
)

// Result is a structured shell command result that serializes to one JSON
// object. Constructors fix the field set for each status.
type Result struct {
	payload any
}

type completedResultJSON struct {
	Environment string `json:"environment,omitempty"`
	Status      string `json:"status"`
	ExitCode    int    `json:"exit_code"`
	Stdout      string `json:"stdout"`
	Stderr      string `json:"stderr"`
	DurationMS  int64  `json:"duration_ms"`
	Truncated   bool   `json:"truncated"`
	Message     string `json:"message,omitempty"`
}

type timeoutResultJSON struct {
	Environment string `json:"environment,omitempty"`
	Status      string `json:"status"`
	Stdout      string `json:"stdout"`
	Stderr      string `json:"stderr"`
	DurationMS  int64  `json:"duration_ms"`
	Truncated   bool   `json:"truncated"`
	Message     string `json:"message"`
}

type startedResultJSON struct {
	Environment string `json:"environment,omitempty"`
	Status      string `json:"status"`
	PID         int    `json:"pid"`
	LogFile     string `json:"log_file"`
}

// CompletedResult builds a completed-command result. A non-empty message is
// emitted only for host WaitDelay pipe-abandonment warnings.
func CompletedResult(exitCode int, stdout, stderr string, duration time.Duration, truncated bool, message string) Result {
	return Result{
		payload: completedResultJSON{
			Status:     resultStatusCompleted,
			ExitCode:   exitCode,
			Stdout:     stdout,
			Stderr:     stderr,
			DurationMS: durationMillis(duration),
			Truncated:  truncated,
			Message:    message,
		},
	}
}

// TimeoutResult builds a timeout result without an exit code. The caller
// supplies the warning message stating that the bot stopped waiting.
func TimeoutResult(stdout, stderr string, duration time.Duration, truncated bool, message string) Result {
	return Result{
		payload: timeoutResultJSON{
			Status:     resultStatusTimeout,
			Stdout:     stdout,
			Stderr:     stderr,
			DurationMS: durationMillis(duration),
			Truncated:  truncated,
			Message:    message,
		},
	}
}

// StartedResult builds a background-launch result containing only the PID and
// temporary log path.
func StartedResult(pid int, logFile string) Result {
	return Result{
		payload: startedResultJSON{
			Status:  resultStatusStarted,
			PID:     pid,
			LogFile: logFile,
		},
	}
}

func (r Result) environmentJSON(name string) (string, error) {
	switch v := r.payload.(type) {
	case completedResultJSON:
		v.Environment = name
		r.payload = v
	case timeoutResultJSON:
		v.Environment = name
		r.payload = v
	case startedResultJSON:
		v.Environment = name
		r.payload = v
	default:
		return "", fmt.Errorf("environment %q: unexpected command result", name)
	}
	return r.JSON()
}

// JSON serializes the result into one JSON object string.
func (r Result) JSON() (string, error) {
	data, err := json.Marshal(r.payload)
	if err != nil {
		return "", fmt.Errorf("could not serialize shell result as JSON: %v", err)
	}
	return string(data), nil
}

type exitStatusError interface {
	error
	ExitStatus() int
}

// ClassifyStreamError maps a streaming executor result error: nil means the
// runtime's normal-completion report (exit code 0, ok=true); an error exposing
// ExitStatus() int is a typed nonzero-exit result (that code, ok=true); any
// other non-nil error is not a completed result (ok=false).
func ClassifyStreamError(err error) (exitCode int, ok bool) {
	if err == nil {
		return 0, true
	}
	if statusErr, matched := errors.AsType[exitStatusError](err); matched {
		return statusErr.ExitStatus(), true
	}
	return 0, false
}

func durationMillis(duration time.Duration) int64 {
	return max(duration, 0).Milliseconds()
}
