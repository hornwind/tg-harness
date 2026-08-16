package mcpintegration

import (
	"context"
	"errors"
	"fmt"
)

// MCP-specific error types with formatting support.

// ErrServerNotFound is returned when a requested MCP server is not registered.
var ErrServerNotFound = fmt.Errorf("MCP server not found")

// ErrInvalidConfig is returned when MCP server configuration is invalid.
type ErrInvalidConfig struct {
	Message string
}

func (e *ErrInvalidConfig) Error() string {
	return fmt.Sprintf("invalid MCP configuration: %s", e.Message)
}

// newInvalidConfigError creates a new ErrInvalidConfig with a formatted message.
func newInvalidConfigError(format string, args ...any) *ErrInvalidConfig {
	return &ErrInvalidConfig{
		Message: fmt.Sprintf(format, args...),
	}
}

// ErrConnectionFailed is the classification result returned by
// classifyDownSignal when an error from CallTool / ListTools indicates the
// stdio child process is dead. Its user-facing message is a plain-language
// translation of the underlying death signal: the raw io.EOF /
// *os.PathError text MUST NOT leak.
//
// Callers that know the server name should set Server before surfacing the
// error; classifyDownSignal leaves it empty because it does not know which
// connection the error came from.
type ErrConnectionFailed struct {
	// Server is the MCP server name. May be empty when the classifier
	// cannot determine the originating server; callers fill it in.
	Server string
	// Cause is a plain-language description of the death signal
	// (e.g. "stdio child process exited (EOF)", "broken pipe to MCP server process").
	// It is safe to surface verbatim to the LLM.
	Cause string
	// Err is the original signal error, kept for internal inspection and
	// tests via Unwrap. It MUST NOT be formatted into the user-facing message.
	Err error
}

// Error returns a plain-language message built from Cause and Server.
// It never formats Err via %v, so raw io.EOF / *os.PathError / "file
// already closed" text cannot leak.
func (e *ErrConnectionFailed) Error() string {
	if e.Server == "" {
		return fmt.Sprintf("MCP server connection lost: %s", e.Cause)
	}
	return fmt.Sprintf("MCP server '%s' connection lost: %s", e.Server, e.Cause)
}

// Unwrap returns the underlying death signal so internal code and tests can
// inspect it with errors.Is / errors.As. It is not part of the user-facing
// message.
func (e *ErrConnectionFailed) Unwrap() error {
	return e.Err
}

// ErrToolCallFailed is returned when a tool call to MCP server fails.
type ErrToolCallFailed struct {
	Server string
	Tool   string
	Err    error
}

// Error returns a plain-language message built from Server and Tool only.
// The raw Err is never formatted into the message; it is preserved solely
// via Unwrap for tests / internal inspection.
func (e *ErrToolCallFailed) Error() string {
	return fmt.Sprintf(
		"tool call to '%s' on MCP server '%s' did not succeed; retry the request or check the server configuration",
		e.Tool, e.Server,
	)
}

func (e *ErrToolCallFailed) Unwrap() error {
	return e.Err
}

// sanitizeNonDownReason returns a plain-language hint describing err that is
// safe to surface to the LLM. It MUST NOT forward raw Go-internal error text
// (io.EOF, *os.PathError, "file already closed", context.DeadlineExceeded,
// mcp-go transport noise).
//
// Recognized, already-translated errors are surfaced verbatim (their own
// Error() is plain-language by construction):
//   - *ErrConnectionFailed (classifier / retry-loop paths).
//
// Everything else falls back to the generic phrase "the tool call did not
// succeed" rather than risk leaking opaque error text. The raw error stays
// available to callers via the returned error chain (Unwrap).
func sanitizeNonDownReason(err error) string {
	if err == nil {
		return "the tool call did not succeed"
	}
	// Already-translated, plain-language errors surface their own message.
	var connErr *ErrConnectionFailed
	if errors.As(err, &connErr) {
		return connErr.Error()
	}
	// Generic fallback: never embed the raw error string.
	return "the tool call did not succeed"
}

// translateTimeoutError builds the actionable timeout message for a
// CallTool / ListTools invocation whose overall deadline fired. After the
// retry loop's timeout branch landed, this is reached ONLY when the
// CALLER's own deadline fired mid-call (a per-attempt timeout with a live
// caller is hard-restarted and retried in-band instead, and surfaces via
// budgetExhaustedError when the budget is spent). The message says the
// caller's deadline expired — earlier in-band restarts may have occurred
// before this point, but no further retries are possible because the caller
// is already gone. includeTool is false for ListTools (which has no single
// tool name).
func translateTimeoutError(server, tool string, includeTool bool) string {
	if includeTool {
		return fmt.Sprintf(
			"call to MCP tool '%s' on server '%s' timed out: the caller's overall request deadline expired before the tool responded. Earlier timeout-triggered restarts may have occurred, but no further retries are possible. Retry the request; if it keeps timing out, use a faster tool or split the task into smaller steps.",
			tool, server,
		)
	}
	return fmt.Sprintf(
		"call to list tools on MCP server '%s' timed out: the caller's overall request deadline expired before the server responded. Earlier timeout-triggered restarts may have occurred, but no further retries are possible. Retry the request; if it keeps timing out, check the server configuration.",
		server,
	)
}

// translateNonDownCallError builds the actionable message for a CallTool /
// ListTools invocation that failed with a non-down error (other than a
// timeout, which has its own translator). The reason is sanitized so raw
// Go-internal text cannot leak. includeTool is false for ListTools.
func translateNonDownCallError(server, tool string, includeTool bool, cause error) string {
	reason := sanitizeNonDownReason(cause)
	if includeTool {
		return fmt.Sprintf(
			"MCP tool '%s' on server '%s' failed: %s. Retry the request or check the server configuration.",
			tool, server, reason,
		)
	}
	return fmt.Sprintf(
		"listing tools on MCP server '%s' failed: %s. Retry the request or check the server configuration.",
		server, reason,
	)
}

// translateContextCanceled builds the actionable message for a CallTool /
// ListTools invocation whose caller context was already cancelled before the
// transport call began. includeTool is false for ListTools.
func translateContextCanceled(server, tool string, includeTool bool) string {
	if includeTool {
		return fmt.Sprintf(
			"call to MCP tool '%s' on server '%s' was cancelled before it could start; "+
				"the request was aborted by the caller. Retry the request if still needed.",
			tool, server,
		)
	}
	return fmt.Sprintf(
		"listing tools on MCP server '%s' was cancelled before it could start; "+
			"the request was aborted by the caller. Retry the request if still needed.",
		server,
	)
}

// isTimeoutError reports whether err is a (possibly wrapped) per-call deadline
// timeout. It treats context.DeadlineExceeded as the canonical signal while
// leaving context.Canceled to the cancellation translator.
func isTimeoutError(err error) bool {
	return errors.Is(err, context.DeadlineExceeded)
}

// isCancelError reports whether err is a (possibly wrapped) caller
// cancellation, distinct from the per-call deadline timeout.
func isCancelError(err error) bool {
	return errors.Is(err, context.Canceled)
}

// translateTransportError is the single seam that maps a non-down transport
// error (from CallTool / ListTools) to its actionable plain-language message.
// It keeps the raw err out of the string while preserving it in the returned
// error chain via Unwrap. includeTool is false for ListTools.
func translateTransportError(server, tool string, includeTool bool, cause error) error {
	var msg string
	switch {
	case isTimeoutError(cause):
		msg = translateTimeoutError(server, tool, includeTool)
	case isCancelError(cause):
		msg = translateContextCanceled(server, tool, includeTool)
	default:
		msg = translateNonDownCallError(server, tool, includeTool, cause)
	}
	return &translatedTransportError{message: msg, cause: cause}
}

// translatedTransportError carries an actionable plain-language message while
// preserving the raw underlying error via Unwrap for tests / internal code.
// It is the single error type returned from the non-down CallTool / ListTools
// branches so callers see a consistent, translated message.
type translatedTransportError struct {
	message string
	cause   error
}

func (e *translatedTransportError) Error() string { return e.message }

func (e *translatedTransportError) Unwrap() error { return e.cause }

// translatedConnectError carries an actionable plain-language message for a
// connect-time (lazy-connect or Reconnect) factory failure while preserving
// the raw spawn / handshake error via Unwrap for tests / internal code. The
// LLM-facing string NEVER embeds the raw cause: no "exec:", "fork/exec",
// "no such file or directory", or other Go-internal text leaks.
type translatedConnectError struct {
	message string
	cause   error
}

func (e *translatedConnectError) Error() string { return e.message }

func (e *translatedConnectError) Unwrap() error { return e.cause }
