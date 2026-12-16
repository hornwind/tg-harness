// Package grapherr is the leaf error-taxonomy package: it imports nothing
// from this repository so every layer (models, driver, llm, root) can use
// it without import cycles.
package grapherr

import (
	"errors"
	"fmt"
	"strings"
)

// Kind classifies a failure for caller retry/routing decisions.
// KindQuery is the default: unmatched failures keep their wrapped cause.
type Kind uint8

const (
	KindQuery Kind = iota
	KindReadiness
	KindValidation
	KindCancelled
	KindTransport
)

// Error is the single failure type carrying a Kind. Match with
// errors.AsType[*Error] and switch on Kind; never parse Error().
type Error struct {
	Kind   Kind
	Op     string // operation that failed, e.g. "add-episode"
	Detail string // human-readable context; per-index detail for readiness
	Cause  error  // wrapped underlying cause, may be nil
}

// Error composes the operation, the context and the wrapped cause into a
// self-contained message ending with recovery guidance, so an LLM or
// human caller can decide the next step without extra lookups.
func (e *Error) Error() string {
	parts := make([]string, 0, 4)
	if e.Op != "" {
		parts = append(parts, fmt.Sprintf("graphmemory: %s failed", e.Op))
	} else {
		parts = append(parts, "graphmemory: operation failed")
	}
	if e.Detail != "" {
		parts = append(parts, e.Detail)
	}
	if e.Cause != nil {
		parts = append(parts, fmt.Sprintf("cause: %v", e.Cause))
	}
	parts = append(parts, e.Kind.recovery())
	return strings.Join(parts, ": ")
}

// Unwrap exposes Cause to errors.Is and errors.As.
func (e *Error) Unwrap() error { return e.Cause }

// ErrShutdown is wrapped by Canceled-kind rejections after Close stopped
// admitting calls, so drain logic can distinguish shutdown from
// cancellation.
var ErrShutdown = errors.New("graphmemory: shut down; no further commands are dispatched")

// ErrNotFound marks a lookup that matched no record. Storage adapters
// wrap it as the cause of their Query-kind not-found errors so callers
// can distinguish an absent record from a failed lookup with errors.Is,
// without importing a concrete driver package.
var ErrNotFound = errors.New("record not found")

// recovery returns the per-kind recovery guidance appended to every
// message.
func (k Kind) recovery() string {
	switch k {
	case KindReadiness:
		return "initialization failed or a required index is missing; build the indices and constraints, then retry once ready"
	case KindValidation:
		return "fix the rejected input and call again; nothing was written"
	case KindCancelled:
		return "the caller canceled or the deadline expired; retry only if the result is still needed"
	case KindTransport:
		return "the connection or a timed-out server request failed; the caller may retry this operation"
	default:
		return "unclassified query failure; inspect the wrapped cause before retrying"
	}
}

// NewValidationError reports input rejected before any write.
func NewValidationError(op, detail string) *Error {
	return &Error{Kind: KindValidation, Op: op, Detail: detail}
}

// NewValidationErrorWithCause reports rejected input while preserving the
// underlying cause, e.g. the decode failure behind an undecodable
// payload, so errors.Is/As still match it.
func NewValidationErrorWithCause(op, detail string, cause error) *Error {
	return &Error{Kind: KindValidation, Op: op, Detail: detail, Cause: cause}
}

// NewReadinessError reports failed initialization or a missing or failed
// required index; detail carries the per-index information.
func NewReadinessError(op, detail string, cause error) *Error {
	return &Error{Kind: KindReadiness, Op: op, Detail: detail, Cause: cause}
}

// NewCancelledError reports caller cancellation or expiry; rejections
// after close stopped admitting calls wrap ErrShutdown.
func NewCancelledError(op string, cause error) *Error {
	return &Error{Kind: KindCancelled, Op: op, Cause: cause}
}

// NewTransportError reports a connection or timeout-class server failure
// eligible for caller retry.
func NewTransportError(op string, cause error) *Error {
	return &Error{Kind: KindTransport, Op: op, Cause: cause}
}

// QueryError wraps an unclassified failure while preserving its cause.
func QueryError(op string, cause error) *Error {
	return &Error{Kind: KindQuery, Op: op, Cause: cause}
}

// knownNoMutationError wraps an error that proves the operation performed no
// write before dispatch. It is private so callers match the structural
// KnownNoMutation method rather than a concrete type, while the wrapped error
// keeps its original kind and cause.
type knownNoMutationError struct {
	err error
}

func (e *knownNoMutationError) Error() string         { return e.err.Error() }
func (e *knownNoMutationError) Unwrap() error         { return e.err }
func (e *knownNoMutationError) KnownNoMutation() bool { return true }

// MarkKnownNoMutation marks err as a proven no-write rejection. Nil stays nil
// and an already marked error is returned unchanged.
func MarkKnownNoMutation(err error) error {
	if err == nil {
		return nil
	}
	var marked interface{ KnownNoMutation() bool }
	if errors.As(err, &marked) && marked.KnownNoMutation() {
		return err
	}
	return &knownNoMutationError{err: err}
}
