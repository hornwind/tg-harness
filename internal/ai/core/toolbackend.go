package core

import (
	"context"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
)

type toolBackendKey struct{}

type toolBackend struct {
	backend *Backend
	params  ScaledParameters
}

// WithToolBackend binds the backend and sampling parameters of a main conversation tool call.
func WithToolBackend(ctx context.Context, backend *Backend, params ScaledParameters) context.Context {
	return context.WithValue(ctx, toolBackendKey{}, toolBackend{backend: backend, params: params})
}

// ToolBackendFromContext returns the main caller's backend and sampling parameters.
// A nested execution surface cannot use the binding it inherited from the main turn.
func ToolBackendFromContext(ctx context.Context) (*Backend, ScaledParameters) {
	if scope, ok := requeststate.ToolScopeFromContext(ctx); ok && scope != requeststate.ScopeMain {
		return nil, ScaledParameters{}
	}
	caller, _ := ctx.Value(toolBackendKey{}).(toolBackend)
	return caller.backend, caller.params
}
