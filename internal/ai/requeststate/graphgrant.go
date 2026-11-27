package requeststate

import "context"

type graphToolsGrantKeyType struct{}

var graphToolsGrantKey graphToolsGrantKeyType

// WithGraphToolsGrant returns a context carrying the host-trusted grant that
// lets graph memory tools run on a delegated surface. Only a dispatching
// surface that has checked the configuration issues it, at its spawn
// boundary, and only after it stamped its own scope.
func WithGraphToolsGrant(ctx context.Context) context.Context {
	return context.WithValue(ctx, graphToolsGrantKey, true)
}

// GraphToolsGrantFromContext reports whether the request carries the grant.
// Absence means no grant; consumers must not treat it as permissive.
func GraphToolsGrantFromContext(ctx context.Context) bool {
	granted, _ := ctx.Value(graphToolsGrantKey).(bool)
	return granted
}
