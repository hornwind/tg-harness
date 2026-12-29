package requeststate

import "context"

// ToolScope identifies the execution surface a tool call runs on. It drives
// deferred-tool eligibility (catalog, search corpus, call_tool bridge).
type ToolScope int

const (
	ScopeMain ToolScope = iota
	ScopeSubagentLeaf
	ScopeOrchestrator
	ScopeCron
	ScopeWiki
	// ScopeDreaming marks the nightly graph-memory maintenance pass. It is
	// appended after every existing value so their numeric identity is
	// preserved; a missing scope marker still means Main to consumers.
	ScopeDreaming
	// ScopeSummarization marks the restricted internal summarization helper.
	// It is appended after every existing value so their numeric identity is
	// preserved. Summarization re-stamps every inherited context with this
	// scope, which overwrites permissive caller scopes, withdraws any graph
	// grant, and denies shell tools on the summary surface.
	ScopeSummarization
)

type toolScopeKeyType struct{}

var toolScopeKey toolScopeKeyType

// WithToolScope returns a context carrying the caller's execution scope.
// Setting always overwrites any previous scope, so a nested spawn reports
// the innermost surface. It also withdraws any graph-tools grant: the grant
// belongs to the surface that issued it, so a surface that re-stamps the
// scope has to issue its own.
func WithToolScope(ctx context.Context, scope ToolScope) context.Context {
	ctx = context.WithValue(ctx, toolScopeKey, scope)
	return context.WithValue(ctx, graphToolsGrantKey, false)
}

// ToolScopeFromContext extracts the execution scope. ok=false means no
// marker is present; consumers treat that as the permissive Main fallback.
func ToolScopeFromContext(ctx context.Context) (ToolScope, bool) {
	scope, ok := ctx.Value(toolScopeKey).(ToolScope)
	return scope, ok
}
