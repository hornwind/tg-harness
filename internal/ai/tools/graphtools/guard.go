package graphtools

import (
	"context"
	"fmt"
	"strconv"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/config"
)

// trustedScope is the host-derived identity every graph tool requires
// before any journal or engine access.
type trustedScope struct {
	chatID int64
	group  string
}

// requireMainScope enforces the execution precondition shared by all graph
// tools: a ToolScope marker explicitly present on the request context AND
// naming a trusted surface (see scopeTrusted), plus a nonzero chat ID from
// trusted host state. ScopeMain is the zero value of ToolScope, so a missing
// marker is NOT main and is rejected; other packages treat absence as a
// permissive fallback, this one must not. The group is the canonical base-10
// chat ID string and is never taken from tool arguments.
func requireMainScope(ctx context.Context, operation string) (trustedScope, error) {
	scope, present := requeststate.ToolScopeFromContext(ctx)
	if !present {
		return trustedScope{}, fmt.Errorf(
			"%s rejected: the request carries no execution-scope marker, so the call cannot be proven to run in the main conversation. Run this tool from the main conversation only",
			operation,
		)
	}
	if !scopeTrusted(ctx, scope) {
		return trustedScope{}, fmt.Errorf(
			"%s rejected: graph memory tools run only in the main conversation and the dreaming maintenance pass, but this request carries the %s execution scope. Run the tool from the main conversation instead",
			operation, scopeLabel(scope),
		)
	}
	chatID, ok := requeststate.GetChatIDFromContext(ctx)
	if !ok || chatID == 0 {
		return trustedScope{}, fmt.Errorf(
			"%s rejected: the request context carries no usable chat ID, so the trusted chat group cannot be derived. Retry from an active chat session",
			operation,
		)
	}
	return trustedScope{chatID: chatID, group: strconv.FormatInt(chatID, 10)}, nil
}

// scopeTrusted reports whether a request's scope may run graph tools. The
// main conversation and the dreaming pass are always trusted. The delegated
// surfaces, a delegate_task leaf and an orchestrator session, are trusted
// only when the dispatching surface issued the graph-tools grant; Aletheia's
// verification loop shares the leaf scope and never holds it.
func scopeTrusted(ctx context.Context, scope requeststate.ToolScope) bool {
	switch scope {
	case requeststate.ScopeMain, requeststate.ScopeDreaming:
		return true
	case requeststate.ScopeSubagentLeaf, requeststate.ScopeOrchestrator:
		return requeststate.GraphToolsGrantFromContext(ctx)
	default:
		return false
	}
}

// DelegatedAllowed reports whether the configuration lets the delegated
// surfaces (delegate_task leaves and orchestrator sessions) run the graph
// tools. With no global configuration the built-in default applies: off.
func DelegatedAllowed() bool {
	cfg := config.GetConfig()
	return cfg != nil && cfg.GetGraphMemoryConfig().AllowDelegated
}

// scopeLabel names a scope for rejection messages; requeststate defines
// no String method, so the labels live here.
func scopeLabel(scope requeststate.ToolScope) string {
	switch scope {
	case requeststate.ScopeSubagentLeaf:
		return "subagent-leaf"
	case requeststate.ScopeOrchestrator:
		return "orchestrator"
	case requeststate.ScopeCron:
		return "cron"
	case requeststate.ScopeWiki:
		return "wiki"
	case requeststate.ScopeDreaming:
		return "dreaming"
	default:
		return "non-main"
	}
}
