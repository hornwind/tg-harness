// Package dreaming holds the nightly graph-memory maintenance pass. This
// file composes its execution surface: the advertised tool schemas, the
// name-guarded executor, and the trusted-chat context binding handed to
// agent construction. The run coordinator and buffer live beside this file.
package dreaming

import (
	"context"
	"fmt"
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

// allowlist is the exact tool surface advertised to the dreaming graph
// agent: the nine graph-memory tools plus sequentialthinking for internal
// reasoning. The three destructive graph names stay advertised — their
// exclusion from use is prompt policy, not a guard removal, so the
// accepted injection residual stays visible instead of hidden.
var allowlist = []string{
	"add_memory",
	"search_nodes",
	"search_memory_facts",
	"get_episodes",
	"get_episode_entities",
	"delete_entity_edge",
	"delete_episode",
	"add_triplet",
	"delete_entity_node",
	"sequentialthinking",
}

// Envelope is the composed dreaming execution surface consumed by agent
// construction: the schemas advertising exactly the allowlist and the
// executor wrapped in the name guard. The executor injected at router
// wiring is the production source; this package never reaches into the
// message handler for it.
type Envelope struct {
	Schemas  []llms.Tool
	Executor lightweight.ToolExecutor
}

// ComposeEnvelope builds the dreaming surface from the injected executor.
// The schemas must cover exactly the allowlist; when the registry is
// missing an allowlisted name the composition fails with an error naming
// the missing tools, because GetToolSchemas only warns on unknown names
// and a silently partial envelope would spend tokens on an agent that can
// never mutate the graph. The guard denylist is the complement of the
// allowlist over the FULL registered-name registry, computed here per
// construction so each guard snapshots the registry it polices. The
// complement must come from ListTools, never from GetToolSchemas: the
// schema array omits deferred mcp_* names while ProcessToolCall resolves
// any registered name, so a schema-derived complement would leave deferred
// MCP tools callable by a hallucinated call. identity labels guard
// rejections for tracing back to the dreaming run that produced them.
func ComposeEnvelope(executor *tools.ToolExecutor, identity string) (Envelope, error) {
	schemas := executor.GetToolSchemas(tools.WithTools(allowlist...))
	if missing := missingAllowlistNames(schemas); len(missing) > 0 {
		return Envelope{}, fmt.Errorf(
			"dreaming envelope incomplete: %d of %d allowlisted tools registered (missing: %s); graph tools require graphmemory.enabled — enable graph memory or remove the dreaming jobs",
			len(allowlist)-len(missing), len(allowlist), strings.Join(missing, ", "),
		)
	}
	return Envelope{
		Schemas:  schemas,
		Executor: lightweight.NewSubagentGuard(executor, guardDenylist(executor), identity),
	}, nil
}

// missingAllowlistNames returns the allowlist names absent from the
// composed schema array, in allowlist order.
func missingAllowlistNames(schemas []llms.Tool) []string {
	present := make(map[string]struct{}, len(schemas))
	for _, schema := range schemas {
		if schema.Function != nil {
			present[schema.Function.Name] = struct{}{}
		}
	}
	missing := make([]string, 0)
	for _, name := range allowlist {
		if _, ok := present[name]; !ok {
			missing = append(missing, name)
		}
	}
	return missing
}

// guardDenylist returns every registered tool name outside the allowlist.
// The registry's ListTools already yields unique, sorted names, so the
// complement inherits that order; allowlist members stay admissible.
func guardDenylist(executor *tools.ToolExecutor) []string {
	allowed := make(map[string]struct{}, len(allowlist))
	for _, name := range allowlist {
		allowed[name] = struct{}{}
	}
	denied := make([]string, 0)
	for _, name := range executor.ListTools() {
		if _, ok := allowed[name]; !ok {
			denied = append(denied, name)
		}
	}
	return denied
}

// BindContext mints the trusted per-chat identity for a dreaming run: a
// fresh request ID carrying the chat, bound to the dreaming scope. The
// graph-tool guard derives the trusted group from the minted ID, and
// request-scoped tools such as sequentialthinking key their state on it.
func BindContext(ctx context.Context, chatID int64) context.Context {
	return requeststate.WithToolScope(
		requeststate.SetRequestIDInContext(ctx, requeststate.GenerateRequestID(chatID)),
		requeststate.ScopeDreaming,
	)
}
