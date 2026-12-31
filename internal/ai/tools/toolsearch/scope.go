package toolsearch

import (
	"context"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

// ScopeExclusions returns the tool names excluded from deferred-tool
// surfaces for one execution scope. Orchestrator exclusions are injected by
// the caller because importing the orchestrator package from here would
// close an import cycle. Main (and the value a caller substitutes for a
// missing scope marker) has no exclusions.
func ScopeExclusions(scope requeststate.ToolScope, orchestratorExclusions []string) []string {
	switch scope {
	case requeststate.ScopeSubagentLeaf, requeststate.ScopeCron:
		// Cron matches the existing cron guard: the same list the leaf
		// surfaces use.
		return lightweight.SubagentExcludedTools
	case requeststate.ScopeOrchestrator:
		return orchestratorExclusions
	case requeststate.ScopeWiki:
		return wikiScopeExclusions
	case requeststate.ScopeSummarization:
		// Internal summarization is a restricted surface: native shell tools
		// stay off its schema, discovery, and bridge paths.
		return summarizationScopeExclusions
	case requeststate.ScopeDreaming:
		// The dreaming envelope is allowlist-only, so no deferred tool may
		// be eligible on it. The excluded corpus is read from the live FINAL
		// set — Main has no exclusions, so Eligible(ScopeMain) is exactly
		// the complete deferred corpus — instead of a hand-copied mcp_* list
		// that would drift when MCP servers change. Without this case the
		// silent default below would leave every deferred MCP tool eligible
		// for a dreaming caller. A nil active set means the deferred feature
		// is disabled and there is nothing to exclude.
		if d := ActiveSet(); d != nil {
			return d.Eligible(requeststate.ScopeMain)
		}
		return nil
	default:
		return nil
	}
}

// summarizationScopeExclusions hides the native shell tools from internal
// summarization schemas, discovery, and the call_tool bridge.
var summarizationScopeExclusions = []string{
	"execute_command",
	"shell_info",
}

// wikiScopeExclusions mirrors toolprovider.DefaultExcludedTools. Kept local
// because toolprovider imports the tools package, which imports this one;
// the external-test-package pin (scope_external_test.go) fails whenever
// either list drifts, so changes stay conscious on both sides.
var wikiScopeExclusions = []string{
	"send_message",
	"send_sticker",
	"delegate_task",
	"agent",
	"orchestrator_status",
	"orchestrator_stop",
	"aletheia_solve",
	// Image generation is main/fork-only; wiki agents must not start billed
	// provider work.
	"image_generation",
	// Graph memory tools are main-conversation-only; wiki agents never see
	// their schemas and their scope guard would reject any call anyway.
	"add_memory",
	"search_nodes",
	"search_memory_facts",
	"get_episodes",
	"delete_entity_edge",
	"get_episode_entities",
	"delete_episode",
	"add_triplet",
	"delete_entity_node",
	"mcp_rust-mcp-filesystem_search_files",
	"mcp_rust-mcp-filesystem_zip_files",
	"execute_command",
	"shell_info",
	"mcp_lightpanda_goto",
	"mcp_lightpanda_navigate",
	"mcp_lightpanda_markdown",
	"mcp_lightpanda_links",
	"mcp_lightpanda_evaluate",
	"mcp_lightpanda_eval",
	"mcp_lightpanda_semantic_tree",
	"mcp_lightpanda_nodeDetails",
	"mcp_lightpanda_interactiveElements",
	"mcp_lightpanda_structuredData",
	"mcp_lightpanda_detectForms",
	"mcp_lightpanda_click",
	"mcp_lightpanda_fill",
	"mcp_lightpanda_scroll",
	"mcp_lightpanda_waitForSelector",
	"mcp_lightpanda_hover",
	"mcp_lightpanda_press",
	"mcp_lightpanda_selectOption",
	"mcp_lightpanda_setChecked",
	"mcp_lightpanda_findElement",
	"TaskCreate",
	"TaskGet",
	"TaskList",
	"TaskUpdate",
	// The deferred-tool discovery pair: wiki agents have no deferred-tool
	// surface, so the pair never appears in wiki tool declarations.
	"search_tools",
	"call_tool",
}

type inheritedScopeKey struct{}

// InheritScope retains the original surface across nested leaf scope stamps.
func InheritScope(ctx context.Context) context.Context {
	if ctx.Value(inheritedScopeKey{}) != nil {
		return ctx
	}
	scope, ok := requeststate.ToolScopeFromContext(ctx)
	if !ok {
		return ctx
	}
	return context.WithValue(ctx, inheritedScopeKey{}, scope)
}

func excludedByParent(ctx context.Context, set *DeferredSet, name string) bool {
	parent, ok := ctx.Value(inheritedScopeKey{}).(requeststate.ToolScope)
	return ok && excludedOnSurface(set, name, parent)
}
