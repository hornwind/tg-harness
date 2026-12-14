package toolprovider

import (
	"context"
	"fmt"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

// Provider combines tool schema retrieval with tool call execution.
type Provider interface {
	GetFilteredToolSchemas(excludeTools ...string) []llms.Tool
	lightweight.ToolExecutor
}

// RegistryProvider implements Provider using the global LangChain tool registry.
// It is stateless and safe for concurrent use.
type RegistryProvider struct{}

func (r *RegistryProvider) GetFilteredToolSchemas(excludeTools ...string) []llms.Tool {
	allTools := tools.GetLangChainToolRegistry().GetOpenAITools()
	excludeSet := make(map[string]bool, len(excludeTools))
	for _, name := range excludeTools {
		excludeSet[name] = true
	}
	var filtered []llms.Tool
	for _, tool := range allTools {
		if tool.Function != nil && !excludeSet[tool.Function.Name] {
			filtered = append(filtered, tool)
		}
	}
	return filtered
}

func (r *RegistryProvider) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	tool, err := tools.GetLangChainToolRegistry().GetTool(tc.FunctionCall.Name)
	if err != nil {
		return nil, fmt.Errorf("wiki tool provider: tool %q not found", tc.FunctionCall.Name)
	}
	// Wiki agent runs are their own execution surface: tools they invoke see
	// the wiki scope regardless of whatever scope the caller carried.
	ctx = requeststate.WithToolScope(ctx, requeststate.ScopeWiki)
	return tool.Call(ctx, tc.FunctionCall.Arguments)
}

// RegistryProviderInst is a package-level singleton for convenience.
var RegistryProviderInst Provider = &RegistryProvider{}

// DefaultExcludedTools lists tools excluded from wiki agent sessions for safety.
// Both the compiler and query agents use this list. The control tools
// (delegate_task, agent, orchestrator_status, orchestrator_stop) are excluded
// so a wiki agent cannot spawn subagents or stop an orchestration.
var DefaultExcludedTools = []string{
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
	"mcp_shell_execute_command",
	"mcp_shell_list_allowed_commands",
	"mcp_shell_list_recent_commands",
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
	// Task tools: cron and wiki surfaces never see the shared chat task
	// list; keeping the four names here hides them from wiki agent prompts.
	"TaskCreate",
	"TaskGet",
	"TaskList",
	"TaskUpdate",
	// The deferred-tool discovery pair: wiki agents have no deferred-tool
	// surface, so the pair never appears in wiki tool declarations.
	"search_tools",
	"call_tool",
}
