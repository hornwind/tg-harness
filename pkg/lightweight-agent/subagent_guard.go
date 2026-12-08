package agent

import (
	"context"
	"fmt"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// SubagentExcludedTools is the canonical list of tool names that must not be
// executable inside a subagent session: control tools that would let a leaf
// spawn sub-agents or stop its own orchestration, resource-heavy tools
// reserved for the main conversation, and the memory tools, which are
// main-conversation-only by default. Schema filtering and execution
// enforcement both derive from this single list so wire visibility and
// executability can never drift apart. With graph_memory.allow_delegated set,
// delegate_task derives both from this list without the graph memory tools.
var SubagentExcludedTools = []string{
	"delegate_task",
	"agent",
	"orchestrator_status",
	"orchestrator_stop",
	"aletheia_solve",
	"image_generation",
	"context_compaction",
	"attach_files",
	"send_message",
	"send_sticker",
	// Graph memory tools: the main chat is their execution scope by default.
	// Cron surfaces never see their schemas; delegate_task leaves see them
	// only when graph_memory.allow_delegated is set. That switch is applied
	// where delegate_task consumes this list, so the list itself stays the
	// same for every consumer.
	"add_memory",
	"search_nodes",
	"search_memory_facts",
	"get_episodes",
	"delete_entity_edge",
	"get_episode_entities",
	"delete_episode",
	"add_triplet",
	"delete_entity_node",
}

// subagentGuard rejects calls to excluded tool names before they reach the
// wrapped executor; everything else is delegated unchanged.
type subagentGuard struct {
	inner    ToolExecutor
	excluded map[string]struct{}
	identity string
}

// Compile-time check that the guard satisfies the executor interface, so it
// can be handed to New wherever a plain executor is expected.
var _ ToolExecutor = (*subagentGuard)(nil)

// NewSubagentGuard wraps inner so that calls to any name in excluded are
// rejected with an error the model can act on, instead of being executed.
// identity is a free-form label included in rejection logs so a rejection can
// be traced back to the leaf run that produced it; an empty string is
// acceptable. An empty excluded list turns the guard into a passthrough.
func NewSubagentGuard(inner ToolExecutor, excluded []string, identity string) ToolExecutor {
	excludedSet := make(map[string]struct{}, len(excluded))
	for _, name := range excluded {
		excludedSet[name] = struct{}{}
	}
	return &subagentGuard{inner: inner, excluded: excludedSet, identity: identity}
}

// ProcessToolCall implements ToolExecutor. Excluded names never reach the
// wrapped executor; the returned error names the tool, states why it is
// unavailable inside a subagent session, and tells the model how to continue.
func (g *subagentGuard) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (interface{}, error) {
	name := tc.FunctionCall.Name
	if _, excluded := g.excluded[name]; !excluded {
		return g.inner.ProcessToolCall(ctx, tc)
	}

	logging.GetLogger().
		WithString("component", "subagent-guard").
		WithString("tool", name).
		WithString("leaf", g.identity).
		Warn("rejected call to a tool excluded from subagent sessions")

	return nil, fmt.Errorf(
		"tool %q is not available inside a subagent session; it is reserved for the main conversation. Do not call it again: continue the task using one of the tools available to you",
		name,
	)
}
