package aletheia

import (
	"context"
	"errors"
	"fmt"
	"slices"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	solver "github.com/hornwind/tg-harness/pkg/aletheia"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// roleExcludedTools is the fixed role toolset exclusion list applied to every
// solver role before any tool lookup.
var roleExcludedTools = []string{
	"aletheia",
	"image_generation",
	"send_message",
	"send_sticker",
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

func isRoleExcluded(name string) bool {
	return slices.Contains(roleExcludedTools, name)
}

// resolvedRoleBackends groups the resolved backend for each solver role.
type resolvedRoleBackends struct {
	generator *core.Backend
	verifier  *core.Backend
	reviser   *core.Backend
}

// roleToolsets holds the frozen per-role toolsets supplied to pkg/aletheia.
type roleToolsets struct {
	generator solver.Toolset
	verifier  solver.Toolset
	reviser   solver.Toolset
}

// buildRoleToolsets discovers the live registry tools once for one job and
// binds one delegation executor per role backend. Excluded names are filtered
// before any lookup so their lazy factories never run.
func buildRoleToolsets(source ToolSource, backends resolvedRoleBackends) (roleToolsets, error) {
	if source == nil {
		return roleToolsets{}, errors.New("aletheia role toolset requires an explicit tool source")
	}
	switch {
	case backends.generator == nil:
		return roleToolsets{}, errors.New("aletheia role toolset requires the resolved generator backend")
	case backends.verifier == nil:
		return roleToolsets{}, errors.New("aletheia role toolset requires the resolved verifier backend")
	case backends.reviser == nil:
		return roleToolsets{}, errors.New("aletheia role toolset requires the resolved reviser backend")
	}

	declarations, restricted := discoverRoleTools(source)
	if len(declarations) == 0 {
		return roleToolsets{}, nil
	}

	bind := func(backend *core.Backend) solver.Toolset {
		executor := delegatetask.NewExecutionExecutor(delegationParent(backend, declarations), restricted)
		return solver.Toolset{Tools: declarations, Executor: executor, Catalog: ""}
	}
	return roleToolsets{
		generator: bind(backends.generator),
		verifier:  bind(backends.verifier),
		reviser:   bind(backends.reviser),
	}, nil
}

// delegationParent builds the immutable delegation parent for one role's
// declarations and resolved backend.
func delegationParent(backend *core.Backend, tools []llms.Tool) delegatetask.Parent {
	return delegatetask.Parent{
		Tools:           tools,
		Backend:         backend,
		Sampling:        backend.GetScaledParameters(0),
		ReplayReasoning: true,
		Catalog:         "",
	}
}

func discoverRoleTools(source ToolSource) ([]llms.Tool, *restrictedExecutor) {
	log := logging.GetLogger().WithString("component", "aletheia")
	names := source.ListTools()
	declarations := make([]llms.Tool, 0, len(names))
	allowed := make(map[string]RoleTool, len(names))
	seen := make(map[string]struct{}, len(names))

	for _, name := range names {
		if isRoleExcluded(name) {
			continue
		}
		if _, duplicate := seen[name]; duplicate {
			log.WithString("tool", name).Warn("duplicate registered tool name skipped for Aletheia role toolset")
			continue
		}
		seen[name] = struct{}{}

		tool, err := source.GetTool(name)
		if err != nil || tool == nil {
			entry := log.WithString("tool", name)
			if err != nil {
				entry = entry.WithString("error_category", lightweight.SafeErrorCategory(err))
			}
			entry.Warn("registered tool could not be resolved for Aletheia role toolset; skipping")
			continue
		}
		if tool.Name() != name {
			log.WithString("tool", name).WithString("reason", "name_mismatch").Warn("registered tool name does not match its registry name; skipping")
			continue
		}
		schema := tool.GetOpenAISchema()
		if schema.Function == nil || schema.Type != "function" || schema.Function.Name != name {
			log.WithString("tool", name).WithString("reason", "invalid_schema").Warn("registered tool has an unusable function schema for Aletheia role toolset; skipping")
			continue
		}
		declarations = append(declarations, schema)
		allowed[name] = tool
	}
	return declarations, &restrictedExecutor{tools: allowed}
}

// restrictedExecutor enforces the declared role allowlist before dispatching
// to a registered tool and preserves raw string results.
type restrictedExecutor struct {
	tools map[string]RoleTool
}

var _ lightweight.ToolExecutor = (*restrictedExecutor)(nil)

func (e *restrictedExecutor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	if tc.FunctionCall == nil {
		return nil, errors.New("aletheia role tool call has no function name; call one of the declared tools with a valid argument object or continue locally")
	}
	name := tc.FunctionCall.Name
	tool, declared := e.tools[name]
	if !declared {
		logging.GetLogger().
			WithString("component", "aletheia").
			WithString("tool", name).
			Warn("rejected undeclared tool call from Aletheia role")
		return nil, fmt.Errorf(
			"tool %q is not available to this Aletheia role; call only the tools declared in this request or continue locally",
			name,
		)
	}
	result, err := tool.Call(ctx, tc.FunctionCall.Arguments)
	return result, err
}
