// Package graphtools implements the model-facing graph-memory tools:
// durable episode admission (add_memory), three reads over the chat's
// graph memory (search_nodes, search_memory_facts, get_episodes), and
// single-edge and single-node deletion (delete_entity_edge,
// delete_entity_node). Every Call guards on an
// explicitly present trusted execution scope plus a trusted nonzero chat ID
// and validates raw arguments strictly before any memory seam runs.
package graphtools

import (
	"context"
	"fmt"
	"slices"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// Canonical tool names; provider filters and tests reference these
// constants so no string can drift.
const (
	ToolNameAddMemory          = "add_memory"
	ToolNameSearchNodes        = "search_nodes"
	ToolNameSearchMemoryFacts  = "search_memory_facts"
	ToolNameGetEpisodes        = "get_episodes"
	ToolNameDeleteEntityEdge   = "delete_entity_edge"
	ToolNameGetEpisodeEntities = "get_episode_entities"
	ToolNameDeleteEpisode      = "delete_episode"
	ToolNameAddTriplet         = "add_triplet"
	ToolNameDeleteEntityNode   = "delete_entity_node"
)

// ToolNames returns the canonical graph-tool names in registration order.
func ToolNames() []string {
	return []string{
		ToolNameAddMemory,
		ToolNameSearchNodes,
		ToolNameSearchMemoryFacts,
		ToolNameGetEpisodes,
		ToolNameDeleteEntityEdge,
		ToolNameGetEpisodeEntities,
		ToolNameDeleteEpisode,
		ToolNameAddTriplet,
		ToolNameDeleteEntityNode,
	}
}

// WithoutGraphTools returns a copy of excluded with every graph tool name
// removed, preserving the order of the remaining names. The result never
// aliases the input.
func WithoutGraphTools(excluded []string) []string {
	graphToolNames := ToolNames()
	isGraphTool := func(name string) bool { return slices.Contains(graphToolNames, name) }
	return slices.DeleteFunc(slices.Clone(excluded), isGraphTool)
}

// Tool is the registration surface every graph tool implements: exactly
// the six methods the tool executor requires, closed over stdlib and
// langchaingo types only. The parent tools package references this
// package's names for provider filtering, so this package must not import
// it; a Tool value is structurally assignable at the executor's
// registration parameter because the method sets are identical.
type Tool interface {
	Name() string
	Description() string
	Call(ctx context.Context, input string) (string, error)
	GetOpenAISchema() llms.Tool
	ValidateParameters(params map[string]any) error
	HasRequestScopedState() bool
}

// RegisterFunc receives each constructed tool; the router binds the live
// executor: graphtools.RegisterTools(func(tool graphtools.Tool) error {
// return executor.RegisterTool(tool) }, deps).
type RegisterFunc func(tool Tool) error

// NodeSearcher is the search_nodes seam: everything behind it (recipe
// clone, envelope, result budget) is the shaping layer's.
type NodeSearcher interface {
	SearchNodes(ctx context.Context, group, query string) (string, error)
}

// FactSearcher is the search_memory_facts seam. temporal is the
// boundary-validated temporal argument group; nil or an all-zero group
// means no temporal arguments were supplied (today's default behavior).
// Presence is per-field: a nil instant pointer means that bound was not
// supplied, and IncludeInvalidated is read by value — branch on the
// fields, never on pointer non-nilness, because the tool always passes
// a non-nil group, so an all-zero group is the not-supplied state.
type FactSearcher interface {
	SearchMemoryFacts(ctx context.Context, group, query string, temporal *memory.FactSearchTemporal) (string, error)
}

// EpisodeLister is the get_episodes seam. limit is the raw requested
// limit: nil means absent (the shaper applies the default), and present
// values cross unclamped so the shaper can report truncation honestly.
// window is the boundary-validated reference-time window group; nil or
// an all-nil group means no window bounds (today's default behavior).
// Presence is per-field: branch on Before/After, never on pointer
// non-nilness — the tool always passes a non-nil group.
type EpisodeLister interface {
	ListEpisodes(ctx context.Context, group string, limit *int, window *memory.EpisodeWindow) (string, error)
}

// EdgeDeleter is the delete_entity_edge seam: gate acquisition,
// blocked-chat refusal, and unknown-outcome construction live behind it;
// the return is the deleted count.
type EdgeDeleter interface {
	DeleteEntityEdge(ctx context.Context, chatID int64, edgeUUID string) (int, error)
}

// NodeDeleter is the delete_entity_node seam: gate acquisition, blocked-chat
// refusal, the engine refusal checks, and unknown-outcome construction live
// behind it; the return is the observed deleted count. Satisfied by
// *memory.Service.
type NodeDeleter interface {
	DeleteEntityNode(ctx context.Context, chatID int64, nodeUUID string) (int, error)
}

// ToolLifecycle is the read-drain admission surface: BeginCall admits one
// tool caller (fails fast once the service is closing), EndCall releases
// it, and OpContext exposes the service operation context that close
// cancels at drain-grace expiry. Read calls bracket with BeginCall/EndCall
// so in-flight reads enter the service drain set, and derive the context
// handed to their seam from both the caller context and OpContext so the
// grace-expiry cancellation reaches a blocked read. Satisfied by
// *memory.Service.
type ToolLifecycle interface {
	BeginCall() error
	EndCall()
	OpContext() context.Context
}

// EpisodeLimits carries the get_episodes default and hard cap; the shaper
// applies both, registration only proves they were wired.
type EpisodeLimits struct {
	Default int
	Max     int
}

// Deps binds the memory-service seams and effective limits the tools
// use after their guards and argument validation pass. Submitter is the
// memory service in production: its Submit carries close-time admission
// (drain-set counting) and blocked-chat refusal ahead of the journal
// admission transaction.
type Deps struct {
	Submitter           memory.EpisodeSubmitter
	Lifecycle           ToolLifecycle
	NodeSearcher        NodeSearcher
	FactSearcher        FactSearcher
	EpisodeLister       EpisodeLister
	EdgeDeleter         EdgeDeleter
	NodeDeleter         NodeDeleter
	EpisodeEntityReader EpisodeEntityReader
	EpisodeDeleter      EpisodeDeleter
	TripletAdder        TripletAdder
	ResultCaps          ResultCaps
	Limits              config.GraphMemoryToolLimitsConfig
	EpisodeLimits       EpisodeLimits
}

// validate rejects any nil seam or non-positive limit, naming the field.
// There is deliberately no zero-value fallback: an unset dep means broken
// wiring and must fail construction loudly.
func (d Deps) validate() error {
	if d.Submitter == nil {
		return fmt.Errorf("graphtools deps are incomplete: Submitter is nil; bind the memory service so add_memory admission carries close-time and blocked-chat refusal")
	}
	if d.Lifecycle == nil {
		return fmt.Errorf("graphtools deps are incomplete: Lifecycle is nil; bind the memory service so read calls join its drain set")
	}
	if d.NodeSearcher == nil {
		return fmt.Errorf("graphtools deps are incomplete: NodeSearcher is nil; bind the search_nodes seam before registering the graph tools")
	}
	if d.FactSearcher == nil {
		return fmt.Errorf("graphtools deps are incomplete: FactSearcher is nil; bind the search_memory_facts seam before registering the graph tools")
	}
	if d.EpisodeLister == nil {
		return fmt.Errorf("graphtools deps are incomplete: EpisodeLister is nil; bind the get_episodes seam before registering the graph tools")
	}
	if d.EdgeDeleter == nil {
		return fmt.Errorf("graphtools deps are incomplete: EdgeDeleter is nil; bind the delete_entity_edge seam before registering the graph tools")
	}
	if d.NodeDeleter == nil {
		return fmt.Errorf("graphtools deps are incomplete: NodeDeleter is nil; bind the delete_entity_node seam before registering the graph tools")
	}
	if d.EpisodeEntityReader == nil {
		return fmt.Errorf("graphtools deps are incomplete: EpisodeEntityReader is nil; bind the memory service so get_episode_entities admission and the scoped lookup are wired before registering the graph tools")
	}
	if d.EpisodeDeleter == nil {
		return fmt.Errorf("graphtools deps are incomplete: EpisodeDeleter is nil; bind the delete_episode seam before registering the graph tools")
	}
	if d.TripletAdder == nil {
		return fmt.Errorf("graphtools deps are incomplete: TripletAdder is nil; bind the memory service so add_triplet admission carries gate and preflight refusal")
	}
	for _, n := range []struct {
		field string
		value int
	}{
		{"Limits.MaxRawArgsBytes", d.Limits.MaxRawArgsBytes},
		{"Limits.MaxNameBytes", d.Limits.MaxNameBytes},
		{"Limits.MaxTextBytes", d.Limits.MaxTextBytes},
		{"Limits.MaxSourceDescriptionBytes", d.Limits.MaxSourceDescriptionBytes},
		{"Limits.MaxQueryBytes", d.Limits.MaxQueryBytes},
		{"EpisodeLimits.Default", d.EpisodeLimits.Default},
		{"EpisodeLimits.Max", d.EpisodeLimits.Max},
		{"ResultCaps.NodeCap", d.ResultCaps.NodeCap},
		{"ResultCaps.FactsCap", d.ResultCaps.FactsCap},
		{"ResultCaps.ResultBudgetBytes", d.ResultCaps.ResultBudgetBytes},
	} {
		if n.value <= 0 {
			return fmt.Errorf("graphtools deps are incomplete: %s must be positive, got %d; fix the graphmemory configuration wiring before registering the graph tools", n.field, n.value)
		}
	}
	return nil
}

// RegisterTools constructs all tools and registers each eagerly
// through register in canonical order.
func RegisterTools(register RegisterFunc, deps Deps) error {
	if register == nil {
		return fmt.Errorf("graphtools registration requires a non-nil register function bound to the live tool executor")
	}
	if err := deps.validate(); err != nil {
		return err
	}
	tools := []Tool{
		NewAddMemoryTool(deps.Submitter, deps.Limits),
		NewSearchNodesTool(deps.Lifecycle, deps.NodeSearcher, deps.Limits),
		NewSearchMemoryFactsTool(deps.Lifecycle, deps.FactSearcher, deps.Limits),
		NewGetEpisodesTool(deps.Lifecycle, deps.EpisodeLister, deps.Limits),
		NewDeleteEntityEdgeTool(deps.EdgeDeleter, deps.Limits),
		NewGetEpisodeEntitiesTool(deps.EpisodeEntityReader, deps.Limits, deps.ResultCaps),
		NewDeleteEpisodeTool(deps.EpisodeDeleter, deps.Limits, deps.ResultCaps),
		NewAddTripletTool(deps.TripletAdder, deps.Limits, deps.ResultCaps),
		NewDeleteEntityNodeTool(deps.NodeDeleter, deps.Limits),
	}
	for _, tool := range tools {
		if err := register(tool); err != nil {
			return fmt.Errorf("failed to register graph tool %s: %s", tool.Name(), err.Error())
		}
	}
	return nil
}
