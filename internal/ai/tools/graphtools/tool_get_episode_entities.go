package graphtools

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/google/uuid"
	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// maxEpisodeUUIDBatch is the fixed per-call episode batch bound, checked on
// the raw element count before duplicates collapse. It matches the default
// episode hard cap and is deliberately not configurable.
const maxEpisodeUUIDBatch = 50

const getEpisodeEntitiesDescription = `Return entities mentioned by, and facts associated with, episode UUIDs in this chat's graph memory. Shared records can appear; association does not mean an episode created them exclusively. Missing episodes are omitted. Results are bounded and may be truncated.`

var getEpisodeEntitiesParameters = map[string]any{
	"type": "object",
	"properties": map[string]any{
		"episode_uuids": map[string]any{
			"type":     "array",
			"minItems": 1,
			"maxItems": maxEpisodeUUIDBatch,
			"items": map[string]any{
				"type":   "string",
				"format": "uuid",
			},
			// No "description" on this property: the pinned schema literal
			// omits it, and byte-fidelity pins exactness here.
		},
	},
	"required":             []string{"episode_uuids"},
	"additionalProperties": false,
}

func getEpisodeEntitiesDeclaration() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        ToolNameGetEpisodeEntities,
			Description: getEpisodeEntitiesDescription,
			Parameters:  getEpisodeEntitiesParameters,
		},
	}
}

// EpisodeEntityReader is the get_episode_entities seam: service admission
// (drain set, dual-context cancellation), the scoped engine lookup, and
// honest failure propagation live behind it, exactly as EdgeDeleter and
// TripletAdder hide theirs. episodeUUIDs is the canonical, deduplicated,
// ascending-sorted input list; the result crosses verbatim from the
// engine's batch lookup (missing/cross-chat episodes already omitted).
// Satisfied by *memory.Service.
type EpisodeEntityReader interface {
	GetEpisodeEntities(ctx context.Context, chatID int64, episodeUUIDs []string) (graphmemory.EpisodeContents, error)
}

// episodeEntitiesArgs is the validated input: canonical lowercase UUID
// strings, duplicates removed, sorted ascending. requested_episodes is
// len(episodeUUIDs).
type episodeEntitiesArgs struct {
	episodeUUIDs []string
}

// parseEpisodeEntitiesArgs validates the raw cap, one JSON object, the
// allowed key set, requiredness, element types, nulls, blanks, UUID
// syntax, and the fixed batch bound, in that order, all before any seam
// call. Canonicalization collapses case/urn variants onto one form;
// dedup and the ascending sort happen here so the seam sees one shape.
func parseEpisodeEntitiesArgs(input string, limits config.GraphMemoryToolLimitsConfig) (episodeEntitiesArgs, string) {
	raw, reason := parseToolObject(input, limits.MaxRawArgsBytes)
	if reason != "" {
		return episodeEntitiesArgs{}, reason
	}
	for key := range raw {
		switch key {
		case "episode_uuids":
		default:
			return episodeEntitiesArgs{}, fmt.Sprintf(
				"unknown argument %q; the only allowed argument is episode_uuids", key)
		}
	}
	field, present := raw["episode_uuids"]
	if !present {
		return episodeEntitiesArgs{}, fmt.Sprintf(
			"episode_uuids is required: pass 1 to %d episode UUIDs in canonical form, as returned by get_episodes", maxEpisodeUUIDBatch)
	}
	if isJSONNull(field) {
		return episodeEntitiesArgs{}, fmt.Sprintf(
			"episode_uuids must be an array of UUID strings, not null; pass 1 to %d episode UUIDs in canonical form", maxEpisodeUUIDBatch)
	}
	var elements []json.RawMessage
	if err := json.Unmarshal(field, &elements); err != nil {
		return episodeEntitiesArgs{}, fmt.Sprintf(
			"episode_uuids must be an array of UUID strings; pass 1 to %d episode UUIDs in canonical form", maxEpisodeUUIDBatch)
	}
	if len(elements) == 0 {
		return episodeEntitiesArgs{}, fmt.Sprintf(
			"episode_uuids must contain at least one episode UUID; pass 1 to %d episode UUIDs in canonical form", maxEpisodeUUIDBatch)
	}
	if len(elements) > maxEpisodeUUIDBatch {
		return episodeEntitiesArgs{}, fmt.Sprintf(
			"episode_uuids contains %d elements, above the fixed limit of %d; request at most %d episode UUIDs per call",
			len(elements), maxEpisodeUUIDBatch, maxEpisodeUUIDBatch)
	}
	seen := make(map[string]struct{}, len(elements))
	uuids := make([]string, 0, len(elements))
	for i, element := range elements {
		if isJSONNull(element) {
			return episodeEntitiesArgs{}, fmt.Sprintf(
				"episode_uuids[%d] must be a UUID string, not null; pass episode UUIDs in canonical form exactly as returned by get_episodes", i)
		}
		var text string
		if err := json.Unmarshal(element, &text); err != nil {
			return episodeEntitiesArgs{}, fmt.Sprintf(
				"episode_uuids[%d] must be a UUID string; pass episode UUIDs in canonical form exactly as returned by get_episodes", i)
		}
		parsed, err := uuid.Parse(text)
		if err != nil {
			return episodeEntitiesArgs{}, fmt.Sprintf(
				"episode_uuids[%d] %q is not a UUID; pass episode UUIDs in canonical form exactly as returned by get_episodes, for example 123e4567-e89b-12d3-a456-426614174000",
				i, boundedEcho(text, 64))
		}
		canonical := parsed.String()
		if _, dup := seen[canonical]; !dup {
			seen[canonical] = struct{}{}
			uuids = append(uuids, canonical)
		}
	}
	slices.Sort(uuids)
	return episodeEntitiesArgs{episodeUUIDs: uuids}, ""
}

// GetEpisodeEntitiesTool reads episode associations behind the read seam.
type GetEpisodeEntitiesTool struct {
	reader EpisodeEntityReader
	limits config.GraphMemoryToolLimitsConfig
	caps   ResultCaps
}

// NewGetEpisodeEntitiesTool binds the read seam, the input caps, and the
// shared output caps.
func NewGetEpisodeEntitiesTool(reader EpisodeEntityReader, limits config.GraphMemoryToolLimitsConfig, caps ResultCaps) *GetEpisodeEntitiesTool {
	return &GetEpisodeEntitiesTool{reader: reader, limits: limits, caps: caps}
}

func (t *GetEpisodeEntitiesTool) Name() string        { return ToolNameGetEpisodeEntities }
func (t *GetEpisodeEntitiesTool) Description() string { return getEpisodeEntitiesDescription }

func (t *GetEpisodeEntitiesTool) GetOpenAISchema() llms.Tool { return getEpisodeEntitiesDeclaration() }

// ValidateParameters always succeeds: strict validation lives in Call,
// where rejections can carry actionable wording.
func (t *GetEpisodeEntitiesTool) ValidateParameters(_ map[string]any) error { return nil }

func (t *GetEpisodeEntitiesTool) HasRequestScopedState() bool { return false }

// Call guards the scope, validates and canonicalizes the batch, then
// delegates to the read seam with the trusted chat ID and the caller
// context unchanged (the service owns admission and derives the operation
// context, exactly as the edge-deletion seam does). This body owns the
// envelope population and its bounded encoding. Failed lookups surface as
// sanitized self-contained errors; an omitted episode is NOT an error,
// so only genuine backend failures reach this path.
func (t *GetEpisodeEntitiesTool) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	scope, err := requireMainScope(ctx, t.Name())
	if err != nil {
		logToolFailure(ctx, t.Name(), err)
		return "", err
	}
	args, reason := parseEpisodeEntitiesArgs(input, t.limits)
	if reason != "" {
		// The returned rejection may echo a bounded slice of the rejected
		// element for the model's benefit; the log carries the classified
		// cause only, never the submitted UUID batch.
		logToolFailure(ctx, t.Name(), errors.New("get_episode_entities failed argument validation"))
		return "", fmt.Errorf("get_episode_entities failed argument validation: %s", reason)
	}
	contents, err := t.reader.GetEpisodeEntities(ctx, scope.chatID, args.episodeUUIDs)
	if err != nil {
		// Seam text carries engine/driver output of unbounded length with
		// arbitrary bytes, so the detail is bounded through the shared
		// sanitizer before it reaches the model; operation name and
		// guidance stay outside the sanitized span.
		callErr := fmt.Errorf("get_episode_entities failed: %s. If the message names a transient condition, retry shortly; otherwise report it to the user", memory.SanitizeErrorText(err.Error()))
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	}
	env := buildEpisodeEntitiesEnvelope(contents, len(args.episodeUUIDs), t.caps)
	encoded, err := envelope.EncodeUnderBudget(&env, t.caps.ResultBudgetBytes)
	if err != nil {
		callErr := fmt.Errorf("get_episode_entities cannot encode its result envelope: %w", err)
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	}
	callResult = classifyEpisodeEntitiesResult(string(encoded))
	return string(encoded), nil
}

// buildEpisodeEntitiesEnvelope assembles the read envelope from the
// engine's typed result: requested_episodes is the canonical INPUT count;
// nodes and edges are sorted ascending by UUID, then capped (any drop sets
// truncated); endpoint names hydrate from the result's own full node set
// with name_missing for endpoints it does not contain. Support arrays are
// cloned verbatim, including synthetic episode UUIDs that resolve to no
// episode. Historical (invalidated) edges are included: this is an
// association lookup with no current-fact filter.
func buildEpisodeEntitiesEnvelope(contents graphmemory.EpisodeContents, requested int, caps ResultCaps) envelope.EpisodeEntitiesEnvelope {
	// The name map spans the FULL engine node set, not the capped output:
	// a node dropped by the cap must not fake name_missing on an edge
	// endpoint the engine actually resolved.
	names := make(map[string]string, len(contents.Nodes))
	for _, node := range contents.Nodes {
		names[node.UUID] = node.Name
	}

	nodes := make([]envelope.NodeResult, 0, len(contents.Nodes))
	for _, node := range contents.Nodes {
		nodes = append(nodes, episodeEntitiesNodeDescriptor(node))
	}
	slices.SortFunc(nodes, func(a, b envelope.NodeResult) int { return cmp.Compare(a.UUID, b.UUID) })
	truncated := false
	if len(nodes) > caps.NodeCap {
		nodes = slices.Clip(nodes[:caps.NodeCap])
		truncated = true
	}

	edges := make([]envelope.FactResult, 0, len(contents.Edges))
	for _, edge := range contents.Edges {
		edges = append(edges, episodeEntitiesFactDescriptor(edge, names))
	}
	slices.SortFunc(edges, func(a, b envelope.FactResult) int { return cmp.Compare(a.UUID, b.UUID) })
	if len(edges) > caps.FactsCap {
		edges = slices.Clip(edges[:caps.FactsCap])
		truncated = true
	}

	return envelope.EpisodeEntitiesEnvelope{
		RequestedEpisodes: requested,
		Nodes:             nodes,
		Edges:             edges,
		Truncated:         truncated,
	}
}

// episodeEntitiesNodeDescriptor converts one stored node using the shared
// node descriptor convention: labels joined into the type field.
func episodeEntitiesNodeDescriptor(node models.EntityNode) envelope.NodeResult {
	return envelope.NodeResult{
		UUID:    node.UUID,
		Name:    node.Name,
		Type:    strings.Join(node.Labels, ","),
		Summary: node.Summary,
	}
}

// episodeEntitiesFactDescriptor converts one stored edge into a fact
// descriptor; endpoint names hydrate from the provided name map and a
// missing name keeps the UUID with the missing-name indicator.
func episodeEntitiesFactDescriptor(edge models.EntityEdge, names map[string]string) envelope.FactResult {
	return envelope.FactResult{
		UUID:       edge.UUID,
		Name:       edge.Name,
		Text:       edge.Fact,
		Episodes:   slices.Clone(edge.Episodes),
		ValidAt:    episodeEntitiesOptionalTime(edge.ValidAt),
		InvalidAt:  episodeEntitiesOptionalTime(edge.InvalidAt),
		SourceUUID: edge.SourceNodeUUID,
		TargetUUID: edge.TargetNodeUUID,
		Source:     episodeEntitiesEndpointFor(names, edge.SourceNodeUUID),
		Target:     episodeEntitiesEndpointFor(names, edge.TargetNodeUUID),
	}
}

// episodeEntitiesEndpointFor renders one endpoint: a known node keeps its
// name; an endpoint absent from the result's node set keeps its UUID and
// carries the missing-name indicator. No second lookup ever runs.
func episodeEntitiesEndpointFor(names map[string]string, uuid string) envelope.FactEndpoint {
	if name, ok := names[uuid]; ok {
		return envelope.FactEndpoint{UUID: uuid, Name: name}
	}
	return envelope.FactEndpoint{UUID: uuid, NameMissing: true}
}

// episodeEntitiesOptionalTime renders an optional stored timestamp as
// RFC3339 UTC; an unset bound is the empty string, which the descriptor's
// omitempty then omits entirely.
func episodeEntitiesOptionalTime(t *time.Time) string {
	if t == nil {
		return ""
	}
	return t.UTC().Format(time.RFC3339)
}

// episodeEntitiesEnvelopeMeta carries just the record counts for metric
// classification; the full population contract stays above.
type episodeEntitiesEnvelopeMeta struct {
	Nodes []json.RawMessage `json:"nodes"`
	Edges []json.RawMessage `json:"edges"`
}

// classifyEpisodeEntitiesResult maps a nil-error exit onto the shared
// metric vocabulary: records present is "results", both arrays empty is
// "no_results", an undecodable envelope keeps the universal error value.
func classifyEpisodeEntitiesResult(out string) metrics.ToolResult {
	var env episodeEntitiesEnvelopeMeta
	if err := json.Unmarshal([]byte(out), &env); err != nil {
		return metrics.ToolResultError
	}
	if len(env.Nodes) == 0 && len(env.Edges) == 0 {
		return resultNoResults
	}
	return resultResults
}
