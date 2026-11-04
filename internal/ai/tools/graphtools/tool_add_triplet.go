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
	"github.com/hornwind/tg-harness/pkg/logging"
)

// addTripletDescription states mechanics, caps, result shape, and honest
// outcome semantics only: the synchronous uncertainty of a non-journaled
// mutation is spelled out so the model inspects before retrying.
const addTripletDescription = `Add a fact between two named entities in this chat's graph memory without creating an episode. Optional node UUIDs refer to existing entities in this chat; their stored names are retained. Entity resolution, embeddings, fact deduplication, date inference, and contradiction invalidation may use inference and can update existing facts. The returned IDs are the actual resolved records. This synchronous operation is not journaled; a partial or unknown result must be inspected before retry.`

// addTripletParameters is the flat argument schema: four required strings,
// two optional canonical UUIDs, no other keys. Property shapes carry no
// per-property descriptions because the pinned schema declares none.
var addTripletParameters = map[string]any{
	"type": "object",
	"properties": map[string]any{
		"source_node_name": map[string]any{"type": "string"},
		"edge_name":        map[string]any{"type": "string"},
		"fact":             map[string]any{"type": "string"},
		"target_node_name": map[string]any{"type": "string"},
		"source_node_uuid": map[string]any{"type": "string", "format": "uuid"},
		"target_node_uuid": map[string]any{"type": "string", "format": "uuid"},
	},
	"required":             []string{"source_node_name", "edge_name", "fact", "target_node_name"},
	"additionalProperties": false,
}

func addTripletDeclaration() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        ToolNameAddTriplet,
			Description: addTripletDescription,
			Parameters:  addTripletParameters,
		},
	}
}

// TripletAdder is the add_triplet seam: admission, the per-chat mutation
// gate, strict supplied-UUID preflight, the engine call, and unknown-outcome
// sentinel routing live behind it. Satisfied by *memory.Service.
type TripletAdder interface {
	AddTriplet(ctx context.Context, chatID int64, req memory.TripletRequest) (graphmemory.ScopedTripletResult, error)
}

// ResultCaps are the output-side bounds the envelope assembler applies:
// node/fact record caps and the shared encoded-result budget. Input byte
// caps stay in Limits; these cap what comes back.
type ResultCaps struct {
	NodeCap           int
	FactsCap          int
	ResultBudgetBytes int
}

// tripletArgs is the validated add_triplet input.
type tripletArgs struct {
	sourceName     string
	edgeName       string
	fact           string
	targetName     string
	sourceNodeUUID string // canonical, empty means absent
	targetNodeUUID string // canonical, empty means absent
}

// parseTripletArgs validates add_triplet input: the raw cap, the allowed
// key set, four required non-blank bounded strings, and optional strictly
// canonical UUIDs. Absent and null are different inputs for the UUIDs:
// absent stays empty, null is invalid.
func parseTripletArgs(input string, limits config.GraphMemoryToolLimitsConfig) (tripletArgs, string) {
	raw, reason := parseToolObject(input, limits.MaxRawArgsBytes)
	if reason != "" {
		return tripletArgs{}, reason
	}
	for key := range raw {
		switch key {
		case "source_node_name", "edge_name", "fact", "target_node_name", "source_node_uuid", "target_node_uuid":
		default:
			return tripletArgs{}, fmt.Sprintf(
				"unknown argument %q; allowed arguments are source_node_name, edge_name, fact, target_node_name, source_node_uuid, and target_node_uuid", key,
			)
		}
	}

	var args tripletArgs
	for _, field := range []struct {
		key   string
		what  string
		cap   int
		value *string
	}{
		{"source_node_name", "the source entity name", limits.MaxNameBytes, &args.sourceName},
		{"edge_name", "the relationship name", limits.MaxNameBytes, &args.edgeName},
		{"fact", "the fact text", limits.MaxTextBytes, &args.fact},
		{"target_node_name", "the target entity name", limits.MaxNameBytes, &args.targetName},
	} {
		value, present, reason := decodeStringArg(raw, field.key, field.what, field.cap, blankRejected)
		if !present {
			return tripletArgs{}, fmt.Sprintf(
				"%s is required: pass %s of at most %d UTF-8 bytes", field.key, field.what, field.cap)
		}
		if reason != "" {
			return tripletArgs{}, reason
		}
		*field.value = value
	}

	sourceUUID, reason := parseOptionalUUIDArg(raw, "source_node_uuid")
	if reason != "" {
		return tripletArgs{}, reason
	}
	args.sourceNodeUUID = sourceUUID
	targetUUID, reason := parseOptionalUUIDArg(raw, "target_node_uuid")
	if reason != "" {
		return tripletArgs{}, reason
	}
	args.targetNodeUUID = targetUUID
	return args, ""
}

// parseOptionalUUIDArg decodes one optional endpoint UUID. An absent field
// stays empty so the engine resolves or creates the entity by name; every
// present value must be a parseable UUID, canonicalized so case, braced,
// and urn spellings of one UUID behave identically on retry.
func parseOptionalUUIDArg(raw map[string]json.RawMessage, key string) (string, string) {
	field, ok := raw[key]
	if !ok {
		return "", ""
	}
	if isJSONNull(field) {
		return "", fmt.Sprintf(
			"%s must be a string, not null; pass the canonical UUID of an existing entity in this chat, or omit it to create or resolve the entity by name", key)
	}
	var text string
	if err := json.Unmarshal(field, &text); err != nil {
		return "", fmt.Sprintf(
			"%s must be a string; pass the canonical UUID of an existing entity in this chat, or omit it to create or resolve the entity by name", key)
	}
	parsed, err := uuid.Parse(text)
	if err != nil {
		return "", fmt.Sprintf(
			"%s %q is not a UUID; pass a canonical UUID returned by search_nodes in this chat, or omit it to create or resolve the entity by name",
			key, boundedEcho(text, 64))
	}
	return parsed.String(), ""
}

// AddTripletTool writes one episode-less fact behind the TripletAdder seam.
type AddTripletTool struct {
	adder  TripletAdder
	limits config.GraphMemoryToolLimitsConfig
	caps   ResultCaps
}

// NewAddTripletTool binds the triplet seam, the input caps, and the
// output caps.
func NewAddTripletTool(adder TripletAdder, limits config.GraphMemoryToolLimitsConfig, caps ResultCaps) *AddTripletTool {
	return &AddTripletTool{adder: adder, limits: limits, caps: caps}
}

func (t *AddTripletTool) Name() string        { return ToolNameAddTriplet }
func (t *AddTripletTool) Description() string { return addTripletDescription }

func (t *AddTripletTool) GetOpenAISchema() llms.Tool { return addTripletDeclaration() }

// ValidateParameters always succeeds: strict validation lives in Call,
// where rejections can carry actionable wording.
func (t *AddTripletTool) ValidateParameters(_ map[string]any) error { return nil }

func (t *AddTripletTool) HasRequestScopedState() bool { return false }

// Call guards the scope, validates and canonicalizes the arguments, then
// delegates to the triplet seam with the trusted chat ID. The seam owns
// admission, gate, and preflight; this body owns the error mapping and the
// completion envelope. Unknown outcomes never carry counts and never
// advise an automatic retry.
func (t *AddTripletTool) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	log := logging.GetLogger().
		WithString("component", "graphtools").
		WithString("tool", t.Name())

	scope, err := requireMainScope(ctx, t.Name())
	if err != nil {
		logToolFailure(ctx, t.Name(), err)
		return "", err
	}
	args, reason := parseTripletArgs(input, t.limits)
	if reason != "" {
		// The returned rejection may echo a bounded slice of the rejected
		// argument for the model's benefit; the log carries the classified
		// cause only, never the submitted names or fact text.
		logToolFailure(ctx, t.Name(), errors.New("add_triplet failed argument validation"))
		return "", fmt.Errorf("add_triplet failed argument validation: %s", reason)
	}
	res, err := t.adder.AddTriplet(ctx, scope.chatID, memory.TripletRequest{
		SourceNodeName: args.sourceName,
		EdgeName:       args.edgeName,
		Fact:           args.fact,
		TargetNodeName: args.targetName,
		SourceNodeUUID: args.sourceNodeUUID,
		TargetNodeUUID: args.targetNodeUUID,
	})
	if err != nil {
		if errors.Is(err, memory.ErrAddTripletUnknownOutcome) {
			// Unlike edge deletion, a triplet retry is not idempotent: a
			// blind retry can store a duplicate or contradicting fact, so
			// the wording must demand inspection and never bless a retry.
			// The seam returns a zero-valued result unless it resolved the
			// fact before the outcome turned unknown; the resolved UUID
			// reaches the error and the outcome log only when known, and
			// the cause span is bounded at this boundary whatever the
			// seam did to it.
			factSpan := ""
			outcomeLog := log.WithInt64("chat_id", scope.chatID).
				WithString("outcome", "partial-or-unknown")
			if res.EdgeUUID != "" {
				factSpan = fmt.Sprintf(" for fact %s", res.EdgeUUID)
				outcomeLog = outcomeLog.WithString("edge_uuid", res.EdgeUUID)
			}
			outcomeLog.Warn("add_triplet outcome")
			callErr := fmt.Errorf(
				"add_triplet failed with an unknown outcome%s: the fact may be fully or partially stored (cause: %s). Inspect the graph with search_memory_facts before retrying: a blind retry can store a duplicate or contradicting fact",
				factSpan, memory.SanitizeErrorText(err.Error()))
			logToolFailure(ctx, t.Name(), callErr)
			return "", callErr
		}
		callErr := fmt.Errorf("add_triplet was refused before any graph write was attempted: %w", err)
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	}
	env, err := buildTripletEnvelope(res, t.caps)
	if err != nil {
		logToolFailure(ctx, t.Name(), err)
		return "", err
	}
	encoded, err := envelope.EncodeUnderBudget(&env, t.caps.ResultBudgetBytes)
	if err != nil {
		callErr := fmt.Errorf("add_triplet cannot encode its result envelope: %w", err)
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	}
	callResult = resultCompleted
	log.WithInt64("chat_id", scope.chatID).
		WithString("edge_uuid", res.EdgeUUID).
		WithString("source_node_uuid", res.SourceNodeUUID).
		WithString("target_node_uuid", res.TargetNodeUUID).
		WithString("outcome", string(res.Outcome)).
		WithInt("nodes_saved", res.NodesSaved).
		WithInt("edges_saved", res.EdgesSaved).
		WithBool("truncated", env.Truncated).
		Info("add_triplet outcome")
	return string(encoded), nil
}

// buildTripletEnvelope assembles the completion envelope from the engine's
// typed result. Principal fields and counts come from the result itself, so
// a reverse-orientation dedup is reported through the retained edge's own
// endpoints. Nodes are deduplicated and sorted by UUID; edges carry the
// resolved fact first, then the remaining edges sorted and deduplicated by
// UUID. Caps drop trailing whole records after sorting and set Truncated.
func buildTripletEnvelope(res graphmemory.ScopedTripletResult, caps ResultCaps) (envelope.TripletEnvelope, error) {
	if res.Outcome != graphmemory.OutcomeCompleted {
		return envelope.TripletEnvelope{}, fmt.Errorf(
			"add_triplet cannot report a result: the engine returned the outcome %q without an error, which breaks the completion contract; treat the fact as possibly stored and inspect the graph with search_memory_facts before retrying",
			res.Outcome)
	}
	if len(res.Edges) == 0 {
		return envelope.TripletEnvelope{}, fmt.Errorf(
			"add_triplet cannot report a result: the engine confirmed completion but returned no retained edge, so the resolved fact UUID is unknowable from this response; inspect the graph with search_memory_facts before retrying")
	}

	// Node records: deduplicate by UUID, sort ascending, then keep the
	// first NodeCap records so the cap drops by UUID order, not input
	// order. Endpoint names hydrate from the surviving records only, so a
	// node dropped by the cap reports name_missing rather than a name the
	// envelope no longer carries.
	seenNodes := make(map[string]struct{}, len(res.Nodes))
	nodes := make([]envelope.NodeResult, 0, len(res.Nodes))
	for _, node := range res.Nodes {
		if _, dup := seenNodes[node.UUID]; dup {
			continue
		}
		seenNodes[node.UUID] = struct{}{}
		nodes = append(nodes, tripletNodeDescriptor(node))
	}
	slices.SortFunc(nodes, func(a, b envelope.NodeResult) int { return cmp.Compare(a.UUID, b.UUID) })
	truncated := false
	if len(nodes) > caps.NodeCap {
		nodes = nodes[:caps.NodeCap]
		nodes = slices.Clip(nodes)
		truncated = true
	}
	names := make(map[string]string, len(nodes))
	for _, node := range nodes {
		names[node.UUID] = node.Name
	}

	// Fact records: the retained fact leads every ordering so the budget
	// codec's trailing removal keeps it longest; the remaining changed or
	// invalidated edges follow, deduplicated by UUID and sorted ascending.
	retained := res.Edges[0]
	edges := make([]envelope.FactResult, 0, min(caps.FactsCap, len(res.Edges)))
	edges = append(edges, tripletFactDescriptor(retained, names))
	includedEdges := map[string]struct{}{retained.UUID: {}}
	rest := make([]models.EntityEdge, 0, len(res.Edges)-1)
	for _, edge := range res.Edges[1:] {
		if _, dup := includedEdges[edge.UUID]; dup {
			continue
		}
		includedEdges[edge.UUID] = struct{}{}
		rest = append(rest, edge)
	}
	slices.SortFunc(rest, func(a, b models.EntityEdge) int { return cmp.Compare(a.UUID, b.UUID) })
	for _, edge := range rest {
		if len(edges) == caps.FactsCap {
			truncated = true
			break
		}
		edges = append(edges, tripletFactDescriptor(edge, names))
	}

	return envelope.TripletEnvelope{
		Outcome:        string(res.Outcome),
		SourceNodeUUID: res.SourceNodeUUID,
		TargetNodeUUID: res.TargetNodeUUID,
		EdgeUUID:       res.EdgeUUID,
		Affected:       envelope.TripletAffected{NodesSaved: res.NodesSaved, EdgesSaved: res.EdgesSaved},
		Nodes:          nodes,
		Edges:          edges,
		Warnings:       []envelope.Warning{},
		Truncated:      truncated,
	}, nil
}

// tripletFactDescriptor converts one stored edge into a fact descriptor,
// hydrating endpoint names from the envelope's own node records.
func tripletFactDescriptor(edge models.EntityEdge, names map[string]string) envelope.FactResult {
	return envelope.FactResult{
		UUID:       edge.UUID,
		Name:       edge.Name,
		Text:       edge.Fact,
		Episodes:   slices.Clone(edge.Episodes),
		ValidAt:    tripletOptionalTime(edge.ValidAt),
		InvalidAt:  tripletOptionalTime(edge.InvalidAt),
		SourceUUID: edge.SourceNodeUUID,
		TargetUUID: edge.TargetNodeUUID,
		Source:     tripletEndpointFor(names, edge.SourceNodeUUID),
		Target:     tripletEndpointFor(names, edge.TargetNodeUUID),
	}
}

// tripletEndpointFor renders one hydrated endpoint: a node carried by the
// envelope keeps its stored name; an endpoint absent from the node records
// keeps its UUID with the missing-name indicator, never an unscoped retry.
func tripletEndpointFor(names map[string]string, uuid string) envelope.FactEndpoint {
	name, ok := names[uuid]
	if !ok {
		return envelope.FactEndpoint{UUID: uuid, NameMissing: true}
	}
	return envelope.FactEndpoint{UUID: uuid, Name: name}
}

// tripletOptionalTime renders an optional stored timestamp as RFC3339 UTC;
// an unset bound is the empty string, which the descriptor's omitempty
// then omits entirely.
func tripletOptionalTime(t *time.Time) string {
	if t == nil {
		return ""
	}
	return t.UTC().Format(time.RFC3339)
}

// tripletNodeDescriptor converts one stored node using the shared node
// descriptor convention: labels joined into the type field.
func tripletNodeDescriptor(node models.EntityNode) envelope.NodeResult {
	return envelope.NodeResult{
		UUID:    node.UUID,
		Name:    node.Name,
		Type:    strings.Join(node.Labels, ","),
		Summary: node.Summary,
	}
}
