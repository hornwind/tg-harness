package graphmemory

import (
	"context"
	"errors"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// ScopedTripletInput is the chat-scoped triplet payload. Endpoint UUIDs are
// optional soft references: an empty UUID gets a host UUID preallocated
// before lookup, and name resolution may still reuse a different stored
// entity. The proposed fact UUID is always generated internally; callers
// cannot supply one.
type ScopedTripletInput struct {
	GroupID        string
	SourceName     string
	TargetName     string
	EdgeName       string
	Fact           string
	SourceNodeUUID string // optional
	TargetNodeUUID string // optional
}

// ScopedTripletResult is the typed engine outcome for a scoped triplet.
// Principal UUIDs describe the RETAINED edge, which deduplication may have
// reversed relative to the submitted endpoints. Counts are unique persisted
// UUIDs, so a self-loop reports NodesSaved=1.
type ScopedTripletResult struct {
	Outcome          MutationOutcome
	ProposedEdgeUUID string // generated before dispatch
	EdgeUUID         string // actual retained/resolved fact UUID
	SourceNodeUUID   string // retained edge's actual source
	TargetNodeUUID   string // retained edge's actual target
	NodesSaved       int    // unique node UUIDs in the entity batch
	EdgesSaved       int    // unique edge UUIDs in the edge batch (resolved + invalidated)
	Nodes            []models.EntityNode
	Edges            []models.EntityEdge // Edges[0] is the retained fact
}

// AddTripletScoped writes one episode-less fact between two named entities
// inside the trusted group. The group is stamped onto both endpoints and
// the edge; endpoint UUIDs omitted by the caller are preallocated from the
// host before engine lookup, with the engine's UUID-then-name resolution
// fallback preserved (a stored node with a supplied UUID wins and keeps its
// stored name; a preallocated UUID that misses falls through to name
// resolution). Failures before the first entity SaveBatch are predispatch;
// failures from that save onward are partial-or-unknown. No episode,
// MENTIONS link, or source episode content is ever created, and the
// transient synthetic dedupe episode UUID is never persisted as fact
// support.
func (g *GraphMemory) AddTripletScoped(ctx context.Context, in ScopedTripletInput) (ScopedTripletResult, error) {
	const op = opAddTriplet
	if in.GroupID == "" {
		return ScopedTripletResult{}, grapherr.NewValidationError(op,
			"the trusted group ID is required: it is stamped onto both endpoints and the edge, so an empty group cannot be inferred here")
	}

	// Omitted endpoint UUIDs draw host UUIDs up front so the submitted
	// records are complete before the engine's lookup; a draw that name
	// resolution then bypasses is simply unused.
	sourceUUID := in.SourceNodeUUID
	if sourceUUID == "" {
		uuid, err := g.newUUID(op)
		if err != nil {
			return ScopedTripletResult{}, err
		}
		sourceUUID = uuid
	}
	targetUUID := in.TargetNodeUUID
	if targetUUID == "" {
		uuid, err := g.newUUID(op)
		if err != nil {
			return ScopedTripletResult{}, err
		}
		targetUUID = uuid
	}
	proposedEdgeUUID, err := g.newUUID(op)
	if err != nil {
		return ScopedTripletResult{}, err
	}

	source := models.EntityNode{UUID: sourceUUID, GroupID: in.GroupID, Name: in.SourceName}
	target := models.EntityNode{UUID: targetUUID, GroupID: in.GroupID, Name: in.TargetName}
	edge := models.EntityEdge{
		UUID: proposedEdgeUUID, GroupID: in.GroupID,
		Name: in.EdgeName, Fact: in.Fact,
	}

	// A nil episode forces the episode-less path; AddTriplet owns admission.
	res, err := g.AddTriplet(ctx, source, target, edge, nil)
	if err != nil {
		outcome := OutcomePredispatchFailed
		if _, partial := errors.AsType[*PartialOrUnknownError](err); partial {
			outcome = OutcomePartialOrUnknown
		}
		return ScopedTripletResult{Outcome: outcome, ProposedEdgeUUID: proposedEdgeUUID}, err
	}

	retained := res.Edges[0]
	nodeUUIDs := make([]string, len(res.Nodes))
	for i, node := range res.Nodes {
		nodeUUIDs[i] = node.UUID
	}
	edgeUUIDs := make([]string, len(res.Edges))
	for i, savedEdge := range res.Edges {
		edgeUUIDs[i] = savedEdge.UUID
	}
	return ScopedTripletResult{
		Outcome:          OutcomeCompleted,
		ProposedEdgeUUID: proposedEdgeUUID,
		EdgeUUID:         retained.UUID,
		SourceNodeUUID:   retained.SourceNodeUUID,
		TargetNodeUUID:   retained.TargetNodeUUID,
		NodesSaved:       countUniqueUUIDs(nodeUUIDs),
		EdgesSaved:       countUniqueUUIDs(edgeUUIDs),
		Nodes:            res.Nodes,
		Edges:            res.Edges,
	}, nil
}

// countUniqueUUIDs counts distinct UUIDs, so a batch repeating one entity
// (a self-loop's two endpoint slots) reports one.
func countUniqueUUIDs(uuids []string) int {
	seen := make(map[string]struct{}, len(uuids))
	for _, uuid := range uuids {
		seen[uuid] = struct{}{}
	}
	return len(seen)
}
