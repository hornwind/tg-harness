package graphmemory

import (
	"context"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// Structural additions have their own budget so they never displace the
// semantic search results. The incident read itself is not bounded by it.
const structuralEdgeCandidateLimit = 10

// temporalReuseCompatible permits a provenance-only update when doing so
// preserves the incoming temporal evidence. A later observation within a
// stored tenure supports it; an observation outside it needs its own edge.
func temporalReuseCompatible(incoming, stored models.EntityEdge) bool {
	if incoming.ValidAt != nil {
		if stored.ValidAt == nil || incoming.ValidAt.Before(*stored.ValidAt) {
			return false
		}
		if stored.InvalidAt != nil && !incoming.ValidAt.Before(*stored.InvalidAt) {
			return false
		}
	}
	if incoming.InvalidAt != nil &&
		(stored.InvalidAt == nil || !incoming.InvalidAt.Equal(*stored.InvalidAt)) {
		return false
	}
	return true
}

func (g *GraphMemory) supplementEdgeCandidates(ctx context.Context, bound boundStorage, edge models.EntityEdge, related, existing []models.EntityEdge) ([]models.EntityEdge, []models.EntityEdge, error) {
	incident, err := bound.ops.removal.IncidentEntityEdges(ctx, []string{edge.SourceNodeUUID, edge.TargetNodeUUID})
	if err != nil {
		return nil, nil, err
	}
	// A same-pair edge found only by the graph-wide search still belongs
	// in the duplicate context when it qualifies structurally. Otherwise
	// its UUID can only be selected for contradiction by the prompt.
	otherCandidates := make([]models.EntityEdge, 0, len(existing))
	for _, candidate := range existing {
		if candidate.GroupID == bound.group && candidate.Name == edge.Name &&
			candidate.SourceNodeUUID == edge.SourceNodeUUID && candidate.TargetNodeUUID == edge.TargetNodeUUID {
			related = append(related, candidate)
		} else {
			otherCandidates = append(otherCandidates, candidate)
		}
	}
	existing = otherCandidates
	related = distinctByUUID(related, func(candidate models.EntityEdge) string { return candidate.UUID })
	existing = distinctByUUID(existing, func(candidate models.EntityEdge) string { return candidate.UUID })
	seen := make(map[string]struct{}, len(related)+len(existing))
	for _, candidates := range [][]models.EntityEdge{related, existing} {
		for _, candidate := range candidates {
			seen[candidate.UUID] = struct{}{}
		}
	}
	var additions []models.EntityEdge
	for _, candidate := range incident {
		if candidate.UUID == edge.UUID || candidate.GroupID != bound.group || candidate.Name != edge.Name {
			continue
		}
		if candidate.SourceNodeUUID != edge.SourceNodeUUID && candidate.TargetNodeUUID != edge.TargetNodeUUID {
			continue
		}
		if _, duplicate := seen[candidate.UUID]; duplicate {
			continue
		}
		seen[candidate.UUID] = struct{}{}
		additions = append(additions, candidate)
	}
	// Prefer open tenures, then recent starts, with UUID as a stable tie-break.
	slices.SortFunc(additions, func(a, b models.EntityEdge) int {
		if (a.InvalidAt == nil) != (b.InvalidAt == nil) {
			if a.InvalidAt == nil {
				return -1
			}
			return 1
		}
		if a.ValidAt == nil && b.ValidAt != nil {
			return 1
		}
		if a.ValidAt != nil && b.ValidAt == nil {
			return -1
		}
		if a.ValidAt != nil && b.ValidAt != nil {
			if order := b.ValidAt.Compare(*a.ValidAt); order != 0 {
				return order
			}
		}
		return strings.Compare(a.UUID, b.UUID)
	})
	if len(additions) > structuralEdgeCandidateLimit {
		additions = additions[:structuralEdgeCandidateLimit]
	}
	for _, candidate := range additions {
		if candidate.SourceNodeUUID == edge.SourceNodeUUID && candidate.TargetNodeUUID == edge.TargetNodeUUID {
			related = append(related, candidate)
		} else {
			existing = append(existing, candidate)
		}
	}
	return related, existing, nil
}
