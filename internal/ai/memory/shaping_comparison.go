package memory

import (
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// Each result links to at most one earlier comparable result. These structural
// hints can include compatible preferences or reports from different sources.
func factComparisonPairs(edges []models.EntityEdge) []envelope.FactComparison {
	var pairs []envelope.FactComparison
	texts := make([]string, len(edges))
	type relationSource struct {
		relation string
		source   string
	}
	byRelationSource := make(map[relationSource][]int)
	for i, edge := range edges {
		if edge.UUID == "" || edge.SourceNodeUUID == "" || edge.TargetNodeUUID == "" ||
			strings.TrimSpace(edge.Name) == "" || strings.EqualFold(edge.Name, "RELATES_TO") {
			continue
		}
		if edge.ValidAt != nil && edge.InvalidAt != nil && !edge.InvalidAt.After(*edge.ValidAt) {
			continue
		}
		text := strings.Join(strings.Fields(strings.ToLower(edge.Fact)), " ")
		if text == "" {
			continue
		}
		texts[i] = text
		key := relationSource{relation: edge.Name, source: edge.SourceNodeUUID}
		prior := byRelationSource[key]
		byRelationSource[key] = append(prior, i)
		for j := len(prior) - 1; j >= 0; j-- {
			previous := edges[prior[j]]
			if previous.UUID == edge.UUID || texts[prior[j]] == text {
				continue
			}
			if edge.InvalidAt != nil && previous.ValidAt != nil && !edge.InvalidAt.After(*previous.ValidAt) ||
				previous.InvalidAt != nil && edge.ValidAt != nil && !previous.InvalidAt.After(*edge.ValidAt) {
				continue
			}
			overlap := "unknown"
			if edge.ValidAt != nil && edge.InvalidAt != nil && previous.ValidAt != nil && previous.InvalidAt != nil {
				overlap = "overlap"
			}
			pairs = append(pairs, envelope.FactComparison{FactUUIDs: [2]string{previous.UUID, edge.UUID}, TemporalOverlap: overlap})
			break
		}
	}
	return pairs
}
