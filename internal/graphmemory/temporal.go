// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package graphmemory

import (
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/graphlog"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// Pipeline temporal rules. Everything datetime-shaped funnels through the
// shared utils parser and normalizer; these helpers add the pipeline's
// warn-and-skip behavior and the reference-time selection rules.

// edgeReferenceTime picks the episode the extracted fact attributes itself
// to: the first episode index the extraction listed when it is in range,
// else the primary (first) episode. Both fall back to the zero time when
// no episode carries one; callers treat zero as unset.
func edgeReferenceTime(episodes []models.EpisodicNode, episodeIndices []int) time.Time {
	if len(episodes) == 0 {
		return time.Time{}
	}
	if len(episodeIndices) > 0 && episodeIndices[0] >= 0 && episodeIndices[0] < len(episodes) {
		return episodes[episodeIndices[0]].ValidAt
	}
	return episodes[0].ValidAt
}

// applyExtractedTimestamps parses LLM-extracted timestamp strings onto the
// edge and normalizes future-tense bounds. A value that fails to parse is
// logged and skipped: a malformed date never fails the whole episode, the
// edge simply keeps its previous bound.
func applyExtractedTimestamps(edge *models.EntityEdge, validAt, invalidAt string, reference time.Time, log graphlog.Logger) {
	if validAt != "" {
		parsed, err := utils.ParseFlexible(validAt)
		if err != nil {
			log.Warn("extracted valid_at did not parse; the edge keeps its previous bound",
				graphlog.Field{Key: "op", Value: "apply-extracted-timestamps"},
				graphlog.Field{Key: "edge_uuid", Value: edge.UUID},
				graphlog.Field{Key: "valid_at", Value: validAt})
		} else {
			edge.ValidAt = &parsed
		}
	}
	if invalidAt != "" {
		parsed, err := utils.ParseFlexible(invalidAt)
		if err != nil {
			log.Warn("extracted invalid_at did not parse; the edge keeps its previous bound",
				graphlog.Field{Key: "op", Value: "apply-extracted-timestamps"},
				graphlog.Field{Key: "edge_uuid", Value: edge.UUID},
				graphlog.Field{Key: "invalid_at", Value: invalidAt})
		} else {
			edge.InvalidAt = &parsed
		}
	}
	var referencePtr *time.Time
	if !reference.IsZero() {
		referencePtr = &reference
	}
	edge.ValidAt, edge.InvalidAt = utils.NormalizeFutureBounds(edge.Fact, referencePtr, edge.ValidAt, edge.InvalidAt)
}
