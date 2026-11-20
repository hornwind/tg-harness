// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package models

import "time"

// SourceKind mirrors the upstream episode type enum (nodes.py:54-77): how
// an episode's content was produced. message is "actor: content" dialog,
// json is a JSON string payload, text is plain text, fact_triple is a
// pre-extracted subject-predicate-object triple.
type SourceKind string

const (
	SourceMessage    SourceKind = "message"
	SourceJSON       SourceKind = "json"
	SourceText       SourceKind = "text"
	SourceFactTriple SourceKind = "fact_triple"
)

// EpisodicNode is one ingested unit of raw content. EntityEdges holds the
// UUIDs of the entity edges this episode produced; it is replaced
// wholesale when the episode is re-added. Episode metadata is not
// persisted upstream and deliberately has no field here.
type EpisodicNode struct {
	UUID              string
	GroupID           string
	Name              string
	Content           string
	Source            SourceKind
	SourceDescription string
	ValidAt           time.Time
	CreatedAt         time.Time
	EntityEdges       []string
}

// EntityNode is an extracted entity. Labels are user/LLM-supplied extra
// labels beyond the implicit Entity label; Attributes carries custom
// descriptor-defined fields.
type EntityNode struct {
	UUID          string
	GroupID       string
	Name          string
	Summary       string
	NameEmbedding []float32 // embedding of the entity name and summary
	Labels        []string
	Attributes    Attributes
	CreatedAt     time.Time
}

// CommunityNode is a clustered group of member entities.
type CommunityNode struct {
	UUID          string
	GroupID       string
	Name          string
	Summary       string
	NameEmbedding []float32
	CreatedAt     time.Time
}

// SagaNode is the per-group ingestion chain anchor carrying summary
// watermarks over its episode range.
type SagaNode struct {
	UUID      string
	GroupID   string
	Name      string
	Summary   string
	CreatedAt time.Time
	// Watermarks (nodes.py:907-916). Ingestion writes FirstEpisodeUUID
	// (once) and LastEpisodeUUID (every episode); LastSummarizedAt and
	// LastSummarizedEpisodeValidAt belong to the deferred summarize flow
	// and stay unwritten in v1. Nil = upstream None.
	FirstEpisodeUUID             string
	LastEpisodeUUID              string
	LastSummarizedAt             *time.Time
	LastSummarizedEpisodeValidAt *time.Time
}
