// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package models

import "time"

// EntityEdge is the RELATES_TO relationship between two entities: an
// extracted fact with its embedding, its temporal validity window, the
// episodes that attribute it, and custom descriptor-defined fields.
type EntityEdge struct {
	UUID           string
	GroupID        string
	SourceNodeUUID string
	TargetNodeUUID string
	Name           string
	Fact           string
	FactEmbedding  []float32
	Episodes       []string // attributed episode UUIDs
	// Optional datetimes: nil means unset, mirroring upstream None.
	ValidAt       *time.Time
	InvalidAt     *time.Time
	ExpiredAt     *time.Time
	ReferenceTime *time.Time
	Attributes    Attributes
	CreatedAt     time.Time
}

// MentionsEdge is the MENTIONS edge from an episode node to an entity
// node; the source node IS the episode attribution. Upstream carries only
// these five fields (edges.py:143): uuid, group_id, source_node_uuid,
// target_node_uuid, created_at - no separate episode-UUID property exists.
type MentionsEdge struct {
	UUID           string
	GroupID        string
	SourceNodeUUID string // the episode node
	TargetNodeUUID string // the entity node
	CreatedAt      time.Time
}

// CommunityMembershipEdge is the HAS_MEMBER edge from a community node to
// a member entity node. Exactly the five Edge base fields, no extra
// payload (edges.py:580).
type CommunityMembershipEdge struct {
	UUID           string
	GroupID        string
	SourceNodeUUID string
	TargetNodeUUID string
	CreatedAt      time.Time
}

// HasEpisodeEdge is the HAS_EPISODE edge from a saga node to one of its
// episode nodes. Exactly the five Edge base fields, no extra payload
// (edges.py:694).
type HasEpisodeEdge struct {
	UUID           string
	GroupID        string
	SourceNodeUUID string
	TargetNodeUUID string
	CreatedAt      time.Time
}

// NextEpisodeEdge is the NEXT_EPISODE edge chaining an episode node to
// its successor episode node. Exactly the five Edge base fields, no extra
// payload (edges.py:827).
type NextEpisodeEdge struct {
	UUID           string
	GroupID        string
	SourceNodeUUID string
	TargetNodeUUID string
	CreatedAt      time.Time
}
