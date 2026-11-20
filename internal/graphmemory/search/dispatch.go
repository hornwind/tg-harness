package search

import (
	"context"
	"fmt"
)

// Filter is the per-scope filters' shared predicate: AnySet reports
// whether any field of the scope's filter is set, which drives the
// exact/HNSW dispatch.
type Filter interface {
	AnySet() bool
}

// Eligible reports whether a similarity query may use the approximate
// index: the scope's filter sets no fields, leaving graph-key routing as
// the only scoping. A nil filter is eligible, and so is a typed nil
// pointer (no fields set). Group-ID scoping is graph-key routing, never a
// filter, so a group-scoped query stays eligible.
func Eligible(filter Filter) bool {
	if filter == nil {
		return true
	}
	return !filter.AnySet()
}

// Method enumerates the retrieval methods. Episode-mentions ranking is a
// reranker over bm25+cosine results upstream, not a retrieval method, so
// it does not appear here.
type Method uint8

const (
	MethodBM25 Method = iota
	MethodCosineSimilarity
	MethodBFS
)

// String names the method for error messages.
func (m Method) String() string {
	switch m {
	case MethodBM25:
		return "bm25"
	case MethodCosineSimilarity:
		return "cosine_similarity"
	case MethodBFS:
		return "bfs"
	default:
		return fmt.Sprintf("Method(%d)", uint8(m))
	}
}

// Query is the shared retrieval input: text drives BM25, the embedding
// drives cosine similarity, and the origin UUIDs drive BFS. Each method
// reads the fields it needs.
type Query struct {
	Text               string
	Embedding          []float32
	BFSOriginNodeUUIDs []string
}

// Candidate is one retrieved item with its similarity-scale score. BFS
// results carry no intrinsic score (Score 0); their ranking contribution
// is order alone, matching upstream.
type Candidate struct {
	UUID  string
	Score float64
}

// Searcher executes candidate retrieval for the search methods on one
// graph. The FalkorDB-backed implementation lives in the adapter package;
// composition layers and tests substitute fakes. Implementations must be
// safe for concurrent use.
type Searcher interface {
	// EdgeCandidates retrieves up to limit scored edge candidates for one
	// method. limit is the caller's per-method candidate budget (the
	// upstream recipes pass twice the recipe limit; the HNSW path uses it
	// as k directly). minScore bounds similarity results only and is
	// applied after the distance-to-similarity transform. A nil filter
	// means no fields set. An empty sanitized fulltext query returns no
	// candidates without dispatching anything.
	EdgeCandidates(ctx context.Context, method Method, q Query, limit int, minScore float64, filter *EdgeSearchFilter) ([]Candidate, error)
}

// normalizeSearchGroups applies the group rule the pinned recipe layer
// applies before any method call: an empty group-ID list and the
// singleton [""] list both mean "no group supplied", so no group
// conditions are applied and the search runs on the default graph. Any
// other list passes through verbatim. The FalkorDB adapter normalizes the
// same invariant before binding a searcher; both copies enforce one rule.
func normalizeSearchGroups(groupIDs []string) []string {
	if len(groupIDs) == 0 || (len(groupIDs) == 1 && groupIDs[0] == "") {
		return nil
	}
	return groupIDs
}
