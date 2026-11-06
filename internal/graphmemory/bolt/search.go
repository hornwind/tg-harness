package bolt

import (
	"context"
	"fmt"
	"maps"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// This file is the shared surface of the Bolt search adapters. The two
// providers are separate implementations in separate files
// (memgraph_search.go and its siblings, neo4j_search.go and its siblings)
// because their lexical engines differ; what they share is exactly the
// neutral material below: the candidate operations' seam types, the one
// renderer of the exposed filter surface, and the contract text each
// provider's statements obey.
//
// Search-side contract of this package:
//
// Group routing is a partition binding, not a query predicate list. One
// search call binds one partition: the no-filter scope (an empty group-ID
// list, and the singleton list holding the empty string) resolves to the
// reserved default partition and executes once, exactly as the FalkorDB
// path runs it on its default graph; an explicit group binds that group's
// own partition. Each rendered ranked statement therefore carries exactly
// one partition predicate, and a call requesting several groups is routed
// per group by the provider-neutral entry, which concatenates the outcomes
// in caller order and deduplicates within each group. Nothing in this
// package fuses group predicates into one ranked statement, and no
// statement maps several partitions at once. The empty-string partition
// stores data that search never reaches: it is dropped before any binding
// is built, so no statement can name it.
//
// The lexeme bridge (lexeme.go) reuses the incumbent exported sanitizer and
// emptiness predicate instead of re-deriving them, so token budget,
// separator stripping, stopword removal and the group-count term of the
// budget cannot drift. Group scope reaches the server as a predicate on
// these providers even though the budget still counts the supplied group
// IDs, matching the incumbent's emptiness decision exactly.
//
// Preserved tool shaping, deliberately NOT implemented here: the memory
// tool's fact search overfetches candidates, narrows them to currently
// valid facts AFTER the ranked window returns, and marks the result
// scan-limited on the full window before narrowing
// (internal/ai/memory/shaping.go:98-148; the marker is surfaced by
// internal/ai/memory/envelope/envelope.go:37 and described in
// internal/ai/tools/graphtools/schemas.go:14). That overfetch-then-narrow
// order is tool shaping and stays where it is: moving the valid-time
// narrowing into the search API would change the tool's semantics, so this
// package renders only the filters the exposed search surface carries.
//
// Every accepted lexical deviation lives in a per-provider register
// (deviations.go holds the type, memgraph_deviations.go and
// neo4j_deviations.go the rows) whose identifiers are exactly the accepted
// rows of the decision record's lexical-deviation slot for that provider,
// and whose every row is classified either as verified by a unit fixture
// here or as a live-gated server behavior.

const opSearchFilters = "search-filters"

// maxSearchDepth is the fixed traversal depth of the search surface: the
// breadth-first expansion walks at most this many hops from an origin.
const maxSearchDepth = 3

// searchGroupsOf mirrors the caller-side normalization for the empty-query
// budget: the no-filter shapes contribute no group identifier, and every
// other identifier is kept in caller order.
func searchGroupsOf(groupIDs []string) []string {
	groups := make([]string, 0, len(groupIDs))
	for _, groupID := range groupIDs {
		if groupID == "" {
			continue
		}
		groups = append(groups, groupID)
	}
	return groups
}

// VectorCandidates is the candidate seam the Bolt vector stage fills:
// exact and ANN candidate operations per scope. It is defined once here and
// shared by both providers' searchers. A searcher carries a nil seam until
// that stage's engine is bound into it, and similarity methods then fail
// with an explicit classified error naming the missing wiring instead of
// returning an empty result that would read as "nothing matched".
type VectorCandidates interface {
	EdgeCandidates(ctx context.Context, q search.Query, limit int, minScore float64, filter *search.EdgeSearchFilter) ([]search.Candidate, error)
	NodeCandidates(ctx context.Context, q search.Query, limit int, minScore float64, filter *search.NodeSearchFilter) ([]search.Candidate, error)
	CommunityCandidates(ctx context.Context, q search.Query, limit int, minScore float64) ([]search.Candidate, error)
}

// NeighborCount is one entry of the label-propagation neighbor projection:
// a neighbor entity and the number of relationships connecting it. The
// suffix reads as the count of edges, not of neighbors. The composition
// layer converts it to the consumer's own projection type.
type NeighborCount struct {
	NodeUUID  string
	EdgeCount int
}

// vectorSeamError reports a similarity method reached before the vector
// engine was bound into a searcher.
func vectorSeamError(op string) error {
	return grapherr.NewValidationError(op,
		"vector similarity search is not wired on this provider yet: the exact and ANN candidate operations land with the Bolt vector stage. Wire the engine into the searcher factory before dispatching the similarity method, or request a lexical method")
}

// unknownMethodError reports a retrieval method outside the scope's set.
func unknownMethodError(op string, method search.Method) error {
	return grapherr.NewValidationError(op, fmt.Sprintf(
		"unknown search method %q: pass one of the methods this scope supports and retry", method))
}

// NodeFilterClauses renders the complete node-scope filter surface: the
// label alternation only. Labels are validated before any query text is
// built, so an unsafe label never reaches a statement. A nil filter, and a
// filter whose label field is unset, render no clause.
func NodeFilterClauses(filter *search.NodeSearchFilter) ([]string, map[string]any, error) {
	if !filter.AnySet() {
		return nil, nil, nil
	}
	if err := validateFilterLabels(filter.NodeLabels); err != nil {
		return nil, nil, err
	}
	alternation, err := labelAlternation("n", filter.NodeLabels)
	if err != nil {
		return nil, nil, err
	}
	return []string{alternation}, nil, nil
}

// EdgeFilterClauses renders the complete edge-scope filter surface in the
// field order the exposed filter surface has always used: edge type and
// UUID membership, source and target endpoint UUID membership, endpoint
// label alternation across BOTH endpoints, then the four date fields'
// OR-of-AND fragments. Every value operator binds its own parameter keyed
// field_ORindex_ANDindex, so parallel OR groups never overwrite each
// other; the two null operators bind nothing. A nil filter renders no
// clause.
func EdgeFilterClauses(filter *search.EdgeSearchFilter) ([]string, map[string]any, error) {
	if filter == nil {
		return nil, nil, nil
	}
	if err := validateFilterLabels(filter.NodeLabels); err != nil {
		return nil, nil, err
	}
	clauses := make([]string, 0, 9)
	params := map[string]any{}
	if filter.EdgeTypes != nil {
		clauses = append(clauses, "e.name in $edge_types")
		params["edge_types"] = filter.EdgeTypes
	}
	if filter.EdgeUUIDs != nil {
		clauses = append(clauses, "e.uuid in $edge_uuids")
		params["edge_uuids"] = filter.EdgeUUIDs
	}
	if filter.EdgeSourceNodeUUIDs != nil {
		clauses = append(clauses, "n.uuid IN $edge_source_node_uuids")
		params["edge_source_node_uuids"] = filter.EdgeSourceNodeUUIDs
	}
	if filter.EdgeTargetNodeUUIDs != nil {
		clauses = append(clauses, "m.uuid IN $edge_target_node_uuids")
		params["edge_target_node_uuids"] = filter.EdgeTargetNodeUUIDs
	}
	if filter.NodeLabels != nil {
		source, err := labelAlternation("n", filter.NodeLabels)
		if err != nil {
			return nil, nil, err
		}
		target, err := labelAlternation("m", filter.NodeLabels)
		if err != nil {
			return nil, nil, err
		}
		clauses = append(clauses, fmt.Sprintf("%s AND %s", source, target))
	}
	for _, field := range edgeDateFields(filter) {
		if field.groups == nil {
			continue
		}
		dateParams, fragments := dateClauses(field.name, field.groups)
		maps.Copy(params, dateParams)
		clauses = append(clauses, fragments...)
	}
	return clauses, params, nil
}

// edgeDateFields lists the four edge date fields in the fixed render order.
func edgeDateFields(filter *search.EdgeSearchFilter) []struct {
	name   string
	groups [][]search.DateFilter
} {
	return []struct {
		name   string
		groups [][]search.DateFilter
	}{
		{"valid_at", filter.ValidAt},
		{"invalid_at", filter.InvalidAt},
		{"created_at", filter.CreatedAt},
		{"expired_at", filter.ExpiredAt},
	}
}

// dateClauses renders one date field's OR-of-AND groups into its keyed
// parameter map and its WHERE fragment. The fragment keeps the incumbent's
// shape: one pair of outer parentheses, comparisons AND-joined inside a
// group, groups OR-joined, per-comparison parentheses and none per group,
// so a group mixing both relies on AND binding tighter. Rendering is
// total: an empty group list renders "()" exactly as the incumbent does.
func dateClauses(field string, groups [][]search.DateFilter) (map[string]any, []string) {
	params := map[string]any{}
	var b strings.Builder
	b.WriteString("(")
	for i, group := range groups {
		for j, comparing := range group {
			if comparing.Op <= search.DateLte {
				params[fmt.Sprintf("%s_%d_%d", field, i, j)] = dateParamValue(comparing.Date)
			}
		}
		b.WriteString(andComparisons(field, i, group))
		if i != len(groups)-1 {
			b.WriteString(" OR ")
		}
	}
	b.WriteString(")")
	return params, []string{b.String()}
}

// andComparisons renders one OR group: its comparisons AND-joined, each
// parenthesized against the edge binding e.
func andComparisons(field string, i int, group []search.DateFilter) string {
	parts := make([]string, len(group))
	for j, comparing := range group {
		if comparing.Op <= search.DateLte {
			parts[j] = fmt.Sprintf("(e.%s %s $%s_%d_%d)", field, comparing.Op, field, i, j)
			continue
		}
		parts[j] = fmt.Sprintf("(e.%s %s)", field, comparing.Op)
	}
	return strings.Join(parts, " AND ")
}

// labelAlternation renders one binding's label alternation as a
// disjunction. The pipe form the FalkorDB path renders is a server parse
// error on the pinned images, so both Bolt dialects use the OR expression
// recorded as its working equivalent. An empty label list is rejected: it
// would render a bare binding, which matches every kind and would turn a
// caller mistake into a wider result set.
func labelAlternation(binding string, labels []string) (string, error) {
	if len(labels) == 0 {
		return "", grapherr.NewValidationError(opSearchFilters,
			"the label filter is set but lists no labels: an empty alternation matches nothing or everything depending on the renderer, so it is rejected before any query text is built. Supply at least one label, or leave the filter unset")
	}
	terms := make([]string, len(labels))
	for i, label := range labels {
		terms[i] = fmt.Sprintf("%s:%s", binding, label)
	}
	return fmt.Sprintf("(%s)", strings.Join(terms, " OR ")), nil
}

// validateFilterLabels rejects labels unsafe to interpolate into a label
// alternation, before any query text is built.
func validateFilterLabels(labels []string) error {
	for _, label := range labels {
		if err := models.ValidateLabel(label); err != nil {
			return err
		}
	}
	return nil
}
