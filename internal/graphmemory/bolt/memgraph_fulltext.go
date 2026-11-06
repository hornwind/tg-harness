package bolt

import (
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// Memgraph lexical rendering and the per-scope statement builders. Every
// statement follows the query forms proved on the pinned server: the
// procedure is called with a bound index name, a bound query body and an
// explicit candidate limit, and the eligibility predicates attach to the
// yielded rows BEFORE the Cypher limit, which is what makes filtering ahead
// of the internal candidate cap possible.
//
// Three server properties shape all four builders.
//
// Only the catch-all field is addressable, so a body is always rendered as
// all:(...); a property-qualified body fails with an unknown-field error
// even when the index was created with an explicit property list.
//
// The procedure's default candidate limit is 1000 and it truncates BEFORE
// any downstream predicate, so every statement passes an explicit limit
// above the candidate volume the search surface can produce. Without it the
// predicates would filter an arbitrarily truncated window and a matching
// row could be dropped before it was ever eligible.
//
// One node matching through several indexed properties is yielded once per
// matching document, so each statement aggregates by node identity keeping
// the maximum score. That preserves the one-row-per-candidate meaning the
// candidate operations promise; returning the raw yield would let one node
// occupy several candidate positions.

const (
	// memgraphEntityTextIndex is the Entity text index of the schema plan.
	memgraphEntityTextIndex = "ent_ft"
	// memgraphEpisodeTextIndex is the Episodic text index of the schema plan.
	memgraphEpisodeTextIndex = "epi_ft"
	// memgraphCommunityTextIndex is the Community text index of the schema
	// plan.
	memgraphCommunityTextIndex = "com_ft"
	// memgraphSearchLimit is the candidate limit passed to the text-search
	// procedure. It sits above the measured candidate volumes of the search
	// surface and above the server's confirmed internal default of 1000, so
	// the eligibility predicates see the whole match set.
	memgraphSearchLimit = 5000
)

// memgraphReservedChars are the characters the Tantivy query parser reads
// as syntax. The sanitizer replaces every one of them with whitespace
// before tokens exist, so this escaping is a second line of defense rather
// than the mechanism that makes the sanitized form safe: a token holding
// one renders with a leading backslash and matches as literal text.
const memgraphReservedChars = `+-(){}[]^"~*?:\/!&`

// qMemgraphTextSearch is the recorded text-search head: the procedure with
// its index, body and candidate-limit arguments, then the yielded node and
// score. Everything attached after it is a predicate on the yielded rows.
const qMemgraphTextSearch = `
CALL text_search.search($index, $query, {limit: $search_limit})
YIELD node AS n, score`

// qMemgraphFactExpansion is the node-side expansion the fact scope uses.
// The pinned server cannot index relationships at all, so a relationship's
// lexical reachability comes from its source endpoint: the entity whose
// indexed text matched is the relationship's source node, and the
// relationship plus its target are reached from it.
//
// The partition is stated on all three bindings - the matched source, the
// relationship and its target - so no endpoint, and no incident
// relationship, of another group can bind even if storage ever allowed it.
const qMemgraphFactExpansion = `
MATCH (n:Entity)-[e:RELATES_TO {group_id: $group_id}]->(m:Entity {group_id: $group_id})`

// qMemgraphScoredTail is the shared scored tail: aggregate by candidate
// identity keeping the maximum score, then order and limit.
const qMemgraphScoredTail = `
WITH %s.uuid AS uuid, max(score) AS score
RETURN uuid, score
ORDER BY score DESC
LIMIT $limit`

// RenderTantivyBody renders the surviving sanitized tokens as the Tantivy
// OR query: all:(a OR b). The pipe form is not Tantivy syntax, so the OR
// translation happens here. The empty token list never reaches this
// function: the emptiness check returns before a statement is built.
func RenderTantivyBody(tokens []string) string {
	terms := make([]string, len(tokens))
	for i, token := range tokens {
		terms[i] = escapeTantivyToken(token)
	}
	return fmt.Sprintf("all:(%s)", strings.Join(terms, " OR "))
}

// escapeTantivyToken backslash-escapes the dialect's reserved characters in
// one token.
func escapeTantivyToken(token string) string {
	var b strings.Builder
	for _, r := range token {
		if strings.ContainsRune(memgraphReservedChars, r) {
			b.WriteByte('\\')
		}
		b.WriteRune(r)
	}
	return b.String()
}

// MemgraphEntityFulltextStatement assembles the entity-scope lexical
// statement: the recorded text-search head, the partition predicate and the
// node filter as the yield's WHERE, then the scored tail.
func MemgraphEntityFulltextStatement(body string, limit int, filter *search.NodeSearchFilter, partition SearchPartition) (string, map[string]any, error) {
	clauses, filterParams, err := NodeFilterClauses(filter)
	if err != nil {
		return "", nil, err
	}
	params := map[string]any{
		"index":        memgraphEntityTextIndex,
		"query":        body,
		"search_limit": memgraphSearchLimit,
		"limit":        limit,
	}
	maps.Copy(params, filterParams)
	clauses = slices.Concat([]string{PartitionPredicate(params, partition, "n")}, clauses)
	var b strings.Builder
	b.WriteString(qMemgraphTextSearch)
	_, _ = fmt.Fprintf(&b, "\nWITH n, score\nWHERE %s", strings.Join(clauses, " AND "))
	_, _ = fmt.Fprintf(&b, qMemgraphScoredTail, "n")
	return b.String(), params, nil
}

// MemgraphFactFulltextStatement assembles the fact-scope lexical statement
// through the node-side representation: entity text matches first, then the
// relationships sourced at those entities, with the edge filter surface and
// the partition applied to the expansion before the scored tail.
func MemgraphFactFulltextStatement(body string, limit int, filter *search.EdgeSearchFilter, partition SearchPartition) (string, map[string]any, error) {
	clauses, filterParams, err := EdgeFilterClauses(filter)
	if err != nil {
		return "", nil, err
	}
	params := map[string]any{
		"index":        memgraphEntityTextIndex,
		"query":        body,
		"search_limit": memgraphSearchLimit,
		"limit":        limit,
	}
	maps.Copy(params, filterParams)
	var b strings.Builder
	b.WriteString(qMemgraphTextSearch)
	_, _ = fmt.Fprintf(&b, "\nWITH n, score\nWHERE %s", PartitionPredicate(params, partition, "n"))
	b.WriteString(qMemgraphFactExpansion)
	if len(clauses) > 0 {
		_, _ = fmt.Fprintf(&b, "\nWHERE %s", strings.Join(clauses, " AND "))
	}
	_, _ = fmt.Fprintf(&b, qMemgraphScoredTail, "e")
	return b.String(), params, nil
}

// MemgraphEpisodeFulltextStatement assembles the episode-scope lexical
// statement. The episode scope carries no filter surface, so its only
// predicate is the partition.
func MemgraphEpisodeFulltextStatement(body string, limit int, partition SearchPartition) (string, map[string]any, error) {
	params := map[string]any{
		"index":        memgraphEpisodeTextIndex,
		"query":        body,
		"search_limit": memgraphSearchLimit,
		"limit":        limit,
	}
	var b strings.Builder
	b.WriteString(qMemgraphTextSearch)
	_, _ = fmt.Fprintf(&b, "\nWITH n AS e, score\nWHERE %s", PartitionPredicate(params, partition, "e"))
	_, _ = fmt.Fprintf(&b, qMemgraphScoredTail, "e")
	return b.String(), params, nil
}

// MemgraphCommunityFulltextStatement assembles the community-scope lexical
// statement, the episode shape over the community index.
func MemgraphCommunityFulltextStatement(body string, limit int, partition SearchPartition) (string, map[string]any, error) {
	params := map[string]any{
		"index":        memgraphCommunityTextIndex,
		"query":        body,
		"search_limit": memgraphSearchLimit,
		"limit":        limit,
	}
	var b strings.Builder
	b.WriteString(qMemgraphTextSearch)
	_, _ = fmt.Fprintf(&b, "\nWITH n AS c, score\nWHERE %s", PartitionPredicate(params, partition, "c"))
	_, _ = fmt.Fprintf(&b, qMemgraphScoredTail, "c")
	return b.String(), params, nil
}
