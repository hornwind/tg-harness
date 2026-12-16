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
// explicit candidate window, and the eligibility predicates attach to the
// yielded rows BEFORE the final slice, which is what makes filtering ahead of
// the internal candidate cap possible.
//
// Three server properties shape every lexical builder.
//
// Only the catch-all field is addressable, so a body is always rendered as
// all:(...); a property-qualified body fails with an unknown-field error
// even when the index was created with an explicit property list.
//
// The procedure's default candidate limit is 1000 and it truncates BEFORE
// any downstream predicate, so every statement passes an explicit window and
// never assumes it is complete: the statement counts the raw documents the
// procedure yielded, before any join, partition predicate, filter,
// deduplication or candidate slice, and reports that count next to the
// candidates. A count equal to the window means the window may have been
// truncated, so the attempt yields no candidates at all and the caller
// doubles the window; a count below it is a complete observation and is the
// only attempt whose candidates are used. The measured contract behind that
// rule is recorded in the fact-scope feasibility evidence.
//
// One node matching through several indexed properties is yielded once per
// matching document, so each statement aggregates by candidate identity
// keeping the maximum score. That preserves the one-row-per-candidate meaning
// the candidate operations promise; returning the raw yield would let one node
// occupy several candidate positions.
//
// The fact scope differs because this provider cannot index relationship
// text. Every canonical RELATES_TO edge carries a derived GraphMemoryFact
// node whose name, fact and group_id the fact_ft text index covers, and the
// fact statement matches that projection natively and joins it back to the
// canonical edge by partition, relationship UUID and both exact endpoints.

const (
	// memgraphEntityTextIndex is the Entity text index of the schema plan.
	memgraphEntityTextIndex = "ent_ft"
	// memgraphEpisodeTextIndex is the Episodic text index of the schema plan.
	memgraphEpisodeTextIndex = "epi_ft"
	// memgraphCommunityTextIndex is the Community text index of the schema
	// plan.
	memgraphCommunityTextIndex = "com_ft"
	// memgraphFactTextIndex is the derived fact projection's text index.
	memgraphFactTextIndex = "fact_ft"
	// memgraphSearchLimit is the initial window passed to the text-search
	// procedure by the entity, episode and community scopes. It is only the
	// starting point: a saturated attempt doubles it until one attempt
	// observes fewer raw documents than it asked for.
	memgraphSearchLimit = 5000
	// memgraphFactSearchWindow is the initial window of the fact scope's
	// completion loop. It is only the starting point: a saturated attempt
	// doubles it until one attempt observes fewer raw documents than it
	// asked for.
	memgraphFactSearchWindow = 5000
)

// memgraphReservedChars are the characters the Tantivy query parser reads
// as syntax. The sanitizer replaces every one of them with whitespace
// before tokens exist, so this escaping is a second line of defense rather
// than the mechanism that makes the sanitized form safe: a token holding
// one renders with a leading backslash and matches as literal text.
const memgraphReservedChars = `+-(){}[]^"~*?:\/!&`

// qMemgraphScopedSearchHead is the recorded text-search head of the entity,
// episode and community scopes plus the raw pre-filter document count. The
// sentinel row keeps the envelope alive when the window holds no documents or
// is saturated; it is added only after the count, so it never inflates it.
const qMemgraphScopedSearchHead = `
CALL text_search.search($index, $query, {limit: $search_limit})
YIELD node AS n, score
WITH collect({node: n, score: score}) AS hits
WITH hits, size(hits) AS raw_count
UNWIND CASE
  WHEN raw_count >= $search_limit THEN [{node: null, score: null}]
  ELSE hits + [{node: null, score: null}]
END AS hit
WITH raw_count, hit.node AS n, hit.score AS score`

// qMemgraphFactSearchHead is the recorded text-search head of the fact scope
// plus its control envelope: the raw document count is taken before anything
// joins or filters it, and one sentinel row keeps the envelope alive when the
// window holds no documents or is saturated. The sentinel is added only after
// the count, so it never inflates it, and its null node is removed by the join
// predicate and by the final null filter.
const qMemgraphFactSearchHead = `
CALL text_search.search($index, $query, {limit: $search_limit})
YIELD node AS f, score
WITH collect({node: f, score: score}) AS hits
WITH hits, size(hits) AS raw_count
UNWIND CASE
  WHEN raw_count >= $search_limit THEN [{node: null, score: null}]
  ELSE hits + [{node: null, score: null}]
END AS hit
WITH raw_count, hit.node AS f, hit.score AS score`

// qMemgraphFactJoin is the canonical join of one yielded projection to the
// relationship it mirrors. It requires the exact identity, both exact
// endpoints, the typed Entity kinds of the pattern and exactly one label on
// the projection, so a projection is never mistaken for a domain node and a
// relationship of another partition or endpoint pair never binds. The
// endpoint label list carries the projection label too, which makes an
// endpoint wearing it beside its domain label fail the isolation predicate
// instead of passing as a lone reserved kind.
const qMemgraphFactJoin = `
OPTIONAL MATCH (n:Entity {uuid: f.source_node_uuid, group_id: $group_id})-[e:RELATES_TO {uuid: f.uuid, group_id: $group_id}]->(m:Entity {uuid: f.target_node_uuid, group_id: $group_id})
WHERE f IS NOT NULL
  AND f:GraphMemoryFact
  AND f.group_id = $group_id
  AND size(labels(f)) = 1
  AND size([label IN labels(n) WHERE label IN $reserved_labels]) = 1
  AND size([label IN labels(m) WHERE label IN $reserved_labels]) = 1`

// qMemgraphFactTail is the scored tail of the fact scope: deduplication by
// canonical relationship identity keeping the maximum score, descending
// order, then the top-K slice applied to the collected candidates. The null
// entries of failed joins are removed before the slice, so a sentinel can
// never consume a rank position.
const qMemgraphFactTail = `
WITH raw_count, e.uuid AS uuid, max(score) AS score
ORDER BY score DESC
WITH raw_count, collect({uuid: uuid, score: score}) AS matched
RETURN raw_count,
       [c IN matched WHERE c.uuid IS NOT NULL][0..$limit] AS candidates`

// qMemgraphScopedSearchTail is the shared scoped tail: apply the scope
// predicates, aggregate by candidate identity keeping the maximum score,
// order descending, then slice the collected list to the final limit. The
// predicate failure maps to a null sentinel so the envelope stays alive even
// when every document is filtered out; null identities are removed before the
// slice, so a sentinel never consumes a rank position.
const qMemgraphScopedSearchTail = `
WITH raw_count,
     CASE WHEN n IS NOT NULL AND %s
          THEN {uuid: n.uuid, score: score}
          ELSE {uuid: null, score: null}
     END AS row
WITH raw_count, row.uuid AS uuid, max(row.score) AS score
ORDER BY score DESC
WITH raw_count, collect({uuid: uuid, score: score}) AS matched
RETURN raw_count,
       [c IN matched WHERE c.uuid IS NOT NULL][0..$limit] AS candidates`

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
// statement: the recorded text-search head with its raw document envelope,
// the partition predicate and the node filter inside the scoped tail.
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
	b.WriteString(qMemgraphScopedSearchHead)
	_, _ = fmt.Fprintf(&b, qMemgraphScopedSearchTail, strings.Join(clauses, " AND "))
	return b.String(), params, nil
}

// MemgraphFactFulltextStatement assembles one attempt of the fact-scope
// lexical statement: the native fact-index search with its control envelope,
// the canonical join to the mirrored relationship, the edge filter surface
// applied inside that join, and the scored tail. The search_limit parameter it
// returns is the initial window; the completion loop replaces it on every
// enlarged attempt.
func MemgraphFactFulltextStatement(body string, limit int, filter *search.EdgeSearchFilter, partition SearchPartition) (string, map[string]any, error) {
	clauses, filterParams, err := EdgeFilterClauses(filter)
	if err != nil {
		return "", nil, err
	}
	params := map[string]any{
		"index":           memgraphFactTextIndex,
		"query":           body,
		"search_limit":    memgraphFactSearchWindow,
		"limit":           limit,
		"reserved_labels": memgraphFactEndpointLabels(),
	}
	maps.Copy(params, filterParams)
	bindPartition(params, partition)
	var b strings.Builder
	b.WriteString(qMemgraphFactSearchHead)
	b.WriteString(qMemgraphFactJoin)
	if len(clauses) > 0 {
		_, _ = fmt.Fprintf(&b, "\n  AND %s", strings.Join(clauses, " AND "))
	}
	b.WriteString(qMemgraphFactTail)
	return b.String(), params, nil
}

// memgraphFactEndpointLabels is the label set the fact join accepts on an
// endpoint: the domain kinds plus the projection label. The projection label
// is included so an endpoint carrying it beside its domain label holds two
// reserved labels and fails the isolation predicate, instead of passing as a
// lone reserved kind.
func memgraphFactEndpointLabels() []string {
	return factProjection{enabled: true}.reservedLabels()
}

// MemgraphEpisodeFulltextStatement assembles the episode-scope lexical
// statement. The episode scope carries no filter surface, so its only
// predicate is the partition inside the scoped tail.
func MemgraphEpisodeFulltextStatement(body string, limit int, partition SearchPartition) (string, map[string]any, error) {
	params := map[string]any{
		"index":        memgraphEpisodeTextIndex,
		"query":        body,
		"search_limit": memgraphSearchLimit,
		"limit":        limit,
	}
	var b strings.Builder
	b.WriteString(qMemgraphScopedSearchHead)
	_, _ = fmt.Fprintf(&b, qMemgraphScopedSearchTail, PartitionPredicate(params, partition, "n"))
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
	b.WriteString(qMemgraphScopedSearchHead)
	_, _ = fmt.Fprintf(&b, qMemgraphScopedSearchTail, PartitionPredicate(params, partition, "n"))
	return b.String(), params, nil
}
