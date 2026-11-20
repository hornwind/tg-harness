package bolt

import (
	"fmt"
	"maps"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// Neo4j lexical rendering and the per-scope statement builders. Every
// statement follows the query forms proved on the pinned server.
//
// Two server properties shape all four builders.
//
// The fulltext procedures accept a body whose pipe operator means OR, so
// the sanitized body the incumbent builds is dispatched unmodified in
// meaning: the token list is joined with pipes inside parentheses. Operator
// words never reach the parser, because the sanitizer's stopword list
// already removes them and a raw operator word raises a parse exception
// rather than matching.
//
// The procedures' own options map, when given a limit, truncates the yield
// BEFORE any downstream predicate, which would filter an arbitrary window
// instead of the match set. Every statement therefore calls the procedure
// with its index and body only and lets the Cypher limit run after the
// predicates. Relationship fulltext is a first-class path here, so the fact
// scope searches fact text directly.

const (
	// neo4jEntityFulltextIndex is the Entity fulltext index of the schema
	// plan.
	neo4jEntityFulltextIndex = "ent_ft"
	// neo4jFactFulltextIndex is the relationship fulltext index of the schema
	// plan.
	neo4jFactFulltextIndex = "rel_ft"
	// neo4jEpisodeFulltextIndex is the Episodic fulltext index of the schema
	// plan.
	neo4jEpisodeFulltextIndex = "epi_ft"
	// neo4jCommunityFulltextIndex is the Community fulltext index of the
	// schema plan.
	neo4jCommunityFulltextIndex = "com_ft"
)

// neo4jReservedChars are the characters the Lucene query parser reads as
// syntax. The sanitizer replaces every one of them with whitespace before
// tokens exist, so this escaping is a second line of defense rather than the
// mechanism that makes the sanitized form safe.
//
// Safe is not match-equivalent: the engine's analyzer keeps an ASCII
// apostrophe inside a word while the sanitizer splits on it, so a stored word
// containing an apostrophe is indexed as one token no sanitized body can
// spell. That accepted gap is recorded in the provider's lexical deviation
// register; it changes no rendering here.
const neo4jReservedChars = `+-(){}[]^"~*?:\/!&|`

// qNeo4jNodeTextSearch is the recorded node fulltext head. The projection
// that renames the yielded node per scope, and the predicate that follows
// it, belong to each builder.
const qNeo4jNodeTextSearch = `
CALL db.index.fulltext.queryNodes($index, $query)
YIELD node AS n, score`

// qNeo4jFactTextSearch is the recorded relationship fulltext head: the
// procedure yields the relationship, which projects its own endpoints, and
// the endpoint labels are asserted as the matched pattern requires.
const qNeo4jFactTextSearch = `
CALL db.index.fulltext.queryRelationships($index, $query)
YIELD relationship AS rel, score
WITH rel AS e, score, startNode(rel) AS n, endNode(rel) AS m
WHERE n:Entity AND m:Entity`

// RenderLuceneBody renders the surviving sanitized tokens as the Lucene OR
// body: (a | b). The pipe operator means OR to this parser, so the body
// keeps the incumbent's any-token meaning. The empty token list never
// reaches this function: the emptiness check returns before a statement is
// built.
func RenderLuceneBody(tokens []string) string {
	terms := make([]string, len(tokens))
	for i, token := range tokens {
		terms[i] = escapeLuceneToken(token)
	}
	return fmt.Sprintf("(%s)", strings.Join(terms, " | "))
}

// escapeLuceneToken backslash-escapes the parser's reserved characters in
// one token.
func escapeLuceneToken(token string) string {
	var b strings.Builder
	for _, r := range token {
		if strings.ContainsRune(neo4jReservedChars, r) {
			b.WriteByte('\\')
		}
		b.WriteRune(r)
	}
	return b.String()
}

// Neo4jEntityFulltextStatement assembles the entity-scope lexical statement:
// the node fulltext head, the partition predicate and the node filter, then
// the scored projection.
func Neo4jEntityFulltextStatement(body string, limit int, filter *search.NodeSearchFilter, partition SearchPartition) (string, map[string]any, error) {
	clauses, filterParams, err := NodeFilterClauses(filter)
	if err != nil {
		return "", nil, err
	}
	params := map[string]any{
		"index": neo4jEntityFulltextIndex,
		"query": body,
		"limit": limit,
	}
	maps.Copy(params, filterParams)
	clauses = append([]string{PartitionPredicate(params, partition, "n")}, clauses...)
	var b strings.Builder
	b.WriteString(qNeo4jNodeTextSearch)
	_, _ = fmt.Fprintf(&b, "\nWITH n, score\nWHERE %s", strings.Join(clauses, " AND "))
	b.WriteString(`
RETURN n.uuid AS uuid, score AS score
ORDER BY score DESC
LIMIT $limit`)
	return b.String(), params, nil
}

// Neo4jFactFulltextStatement assembles the fact-scope lexical statement over
// the relationship fulltext index, with the edge filter surface and the
// partition applied to the yielded relationship before the limit.
func Neo4jFactFulltextStatement(body string, limit int, filter *search.EdgeSearchFilter, partition SearchPartition) (string, map[string]any, error) {
	clauses, filterParams, err := EdgeFilterClauses(filter)
	if err != nil {
		return "", nil, err
	}
	params := map[string]any{
		"index": neo4jFactFulltextIndex,
		"query": body,
		"limit": limit,
	}
	maps.Copy(params, filterParams)
	clauses = append([]string{PartitionPredicate(params, partition, "e")}, clauses...)
	var b strings.Builder
	b.WriteString(qNeo4jFactTextSearch)
	_, _ = fmt.Fprintf(&b, "\nWITH e, score, n, m\nWHERE %s", strings.Join(clauses, " AND "))
	b.WriteString(`
RETURN e.uuid AS uuid, score AS score
ORDER BY score DESC
LIMIT $limit`)
	return b.String(), params, nil
}

// Neo4jEpisodeFulltextStatement assembles the episode-scope lexical
// statement. The episode scope carries no filter surface, so its only
// predicate is the partition.
func Neo4jEpisodeFulltextStatement(body string, limit int, partition SearchPartition) (string, map[string]any, error) {
	params := map[string]any{
		"index": neo4jEpisodeFulltextIndex,
		"query": body,
		"limit": limit,
	}
	var b strings.Builder
	b.WriteString(qNeo4jNodeTextSearch)
	_, _ = fmt.Fprintf(&b, "\nWITH n AS e, score\nWHERE %s", PartitionPredicate(params, partition, "e"))
	b.WriteString(`
RETURN e.uuid AS uuid, score AS score
ORDER BY score DESC
LIMIT $limit`)
	return b.String(), params, nil
}

// Neo4jCommunityFulltextStatement assembles the community-scope lexical
// statement, the episode shape over the community index.
func Neo4jCommunityFulltextStatement(body string, limit int, partition SearchPartition) (string, map[string]any, error) {
	params := map[string]any{
		"index": neo4jCommunityFulltextIndex,
		"query": body,
		"limit": limit,
	}
	var b strings.Builder
	b.WriteString(qNeo4jNodeTextSearch)
	_, _ = fmt.Fprintf(&b, "\nWITH n AS c, score\nWHERE %s", PartitionPredicate(params, partition, "c"))
	b.WriteString(`
RETURN c.uuid AS uuid, score AS score
ORDER BY score DESC
LIMIT $limit`)
	return b.String(), params, nil
}
