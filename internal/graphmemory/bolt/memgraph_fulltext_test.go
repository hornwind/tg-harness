package bolt

import (
	"fmt"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// TestMemgraphScopeCoverage asserts every lexical scope has a builder the
// coverage table names, and that each builder emits the recorded procedure
// head of this dialect.
func TestMemgraphScopeCoverage(t *testing.T) {
	t.Parallel()
	partition := memgraphFixturePartition
	builders := map[string]func() (string, map[string]any, error){
		"entity": func() (string, map[string]any, error) {
			return MemgraphEntityFulltextStatement("all:(alpha)", 10, nil, partition)
		},
		"fact": func() (string, map[string]any, error) {
			return MemgraphFactFulltextStatement("all:(alpha)", 10, nil, partition)
		},
		"episode": func() (string, map[string]any, error) {
			return MemgraphEpisodeFulltextStatement("all:(alpha)", 10, partition)
		},
		"community": func() (string, map[string]any, error) {
			return MemgraphCommunityFulltextStatement("all:(alpha)", 10, partition)
		},
	}
	if len(memgraphScopeCoverage) != len(builders) {
		t.Fatalf("the coverage table names %d scopes, the dialect has %d builders", len(memgraphScopeCoverage), len(builders))
	}
	for _, entry := range memgraphScopeCoverage {
		build, present := builders[entry.scope]
		if !present {
			t.Fatalf("the coverage table names the scope %q, which has no builder", entry.scope)
		}
		if entry.test == nil {
			t.Fatalf("the coverage table entry for %q names no builder test", entry.scope)
		}
		statement, params, err := build()
		if err != nil {
			t.Fatalf("%s builder: %v", entry.scope, err)
		}
		if !strings.Contains(statement, "CALL text_search.search($index, $query, {limit: $search_limit})") {
			t.Fatalf("the %s statement does not call the recorded procedure form", entry.scope)
		}
		if params["search_limit"] != memgraphSearchLimit {
			t.Fatalf("the %s statement passes the candidate limit %v", entry.scope, params["search_limit"])
		}
	}
}

// TestMemgraphRenderTantivyBody pins the OR rewrite and the escaping of
// reserved characters. The expected bodies are authored from the recorded
// forms, not captured from the renderer.
func TestMemgraphRenderTantivyBody(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name   string
		tokens []string
		want   string
	}{
		{name: "single token", tokens: []string{"alpha"}, want: "all:(alpha)"},
		{name: "two tokens are OR-joined", tokens: []string{"alpha", "delta"}, want: "all:(alpha OR delta)"},
		{name: "survivor casing preserved", tokens: []string{"quick", "Fox"}, want: "all:(quick OR Fox)"},
		{name: "reserved characters escaped", tokens: []string{"a-b"}, want: `all:(a\-b)`},
		{name: "colon escaped", tokens: []string{"a:b"}, want: `all:(a\:b)`},
		{name: "underscore is not reserved", tokens: []string{"foo_bar"}, want: "all:(foo_bar)"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			if got := RenderTantivyBody(test.tokens); got != test.want {
				t.Fatalf("RenderTantivyBody(%v) = %q, want %q", test.tokens, got, test.want)
			}
		})
	}
}

// TestMemgraphSanitizedBodyOfStoredText pins the recorded alignment between
// the sanitizer and the engine tokenizer: stored data holding special
// characters reaches the server as the plain OR body.
func TestMemgraphSanitizedBodyOfStoredText(t *testing.T) {
	t.Parallel()
	tests := []struct {
		query string
		want  string
	}{
		{query: "C++ O'Brien foo(bar)", want: "all:(C OR O OR Brien OR foo OR bar)"},
		{query: "alpha delta", want: "all:(alpha OR delta)"},
	}
	for _, test := range tests {
		t.Run(test.query, func(t *testing.T) {
			t.Parallel()
			if got := RenderTantivyBody(SurvivingTokens(test.query)); got != test.want {
				t.Fatalf("body of %q = %q, want %q", test.query, got, test.want)
			}
		})
	}
}

// TestMemgraphOperatorWordsNeverReachTheRenderer pins the deviation that
// keeps operator words out of the query parser: they are stopwords, so the
// query is empty and nothing is dispatched.
func TestMemgraphOperatorWordsNeverReachTheRenderer(t *testing.T) {
	t.Parallel()
	for _, query := range []string{"AND", "OR", "NOT", "AND OR NOT", "and or not"} {
		if !QueryIsEmptyMirrored(query, nil) {
			t.Fatalf("the operator-word query %q was not treated as empty", query)
		}
		if tokens := SurvivingTokens(query); len(tokens) != 0 {
			t.Fatalf("the operator-word query %q survived as %v", query, tokens)
		}
	}
}

// TestMemgraphEntityFulltextStatement pins the entity-scope statement
// against the recorded Memgraph form: catch-all body, explicit candidate
// limit above the internal cap, partition predicate, aggregate by identity,
// score descending, limit last.
func TestMemgraphEntityFulltextStatement(t *testing.T) {
	t.Parallel()
	statement, params, err := MemgraphEntityFulltextStatement("all:(alpha OR delta)", 10, nil, memgraphFixturePartition)
	if err != nil {
		t.Fatalf("MemgraphEntityFulltextStatement: %v", err)
	}
	want := `
CALL text_search.search($index, $query, {limit: $search_limit})
YIELD node AS n, score
WITH n, score
WHERE n.group_id = $group_id
WITH n.uuid AS uuid, max(score) AS score
RETURN uuid, score
ORDER BY score DESC
LIMIT $limit`
	if statement != want {
		t.Fatalf("statement =\n%s\nwant\n%s", statement, want)
	}
	wantParams := map[string]any{
		"index":        "ent_ft",
		"query":        "all:(alpha OR delta)",
		"search_limit": memgraphSearchLimit,
		"limit":        10,
		"group_id":     "g1",
	}
	for key, value := range wantParams {
		if params[key] != value {
			t.Fatalf("param %q = %v, want %v", key, params[key], value)
		}
	}
}

// TestMemgraphFactFulltextStatement pins the fact-scope statement: the
// node-side representation searches entity text, then expands to the
// relationships the matched entity sources, with the partition on every
// element and no relationship text index involved.
func TestMemgraphFactFulltextStatement(t *testing.T) {
	t.Parallel()
	statement, params, err := MemgraphFactFulltextStatement("all:(alpha OR delta)", 10, nil, memgraphFixturePartition)
	if err != nil {
		t.Fatalf("MemgraphFactFulltextStatement: %v", err)
	}
	want := `
CALL text_search.search($index, $query, {limit: $search_limit})
YIELD node AS n, score
WITH n, score
WHERE n.group_id = $group_id
MATCH (n:Entity)-[e:RELATES_TO {group_id: $group_id}]->(m:Entity {group_id: $group_id})
WITH e.uuid AS uuid, max(score) AS score
RETURN uuid, score
ORDER BY score DESC
LIMIT $limit`
	if statement != want {
		t.Fatalf("statement =\n%s\nwant\n%s", statement, want)
	}
	if params["index"] != "ent_ft" {
		t.Fatalf("the fact statement searched the index %v", params["index"])
	}
	if params["group_id"] != "g1" {
		t.Fatalf("the fact statement bound the partition %v", params["group_id"])
	}
}

// TestMemgraphEpisodeFulltextStatement pins the episode-scope statement.
func TestMemgraphEpisodeFulltextStatement(t *testing.T) {
	t.Parallel()
	statement, params, err := MemgraphEpisodeFulltextStatement("all:(narrative OR lambda)", 10, memgraphFixturePartition)
	if err != nil {
		t.Fatalf("MemgraphEpisodeFulltextStatement: %v", err)
	}
	want := `
CALL text_search.search($index, $query, {limit: $search_limit})
YIELD node AS n, score
WITH n AS e, score
WHERE e.group_id = $group_id
WITH e.uuid AS uuid, max(score) AS score
RETURN uuid, score
ORDER BY score DESC
LIMIT $limit`
	if statement != want {
		t.Fatalf("statement =\n%s\nwant\n%s", statement, want)
	}
	if params["index"] != "epi_ft" {
		t.Fatalf("the episode statement searched the index %v", params["index"])
	}
}

// TestMemgraphCommunityFulltextStatement pins the community-scope statement.
func TestMemgraphCommunityFulltextStatement(t *testing.T) {
	t.Parallel()
	statement, params, err := MemgraphCommunityFulltextStatement("all:(council OR gamma)", 10, memgraphFixturePartition)
	if err != nil {
		t.Fatalf("MemgraphCommunityFulltextStatement: %v", err)
	}
	want := `
CALL text_search.search($index, $query, {limit: $search_limit})
YIELD node AS n, score
WITH n AS c, score
WHERE c.group_id = $group_id
WITH c.uuid AS uuid, max(score) AS score
RETURN uuid, score
ORDER BY score DESC
LIMIT $limit`
	if statement != want {
		t.Fatalf("statement =\n%s\nwant\n%s", statement, want)
	}
	if params["index"] != "com_ft" {
		t.Fatalf("the community statement searched the index %v", params["index"])
	}
}

// TestMemgraphFilterBeforeLimit proves the truncation order with more
// distractors than the confirmed internal cap: the eligibility predicate sits
// before the limit, the candidate window is larger than the distractor set,
// and the filtered row therefore survives a small limit.
func TestMemgraphFilterBeforeLimit(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	recorder.scriptLexical(lexicalDistractorFixture(memgraphDistractorCount, "ent-target"), "n:PilotTag", 10)
	candidates, err := searcher.NodeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "sharedtok"},
		10, 0, &search.NodeSearchFilter{NodeLabels: []string{"PilotTag"}})
	if err != nil {
		t.Fatalf("NodeCandidates: %v", err)
	}
	if len(candidates) != 1 || candidates[0].UUID != "ent-target" {
		t.Fatalf("candidates = %v, want the single filtered target", candidates)
	}
	dispatched := recorder.last(t)
	filterAt := strings.Index(dispatched.cypher, "n:PilotTag")
	limitAt := strings.Index(dispatched.cypher, "LIMIT $limit")
	if filterAt < 0 || limitAt < 0 || filterAt > limitAt {
		t.Fatalf("the eligibility predicate is not placed before the limit:\n%s", dispatched.cypher)
	}
	if dispatched.params["search_limit"].(int) <= memgraphDistractorCount {
		t.Fatalf("the candidate window %v does not exceed the distractor count %d", dispatched.params["search_limit"], memgraphDistractorCount)
	}
}

// TestMemgraphNoClientSideTruncation proves the adapter drops no row before
// the limit: everything the statement returns is mapped, so truncation is the
// server's limit and never a second one here.
func TestMemgraphNoClientSideTruncation(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	rows := make([]map[string]any, 200)
	for i := range rows {
		rows[i] = map[string]any{"uuid": fmt.Sprintf("uuid-%d", i), "score": float64(i)}
	}
	recorder.scriptRows(rows...)
	candidates, err := searcher.NodeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "alpha"}, 10, 0, nil)
	if err != nil {
		t.Fatalf("NodeCandidates: %v", err)
	}
	if len(candidates) != len(rows) {
		t.Fatalf("the adapter returned %d candidates of %d rows", len(candidates), len(rows))
	}
}

// TestMemgraphDedupeKeepsMaximumScore pins the aggregate that collapses the
// per-property documents of one candidate into one rank position; the
// statement carries the aggregation, so a duplicate cannot occupy the limit.
func TestMemgraphDedupeKeepsMaximumScore(t *testing.T) {
	t.Parallel()
	statement, _, err := MemgraphEntityFulltextStatement("all:(alpha)", 10, nil, memgraphFixturePartition)
	if err != nil {
		t.Fatalf("MemgraphEntityFulltextStatement: %v", err)
	}
	if !strings.Contains(statement, "WITH n.uuid AS uuid, max(score) AS score") {
		t.Fatalf("the statement does not aggregate by candidate identity:\n%s", statement)
	}
}
