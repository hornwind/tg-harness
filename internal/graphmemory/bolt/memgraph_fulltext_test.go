package bolt

import (
	"fmt"
	"slices"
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
		wantWindow := memgraphSearchLimit
		if entry.scope == "fact" {
			// The fact scope's limit is its initial completion window, not a
			// fixed candidate bound.
			wantWindow = memgraphFactSearchWindow
		}
		if params["search_limit"] != wantWindow {
			t.Fatalf("the %s statement passes the candidate limit %v, want %d", entry.scope, params["search_limit"], wantWindow)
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

// TestMemgraphEntityFulltextStatement pins the entity-scope statement against
// the recorded Memgraph form: catch-all body, explicit window above the
// internal cap, raw pre-filter document count, partition predicate, aggregate
// by identity keeping the maximum score, score descending, final limit.
func TestMemgraphEntityFulltextStatement(t *testing.T) {
	t.Parallel()
	statement, params, err := MemgraphEntityFulltextStatement("all:(alpha OR delta)", 10, nil, memgraphFixturePartition)
	if err != nil {
		t.Fatalf("MemgraphEntityFulltextStatement: %v", err)
	}
	want := `
CALL text_search.search($index, $query, {limit: $search_limit})
YIELD node AS n, score
WITH collect({node: n, score: score}) AS hits
WITH hits, size(hits) AS raw_count
UNWIND CASE
  WHEN raw_count >= $search_limit THEN [{node: null, score: null}]
  ELSE hits + [{node: null, score: null}]
END AS hit
WITH raw_count, hit.node AS n, hit.score AS score
WITH raw_count,
     CASE WHEN n IS NOT NULL AND n.group_id = $group_id
          THEN {uuid: n.uuid, score: score}
          ELSE {uuid: null, score: null}
     END AS row
WITH raw_count, row.uuid AS uuid, max(row.score) AS score
ORDER BY score DESC
WITH raw_count, collect({uuid: uuid, score: score}) AS matched
RETURN raw_count,
       [c IN matched WHERE c.uuid IS NOT NULL][0..$limit] AS candidates`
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

// TestMemgraphFactFulltextStatement pins the fact-scope statement: the native
// fact index is searched, its raw pre-join document count is reported, the
// matched projection joins back to the canonical relationship by partition,
// UUID and both exact endpoints, and the scored tail keeps only the
// unsaturated attempt's candidates.
func TestMemgraphFactFulltextStatement(t *testing.T) {
	t.Parallel()
	statement, params, err := MemgraphFactFulltextStatement("all:(alpha OR delta)", 10, nil, memgraphFixturePartition)
	if err != nil {
		t.Fatalf("MemgraphFactFulltextStatement: %v", err)
	}
	want := `
CALL text_search.search($index, $query, {limit: $search_limit})
YIELD node AS f, score
WITH collect({node: f, score: score}) AS hits
WITH hits, size(hits) AS raw_count
UNWIND CASE
  WHEN raw_count >= $search_limit THEN [{node: null, score: null}]
  ELSE hits + [{node: null, score: null}]
END AS hit
WITH raw_count, hit.node AS f, hit.score AS score
OPTIONAL MATCH (n:Entity {uuid: f.source_node_uuid, group_id: $group_id})-[e:RELATES_TO {uuid: f.uuid, group_id: $group_id}]->(m:Entity {uuid: f.target_node_uuid, group_id: $group_id})
WHERE f IS NOT NULL
  AND f:GraphMemoryFact
  AND f.group_id = $group_id
  AND size(labels(f)) = 1
  AND size([label IN labels(n) WHERE label IN $reserved_labels]) = 1
  AND size([label IN labels(m) WHERE label IN $reserved_labels]) = 1
WITH raw_count, e.uuid AS uuid, max(score) AS score
ORDER BY score DESC
WITH raw_count, collect({uuid: uuid, score: score}) AS matched
RETURN raw_count,
       [c IN matched WHERE c.uuid IS NOT NULL][0..$limit] AS candidates`
	if statement != want {
		t.Fatalf("statement =\n%s\nwant\n%s", statement, want)
	}
	wantParams := map[string]any{
		"index":        "fact_ft",
		"query":        "all:(alpha OR delta)",
		"search_limit": memgraphFactSearchWindow,
		"limit":        10,
		"group_id":     "g1",
	}
	for key, value := range wantParams {
		if params[key] != value {
			t.Fatalf("param %q = %v, want %v", key, params[key], value)
		}
	}
}

// TestMemgraphFactStatementIsolatesEveryElement pins the identity isolation of
// the canonical join: the projection carries exactly one label, each endpoint
// carries exactly one reserved label, both endpoints are typed Entity nodes,
// and the reserved list includes the projection label so an endpoint wearing it
// beside its domain label is refused.
func TestMemgraphFactStatementIsolatesEveryElement(t *testing.T) {
	t.Parallel()
	statement, params, err := MemgraphFactFulltextStatement("all:(alpha)", 10, nil, memgraphFixturePartition)
	if err != nil {
		t.Fatalf("MemgraphFactFulltextStatement: %v", err)
	}
	for _, want := range []struct {
		fragment string
		count    int
	}{
		{fragment: "size(labels(f)) = 1", count: 1},
		{fragment: "size([label IN labels(n) WHERE label IN $reserved_labels]) = 1", count: 1},
		{fragment: "size([label IN labels(m) WHERE label IN $reserved_labels]) = 1", count: 1},
		{fragment: "(n:Entity {uuid: f.source_node_uuid, group_id: $group_id})", count: 1},
		{fragment: "(m:Entity {uuid: f.target_node_uuid, group_id: $group_id})", count: 1},
		{fragment: "f:GraphMemoryFact", count: 1},
	} {
		if got := strings.Count(statement, want.fragment); got != want.count {
			t.Fatalf("the statement carries %d copies of %q, want %d:\n%s", got, want.fragment, want.count, statement)
		}
	}
	labels, ok := params["reserved_labels"].([]string)
	if !ok {
		t.Fatalf("reserved_labels = %#v", params["reserved_labels"])
	}
	if !slices.Contains(labels, factProjectionLabel) {
		t.Fatalf("the endpoint label set %v omits the projection label", labels)
	}
	for _, kind := range nodeKinds {
		if !slices.Contains(labels, string(kind)) {
			t.Fatalf("the endpoint label set %v omits the domain kind %q", labels, kind)
		}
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
WITH collect({node: n, score: score}) AS hits
WITH hits, size(hits) AS raw_count
UNWIND CASE
  WHEN raw_count >= $search_limit THEN [{node: null, score: null}]
  ELSE hits + [{node: null, score: null}]
END AS hit
WITH raw_count, hit.node AS n, hit.score AS score
WITH raw_count,
     CASE WHEN n IS NOT NULL AND n.group_id = $group_id
          THEN {uuid: n.uuid, score: score}
          ELSE {uuid: null, score: null}
     END AS row
WITH raw_count, row.uuid AS uuid, max(row.score) AS score
ORDER BY score DESC
WITH raw_count, collect({uuid: uuid, score: score}) AS matched
RETURN raw_count,
       [c IN matched WHERE c.uuid IS NOT NULL][0..$limit] AS candidates`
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
WITH collect({node: n, score: score}) AS hits
WITH hits, size(hits) AS raw_count
UNWIND CASE
  WHEN raw_count >= $search_limit THEN [{node: null, score: null}]
  ELSE hits + [{node: null, score: null}]
END AS hit
WITH raw_count, hit.node AS n, hit.score AS score
WITH raw_count,
     CASE WHEN n IS NOT NULL AND n.group_id = $group_id
          THEN {uuid: n.uuid, score: score}
          ELSE {uuid: null, score: null}
     END AS row
WITH raw_count, row.uuid AS uuid, max(row.score) AS score
ORDER BY score DESC
WITH raw_count, collect({uuid: uuid, score: score}) AS matched
RETURN raw_count,
       [c IN matched WHERE c.uuid IS NOT NULL][0..$limit] AS candidates`
	if statement != want {
		t.Fatalf("statement =\n%s\nwant\n%s", statement, want)
	}
	if params["index"] != "com_ft" {
		t.Fatalf("the community statement searched the index %v", params["index"])
	}
}

// TestMemgraphFilterBeforeLimit proves the truncation order with more
// distractors than the confirmed internal cap: the eligibility predicate sits
// before the final slice, the candidate window is larger than the distractor
// set, and the filtered row therefore survives a small limit.
func TestMemgraphFilterBeforeLimit(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	recorder.scriptRows(scopedEnvelopeRow(memgraphDistractorCount+1,
		map[string]any{"uuid": "ent-target", "score": 1.0},
	))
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
	limitAt := strings.Index(dispatched.cypher, "[0..$limit]")
	if filterAt < 0 || limitAt < 0 || filterAt > limitAt {
		t.Fatalf("the eligibility predicate is not placed before the limit:\n%s", dispatched.cypher)
	}
	if dispatched.params["search_limit"].(int) <= memgraphDistractorCount {
		t.Fatalf("the candidate window %v does not exceed the distractor count %d", dispatched.params["search_limit"], memgraphDistractorCount)
	}
}

// TestMemgraphNoClientSideTruncation proves the adapter drops no row before
// the limit: everything the statement returns is mapped, so truncation is the
// server's slice and never a second one here.
func TestMemgraphNoClientSideTruncation(t *testing.T) {
	t.Parallel()
	searcher, recorder := newMemgraphSearcher(t, memgraphFixturePartition, []string{"g1"})
	rows := make([]map[string]any, 200)
	for i := range rows {
		rows[i] = map[string]any{"uuid": fmt.Sprintf("uuid-%d", i), "score": float64(i)}
	}
	recorder.scriptRows(scopedEnvelopeRow(len(rows), rows...))
	candidates, err := searcher.NodeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "alpha"}, len(rows), 0, nil)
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
	if !strings.Contains(statement, "WITH raw_count, row.uuid AS uuid, max(row.score) AS score") {
		t.Fatalf("the statement does not aggregate by candidate identity:\n%s", statement)
	}
}
