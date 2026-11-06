package bolt

import (
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// TestNeo4jScopeCoverage asserts every lexical scope has a builder the
// coverage table names, and that each builder emits the recorded procedure
// head of this dialect with no options map.
func TestNeo4jScopeCoverage(t *testing.T) {
	t.Parallel()
	partition := neo4jFixturePartition
	builders := map[string]func() (string, map[string]any, error){
		"entity": func() (string, map[string]any, error) {
			return Neo4jEntityFulltextStatement("(alpha)", 10, nil, partition)
		},
		"fact": func() (string, map[string]any, error) {
			return Neo4jFactFulltextStatement("(alpha)", 10, nil, partition)
		},
		"episode": func() (string, map[string]any, error) {
			return Neo4jEpisodeFulltextStatement("(alpha)", 10, partition)
		},
		"community": func() (string, map[string]any, error) {
			return Neo4jCommunityFulltextStatement("(alpha)", 10, partition)
		},
	}
	if len(neo4jScopeCoverage) != len(builders) {
		t.Fatalf("the coverage table names %d scopes, the dialect has %d builders", len(neo4jScopeCoverage), len(builders))
	}
	for _, entry := range neo4jScopeCoverage {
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
		if !strings.Contains(statement, "CALL db.index.fulltext.query") {
			t.Fatalf("the %s statement does not call the recorded procedure family", entry.scope)
		}
		if strings.Contains(statement, "{limit:") {
			t.Fatalf("the %s statement passes an options limit, which truncates before the predicates:\n%s", entry.scope, statement)
		}
		if params["limit"] != 10 || params["group_id"] != "g1" {
			t.Fatalf("the %s statement bound %v", entry.scope, params)
		}
	}
}

// TestNeo4jRenderLuceneBody pins the OR body and the escaping of reserved
// characters. The expected bodies are authored from the recorded forms.
func TestNeo4jRenderLuceneBody(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name   string
		tokens []string
		want   string
	}{
		{name: "single token", tokens: []string{"alpha"}, want: "(alpha)"},
		{name: "two tokens are pipe-joined", tokens: []string{"alpha", "delta"}, want: "(alpha | delta)"},
		{name: "survivor casing preserved", tokens: []string{"quick", "Fox"}, want: "(quick | Fox)"},
		{name: "reserved characters escaped", tokens: []string{"a-b"}, want: `(a\-b)`},
		{name: "wildcard escaped", tokens: []string{"a*b"}, want: `(a\*b)`},
		{name: "underscore is not reserved", tokens: []string{"foo_bar"}, want: "(foo_bar)"},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			if got := RenderLuceneBody(test.tokens); got != test.want {
				t.Fatalf("RenderLuceneBody(%v) = %q, want %q", test.tokens, got, test.want)
			}
		})
	}
}

// TestNeo4jSanitizedBodyOfStoredText pins the recorded alignment between the
// sanitizer and the parser: stored data holding special characters reaches the
// server as the plain pipe body.
func TestNeo4jSanitizedBodyOfStoredText(t *testing.T) {
	t.Parallel()
	tests := []struct {
		query string
		want  string
	}{
		{query: "C++ O'Brien foo(bar)", want: "(C | O | Brien | foo | bar)"},
		{query: "quick brown Fox lazy dog", want: "(quick | brown | Fox | lazy | dog)"},
	}
	for _, test := range tests {
		t.Run(test.query, func(t *testing.T) {
			t.Parallel()
			if got := RenderLuceneBody(SurvivingTokens(test.query)); got != test.want {
				t.Fatalf("body of %q = %q, want %q", test.query, got, test.want)
			}
		})
	}
}

// TestNeo4jOperatorWordsNeverReachTheParser pins the accepted deviation: the
// stopword list removes operator words, which the parser would reject.
func TestNeo4jOperatorWordsNeverReachTheParser(t *testing.T) {
	t.Parallel()
	for _, query := range []string{"AND", "OR", "NOT", "and or not"} {
		if !QueryIsEmptyMirrored(query, nil) {
			t.Fatalf("the operator-word query %q was not treated as empty", query)
		}
		if tokens := SurvivingTokens(query); len(tokens) != 0 {
			t.Fatalf("the operator-word query %q survived as %v", query, tokens)
		}
	}
}

// TestNeo4jEntityFulltextStatement pins the entity-scope statement against the
// recorded form: no options map, the partition predicate on the yield, score
// descending, limit last.
func TestNeo4jEntityFulltextStatement(t *testing.T) {
	t.Parallel()
	statement, params, err := Neo4jEntityFulltextStatement("(alpha | delta)", 10, nil, neo4jFixturePartition)
	if err != nil {
		t.Fatalf("Neo4jEntityFulltextStatement: %v", err)
	}
	want := `
CALL db.index.fulltext.queryNodes($index, $query)
YIELD node AS n, score
WITH n, score
WHERE n.group_id = $group_id
RETURN n.uuid AS uuid, score AS score
ORDER BY score DESC
LIMIT $limit`
	if statement != want {
		t.Fatalf("statement =\n%s\nwant\n%s", statement, want)
	}
	wantParams := map[string]any{"index": "ent_ft", "query": "(alpha | delta)", "limit": 10, "group_id": "g1"}
	for key, value := range wantParams {
		if params[key] != value {
			t.Fatalf("param %q = %v, want %v", key, params[key], value)
		}
	}
}

// TestNeo4jFactFulltextStatement pins the fact-scope statement: the true
// relationship index searches fact text directly, and the endpoint labels are
// asserted as the recorded head does.
func TestNeo4jFactFulltextStatement(t *testing.T) {
	t.Parallel()
	statement, params, err := Neo4jFactFulltextStatement("(alpha | delta)", 10, nil, neo4jFixturePartition)
	if err != nil {
		t.Fatalf("Neo4jFactFulltextStatement: %v", err)
	}
	want := `
CALL db.index.fulltext.queryRelationships($index, $query)
YIELD relationship AS rel, score
WITH rel AS e, score, startNode(rel) AS n, endNode(rel) AS m
WHERE n:Entity AND m:Entity
WITH e, score, n, m
WHERE e.group_id = $group_id
RETURN e.uuid AS uuid, score AS score
ORDER BY score DESC
LIMIT $limit`
	if statement != want {
		t.Fatalf("statement =\n%s\nwant\n%s", statement, want)
	}
	if params["index"] != "rel_ft" {
		t.Fatalf("the fact statement searched the index %v", params["index"])
	}
}

// TestNeo4jEpisodeFulltextStatement pins the episode-scope statement.
func TestNeo4jEpisodeFulltextStatement(t *testing.T) {
	t.Parallel()
	statement, params, err := Neo4jEpisodeFulltextStatement("(narrative | lambda)", 10, neo4jFixturePartition)
	if err != nil {
		t.Fatalf("Neo4jEpisodeFulltextStatement: %v", err)
	}
	want := `
CALL db.index.fulltext.queryNodes($index, $query)
YIELD node AS n, score
WITH n AS e, score
WHERE e.group_id = $group_id
RETURN e.uuid AS uuid, score AS score
ORDER BY score DESC
LIMIT $limit`
	if statement != want {
		t.Fatalf("statement =\n%s\nwant\n%s", statement, want)
	}
	if params["index"] != "epi_ft" {
		t.Fatalf("the episode statement searched the index %v", params["index"])
	}
}

// TestNeo4jCommunityFulltextStatement pins the community-scope statement.
func TestNeo4jCommunityFulltextStatement(t *testing.T) {
	t.Parallel()
	statement, params, err := Neo4jCommunityFulltextStatement("(council | gamma)", 10, neo4jFixturePartition)
	if err != nil {
		t.Fatalf("Neo4jCommunityFulltextStatement: %v", err)
	}
	want := `
CALL db.index.fulltext.queryNodes($index, $query)
YIELD node AS n, score
WITH n AS c, score
WHERE c.group_id = $group_id
RETURN c.uuid AS uuid, score AS score
ORDER BY score DESC
LIMIT $limit`
	if statement != want {
		t.Fatalf("statement =\n%s\nwant\n%s", statement, want)
	}
	if params["index"] != "com_ft" {
		t.Fatalf("the community statement searched the index %v", params["index"])
	}
}

// TestNeo4jFilterBeforeLimit proves the truncation order with more distractors
// than the candidate window: the eligibility predicate sits before the limit
// and the procedure keeps no options map of its own.
func TestNeo4jFilterBeforeLimit(t *testing.T) {
	t.Parallel()
	searcher, recorder := newNeo4jSearcher(t, neo4jFixturePartition, []string{"g1"})
	recorder.scriptLexical(neo4jDistractorFixture(neo4jDistractorCount, "ent-target"), "n:PilotTag", 10)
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
	if strings.Contains(dispatched.cypher, "{limit:") {
		t.Fatalf("the dispatched statement carries an options limit:\n%s", dispatched.cypher)
	}
}

// TestNeo4jKeepsOneRowPerCandidate pins the dialect divergence: this provider
// yields one row per indexed node, so its statements carry no identity
// aggregation, unlike the other provider's.
func TestNeo4jKeepsOneRowPerCandidate(t *testing.T) {
	t.Parallel()
	statement, _, err := Neo4jEntityFulltextStatement("(alpha)", 10, nil, neo4jFixturePartition)
	if err != nil {
		t.Fatalf("Neo4jEntityFulltextStatement: %v", err)
	}
	if strings.Contains(statement, "max(score)") {
		t.Fatalf("the statement aggregates, which this provider does not need:\n%s", statement)
	}
}

// TestNeo4jNoClientSideTruncation proves the adapter maps every returned row
// instead of applying a second limit.
func TestNeo4jNoClientSideTruncation(t *testing.T) {
	t.Parallel()
	searcher, recorder := newNeo4jSearcher(t, neo4jFixturePartition, []string{"g1"})
	rows := make([]map[string]any, 200)
	for i := range rows {
		rows[i] = map[string]any{"uuid": "uuid-x", "score": float64(i)}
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
