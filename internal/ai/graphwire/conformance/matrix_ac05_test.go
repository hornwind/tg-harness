package conformance

import (
	"cmp"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/bolt"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// Search acceptance gates. Every leg runs through the factory-built stack and
// compares provider output against the arithmetic oracle layer only: the
// similarity scale, the threshold boundary, the filter surface, the
// completion of a native match set and the partition routing are all derived
// in oracles_test.go from the authored fixture vectors, never captured from a
// running adapter.
//
// Two kinds of population appear here. Semantic content is written through
// the production pipeline (an episode or a triplet). Bulk fixture rows are
// written through the observation connection, exactly the operator-shaped
// work the backfill runbook assigns to a human: the system under test is
// always the factory-built stack, and the observation connection never
// produces an expectation.

const (
	// ac05SeedBatch bounds one fixture write statement. The batches keep a
	// single statement small enough that every provider finishes it well
	// inside its own statement bound.
	ac05SeedBatch = 250

	// ac05DistractorFact is the filler fact of every beyond-cap fixture. It
	// carries the query term twice in three tokens, so every filler outranks a
	// longer single-occurrence target under any term-frequency or length
	// normalization, and the target's rank is fixed by the fixture rather than
	// by an engine's scoring formula.
	ac05DistractorFact = "quasar quasar ledger"

	// ac05IndexDeadline bounds the wait for the store to index the fixture rows
	// written through the observation connection.
	ac05IndexDeadline = 30 * time.Second

	// ac05IndexPoll is the interval between index-observation reads.
	ac05IndexPoll = 50 * time.Millisecond

	// ac05BeyondCapCount is the number of authored distractor rows the
	// graph-key provider receives: above the recorded internal candidate cap.
	ac05BeyondCapCount = corpusDistractorCount

	// ac05BeyondWindowCount is the row count the Bolt providers receive: above
	// the fact scope's initial native window, so a provider that treats that
	// window as a bound loses the eligible target instead of recovering it.
	ac05BeyondWindowCount = 5200

	// ac05ThresholdEpsilon is the distance below a score boundary that must
	// flip a candidate from excluded to kept.
	ac05ThresholdEpsilon = 1e-6

	// ac05ScoreTolerance is the comparison tolerance of a derived score.
	ac05ScoreTolerance = 1e-9

	// ac05SnapshotDeadline bounds one barrier-controlled run.
	ac05SnapshotDeadline = 60 * time.Second
)

// ac05Candidate is one candidate of a vector-oracle comparison: the text a
// result carries and the vector the fixture store holds for it. Keeping the
// vector next to the text lets the same oracle cover entities, facts and
// communities, whose texts are indexed and embedded by different paths.
type ac05Candidate struct {
	Text   string
	Vector []float32
}

// ac05EntityCandidates derives the candidate list of an entity or fact scope
// from the text set, whose vectors the fixture embedder assigns by text.
func ac05EntityCandidates(texts []string) []ac05Candidate {
	out := make([]ac05Candidate, 0, len(texts))
	for _, text := range texts {
		out = append(out, ac05Candidate{Text: text, Vector: fixtureVector(text)})
	}
	return out
}

// ac05Survivors is the oracle's answer for one threshold: the texts whose
// normalized similarity strictly exceeds the threshold, most similar first.
// A score equal to the threshold is excluded, which is the boundary the
// strict-exclusion gate pins.
func ac05Survivors(query string, candidates []ac05Candidate, minScore float64) []string {
	queryVector := ac05Widen(fixtureVector(query))
	type scored struct {
		text  string
		score float64
	}
	kept := make([]scored, 0, len(candidates))
	for _, candidate := range candidates {
		score := vectorScore(queryVector, ac05Widen(candidate.Vector))
		if score > minScore {
			kept = append(kept, scored{text: candidate.Text, score: score})
		}
	}
	slices.SortStableFunc(kept, func(a, b scored) int {
		if a.score != b.score {
			return cmp.Compare(b.score, a.score)
		}
		return strings.Compare(a.text, b.text)
	})
	out := make([]string, 0, len(kept))
	for _, entry := range kept {
		out = append(out, entry.text)
	}
	return out
}

// ac05Widen converts a fixture vector to the oracle layer's numeric width.
func ac05Widen(vector []float32) []float64 {
	out := make([]float64, len(vector))
	for i, value := range vector {
		out[i] = float64(value)
	}
	return out
}

// ac05ExactProbe turns a production flat recipe into an exact similarity
// probe: one cosine method, rank fusion over that single list, and a
// reranker minimum that never drops the method's own answer. The recipe is
// cloned, so no shared production value is mutated.
func ac05ExactProbe(base search.Recipe, minScore float64) *search.Recipe {
	probe := base.Clone()
	probe.Name = fmt.Sprintf("%s-ac05-exact", base.Name)
	probe.Methods = []search.Method{search.MethodCosineSimilarity}
	probe.Reranker = search.RerankerRRF
	probe.Limit = 10
	probe.MinScore = minScore
	probe.RerankerMinScore = 0
	return probe
}

// ac05LexicalProbe is the text-only counterpart of ac05ExactProbe: one
// fulltext method, fused the same way.
func ac05LexicalProbe(base search.Recipe) *search.Recipe {
	probe := base.Clone()
	probe.Name = fmt.Sprintf("%s-ac05-lexical", base.Name)
	probe.Methods = []search.Method{search.MethodBM25}
	probe.Reranker = search.RerankerRRF
	probe.Limit = 10
	probe.RerankerMinScore = 0
	return probe
}

// ac05CandidateWindow is the per-method candidate budget the production edge
// recipe requests: the recipe doubles the caller's limit and the statement
// applies that budget as its own bound. A fixture places its target beyond
// this window, not beyond an arbitrary larger one.
func ac05CandidateWindow(probe *search.Recipe) int {
	return 2 * probe.Limit
}

// ac05ExactNodeFilter forces the exact similarity scan of the entity scope: a
// set filter field makes the dispatch exact on every provider, and every
// entity already carries the built-in kind label, so the candidate set stays
// the same.
func ac05ExactNodeFilter() *search.NodeSearchFilter {
	return &search.NodeSearchFilter{NodeLabels: []string{"Entity"}}
}

// ac05TraversalProbe is the breadth-first probe over a flat recipe. The
// origins travel as call input, not as recipe content, because a traversal is
// parameterized per call.
func ac05TraversalProbe(base search.Recipe) *search.Recipe {
	probe := base.Clone()
	probe.Name = fmt.Sprintf("%s-ac05-bfs", base.Name)
	probe.Methods = []search.Method{search.MethodBFS}
	probe.Reranker = search.RerankerRRF
	probe.Limit = 10
	probe.RerankerMinScore = 0
	return probe
}

// ac05SearchTraversal runs one traversal from the supplied origins. The query
// text is not blank because the search entry answers a blank query with an
// empty result before any method dispatches; a traversal recipe consumes no
// text, so the value is a neutral token.
func ac05SearchTraversal(t *testing.T, env *matrixEnv, group string, recipe *search.Recipe, origins []string) search.Results {
	t.Helper()
	results, err := env.gm.Search(t.Context(), search.SearchInput{
		Query:              "traverse",
		GroupIDs:           []string{group},
		Recipe:             recipe,
		BFSOriginNodeUUIDs: origins,
	})
	if err != nil {
		t.Fatalf("the %s traversal in %q failed: %v", env.target.provider, group, err)
	}
	return results
}

// ac05PairingProbe is the per-entity score probe: one cosine method and the
// MMR stage at unit lambda. With a single method list and lambda 1 the MMR
// score reduces to the query-candidate cosine, so every returned item carries
// its own similarity instead of a rank constant - which is what lets the
// pairing gate detect a shuffled score list.
func ac05PairingProbe(base search.Recipe) *search.Recipe {
	probe := base.Clone()
	probe.Name = fmt.Sprintf("%s-ac05-pairing", base.Name)
	probe.Methods = []search.Method{search.MethodCosineSimilarity}
	probe.Reranker = search.RerankerMMR
	probe.MMRLambda = 1
	probe.Limit = 10
	probe.MinScore = -1
	probe.RerankerMinScore = -2
	return probe
}

// ac05Search runs one search through the production stack.
func ac05Search(t *testing.T, env *matrixEnv, query string, group string, recipe *search.Recipe, edgeFilter *search.EdgeSearchFilter, nodeFilter *search.NodeSearchFilter) search.Results {
	t.Helper()
	results, err := env.gm.Search(t.Context(), search.SearchInput{
		Query:      query,
		GroupIDs:   []string{group},
		Recipe:     recipe,
		EdgeFilter: edgeFilter,
		NodeFilter: nodeFilter,
	})
	if err != nil {
		t.Fatalf("the %s search for %q in %q failed: %v", env.target.provider, query, group, err)
	}
	return results
}

// ac05FactTexts lists the facts of an edge answer.
func ac05FactTexts(edges []models.EntityEdge) []string {
	out := make([]string, 0, len(edges))
	for _, edge := range edges {
		out = append(out, edge.Fact)
	}
	return out
}

// ac05CommunityNames lists the names of a community answer.
func ac05CommunityNames(communities []models.CommunityNode) []string {
	out := make([]string, 0, len(communities))
	for _, community := range communities {
		out = append(out, community.Name)
	}
	return out
}

// assertOracleCut compares one retrieval at one threshold against the oracle.
func assertOracleCut(t *testing.T, provider, scope, query string, minScore float64, got []string, candidates []ac05Candidate) {
	t.Helper()
	want := ac05Survivors(query, candidates, minScore)
	if !slices.Equal(got, want) {
		t.Fatalf("%s %s scope at min_score %v returned %v, the score oracle predicts %v: a candidate whose similarity equals the threshold must be excluded and one above it must be kept",
			provider, scope, minScore, got, want)
	}
}

// ac05UUID renders one fixture identity. The seed separates tests so two
// fixtures never collide inside one partition.
func ac05UUID(seed, index int) string {
	return fmt.Sprintf("%08x-0000-4000-8000-%012d", seed, index)
}

// ac05RowBatch renders a fixture row batch in the parameter shape the
// provider's client accepts: the FalkorDB client walks []any of maps, the
// Bolt driver takes the slice directly.
func ac05RowBatch(provider string, rows []map[string]any) map[string]any {
	if provider == providerFalkorDB {
		padded := make([]any, len(rows))
		for i, row := range rows {
			padded[i] = row
		}
		return map[string]any{"rows": padded}
	}
	return map[string]any{"rows": rows}
}

// seedRows writes fixture rows through the observation connection in bounded
// batches. The rows are population, not expectations: the search under test
// still runs only through the factory-built stack.
func seedRows(t *testing.T, env *matrixEnv, group, statement string, rows []map[string]any) {
	t.Helper()
	for _, batch := range slices.Collect(slices.Chunk(rows, ac05SeedBatch)) {
		env.observer.execWrite(t, group, statement, ac05RowBatch(env.target.provider, batch))
	}
}

// seedEntitiesStatement writes entity fixtures of one partition. It carries
// no embedding column, so a lexical fixture holds no accidental vector
// content.
func seedEntitiesStatement() string {
	return `
UNWIND $rows AS row
MERGE (n:Entity {uuid: row.uuid, group_id: row.group_id})
SET n = {uuid: row.uuid, group_id: row.group_id, name: row.name, summary: row.summary}`
}

// seedCommunitiesStatement writes community fixtures of one partition. The
// provider's own vector-writing form is used, because a stored embedding the
// engine cannot index would make the exact scan read a value the pipeline
// could never write.
func seedCommunitiesStatement(provider string) string {
	if provider == providerFalkorDB {
		return `
UNWIND $rows AS row
MERGE (c:Community {uuid: row.uuid, group_id: row.group_id})
SET c = {uuid: row.uuid, group_id: row.group_id, name: row.name, summary: row.summary, created_at: row.created_at}
WITH c, row
SET c.name_embedding = vecf32(row.name_embedding)`
	}
	return `
UNWIND $rows AS row
MERGE (c:Community {uuid: row.uuid, group_id: row.group_id})
SET c = {uuid: row.uuid, group_id: row.group_id, name: row.name, summary: row.summary, created_at: row.created_at, name_embedding: row.name_embedding}`
}

// seedFactsStatement writes relationship fixtures of one partition. The
// Memgraph form also writes the derived fact projection, because that
// provider reaches fact text through the projection and a canonical edge
// without one is not a searchable fact there.
func seedFactsStatement(provider string) string {
	if provider == providerMemgraph {
		return fmt.Sprintf(`
UNWIND $rows AS row
MATCH (a:Entity {uuid: row.source_uuid, group_id: row.group_id})
MATCH (b:Entity {uuid: row.target_uuid, group_id: row.group_id})
MERGE (a)-[r:RELATES_TO {uuid: row.uuid, group_id: row.group_id}]->(b)
SET r = {uuid: row.uuid, source_node_uuid: row.source_uuid, target_node_uuid: row.target_uuid, name: row.name, fact: row.fact, group_id: row.group_id, created_at: row.created_at}
MERGE (f:%s {uuid: row.uuid, group_id: row.group_id})
SET f = {uuid: row.uuid, group_id: row.group_id, source_node_uuid: row.source_uuid, target_node_uuid: row.target_uuid, name: row.name, fact: row.fact}`, derivedFactRecordLabel)
	}
	return `
UNWIND $rows AS row
MATCH (a:Entity {uuid: row.source_uuid, group_id: row.group_id})
MATCH (b:Entity {uuid: row.target_uuid, group_id: row.group_id})
MERGE (a)-[r:RELATES_TO {uuid: row.uuid, group_id: row.group_id}]->(b)
SET r = {uuid: row.uuid, source_node_uuid: row.source_uuid, target_node_uuid: row.target_uuid, name: row.name, fact: row.fact, group_id: row.group_id, created_at: row.created_at}`
}

// ac05SeedCreatedAt is the fixture timestamp written onto seeded rows. It
// travels as a Python-ISO string because that is the stored shape hydration
// parses.
const ac05SeedCreatedAt = "2026-03-04T09:15:00+00:00"

// seedEndpointPair writes the two entity endpoints one fact fixture needs and
// returns their identities.
func seedEndpointPair(t *testing.T, env *matrixEnv, group string, seed int) (string, string) {
	t.Helper()
	source := ac05UUID(seed, 1)
	target := ac05UUID(seed, 2)
	rows := []map[string]any{
		{"uuid": source, "group_id": group, "name": fmt.Sprintf("%s source", group), "summary": ""},
		{"uuid": target, "group_id": group, "name": fmt.Sprintf("%s target", group), "summary": ""},
	}
	seedRows(t, env, group, seedEntitiesStatement(), rows)
	return source, target
}

// seedFactRows writes fact fixtures in the provider's shape.
func seedFactRows(t *testing.T, env *matrixEnv, group string, rows []map[string]any) {
	t.Helper()
	seedRows(t, env, group, seedFactsStatement(env.target.provider), rows)
}

// ac05FactRow renders one fact fixture row.
func ac05FactRow(uuid, group, source, target, name, fact string) map[string]any {
	return map[string]any{
		"uuid":        uuid,
		"group_id":    group,
		"source_uuid": source,
		"target_uuid": target,
		"name":        name,
		"fact":        fact,
		"created_at":  ac05SeedCreatedAt,
	}
}

// ac05CapQuery is the term every beyond-cap fixture repeats.
const ac05CapQuery = "quasar"

// awaitFactIndex waits until a query observes the whole authored match set and
// returns that settled answer, so the caller can read the target's rank from
// the same observation instead of issuing a second full-size query. Rows
// written through the observation connection are visible to the store before
// the engine finishes indexing them, so a read landing in that window sees a
// short match set and a filter over an incomplete window would fail a correct
// provider. Two consecutive reads of the full size count as settled.
func awaitFactIndex(t *testing.T, env *matrixEnv, group string, want int) search.Results {
	t.Helper()
	probe := ac05WithLimit(ac05LexicalProbe(search.EdgeHybridRRF), want)
	deadline := time.Now().Add(ac05IndexDeadline)
	previous := -1
	results := ac05Search(t, env, ac05CapQuery, group, probe, nil, nil)
	for len(results.Edges) != want || len(results.Edges) != previous {
		if time.Now().After(deadline) {
			t.Fatalf("%s did not index the %d authored rows of partition %q within %s: the last read observed %d matching documents",
				env.target.provider, want, group, ac05IndexDeadline, len(results.Edges))
		}
		previous = len(results.Edges)
		time.Sleep(ac05IndexPoll)
		results = ac05Search(t, env, ac05CapQuery, group, probe, nil, nil)
	}
	return results
}

// ac05SeedVectorTriple writes the three entity fixtures whose vectors against
// the "ada liggett" query are the canonical aligned, orthogonal and opposed
// triple. The names are the fixture embedder's keys, so the pipeline derives
// exactly the authored vectors.
func ac05SeedVectorTriple(t *testing.T, env *matrixEnv, group string) {
	t.Helper()
	triplets := []struct {
		source   string
		target   string
		fact     string
		relation string
	}{
		{source: "ada liggett", target: "copper launch", fact: "calm entry one", relation: "LINKED"},
		{source: "night tide", target: "ada liggett", fact: "calm entry two", relation: "LINKED"},
	}
	for _, triplet := range triplets {
		if _, err := env.gm.AddTripletScoped(t.Context(), graphmemory.ScopedTripletInput{
			GroupID:    group,
			SourceName: triplet.source,
			TargetName: triplet.target,
			EdgeName:   triplet.relation,
			Fact:       triplet.fact,
		}); err != nil {
			t.Fatalf("seeding the %s vector fixture triplet failed: %v", env.target.provider, err)
		}
	}
}

// ac05SeedFactTriple writes three fact fixtures whose embedded texts are the
// canonical triple.
func ac05SeedFactTriple(t *testing.T, env *matrixEnv, group string) []models.EntityEdge {
	t.Helper()
	out := make([]models.EntityEdge, 0, 3)
	for i, fact := range []string{"ada liggett", "copper launch", "night tide"} {
		result, err := env.gm.AddTripletScoped(t.Context(), graphmemory.ScopedTripletInput{
			GroupID:    group,
			SourceName: fmt.Sprintf("triple source %d", i),
			TargetName: fmt.Sprintf("triple target %d", i),
			EdgeName:   "TRIPLE",
			Fact:       fact,
		})
		if err != nil {
			t.Fatalf("seeding the %s fact vector fixture failed: %v", env.target.provider, err)
		}
		out = append(out, result.Edges...)
	}
	return out
}

// ac05SeedCommunityTriple writes three community fixtures carrying the
// canonical triple. Community text is authored by the extraction model, so
// the vectors are supplied directly here, in the provider's own vector
// storage form.
func ac05SeedCommunityTriple(t *testing.T, env *matrixEnv, group string) []ac05Candidate {
	t.Helper()
	names := []string{"community alpha marker", "community beta marker", "community gamma marker"}
	vectors := [][]float32{{1, 0, 0, 0}, {0, 1, 0, 0}, {-1, 0, 0, 0}}
	rows := make([]map[string]any, 0, len(names))
	candidates := make([]ac05Candidate, 0, len(names))
	for i, name := range names {
		vector := ac05Widen(vectors[i])
		embedding := make([]any, len(vector))
		for j, value := range vector {
			embedding[j] = value
		}
		rows = append(rows, map[string]any{
			"uuid":           ac05UUID(0x0c05, i),
			"group_id":       group,
			"name":           name,
			"summary":        "",
			"created_at":     ac05SeedCreatedAt,
			"name_embedding": embedding,
		})
		candidates = append(candidates, ac05Candidate{Text: name, Vector: vectors[i]})
	}
	seedRows(t, env, group, seedCommunitiesStatement(env.target.provider), rows)
	return candidates
}

// TestAC05_VectorOracleTriples proves the similarity scale of every scope on
// every provider is the independently derived (raw + 1) / 2: the surviving
// set at each threshold cut is exactly the set the arithmetic predicts, and
// the canonical aligned, orthogonal and opposed vectors land on 1, 0.5 and 0.
func TestAC05_VectorOracleTriples(t *testing.T) {
	runEnvGate(t, caseAC05VectorOracleTriples, func(t *testing.T, env *matrixEnv) {
		query := "ada liggett"

		// The triple itself, before any provider is compared: aligned 1,
		// orthogonal 0.5, opposed 0.
		triple := ac05EntityCandidates([]string{"ada liggett", "copper launch", "night tide"})
		for i, want := range []float64{1, 0.5, 0} {
			got := vectorScore(ac05Widen(fixtureVector(query)), ac05Widen(triple[i].Vector))
			if abs(got-want) > ac05ScoreTolerance {
				t.Fatalf("the authored triple is not %v at position %d: %v", want, i, got)
			}
		}

		t.Run("entity", func(t *testing.T) {
			group := testGroup(t, "vecent")
			env.observer.purgeGroupOnCleanup(t, group)
			ac05SeedVectorTriple(t, env, group)
			candidates := ac05EntityCandidates([]string{"ada liggett", "copper launch", "night tide"})

			for _, cut := range []float64{1 - ac05ThresholdEpsilon, 0.5, 0.5 - ac05ThresholdEpsilon, -1} {
				// A set filter field selects the exact scan on every provider,
				// so the scores compared below are the scan's own arithmetic
				// rather than an approximate index's answer.
				results := ac05Search(t, env, query, group, ac05ExactProbe(search.NodeHybridRRF, cut), nil, ac05ExactNodeFilter())
				assertOracleCut(t, env.target.provider, "entity", query, cut, nodeNames(results.Nodes), candidates)
			}
		})

		t.Run("fact", func(t *testing.T) {
			group := testGroup(t, "vecfact")
			env.observer.purgeGroupOnCleanup(t, group)
			ac05SeedFactTriple(t, env, group)
			candidates := ac05EntityCandidates([]string{"ada liggett", "copper launch", "night tide"})

			for _, cut := range []float64{1 - ac05ThresholdEpsilon, 0.5, 0.5 - ac05ThresholdEpsilon, -1} {
				results := ac05Search(t, env, query, group, ac05ExactProbe(search.EdgeHybridRRF, cut),
					&search.EdgeSearchFilter{EdgeTypes: []string{"TRIPLE"}}, nil)
				assertOracleCut(t, env.target.provider, "fact", query, cut, ac05FactTexts(results.Edges), candidates)
			}
		})

		t.Run("community", func(t *testing.T) {
			group := testGroup(t, "veccom")
			env.observer.purgeGroupOnCleanup(t, group)
			candidates := ac05SeedCommunityTriple(t, env, group)

			for _, cut := range []float64{1 - ac05ThresholdEpsilon, 0.5, 0.5 - ac05ThresholdEpsilon, -1} {
				results := ac05Search(t, env, query, group, ac05ExactProbe(search.CommunityHybridRRF, cut), nil, nil)
				assertOracleCut(t, env.target.provider, "community", query, cut, ac05CommunityNames(results.Communities), candidates)
			}
		})
	})
}

// TestAC05_ThresholdStrictExclusion proves the threshold comparison is
// strict at both ends of the scale: a candidate whose normalized score is
// exactly the minimum is excluded, and the same candidate is kept the moment
// the minimum drops below it.
func TestAC05_ThresholdStrictExclusion(t *testing.T) {
	runEnvGate(t, caseAC05ThresholdStrictExclusion, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "strict")
		env.observer.purgeGroupOnCleanup(t, group)
		ac05SeedVectorTriple(t, env, group)

		query := "ada liggett"
		aligned := "ada liggett"
		orthogonal := "copper launch"

		cases := []struct {
			name string
			cut  float64
			want []string
		}{
			{
				// The orthogonal candidate scores exactly 0.5, so a minimum of
				// 0.5 must drop it.
				name: "score equal to the minimum is excluded",
				cut:  0.5,
				want: []string{aligned},
			},
			{
				name: "score above the minimum minus epsilon is kept",
				cut:  0.5 - ac05ThresholdEpsilon,
				want: []string{aligned, orthogonal},
			},
			{
				// The aligned candidate scores exactly 1, so even the top of
				// the scale obeys the strict comparison.
				name: "score equal to the top of the scale is excluded",
				cut:  1,
				want: []string{},
			},
			{
				name: "score above the top minus epsilon is kept",
				cut:  1 - ac05ThresholdEpsilon,
				want: []string{aligned},
			},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				results := ac05Search(t, env, query, group, ac05ExactProbe(search.NodeHybridRRF, tc.cut), nil, ac05ExactNodeFilter())
				if got := nodeNames(results.Nodes); !slices.Equal(got, tc.want) {
					t.Fatalf("%s entity scope at min_score %v returned %v, want %v", env.target.provider, tc.cut, got, tc.want)
				}
			})
		}
	})
}

// TestAC05_FiltersBeforeLimitsBeyondCap proves eligibility is decided before
// any candidate bound: a matching population larger than every recorded
// internal cap still yields the one row the filter selects, however low it
// ranks. The second half exercises the exposed filter surface - edge type,
// identity, both endpoints, endpoint labels and the date operators including
// their three-valued-logic behavior on unset dates.
func TestAC05_FiltersBeforeLimitsBeyondCap(t *testing.T) {
	runEnvGate(t, caseAC05FiltersBeforeLimitsBeyondCap, func(t *testing.T, env *matrixEnv) {
		t.Run("beyond-cap", func(t *testing.T) {
			group := testGroup(t, "cap")
			env.observer.purgeGroupOnCleanup(t, group)
			// Readiness installs the lexical schema, so the fixture rows are
			// written into an already indexed store.
			firstRead(t, env.gm, group)

			count := ac05BeyondCapCount
			if env.target.provider != providerFalkorDB {
				count = ac05BeyondWindowCount
			}

			source, target := seedEndpointPair(t, env, group, 0x0ca9)
			distractors := corpusDistractors(count)
			rows := make([]map[string]any, 0, count+1)
			for i, distractor := range distractors {
				// The authored distractor set is written into the partition
				// under test on purpose: a row in another partition would be
				// excluded by routing before the filter ever ran, which is not
				// the property asserted here.
				rows = append(rows, ac05FactRow(
					ac05UUID(0x0ca9, 100+i), group, source, target,
					distractor.Name, ac05DistractorFact))
			}
			// The fillers carry the query term twice while the target carries it
			// once in a fact many times longer, so every filler outranks the
			// target under any term-frequency or length normalization. The target
			// therefore holds the last rank of the authored match set and is
			// reachable only by an attempt that observes the whole set.
			targetFact := "quasar ledger entry recorded by the harbor office beneath the night watch with far more words than any distractor carries"
			rows = append(rows, ac05FactRow(ac05UUID(0x0ca9, 3), group, source, target, "SIGNAL", targetFact))
			seedFactRows(t, env, group, rows)

			// Wait for the store to observe the whole authored set before asking
			// a windowed question: rows written through the observation
			// connection can be stored before the engine has indexed them. The
			// settled answer is the complete match set, so the target's rank is
			// read from the provider's own relevance order.
			probe := ac05LexicalProbe(search.EdgeHybridRRF)
			window := ac05CandidateWindow(probe)
			settled := awaitFactIndex(t, env, group, count+1)

			rank := slices.IndexFunc(settled.Edges, func(edge models.EntityEdge) bool { return edge.Fact == targetFact })
			if rank < 0 {
				t.Fatalf("%s did not return the authored target in the complete %d-row answer", env.target.provider, count+1)
			}
			t.Logf("the %s fixture ranks the target at position %d of %d matching documents; the production request asks for %d candidates",
				env.target.provider, rank+1, count+1, window)
			// The adversariality assertion is scoped to the arm this repair
			// owns. The Bolt arms keep their recorded evidence: their earlier
			// control at the full population already excluded the target, so
			// the fixture is known to place it beyond the production window
			// there.
			if env.target.provider == providerFalkorDB && rank < window {
				t.Fatalf("%s ranks the target at position %d of the complete %d-row answer, inside the %d-candidate window this request asks for; the fixture is not adversarial",
					env.target.provider, rank+1, count+1, window)
			}

			// Control: the identical production request with the filter removed
			// does not reach the target, so recovering it below really is the
			// filter working ahead of the candidate window rather than the
			// target's rank.
			control := ac05Search(t, env, ac05CapQuery, group, probe, nil, nil)
			if slices.ContainsFunc(control.Edges, func(edge models.EntityEdge) bool { return edge.Fact == targetFact }) {
				t.Fatalf("%s returned the target in the unfiltered top %d over %d matching documents; the fixture does not place it beyond the request's candidate window",
					env.target.provider, probe.Limit, count+1)
			}

			filtered := ac05Search(t, env, ac05CapQuery, group, ac05LexicalProbe(search.EdgeHybridRRF),
				&search.EdgeSearchFilter{EdgeTypes: []string{"SIGNAL"}}, nil)
			facts := ac05FactTexts(filtered.Edges)
			if len(facts) != 1 || facts[0] != targetFact {
				t.Fatalf("%s returned %v for a type-filtered query over %d matching rows, want exactly the low-ranked eligible target: eligibility must be decided before the native candidate bound",
					env.target.provider, facts, count+1)
			}
		})

		t.Run("cross-partition-count", func(t *testing.T) {
			queryGroup := testGroup(t, "capq")
			foreignGroup := testGroup(t, "capf")
			env.observer.purgeGroupOnCleanup(t, queryGroup, foreignGroup)
			firstRead(t, env.gm, queryGroup)
			firstRead(t, env.gm, foreignGroup)

			// The foreign partition carries more high-scoring matches than the
			// initial native window; the queried partition carries fewer
			// matches than that window and every one of them ranks below the
			// foreign rows. The complete native match set therefore saturates
			// the window, while the queried partition on its own does not.
			const foreignCount = ac05BeyondWindowCount
			const queriedCount = 400
			lowFact := "quasar ledger entry recorded by the harbor office beneath the night watch with far more words than any foreign distractor carries"
			targetFact := "quasar ledger entry recorded by the harbor office beneath the night watch with the fewest matching terms of any fact in this partition"
			t.Logf("the fixture discriminates the count arm: the raw native match set holds %d documents while the queried partition holds %d, so a count taken before the partition predicate saturates the window and a count taken after it does not",
				int(foreignCount)+queriedCount+1, queriedCount+1)

			foreignSource, foreignTarget := seedEndpointPair(t, env, foreignGroup, 0x0caf)
			foreignRows := make([]map[string]any, 0, foreignCount)
			for i := range foreignCount {
				foreignRows = append(foreignRows, ac05FactRow(
					ac05UUID(0x0caf, 100+i), foreignGroup, foreignSource, foreignTarget,
					"NOISE", ac05DistractorFact))
			}
			seedFactRows(t, env, foreignGroup, foreignRows)
			awaitFactIndex(t, env, foreignGroup, foreignCount)

			source, target := seedEndpointPair(t, env, queryGroup, 0x0cb0)
			rows := make([]map[string]any, 0, queriedCount+1)
			for i := range queriedCount {
				rows = append(rows, ac05FactRow(
					ac05UUID(0x0cb0, 100+i), queryGroup, source, target,
					"NOISE", lowFact))
			}
			rows = append(rows, ac05FactRow(ac05UUID(0x0cb0, 3), queryGroup, source, target, "SIGNAL", targetFact))
			seedFactRows(t, env, queryGroup, rows)
			awaitFactIndex(t, env, queryGroup, queriedCount+1)

			results := ac05Search(t, env, ac05CapQuery, queryGroup, ac05LexicalProbe(search.EdgeHybridRRF),
				&search.EdgeSearchFilter{EdgeTypes: []string{"SIGNAL"}}, nil)
			facts := ac05FactTexts(results.Edges)
			if len(facts) != 1 || facts[0] != targetFact {
				t.Fatalf("%s returned %v for a partitioned query over %d matching documents (%d of them in the queried partition), want the eligible target: the native count must be taken before the partition predicate, or a truncated window reads as complete",
					env.target.provider, facts, int(foreignCount)+queriedCount+1, queriedCount+1)
			}
			for _, edge := range results.Edges {
				if edge.GroupID != queryGroup {
					t.Fatalf("%s returned a fact from partition %q for a query scoped to %q", env.target.provider, edge.GroupID, queryGroup)
				}
			}
		})

		t.Run("filter-surface", func(t *testing.T) {
			group := testGroup(t, "filters")
			env.observer.purgeGroupOnCleanup(t, group)

			validAt := corpusHarborReferenceTime.Add(-2*time.Hour - 45*time.Minute)
			before := validAt.Add(-time.Hour)

			// One fact whose endpoints both carry the configured custom label
			// and whose validity instant is set, and one unlabeled fact in the
			// same partition whose validity instant stays unset.
			labeled, err := env.gm.AddTriplet(t.Context(),
				models.EntityNode{UUID: nodeUUID("signal source"), Name: "signal source", GroupID: group, Labels: []string{corpusVesselType().Name}},
				models.EntityNode{UUID: nodeUUID("signal target"), Name: "signal target", GroupID: group, Labels: []string{corpusVesselType().Name}},
				models.EntityEdge{GroupID: group, Name: "SIGNAL", Fact: "quasar alpha entry", ValidAt: new(validAt)},
				nil)
			if err != nil {
				t.Fatalf("writing the labeled fact fixture on %s failed: %v", env.target.provider, err)
			}
			// A nil episode hands the timestamp stage the clock as its reference
			// time, and the scripted model answers that stage with a concrete
			// date, so a bare triplet is stored dated. An episode with no
			// reference time skips the stage and keeps this row genuinely
			// undated, which is the row the null check and the comparison
			// directions are defined against.
			undatedReference := models.EpisodicNode{UUID: nodeUUID("undated fact reference"), GroupID: group}
			if _, err := env.gm.AddTriplet(t.Context(),
				models.EntityNode{UUID: nodeUUID("plain source"), Name: "plain source", GroupID: group},
				models.EntityNode{UUID: nodeUUID("plain target"), Name: "plain target", GroupID: group},
				models.EntityEdge{GroupID: group, Name: "NOISE", Fact: "quasar beta entry"},
				&undatedReference); err != nil {
				t.Fatalf("writing the unlabeled fact fixture on %s failed: %v", env.target.provider, err)
			}

			labeledEdge := labeled.Edges[0]
			cases := []struct {
				name   string
				filter *search.EdgeSearchFilter
				want   []string
			}{
				{
					name:   "edge type",
					filter: &search.EdgeSearchFilter{EdgeTypes: []string{"SIGNAL"}},
					want:   []string{"quasar alpha entry"},
				},
				{
					name:   "edge identity",
					filter: &search.EdgeSearchFilter{EdgeUUIDs: []string{labeledEdge.UUID}},
					want:   []string{"quasar alpha entry"},
				},
				{
					name:   "source endpoint",
					filter: &search.EdgeSearchFilter{EdgeSourceNodeUUIDs: []string{labeledEdge.SourceNodeUUID}},
					want:   []string{"quasar alpha entry"},
				},
				{
					name:   "target endpoint",
					filter: &search.EdgeSearchFilter{EdgeTargetNodeUUIDs: []string{labeledEdge.TargetNodeUUID}},
					want:   []string{"quasar alpha entry"},
				},
				{
					// The label alternation applies to BOTH endpoints, so the
					// half-labeled fact cannot pass.
					name:   "both endpoint labels",
					filter: &search.EdgeSearchFilter{NodeLabels: []string{corpusVesselType().Name}},
					want:   []string{"quasar alpha entry"},
				},
				{
					name: "date comparison excludes the unset date",
					filter: &search.EdgeSearchFilter{ValidAt: [][]search.DateFilter{
						{{Date: new(before), Op: search.DateGt}},
					}},
					want: []string{"quasar alpha entry"},
				},
				{
					name: "date comparison before every instant matches nothing",
					filter: &search.EdgeSearchFilter{ValidAt: [][]search.DateFilter{
						{{Date: new(before), Op: search.DateLt}},
					}},
					want: []string{},
				},
				{
					name: "null check selects only the unset date",
					filter: &search.EdgeSearchFilter{ValidAt: [][]search.DateFilter{
						{{Op: search.DateIsNull}},
					}},
					want: []string{"quasar beta entry"},
				},
				{
					name: "or groups admit both the set and the unset date",
					filter: &search.EdgeSearchFilter{ValidAt: [][]search.DateFilter{
						{{Date: new(validAt), Op: search.DateEq}},
						{{Op: search.DateIsNull}},
					}},
					want: []string{"quasar alpha entry", "quasar beta entry"},
				},
			}
			for _, tc := range cases {
				t.Run(tc.name, func(t *testing.T) {
					results := ac05Search(t, env, "quasar", group, ac05LexicalProbe(search.EdgeHybridRRF), tc.filter, nil)
					got := ac05FactTexts(results.Edges)
					slices.Sort(got)
					want := slices.Clone(tc.want)
					slices.Sort(want)
					if !slices.Equal(got, want) {
						t.Fatalf("%s filter %q returned %v, want %v: an unset date satisfies neither a comparison nor its negation, and only the null check selects it",
							env.target.provider, tc.name, got, want)
					}
				})
			}
		})
	})
}

// TestAC05_LexicalScopesAndDeviations proves native lexical retrieval on every
// scope, the fact-scope coverage the corpus records for every provider, and
// every live-classified deviation row of the provider's register under the
// live check that row names.
func TestAC05_LexicalScopesAndDeviations(t *testing.T) {
	runEnvGate(t, caseAC05LexicalScopesAndDeviations, func(t *testing.T, env *matrixEnv) {
		t.Run("native-scopes", func(t *testing.T) {
			group := testGroup(t, "scopes")
			env.observer.purgeGroupOnCleanup(t, group)
			ingestCorpus(t, env, group, corpusHarborEpisode.UUID)
			if _, _, err := env.gm.BuildCommunities(t.Context(), []string{group}); err != nil {
				t.Fatalf("building communities on %s failed: %v", env.target.provider, err)
			}

			nodes := ac05Search(t, env, "beacon rock", group, ac05LexicalProbe(search.NodeHybridRRF), nil, nil)
			if !slices.Contains(nodeNames(nodes.Nodes), "Beacon Rock") {
				t.Fatalf("%s entity scope did not match the stored entity name: %v", env.target.provider, nodeNames(nodes.Nodes))
			}

			episodes := ac05Search(t, env, "night tide", group, ac05EpisodeProbe(), nil, nil)
			if len(episodes.Episodes) != 1 || episodes.Episodes[0].UUID != corpusHarborEpisode.UUID {
				t.Fatalf("%s episode scope returned %d episodes, want the ingested one", env.target.provider, len(episodes.Episodes))
			}

			communities := ac05Search(t, env, "beacon rock night watch", group, ac05LexicalProbe(search.CommunityHybridRRF), nil, nil)
			if len(communities.Communities) == 0 {
				t.Fatalf("%s community scope matched no stored community", env.target.provider)
			}
		})

		// Fact text coverage is real on every provider, so it is driven by the
		// authored corpus row rather than by a register entry.
		expectation := factScopeFor(t, env.target.provider)
		if !expectation.MatchesFactText {
			t.Fatalf("%s is recorded as not matching fact text, so the fact-scope cases below would assert a capability the corpus denies; the corpus row and the register disagree", env.target.provider)
		}
		t.Run("fact-scope", func(t *testing.T) {
			group := testGroup(t, "factscope")
			env.observer.purgeGroupOnCleanup(t, group)
			assertFactScopeCases(t, env, group)
		})

		t.Run("fact-top-k-order", func(t *testing.T) {
			group := testGroup(t, "factorder")
			env.observer.purgeGroupOnCleanup(t, group)

			// Three facts of equal length whose query-term frequency falls 3, 2
			// and 1, so relevance order is fixed by term frequency alone and is
			// derivable without an engine score. The collected order the fact
			// statement carries into its top-K slice must preserve the
			// descending sort; a collected set that loses it returns an
			// arbitrary subset or an arbitrary order.
			ranked := []string{
				"quasar quasar quasar ledger anchor",
				"quasar quasar ledger anchor note",
				"quasar ledger anchor note tally",
			}
			for i, fact := range ranked {
				if _, err := env.gm.AddTripletScoped(t.Context(), graphmemory.ScopedTripletInput{
					GroupID:    group,
					SourceName: fmt.Sprintf("rank source %d", i),
					TargetName: fmt.Sprintf("rank target %d", i),
					EdgeName:   "RANKED",
					Fact:       fact,
				}); err != nil {
					t.Fatalf("writing the ranked fact fixture on %s failed: %v", env.target.provider, err)
				}
			}

			full := ac05Search(t, env, "quasar", group,
				ac05WithLimit(ac05LexicalProbe(search.EdgeHybridRRF), len(ranked)), nil, nil)
			facts := ac05FactTexts(full.Edges)
			if !slices.Equal(facts, ranked) {
				t.Fatalf("%s returned %v for three equally long facts whose query-term frequency falls 3, 2, 1; the relevance order is %v",
					env.target.provider, facts, ranked)
			}
			for i := 1; i < len(full.EdgeScores); i++ {
				if full.EdgeScores[i] >= full.EdgeScores[i-1] {
					t.Fatalf("%s returned the scores %v out of strictly descending order at position %d",
						env.target.provider, full.EdgeScores, i)
				}
			}
			t.Logf("the %s fact scope returned %d facts in relevance order %v with scores %v",
				env.target.provider, len(facts), facts, full.EdgeScores)

			top := ac05Search(t, env, "quasar", group,
				ac05WithLimit(ac05LexicalProbe(search.EdgeHybridRRF), 2), nil, nil)
			if got := ac05FactTexts(top.Edges); !slices.Equal(got, ranked[:2]) {
				t.Fatalf("%s returned %v for a two-result request over %d eligible facts, want the two highest-scoring %v",
					env.target.provider, got, len(ranked), ranked[:2])
			}
		})

		t.Run("entity-lexical-saturation", func(t *testing.T) {
			if env.target.provider != providerMemgraph {
				t.Logf("the native document-window saturation fixture belongs to %s, not %s", providerMemgraph, env.target.provider)
				return
			}
			ac05CheckMemgraphEntitySaturation(t, env)
		})

		checks := ac05LiveChecks()
		for _, row := range ac05LiveRows(t, env.target.provider) {
			check, ok := checks[row.LiveCheckID]
			if !ok {
				t.Fatalf("the %s deviation row %q names the live check %q, and this matrix has no executor for it: an accepted deviation without its live check would be a silent semantic hole",
					env.target.provider, row.ID, row.LiveCheckID)
			}
			t.Run(row.LiveCheckID, func(t *testing.T) {
				check(t, env)
			})
		}
	})
}

// ac05EpisodeProbe is the flat episode recipe the package does not ship: the
// episode scope runs fulltext only, so the probe mirrors that shape.
func ac05EpisodeProbe() *search.Recipe {
	return &search.Recipe{
		Name:             "ac05-episode-lexical",
		Scope:            search.ScopeEpisode,
		Methods:          []search.Method{search.MethodBM25},
		Reranker:         search.RerankerRRF,
		Limit:            10,
		RerankerMinScore: 0,
	}
}

// assertFactScopeCases proves the three semantic properties every provider's
// fact scope must satisfy: a term present only in the fact text matches that
// fact and returns the canonical edge, a term present only in an endpoint's
// text does not qualify an unrelated fact, and the relationship name itself is
// searchable. No fact projection ever leaks into the entity scope.
func assertFactScopeCases(t *testing.T, env *matrixEnv, group string) {
	t.Helper()

	factOnly, err := env.gm.AddTripletScoped(t.Context(), graphmemory.ScopedTripletInput{
		GroupID: group, SourceName: "ledger anchor", TargetName: "ledger keeper",
		EdgeName: "DEFERRED", Fact: "a quasar crossed the ledger",
	})
	if err != nil {
		t.Fatalf("writing the fact-only fixture on %s failed: %v", env.target.provider, err)
	}
	quiet, err := env.gm.AddTripletScoped(t.Context(), graphmemory.ScopedTripletInput{
		GroupID: group, SourceName: "zephyr keeper", TargetName: "quiet keeper",
		EdgeName: "TALLIED", Fact: "a calm morning",
	})
	if err != nil {
		t.Fatalf("writing the endpoint-only fixture on %s failed: %v", env.target.provider, err)
	}

	t.Run("fact text alone matches", func(t *testing.T) {
		results := ac05Search(t, env, "quasar", group, ac05LexicalProbe(search.EdgeHybridRRF), nil, nil)
		if len(results.Edges) != 1 || results.Edges[0].UUID != factOnly.EdgeUUID {
			t.Fatalf("%s fact scope returned %d facts for a term present only in the fact text; want the canonical edge %s",
				env.target.provider, len(results.Edges), factOnly.EdgeUUID)
		}
		// The candidate layer carries identity and score only, so the mapping
		// back to the canonical record is checked on the hydrated edge and on
		// the public entity read of its endpoints - never on a candidate
		// projection.
		edge := results.Edges[0]
		if edge.Name != "DEFERRED" || edge.Fact != "a quasar crossed the ledger" {
			t.Fatalf("%s hydrated the returned identity %s as name %q fact %q, want the authored relationship",
				env.target.provider, edge.UUID, edge.Name, edge.Fact)
		}
		if edge.SourceNodeUUID != factOnly.SourceNodeUUID || edge.TargetNodeUUID != factOnly.TargetNodeUUID {
			t.Fatalf("%s mapped the fact to endpoints %s -> %s, want the authored %s -> %s",
				env.target.provider, edge.SourceNodeUUID, edge.TargetNodeUUID, factOnly.SourceNodeUUID, factOnly.TargetNodeUUID)
		}
		endpoints, err := env.gm.GetNodesByUUIDs(t.Context(), group, []string{edge.SourceNodeUUID, edge.TargetNodeUUID})
		if err != nil {
			t.Fatalf("reading the fact endpoints on %s failed: %v", env.target.provider, err)
		}
		if len(endpoints) != 2 {
			t.Fatalf("%s resolved %d of the 2 fact endpoints through the public entity read", env.target.provider, len(endpoints))
		}
	})

	t.Run("endpoint text alone does not match", func(t *testing.T) {
		results := ac05Search(t, env, "zephyr", group, ac05LexicalProbe(search.EdgeHybridRRF), nil, nil)
		for _, edge := range results.Edges {
			if edge.UUID == quiet.EdgeUUID {
				t.Fatalf("%s qualified the fact %q through its source entity's text alone", env.target.provider, edge.Fact)
			}
		}
		if len(results.Edges) != 0 {
			t.Fatalf("%s fact scope returned %d facts for a term present only in an endpoint name", env.target.provider, len(results.Edges))
		}
	})

	t.Run("relationship name matches", func(t *testing.T) {
		results := ac05Search(t, env, "tallied", group, ac05LexicalProbe(search.EdgeHybridRRF), nil, nil)
		if len(results.Edges) != 1 || results.Edges[0].UUID != quiet.EdgeUUID {
			t.Fatalf("%s fact scope did not match the relationship name: got %d facts, want the edge %s",
				env.target.provider, len(results.Edges), quiet.EdgeUUID)
		}
	})

	t.Run("one rank position per matching record", func(t *testing.T) {
		// The term sits in the indexed name, in the fact text and repeated
		// inside it, so this record matches through several native property
		// documents. The raw document count itself is not observable from
		// outside the adapter; what is observable, and what the count exists
		// to protect, is that one canonical identity occupies exactly one rank
		// position no matter how many documents it matched.
		multi, err := env.gm.AddTripletScoped(t.Context(), graphmemory.ScopedTripletInput{
			GroupID: group, SourceName: "multi source", TargetName: "multi target",
			EdgeName: "QUASAR LEDGER", Fact: "quasar ledger quasar quasar anchor",
		})
		if err != nil {
			t.Fatalf("writing the multi-document fixture on %s failed: %v", env.target.provider, err)
		}

		results := ac05Search(t, env, "quasar", group, ac05LexicalProbe(search.EdgeHybridRRF), nil, nil)
		positions := make(map[string]int, len(results.Edges))
		for _, edge := range results.Edges {
			positions[edge.UUID]++
		}
		if positions[multi.EdgeUUID] != 1 {
			t.Fatalf("%s returned a record matching through several property documents %d times, want exactly one rank position",
				env.target.provider, positions[multi.EdgeUUID])
		}
		for uuid, count := range positions {
			if count > 1 {
				t.Fatalf("%s returned the identity %s %d times in one answer", env.target.provider, uuid, count)
			}
		}
	})

	t.Run("projection stays out of the entity scope", func(t *testing.T) {
		results := ac05Search(t, env, "quasar", group, ac05LexicalProbe(search.NodeHybridRRF), nil, nil)
		if len(results.Nodes) != 0 {
			t.Fatalf("%s entity scope returned %v for a term that only a fact carries: a derived fact record is not a domain entity",
				env.target.provider, nodeNames(results.Nodes))
		}
	})

	t.Run("projection never becomes a domain record", func(t *testing.T) {
		// A cheap end-to-end invariant: the isolating proof lives in the bolt unit fixtures.
		// projectionIdentities are relationship UUIDs reused by the derived record.
		// They are only meaningful against node-shaped results.
		projectionIdentities := []string{factOnly.EdgeUUID, quiet.EdgeUUID}
		for _, identity := range projectionIdentities {
			if identity == factOnly.SourceNodeUUID || identity == quiet.SourceNodeUUID {
				t.Fatalf("the projection identity %q collides with a node identity; the node checks below would pass without observing anything", identity)
			}
		}

		stored, err := env.gm.GetNodesByUUIDs(t.Context(), group, projectionIdentities)
		if err != nil {
			t.Fatalf("reading the projection identities through the entity read on %s failed: %v", env.target.provider, err)
		}
		if len(stored) != 0 {
			t.Fatalf("%s resolved %d entity records for fact projection identities: a derived fact record is not an entity", env.target.provider, len(stored))
		}

		vectorResults := ac05Search(t, env, "quasar", group, ac05ExactProbe(search.NodeHybridRRF, -1), nil, ac05ExactNodeFilter())
		for _, node := range vectorResults.Nodes {
			if slices.Contains(projectionIdentities, node.UUID) {
				t.Fatalf("%s returned the fact projection %q as an entity vector candidate", env.target.provider, node.UUID)
			}
		}

		origins := []string{factOnly.SourceNodeUUID, quiet.SourceNodeUUID}
		reached := ac05SearchTraversal(t, env, group, ac05TraversalProbe(search.NodeHybridRRF), origins)
		for _, node := range reached.Nodes {
			if slices.Contains(projectionIdentities, node.UUID) {
				t.Fatalf("%s reached the fact projection %q in a traversal", env.target.provider, node.UUID)
			}
		}
		walked := ac05SearchTraversal(t, env, group, ac05TraversalProbe(search.EdgeHybridRRF), origins)

		// The canonical edge carries the identity the derived record copies. Seeing
		// it here is correct behavior and is the control that keeps this traversal
		// meaningful after the identity comparison was removed.
		var walkedEdgeUUIDs []string
		for _, edge := range walked.Edges {
			walkedEdgeUUIDs = append(walkedEdgeUUIDs, edge.UUID)
		}
		if !slices.ContainsFunc(walked.Edges, func(edge models.EntityEdge) bool {
			return edge.UUID == factOnly.EdgeUUID &&
				edge.SourceNodeUUID != "" && edge.TargetNodeUUID != "" &&
				edge.Fact == "a quasar crossed the ledger"
		}) {
			t.Fatalf("%s did not return the canonical edge %q for a traversal from its source; got %v: the traversal must keep running so the projection checks are not vacuous",
				env.target.provider, factOnly.EdgeUUID, walkedEdgeUUIDs)
		}

		// Community construction runs last: it writes community records into
		// this partition, and no earlier case may observe them.
		_, memberships, err := env.gm.BuildCommunities(t.Context(), []string{group})
		if err != nil {
			t.Fatalf("building communities on %s failed: %v", env.target.provider, err)
		}
		for _, membership := range memberships {
			if slices.Contains(projectionIdentities, membership.SourceNodeUUID) || slices.Contains(projectionIdentities, membership.TargetNodeUUID) {
				t.Fatalf("%s recorded the fact projection %q as a community member", env.target.provider, membership.TargetNodeUUID)
			}
		}

		provenance, err := env.gm.GetNodesAndEdgesByEpisodeUUIDs(t.Context(), group, projectionIdentities)
		if err != nil {
			t.Fatalf("reading the projection identities as provenance on %s failed: %v", env.target.provider, err)
		}
		if len(provenance.Nodes) != 0 || len(provenance.Edges) != 0 {
			t.Fatalf("%s resolved a fact projection identity as an episode or an attributed fact", env.target.provider)
		}
	})
}

// ac05WithLimit returns a copy of a probe carrying the requested result limit.
func ac05WithLimit(probe *search.Recipe, limit int) *search.Recipe {
	limited := probe.Clone()
	limited.Limit = limit
	return limited
}

// ac05LiveCheck is one register-named live verification.
type ac05LiveCheck func(t *testing.T, env *matrixEnv)

// ac05LiveChecks maps every live check identifier the Bolt registers name onto
// its executor. A register row whose identifier is absent here fails the gate.
func ac05LiveChecks() map[string]ac05LiveCheck {
	return map[string]ac05LiveCheck{
		"L1-tokenizer-alignment":              ac05CheckTokenizerAlignment,
		"L1-memgraph-internal-cap":            ac05CheckMemgraphInternalCap,
		"L1-memgraph-node-side-fact-scope":    ac05CheckFactScope,
		"L1-neo4j-true-edge-index-fact-scope": ac05CheckFactScope,
	}
}

// ac05LiveRows returns the live-classified register rows of one provider. The
// incumbent relationship-index provider keeps its own adapter outside this
// package and is unchanged by the Bolt work, so it contributes no row here.
func ac05LiveRows(t *testing.T, provider string) []bolt.Deviation {
	t.Helper()
	var register []bolt.Deviation
	switch provider {
	case providerMemgraph:
		register = bolt.MemgraphLexicalDeviations
	case providerNeo4j:
		register = bolt.Neo4jLexicalDeviations
	case providerFalkorDB:
		return nil
	default:
		t.Fatalf("provider %q has no lexical deviation register in the conformance roster", provider)
	}
	live := make([]bolt.Deviation, 0, len(register))
	for _, row := range register {
		if row.Verification != bolt.VerifLive {
			continue
		}
		if row.LiveCheckID == "" {
			t.Fatalf("the %s register row %q is classified live but names no live check", provider, row.ID)
		}
		live = append(live, row)
	}
	return live
}

// ac05CheckFactScope re-runs the fact-scope properties a register row names.
func ac05CheckFactScope(t *testing.T, env *matrixEnv) {
	t.Helper()
	group := testGroup(t, "regfact")
	env.observer.purgeGroupOnCleanup(t, group)
	assertFactScopeCases(t, env, group)
}

// ac05CheckTokenizerAlignment proves the accepted tokenizer behavior recorded
// for this provider's register row: separators the engine splits keep matching
// through the sanitized body, and the apostrophe word follows the analyzer
// each provider pins. A change in either direction fails here, which is what
// keeps every recorded row current.
func ac05CheckTokenizerAlignment(t *testing.T, env *matrixEnv) {
	t.Helper()
	group := testGroup(t, "token")
	env.observer.purgeGroupOnCleanup(t, group)
	firstRead(t, env.gm, group)

	rows := []map[string]any{{
		"uuid":     ac05UUID(0x0c09, 1),
		"group_id": group,
		"name":     "O'Brien Keep",
		"summary":  "the foo(bar) quay",
	}}
	seedRows(t, env, group, seedEntitiesStatement(), rows)

	// Each provider's register row decides which spellings reach the stored
	// apostrophe word; the remaining tokens and the split separators are
	// shared.
	reach := []string{"foo(bar)", "Keep", "quay"}
	gap := []string{"OBrien"}
	switch env.target.provider {
	case providerNeo4j:
		// The analyzer indexes the apostrophe word as one token, so the
		// sanitizer's halves cannot spell it.
		gap = append(gap, "O'Brien", "O", "Brien")
	case providerMemgraph:
		// The analyzer splits the apostrophe word, so the sanitizer's halves
		// reach the same word the apostrophe spelling does.
		reach = append(reach, "O'Brien", "O", "Brien")
	default:
		t.Fatalf("the %s provider has no recorded tokenizer-alignment expectation", env.target.provider)
	}

	matches := func(query string) bool {
		results := ac05Search(t, env, query, group, ac05LexicalProbe(search.NodeHybridRRF), nil, nil)
		return slices.Contains(nodeNames(results.Nodes), "O'Brien Keep")
	}

	for _, query := range reach {
		if !matches(query) {
			t.Fatalf("%s did not match %q against the stored value %q: this spelling must keep reaching the value under the recorded tokenization",
				env.target.provider, query, "O'Brien Keep")
		}
	}
	for _, query := range gap {
		if matches(query) {
			t.Fatalf("%s matched %q against the stored value %q: the recorded tokenization does not make this spelling reachable, so the analyzer or the sanitizer changed and the deviation row must be revisited",
				env.target.provider, query, "O'Brien Keep")
		}
	}
}

// ac05CheckMemgraphInternalCap proves the initial native window is a starting
// point, not a bound: a match set larger than that window still yields the
// eligible low-ranked target.
func ac05CheckMemgraphInternalCap(t *testing.T, env *matrixEnv) {
	t.Helper()
	if env.target.provider != providerMemgraph {
		t.Fatalf("the internal-cap live check belongs to %s, not %s", providerMemgraph, env.target.provider)
	}
	group := testGroup(t, "capwindow")
	env.observer.purgeGroupOnCleanup(t, group)
	firstRead(t, env.gm, group)

	source, target := seedEndpointPair(t, env, group, 0x0cab)
	rows := make([]map[string]any, 0, ac05BeyondWindowCount+1)
	for i := range ac05BeyondWindowCount {
		rows = append(rows, ac05FactRow(ac05UUID(0x0cab, 100+i), group, source, target, "NOISE", ac05DistractorFact))
	}
	// Every filler carries the query term twice and the target carries it once
	// in a much longer fact, so the target ranks last by construction and only
	// an enlarged window can reach it.
	targetFact := "quasar ledger entry recorded by the harbor office beneath the night watch with far more words than any distractor carries"
	rows = append(rows, ac05FactRow(ac05UUID(0x0cab, 3), group, source, target, "SIGNAL", targetFact))
	seedFactRows(t, env, group, rows)
	awaitFactIndex(t, env, group, ac05BeyondWindowCount+1)

	results := ac05Search(t, env, ac05CapQuery, group, ac05LexicalProbe(search.EdgeHybridRRF),
		&search.EdgeSearchFilter{EdgeTypes: []string{"SIGNAL"}}, nil)
	facts := ac05FactTexts(results.Edges)
	if len(facts) != 1 || facts[0] != targetFact {
		t.Fatalf("%s returned %v for a filtered query over %d matching documents, want the low-ranked eligible target: the initial window must enlarge until it observes the complete match set",
			env.target.provider, facts, ac05BeyondWindowCount+1)
	}
}

// ac05CheckMemgraphEntitySaturation proves the entity scope expands the
// native document window before applying the partition predicate. The foreign
// partition holds more high-scoring matches than the initial window, so the
// initial window contains no queried-partition result; the production search
// must still return the eligible entity.
func ac05CheckMemgraphEntitySaturation(t *testing.T, env *matrixEnv) {
	t.Helper()
	if env.target.provider != providerMemgraph {
		t.Fatalf("the entity lexical saturation fixture belongs to %s, not %s", providerMemgraph, env.target.provider)
	}
	queryGroup := testGroup(t, "entsatq")
	foreignGroup := testGroup(t, "entsatf")
	env.observer.purgeGroupOnCleanup(t, queryGroup, foreignGroup)
	// Readiness installs the lexical schema, so the fixture rows are written
	// into an already indexed store.
	firstRead(t, env.gm, queryGroup)
	firstRead(t, env.gm, foreignGroup)

	const (
		query         = "quasarsat"
		initialWindow = 5000
		fillerName    = "quasarsat quasarsat ledger"
		targetName    = "quasarsat ledger entry recorded by the harbor office beneath the night watch with far more words than any filler carries"
	)
	foreignCount := ac05BeyondWindowCount
	targetUUID := ac05UUID(0x0cc1, 3)
	entityRow := func(uuid, group, name string) map[string]any {
		return map[string]any{"uuid": uuid, "group_id": group, "name": name, "summary": ""}
	}

	foreignRows := make([]map[string]any, 0, foreignCount)
	for i := range foreignCount {
		foreignRows = append(foreignRows, entityRow(ac05UUID(0x0cc1, 100+i), foreignGroup, fillerName))
	}
	seedRows(t, env, foreignGroup, seedEntitiesStatement(), foreignRows)
	seedRows(t, env, queryGroup, seedEntitiesStatement(), []map[string]any{
		entityRow(targetUUID, queryGroup, targetName),
	})

	queryBody := fmt.Sprintf("all:(%s)", query)
	rawCall := `
CALL text_search.search($index, $query, {limit: $limit})
YIELD node AS n, score
RETURN count(n)`
	rawCount := func(limit int) int64 {
		return env.observer.countScalar(t, queryGroup, rawCall, map[string]any{
			"index": "ent_ft",
			"query": queryBody,
			"limit": limit,
		})
	}
	wantRaw := int64(foreignCount + 1)
	if wantRaw <= initialWindow {
		t.Fatalf("the entity saturation fixture holds %d raw matching documents, which does not exceed the %d-document initial window",
			wantRaw, initialWindow)
	}
	deadline := time.Now().Add(ac05IndexDeadline)
	for {
		if got := rawCount(foreignCount + 2); got == wantRaw {
			break
		} else if time.Now().After(deadline) {
			t.Fatalf("%s did not index the entity saturation fixture of %d raw matching documents within %s: the last probe observed %d",
				env.target.provider, wantRaw, ac05IndexDeadline, got)
		}
		time.Sleep(ac05IndexPoll)
	}

	if got := rawCount(initialWindow); got != initialWindow {
		t.Fatalf("%s native text search at the initial %d-document window returned %d documents over a %d-document match set, want a saturated window of %d",
			env.target.provider, initialWindow, got, wantRaw, initialWindow)
	}
	const initialGroupCall = `
CALL text_search.search($index, $query, {limit: $limit})
YIELD node AS n, score
WITH n WHERE n.group_id = $group
RETURN count(n)`
	if got := env.observer.countScalar(t, queryGroup, initialGroupCall, map[string]any{
		"index": "ent_ft",
		"query": queryBody,
		"limit": initialWindow,
		"group": queryGroup,
	}); got != 0 {
		t.Fatalf("%s initial %d-document native window returned %d documents from queried partition %q; the fixture must place the eligible entity beyond the initial window",
			env.target.provider, initialWindow, got, queryGroup)
	}

	results := ac05Search(t, env, query, queryGroup, ac05LexicalProbe(search.NodeHybridRRF), nil, nil)
	if len(results.Nodes) != 1 || results.Nodes[0].UUID != targetUUID ||
		results.Nodes[0].Name != targetName || results.Nodes[0].GroupID != queryGroup {
		t.Fatalf("%s entity search over %d raw matching documents returned %d nodes %v, want the eligible entity %s in partition %q: the initial window must enlarge until it observes the complete match set",
			env.target.provider, wantRaw, len(results.Nodes), nodeNames(results.Nodes), targetUUID, queryGroup)
	}
	t.Logf("the %s entity fixture has %d raw matching documents; the initial %d-document window returned %d documents and none from the queried partition, while the production search returned the eligible target",
		env.target.provider, wantRaw, initialWindow, initialWindow)
}

// TestAC05_TraversalStatements proves the traversal methods are accepted and
// return the reachable graph the authored fixture describes, both for the
// node projection and for the relationships walked, and that a traversal
// origin outside the partition reaches nothing.
func TestAC05_TraversalStatements(t *testing.T) {
	runEnvGate(t, caseAC05TraversalStatements, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "bfs")
		env.observer.purgeGroupOnCleanup(t, group)
		result := ingestCorpus(t, env, group, corpusHarborEpisode.UUID)

		origin := ""
		for _, node := range result.Nodes {
			if node.Name == "Ada Liggett" {
				origin = node.UUID
			}
		}
		if origin == "" {
			t.Fatalf("the %s ingest returned no %q entity to start a traversal from", env.target.provider, "Ada Liggett")
		}

		wantReached, wantEdges := ac05ReachableFromOracle("Ada Liggett")

		nodes := ac05SearchTraversal(t, env, group, ac05TraversalProbe(search.NodeHybridRRF), []string{origin})
		reached := nodeNames(nodes.Nodes)
		slices.Sort(reached)
		slices.Sort(wantReached)
		if !slices.Equal(reached, wantReached) {
			t.Fatalf("%s traversal from %q reached %v, the authored graph reaches %v", env.target.provider, "Ada Liggett", reached, wantReached)
		}

		edges := ac05SearchTraversal(t, env, group, ac05TraversalProbe(search.EdgeHybridRRF), []string{origin})
		walked := ac05FactTexts(edges.Edges)
		slices.Sort(walked)
		slices.Sort(wantEdges)
		if !slices.Equal(walked, wantEdges) {
			t.Fatalf("%s traversal returned %v relationships, the authored graph walks %v", env.target.provider, walked, wantEdges)
		}

		// An origin living in another partition must reach nothing: the walk
		// is partition-tied at every step.
		elsewhere := testGroup(t, "bfsother")
		env.observer.purgeGroupOnCleanup(t, elsewhere)
		other := ingestCorpus(t, env, elsewhere, corpusEpisodeBetaUUID)
		if len(other.Nodes) == 0 {
			t.Fatalf("the %s foreign ingest produced no entity", env.target.provider)
		}
		foreign := ac05SearchTraversal(t, env, group, ac05TraversalProbe(search.NodeHybridRRF), []string{other.Nodes[0].UUID})
		if len(foreign.Nodes) != 0 {
			t.Fatalf("%s traversal from a foreign partition's origin reached %v", env.target.provider, nodeNames(foreign.Nodes))
		}
	})
}

// ac05ReachableFromOracle walks the authored oracle graph from one node and
// returns the reached entity names and the relationship facts on those paths.
func ac05ReachableFromOracle(origin string) ([]string, []string) {
	oracle := expectedGraphAfterFixtureEpisode()
	reached := make(map[string]struct{})
	facts := make(map[string]struct{})
	frontier := []string{origin}
	for len(frontier) > 0 {
		var next []string
		for _, name := range frontier {
			for _, edge := range oracle.Edges {
				if edge.SourceName != name {
					continue
				}
				if _, seen := reached[edge.TargetName]; seen {
					continue
				}
				reached[edge.TargetName] = struct{}{}
				facts[edge.Fact] = struct{}{}
				next = append(next, edge.TargetName)
			}
		}
		frontier = next
	}
	names := make([]string, 0, len(reached))
	for name := range reached {
		names = append(names, name)
	}
	outFacts := make([]string, 0, len(facts))
	for fact := range facts {
		outFacts = append(outFacts, fact)
	}
	return names, outFacts
}

// TestAC05_PostCommitVisibilityScorePairing proves a committed write is
// visible to the very next search and that every returned entity keeps its
// own similarity score: the score list is positionally paired with the entity
// list, so a shuffled pair cannot pass.
func TestAC05_PostCommitVisibilityScorePairing(t *testing.T) {
	runEnvGate(t, caseAC05PostCommitVisibilityScorePairing, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "pair")
		env.observer.purgeGroupOnCleanup(t, group)
		ac05SeedVectorTriple(t, env, group)

		query := "ada liggett"
		results := ac05Search(t, env, query, group, ac05PairingProbe(search.NodeHybridRRF), nil, ac05ExactNodeFilter())
		if len(results.Nodes) != len(results.NodeScores) {
			t.Fatalf("%s returned %d entities and %d scores", env.target.provider, len(results.Nodes), len(results.NodeScores))
		}
		if len(results.Nodes) != 3 {
			t.Fatalf("%s returned %d entities for three committed ones: a write must be visible to the next search", env.target.provider, len(results.Nodes))
		}

		queryVector := ac05Widen(fixtureVector(query))
		for i, node := range results.Nodes {
			want := cosineScore(queryVector, ac05Widen(fixtureVector(node.Name)))
			if abs(results.NodeScores[i]-want) > ac05ScoreTolerance {
				t.Fatalf("%s paired the entity %q with the score %v, the oracle derives %v: the score list must stay aligned with the entity list",
					env.target.provider, node.Name, results.NodeScores[i], want)
			}
		}
	})
}

// TestAC05_CandidateSnapshotBarrier releases a mutation barrier while an exact
// scan is in flight and requires every observed candidate set to be the
// complete pre-state or the complete post-state, never a mixture.
func TestAC05_CandidateSnapshotBarrier(t *testing.T) {
	runEnvGate(t, caseAC05CandidateSnapshotBarrier, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "snapshot")
		env.observer.purgeGroupOnCleanup(t, group)
		firstRead(t, env.gm, group)

		oracle := expectedGraphAfterFixtureEpisode()
		recipe := ac05ExactProbe(search.EdgeHybridRRF, -1)
		// The authored relationship types form a set filter, which is what
		// selects the exact scan on every provider; without one the graph-key
		// provider would answer from its approximate index.
		filter := &search.EdgeSearchFilter{EdgeTypes: ac05OracleRelationNames(oracle)}
		// A query text outside the fixture table carries the fallback unit
		// vector, which the authored facts share, so the exact scan scores
		// every authored fact as fully similar.
		query := "conformance snapshot probe"

		barrier := make(chan struct{})
		done := make(chan error, 1)
		episode := corpusHarborEpisode
		go func() {
			<-barrier
			_, err := env.gm.AddEpisode(t.Context(), graphmemory.AddEpisodeRequest{
				Name:                 episode.Name,
				Content:              episode.Content,
				Source:               episode.Source,
				SourceDescription:    episode.SourceDescription,
				ReferenceTime:        &episode.ReferenceTime,
				PreviousEpisodeUUIDs: []string{},
				EpisodeUUID:          new(episode.UUID),
				GroupID:              &group,
			})
			done <- err
		}()

		close(barrier)
		deadline := time.Now().Add(ac05SnapshotDeadline)
		for {
			select {
			case err := <-done:
				if err != nil {
					t.Fatalf("the barrier-released mutation on %s failed: %v", env.target.provider, err)
				}
				// One last observation after the acknowledged mutation, so the
				// post-state is always seen.
				results := ac05Search(t, env, query, group, recipe, filter, nil)
				if got := ac05AuthoredFactCount(ac05FactTexts(results.Edges), oracle); got != len(oracle.Edges) {
					t.Fatalf("%s observed %d authored facts after the mutation completed, want the complete post-state of %d",
						env.target.provider, got, len(oracle.Edges))
				}
				return
			default:
			}
			if time.Now().After(deadline) {
				t.Fatalf("the mutation on %s did not finish within %v", env.target.provider, ac05SnapshotDeadline)
			}
			results := ac05Search(t, env, query, group, recipe, filter, nil)
			switch got := ac05AuthoredFactCount(ac05FactTexts(results.Edges), oracle); got {
			case 0, len(oracle.Edges):
			default:
				t.Fatalf("%s observed %d of %d authored facts while the mutation was in flight: a scan must see the complete pre-state or the complete post-state, never a mixture",
					env.target.provider, got, len(oracle.Edges))
			}
		}
	})
}

// ac05OracleRelationNames lists the authored relationship types.
func ac05OracleRelationNames(oracle graphOracle) []string {
	out := make([]string, 0, len(oracle.Edges))
	for _, edge := range oracle.Edges {
		if !slices.Contains(out, edge.RelationType) {
			out = append(out, edge.RelationType)
		}
	}
	return out
}

// ac05AuthoredFactCount counts how many authored facts an answer carries.
func ac05AuthoredFactCount(facts []string, oracle graphOracle) int {
	count := 0
	for _, edge := range oracle.Edges {
		if slices.Contains(facts, edge.Fact) {
			count++
		}
	}
	return count
}

// TestAC05_MultiGroupMirror proves the multi-group search runs per partition,
// concatenates in the requested group order, deduplicates within each
// partition, and leaves an explicitly empty partition unreachable.
func TestAC05_MultiGroupMirror(t *testing.T) {
	runEnvGate(t, caseAC05MultiGroupMirror, func(t *testing.T, env *matrixEnv) {
		alpha := testGroup(t, "mirrora")
		beta := testGroup(t, "mirrorb")
		env.observer.purgeGroupOnCleanup(t, alpha, beta)
		ingestCorpus(t, env, alpha, corpusHarborEpisode.UUID)
		ingestCorpus(t, env, beta, corpusEpisodeBetaUUID)

		// The probe keeps both methods so a candidate matched by both occupies
		// one position, and lowers the similarity floor so the whole authored
		// entity set is eligible in each partition.
		recipe := search.NodeHybridRRF.Clone()
		recipe.MinScore = -1
		query := "copper launch"

		forward, err := env.gm.Search(t.Context(), search.SearchInput{Query: query, GroupIDs: []string{alpha, beta}, Recipe: recipe})
		if err != nil {
			t.Fatalf("the two-partition search on %s failed: %v", env.target.provider, err)
		}
		if len(forward.Nodes) != 6 {
			t.Fatalf("%s returned %d entities across two partitions holding three each", env.target.provider, len(forward.Nodes))
		}
		wantGroups := []string{alpha, alpha, alpha, beta, beta, beta}
		gotGroups := make([]string, 0, len(forward.Nodes))
		for _, node := range forward.Nodes {
			gotGroups = append(gotGroups, node.GroupID)
		}
		if !slices.Equal(gotGroups, wantGroups) {
			t.Fatalf("%s concatenated the partitions as %v, want the requested group order %v", env.target.provider, gotGroups, wantGroups)
		}
		for _, block := range [][]models.EntityNode{forward.Nodes[:3], forward.Nodes[3:]} {
			seen := make(map[string]struct{}, len(block))
			for _, node := range block {
				if _, dup := seen[node.UUID]; dup {
					t.Fatalf("%s returned the identity %q twice inside one partition: one candidate occupies one rank position", env.target.provider, node.UUID)
				}
				seen[node.UUID] = struct{}{}
			}
		}

		reversed, err := env.gm.Search(t.Context(), search.SearchInput{Query: query, GroupIDs: []string{beta, alpha}, Recipe: recipe})
		if err != nil {
			t.Fatalf("the reversed two-partition search on %s failed: %v", env.target.provider, err)
		}
		if len(reversed.Nodes) != len(forward.Nodes) {
			t.Fatalf("%s returned %d entities for the reversed group list and %d for the forward one", env.target.provider, len(reversed.Nodes), len(forward.Nodes))
		}
		if reversed.Nodes[0].GroupID != beta || reversed.Nodes[len(reversed.Nodes)-1].GroupID != alpha {
			t.Fatalf("%s did not follow the requested group order when the list was reversed: first %q, last %q",
				env.target.provider, reversed.Nodes[0].GroupID, reversed.Nodes[len(reversed.Nodes)-1].GroupID)
		}

		// One identity stored under two partitions stays two records: the
		// merge concatenates per-partition answers, so the shared UUID appears
		// exactly once per requested group, in group order.
		shared := ac05UUID(0x0c0d, 7)
		sharedName := "shared mirror keeper"
		for _, group := range []string{alpha, beta} {
			seedRows(t, env, group, seedEntitiesStatement(), []map[string]any{{
				"uuid": shared, "group_id": group, "name": sharedName, "summary": "",
			}})
		}
		sharedResults, err := env.gm.Search(t.Context(), search.SearchInput{
			Query: sharedName, GroupIDs: []string{alpha, beta}, Recipe: ac05LexicalProbe(search.NodeHybridRRF),
		})
		if err != nil {
			t.Fatalf("the shared-identity search on %s failed: %v", env.target.provider, err)
		}
		if len(sharedResults.Nodes) != 2 {
			t.Fatalf("%s returned %d records for one identity stored under two partitions, want one per partition",
				env.target.provider, len(sharedResults.Nodes))
		}
		if sharedResults.Nodes[0].UUID != shared || sharedResults.Nodes[1].UUID != shared {
			t.Fatalf("%s did not return the shared identity from both partitions", env.target.provider)
		}
		if sharedResults.Nodes[0].GroupID != alpha || sharedResults.Nodes[1].GroupID != beta {
			t.Fatalf("%s ordered the shared identity as %q then %q, want the requested group order",
				env.target.provider, sharedResults.Nodes[0].GroupID, sharedResults.Nodes[1].GroupID)
		}

		// Explicit-empty partition: a record stored under the empty partition
		// value is unreachable from a search that supplies no partition.
		emptyUUID := env.observer.seedExplicitEmptyPartition(t, "ada liggett")
		unscoped, err := env.gm.Search(t.Context(), search.SearchInput{Query: "ada liggett", GroupIDs: []string{""}, Recipe: recipe})
		if err != nil {
			t.Fatalf("the unscoped search on %s failed: %v", env.target.provider, err)
		}
		if slices.ContainsFunc(unscoped.Nodes, func(node models.EntityNode) bool { return node.UUID == emptyUUID }) {
			t.Fatalf("%s reached the record stored under the explicit empty partition from the no-partition scope: that partition must stay unreachable", env.target.provider)
		}
	})
}

// TestAC05_CommunityExactFallback proves the community scope answers from its
// stored content on every provider: the built community is returned by a
// lexical query, and a query no text can match still reaches a community
// through the exact similarity path alone.
func TestAC05_CommunityExactFallback(t *testing.T) {
	runEnvGate(t, caseAC05CommunityExactFallback, func(t *testing.T, env *matrixEnv) {
		t.Run("built", func(t *testing.T) {
			group := testGroup(t, "comm")
			env.observer.purgeGroupOnCleanup(t, group)
			ingestCorpus(t, env, group, corpusHarborEpisode.UUID)
			communities, _, err := env.gm.BuildCommunities(t.Context(), []string{group})
			if err != nil {
				t.Fatalf("building communities on %s failed: %v", env.target.provider, err)
			}
			if len(communities) == 0 {
				t.Fatalf("%s produced no community for a populated partition", env.target.provider)
			}

			results := ac05Search(t, env, "beacon rock night watch", group, ac05LexicalProbe(search.CommunityHybridRRF), nil, nil)
			if len(results.Communities) != len(results.CommunityScores) {
				t.Fatalf("%s returned %d communities and %d scores", env.target.provider, len(results.Communities), len(results.CommunityScores))
			}
			if len(results.Communities) == 0 {
				t.Fatalf("%s returned no community for a name it stores", env.target.provider)
			}
			built := make(map[string]struct{}, len(communities))
			for _, community := range communities {
				built[community.UUID] = struct{}{}
			}
			for _, community := range results.Communities {
				if community.GroupID != group {
					t.Fatalf("%s returned the community %q from partition %q, want %q", env.target.provider, community.Name, community.GroupID, group)
				}
				if _, ok := built[community.UUID]; !ok {
					t.Fatalf("%s returned the community %q, which the partition never stored", env.target.provider, community.Name)
				}
			}
		})

		t.Run("exact-vector", func(t *testing.T) {
			group := testGroup(t, "commvec")
			env.observer.purgeGroupOnCleanup(t, group)
			firstRead(t, env.gm, group)
			candidates := ac05SeedCommunityTriple(t, env, group)

			// The query maps to the fallback unit vector, which only the first
			// seeded community carries; no seeded name tokenizes to a query
			// token, so a result can only come from the similarity path.
			query := "unmapped jewel"
			results := ac05Search(t, env, query, group, ac05ExactProbe(search.CommunityHybridRRF, 0.5), nil, nil)
			assertOracleCut(t, env.target.provider, "community", query, 0.5, ac05CommunityNames(results.Communities), candidates)
		})
	})
}

// TestAC05BeyondCapFixtureSitsBeyondCandidateWindow pins the beyond-cap
// fixture against the window the production request asks for: the window is
// the doubled caller limit, and each arm's population stays larger than the
// bound that arm applies, so the target really is outside the reachable
// candidate set.
func TestAC05BeyondCapFixtureSitsBeyondCandidateWindow(t *testing.T) {
	probe := ac05LexicalProbe(search.EdgeHybridRRF)

	t.Run("window derivation", func(t *testing.T) {
		const wantWindow = 20
		if got := ac05CandidateWindow(probe); got != wantWindow {
			t.Fatalf("the production edge request asks for %d candidates at a caller limit of %d, want %d: the fixture window must be the doubled caller limit",
				got, probe.Limit, wantWindow)
		}
	})

	t.Run("falkordb population", func(t *testing.T) {
		if ac05BeyondCapCount <= ac05CandidateWindow(probe) {
			t.Fatalf("the graph-key fixture holds %d rows, which does not exceed the %d-candidate window the request asks for",
				ac05BeyondCapCount, ac05CandidateWindow(probe))
		}
	})

	t.Run("bolt population", func(t *testing.T) {
		if ac05BeyondWindowCount <= corpusCandidateCap {
			t.Fatalf("the Bolt fixture holds %d rows, which does not exceed the %d-row candidate cap measured on the pin",
				ac05BeyondWindowCount, corpusCandidateCap)
		}
	})
}

// seedExplicitEmptyPartition writes one entity under the empty partition value
// and schedules its removal. On the graph-key provider the empty string is a
// real, separate key; on the Bolt providers it is an ordinary property value.
func (o *observationClient) seedExplicitEmptyPartition(t *testing.T, name string) string {
	t.Helper()
	uuid := ac05UUID(0x0cee, 1)
	if o.graphs != nil {
		if _, err := o.graphs.SelectGraph("").Query(
			"CREATE (n:Entity {uuid: $uuid, group_id: '', name: $name})",
			map[string]any{"uuid": uuid, "name": name}, nil); err != nil {
			t.Fatalf("seeding the explicit empty partition on %s failed: %v", o.provider, err)
		}
		t.Cleanup(func() { _ = o.graphs.SelectGraph("").Delete() })
		return uuid
	}
	if _, err := o.runCypher(t,
		"CREATE (n:Entity {uuid: $uuid, group_id: '', name: $name})",
		map[string]any{"uuid": uuid, "name": name}); err != nil {
		t.Fatalf("seeding the explicit empty partition on %s failed: %v", o.provider, err)
	}
	t.Cleanup(func() {
		if _, err := o.runCypher(t, "MATCH (n) WHERE coalesce(n.group_id, '') = '' DETACH DELETE n", nil); err != nil {
			t.Errorf("removing the explicit empty partition on %s failed: %v", o.provider, err)
		}
	})
	return uuid
}

// abs is the local magnitude helper the score comparisons use.
func abs(value float64) float64 {
	if value < 0 {
		return -value
	}
	return value
}
