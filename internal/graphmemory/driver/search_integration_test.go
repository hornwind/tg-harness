package driver

import (
	"cmp"
	"context"
	"encoding/json"
	"math"
	"os"
	"slices"
	"strings"
	"testing"
	"time"

	falkordb "github.com/FalkorDB/falkordb-go/v2"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// integrationDigest pins the server image the search round trips were
// verified against (features/graph-pkg/evidence/capability-gate.md).
const integrationDigest = "sha256:725b74d400124862c9e0f318c56bfb3c55b97cd7f301d9dfe8685980fb3c8195"

// falkorExecutor adapts a dedicated pinned-client connection to the
// Executor seam: statements run on the given graph key with parameters
// already converted to the client-safe shapes.
type falkorExecutor struct {
	client *falkordb.FalkorDB
}

func (e falkorExecutor) Execute(_ context.Context, key, query string, params map[string]any) ([]map[string]any, error) {
	result, err := e.client.SelectGraph(key).Query(query, params, nil)
	if err != nil {
		return nil, err
	}
	var rows []map[string]any
	for result.Next() {
		record := result.Record()
		keys := record.Keys()
		values := record.Values()
		row := make(map[string]any, len(keys))
		for i, key := range keys {
			row[key] = values[i]
		}
		rows = append(rows, row)
	}
	return rows, nil
}

// searchTestEnv is the shared integration harness: a real driver root
// (whose readiness path builds the full index inventory on the graph
// key's first use) plus a dedicated client for the searcher's executor
// and teardown. Cleanup drops every graph key the server lists and
// verifies the server ends empty.
type searchTestEnv struct {
	root  *Root
	view  View
	exec  falkorExecutor
	group string
	dim   int
}

func newSearchTestEnv(t *testing.T, group string) *searchTestEnv {
	t.Helper()
	addr := os.Getenv("GRAPHMEMORY_TEST_ADDR")
	digest := os.Getenv("GRAPHMEMORY_TEST_DIGEST")
	if addr == "" || digest == "" {
		t.Skipf("skipping pinned-image integration test: set GRAPHMEMORY_TEST_ADDR and GRAPHMEMORY_TEST_DIGEST (the address of a falkordb/falkordb:v4.22.3 container and its image digest) to run it; got addr=%q digest=%q", addr, digest)
	}
	if digest != integrationDigest {
		t.Skipf("skipping: GRAPHMEMORY_TEST_DIGEST %q does not match the pinned digest %q; run against the pinned image and retry", digest, integrationDigest)
	}
	const dim = 4
	root, err := New(Config{
		Addr:            addr,
		VectorDimension: dim,
		Metric:          "cosine",
		ConnectTimeout:  5 * time.Second,
		ReadTimeout:     5 * time.Second,
		WriteTimeout:    5 * time.Second,
		QueryTimeout:    10 * time.Second,
	})
	if err != nil {
		t.Fatalf("driver.New: %v", err)
	}
	client, err := falkordb.FalkorDBNew(&falkordb.ConnectionOption{
		Addr:        addr,
		DialTimeout: 5 * time.Second,
		ReadTimeout: 5 * time.Second,
		PoolTimeout: 6 * time.Second,
	})
	if err != nil {
		_ = root.Close()
		t.Fatalf("executor client: %v", err)
	}
	// The container this suite runs against is dedicated to the run, so
	// teardown drops every graph key the server lists (queries
	// auto-create their keys) and verifies the server ends empty.
	t.Cleanup(func() {
		graphs, err := client.ListGraphs()
		if err != nil {
			t.Errorf("cleanup GRAPH.LIST: %v", err)
		}
		for _, key := range graphs {
			_ = client.SelectGraph(key).Delete()
		}
		if graphs, err = client.ListGraphs(); err != nil {
			t.Errorf("cleanup GRAPH.LIST (verify): %v", err)
		} else if len(graphs) != 0 {
			t.Errorf("cleanup must leave no graph keys behind, found %v", graphs)
		}
		if client.Conn != nil {
			_ = client.Conn.Close()
		}
		_ = root.Close()
	})
	return &searchTestEnv{
		root:  root,
		view:  root.View(&group),
		exec:  falkorExecutor{client: client},
		group: group,
		dim:   dim,
	}
}

// searcher builds the concrete searcher for the env's view with
// relationship vectors reported supported (this image supports them).
func (e *searchTestEnv) searcher(t *testing.T, groupIDs []string) *FalkorSearcher {
	t.Helper()
	searcher, err := NewFalkorSearcher(e.exec, e.view, groupIDs, func() bool { return true })
	if err != nil {
		t.Fatalf("NewFalkorSearcher: %v", err)
	}
	return searcher
}

// seedEdge is one seeded fact edge of the integration corpus.
type seedEdge struct {
	uuid      string
	source    string
	target    string
	name      string
	fact      string
	embedding []float32
	validAt   *time.Time
	invalidAt *time.Time
	createdAt time.Time
	expiredAt *time.Time
}

func at(t *testing.T, iso string) *time.Time {
	t.Helper()
	instant, err := utils.ParseFlexible(iso)
	if err != nil {
		t.Fatalf("parse %s: %v", iso, err)
	}
	return &instant
}

// effectiveCreatedAt returns the stored created_at of a seeded edge:
// the seed default when the edge did not carry one.
func (e seedEdge) effectiveCreatedAt() time.Time {
	if e.createdAt.IsZero() {
		return time.Date(2026, 1, 15, 10, 0, 0, 0, time.UTC)
	}
	return e.createdAt
}

// seed writes the corpus: entity nodes for the endpoints, then the fact
// edges with their embeddings and dates.
func (e *searchTestEnv) seed(t *testing.T, edges []seedEdge) {
	t.Helper()
	ctx := t.Context()
	nodeUUIDs := map[string]bool{}
	for _, edge := range edges {
		nodeUUIDs[edge.source] = true
		nodeUUIDs[edge.target] = true
	}
	nodes := make([]models.EntityNode, 0, len(nodeUUIDs))
	for uuid := range nodeUUIDs {
		nodes = append(nodes, models.EntityNode{
			UUID:          uuid,
			GroupID:       e.group,
			Name:          uuid,
			NameEmbedding: testVector(e.dim),
			CreatedAt:     time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC),
		})
	}
	if err := e.root.View(&e.group).EntityNodes().SaveBatch(ctx, nodes); err != nil {
		t.Fatalf("seed nodes: %v", err)
	}
	rows := make([]models.EntityEdge, len(edges))
	for i, edge := range edges {
		rows[i] = models.EntityEdge{
			UUID:           edge.uuid,
			GroupID:        e.group,
			SourceNodeUUID: edge.source,
			TargetNodeUUID: edge.target,
			Name:           edge.name,
			Fact:           edge.fact,
			FactEmbedding:  edge.embedding,
			CreatedAt:      edge.effectiveCreatedAt(),
			ValidAt:        edge.validAt,
			InvalidAt:      edge.invalidAt,
			ExpiredAt:      edge.expiredAt,
		}
	}
	if err := e.root.View(&e.group).Edges().SaveEntityEdgeBatch(ctx, rows); err != nil {
		t.Fatalf("seed edges: %v", err)
	}
}

// baselineSimilarity computes the similarity scale the search surface
// exposes for one stored embedding: cosine similarity rescaled through
// the distance transform, (2 - (1 - cos)) / 2 = (1 + cos) / 2.
func baselineSimilarity(t *testing.T, query []float32, stored []float32) float64 {
	t.Helper()
	a := make([]float64, len(query))
	b := make([]float64, len(stored))
	for i := range query {
		a[i] = float64(query[i])
		b[i] = float64(stored[i])
	}
	cosine, err := utils.CosineSimilarity(a, b)
	if err != nil {
		t.Fatalf("cosine baseline: %v", err)
	}
	return (1 + cosine) / 2
}

// assertScoresAlmostEqual compares server-returned scores against the
// float64 baseline within float32 storage tolerance.
func assertScoresAlmostEqual(t *testing.T, got, want float64, context string) {
	t.Helper()
	if math.Abs(got-want) > 1e-6 {
		t.Errorf("%s: score %v, want baseline %v", context, got, want)
	}
}

// The exact route under a restrictive date filter must equal an
// independently computed brute-force baseline: same survivors, same
// order, same scores within float32 tolerance.
func TestIntegration_ExactFilterMatchesBruteForceBaseline(t *testing.T) {
	env := newSearchTestEnv(t, "itexact")
	query := []float32{1, 0, 0, 0}
	edges := []seedEdge{
		{uuid: "edge-near", source: "n1", target: "n2", name: "near", fact: "near fact", embedding: []float32{1, 0, 0, 0}, validAt: at(t, "2026-03-01T00:00:00Z")},
		{uuid: "edge-diag-a", source: "n2", target: "n3", name: "diag-a", fact: "diagonal fact", embedding: []float32{1, 1, 0, 0}, validAt: at(t, "2026-04-01T00:00:00Z")},
		{uuid: "edge-diag-b", source: "n3", target: "n4", name: "diag-b", fact: "diagonal fact two", embedding: []float32{2, 1, 0, 0}, validAt: at(t, "2026-05-01T00:00:00Z")},
		{uuid: "edge-old-near", source: "n4", target: "n5", name: "old-near", fact: "old near fact", embedding: []float32{1, 0, 0, 0}, validAt: at(t, "2026-01-05T00:00:00Z")},
		{uuid: "edge-ortho", source: "n5", target: "n1", name: "ortho", fact: "orthogonal fact", embedding: []float32{0, 1, 0, 0}, validAt: at(t, "2026-06-01T00:00:00Z")},
	}
	env.seed(t, edges)

	// Restrictive filter: valid_at > 2026-02-01. The baseline evaluates
	// the same predicate and the same scoring independently.
	cutoff := at(t, "2026-02-01T00:00:00Z")
	type baseline struct {
		uuid  string
		score float64
	}
	var want []baseline
	for _, edge := range edges {
		if edge.validAt == nil || !edge.validAt.After(*cutoff) {
			continue
		}
		score := baselineSimilarity(t, query, edge.embedding)
		if score > 0.6 {
			want = append(want, baseline{uuid: edge.uuid, score: score})
		}
	}
	slices.SortStableFunc(want, func(a, b baseline) int { return cmp.Compare(b.score, a.score) })

	searcher := env.searcher(t, []string{env.group})
	filter := &search.EdgeSearchFilter{ValidAt: [][]search.DateFilter{{{Date: cutoff, Op: search.DateGt}}}}
	got, err := searcher.EdgeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: query}, 10, 0.6, filter)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(want) {
		t.Fatalf("exact route returned %d candidates %v, want the %d baseline survivors %v", len(got), got, len(want), want)
	}
	for i, wantItem := range want {
		if got[i].UUID != wantItem.uuid {
			t.Errorf("position %d: uuid %q, want baseline %q", i, got[i].UUID, wantItem.uuid)
		}
		assertScoresAlmostEqual(t, got[i].Score, wantItem.score, wantItem.uuid)
	}
}

// The eligible unfiltered query takes the HNSW path on this image
// (relationship vectors supported) and returns the same top-k as the
// independent baseline within tolerance.
func TestIntegration_EligibleHNSWWithinTolerance(t *testing.T) {
	env := newSearchTestEnv(t, "ithnsw")
	query := []float32{1, 0, 0, 0}
	edges := []seedEdge{
		{uuid: "h-identical", source: "n1", target: "n2", name: "identical", fact: "identical fact", embedding: []float32{1, 0, 0, 0}},
		{uuid: "h-diag-a", source: "n2", target: "n3", name: "diag-a", fact: "diag a", embedding: []float32{1, 1, 0, 0}},
		{uuid: "h-diag-b", source: "n3", target: "n4", name: "diag-b", fact: "diag b", embedding: []float32{2, 1, 0, 0}},
		{uuid: "h-ortho", source: "n4", target: "n5", name: "ortho", fact: "ortho", embedding: []float32{0, 1, 0, 0}},
		{uuid: "h-opposite", source: "n5", target: "n1", name: "opposite", fact: "opposite", embedding: []float32{-1, 0, 0, 0}},
	}
	env.seed(t, edges)

	const k = 3
	type baseline struct {
		uuid  string
		score float64
	}
	var want []baseline
	for _, edge := range edges {
		want = append(want, baseline{uuid: edge.uuid, score: baselineSimilarity(t, query, edge.embedding)})
	}
	slices.SortStableFunc(want, func(a, b baseline) int { return cmp.Compare(b.score, a.score) })
	want = want[:k]

	searcher := env.searcher(t, []string{env.group})
	got, err := searcher.EdgeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: query}, k, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) != len(want) {
		t.Fatalf("HNSW returned %d candidates %v, want top-%d %v", len(got), got, k, want)
	}
	for i, wantItem := range want {
		if got[i].UUID != wantItem.uuid {
			t.Errorf("position %d: uuid %q, want %q", i, got[i].UUID, wantItem.uuid)
		}
		assertScoresAlmostEqual(t, got[i].Score, wantItem.score, wantItem.uuid)
	}
}

// truth is the three-valued truth value of one WHERE term.
type truth uint8

const (
	truthFalse truth = iota
	truthTrue
	truthNull
)

// or3 and and3 combine truth values with Cypher semantics: WHERE keeps
// only TRUE rows.
func or3(a, b truth) truth {
	switch {
	case a == truthTrue || b == truthTrue:
		return truthTrue
	case a == truthNull || b == truthNull:
		return truthNull
	default:
		return truthFalse
	}
}

func and3(a, b truth) truth {
	switch {
	case a == truthFalse || b == truthFalse:
		return truthFalse
	case a == truthNull || b == truthNull:
		return truthNull
	default:
		return truthTrue
	}
}

// compareDates evaluates one comparison against an optional stored
// instant with null semantics.
func compareDates(op search.DateOp, stored *time.Time, bound *time.Time) truth {
	switch op {
	case search.DateIsNull:
		if stored == nil {
			return truthTrue
		}
		return truthFalse
	case search.DateIsNotNull:
		if stored != nil {
			return truthTrue
		}
		return truthFalse
	}
	if stored == nil || bound == nil {
		return truthNull
	}
	switch op {
	case search.DateEq:
		return boolTruth(stored.Equal(*bound))
	case search.DateNeq:
		return boolTruth(!stored.Equal(*bound))
	case search.DateGt:
		return boolTruth(stored.After(*bound))
	case search.DateLt:
		return boolTruth(stored.Before(*bound))
	case search.DateGte:
		return boolTruth(!stored.Before(*bound))
	case search.DateLte:
		return boolTruth(!stored.After(*bound))
	default:
		return truthNull
	}
}

func boolTruth(value bool) truth {
	if value {
		return truthTrue
	}
	return truthFalse
}

// satisfiesDateGroups evaluates one fixture field's OR-of-AND groups
// against an edge's stored instant.
func satisfiesDateGroups(groups [][]search.DateFilter, stored *time.Time) truth {
	result := truthNull
	first := true
	for _, group := range groups {
		groupResult := truthTrue
		anyTerm := false
		for _, df := range group {
			anyTerm = true
			groupResult = and3(groupResult, compareDates(df.Op, stored, df.Date))
		}
		if !anyTerm {
			groupResult = truthNull
		}
		if first {
			result = groupResult
			first = false
		} else {
			result = or3(result, groupResult)
		}
	}
	return result
}

// The restrictive date fixtures from the parity corpus execute on the
// exact route and return exactly the edges an independent evaluation of
// the same predicate selects.
func TestIntegration_RestrictiveFixturesMatchExactRoute(t *testing.T) {
	env := newSearchTestEnv(t, "itfixtures")
	query := []float32{1, 0, 0, 0}
	// The corpus spans every comparison the fixtures make: valid_at from
	// January to July 2026, created_at inside and outside the fixture
	// window, invalid_at set on one edge only, expired_at set on most.
	edges := []seedEdge{
		{uuid: "fx-jan", source: "n1", target: "n2", name: "jan", fact: "january fact", embedding: []float32{1, 0, 0, 0}, validAt: at(t, "2026-01-20T09:30:00Z"), expiredAt: at(t, "2026-09-01T00:00:00Z")},
		{uuid: "fx-apr", source: "n2", target: "n3", name: "apr", fact: "april fact", embedding: []float32{1, 1, 0, 0}, validAt: at(t, "2026-04-15T00:00:00Z"), expiredAt: at(t, "2026-09-01T00:00:00Z")},
		{uuid: "fx-jul", source: "n3", target: "n4", name: "jul", fact: "july fact", embedding: []float32{1, 0, 1, 0}, validAt: at(t, "2026-07-01T00:00:00Z")},
		{uuid: "fx-may-invalid", source: "n4", target: "n5", name: "may-invalid", fact: "may fact", embedding: []float32{0, 1, 0, 0}, validAt: at(t, "2026-05-05T00:00:00Z"), invalidAt: at(t, "2026-06-01T00:00:00Z"), expiredAt: at(t, "2026-09-01T00:00:00Z")},
		{uuid: "fx-created-late", source: "n5", target: "n1", name: "created-late", fact: "late fact", embedding: []float32{1, 0, 0, 0}, validAt: at(t, "2026-02-01T00:00:00Z"), createdAt: time.Date(2026, 3, 1, 0, 0, 0, 0, time.UTC), expiredAt: at(t, "2026-09-01T00:00:00Z")},
		{uuid: "fx-created-in-window", source: "n1", target: "n3", name: "created-in-window", fact: "window fact", embedding: []float32{1, 1, 1, 0}, validAt: at(t, "2026-06-01T00:00:00Z"), createdAt: time.Date(2026, 2, 1, 0, 0, 0, 0, time.UTC), expiredAt: at(t, "2026-09-01T00:00:00Z")},
	}
	env.seed(t, edges)

	searcher := env.searcher(t, []string{env.group})
	for _, tc := range loadFixture(t, "date_filters.json") {
		var input map[string]any
		if err := json.Unmarshal(tc.Input, &input); err != nil {
			t.Fatalf("%s: %v", tc.ID, err)
		}
		filter := fixtureEdgeFilter(t, input)
		if err := filter.Validate(); err != nil {
			// A value operator paired with an absent date is rendering
			// parity only (unit-pinned byte truth); the search entry
			// rejects the combination, so it never executes.
			continue
		}
		if !slices.ContainsFunc(tc.ExpectedFilterQueries, func(fragment string) bool {
			return strings.Contains(fragment, "e.")
		}) {
			// Degenerate shapes ("()", "( OR )") are rendering parity
			// only; executing them server-side is not part of the
			// fixture contract.
			continue
		}
		got, err := searcher.EdgeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: query}, 10, 0, filter)
		if err != nil {
			t.Fatalf("%s: %v", tc.ID, err)
		}
		// Independent evaluation: an edge qualifies when every set
		// field's OR-of-AND predicate is TRUE for its stored instant.
		var wantUUIDs []string
		for _, edge := range edges {
			qualifies := true
			for field, groups := range map[string][][]search.DateFilter{
				"valid_at":   filter.ValidAt,
				"invalid_at": filter.InvalidAt,
				"created_at": filter.CreatedAt,
				"expired_at": filter.ExpiredAt,
			} {
				if groups == nil {
					continue
				}
				stored := edge.validAt
				switch field {
				case "invalid_at":
					stored = edge.invalidAt
				case "created_at":
					instant := edge.effectiveCreatedAt()
					stored = &instant
				case "expired_at":
					stored = edge.expiredAt
				}
				if satisfiesDateGroups(groups, stored) != truthTrue {
					qualifies = false
					break
				}
			}
			if qualifies {
				wantUUIDs = append(wantUUIDs, edge.uuid)
			}
		}
		gotUUIDs := make([]string, len(got))
		for i, candidate := range got {
			gotUUIDs[i] = candidate.UUID
		}
		if !sameSet(gotUUIDs, wantUUIDs) {
			t.Errorf("%s: exact route returned %v, want the independently evaluated set %v", tc.ID, gotUUIDs, wantUUIDs)
		}
	}
}

func sameSet(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	sortedA := slices.Clone(a)
	sortedB := slices.Clone(b)
	slices.Sort(sortedA)
	slices.Sort(sortedB)
	return slices.Equal(sortedA, sortedB)
}

// BM25 end-to-end: the fulltext statement with its endpoint-projection
// workaround executes on the pinned server and returns only the edges
// whose facts carry the query terms, scored descending.
func TestIntegration_BM25FulltextRoundTrip(t *testing.T) {
	env := newSearchTestEnv(t, "itbm25")
	edges := []seedEdge{
		{uuid: "bm-fox", source: "n1", target: "n2", name: "fox-fact", fact: "the quick fox jumps", embedding: []float32{1, 0, 0, 0}},
		{uuid: "bm-fox-two", source: "n2", target: "n3", name: "fox-fact-two", fact: "fox fox fox", embedding: []float32{0, 1, 0, 0}},
		{uuid: "bm-hen", source: "n3", target: "n4", name: "hen-fact", fact: "lazy hen sleeps", embedding: []float32{0, 0, 1, 0}},
	}
	env.seed(t, edges)
	searcher := env.searcher(t, []string{env.group})
	got, err := searcher.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "fox jumps"}, 10, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(got) == 0 {
		t.Fatal("BM25 returned no candidates for a matching query")
	}
	for _, candidate := range got {
		if candidate.UUID != "bm-fox" && candidate.UUID != "bm-fox-two" {
			t.Errorf("candidate %q does not carry the query terms", candidate.UUID)
		}
		if candidate.Score <= 0 {
			t.Errorf("candidate %q has non-positive BM25 score %v", candidate.UUID, candidate.Score)
		}
	}
	for i := 1; i < len(got); i++ {
		if got[i].Score > got[i-1].Score {
			t.Errorf("BM25 scores not descending: %v then %v", got[i-1].Score, got[i].Score)
		}
	}
	// An all-stopword query returns nothing without dispatching.
	empty, err := searcher.EdgeCandidates(t.Context(), search.MethodBM25, search.Query{Text: "the and of"}, 10, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	if len(empty) != 0 {
		t.Errorf("all-stopword query returned %v, want nothing", empty)
	}
}

// BFS end-to-end: expanding from one origin over RELATES_TO|MENTIONS to
// depth 3 reaches exactly the edges within three hops.
func TestIntegration_BFSDepthThreeRoundTrip(t *testing.T) {
	env := newSearchTestEnv(t, "itbfs")
	edges := []seedEdge{
		{uuid: "hop-1", source: "a", target: "b", name: "a-b", fact: "first hop", embedding: []float32{1, 0, 0, 0}},
		{uuid: "hop-2", source: "b", target: "c", name: "b-c", fact: "second hop", embedding: []float32{1, 0, 0, 0}},
		{uuid: "hop-3", source: "c", target: "d", name: "c-d", fact: "third hop", embedding: []float32{1, 0, 0, 0}},
		{uuid: "hop-4-deep", source: "d", target: "e", name: "d-e", fact: "fourth hop beyond depth", embedding: []float32{1, 0, 0, 0}},
		{uuid: "shortcut", source: "a", target: "c", name: "a-c", fact: "shortcut hop", embedding: []float32{1, 0, 0, 0}},
		{uuid: "unrelated", source: "x", target: "y", name: "x-y", fact: "unrelated hop", embedding: []float32{1, 0, 0, 0}},
	}
	env.seed(t, edges)
	searcher := env.searcher(t, []string{env.group})
	got, err := searcher.EdgeCandidates(t.Context(), search.MethodBFS, search.Query{BFSOriginNodeUUIDs: []string{"a"}}, 20, 0, nil)
	if err != nil {
		t.Fatal(err)
	}
	gotUUIDs := make([]string, len(got))
	for i, candidate := range got {
		gotUUIDs[i] = candidate.UUID
	}
	// From a, within three hops: hop-1 (a-b), hop-2 (b-c), hop-3 (c-d),
	// the shortcut (a-c), and hop-4-deep - because the shortcut makes
	// a->c->d->e a three-hop path to e. The unrelated edge is
	// unreachable; no path from a reaches x.
	want := []string{"hop-1", "hop-2", "hop-3", "hop-4-deep", "shortcut"}
	if !sameSet(gotUUIDs, want) {
		t.Errorf("BFS depth 3 from a returned %v, want %v", gotUUIDs, want)
	}
}
