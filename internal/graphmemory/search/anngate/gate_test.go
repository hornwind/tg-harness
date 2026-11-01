package anngate_test

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"os/exec"
	"path/filepath"
	"strings"
	"testing"
	"time"

	falkordb "github.com/FalkorDB/falkordb-go/v2"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/graphmemory/search/anngate"
)

// The pinned server image every gate measurement must run against; the
// recorded evidence and the observed index behavior are only valid for
// this digest.
const pinnedDigest = "sha256:725b74d400124862c9e0f318c56bfb3c55b97cd7f301d9dfe8685980fb3c8195"

const (
	pinnedRepo = "falkordb/falkordb"

	// The gate runs at the production embedding width: a toy dimension
	// would not exercise the index geometry production recall depends on.
	gateDim = 1024

	// The recipes' shared search limit is 10 and dispatch doubles the
	// per-method budget into the approximate index's k, so gateK is the
	// value that actually reaches the server in production. Measuring any
	// other k would not bind production behavior.
	recipeLimit = 10
	gateK       = 2 * recipeLimit

	gateRuns          = 3
	passThreshold     = 0.95
	seedChunk         = 64
	routeProofVectors = 64
	freezeRounds      = 5

	defaultContainer = "falkordb-dev-016"

	// annStatementMarker identifies the approximate vector-index call;
	// exactStatementMarker identifies the brute-force scan it must replace.
	annStatementMarker   = "db.idx.vector.queryRelationships('RELATES_TO', 'fact_embedding'"
	exactStatementMarker = "MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)"

	// The node and community approximate calls address the node vector
	// indexes; their brute-force replacement scores with the cosine
	// distance function, which is the marker checked in absence.
	nodeANNMarker      = "db.idx.vector.queryNodes('Entity', 'name_embedding'"
	communityANNMarker = "db.idx.vector.queryNodes('Community', 'name_embedding'"
)

// frozenSpec is the committed corpus identity: version, seed, geometry and
// size. The frozen files under testdata are the product of this spec plus
// the recorded perturbation rounds, and regeneration from the same inputs
// reproduces them byte for byte.
//
// Size rationale: 4 groups x 800 vectors = 3200 stored facts at dimension
// 1024. Per group-scoped query the eligible set is 800 vectors while the
// approximate index explores a frontier of a few dozen nodes (default
// efRuntime 10, k 20), so the index provably prunes instead of scanning
// exhaustively. Vectors cluster around 16 gaussian centers per group
// because production embeddings cluster by topic.
var frozenSpec = anngate.GenSpec{
	Version:         "ann-corpus-v1",
	Seed:            20261031,
	Dim:             gateDim,
	Groups:          4,
	VectorsPerGroup: 800,
	CentersPerGroup: 16,
	QueriesPerGroup: 8,
	VectorNoise:     0.45,
	QueryNoise:      0.55,
	Quantum:         1e-4,
}

// gateActivated skips the server-bound tests unless the gate flag and the
// shared pinned-server environment are set, so ordinary test runs need no
// server.
func gateActivated(t *testing.T) {
	t.Helper()
	if os.Getenv("GRAPHMEMORY_ANN_GATE") != "1" {
		t.Skip("ann gate requires the pinned image; set GRAPHMEMORY_ANN_GATE=1")
	}
	requireServerEnv(t)
}

// freezeActivated is the same guard for the freeze runner that produces
// the committed testdata files.
func freezeActivated(t *testing.T) {
	t.Helper()
	if os.Getenv("GRAPHMEMORY_ANN_FREEZE") != "1" {
		t.Skip("corpus freeze runner not requested; set GRAPHMEMORY_ANN_FREEZE=1 to regenerate testdata")
	}
	requireServerEnv(t)
}

func requireServerEnv(t *testing.T) {
	t.Helper()
	if os.Getenv("GRAPHMEMORY_TEST_ADDR") == "" || os.Getenv("GRAPHMEMORY_TEST_DIGEST") == "" {
		t.Skip("ann gate needs GRAPHMEMORY_TEST_ADDR and GRAPHMEMORY_TEST_DIGEST pointing at the pinned falkordb container")
	}
}

// assertPinnedServer fails the run unless the configured digest is the
// pinned one AND the running container's image actually carries that repo
// digest. A manually noted verification is not acceptance evidence, so the
// check happens here, at gate start, through the docker CLI.
func assertPinnedServer(t *testing.T) {
	t.Helper()
	digest := os.Getenv("GRAPHMEMORY_TEST_DIGEST")
	if digest != pinnedDigest {
		t.Fatalf("GRAPHMEMORY_TEST_DIGEST %q is not the pinned digest %q: the gate only produces evidence against the pinned image; start that image and set the digest to its repo digest", digest, pinnedDigest)
	}
	container := os.Getenv("GRAPHMEMORY_ANN_GATE_CONTAINER")
	if container == "" {
		container = defaultContainer
	}
	imageID := strings.TrimSpace(dockerOutput(t, "inspect", container, "--format", "{{.Image}}"))
	raw := dockerOutput(t, "image", "inspect", imageID, "--format", "{{json .RepoDigests}}")
	var digests []string
	if err := json.Unmarshal([]byte(raw), &digests); err != nil {
		t.Fatalf("cannot decode repo digests %s of image %s: %v", raw, imageID, err)
	}
	want := fmt.Sprintf("%s@%s", pinnedRepo, pinnedDigest)
	if !contains(digests, want) {
		t.Fatalf("container %s runs image %s whose repo digests %v lack the pinned %s: re-run the gate against a container started from the pinned image", container, imageID, digests, want)
	}
	t.Logf("DIGEST container=%s image=%s repoDigest=%s", container, imageID, want)
}

func dockerOutput(t *testing.T, args ...string) string {
	t.Helper()
	out, err := exec.Command("docker", args...).Output()
	if err != nil {
		t.Fatalf("docker %s failed: %v; the gate verifies the running server's image digest through the docker CLI, so run it where docker is reachable", strings.Join(args, " "), err)
	}
	return string(out)
}

func contains(items []string, want string) bool {
	for _, item := range items {
		if item == want {
			return true
		}
	}
	return false
}

// falkorExecutor adapts a dedicated pinned-client connection to the
// Executor seam, mirroring the search package's integration harness.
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

// recordingExec records every statement dispatched through it, so the gate
// can prove the approximate route was actually taken, statement by
// statement.
type recordingExec struct {
	inner   search.Executor
	queries []string
}

func (r *recordingExec) Execute(ctx context.Context, key, query string, params map[string]any) ([]map[string]any, error) {
	r.queries = append(r.queries, query)
	return r.inner.Execute(ctx, key, query, params)
}

// gateServer bundles the driver root and the dedicated client the gate
// measures through. Teardown drops every graph key the server lists and
// verifies the server ends empty.
type gateServer struct {
	root   *driver.Root
	client *falkordb.FalkorDB
	exec   search.Executor
}

func newGateServer(t *testing.T) *gateServer {
	t.Helper()
	addr := os.Getenv("GRAPHMEMORY_TEST_ADDR")
	root, err := driver.New(driver.Config{
		Addr:            addr,
		VectorDimension: gateDim,
		Metric:          "cosine",
		ConnectTimeout:  5 * time.Second,
		ReadTimeout:     60 * time.Second,
		WriteTimeout:    60 * time.Second,
		QueryTimeout:    30 * time.Second,
	})
	if err != nil {
		t.Fatalf("driver.New: %v", err)
	}
	client, err := falkordb.FalkorDBNew(&falkordb.ConnectionOption{
		Addr:        addr,
		DialTimeout: 5 * time.Second,
		ReadTimeout: 60 * time.Second,
		PoolTimeout: 61 * time.Second,
	})
	if err != nil {
		_ = root.Close()
		t.Fatalf("gate executor client: %v", err)
	}
	s := &gateServer{root: root, client: client, exec: falkorExecutor{client: client}}
	t.Cleanup(func() {
		s.dropAllGraphs(t)
		if client.Conn != nil {
			_ = client.Conn.Close()
		}
		_ = root.Close()
	})
	return s
}

// dropAllGraphs deletes every graph key the server lists and then proves
// the server empty. The gate calls it before and after every run: a
// surviving graph would corrupt the next run's eligible count and exact
// target through get-or-update or duplicate inserts.
func (s *gateServer) dropAllGraphs(t *testing.T) {
	t.Helper()
	graphs, err := s.client.ListGraphs()
	if err != nil {
		t.Fatalf("GRAPH.LIST failed during gate cleanup: %v; drop the remaining gate graphs manually before re-running", err)
	}
	for _, key := range graphs {
		_ = s.client.SelectGraph(key).Delete()
	}
	if graphs, err = s.client.ListGraphs(); err != nil {
		t.Fatalf("GRAPH.LIST verification failed during gate cleanup: %v", err)
	}
	if len(graphs) != 0 {
		t.Fatalf("gate cleanup must leave the server empty, GRAPH.LIST reports %v; a surviving graph would corrupt the next run's eligible counts", graphs)
	}
}

var gateTime = time.Date(2026, 1, 15, 10, 0, 0, 0, time.UTC)

// seedGroup writes one group's corpus slice into the group's own graph
// key, in corpus order, then proves the eligible count: the number of
// stored fact edges must equal the number of vectors inserted.
func (s *gateServer) seedGroup(t *testing.T, corpus anngate.Corpus, idxs []int, physGroup string) {
	t.Helper()
	ctx := t.Context()
	view := s.root.View(&physGroup)
	src := fmt.Sprintf("%s-src", physGroup)
	dst := fmt.Sprintf("%s-dst", physGroup)
	basis := make([]float32, gateDim)
	basis[0] = 1
	nodes := []models.EntityNode{
		{UUID: src, GroupID: physGroup, Name: src, NameEmbedding: basis, CreatedAt: gateTime},
		{UUID: dst, GroupID: physGroup, Name: dst, NameEmbedding: basis, CreatedAt: gateTime},
	}
	if err := view.EntityNodes().SaveBatch(ctx, nodes); err != nil {
		t.Fatalf("seed endpoint nodes for group %s: %v", physGroup, err)
	}
	for start := 0; start < len(idxs); start += seedChunk {
		end := min(start+seedChunk, len(idxs))
		edges := make([]models.EntityEdge, end-start)
		for i, idx := range idxs[start:end] {
			edges[i] = models.EntityEdge{
				UUID:           corpus.IDs[idx],
				GroupID:        physGroup,
				SourceNodeUUID: src,
				TargetNodeUUID: dst,
				Name:           "gate fact",
				Fact:           fmt.Sprintf("gate fact %s", corpus.IDs[idx]),
				FactEmbedding:  corpus.Vectors[idx],
				CreatedAt:      gateTime,
			}
		}
		if err := view.Edges().SaveEntityEdgeBatch(ctx, edges); err != nil {
			t.Fatalf("seed edges %d..%d for group %s: %v", start, end, physGroup, err)
		}
	}
	rows, err := s.exec.Execute(ctx, view.GraphKey(), "MATCH ()-[e:RELATES_TO]->() RETURN count(e) AS eligible", nil)
	if err != nil {
		t.Fatalf("count eligible edges for group %s: %v", physGroup, err)
	}
	if len(rows) != 1 {
		t.Fatalf("eligible count for group %s returned %d rows, want exactly one", physGroup, len(rows))
	}
	eligible, ok := rows[0]["eligible"].(int64)
	if !ok {
		t.Fatalf("eligible count for group %s has type %T, want an integer counter", physGroup, rows[0]["eligible"])
	}
	if int(eligible) != len(idxs) {
		t.Fatalf("group %s stores %d eligible edges, want the %d inserted: the index content does not match the corpus", physGroup, eligible, len(idxs))
	}
}

// logIndexOptions records the introspected vector-index settings of one
// group's relationship vector index, so the evidence file carries the
// HNSW parameters the measured server actually ran with.
func (s *gateServer) logIndexOptions(t *testing.T, physGroup string) {
	t.Helper()
	rows, err := s.exec.Execute(t.Context(), s.root.View(&physGroup).GraphKey(), "CALL db.indexes() YIELD label, entitytype, types, options", nil)
	if err != nil {
		t.Fatalf("introspect indexes for group %s: %v", physGroup, err)
	}
	for _, row := range rows {
		if row["label"] != "RELATES_TO" || row["entitytype"] != "RELATIONSHIP" {
			continue
		}
		encoded, err := json.Marshal(row)
		if err != nil {
			t.Fatalf("encode index options row for group %s: %v", physGroup, err)
		}
		t.Logf("INDEX OPTIONS group=%s %s", physGroup, encoded)
	}
}

// searcher builds a searcher on one view; hnsw selects whether
// relationship vector indexing is reported supported, which is exactly the
// dispatch seam between the approximate and exact routes.
func (s *gateServer) searcher(t *testing.T, physGroup string, exec search.Executor, hnsw bool) search.Searcher {
	t.Helper()
	supported := func() bool { return hnsw }
	sh, err := search.NewFalkorSearcher(exec, s.root.View(&physGroup), []string{physGroup}, supported)
	if err != nil {
		t.Fatalf("NewFalkorSearcher for group %s: %v", physGroup, err)
	}
	return sh
}

func loadFrozen(t *testing.T) (anngate.Corpus, anngate.QuerySet) {
	t.Helper()
	corpus, queries, err := anngate.Load(filepath.Join("testdata"))
	if err != nil {
		t.Fatalf("cannot load the frozen corpus files: %v; restore them from the repository or regenerate them with the freeze runner", err)
	}
	return corpus, queries
}

// assertANNRoute proves the statements just dispatched all went through
// the approximate vector index; the brute-force scan marker would mean
// the measurement silently ran the exact path.
func assertANNRoute(t *testing.T, rec *recordingExec, where string) {
	t.Helper()
	if len(rec.queries) == 0 {
		t.Fatalf("%s: no statement reached the executor; the search surface dispatched nothing", where)
	}
	for _, stmt := range rec.queries {
		if !strings.Contains(stmt, annStatementMarker) {
			t.Fatalf("%s: dispatch did not use the HNSW route, captured statement %q", where, stmt)
		}
	}
}

// assertStrictlyDecreasing fails on any exact float equality between
// neighboring scores: a tie makes the exact target set ill-defined, and
// the frozen query set was verified tie-free at freeze time.
func assertStrictlyDecreasing(t *testing.T, rows []search.Candidate, where string) {
	t.Helper()
	for i := 1; i < len(rows); i++ {
		if rows[i-1].Score == rows[i].Score {
			t.Fatalf("%s: exact baseline tie at rank %d (%s and %s both score %.17g): the frozen target is ill-defined here", where, i, rows[i-1].UUID, rows[i].UUID, rows[i].Score)
		}
	}
}

// recallOf is the gate metric: the fraction of the exact target's ID set
// recovered by the approximate path. Order never enters it, so near-tie
// order flips between the two paths cannot move the metric.
func recallOf(got []search.Candidate, target []search.Candidate) float64 {
	targetSet := make(map[string]bool, len(target))
	for _, c := range target {
		targetSet[c.UUID] = true
	}
	hits := 0
	for _, c := range got {
		if targetSet[c.UUID] {
			hits++
		}
	}
	return float64(hits) / float64(len(target))
}

// TestANNReleaseGateThreeFreshRuns is the release gate. Each run seeds the
// frozen corpus into fresh per-run graph keys (the whole server is proven
// empty before and after every run), measures every frozen query through
// the production dispatch surface - approximate route for the search,
// exact route as the baseline - and requires the arithmetic mean
// per-query recall to reach the threshold on every one of the three runs.
func TestANNReleaseGateThreeFreshRuns(t *testing.T) {
	gateActivated(t)
	assertPinnedServer(t)
	corpus, queries := loadFrozen(t)
	s := newGateServer(t)
	ctx := t.Context()

	means := make([]float64, gateRuns)
	var misses []int
	for run := 1; run <= gateRuns; run++ {
		s.dropAllGraphs(t)
		recalls := make([]float64, 0, len(queries.Queries))
		for _, group := range corpus.GroupNames() {
			physGroup := fmt.Sprintf("%s-r%d", group, run)
			s.seedGroup(t, corpus, corpus.GroupIndices(group), physGroup)
			rec := &recordingExec{inner: s.exec}
			hnsw := s.searcher(t, physGroup, rec, true)
			exact := s.searcher(t, physGroup, s.exec, false)
			for _, q := range queriesOfGroup(queries, group) {
				got, err := hnsw.EdgeCandidates(ctx, search.MethodCosineSimilarity, search.Query{Embedding: q.Vector}, gateK, anngate.KeepAllScore, nil)
				if err != nil {
					t.Fatalf("run %d query %s: approximate search failed: %v", run, q.ID, err)
				}
				assertANNRoute(t, rec, fmt.Sprintf("run %d query %s", run, q.ID))
				rows, err := exact.EdgeCandidates(ctx, search.MethodCosineSimilarity, search.Query{Embedding: q.Vector}, gateK+1, anngate.KeepAllScore, nil)
				if err != nil {
					t.Fatalf("run %d query %s: exact baseline failed: %v", run, q.ID, err)
				}
				if len(rows) == 0 {
					t.Fatalf("run %d query %s: exact baseline is empty; the target would be undefined", run, q.ID)
				}
				assertStrictlyDecreasing(t, rows, fmt.Sprintf("run %d query %s", run, q.ID))
				target := rows[:min(gateK, len(rows))]
				recall := recallOf(got, target)
				recalls = append(recalls, recall)
				t.Logf("RECALL run=%d query=%s hnsw=%d target=%d recall=%.6f", run, q.ID, len(got), len(target), recall)
				rec.queries = nil
			}
			if group == corpus.GroupNames()[0] {
				s.logIndexOptions(t, physGroup)
			}
		}
		mean := 0.0
		for _, r := range recalls {
			mean += r
		}
		mean /= float64(len(recalls))
		means[run-1] = mean
		status := "PASS"
		if mean < passThreshold {
			status = "MISS"
			misses = append(misses, run)
		}
		t.Logf("ANN RUN %d/%d: queries=%d k=%d mean_recall=%.6f threshold=%.2f %s", run, gateRuns, len(recalls), gateK, mean, passThreshold, status)
		s.dropAllGraphs(t)
	}
	if len(misses) > 0 {
		t.Fatalf("GATE FAILED: run(s) %v fell below the %.2f mean-recall threshold (run means %v); a miss requires a documented design revision followed by re-gating, never a threshold edit", misses, passThreshold, means)
	}
	t.Logf("ANN GATE PASS: %d fresh-index runs, mean recalls %v", gateRuns, means)
}

func queriesOfGroup(queries anngate.QuerySet, group string) []anngate.QueryVec {
	var out []anngate.QueryVec
	for _, q := range queries.Queries {
		if q.Group == group {
			out = append(out, q)
		}
	}
	return out
}

// TestANNRouteProofIngestionShapedQueriesUseHNSW proves the dispatch shape
// on the live server: an ingestion-shaped query - group-scoped, no filter
// fields set - must dispatch the approximate vector-index statement and
// not the brute-force scan. The statement is captured through the
// executor seam, so a silent fallback to brute force fails this test.
func TestANNRouteProofIngestionShapedQueriesUseHNSW(t *testing.T) {
	gateActivated(t)
	assertPinnedServer(t)
	corpus, queries := loadFrozen(t)
	s := newGateServer(t)
	s.dropAllGraphs(t)

	group := corpus.GroupNames()[0]
	s.seedGroup(t, corpus, corpus.GroupIndices(group)[:routeProofVectors], "route-proof")
	rec := &recordingExec{inner: s.exec}
	hnsw := s.searcher(t, "route-proof", rec, true)
	q := queriesOfGroup(queries, group)[0]

	got, err := hnsw.EdgeCandidates(t.Context(), search.MethodCosineSimilarity, search.Query{Embedding: q.Vector}, gateK, anngate.KeepAllScore, nil)
	if err != nil {
		t.Fatalf("route-proof query failed: %v", err)
	}
	if len(got) == 0 {
		t.Fatal("route-proof query returned no candidates: the seeded index answered nothing")
	}
	if len(rec.queries) != 1 {
		t.Fatalf("expected exactly one dispatched statement, captured %q", rec.queries)
	}
	stmt := rec.queries[0]
	if !strings.Contains(stmt, annStatementMarker) || strings.Contains(stmt, exactStatementMarker) {
		t.Fatalf("ingestion-shaped query (group-scoped, no filter fields) did not take the HNSW route, dispatched: %q", stmt)
	}
	t.Logf("ROUTE PROOF: ingestion-shaped query dispatched the HNSW vector-index statement (%d candidates returned)", len(got))
}

// TestANNRouteProofNodeAndCommunityQueriesUseHNSW proves the node and
// community dispatch shapes on the live server: community similarity has
// no filter surface and an unfiltered node similarity query has no filter
// field set, so both must dispatch their node vector index, never the
// brute-force cosine scan. The statements are captured through the
// executor seam, so a silent fallback to brute force fails this test.
// (Recall measurement stays edge-scoped: the frozen corpus and its
// tie-free verification were built for relationship vectors; extending
// it to nodes is a freeze-runner change, not a gate extension.)
func TestANNRouteProofNodeAndCommunityQueriesUseHNSW(t *testing.T) {
	gateActivated(t)
	assertPinnedServer(t)
	corpus, queries := loadFrozen(t)
	s := newGateServer(t)
	s.dropAllGraphs(t)

	group := corpus.GroupNames()[0]
	physGroup := fmt.Sprintf("%s-ncproof", group)
	view := s.root.View(&physGroup)
	idxs := corpus.GroupIndices(group)[:routeProofVectors]
	nodes := make([]models.EntityNode, len(idxs))
	communities := make([]models.CommunityNode, len(idxs))
	for i, idx := range idxs {
		id := corpus.IDs[idx]
		nodes[i] = models.EntityNode{
			UUID: id, GroupID: physGroup, Name: id,
			NameEmbedding: corpus.Vectors[idx], CreatedAt: gateTime,
		}
		communities[i] = models.CommunityNode{
			UUID: fmt.Sprintf("%s-community", id), GroupID: physGroup, Name: id,
			NameEmbedding: corpus.Vectors[idx], CreatedAt: gateTime,
		}
	}
	ctx := t.Context()
	if err := view.EntityNodes().SaveBatch(ctx, nodes); err != nil {
		t.Fatalf("seed entity nodes for group %s: %v", physGroup, err)
	}
	if err := view.Communities().SaveBatch(ctx, communities); err != nil {
		t.Fatalf("seed communities for group %s: %v", physGroup, err)
	}

	rec := &recordingExec{inner: s.exec}
	// Relationship-vector support is reported unsupported on purpose: the
	// node and community indexes are readiness requirements and must route
	// approximate regardless of the relationship capability.
	searcher, err := search.NewFalkorSearcher(rec, view, []string{physGroup}, func() bool { return false })
	if err != nil {
		t.Fatalf("NewFalkorSearcher for group %s: %v", physGroup, err)
	}
	q := queriesOfGroup(queries, group)[0]

	gotNodes, err := searcher.NodeCandidates(ctx, search.MethodCosineSimilarity, search.Query{Embedding: q.Vector}, gateK, anngate.KeepAllScore, nil)
	if err != nil {
		t.Fatalf("node route-proof query failed: %v", err)
	}
	if len(gotNodes) == 0 {
		t.Fatal("node route-proof query returned no candidates: the seeded index answered nothing")
	}
	stmt := rec.queries[len(rec.queries)-1]
	if !strings.Contains(stmt, nodeANNMarker) || strings.Contains(stmt, "vec.cosineDistance") {
		t.Fatalf("unfiltered node similarity did not take the HNSW route, dispatched: %q", stmt)
	}
	rec.queries = nil

	gotCommunities, err := searcher.CommunityCandidates(ctx, search.MethodCosineSimilarity, search.Query{Embedding: q.Vector}, gateK, anngate.KeepAllScore)
	if err != nil {
		t.Fatalf("community route-proof query failed: %v", err)
	}
	if len(gotCommunities) == 0 {
		t.Fatal("community route-proof query returned no candidates: the seeded index answered nothing")
	}
	stmt = rec.queries[len(rec.queries)-1]
	if !strings.Contains(stmt, communityANNMarker) || strings.Contains(stmt, "vec.cosineDistance") {
		t.Fatalf("community similarity did not take the HNSW route, dispatched: %q", stmt)
	}
	t.Logf("ROUTE PROOF: node and community similarity dispatched the HNSW node vector-index statements (%d node, %d community candidates)", len(gotNodes), len(gotCommunities))
}

// TestFreezeCorpusFiles regenerates and freezes the committed corpus and
// query files: generate from the frozen spec, verify every query's exact
// target on the pinned server (nonempty and tie-free), perturb tied
// queries deterministically until clean, then write testdata and prove the
// written bytes reproduce by regenerating them without a server.
func TestFreezeCorpusFiles(t *testing.T) {
	freezeActivated(t)
	assertPinnedServer(t)
	if err := frozenSpec.Validate(); err != nil {
		t.Fatalf("frozen spec is invalid: %v", err)
	}
	corpus, queries := anngate.Generate(frozenSpec)
	s := newGateServer(t)
	s.dropAllGraphs(t)
	ctx := t.Context()

	exactFor := func(group string) search.Searcher {
		return s.searcher(t, group, s.exec, false)
	}
	for _, group := range corpus.GroupNames() {
		s.seedGroup(t, corpus, corpus.GroupIndices(group), group)
	}
	queries.Perturbed = map[string]int{}
	for round := 1; round <= freezeRounds; round++ {
		violations, err := anngate.VerifyTargets(ctx, exactFor, queries, gateK)
		if err != nil {
			t.Fatalf("target verification round %d failed: %v", round, err)
		}
		if len(violations) == 0 {
			t.Logf("FREEZE targets verified tie-free after %d perturbation round(s), perturbed queries: %d", round-1, len(queries.Perturbed))
			break
		}
		if round == freezeRounds {
			t.Fatalf("queries still have empty or tied targets after %d perturbation rounds (violations %v): regenerate the corpus with a different seed", freezeRounds, violations)
		}
		for _, id := range violations {
			queries.Perturbed[id]++
			for i := range queries.Queries {
				if queries.Queries[i].ID == id {
					queries.Queries[i] = anngate.Perturb(frozenSpec, queries.Queries[i])
				}
			}
		}
		t.Logf("FREEZE round %d perturbed %d tied/empty quer(y|ies) %v", round, len(violations), violations)
	}
	if err := anngate.WriteFiles(corpus, queries, filepath.Join("testdata")); err != nil {
		t.Fatalf("write frozen files: %v", err)
	}
	assertFilesByteIdentical(t, corpus.Spec, queries.Perturbed)
	t.Logf("FROZE corpus version=%s seed=%d groups=%d vectors=%d queries=%d dim=%d", corpus.Spec.Version, corpus.Spec.Seed, corpus.Spec.Groups, len(corpus.Vectors), len(queries.Queries), corpus.Spec.Dim)
}

// assertFilesByteIdentical regenerates from the spec plus recorded
// perturbations and proves the rewritten files equal the frozen testdata
// byte for byte, which is the committed proof that regeneration is
// deterministic.
func assertFilesByteIdentical(t *testing.T, spec anngate.GenSpec, perturbed map[string]int) {
	t.Helper()
	regenCorpus, regenQueries := anngate.BuildFromSpec(spec, perturbed)
	dir := t.TempDir()
	if err := anngate.WriteFiles(regenCorpus, regenQueries, dir); err != nil {
		t.Fatalf("rewrite regenerated files: %v", err)
	}
	for _, name := range []string{"corpus.json", "queries.json"} {
		frozen, err := os.ReadFile(filepath.Join("testdata", name))
		if err != nil {
			t.Fatalf("read frozen %s: %v", name, err)
		}
		regenerated, err := os.ReadFile(filepath.Join(dir, name))
		if err != nil {
			t.Fatalf("read regenerated %s: %v", name, err)
		}
		if string(frozen) != string(regenerated) {
			t.Fatalf("%s regeneration is not byte-identical: frozen %d bytes, regenerated %d bytes; the freeze path is not deterministic", name, len(frozen), len(regenerated))
		}
	}
}

// TestCorpusDeterministic is the fast, server-free determinism check: two
// generations from one spec must produce identical corpora and query sets.
func TestCorpusDeterministic(t *testing.T) {
	t.Parallel()
	spec := anngate.GenSpec{
		Version:         "v-test",
		Seed:            42,
		Dim:             8,
		Groups:          3,
		VectorsPerGroup: 100,
		CentersPerGroup: 5,
		QueriesPerGroup: 4,
		VectorNoise:     0.4,
		QueryNoise:      0.6,
		Quantum:         1e-4,
	}
	c1, q1 := anngate.Generate(spec)
	c2, q2 := anngate.Generate(spec)
	if !sameCorpus(c1, c2) {
		t.Fatal("two generations produced different corpora")
	}
	if !sameQueries(q1, q2) {
		t.Fatal("two generations produced different query sets")
	}
}

// TestPerturbDeterministic proves the perturbation itself is a pure
// function and actually moves the vector.
func TestPerturbDeterministic(t *testing.T) {
	t.Parallel()
	spec := frozenSpec
	spec.Dim = 8
	_, q := anngate.Generate(spec)
	base := q.Queries[0]
	p1 := anngate.Perturb(spec, base)
	p2 := anngate.Perturb(spec, base)
	if !sameVectors(p1.Vector, p2.Vector) {
		t.Fatal("two perturbations of one query differ")
	}
	if sameVectors(base.Vector, p1.Vector) {
		t.Fatal("perturbation left the query vector unchanged")
	}
}

// TestFrozenCorpusRegenerates proves the committed testdata files are
// exactly what the recorded spec and perturbation rounds produce, without
// any server: editing a frozen file by hand breaks this test.
func TestFrozenCorpusRegenerates(t *testing.T) {
	t.Parallel()
	if _, err := os.Stat(filepath.Join("testdata", "corpus.json")); err != nil {
		t.Skip("frozen corpus not generated yet; run the freeze runner against the pinned server")
	}
	corpus, queries := loadFrozen(t)
	if corpus.Spec != frozenSpec {
		t.Fatalf("frozen corpus spec %+v does not match the recorded spec %+v: regenerate both together", corpus.Spec, frozenSpec)
	}
	regenCorpus, regenQueries := anngate.BuildFromSpec(frozenSpec, queries.Perturbed)
	if !sameCorpus(corpus, regenCorpus) {
		t.Fatal("regenerated corpus differs from the frozen corpus")
	}
	if !sameQueries(queries, regenQueries) {
		t.Fatal("regenerated query set differs from the frozen query set")
	}
	assertFilesByteIdentical(t, frozenSpec, queries.Perturbed)
}

func sameCorpus(a, b anngate.Corpus) bool {
	if a.Spec != b.Spec || !sameStrings(a.IDs, b.IDs) || !sameStrings(a.GroupIDs, b.GroupIDs) || len(a.Vectors) != len(b.Vectors) {
		return false
	}
	for i := range a.Vectors {
		if !sameVectors(a.Vectors[i], b.Vectors[i]) {
			return false
		}
	}
	return true
}

func sameQueries(a, b anngate.QuerySet) bool {
	if a.Spec != b.Spec || len(a.Queries) != len(b.Queries) {
		return false
	}
	for i := range a.Queries {
		if a.Queries[i].ID != b.Queries[i].ID || a.Queries[i].Group != b.Queries[i].Group || !sameVectors(a.Queries[i].Vector, b.Queries[i].Vector) {
			return false
		}
	}
	return true
}

func sameStrings(a, b []string) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func sameVectors(a, b []float32) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
