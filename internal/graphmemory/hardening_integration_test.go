package graphmemory

import (
	"context"
	"errors"
	"fmt"
	"math"
	"os"
	"regexp"
	"slices"
	"strings"
	"testing"
	"time"

	falkordb "github.com/FalkorDB/falkordb-go/v2"

	"github.com/hornwind/tg-harness/internal/graphmemory/crossencoder"
	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// hardeningDigest pins the server image the hardening suite was verified
// against (features/graph-pkg/evidence/capability-gate.md). A supplied
// digest that differs hard-fails: the suite's assertions are only valid
// against the pinned server.
const hardeningDigest = "sha256:725b74d400124862c9e0f318c56bfb3c55b97cd7f301d9dfe8685980fb3c8195"

// hardeningDim is the vector dimension every hardening root shares; the
// dimension-mismatch scenarios build their own deviant roots.
const hardeningDim = 4

// hardeningGuard resolves the pinned server address from the environment.
// An unset pair skips with the reason naming both variables; a supplied
// digest that does not match the pinned evidence value hard-fails, because
// a FalkorDB server cannot report its image digest over the protocol and
// the env var IS the identity check.
func hardeningGuard(t *testing.T) string {
	t.Helper()
	addr := os.Getenv("GRAPHMEMORY_TEST_ADDR")
	digest := os.Getenv("GRAPHMEMORY_TEST_DIGEST")
	if addr == "" || digest == "" {
		t.Skipf("skipping pinned-image integration test: set GRAPHMEMORY_TEST_ADDR and GRAPHMEMORY_TEST_DIGEST (the address of a falkordb/falkordb:v4.22.3 container and its image digest) to run it; got addr=%q digest=%q", addr, digest)
	}
	if digest != hardeningDigest {
		t.Fatalf("GRAPHMEMORY_TEST_DIGEST %q does not match the pinned digest %s from features/graph-pkg/evidence/capability-gate.md; run the suite against the pinned image", digest, hardeningDigest)
	}
	return addr
}

// groupIDSanitizer strips everything the fulltext-safe group charset
// dislikes: hyphens break the BM25 group prefix on the pinned server, so
// test group IDs keep ASCII letters and digits only.
var groupIDSanitizer = regexp.MustCompile(`[^A-Za-z0-9]+`)

// uniqueGroup derives a per-test group ID from the test name.
func uniqueGroup(t *testing.T) string {
	t.Helper()
	name := groupIDSanitizer.ReplaceAllString(t.Name(), "")
	if len(name) > 40 {
		name = name[:40]
	}
	return strings.ToLower(name)
}

// hardeningEnv is the shared real-server harness: a driver root, a
// GraphMemory over scripted generation and deterministic embeddings (no
// live model), and a dedicated teardown client. Cleanup drops every graph
// key the server lists and verifies the server ends empty.
type hardeningEnv struct {
	t      *testing.T
	addr   string
	root   *driver.Root
	g      *GraphMemory
	llm    *scriptedLLM
	emb    embedder.Embedder
	log    *countingLogger
	uuids  *sequenceUUIDs
	client *falkordb.FalkorDB
}

// newHardeningEnv builds the harness. groupID is the orchestrator's
// configured group ("" means the default graph).
func newHardeningEnv(t *testing.T, groupID string) *hardeningEnv {
	t.Helper()
	addr := hardeningGuard(t)
	root, err := driver.New(driver.Config{
		Addr:            addr,
		VectorDimension: hardeningDim,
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
		t.Fatalf("teardown client: %v", err)
	}
	env := &hardeningEnv{
		t:    t,
		addr: addr,
		root: root,
		llm: &scriptedLLM{responses: map[string]string{
			"ExtractedEntities":  corpusResponse(t, corpusModels, "nodes_valid"),
			"ExtractedEdges":     corpusResponse(t, corpusModels, "edges_valid"),
			"EdgeTimestamps":     corpusResponse(t, corpusModels, "ts_naive"),
			"NodeResolutions":    corpusResponse(t, corpusModels, "dedupe_nodes_no_duplicates"),
			"EdgeDuplicate":      corpusResponse(t, corpusModels, "dedupe_edges_none"),
			"SummarizedEntities": corpusResponse(t, corpusModels, "summaries_valid"),
		}},
		emb:    &fakeEmbedder{},
		log:    &countingLogger{},
		uuids:  &sequenceUUIDs{},
		client: client,
	}
	t.Cleanup(func() {
		// The container is dedicated to the run: drop every graph key the
		// server lists (queries auto-create their keys) and verify the
		// server ends empty.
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
	env.rebuild(groupID)
	return env
}

// rebuild constructs the orchestrator over the shared fakes.
func (env *hardeningEnv) rebuild(groupID string) {
	env.t.Helper()
	g, err := New(env.root, env.llm, env.emb, nil, Config{
		GroupID:                groupID,
		StoreRawEpisodeContent: true,
		Logger:                 env.log,
		Clock:                  fixedClock{at: time.Date(2026, 3, 1, 12, 0, 0, 0, time.UTC)},
		UUIDs:                  env.uuids,
	})
	if err != nil {
		env.t.Fatalf("New: %v", err)
	}
	env.g = g
}

// view borrows the group's view from the root directly. An explicit empty
// group ID keeps the empty graph key: View distinguishes nil (the unset
// group, default_db) from a pointer to "" verbatim, and the asymmetry
// scenarios depend on that difference.
func (env *hardeningEnv) view(groupID string) *driver.GraphView {
	env.t.Helper()
	return env.root.View(&groupID)
}

// raw runs one parameterless statement on a graph key through the root's
// raw dispatch, after the view's readiness gate.
func (env *hardeningEnv) raw(groupID, query string) []map[string]any {
	env.t.Helper()
	view := env.view(groupID)
	if err := view.EnsureReady(env.t.Context()); err != nil {
		env.t.Fatalf("readiness: %v", err)
	}
	rows, err := env.root.Execute(env.t.Context(), view.GraphKey(), query, nil)
	if err != nil {
		env.t.Fatalf("raw query on %q failed: %v\n%s", view.GraphKey(), err, query)
	}
	return rows
}

// rawErr runs one statement expecting failure and returns the error.
func (env *hardeningEnv) rawErr(groupID, query string) error {
	env.t.Helper()
	view := env.view(groupID)
	if err := view.EnsureReady(env.t.Context()); err != nil {
		return err
	}
	_, err := env.root.Execute(env.t.Context(), view.GraphKey(), query, nil)
	return err
}

// add runs the scripted add-episode request against the real server.
func (env *hardeningEnv) add(groupID string) (*AddEpisodeResult, error) {
	env.t.Helper()
	reference := time.Date(2026, 2, 1, 8, 30, 0, 123456000, time.UTC)
	req := AddEpisodeRequest{
		Name:              "episode-1",
		Content:           "Lin: I parked my bicycle at Vondelpark last Tuesday.",
		Source:            models.SourceMessage,
		SourceDescription: "fixture conversation",
		ReferenceTime:     &reference,
	}
	if groupID != "" {
		req.GroupID = &groupID
	}
	return env.g.AddEpisode(env.t.Context(), req)
}

// seedEntity writes one entity node with a deterministic name embedding.
func (env *hardeningEnv) seedEntity(groupID, uuid, name string, embedding []float32, attrs models.Attributes) models.EntityNode {
	env.t.Helper()
	node := models.EntityNode{
		UUID:          uuid,
		GroupID:       groupID,
		Name:          name,
		Summary:       fmt.Sprintf("summary of %s", name),
		NameEmbedding: embedding,
		Attributes:    attrs,
		CreatedAt:     time.Date(2026, 1, 10, 9, 0, 0, 0, time.UTC),
	}
	if node.NameEmbedding == nil {
		node.NameEmbedding = vectorFor(name)
	}
	if err := env.view(groupID).EntityNodes().SaveBatch(env.t.Context(), []models.EntityNode{node}); err != nil {
		env.t.Fatalf("seed entity %s: %v", uuid, err)
	}
	return node
}

// seedEdge writes one RELATES_TO fact between two endpoint entities.
func seedEdge(groupID, uuid, source, target, fact string, embedding []float32, episodes []string, validAt *time.Time) models.EntityEdge {
	return models.EntityEdge{
		UUID:           uuid,
		GroupID:        groupID,
		SourceNodeUUID: source,
		TargetNodeUUID: target,
		Name:           fact,
		Fact:           fact,
		FactEmbedding:  embedding,
		Episodes:       episodes,
		ValidAt:        validAt,
		CreatedAt:      time.Date(2026, 1, 15, 10, 0, 0, 0, time.UTC),
	}
}

func (env *hardeningEnv) seedEdges(groupID string, edges ...models.EntityEdge) {
	env.t.Helper()
	if err := env.view(groupID).Edges().SaveEntityEdgeBatch(env.t.Context(), edges); err != nil {
		env.t.Fatalf("seed edges: %v", err)
	}
}

// seedEpisode writes one episodic node.
func (env *hardeningEnv) seedEpisode(groupID, uuid, name, content string, validAt time.Time) models.EpisodicNode {
	env.t.Helper()
	episode := models.EpisodicNode{
		UUID:      uuid,
		GroupID:   groupID,
		Name:      name,
		Content:   content,
		Source:    models.SourceMessage,
		ValidAt:   validAt,
		CreatedAt: validAt.Add(time.Minute),
	}
	if err := env.view(groupID).Episodes().SaveBatch(env.t.Context(), []models.EpisodicNode{episode}); err != nil {
		env.t.Fatalf("seed episode %s: %v", uuid, err)
	}
	return episode
}

// at parses an ISO timestamp or fails the test.
func atTime(t *testing.T, iso string) time.Time {
	t.Helper()
	parsed, err := utils.ParseFlexible(iso)
	if err != nil {
		t.Fatalf("parse %s: %v", iso, err)
	}
	return parsed
}

// strPtr returns a pointer to the given string.
func strPtr(s string) *string { return &s }

// timePtr returns a pointer to the given time.
func timePtr(t time.Time) *time.Time { return &t }

// The pinned scope rules on the real server: reference_time rides every
// pipeline edge write, attribute merging is additive, community-edge
// targets match through the two-query fallback, and HNSW serves eligible
// unfiltered similarity while restrictive filters take the exact path.
func TestIntegration_HardeningDEV1Through4Scope(t *testing.T) {
	group := uniqueGroup(t)
	env := newHardeningEnv(t, group)

	t.Run("dev1_reference_time_on_pipeline_edge_writes", func(t *testing.T) {
		if _, err := env.add(group); err != nil {
			t.Fatalf("AddEpisode: %v", err)
		}
		rows := env.raw(group, `
MATCH ()-[e:RELATES_TO]->()
RETURN e.uuid AS uuid, e.reference_time AS reference_time`)
		if len(rows) == 0 {
			t.Fatal("the scripted add must persist RELATES_TO edges")
		}
		for i, row := range rows {
			iso, ok := row["reference_time"].(string)
			if !ok || iso == "" {
				t.Fatalf("edge %d (uuid %v) carries no persisted reference_time; row=%v", i, row["uuid"], row)
			}
			if _, err := utils.ParseFlexible(iso); err != nil {
				t.Fatalf("edge %d reference_time %q is not an ISO timestamp: %v", i, iso, err)
			}
		}
		// The typed read decodes the same property back.
		uuids := make([]string, 0, len(rows))
		for _, row := range rows {
			uuids = append(uuids, row["uuid"].(string))
		}
		edges, err := env.view(group).Edges().GetEntityEdgeByUUIDs(env.t.Context(), uuids)
		if err != nil {
			t.Fatalf("GetEntityEdgeByUUIDs: %v", err)
		}
		for _, edge := range edges {
			if edge.ReferenceTime == nil {
				t.Fatalf("edge %s read back without reference_time", edge.UUID)
			}
		}
	})

	t.Run("dev2_additive_merge_on_writes", func(t *testing.T) {
		node := env.seedEntity(group, "dev2node", "Dev Two Node", vectorFor("Dev Two Node"), models.Attributes{
			"keep":  "stored",
			"tags":  []string{"one"},
			"gone":  "temporary",
			"count": int64(1),
		})
		// Scalar overlay, array union, explicit-nil removal, absent-key add.
		node.Attributes = models.Attributes{
			"keep":   "incoming",
			"tags":   []string{"two"},
			"gone":   nil,
			"fresh":  true,
			"count":  int64(1),
			"broken": "value",
		}
		if err := env.view(group).EntityNodes().SaveBatch(env.t.Context(), []models.EntityNode{node}); err != nil {
			t.Fatalf("re-save: %v", err)
		}
		back, err := env.view(group).EntityNodes().GetByUUIDs(env.t.Context(), []string{node.UUID})
		if err != nil || len(back) != 1 {
			t.Fatalf("read back: %v (%d)", err, len(back))
		}
		attrs := back[0].Attributes
		if got, _ := attrs["keep"].(string); got != "incoming" {
			t.Fatalf("repeated scalar must overlay, got %v", attrs["keep"])
		}
		tags, _ := attrs["tags"].([]any)
		if len(tags) != 2 {
			t.Fatalf("scalar arrays must union by element, got %v", attrs["tags"])
		}
		if _, present := attrs["gone"]; present {
			t.Fatalf("explicit nil must remove the property, still present: %v", attrs)
		}
		if got, _ := attrs["fresh"].(bool); !got {
			t.Fatalf("absent key must be added, got %v", attrs["fresh"])
		}
	})

	t.Run("dev3_community_edge_target_match", func(t *testing.T) {
		env.seedEntity(group, "dev3a", "Dev Three A", nil, nil)
		community := models.CommunityNode{
			UUID:          "dev3community",
			GroupID:       group,
			Name:          "dev three cluster",
			Summary:       "cluster summary",
			NameEmbedding: vectorFor("dev three cluster"),
			CreatedAt:     time.Date(2026, 1, 5, 8, 0, 0, 0, time.UTC),
		}
		if err := env.view(group).Communities().SaveBatch(env.t.Context(), []models.CommunityNode{community}); err != nil {
			t.Fatalf("seed community: %v", err)
		}
		episode := env.seedEpisode(group, "dev3episode", "dev three episode", "not an entity", atTime(t, "2026-01-05T08:00:00Z"))

		// The pinned target-match semantics resolve ENDPOINTS, not
		// membership: the primary query pins the Community label on the
		// source side and the Entity label on the target side, and the
		// fallback drops the target label because the server lacks
		// label-union syntax.
		communities := rootCommunityQueries{rootQueries{root: env.root}}
		view := env.view(group)
		matched, err := communities.communityEndpointsLabeled(env.t.Context(), view, community.UUID, "dev3a")
		if err != nil {
			t.Fatalf("labeled endpoint match: %v", err)
		}
		if !matched {
			t.Fatal("an existing Community and Entity pair must match through the labeled query")
		}
		// A non-Entity target (an episode) fails the labeled query's Entity
		// constraint...
		matched, err = communities.communityEndpointsLabeled(env.t.Context(), view, community.UUID, episode.UUID)
		if err != nil {
			t.Fatalf("labeled endpoint match (episode): %v", err)
		}
		if matched {
			t.Fatal("the labeled query must reject a target outside the Entity label")
		}
		// ...and the fallback resolves it by uuid alone.
		matched, err = communities.communityEndpointsUnlabeled(env.t.Context(), view, community.UUID, episode.UUID)
		if err != nil {
			t.Fatalf("unlabeled endpoint fallback: %v", err)
		}
		if !matched {
			t.Fatal("the fallback must resolve any existing target node by uuid")
		}
		// Neither query resolves a uuid that does not exist at all.
		matched, err = communities.communityEndpointsUnlabeled(env.t.Context(), view, community.UUID, "dev3nosuchnode")
		if err != nil {
			t.Fatalf("unlabeled endpoint fallback (missing): %v", err)
		}
		if matched {
			t.Fatal("a nonexistent target uuid must not resolve")
		}
	})

	t.Run("dev4_hnsw_eligible_and_restrictive_exact", func(t *testing.T) {
		query := "devfour needle"
		queryVector := vectorFor(query)
		env.seedEntity(group, "dev4a", "Dev Four A", queryVector, nil)
		env.seedEntity(group, "dev4b", "Dev Four B", vectorFor("unrelated offset vector"), nil)
		old := atTime(t, "2025-01-01T00:00:00Z")
		env.seedEdges(group,
			seedEdge(group, "dev4recent", "dev4a", "dev4b", "recent devfour needle fact", queryVector, nil, timePtr(atTime(t, "2026-02-01T00:00:00Z"))),
			seedEdge(group, "dev4old", "dev4a", "dev4b", "ancient devfour needle fact", queryVector, nil, timePtr(old)),
		)

		// Eligible unfiltered similarity rides the approximate index (the
		// route proof lives in the ANN gate); the result set must contain
		// both near-identical vectors.
		results, err := env.g.Search(env.t.Context(), search.SearchInput{
			Query:    query,
			GroupIDs: []string{group},
			Recipe:   &search.EdgeHybridRRF,
		})
		if err != nil {
			t.Fatalf("unfiltered search: %v", err)
		}
		var uuids []string
		for _, edge := range results.Edges {
			uuids = append(uuids, edge.UUID)
		}
		if !slices.Contains(uuids, "dev4recent") {
			t.Fatalf("eligible unfiltered search missed the near-identical edge, got %v", uuids)
		}

		// A restrictive date filter forces the exact brute-force path and
		// narrows the result set to the matching window.
		results, err = env.g.Search(env.t.Context(), search.SearchInput{
			Query:    query,
			GroupIDs: []string{group},
			Recipe:   &search.EdgeHybridRRF,
			EdgeFilter: &search.EdgeSearchFilter{
				ValidAt: [][]search.DateFilter{{{Op: search.DateGte, Date: timePtr(atTime(t, "2026-01-01T00:00:00Z"))}}},
			},
		})
		if err != nil {
			t.Fatalf("filtered search: %v", err)
		}
		uuids = nil
		for _, edge := range results.Edges {
			uuids = append(uuids, edge.UUID)
		}
		if slices.Contains(uuids, "dev4old") {
			t.Fatalf("the exact filtered path must exclude the out-of-window edge, got %v", uuids)
		}
	})
}

// Dimension and metric checks: the driver rejects non-cosine metrics at
// construction, wrong-dimension vectors fail the batch prevalidation
// before any write, a wrong-dimension query vector is rejected by the
// server's vector index, and an existing index built at another dimension
// makes initialization fail with the readiness kind.
func TestIntegration_VectorDimensionMetricChecks(t *testing.T) {
	group := uniqueGroup(t)
	env := newHardeningEnv(t, group)

	if _, err := driver.New(driver.Config{Addr: env.addr, VectorDimension: 4, Metric: "euclid", ConnectTimeout: time.Second, ReadTimeout: time.Second, WriteTimeout: time.Second, QueryTimeout: time.Second}); err == nil {
		t.Fatal("a non-cosine metric must fail construction")
	}

	t.Run("wrong_dimension_stored_vector_zero_writes", func(t *testing.T) {
		node := models.EntityNode{
			UUID: "dimnode", GroupID: group, Name: "Dim Node",
			NameEmbedding: []float32{1, 0, 0},
			CreatedAt:     time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC),
		}
		err := env.view(group).EntityNodes().SaveBatch(env.t.Context(), []models.EntityNode{node})
		if err == nil {
			t.Fatal("a 3-float vector against a 4-dimension index must fail")
		}
		gErr, ok := errors.AsType[*grapherr.Error](err)
		if !ok || gErr.Kind != grapherr.KindValidation {
			t.Fatalf("error = %+v, want the Validation kind", err)
		}
		rows := env.raw(group, "MATCH (n:Entity {uuid: 'dimnode'}) RETURN n.uuid AS uuid")
		if len(rows) != 0 {
			t.Fatal("a rejected batch must leave zero nodes behind")
		}
	})

	t.Run("wrong_dimension_query_vector_rejected_by_index", func(t *testing.T) {
		err := env.rawErr(group, `
CALL db.idx.vector.queryNodes('Entity', 'name_embedding', 3, vecf32([1.0, 0.0, 0.0]))
YIELD node AS n
RETURN n.uuid AS uuid`)
		if err == nil {
			t.Fatal("a 3-float query against the 4-dimension index must fail")
		}
		// The pinned server error names the dimension mismatch
		// (capability-gate evidence, index-introspection observation).
		if !strings.Contains(strings.ToLower(err.Error()), "dimension") {
			t.Fatalf("server dimension mismatch error = %v", err)
		}
	})

	t.Run("existing_index_wrong_dimension_fails_initialization", func(t *testing.T) {
		other := fmt.Sprintf("%sdim6", group)
		deviant, err := driver.New(driver.Config{
			Addr: env.addr, VectorDimension: 6, Metric: "cosine",
			ConnectTimeout: 5 * time.Second, ReadTimeout: 5 * time.Second, WriteTimeout: 5 * time.Second, QueryTimeout: 10 * time.Second,
		})
		if err != nil {
			t.Fatalf("deviant root: %v", err)
		}
		defer func() { _ = deviant.Close() }()
		view := deviant.View(&other)
		episode := models.EpisodicNode{
			UUID: "dim6ep", GroupID: other, Name: "dim6", Content: "dimension six probe",
			Source: models.SourceMessage, ValidAt: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC),
			CreatedAt: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC),
		}
		if err := view.Episodes().SaveBatch(env.t.Context(), []models.EpisodicNode{episode}); err != nil {
			t.Fatalf("deviant first use: %v", err)
		}
		_ = deviant.Close()

		// The pinned root now finds a 6-dimension vector index on the key
		// and refuses to initialize against it.
		err = env.view(other).EnsureReady(env.t.Context())
		if err == nil {
			t.Fatal("initialization against a wrong-dimension index must fail")
		}
		gErr, ok := errors.AsType[*grapherr.Error](err)
		if !ok || gErr.Kind != grapherr.KindReadiness {
			t.Fatalf("error = %+v, want the Readiness kind", err)
		}
	})
}

// The public edge search through the root API: the exact route under a
// restrictive filter returns the same survivors as an independently
// computed brute-force baseline, and the eligible unfiltered call finds
// the near-identical vectors through the approximate index.
func TestIntegration_ExactFilterAndEligibleANN(t *testing.T) {
	group := uniqueGroup(t)
	env := newHardeningEnv(t, group)

	query := "exact filter needle"
	queryVector := vectorFor(query)
	env.seedEntity(group, "annA", "Ann A", queryVector, nil)
	env.seedEntity(group, "annB", "Ann B", vectorFor("orthogonal direction"), nil)
	env.seedEdges(group,
		seedEdge(group, "annin", "annA", "annB", "inside the exact filter needle window", queryVector, nil, timePtr(atTime(t, "2026-02-10T00:00:00Z"))),
		// The out-of-window edge carries a DIFFERENT vector: two identical
		// candidates would both sit exactly on the MMR minimum boundary
		// (each one's twin similarity is 1), and float noise would decide.
		seedEdge(group, "annout", "annA", "annB", "outside the exact filter needle window", vectorFor("an unrelated older fact"), nil, timePtr(atTime(t, "2024-02-10T00:00:00Z"))),
	)

	cosine := func(a, b []float32) float64 {
		x := make([]float64, len(a))
		y := make([]float64, len(b))
		for i := range a {
			x[i] = float64(a[i])
			y[i] = float64(b[i])
		}
		value, err := utils.CosineSimilarity(x, y)
		if err != nil {
			t.Fatalf("cosine baseline: %v", err)
		}
		return value
	}
	baseline := (1 + cosine(queryVector, queryVector)) / 2
	if math.Abs(baseline-1) > 1e-9 {
		t.Fatalf("identical vectors must rescale to 1, got %v", baseline)
	}

	results, err := env.g.Search(env.t.Context(), search.SearchInput{
		Query:    query,
		GroupIDs: []string{group},
		Recipe:   &search.EdgeHybridMMR,
		EdgeFilter: &search.EdgeSearchFilter{
			ValidAt: [][]search.DateFilter{{{Op: search.DateGte, Date: timePtr(atTime(t, "2026-01-01T00:00:00Z"))}}},
		},
	})
	if err != nil {
		t.Fatalf("filtered search: %v", err)
	}
	if len(results.Edges) != 1 || results.Edges[0].UUID != "annin" {
		t.Fatalf("exact route survivors = %+v, want only the in-window edge", results.Edges)
	}

	// Eligible unfiltered similarity rides the approximate index through
	// the MMR recipe, which also loads the stored fact vectors through the
	// production embedding reader. The MMR minimum is zero, and a
	// duplicate-vector pair scores exactly on that boundary (similarity to
	// the query equals similarity to the twin), so only the
	// robustly-positive survivor is asserted; float noise decides the twin.
	results, err = env.g.Search(env.t.Context(), search.SearchInput{
		Query:    query,
		GroupIDs: []string{group},
		Recipe:   &search.EdgeHybridMMR,
	})
	if err != nil {
		t.Fatalf("unfiltered search: %v", err)
	}
	var uuids []string
	for _, edge := range results.Edges {
		uuids = append(uuids, edge.UUID)
	}
	if !slices.Contains(uuids, "annin") {
		t.Fatalf("eligible unfiltered search must find the near-identical edge, got %v", uuids)
	}
}

// The empty graph key asymmetry, asserted end to end: data ingested under
// the explicit "" key round-trips through direct access, while a search
// configured on the default graph cannot reach it - with an empty group
// list and with the singleton [""] alike, both of which mean "no group
// supplied" and run on the default graph.
func TestIntegration_EmptyGraphKeyAsymmetry(t *testing.T) {
	// The orchestrator is configured with the unset group, so its view is
	// the default graph.
	env := newHardeningEnv(t, "")

	env.seedEntity("", "emptykeynode", "Emptykey Reachable Node", nil, nil)
	back, err := env.view("").EntityNodes().GetByUUIDs(env.t.Context(), []string{"emptykeynode"})
	if err != nil || len(back) != 1 {
		t.Fatalf("direct read through the empty graph key: %v (%d)", err, len(back))
	}

	for _, groupIDs := range [][]string{nil, {""}} {
		results, err := env.g.Search(env.t.Context(), search.SearchInput{
			Query:    "Emptykey Reachable Node",
			GroupIDs: groupIDs,
			Recipe:   &search.NodeHybridRRF,
		})
		if err != nil {
			t.Fatalf("search with group IDs %v: %v", groupIDs, err)
		}
		if len(results.Nodes) != 0 {
			t.Fatalf("data under the empty graph key must be unreachable from search (group IDs %v), got %+v", groupIDs, results.Nodes)
		}
	}

	// The control: the same query finds an entity that lives in the
	// default graph, so the misses above are the asymmetry, not a broken
	// search.
	env.seedEntity("_", "defaultnode", "Emptykey Reachable Node", vectorFor("Emptykey Reachable Node"), nil)
	results, err := env.g.Search(env.t.Context(), search.SearchInput{
		Query:  "Emptykey Reachable Node",
		Recipe: &search.NodeHybridRRF,
	})
	if err != nil {
		t.Fatalf("control search: %v", err)
	}
	if len(results.Nodes) != 1 || results.Nodes[0].UUID != "defaultnode" {
		t.Fatalf("control search must find the default-graph entity, got %+v", results.Nodes)
	}
}

// Group routing on the real server: the unset and underscore groups
// share the default_db graph key with the "_" group property, while a
// named group is its own isolated key.
func TestIntegration_DefaultGraphRouting(t *testing.T) {
	env := newHardeningEnv(t, "")

	unsetView := env.root.View(nil)
	underscoreView := env.root.View(strPtr("_"))
	if unsetView.GraphKey() != "default_db" || underscoreView.GraphKey() != "default_db" {
		t.Fatalf("keys = %q / %q, want default_db for both", unsetView.GraphKey(), underscoreView.GraphKey())
	}

	env.seedEpisode("_", "routee1", "unset episode", "unset group content", atTime(t, "2026-02-01T09:00:00Z"))
	if err := underscoreView.Episodes().SaveBatch(env.t.Context(), []models.EpisodicNode{{
		UUID: "routee2", GroupID: "_", Name: "underscore episode", Content: "underscore group content",
		Source:  models.SourceMessage,
		ValidAt: atTime(t, "2026-02-02T09:00:00Z"), CreatedAt: atTime(t, "2026-02-02T09:01:00Z"),
	}}); err != nil {
		t.Fatalf("underscore write: %v", err)
	}

	// Both writes are visible through either view, and the group property
	// reads "_" for both.
	throughUnset, err := unsetView.Episodes().GetByUUIDs(env.t.Context(), []string{"routee1", "routee2"})
	if err != nil || len(throughUnset) != 2 {
		t.Fatalf("reads through the unset view: %v (%d)", err, len(throughUnset))
	}
	throughUnderscore, err := underscoreView.Episodes().GetByGroupIDs(env.t.Context(), []string{"_"}, -1)
	if err != nil || len(throughUnderscore) != 2 {
		t.Fatalf("reads through the underscore view: %v (%d)", err, len(throughUnderscore))
	}
	for _, episode := range throughUnset {
		if episode.GroupID != "_" {
			t.Fatalf("episode %s group property = %q, want the underscore sentinel", episode.UUID, episode.GroupID)
		}
	}

	// A named group is its own key: its data is invisible from the
	// default graph.
	named := fmt.Sprintf("%snamed", uniqueGroup(t))
	env.seedEpisode(named, "routee3", "named episode", "named group content", atTime(t, "2026-02-03T09:00:00Z"))
	fromDefault, err := unsetView.Episodes().GetByUUIDs(env.t.Context(), []string{"routee3"})
	if err != nil {
		t.Fatalf("cross-graph read: %v", err)
	}
	if len(fromDefault) != 0 {
		t.Fatalf("the named group's data leaked into the default graph: %+v", fromDefault)
	}
}

// DeleteGroup against the real server: deleting a missing graph
// succeeds, deleting a live graph returns the key to uninitialized and
// removes the server-side key, and the next first use re-initializes.
func TestIntegration_DeleteGroupReinitializeReal(t *testing.T) {
	group := uniqueGroup(t)
	env := newHardeningEnv(t, group)

	// A group that was never touched: idempotent success.
	if err := env.root.DeleteGroup(env.t.Context(), group); err != nil {
		t.Fatalf("DeleteGroup on a missing graph: %v", err)
	}

	env.seedEpisode(group, "delgroupEp", "delete me", "content before deletion", atTime(t, "2026-02-01T09:00:00Z"))
	if snapshot := env.root.Readiness(group); snapshot.State != driver.StateReady {
		t.Fatalf("readiness after first use = %s, want ready", snapshot.State)
	}
	if err := env.root.DeleteGroup(env.t.Context(), group); err != nil {
		t.Fatalf("DeleteGroup: %v", err)
	}
	if snapshot := env.root.Readiness(group); snapshot.State != driver.StateUninitialized {
		t.Fatalf("readiness after delete = %s, want uninitialized", snapshot.State)
	}
	graphs, err := env.client.ListGraphs()
	if err != nil {
		t.Fatalf("GRAPH.LIST: %v", err)
	}
	if slices.Contains(graphs, group) {
		t.Fatalf("the deleted graph key %q must be gone, server holds %v", group, graphs)
	}

	// The next first use re-runs initialization and starts from a fresh
	// graph: the old episode is gone, a new write succeeds.
	back, err := env.view(group).Episodes().GetByUUIDs(env.t.Context(), []string{"delgroupep"})
	if err != nil {
		t.Fatalf("read after re-init: %v", err)
	}
	if len(back) != 0 {
		t.Fatalf("the deleted graph must come back empty, found %+v", back)
	}
	env.seedEpisode(group, "delgroupEp2", "fresh start", "content after deletion", atTime(t, "2026-02-02T09:00:00Z"))
	if snapshot := env.root.Readiness(group); snapshot.State != driver.StateReady {
		t.Fatalf("readiness after re-init = %s, want ready", snapshot.State)
	}
}

// Failed initialization is sticky against a real server state: a
// wrong-dimension index left on the key fails the first use, keeps
// failing with the recorded error, and recovers once the conflicting
// graph is dropped. Ordinary query errors never reset a ready key.
func TestIntegration_StickyInitFromRealServerError(t *testing.T) {
	group := fmt.Sprintf("%ssticky", uniqueGroup(t))
	env := newHardeningEnv(t, group)

	deviant, err := driver.New(driver.Config{
		Addr: env.addr, VectorDimension: 6, Metric: "cosine",
		ConnectTimeout: 5 * time.Second, ReadTimeout: 5 * time.Second, WriteTimeout: 5 * time.Second, QueryTimeout: 10 * time.Second,
	})
	if err != nil {
		t.Fatalf("deviant root: %v", err)
	}
	if err := deviant.View(&group).Episodes().SaveBatch(env.t.Context(), []models.EpisodicNode{{
		UUID: "stickyseed", GroupID: group, Name: "sticky seed", Content: "six-dimension probe",
		Source:  models.SourceMessage,
		ValidAt: atTime(t, "2026-01-01T00:00:00Z"), CreatedAt: atTime(t, "2026-01-01T00:00:00Z"),
	}}); err != nil {
		t.Fatalf("deviant first use: %v", err)
	}
	_ = deviant.Close()

	first := env.view(group).EnsureReady(env.t.Context())
	if first == nil {
		t.Fatal("initialization against the wrong-dimension index must fail")
	}
	gErr, ok := errors.AsType[*grapherr.Error](first)
	if !ok || gErr.Kind != grapherr.KindReadiness {
		t.Fatalf("first failure = %+v, want the Readiness kind", first)
	}
	// Sticky: a second operation returns the recorded failure, and the
	// readiness snapshot keeps the failed state.
	second := env.view(group).EnsureReady(env.t.Context())
	if second == nil || second.Error() != first.Error() {
		t.Fatalf("sticky failure changed: first=%v second=%v", first, second)
	}
	if snapshot := env.root.Readiness(group); snapshot.State != driver.StateFailed {
		t.Fatalf("readiness = %s, want failed", snapshot.State)
	}

	// Ordinary query errors never reset readiness. On a healthy key: run
	// a failing statement, then assert the key stays ready.
	healthy := fmt.Sprintf("%shealthy", uniqueGroup(t))
	env.seedEpisode(healthy, "stickyhealthy", "healthy", "content", atTime(t, "2026-02-01T09:00:00Z"))
	if err := env.rawErr(healthy, "THIS IS NOT CYPHER"); err == nil {
		t.Fatal("the malformed statement must fail")
	}
	if snapshot := env.root.Readiness(healthy); snapshot.State != driver.StateReady {
		t.Fatalf("a query error reset readiness to %s", snapshot.State)
	}

	// Explicit recovery: dropping the conflicting graph returns the key to
	// uninitialized and the next first use initializes cleanly.
	if err := env.root.DeleteGroup(env.t.Context(), group); err != nil {
		t.Fatalf("DeleteGroup: %v", err)
	}
	if err := env.view(group).EnsureReady(env.t.Context()); err != nil {
		t.Fatalf("re-initialization after recovery: %v", err)
	}
}

// The public search through the root API over the production dependency
// wiring: every scope answers - edges, nodes, episodes and communities
// (the community candidates flow through the production searcher), and
// the blank-query short-circuit answers empty with no embedding request.
func TestIntegration_PublicSearchThroughRootAPI(t *testing.T) {
	group := uniqueGroup(t)
	env := newHardeningEnv(t, group)

	query := "pubsearch needle"
	queryVector := vectorFor(query)
	env.seedEntity(group, "pubnode", "Pubsearch Node Holder", queryVector, nil)
	// The second endpoint neither matches the query tokens nor its vector,
	// so the node scope's only candidate is the query-vector entity.
	env.seedEntity(group, "pubnode2", "Second Holder", vectorFor("unrelated second holder"), nil)
	env.seedEdges(group, seedEdge(group, "pubedge", "pubnode", "pubnode2", "pubsearch needle fact between holders", queryVector, nil, nil))
	env.seedEpisode(group, "pubepisode", "pubsearch episode", "the pubsearch needle episode content", atTime(t, "2026-02-01T09:00:00Z"))
	if err := env.view(group).Communities().SaveBatch(env.t.Context(), []models.CommunityNode{{
		UUID: "pubcommunity", GroupID: group, Name: "pubsearch needle cluster",
		Summary: "cluster of pubsearch", NameEmbedding: queryVector,
		CreatedAt: atTime(t, "2026-01-20T09:00:00Z"),
	}}); err != nil {
		t.Fatalf("seed community: %v", err)
	}

	results, err := env.g.Search(env.t.Context(), search.SearchInput{
		Query:    query,
		GroupIDs: []string{group},
		Combined: &search.CombinedHybridRRF,
	})
	if err != nil {
		t.Fatalf("combined search: %v", err)
	}
	if len(results.Edges) != 1 || results.Edges[0].UUID != "pubedge" {
		t.Fatalf("edges = %+v, want the seeded fact", results.Edges)
	}
	// The node scope answers with the query-vector entity on top; a second
	// dissimilar entity may trail it, because the toy 4-dimension space
	// keeps random vectors well above the similarity minimum.
	if len(results.Nodes) < 1 || results.Nodes[0].UUID != "pubnode" {
		t.Fatalf("nodes = %+v, want the query-vector entity on top", results.Nodes)
	}
	if len(results.Episodes) != 1 || results.Episodes[0].UUID != "pubepisode" {
		t.Fatalf("episodes = %+v, want the seeded episode", results.Episodes)
	}
	if len(results.Communities) != 1 || results.Communities[0].UUID != "pubcommunity" {
		t.Fatalf("communities = %+v, want the seeded community through the production searcher", results.Communities)
	}
	if len(results.EdgeScores) != len(results.Edges) ||
		len(results.NodeScores) != len(results.Nodes) ||
		len(results.EpisodeScores) != len(results.Episodes) ||
		len(results.CommunityScores) != len(results.Communities) {
		t.Fatalf("score lists misaligned: %+v", results)
	}

	// The community-only recipe exercises the candidate pair through the
	// production searcher on its own.
	communityOnly, err := env.g.Search(env.t.Context(), search.SearchInput{
		Query:    query,
		GroupIDs: []string{group},
		Recipe:   &search.CommunityHybridRRF,
	})
	if err != nil {
		t.Fatalf("community search: %v", err)
	}
	if len(communityOnly.Communities) != 1 || communityOnly.Communities[0].UUID != "pubcommunity" {
		t.Fatalf("community results = %+v", communityOnly.Communities)
	}

	// Blank and whitespace-only queries answer empty BEFORE any embedding
	// request or searcher binding.
	counting := &countingEmbedder{inner: env.emb}
	env.emb = counting
	env.rebuild(group)
	blank, err := env.g.Search(env.t.Context(), search.SearchInput{
		Query:    "   \t ",
		GroupIDs: []string{group},
		Recipe:   &search.NodeHybridRRF,
	})
	if err != nil {
		t.Fatalf("blank search: %v", err)
	}
	if len(blank.Nodes) != 0 || len(blank.Edges) != 0 {
		t.Fatalf("blank query must answer empty, got %+v", blank)
	}
	if counting.calls != 0 {
		t.Fatalf("blank query made %d embedding requests, want none", counting.calls)
	}
}

// countingEmbedder counts embedding requests around an inner embedder.
type countingEmbedder struct {
	inner embedder.Embedder
	calls int
}

func (c *countingEmbedder) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	c.calls++
	return c.inner.EmbedBatch(ctx, texts)
}

// Missing get-by-UUID lookups are actionable Query-kind errors, while the
// tolerant list variants answer empty: the empty-result split per read
// variant, on the real server.
func TestIntegration_MissingGetByUUIDAndEmptyTolerance(t *testing.T) {
	group := uniqueGroup(t)
	env := newHardeningEnv(t, group)
	env.seedEntity(group, "presentnode", "Present Node", nil, nil)

	_, err := env.view(group).EntityNodes().GetByUUID(env.t.Context(), "nosuchnode0000")
	if err == nil {
		t.Fatal("a missing get-by-UUID must be an error")
	}
	gErr, ok := errors.AsType[*grapherr.Error](err)
	if !ok || gErr.Kind != grapherr.KindQuery {
		t.Fatalf("missing get-by-UUID error = %+v, want the Query kind", err)
	}
	if !strings.Contains(err.Error(), "nosuchnode0000") {
		t.Fatalf("the missing-record error must name the identifier: %v", err)
	}

	nodes, err := env.view(group).EntityNodes().GetByUUIDs(env.t.Context(), []string{"nosuchnode0000"})
	if err != nil || len(nodes) != 0 {
		t.Fatalf("the plural node lookup tolerates empty results: %v (%d)", err, len(nodes))
	}

	// The edge group-lookup variant raises on empty; the node variant
	// tolerates it.
	if _, err := env.view(group).Edges().GetByGroupIDs(env.t.Context(), []string{group}, -1); err == nil {
		t.Fatal("the edge-by-group lookup treats an empty result as an error")
	}
	if nodes, err := env.view(group).EntityNodes().GetByGroupIDs(env.t.Context(), []string{group}, -1); err != nil || len(nodes) != 1 {
		t.Fatalf("the node-by-group lookup tolerates empty and finds the seed: %v (%d)", err, len(nodes))
	}
}

// RemoveEpisode against the real server leaves the pinned holes: the saga
// chain and watermarks keep referencing the removed episode, communities
// are untouched, while the attribution repair (shared edges drop the
// attribution, orphan edges and only-this-episode nodes die) runs.
func TestIntegration_RemoveEpisodeHolesRealServer(t *testing.T) {
	group := uniqueGroup(t)
	env := newHardeningEnv(t, group)

	ep1 := atTime(t, "2026-02-01T09:00:00Z")
	ep2 := atTime(t, "2026-02-05T09:00:00Z")
	ep3 := atTime(t, "2026-02-10T09:00:00Z")
	env.seedEpisode(group, "remep1", "first episode", "first episode content mentioning things", ep1)
	env.seedEpisode(group, "remep2", "second episode", "second episode content", ep2)
	env.seedEpisode(group, "remep3", "third episode", "third episode content", ep3)
	env.seedEntity(group, "remA", "Shared Holder", nil, nil)
	env.seedEntity(group, "remB", "Solo Holder", nil, nil)
	env.seedEntity(group, "remC", "Second Shared Holder", nil, nil)
	// remA survives on the second episode's mention, remB is mentioned only
	// by the removed episode and dies with it, remC survives on the second
	// and third episodes. The shared edge's endpoints must both survive:
	// the only-this-episode node's detach delete would take the shared edge
	// with it, exactly as upstream's node delete does.
	mentions := []models.MentionsEdge{
		{UUID: "remm1", GroupID: group, SourceNodeUUID: "remep1", TargetNodeUUID: "remA", CreatedAt: ep1},
		{UUID: "remm2", GroupID: group, SourceNodeUUID: "remep2", TargetNodeUUID: "remA", CreatedAt: ep2},
		{UUID: "remm3", GroupID: group, SourceNodeUUID: "remep1", TargetNodeUUID: "remB", CreatedAt: ep1},
		{UUID: "remm4", GroupID: group, SourceNodeUUID: "remep2", TargetNodeUUID: "remC", CreatedAt: ep2},
		{UUID: "remm5", GroupID: group, SourceNodeUUID: "remep3", TargetNodeUUID: "remC", CreatedAt: ep3},
	}
	if err := env.view(group).Edges().SaveMentionsBatch(env.t.Context(), mentions); err != nil {
		t.Fatalf("seed mentions: %v", err)
	}
	env.seedEdges(group,
		seedEdge(group, "remshared", "remA", "remC", "fact attributed by both episodes", vectorFor("fact attributed by both episodes"), []string{"remep1", "remep2"}, nil),
		seedEdge(group, "remsolo", "remA", "remB", "fact attributed only by the first episode", vectorFor("fact attributed only by the first episode"), []string{"remep1"}, nil),
	)
	saga := models.SagaNode{
		UUID: "remsaga", GroupID: group, Name: "removal saga",
		FirstEpisodeUUID: "remep1", LastEpisodeUUID: "remep2",
		CreatedAt: ep1,
	}
	if err := env.view(group).Sagas().Save(env.t.Context(), saga); err != nil {
		t.Fatalf("seed saga: %v", err)
	}
	if err := env.view(group).Edges().SaveHasEpisodeBatch(env.t.Context(), []models.HasEpisodeEdge{
		{UUID: "remhas1", GroupID: group, SourceNodeUUID: "remsaga", TargetNodeUUID: "remep1", CreatedAt: ep1},
		{UUID: "remhas2", GroupID: group, SourceNodeUUID: "remsaga", TargetNodeUUID: "remep2", CreatedAt: ep2},
	}); err != nil {
		t.Fatalf("seed has-episode: %v", err)
	}
	if err := env.view(group).Edges().SaveNextEpisodeBatch(env.t.Context(), []models.NextEpisodeEdge{
		{UUID: "remnext", GroupID: group, SourceNodeUUID: "remep1", TargetNodeUUID: "remep2", CreatedAt: ep2},
	}); err != nil {
		t.Fatalf("seed next-episode: %v", err)
	}
	if err := env.view(group).Communities().SaveBatch(env.t.Context(), []models.CommunityNode{{
		UUID: "remcommunity", GroupID: group, Name: "removal cluster", Summary: "untouched",
		NameEmbedding: vectorFor("removal cluster"), CreatedAt: ep1,
	}}); err != nil {
		t.Fatalf("seed community: %v", err)
	}
	if err := env.view(group).Edges().SaveMembershipBatch(env.t.Context(), []models.CommunityMembershipEdge{
		{UUID: "remmember", GroupID: group, SourceNodeUUID: "remcommunity", TargetNodeUUID: "remA", CreatedAt: ep1},
	}); err != nil {
		t.Fatalf("seed membership: %v", err)
	}
	// The episode's entity-edge list drives the removal's candidates.
	episodeUpdate := models.EpisodicNode{
		UUID: "remep1", GroupID: group, Name: "first episode",
		Content: "first episode content mentioning things", Source: models.SourceMessage,
		ValidAt: ep1, CreatedAt: ep1, EntityEdges: []string{"remshared", "remsolo"},
	}
	if _, err := env.view(group).Edges().SaveEpisodeGetOrUpdate(env.t.Context(), episodeUpdate); err != nil {
		t.Fatalf("seed episode edges list: %v", err)
	}

	if err := env.g.RemoveEpisode(env.t.Context(), "remep1"); err != nil {
		t.Fatalf("RemoveEpisode: %v", err)
	}

	// The episode and its incident edges are gone (the detach delete kills
	// NEXT_EPISODE and HAS_EPISODE at the removed episode).
	if _, err := env.view(group).Episodes().GetByUUID(env.t.Context(), "remep1"); err == nil {
		t.Fatal("the removed episode must be gone")
	}
	nextRows := env.raw(group, "MATCH ()-[r:NEXT_EPISODE]->() RETURN r.uuid AS uuid")
	if len(nextRows) != 0 {
		t.Fatalf("the NEXT_EPISODE chain through the removed episode must be broken, found %v", nextRows)
	}

	// The pinned holes: saga watermarks dangle, the community and its
	// membership are untouched.
	stored, err := env.view(group).Sagas().GetByUUID(env.t.Context(), "remsaga")
	if err != nil {
		t.Fatalf("saga read: %v", err)
	}
	if stored.FirstEpisodeUUID != "remep1" {
		t.Fatalf("the saga watermark must keep referencing the removed episode, got %q", stored.FirstEpisodeUUID)
	}
	communities, err := env.view(group).Communities().GetByUUIDs(env.t.Context(), []string{"remcommunity"})
	if err != nil || len(communities) != 1 || communities[0].Summary != "untouched" {
		t.Fatalf("communities must be untouched by removal: %v %+v", err, communities)
	}
	memberRows := env.raw(group, "MATCH (:Community {uuid: 'remcommunity'})-[r:HAS_MEMBER]->() RETURN r.uuid AS uuid")
	if len(memberRows) != 1 {
		t.Fatalf("the community membership must survive, found %d", len(memberRows))
	}

	// The repair that DOES run: the shared edge drops the removed
	// attribution and survives; the solo edge and the only-this-episode
	// node are deleted; the shared nodes survive.
	shared, err := env.view(group).Edges().GetEntityEdgeByUUIDs(env.t.Context(), []string{"remshared"})
	if err != nil || len(shared) != 1 {
		t.Fatalf("the shared edge must survive with its attribution updated: %v %+v", err, shared)
	}
	if !slices.Equal(shared[0].Episodes, []string{"remep2"}) {
		t.Fatalf("shared edge attribution = %v, want the surviving episode only", shared[0].Episodes)
	}
	if _, err := env.view(group).Edges().GetEntityEdgeByUUID(env.t.Context(), "remsolo"); err == nil {
		t.Fatal("the solo edge must be hard-deleted")
	}
	if _, err := env.view(group).EntityNodes().GetByUUID(env.t.Context(), "remB"); err == nil {
		t.Fatal("the node mentioned only by the removed episode must die with it")
	}
	for _, survivor := range []string{"remA", "remC"} {
		if _, err := env.view(group).EntityNodes().GetByUUID(env.t.Context(), survivor); err != nil {
			t.Fatalf("the node %s must survive the removal: %v", survivor, err)
		}
	}
}

// Introspection and view creation have no side effects: creating views
// and reading readiness leaves the server without the graph key and the
// readiness record uninitialized.
func TestIntegration_IntrospectionAndGroupViewNoDDL(t *testing.T) {
	env := newHardeningEnv(t, "")
	fresh := fmt.Sprintf("%sfresh", uniqueGroup(t))

	_ = env.root.View(&fresh)
	_ = env.root.View(nil)
	_ = env.root.View(strPtr("_"))
	if snapshot := env.root.Readiness(fresh); snapshot.State != driver.StateUninitialized {
		t.Fatalf("introspection on a fresh key = %s, want uninitialized", snapshot.State)
	}
	graphs, err := env.client.ListGraphs()
	if err != nil {
		t.Fatalf("GRAPH.LIST: %v", err)
	}
	if slices.Contains(graphs, fresh) {
		t.Fatalf("view creation and introspection must not create the graph key %q; server holds %v", fresh, graphs)
	}
}

// The reranker runtime-compatibility disposition: with a TEI endpoint
// supplied the protocol round trip runs against it; without one the
// disposition is recorded as PENDING, never silently dropped.
func TestIntegration_TEIRerankerCompat(t *testing.T) {
	t.Parallel()
	url := os.Getenv("GRAPHMEMORY_TEI_URL")
	if url == "" {
		t.Skip("PENDING: set GRAPHMEMORY_TEI_URL to a TEI reranker endpoint to run the reranker runtime-compatibility check; without it the release-gate disposition stays PENDING")
	}
	reranker, err := crossencoder.New(crossencoder.Config{
		BaseURL: url,
		Timeout: 30 * time.Second,
	})
	if err != nil {
		t.Fatalf("reranker construction against %s: %v", url, err)
	}
	ranked, err := reranker.Rerank(t.Context(), "bicycle parking", []string{
		"the bicycle was parked at Vondelpark",
		"an unrelated sentence about taxes",
		"parking a bicycle in Amsterdam",
	})
	if err != nil {
		t.Fatalf("rerank round trip against %s: %v", url, err)
	}
	// The protocol contract the fake-server suite pins: complete unique
	// index coverage and finite scores.
	if len(ranked) != 3 {
		t.Fatalf("ranked = %d entries, want the complete passage list", len(ranked))
	}
	seen := map[int]bool{}
	for _, entry := range ranked {
		if entry.Index < 0 || entry.Index >= 3 || seen[entry.Index] {
			t.Fatalf("ranked indices must cover each passage exactly once, got %+v", ranked)
		}
		seen[entry.Index] = true
		if math.IsNaN(entry.Score) || math.IsInf(entry.Score, 0) {
			t.Fatalf("ranked scores must be finite, got %+v", ranked)
		}
	}
}
