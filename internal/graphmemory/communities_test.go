package graphmemory

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"runtime"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// Community fakes and scenarios. The fakes plug into the scripted env
// from the add-episode tests (env.commQ / env.commSlots wire them in);
// nothing here touches a live server or a real LLM.

// opRecorder is a shared cross-fake event log for ordering assertions.
type opRecorder struct {
	mu  sync.Mutex
	ops []string
}

func (r *opRecorder) add(op string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.ops = append(r.ops, op)
}

func (r *opRecorder) snapshot() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.ops)
}

func (r *opRecorder) indexOf(op string) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Index(r.ops, op)
}

func (r *opRecorder) lastIndexOf(op string) int {
	r.mu.Lock()
	defer r.mu.Unlock()
	for i := len(r.ops) - 1; i >= 0; i-- {
		if r.ops[i] == op {
			return i
		}
	}
	return -1
}

// fakeCommunityQueries scripts the community store-lookup seam.
type fakeCommunityQueries struct {
	mu sync.Mutex

	entities        []models.EntityNode
	entitiesByGroup map[string][]models.EntityNode // per-group scripting; wins over entities
	matchKeys       []string                       // graph keys every endpoint match resolved through
	neighbors       map[string][]NeighborCount
	membership      map[string]models.CommunityNode
	defaultMember   *models.CommunityNode // every entity resolves to this membership
	neighborComms   map[string][]models.CommunityNode

	labeledFound  bool
	labeledFail   error
	fallbackFound bool
	fallbackFail  error

	rec           *opRecorder
	ops           []string
	neighborCalls int
	neighborPeak  atomic.Int64
	inFlight      atomic.Int64
	removals      []string

	// onNeighbor, when set, runs at the head of every neighbor query so a
	// scenario can hold the projection phase open.
	onNeighbor func(ctx context.Context)
}

func newFakeCommunityQueries() *fakeCommunityQueries {
	return &fakeCommunityQueries{
		neighbors:     map[string][]NeighborCount{},
		membership:    map[string]models.CommunityNode{},
		neighborComms: map[string][]models.CommunityNode{},
		labeledFound:  true,
		fallbackFound: true,
	}
}

func (f *fakeCommunityQueries) record(op string) {
	f.mu.Lock()
	f.ops = append(f.ops, op)
	f.mu.Unlock()
	if f.rec != nil {
		f.rec.add(op)
	}
}

func (f *fakeCommunityQueries) opLog() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.ops)
}

func (f *fakeCommunityQueries) neighborCallCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.neighborCalls
}

func (f *fakeCommunityQueries) removalsFor(groupID string) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(slices.DeleteFunc(slices.Clone(f.removals), func(id string) bool { return id != groupID }))
}

// groupEntitiesFor lists the entities of one group: the scope binding
// supplies the group, the contract method carries none.
func (f *fakeCommunityQueries) groupEntitiesFor(_ context.Context, groupID string) ([]models.EntityNode, error) {
	f.record("group-entities")
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.entitiesByGroup != nil {
		return slices.Clone(f.entitiesByGroup[groupID]), nil
	}
	return slices.Clone(f.entities), nil
}

// GroupEntities lists the entities of the unbound scope; every scripted
// binding wraps this fake and supplies its group explicitly.
func (f *fakeCommunityQueries) GroupEntities(ctx context.Context) ([]models.EntityNode, error) {
	return f.groupEntitiesFor(ctx, "")
}

// matchGraphKeys returns the graph keys every endpoint match ran through.
func (f *fakeCommunityQueries) matchGraphKeys() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.matchKeys)
}

func (f *fakeCommunityQueries) recordMatchKey(key string) {
	f.mu.Lock()
	f.matchKeys = append(f.matchKeys, key)
	f.mu.Unlock()
}

func (f *fakeCommunityQueries) NeighborsWithCounts(ctx context.Context, nodeUUID string) ([]NeighborCount, error) {
	if f.onNeighbor != nil {
		f.onNeighbor(ctx)
	}
	current := f.inFlight.Add(1)
	for {
		peak := f.neighborPeak.Load()
		if current <= peak || f.neighborPeak.CompareAndSwap(peak, current) {
			break
		}
	}
	f.inFlight.Add(-1)
	f.record("neighbors")
	f.mu.Lock()
	defer f.mu.Unlock()
	f.neighborCalls++
	return slices.Clone(f.neighbors[nodeUUID]), nil
}

// removeGroupsFor deletes one group's communities: the scope binding
// supplies the group, the contract method carries none.
func (f *fakeCommunityQueries) removeGroupsFor(_ context.Context, groupID string) error {
	f.record("remove")
	f.mu.Lock()
	defer f.mu.Unlock()
	f.removals = append(f.removals, groupID)
	return nil
}

// RemoveGroups deletes the unbound scope's communities; every scripted
// binding wraps this fake and supplies its group explicitly.
func (f *fakeCommunityQueries) RemoveGroups(ctx context.Context) error {
	return f.removeGroupsFor(ctx, "")
}

func (f *fakeCommunityQueries) MembershipCommunity(_ context.Context, entityUUID string) (models.CommunityNode, bool, error) {
	f.record("membership")
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.defaultMember != nil {
		return *f.defaultMember, true, nil
	}
	community, ok := f.membership[entityUUID]
	return community, ok, nil
}

func (f *fakeCommunityQueries) NeighborCommunities(_ context.Context, entityUUID string) ([]models.CommunityNode, error) {
	f.record("neighbor-comms")
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.neighborComms[entityUUID]), nil
}

func (f *fakeCommunityQueries) CommunityEndpointsLabeled(_ context.Context, _, _ string) (bool, error) {
	f.record("match-labeled")
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.labeledFail != nil {
		return false, f.labeledFail
	}
	return f.labeledFound, nil
}

func (f *fakeCommunityQueries) CommunityEndpointsUnlabeled(_ context.Context, _, _ string) (bool, error) {
	f.record("match-unlabeled")
	f.mu.Lock()
	defer f.mu.Unlock()
	if f.fallbackFail != nil {
		return false, f.fallbackFail
	}
	return f.fallbackFound, nil
}

// scopedCommunityQueries binds the community fake to one resolved scope:
// the group-dependent calls receive the bound group and the endpoint
// matches record the graph key the scope routes to.
type scopedCommunityQueries struct {
	*fakeCommunityQueries
	group string
	key   string
}

func (s scopedCommunityQueries) GroupEntities(ctx context.Context) ([]models.EntityNode, error) {
	return s.groupEntitiesFor(ctx, s.group)
}

func (s scopedCommunityQueries) RemoveGroups(ctx context.Context) error {
	return s.removeGroupsFor(ctx, s.group)
}

// The explicit embedded-field selectors below are deliberate:
// scopedCommunityQueries overrides both endpoint methods on its embedded
// fakeCommunityQueries, so the promoted form would recurse infinitely.
func (s scopedCommunityQueries) CommunityEndpointsLabeled(ctx context.Context, communityUUID, entityUUID string) (bool, error) {
	s.recordMatchKey(s.key)
	return s.fakeCommunityQueries.CommunityEndpointsLabeled(ctx, communityUUID, entityUUID)
}

func (s scopedCommunityQueries) CommunityEndpointsUnlabeled(ctx context.Context, communityUUID, entityUUID string) (bool, error) {
	s.recordMatchKey(s.key)
	return s.fakeCommunityQueries.CommunityEndpointsUnlabeled(ctx, communityUUID, entityUUID)
}

// fakeCommunityStores records the community write paths.
type fakeCommunityStores struct {
	mu          sync.Mutex
	communities []models.CommunityNode
	memberships []models.CommunityMembershipEdge
	rec         *opRecorder
	fail        error
}

func newFakeCommunityStores() *fakeCommunityStores { return &fakeCommunityStores{} }

func (f *fakeCommunityStores) SaveBatch(_ context.Context, nodes []models.CommunityNode) error {
	if f.fail != nil {
		return f.fail
	}
	f.mu.Lock()
	f.communities = append(f.communities, nodes...)
	f.mu.Unlock()
	if f.rec != nil {
		f.rec.add("community-save")
	}
	return nil
}

func (f *fakeCommunityStores) SaveMembershipBatch(_ context.Context, edges []models.CommunityMembershipEdge) error {
	if f.fail != nil {
		return f.fail
	}
	f.mu.Lock()
	f.memberships = append(f.memberships, edges...)
	f.mu.Unlock()
	if f.rec != nil {
		f.rec.add("membership-save")
	}
	return nil
}

func (f *fakeCommunityStores) savedCommunities() []models.CommunityNode {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.communities)
}

func (f *fakeCommunityStores) savedMemberships() []models.CommunityMembershipEdge {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.memberships)
}

// recordingEmbedder wraps the fake embedder, recording every batch input.
type recordingEmbedder struct {
	inner embedder.Embedder
	rec   *opRecorder

	mu    sync.Mutex
	texts []string
}

func (r *recordingEmbedder) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	r.mu.Lock()
	r.texts = append(r.texts, texts...)
	r.mu.Unlock()
	if r.rec != nil {
		r.rec.add("embed")
	}
	return r.inner.EmbedBatch(ctx, texts)
}

func (r *recordingEmbedder) allTexts() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.texts)
}

// installCommunityFakes replaces the env's community seams with scripted
// fakes and rebuilds the wiring.
func installCommunityFakes(env *scriptedEnv, q *fakeCommunityQueries, s *fakeCommunityStores) {
	env.commQ = q
	env.commStores = s
	env.wire(env.g)
}

// communityFixture mirrors testdata/parity/pipeline/community_build.json.
type communityFixture struct {
	GroupID string `json:"group_id"`
	Seed    struct {
		UUIDs map[string]string `json:"uuids"`
	} `json:"seed"`
	Projection map[string][]struct {
		NodeUUID  string `json:"node_uuid"`
		EdgeCount int    `json:"edge_count"`
	} `json:"projection"`
	Computed struct {
		ExpectedClusters [][]string `json:"expected_clusters"`
	} `json:"computed"`
}

const communityFixtureFile = "testdata/parity/pipeline/community_build.json"

func loadCommunityFixture(t *testing.T) communityFixture {
	t.Helper()
	data, err := os.ReadFile(communityFixtureFile)
	if err != nil {
		t.Fatalf("read fixture %s: %v", communityFixtureFile, err)
	}
	var fixture communityFixture
	if err := json.Unmarshal(data, &fixture); err != nil {
		t.Fatalf("parse fixture %s: %v", communityFixtureFile, err)
	}
	return fixture
}

// fixtureEntityNames maps the fixture seed keys to the entity names the
// expected community names carry.
var fixtureEntityNames = map[string]string{
	"lin":       "Lin Zhao",
	"tomas":     "Tomás Janssen",
	"park":      "Vondelpark",
	"museum":    "Rijksmuseum",
	"marisol":   "Marisol Beckett",
	"community": "El café de la esquina",
}

// seedFixtureEntities loads the fixture's six entity nodes into the env's
// entity store and the fake query seam, and returns them.
func seedFixtureEntities(t *testing.T, env *scriptedEnv, q *fakeCommunityQueries, fixture communityFixture) []models.EntityNode {
	t.Helper()
	fixtureNeighbors := make(map[string][]NeighborCount, len(fixture.Projection))
	for uuid, entries := range fixture.Projection {
		neighbors := make([]NeighborCount, 0, len(entries))
		for _, entry := range entries {
			neighbors = append(neighbors, NeighborCount{NodeUUID: entry.NodeUUID, EdgeCount: entry.EdgeCount})
		}
		fixtureNeighbors[uuid] = neighbors
	}
	var entities []models.EntityNode
	for _, key := range []string{"lin", "tomas", "park", "museum", "marisol", "community"} {
		node := models.EntityNode{
			UUID:      fixture.Seed.UUIDs[key],
			GroupID:   testGroupID,
			Name:      fixtureEntityNames[key],
			Summary:   fmt.Sprintf("Summary of %s", fixtureEntityNames[key]),
			Labels:    []string{"Entity"},
			CreatedAt: time.Date(2026, 1, 15, 10, 0, 0, 0, time.UTC),
		}
		entities = append(entities, node)
		env.store.entities[node.UUID] = node
		q.entities = append(q.entities, node)
	}
	q.neighbors = fixtureNeighbors
	return entities
}

// summaryResponseEnv scripts the two community prompts and installs the
// concurrency gate proving the summary phase fans out.
func summaryResponseEnv(env *scriptedEnv) {
	env.llm.responses["Summary"] = `{"summary":"merged community summary"}`
	env.llm.responses["SummaryDescription"] = `{"description":"A community of related entities"}`
}

func requireQueryKind(t *testing.T, err error) {
	t.Helper()
	if err == nil {
		t.Fatal("expected an error")
	}
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindQuery {
		t.Fatalf("error = %v, want a Query-kind failure", err)
	}
}

func TestLabelPropagationFixtureClusters(t *testing.T) {
	t.Parallel()
	fixture := loadCommunityFixture(t)
	var order []string
	for _, cluster := range fixture.Computed.ExpectedClusters {
		order = append(order, cluster...)
	}
	projection := make(map[string][]NeighborCount, len(fixture.Projection))
	for uuid, entries := range fixture.Projection {
		neighbors := make([]NeighborCount, 0, len(entries))
		for _, entry := range entries {
			neighbors = append(neighbors, NeighborCount{NodeUUID: entry.NodeUUID, EdgeCount: entry.EdgeCount})
		}
		projection[uuid] = neighbors
	}
	clusters, err := labelPropagation(t.Context(), order, projection)
	requireNoError(t, err)
	if len(clusters) != len(fixture.Computed.ExpectedClusters) {
		t.Fatalf("clusters = %v, want %v", clusters, fixture.Computed.ExpectedClusters)
	}
	for i, want := range fixture.Computed.ExpectedClusters {
		if !slices.Equal(clusters[i], want) {
			t.Fatalf("cluster %d = %v, want %v", i, clusters[i], want)
		}
	}
}

func TestLabelPropagationSerial(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	fixture := loadCommunityFixture(t)
	q := newFakeCommunityQueries()
	s := newFakeCommunityStores()
	rec := &opRecorder{}
	q.rec = rec
	s.rec = rec
	installCommunityFakes(env, q, s)
	seedFixtureEntities(t, env, q, fixture)

	emb := &recordingEmbedder{inner: env.emb, rec: rec}
	env.g.emb = emb
	summaryResponseEnv(env)
	// The pinned summary phase fans out (per-cluster builds and per-round
	// summary merges): gate every call until a second call is in flight or
	// a deadline proves the phase serialized.
	env.llm.before = func(_ llmCall, _ int) {
		deadline := time.Now().Add(5 * time.Second)
		for env.llm.peak.Load() < 2 && time.Now().Before(deadline) {
			runtime.Gosched()
		}
	}

	communities, edges, err := env.g.buildAndSaveCommunities(t.Context(), []string{testGroupID})
	if err != nil {
		t.Fatalf("buildAndSaveCommunities: %v", err)
	}

	// Propagation is serial by contract: the neighbor phase never holds
	// two queries at once, while the later summary phase does fan out.
	if peak := q.neighborPeak.Load(); peak != 1 {
		t.Fatalf("propagation concurrency high-water = %d, want 1", peak)
	}
	if peak := env.llm.peakInFlight(); peak < 2 {
		t.Fatalf("summary phase LLM concurrency peak = %d, want >= 2 (the pinned build fans out)", peak)
	}

	if len(communities) != 2 {
		t.Fatalf("communities = %d, want 2 (fixture clusters)", len(communities))
	}
	if len(edges) != 6 {
		t.Fatalf("membership edges = %d, want 6 (4 + 2 members)", len(edges))
	}
	membersByCommunity := map[string][]string{}
	for _, edge := range edges {
		membersByCommunity[edge.SourceNodeUUID] = append(membersByCommunity[edge.SourceNodeUUID], edge.TargetNodeUUID)
	}
	gotSizes := make([]int, 0, len(membersByCommunity))
	for _, members := range membersByCommunity {
		gotSizes = append(gotSizes, len(members))
	}
	slices.Sort(gotSizes)
	if !slices.Equal(gotSizes, []int{2, 4}) {
		t.Fatalf("cluster sizes = %v, want [2 4]", gotSizes)
	}

	// Save order: embeddings, then node saves, then edge saves.
	lastEmbed := rec.lastIndexOf("embed")
	firstNodeSave := rec.indexOf("community-save")
	firstEdgeSave := rec.indexOf("membership-save")
	if lastEmbed < 0 || firstNodeSave < 0 || lastEmbed > firstNodeSave {
		t.Fatalf("save order broken: embeds end at %d, first node save at %d (ops %v)", lastEmbed, firstNodeSave, rec.snapshot())
	}
	if firstEdgeSave < 0 || firstNodeSave > firstEdgeSave {
		t.Fatalf("save order broken: first node save at %d, first edge save at %d (ops %v)", firstNodeSave, firstEdgeSave, rec.snapshot())
	}
}

// TestLabelPropagationTerminates pins the convergence guarantee on the
// projections where the pinned synchronous scheme swaps labels forever:
// two entities joined by two RELATES_TO facts, and the three-node path
// carrying the same weight on both links. Both must complete inside a
// bounded context instead of looping until the test timeout.
func TestLabelPropagationTerminates(t *testing.T) {
	t.Parallel()

	t.Run("two_nodes_two_facts_each", func(t *testing.T) {
		t.Parallel()
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		defer cancel()
		projection := map[string][]NeighborCount{
			"a": {{NodeUUID: "b", EdgeCount: 2}},
			"b": {{NodeUUID: "a", EdgeCount: 2}},
		}
		clusters, err := labelPropagation(ctx, []string{"a", "b"}, projection)
		requireNoError(t, err)
		if len(clusters) != 1 || !slices.Equal(clusters[0], []string{"a", "b"}) {
			t.Fatalf("clusters = %v, want the pair merged into one community", clusters)
		}
	})

	t.Run("three_node_path_oscillation", func(t *testing.T) {
		t.Parallel()
		ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
		defer cancel()
		projection := map[string][]NeighborCount{
			"a": {{NodeUUID: "b", EdgeCount: 2}},
			"b": {{NodeUUID: "a", EdgeCount: 2}, {NodeUUID: "c", EdgeCount: 2}},
			"c": {{NodeUUID: "b", EdgeCount: 2}},
		}
		clusters, err := labelPropagation(ctx, []string{"a", "b", "c"}, projection)
		requireNoError(t, err)
		if len(clusters) != 1 || !slices.Equal(clusters[0], []string{"a", "b", "c"}) {
			t.Fatalf("clusters = %v, want the path merged into one community", clusters)
		}
	})
}

// A context canceled before propagation starts fails fast with the
// Canceled kind instead of running the loop.
func TestLabelPropagationPreCancelledContext(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	projection := map[string][]NeighborCount{
		"a": {{NodeUUID: "b", EdgeCount: 2}},
		"b": {{NodeUUID: "a", EdgeCount: 2}},
	}
	_, err := labelPropagation(ctx, []string{"a", "b"}, projection)
	if !isCancelledKind(err) || !errors.Is(err, context.Canceled) {
		t.Fatalf("error = %v, want the Canceled kind wrapping context.Canceled", err)
	}
}

// Close must drain a community build sitting in front of label
// propagation on a graph that never converges under the pinned
// synchronous scheme: the build ends with the Canceled error and Close
// returns instead of blocking on the drain. The neighbor hook holds the
// projection phase open until the operation context is canceled or a
// bounded window passes; only the build goroutine touches the counter, so
// the channel close hands the signal to the test goroutine.
func TestCloseDrainsInProgressCommunityBuild(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	q := newFakeCommunityQueries()
	q.entities = []models.EntityNode{
		{UUID: "node-a", GroupID: testGroupID, Name: "Alpha", CreatedAt: helperTimeBase},
		{UUID: "node-b", GroupID: testGroupID, Name: "Beta", CreatedAt: helperTimeBase},
	}
	q.neighbors = map[string][]NeighborCount{
		"node-a": {{NodeUUID: "node-b", EdgeCount: 2}},
		"node-b": {{NodeUUID: "node-a", EdgeCount: 2}},
	}
	last := make(chan struct{})
	remaining := 2
	q.onNeighbor = func(ctx context.Context) {
		remaining--
		if remaining != 0 {
			return
		}
		close(last)
		select {
		case <-ctx.Done():
		case <-time.After(5 * time.Second):
		}
	}
	env.commQ = q
	env.wire(env.g)

	outcome := make(chan error, 1)
	go func() {
		_, _, err := env.g.BuildCommunities(env.t.Context(), []string{testGroupID})
		outcome <- err
	}()
	<-last

	if err := env.g.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	select {
	case err := <-outcome:
		if !isCancelledKind(err) || !errors.Is(err, context.Canceled) {
			t.Fatalf("in-progress build error = %v, want the Canceled kind wrapping context.Canceled", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Close did not drain the in-progress community build")
	}
	if writes := env.store.writeOrder(); len(writes) != 0 {
		t.Fatalf("a canceled build writes nothing, got %v", writes)
	}
	if saved := env.commStores.savedCommunities(); len(saved) != 0 {
		t.Fatalf("a canceled build saves no communities, got %d", len(saved))
	}
}

func TestLabelPropagationNPlusOneNeighborPattern(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	fixture := loadCommunityFixture(t)
	q := newFakeCommunityQueries()
	installCommunityFakes(env, q, newFakeCommunityStores())
	entities := seedFixtureEntities(t, env, q, fixture)
	summaryResponseEnv(env)

	_, _, err := env.g.buildAndSaveCommunities(t.Context(), []string{testGroupID})
	if err != nil {
		t.Fatalf("buildAndSaveCommunities: %v", err)
	}
	// The neighbor phase queries one node at a time: exactly one neighbor
	// query per entity node, never an aggregate.
	if got := q.neighborCallCount(); got != len(entities) {
		t.Fatalf("neighbor-phase queries = %d, want exactly one per node (%d)", got, len(entities))
	}
}

func TestCommunityEdgesMatchLabelExplicitly(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	q := newFakeCommunityQueries()
	installCommunityFakes(env, q, newFakeCommunityStores())
	bound := boundFor(t, env, testGroupID)

	now := time.Date(2026, 3, 1, 12, 0, 0, 0, time.UTC)
	edges, err := env.g.matchCommunityTargets(t.Context(), bound, []candidateEdge{{
		UUID:          "memb-1",
		CommunityUUID: "comm-1",
		EntityUUID:    "entity-1",
		GroupID:       testGroupID,
		CreatedAt:     now,
	}})
	if err != nil {
		t.Fatalf("matchCommunityTargets: %v", err)
	}
	if len(edges) != 1 {
		t.Fatalf("edges = %d, want 1", len(edges))
	}
	edge := edges[0]
	if edge.UUID != "memb-1" || edge.SourceNodeUUID != "comm-1" || edge.TargetNodeUUID != "entity-1" ||
		edge.GroupID != testGroupID || !edge.CreatedAt.Equal(now) {
		t.Fatalf("resolved edge = %+v, want the candidate fields preserved", edge)
	}
	// The primary path matched explicitly: the fallback never fired.
	if !slices.Contains(q.opLog(), "match-labeled") || slices.Contains(q.opLog(), "match-unlabeled") {
		t.Fatalf("query log = %v, want only the labeled primary match", q.opLog())
	}
}

func TestCommunityEdgeTwoQueryFallback(t *testing.T) {
	t.Parallel()

	t.Run("primary_miss_falls_back", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		q := newFakeCommunityQueries()
		q.labeledFound = false
		q.fallbackFound = true
		installCommunityFakes(env, q, newFakeCommunityStores())
		bound := boundFor(t, env, testGroupID)

		edges, err := env.g.matchCommunityTargets(t.Context(), bound, []candidateEdge{{
			UUID: "memb-1", CommunityUUID: "comm-1", EntityUUID: "entity-1", GroupID: testGroupID,
		}})
		if err != nil {
			t.Fatalf("matchCommunityTargets: %v", err)
		}
		if len(edges) != 1 || edges[0].TargetNodeUUID != "entity-1" {
			t.Fatalf("edges = %+v, want the fallback-resolved edge", edges)
		}
		if got := q.opLog(); !slices.Contains(got, "match-labeled") || !slices.Contains(got, "match-unlabeled") {
			t.Fatalf("query log = %v, want both the primary and the fallback match", got)
		}
	})

	t.Run("fallback_miss_is_query_error", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		q := newFakeCommunityQueries()
		q.labeledFound = false
		q.fallbackFound = false
		installCommunityFakes(env, q, newFakeCommunityStores())

		_, err := env.g.matchCommunityTargets(t.Context(), boundFor(t, env, testGroupID), []candidateEdge{{
			UUID: "memb-1", CommunityUUID: "comm-1", EntityUUID: "ghost", GroupID: testGroupID,
		}})
		requireQueryKind(t, err)
		if !strings.Contains(err.Error(), "ghost") {
			t.Fatalf("error must name the unresolved endpoint: %v", err)
		}
	})

	t.Run("fallback_error_is_query_error_with_cause", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		q := newFakeCommunityQueries()
		q.labeledFound = false
		q.fallbackFail = errors.New("storage unavailable")
		installCommunityFakes(env, q, newFakeCommunityStores())

		_, err := env.g.matchCommunityTargets(t.Context(), boundFor(t, env, testGroupID), []candidateEdge{{
			UUID: "memb-1", CommunityUUID: "comm-1", EntityUUID: "entity-1", GroupID: testGroupID,
		}})
		requireQueryKind(t, err)
		if !strings.Contains(err.Error(), "storage unavailable") {
			t.Fatalf("error must carry the fallback cause: %v", err)
		}
	})
}

func TestEpisodeDrivenUpdatePopulatesResults(t *testing.T) {
	t.Parallel()

	t.Run("existing_membership_updates_in_place", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		q := newFakeCommunityQueries()
		s := newFakeCommunityStores()
		installCommunityFakes(env, q, s)
		summaryResponseEnv(env)
		emb := &recordingEmbedder{inner: env.emb}
		env.g.emb = emb

		existing := models.CommunityNode{
			UUID: "comm-1", GroupID: testGroupID,
			Name: "old name", Summary: "old summary",
			CreatedAt: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC),
		}
		q.membership["lin-uuid"] = existing

		communities, edges, err := env.g.updateCommunitiesForEpisode(t.Context(), boundFor(t, env, testGroupID),
			&models.EpisodicNode{UUID: "ep-1", GroupID: testGroupID},
			[]models.EntityNode{{UUID: "lin-uuid", GroupID: testGroupID, Name: "Lin Zhao", Summary: "lin summary"}})
		if err != nil {
			t.Fatalf("updateCommunitiesForEpisode: %v", err)
		}
		if len(communities) != 1 {
			t.Fatalf("communities = %d, want 1", len(communities))
		}
		updated := communities[0]
		if updated.UUID != "comm-1" {
			t.Fatalf("community uuid = %s, want the existing membership", updated.UUID)
		}
		if updated.Summary != "merged community summary" || updated.Name != "A community of related entities" {
			t.Fatalf("updated community = %+v, want the prompt outputs applied", updated)
		}
		wantEmbedding := vectorFor(embedder.PrepareSingle(updated.Name))
		if !slices.Equal(updated.NameEmbedding, wantEmbedding) {
			t.Fatalf("name_embedding missing or wrong: %v", updated.NameEmbedding)
		}
		// Existing membership: no new membership edge.
		if len(edges) != 0 || len(s.savedMemberships()) != 0 {
			t.Fatalf("membership edges = %d saved/%d returned, want none for an existing membership", len(s.savedMemberships()), len(edges))
		}
		if saved := s.savedCommunities(); len(saved) != 1 || saved[0].UUID != "comm-1" {
			t.Fatalf("saved communities = %+v, want the updated community persisted", saved)
		}
		// Community prompts ride the default tier: the pinned call sites
		// pass no model size.
		for _, call := range env.llm.callList() {
			if (call.Schema == "Summary" || call.Schema == "SummaryDescription") && call.Tier != llm.TierDefault {
				t.Fatalf("schema %q served by tier %d, want the default tier", call.Schema, call.Tier)
			}
		}
	})

	t.Run("mode_selection_creates_membership_edge", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		q := newFakeCommunityQueries()
		s := newFakeCommunityStores()
		installCommunityFakes(env, q, s)
		summaryResponseEnv(env)

		communityA := models.CommunityNode{UUID: "comm-a", GroupID: testGroupID, Name: "A", Summary: "sum A"}
		communityB := models.CommunityNode{UUID: "comm-b", GroupID: testGroupID, Name: "B", Summary: "sum B"}
		q.neighborComms["lin-uuid"] = []models.CommunityNode{communityA, communityA, communityB}

		communities, edges, err := env.g.updateCommunitiesForEpisode(t.Context(), boundFor(t, env, testGroupID),
			&models.EpisodicNode{UUID: "ep-1", GroupID: testGroupID},
			[]models.EntityNode{{UUID: "lin-uuid", GroupID: testGroupID, Name: "Lin Zhao", Summary: "lin summary"}})
		if err != nil {
			t.Fatalf("updateCommunitiesForEpisode: %v", err)
		}
		if len(communities) != 1 || communities[0].UUID != "comm-a" {
			t.Fatalf("communities = %+v, want the mode community comm-a", communities)
		}
		if len(edges) != 1 || edges[0].SourceNodeUUID != "comm-a" || edges[0].TargetNodeUUID != "lin-uuid" {
			t.Fatalf("edges = %+v, want one new comm-a to lin-uuid membership", edges)
		}
		saved := s.savedMemberships()
		if len(saved) != 1 {
			t.Fatalf("saved memberships = %d, want 1", len(saved))
		}
		// The HAS_MEMBER edge carries the upstream base fields: fresh UUID,
		// group scope, the community's creation timestamp.
		if saved[0].UUID == "" || saved[0].GroupID != testGroupID {
			t.Fatalf("saved membership = %+v, want uuid and group scope set", saved[0])
		}
		if !saved[0].CreatedAt.Equal(time.Date(2026, 3, 1, 12, 0, 0, 0, time.UTC)) {
			t.Fatalf("saved membership created_at = %v, want the injected clock time", saved[0].CreatedAt)
		}
	})

	t.Run("communityless_entity_changes_nothing", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		q := newFakeCommunityQueries()
		s := newFakeCommunityStores()
		installCommunityFakes(env, q, s)

		// A community whose membership has emptied and no neighbor
		// communities exist: the pinned paths have no deletion site here
		// (remove runs only in the build path, community_operations.py:301-328),
		// so the update changes nothing and deletes nothing.
		communities, edges, err := env.g.updateCommunitiesForEpisode(t.Context(), boundFor(t, env, testGroupID),
			&models.EpisodicNode{UUID: "ep-1", GroupID: testGroupID},
			[]models.EntityNode{{UUID: "lin-uuid", GroupID: testGroupID, Name: "Lin Zhao", Summary: "lin summary"}})
		if err != nil {
			t.Fatalf("updateCommunitiesForEpisode: %v", err)
		}
		if len(communities) != 0 || len(edges) != 0 {
			t.Fatalf("results = %d/%d, want empty", len(communities), len(edges))
		}
		if len(s.savedCommunities()) != 0 || len(s.savedMemberships()) != 0 {
			t.Fatal("communityless update must not write")
		}
		if slices.Contains(q.opLog(), "remove") {
			t.Fatal("the episode path must never run the remove-before-rebuild delete")
		}
	})
}

func TestAddEpisodeUpdateCommunitiesTrueCallsUpdate(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	q := newFakeCommunityQueries()
	s := newFakeCommunityStores()
	installCommunityFakes(env, q, s)
	summaryResponseEnv(env)
	q.defaultMember = &models.CommunityNode{
		UUID: "comm-1", GroupID: testGroupID,
		Name: "old name", Summary: "old summary",
		CreatedAt: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC),
	}

	req := env.request()
	on := true
	req.UpdateCommunities = &on
	res, err := env.g.AddEpisode(t.Context(), req)
	if err != nil {
		t.Fatalf("AddEpisode: %v", err)
	}
	// The wired seam turns the flag into real results: every extracted
	// node resolves to its community.
	if len(res.Communities) == 0 {
		t.Fatal("flag-true add returned no communities; the seam is wired and must populate results")
	}
	if len(res.Communities) != len(res.Nodes) {
		t.Fatalf("communities = %d for %d nodes, want one update per node", len(res.Communities), len(res.Nodes))
	}
	if len(s.savedCommunities()) == 0 {
		t.Fatal("updated communities were not persisted")
	}
}

func TestAddEpisodeUpdateCommunitiesFalseStillEmpty(t *testing.T) {
	t.Parallel()

	for name, flag := range map[string]*bool{
		"nil_flag":   nil,
		"false_flag": new(bool),
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			env := newScriptedEnv(t)
			q := newFakeCommunityQueries()
			installCommunityFakes(env, q, newFakeCommunityStores())

			req := env.request()
			req.UpdateCommunities = flag
			res, err := env.g.AddEpisode(t.Context(), req)
			if err != nil {
				t.Fatalf("AddEpisode: %v", err)
			}
			if len(res.Communities) != 0 || len(res.CommunityEdges) != 0 {
				t.Fatalf("community results = %d/%d, want 0/0", len(res.Communities), len(res.CommunityEdges))
			}
			if got := len(q.opLog()); got != 0 {
				t.Fatalf("community queries ran %d times with the flag unset", got)
			}
		})
	}

	t.Run("zero_extracted_nodes_noop", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		q := newFakeCommunityQueries()
		installCommunityFakes(env, q, newFakeCommunityStores())
		env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[]}`
		env.llm.responses["ExtractedEdges"] = `{"edges":[]}`
		summaryResponseEnv(env)

		req := env.request()
		on := true
		req.UpdateCommunities = &on
		res, err := env.g.AddEpisode(t.Context(), req)
		if err != nil {
			t.Fatalf("AddEpisode: %v", err)
		}
		if len(res.Communities) != 0 || len(res.CommunityEdges) != 0 {
			t.Fatalf("zero-extraction community results = %d/%d, want 0/0", len(res.Communities), len(res.CommunityEdges))
		}
		if got := len(q.opLog()); got != 0 {
			t.Fatalf("zero-extraction update ran %d community queries, want none", got)
		}
	})
}

func TestCommunityNameEmbeddingGenerated(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	fixture := loadCommunityFixture(t)
	q := newFakeCommunityQueries()
	s := newFakeCommunityStores()
	installCommunityFakes(env, q, s)
	seedFixtureEntities(t, env, q, fixture)
	summaryResponseEnv(env)
	emb := &recordingEmbedder{inner: env.emb}
	env.g.emb = emb

	communities, _, err := env.g.buildAndSaveCommunities(t.Context(), []string{testGroupID})
	if err != nil {
		t.Fatalf("buildAndSaveCommunities: %v", err)
	}
	if len(communities) == 0 {
		t.Fatal("build produced no communities")
	}
	// Every created community's name went through the embedder, and the
	// stored vector is the name's embedding.
	names := make([]string, 0, len(communities))
	for _, community := range communities {
		if community.NameEmbedding == nil {
			t.Fatalf("community %q has no name_embedding", community.Name)
		}
		if !slices.Equal(community.NameEmbedding, vectorFor(embedder.PrepareSingle(community.Name))) {
			t.Fatalf("community %q embedding does not match its prepared name", community.Name)
		}
		names = append(names, embedder.PrepareSingle(community.Name))
	}
	embedded := emb.allTexts()
	slices.Sort(names)
	slices.Sort(embedded)
	if !slices.Equal(names, embedded) {
		t.Fatalf("embedder inputs = %v, want exactly the community names %v", embedded, names)
	}
	for _, saved := range s.savedCommunities() {
		if saved.NameEmbedding == nil {
			t.Fatalf("saved community %q lost its name_embedding", saved.Name)
		}
	}
}

func TestBuildRemovesCommunitiesBeforeRebuild(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	fixture := loadCommunityFixture(t)
	q := newFakeCommunityQueries()
	s := newFakeCommunityStores()
	rec := &opRecorder{}
	q.rec = rec
	s.rec = rec
	installCommunityFakes(env, q, s)
	seedFixtureEntities(t, env, q, fixture)
	summaryResponseEnv(env)

	if _, _, err := env.g.buildAndSaveCommunities(t.Context(), []string{testGroupID}); err != nil {
		t.Fatalf("buildAndSaveCommunities: %v", err)
	}
	// The build path drops the group's existing communities first, before
	// any rebuild work (graphiti.py:1878 order).
	if first := rec.indexOf("remove"); first != 0 {
		t.Fatalf("first operation = %q at index %d, want the remove first (ops %v)", rec.snapshot()[first], first, rec.snapshot())
	}
	if got := q.removalsFor(testGroupID); got != 1 {
		t.Fatalf("remove ran %d times for the group, want 1", got)
	}
}

func TestBuildZeroEntityNodes(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	q := newFakeCommunityQueries()
	installCommunityFakes(env, q, newFakeCommunityStores())

	communities, edges, err := env.g.buildAndSaveCommunities(t.Context(), []string{testGroupID})
	if err != nil {
		t.Fatalf("buildAndSaveCommunities: %v", err)
	}
	if len(communities) != 0 || len(edges) != 0 {
		t.Fatalf("empty graph produced %d communities / %d edges, want none", len(communities), len(edges))
	}
	if got := q.neighborCallCount(); got != 0 {
		t.Fatalf("empty graph ran %d neighbor queries, want none", got)
	}
}

func TestDetermineEntityCommunityModeSelection(t *testing.T) {
	t.Parallel()

	t.Run("existing_membership_kept", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		q := newFakeCommunityQueries()
		installCommunityFakes(env, q, newFakeCommunityStores())
		existing := models.CommunityNode{UUID: "comm-1", GroupID: testGroupID, Name: "existing"}
		q.membership["entity-1"] = existing

		community, isNew, err := env.g.determineEntityCommunity(t.Context(), boundFor(t, env, testGroupID), "entity-1")
		if err != nil {
			t.Fatalf("determineEntityCommunity: %v", err)
		}
		if isNew {
			t.Fatal("an existing membership must not count as new")
		}
		if community.UUID != "comm-1" {
			t.Fatalf("community = %+v, want the existing membership", community)
		}
		if slices.Contains(q.opLog(), "neighbor-comms") {
			t.Fatal("existing membership must short-circuit before the neighbor lookup")
		}
	})

	t.Run("mode_of_neighbors_wins", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		q := newFakeCommunityQueries()
		installCommunityFakes(env, q, newFakeCommunityStores())
		communityA := models.CommunityNode{UUID: "comm-a", GroupID: testGroupID}
		communityB := models.CommunityNode{UUID: "comm-b", GroupID: testGroupID}
		q.neighborComms["entity-1"] = []models.CommunityNode{communityB, communityA, communityA}

		community, isNew, err := env.g.determineEntityCommunity(t.Context(), boundFor(t, env, testGroupID), "entity-1")
		if err != nil {
			t.Fatalf("determineEntityCommunity: %v", err)
		}
		if !isNew || community.UUID != "comm-a" {
			t.Fatalf("community = %+v isNew = %v, want the mode community comm-a as new", community, isNew)
		}
	})

	t.Run("tie_keeps_first_seen", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		q := newFakeCommunityQueries()
		installCommunityFakes(env, q, newFakeCommunityStores())
		communityA := models.CommunityNode{UUID: "comm-a", GroupID: testGroupID}
		communityB := models.CommunityNode{UUID: "comm-b", GroupID: testGroupID}
		q.neighborComms["entity-1"] = []models.CommunityNode{communityA, communityB}

		community, isNew, err := env.g.determineEntityCommunity(t.Context(), boundFor(t, env, testGroupID), "entity-1")
		if err != nil {
			t.Fatalf("determineEntityCommunity: %v", err)
		}
		if !isNew || community.UUID != "comm-a" {
			t.Fatalf("tie broke to %+v isNew %v, want the first-seen community comm-a", community, isNew)
		}
	})

	t.Run("no_candidates_no_community", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		q := newFakeCommunityQueries()
		installCommunityFakes(env, q, newFakeCommunityStores())

		community, isNew, err := env.g.determineEntityCommunity(t.Context(), boundFor(t, env, testGroupID), "entity-1")
		if err != nil {
			t.Fatalf("determineEntityCommunity: %v", err)
		}
		if isNew || community.UUID != "" {
			t.Fatalf("community = %+v isNew = %v, want none", community, isNew)
		}
	})
}
