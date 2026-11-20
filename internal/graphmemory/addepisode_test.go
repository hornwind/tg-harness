package graphmemory

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"maps"
	"os"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// Scripted scenario environment: a fake LLM answering from the committed
// parity corpus (never a live call), a deterministic fake embedder, a fake
// searcher and recording stores asserting write order. Nothing touches a
// server; the root driver is a pure construction on an unused address.

const testGroupID = "fixturegroup"

type fixedClock struct{ at time.Time }

func (c fixedClock) Now() time.Time { return c.at }

type sequenceUUIDs struct{ next atomic.Int64 }

func (s *sequenceUUIDs) NewUUID() (string, error) {
	return fmt.Sprintf("00000000-0000-4000-8000-%012d", s.next.Add(1)), nil
}

type llmCall struct {
	Schema string
	Tier   llm.Tier
	User   string
}

type scriptedLLM struct {
	mu        sync.Mutex
	responses map[string]string
	calls     []llmCall
	fail      func(call llmCall, index int) error
	before    func(call llmCall, index int)
	// respond scripts per-call responses (keyed on the recorded call,
	// e.g. by prompt content) ahead of the static schema map.
	respond func(call llmCall) (string, bool)
	// gateSchema and gateCount hold calls of one schema until that many
	// have arrived, so a scenario proves its peak rather than racing the
	// scheduler; a timeout releases stragglers so a regression fails the
	// peak assertion instead of hanging.
	gateSchema  string
	gateCount   int
	gateArrived atomic.Int64
	inFlight    atomic.Int64
	peak        atomic.Int64
}

func (s *scriptedLLM) Generate(_ context.Context, tier llm.Tier, messages []llm.Message, schema *llm.Schema) (string, error) {
	s.mu.Lock()
	call := llmCall{Schema: schema.Name, Tier: tier}
	if len(messages) > 1 {
		call.User = messages[1].Text
	}
	s.calls = append(s.calls, call)
	index := len(s.calls) - 1
	s.mu.Unlock()

	current := s.inFlight.Add(1)
	for {
		peak := s.peak.Load()
		if current <= peak || s.peak.CompareAndSwap(peak, current) {
			break
		}
	}
	defer s.inFlight.Add(-1)

	if schema.Name == s.gateSchema && s.gateCount > 0 {
		s.gateArrived.Add(1)
		deadline := time.Now().Add(10 * time.Second)
		for s.gateArrived.Load() < int64(s.gateCount) && time.Now().Before(deadline) {
			time.Sleep(200 * time.Microsecond)
		}
	}

	if s.before != nil {
		s.before(call, index)
	}
	if s.fail != nil {
		if err := s.fail(call, index); err != nil {
			return "", err
		}
	}
	if s.respond != nil {
		if response, ok := s.respond(call); ok {
			return response, nil
		}
	}
	s.mu.Lock()
	response, ok := s.responses[schema.Name]
	s.mu.Unlock()
	if !ok {
		return "", grapherr.QueryError("scripted-llm", fmt.Errorf(
			"no scripted response for schema %q; add one to the scenario", schema.Name))
	}
	return response, nil
}

func (s *scriptedLLM) callList() []llmCall {
	s.mu.Lock()
	defer s.mu.Unlock()
	return slices.Clone(s.calls)
}

func (s *scriptedLLM) schemaOrder() []string {
	calls := s.callList()
	order := make([]string, len(calls))
	for i, call := range calls {
		order[i] = call.Schema
	}
	return order
}

func (s *scriptedLLM) peakInFlight() int64 { return s.peak.Load() }

type fakeEmbedder struct {
	fail     func(texts []string) error
	inFlight atomic.Int64
	peak     atomic.Int64
}

func (f *fakeEmbedder) EmbedBatch(_ context.Context, texts []string) ([][]float32, error) {
	current := f.inFlight.Add(1)
	for {
		peak := f.peak.Load()
		if current <= peak || f.peak.CompareAndSwap(peak, current) {
			break
		}
	}
	defer f.inFlight.Add(-1)

	if f.fail != nil {
		if err := f.fail(texts); err != nil {
			return nil, err
		}
	}
	out := make([][]float32, len(texts))
	for i, text := range texts {
		out[i] = vectorFor(text)
	}
	return out, nil
}

// vectorFor derives a deterministic 4-float unit vector from the text, so
// identical inputs embed identically across runs.
func vectorFor(text string) []float32 {
	var hash uint64
	for _, b := range []byte(text) {
		hash = hash*131 + uint64(b)
	}
	vec := make([]float32, 4)
	var norm float64
	for i := range vec {
		hash = hash*6364136223846793005 + 1442695040888963407
		vec[i] = float32(int64(hash>>33)%1000) / 1000
		norm += float64(vec[i]) * float64(vec[i])
	}
	if norm == 0 {
		vec[0] = 1
		return vec
	}
	for i := range vec {
		vec[i] = float32(float64(vec[i]) / norm)
	}
	return vec
}

type searcherCall struct {
	HasEndpointFilter bool
	QueryText         string
}

type fakeSearcher struct {
	mu         sync.Mutex
	calls      []searcherCall
	candidates func(method search.Method, q search.Query, hasEndpointFilter bool) ([]search.Candidate, error)
}

func (f *fakeSearcher) EdgeCandidates(_ context.Context, method search.Method, q search.Query, _ int, _ float64, filter *search.EdgeSearchFilter) ([]search.Candidate, error) {
	hasFilter := filter != nil && filter.AnySet()
	f.mu.Lock()
	f.calls = append(f.calls, searcherCall{HasEndpointFilter: hasFilter, QueryText: q.Text})
	f.mu.Unlock()
	if f.candidates != nil {
		return f.candidates(method, q, hasFilter)
	}
	return nil, nil
}

// recordingStores implements the four repository interfaces over one
// recorder, capturing the cross-repo write order and an in-memory graph.
type recordingStores struct {
	mu        sync.Mutex
	order     []string
	episodes  map[string]models.EpisodicNode
	entities  map[string]models.EntityNode
	edges     map[string]models.EntityEdge
	mentions  []models.MentionsEdge
	nextEdges []models.NextEpisodeEdge
	hasEdges  []models.HasEpisodeEdge
	sagas     map[string]models.SagaNode
	sagaOrder []string
	// getByUUIDFail, when set, fails GetByUUID before the lookup so a
	// scenario can prove a read failure is never mistaken for absence.
	getByUUIDFail func(uuid string) error
}

func newRecordingStores() *recordingStores {
	return &recordingStores{
		episodes: map[string]models.EpisodicNode{},
		entities: map[string]models.EntityNode{},
		edges:    map[string]models.EntityEdge{},
		sagas:    map[string]models.SagaNode{},
	}
}

func (r *recordingStores) record(kind string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.order = append(r.order, kind)
}

func (r *recordingStores) writeOrder() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.order)
}

func (r *recordingStores) getEpisode(uuid string) (models.EpisodicNode, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	episode, ok := r.episodes[uuid]
	return episode, ok
}

func (r *recordingStores) savedMentions() []models.MentionsEdge {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.mentions)
}

func (r *recordingStores) savedEdges() []models.EntityEdge {
	r.mu.Lock()
	defer r.mu.Unlock()
	out := make([]models.EntityEdge, 0, len(r.edges))
	for _, edge := range r.edges {
		out = append(out, edge)
	}
	return out
}

func (r *recordingStores) saga(name string) (models.SagaNode, bool) {
	r.mu.Lock()
	defer r.mu.Unlock()
	saga, ok := r.sagas[name]
	return saga, ok
}

func (r *recordingStores) sagaCount() int {
	r.mu.Lock()
	defer r.mu.Unlock()
	return len(r.sagas)
}

func (r *recordingStores) GetByUUID(_ context.Context, uuid string) (models.EpisodicNode, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	if r.getByUUIDFail != nil {
		if err := r.getByUUIDFail(uuid); err != nil {
			return models.EpisodicNode{}, err
		}
	}
	// The empty-UUID guard mirrors the driver's validation reject, so the
	// fake rejects an absent-but-empty UUID as input, not as not-found.
	if uuid == "" {
		return models.EpisodicNode{}, &grapherr.Error{
			Kind:   grapherr.KindValidation,
			Op:     "episode-get",
			Detail: "episode uuid must not be empty; supply a valid uuid or omit the field",
		}
	}
	episode, ok := r.episodes[uuid]
	if !ok {
		return models.EpisodicNode{}, &grapherr.Error{
			Kind: grapherr.KindQuery,
			Op:   "episode-get",
			Detail: fmt.Sprintf(
				"episode node %s not found; it may have been deleted. Verify the identifier and retry, or list by group ID to see what remains",
				uuid),
			Cause: driver.ErrNotFound,
		}
	}
	return episode, nil
}

func (r *recordingStores) GetByUUIDs(_ context.Context, uuids []string) ([]models.EpisodicNode, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []models.EpisodicNode
	for _, uuid := range uuids {
		if episode, ok := r.episodes[uuid]; ok {
			out = append(out, episode)
		}
	}
	return out, nil
}

func (r *recordingStores) SaveBatch(_ context.Context, episodes []models.EpisodicNode) error {
	r.record("episode")
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, episode := range episodes {
		r.episodes[episode.UUID] = episode
	}
	return nil
}

func (r *recordingStores) SaveEntityNodes(_ context.Context, nodes []models.EntityNode) error {
	r.record("entity")
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, node := range nodes {
		r.entities[node.UUID] = node
	}
	return nil
}

func (r *recordingStores) GetEntityNodesByUUIDs(_ context.Context, uuids []string) ([]models.EntityNode, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []models.EntityNode
	for _, uuid := range uuids {
		if node, ok := r.entities[uuid]; ok {
			out = append(out, node)
		}
	}
	return out, nil
}

func (r *recordingStores) SaveEntityEdgeBatch(_ context.Context, edges []models.EntityEdge) error {
	r.record("relates")
	r.mu.Lock()
	defer r.mu.Unlock()
	for _, edge := range edges {
		r.edges[edge.UUID] = edge
	}
	return nil
}

func (r *recordingStores) SaveMentionsBatch(_ context.Context, edges []models.MentionsEdge) error {
	r.record("mentions")
	r.mu.Lock()
	defer r.mu.Unlock()
	r.mentions = append(r.mentions, edges...)
	return nil
}

func (r *recordingStores) SaveNextEpisodeBatch(_ context.Context, edges []models.NextEpisodeEdge) error {
	r.record("next-episode")
	r.mu.Lock()
	defer r.mu.Unlock()
	r.nextEdges = append(r.nextEdges, edges...)
	return nil
}

func (r *recordingStores) SaveHasEpisodeBatch(_ context.Context, edges []models.HasEpisodeEdge) error {
	r.record("has-episode")
	r.mu.Lock()
	defer r.mu.Unlock()
	r.hasEdges = append(r.hasEdges, edges...)
	return nil
}

// SaveEpisodeGetOrUpdate mirrors the store primitive: the stored episode's
// name and content win; only the entity-edge list moves forward.
func (r *recordingStores) SaveEpisodeGetOrUpdate(_ context.Context, episode models.EpisodicNode) (models.EpisodicNode, error) {
	r.mu.Lock()
	stored, found := r.episodes[episode.UUID]
	r.mu.Unlock()
	effective := episode
	if found {
		stored.EntityEdges = episode.EntityEdges
		effective = stored
	}
	r.record("episode")
	r.mu.Lock()
	r.episodes[effective.UUID] = effective
	r.mu.Unlock()
	return effective, nil
}

func (r *recordingStores) GetEntityEdgeByUUIDs(_ context.Context, uuids []string) ([]models.EntityEdge, error) {
	r.mu.Lock()
	defer r.mu.Unlock()
	var out []models.EntityEdge
	for _, uuid := range uuids {
		if edge, ok := r.edges[uuid]; ok {
			out = append(out, edge)
		}
	}
	return out, nil
}

func (r *recordingStores) SaveSaga(_ context.Context, saga models.SagaNode) error {
	r.record("saga")
	r.mu.Lock()
	defer r.mu.Unlock()
	r.sagas[saga.Name] = saga
	return nil
}

type priorEpisodeCall struct {
	Reference time.Time
	Source    models.SourceKind
	Limit     int
}

// fakeQueries scripts the store lookups beyond repository CRUD.
type fakeQueries struct {
	mu             sync.Mutex
	priorCalls     []priorEpisodeCall
	priorResult    []models.EpisodicNode
	nameCandidates map[string][]models.EntityNode // normalized name -> candidates
	similarity     func(vector []float32) []models.EntityNode
	sagasByName    map[string]models.SagaNode
	sagaPrev       map[string]string // saga uuid -> previous episode uuid
}

func (f *fakeQueries) PriorEpisodes(_ context.Context, reference time.Time, source models.SourceKind, limit int) ([]models.EpisodicNode, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.priorCalls = append(f.priorCalls, priorEpisodeCall{Reference: reference, Source: source, Limit: limit})
	return slices.Clone(f.priorResult), nil
}

func (f *fakeQueries) NodesByNames(_ context.Context, names []string) ([]models.EntityNode, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	var out []models.EntityNode
	for _, name := range names {
		out = append(out, f.nameCandidates[normalizeNameExact(name)]...)
	}
	return out, nil
}

func (f *fakeQueries) NodeSimilarity(_ context.Context, vector []float32, _ int, _ float64) ([]models.EntityNode, error) {
	if f.similarity == nil {
		return nil, nil
	}
	return f.similarity(vector), nil
}

func (f *fakeQueries) SagaByName(_ context.Context, name string) (models.SagaNode, bool, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	saga, ok := f.sagasByName[name]
	return saga, ok, nil
}

func (f *fakeQueries) SagaPreviousEpisode(_ context.Context, sagaUUID, _ string) (string, bool, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	uuid, ok := f.sagaPrev[sagaUUID]
	return uuid, ok, nil
}

func (f *fakeQueries) priorCallLog() []priorEpisodeCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	return slices.Clone(f.priorCalls)
}

type scriptedEnv struct {
	t          *testing.T
	g          *GraphMemory
	llm        *scriptedLLM
	emb        embedder.Embedder // usually *fakeEmbedder; bulk tests wrap it
	store      *recordingStores
	queries    *fakeQueries
	helpers    scriptedHelperOps // episode maintenance, incident read and kind-restricted deletes over the shared store
	searcher   *fakeSearcher
	uuids      *sequenceUUIDs
	root       *driver.Root
	commQ      *fakeCommunityQueries // community store-lookup fakes (see communities_test.go)
	commStores *fakeCommunityStores  // community write fakes
}

type envOption func(*scriptedEnv)

func withConfig(mutate func(*Config)) envOption {
	return func(env *scriptedEnv) {
		cfg := env.baseConfig()
		mutate(cfg)
		env.rebuild(*cfg)
	}
}

// baseConfig is the default scenario configuration; rebuild reinstantiates
// the orchestrator after an option mutated it.
func (env *scriptedEnv) baseConfig() *Config {
	return &Config{
		GroupID:                testGroupID,
		StoreRawEpisodeContent: true,
		Clock:                  fixedClock{at: time.Date(2026, 3, 1, 12, 0, 0, 0, time.UTC)},
		UUIDs:                  env.uuids,
	}
}

func (env *scriptedEnv) rebuild(cfg Config) {
	env.t.Helper()
	g, err := New(falkorStorageFor(env.root), env.llm, env.emb, nil, cfg)
	if err != nil {
		env.t.Fatalf("New: %v", err)
	}
	env.wire(g)
	env.g = g
}

func (env *scriptedEnv) wire(g *GraphMemory) {
	g.bindScope = env.scopedOps
}

// scriptedScopeSearchers serves the scripted edge searcher for every
// scope, the seam the edge-resolution and dedupe paths consume.
type scriptedScopeSearchers struct{ searcher search.Searcher }

func (s scriptedScopeSearchers) Searchers([]string) (search.ScopeSearcherSet, error) {
	return search.ScopeSearcherSet{Edge: s.searcher}, nil
}

// scopedOps assembles the scripted operation set of one scope. The
// contracts carry no group, so the binding supplies the resolved group to
// the fakes that filter or record by it.
func (env *scriptedEnv) scopedOps(groupID *string) scopedStorage {
	group := resolveGroupScopeValue(groupID).GroupID
	return scopedStorage{
		episodes:    env.store,
		entities:    nodeRepoAdapter{env.store},
		edges:       env.store,
		sagas:       sagaRepoAdapter{env.store},
		communities: env.commStores,
		memberships: env.commStores,
		queries:     env.queries,
		helpers:     scopedHelpers{groupScopedHelpers: env.helpers, group: group},
		removal:     scopedRemovalHelpers{groupScopedRemoval: env.helpers, group: group},
		deletion:    scopedDeletion{scriptedHelperOps: env.helpers, group: group},
		community:   scopedCommunityQueries{fakeCommunityQueries: env.commQ, group: group, key: env.root.View(groupID).GraphKey()},
		searchers:   scriptedScopeSearchers{searcher: env.searcher},
	}
}

// wrapOps layers an override over the wired operation set of every scope.
func (env *scriptedEnv) wrapOps(wrap func(scopedStorage) scopedStorage) {
	base := env.g.bindScope
	env.g.bindScope = func(groupID *string) scopedStorage {
		return wrap(base(groupID))
	}
}

// wrapOpsGrouped is wrapOps for overrides that also need the bound group,
// such as recording which graph key a scope routes to.
func (env *scriptedEnv) wrapOpsGrouped(wrap func(groupID *string, b scopedStorage) scopedStorage) {
	base := env.g.bindScope
	env.g.bindScope = func(groupID *string) scopedStorage {
		return wrap(groupID, base(groupID))
	}
}

// boundFor resolves one group's binding exactly as the orchestrator does,
// so a scenario drives the same storage value the public operation would.
func boundFor(t *testing.T, env *scriptedEnv, groupID string) boundStorage {
	t.Helper()
	bound, err := env.g.bound(t.Context(), &groupID)
	if err != nil {
		t.Fatalf("bind group %q: %v", groupID, err)
	}
	return bound
}

// nodeRepoAdapter and sagaRepoAdapter widen the recorder to the exact
// interface shapes the pipeline consumes.
type nodeRepoAdapter struct{ r *recordingStores }

func (a nodeRepoAdapter) SaveBatch(ctx context.Context, nodes []models.EntityNode) error {
	return a.r.SaveEntityNodes(ctx, nodes)
}
func (a nodeRepoAdapter) GetByUUIDs(ctx context.Context, uuids []string) ([]models.EntityNode, error) {
	return a.r.GetEntityNodesByUUIDs(ctx, uuids)
}

type sagaRepoAdapter struct{ r *recordingStores }

func (a sagaRepoAdapter) Save(ctx context.Context, saga models.SagaNode) error {
	return a.r.SaveSaga(ctx, saga)
}

// corpusResponse loads one committed corpus case and returns its input
// (or response, for the attributes corpus) serialized back to JSON, the
// scripted response text. Inputs may be objects or raw strings; negative
// parser-fixture cases carry strings.
func corpusResponse(t *testing.T, file, caseID string) string {
	t.Helper()
	data, err := os.ReadFile(file)
	if err != nil {
		t.Fatalf("read corpus %s: %v", file, err)
	}
	var parsed struct {
		Cases []struct {
			ID       string          `json:"id"`
			Input    json.RawMessage `json:"input"`
			Response json.RawMessage `json:"response"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(data, &parsed); err != nil {
		t.Fatalf("parse corpus %s: %v", file, err)
	}
	for _, c := range parsed.Cases {
		if c.ID != caseID {
			continue
		}
		if len(c.Input) > 0 {
			return string(c.Input)
		}
		if len(c.Response) > 0 {
			return string(c.Response)
		}
		t.Fatalf("corpus case %q in %s carries neither input nor response", caseID, file)
	}
	t.Fatalf("corpus case %q not found in %s", caseID, file)
	return ""
}

const corpusModels = "testdata/parity/extraction/response_models.json"
const corpusAttrs = "testdata/parity/extraction/attributes.json"

// newScriptedEnv builds the default add_two_stage-shaped scenario: node
// and edge extraction from the parity corpus, no store candidates, no
// search hits.
func newScriptedEnv(t *testing.T, opts ...envOption) *scriptedEnv {
	t.Helper()
	root, err := driver.New(driver.Config{
		Addr:            "unused-local",
		VectorDimension: 4,
		Metric:          "cosine",
		ConnectTimeout:  time.Second,
		ReadTimeout:     time.Second,
		WriteTimeout:    time.Second,
		QueryTimeout:    time.Second,
	})
	if err != nil {
		t.Fatalf("driver.New: %v", err)
	}
	t.Cleanup(func() { _ = root.Close() })

	store := newRecordingStores()
	env := &scriptedEnv{
		t:    t,
		root: root,
		llm: &scriptedLLM{responses: map[string]string{
			"ExtractedEntities":  corpusResponse(t, corpusModels, "nodes_valid"),
			"ExtractedEdges":     corpusResponse(t, corpusModels, "edges_valid"),
			"EdgeTimestamps":     corpusResponse(t, corpusModels, "ts_naive"),
			"NodeResolutions":    corpusResponse(t, corpusModels, "dedupe_nodes_no_duplicates"),
			"EdgeDuplicate":      corpusResponse(t, corpusModels, "dedupe_edges_none"),
			"SummarizedEntities": corpusResponse(t, corpusModels, "summaries_valid"),
		}},
		emb:        &fakeEmbedder{},
		store:      store,
		queries:    &fakeQueries{nameCandidates: map[string][]models.EntityNode{}, sagasByName: map[string]models.SagaNode{}, sagaPrev: map[string]string{}},
		helpers:    newFakeEpisodeHelpers(store),
		commQ:      newFakeCommunityQueries(),
		commStores: newFakeCommunityStores(),
		uuids:      &sequenceUUIDs{},
	}
	env.searcher = &fakeSearcher{}
	env.rebuild(*env.baseConfig())
	for _, opt := range opts {
		opt(env)
	}
	return env
}

func (env *scriptedEnv) request() AddEpisodeRequest {
	reference := time.Date(2026, 2, 1, 8, 30, 0, 123456000, time.UTC)
	return AddEpisodeRequest{
		Name:              "episode-1",
		Content:           "Lin: I parked my bicycle at Vondelpark last Tuesday.",
		Source:            models.SourceMessage,
		SourceDescription: "fixture conversation",
		ReferenceTime:     &reference,
	}
}

func (env *scriptedEnv) add() (*AddEpisodeResult, error) {
	return env.g.AddEpisode(env.t.Context(), env.request())
}

func requireNoError(t *testing.T, err error) {
	t.Helper()
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
}

func TestAddEpisodeStepOrder(t *testing.T) {
	t.Parallel()

	t.Run("two_stage_default", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		res, err := env.add()
		requireNoError(t, err)
		got := env.llm.schemaOrder()
		want := []string{"ExtractedEntities", "ExtractedEdges"}
		if !slices.Equal(got, want) {
			t.Fatalf("LLM call order = %v, want %v", got, want)
		}
		if len(res.Nodes) != 4 {
			t.Fatalf("nodes = %d (Lin, Tomas plus two materialized endpoints), want 4", len(res.Nodes))
		}
		if len(res.Edges) != 2 {
			t.Fatalf("edges = %d, want 2", len(res.Edges))
		}
	})

	t.Run("timestamps_attributes_summaries", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t, withConfig(func(c *Config) {
			c.CustomEntityTypes = map[string][]models.FieldDescriptor{
				"Person": {{Name: "sector", Type: models.FieldString}},
			}
		}))
		env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[
			{"name":"Lin Zhao","entity_type_id":0,"episode_indices":[0]},
			{"name":"Tomás Janssen","entity_type_id":1,"episode_indices":[0]},
			{"name":"Vondelpark","entity_type_id":0,"episode_indices":[0]}]}`
		// One edge without extracted bounds (timestamp prompt fires) whose
		// endpoints leave Tomás fact-free (summary prompt fires).
		env.llm.responses["ExtractedEdges"] = `{"edges":[
			{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin Zhao parked her bicycle at Vondelpark","episode_indices":[0]}]}`
		env.llm.responses["Person"] = `{"sector":"cycling"}`
		env.llm.responses["SummarizedEntities"] = `{"summaries":[{"name":"Tomás Janssen","summary":"Neighbor of Lin Zhao."}]}`

		_, err := env.add()
		requireNoError(t, err)
		got := env.llm.schemaOrder()
		want := []string{"ExtractedEntities", "ExtractedEdges", "EdgeTimestamps", "Person", "SummarizedEntities"}
		if !slices.Equal(got, want) {
			t.Fatalf("LLM call order = %v, want %v", got, want)
		}
	})

	t.Run("zero_nodes_zero_mentions", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[]}`
		env.llm.responses["ExtractedEdges"] = `{"edges":[]}`
		res, err := env.add()
		requireNoError(t, err)
		if len(res.Nodes) != 0 || len(res.Edges) != 0 {
			t.Fatalf("zero-extraction produced nodes=%d edges=%d, want 0/0", len(res.Nodes), len(res.Edges))
		}
		if len(res.EpisodicEdges) != 0 {
			t.Fatalf("zero nodes produced %d MENTIONS edges, want 0", len(res.EpisodicEdges))
		}
		if mentions := env.store.savedMentions(); len(mentions) != 0 {
			t.Fatalf("zero nodes persisted %d MENTIONS edges, want 0", len(mentions))
		}
	})

	t.Run("reference_time_required", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		req := env.request()
		req.ReferenceTime = nil
		_, err := env.g.AddEpisode(t.Context(), req)
		if err == nil {
			t.Fatal("nil ReferenceTime must fail")
		}
		ge, ok := errors.AsType[*grapherr.Error](err)
		if !ok || ge.Kind != grapherr.KindValidation {
			t.Fatalf("nil ReferenceTime error kind = %+v, want Validation", err)
		}
		if !strings.Contains(err.Error(), "ReferenceTime") {
			t.Fatalf("error must name the parameter: %v", err)
		}
		if got := env.llm.schemaOrder(); len(got) != 0 {
			t.Fatalf("rejected call reached the LLM: %v", got)
		}
	})
}

func TestAddEpisodePriorContextWindow10(t *testing.T) {
	t.Parallel()

	t.Run("window_default", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		_, err := env.add()
		requireNoError(t, err)
		calls := env.queries.priorCallLog()
		if len(calls) != 1 {
			t.Fatalf("prior-episode queries = %d, want 1", len(calls))
		}
		if calls[0].Limit != 10 {
			t.Fatalf("window limit = %d, want 10", calls[0].Limit)
		}
		if calls[0].Source != models.SourceMessage {
			t.Fatalf("window source filter = %q, want the request source", calls[0].Source)
		}
	})

	t.Run("explicit_previous_uuids", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		requireNoError(t, env.store.SaveBatch(t.Context(), []models.EpisodicNode{{
			UUID: "aaaa0000-0000-4000-8000-00000000000a",
			Name: "episode-0", GroupID: testGroupID, Source: models.SourceMessage,
			Content: "earlier turn", ValidAt: time.Date(2026, 1, 15, 10, 0, 0, 0, time.UTC),
			CreatedAt: time.Date(2026, 1, 15, 10, 0, 0, 0, time.UTC),
		}}))
		req := env.request()
		req.PreviousEpisodeUUIDs = []string{"aaaa0000-0000-4000-8000-00000000000a"}
		_, err := env.g.AddEpisode(t.Context(), req)
		requireNoError(t, err)
		if calls := env.queries.priorCallLog(); len(calls) != 0 {
			t.Fatalf("explicit previous UUIDs still ran the window query %d times", len(calls))
		}
		if got := env.llm.callList(); len(got) == 0 || !strings.Contains(got[0].Schema, "ExtractedEntities") {
			t.Fatalf("extraction did not run: %v", got)
		}
	})
}

func TestAddEpisodeReAddGetOrUpdate(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)

	first, err := env.add()
	requireNoError(t, err)
	storedEdges := first.Episode.EntityEdges
	if len(storedEdges) != 2 {
		t.Fatalf("first add entity_edges = %d, want 2", len(storedEdges))
	}
	firstMentions := env.store.savedMentions()
	if len(firstMentions) != 4 {
		t.Fatalf("first add MENTIONS = %d, want 4", len(firstMentions))
	}

	// Re-add: caller name and content are discarded, entity_edges are
	// replaced, fresh MENTIONS UUIDs are created.
	env.llm.responses["ExtractedEdges"] = `{"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin Zhao parked her bicycle at Vondelpark","episode_indices":[0]}]}`
	req := env.request()
	req.EpisodeUUID = &first.Episode.UUID
	req.Name = "caller-renamed"
	req.Content = "caller-rewritten content"
	second, err := env.g.AddEpisode(t.Context(), req)
	requireNoError(t, err)

	if second.Episode.Name == "caller-renamed" || second.Episode.Content == "caller-rewritten content" {
		t.Fatalf("re-add adopted caller name/content: %+v", second.Episode)
	}
	if second.Episode.Name != first.Episode.Name {
		t.Fatalf("re-add name = %q, want stored %q", second.Episode.Name, first.Episode.Name)
	}
	if len(second.Episode.EntityEdges) != 1 || second.Episode.EntityEdges[0] != second.Edges[0].UUID {
		t.Fatalf("re-add entity_edges = %v, want exactly the new extraction's single edge %s", second.Episode.EntityEdges, second.Edges[0].UUID)
	}
	if slices.Equal(second.Episode.EntityEdges, storedEdges) {
		t.Fatalf("re-add kept the old entity_edges %v; they must be replaced", storedEdges)
	}
	secondMentions := env.store.savedMentions()
	if len(secondMentions) != 4+3 {
		t.Fatalf("re-add MENTIONS total = %d, want 4 first add + 3 fresh (extraction now yields 3 nodes)", len(secondMentions))
	}
	for _, fresh := range secondMentions[4:] {
		for _, old := range firstMentions {
			if fresh.UUID == old.UUID {
				t.Fatalf("re-add reused MENTIONS UUID %s; fresh UUIDs are required", fresh.UUID)
			}
		}
	}
	stored, ok := env.store.getEpisode(first.Episode.UUID)
	if !ok {
		t.Fatal("re-add lost the stored episode")
	}
	if !slices.Equal(stored.EntityEdges, second.Episode.EntityEdges) {
		t.Fatalf("stored entity_edges %v differ from returned %v", stored.EntityEdges, second.Episode.EntityEdges)
	}
}

func TestAddEpisodeSuppliedUUIDGetOrCreate(t *testing.T) {
	t.Parallel()

	t.Run("absent_uuid_creates_with_caller_uuid", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		supplied := "eeee0000-0000-4000-8000-00000000000e"
		req := env.request()
		req.EpisodeUUID = &supplied
		res, err := env.g.AddEpisode(t.Context(), req)
		requireNoError(t, err)
		if res.Episode.UUID != supplied {
			t.Fatalf("episode UUID = %q, want the caller's %q unchanged", res.Episode.UUID, supplied)
		}
		stored, ok := env.store.getEpisode(supplied)
		if !ok {
			t.Fatal("the created episode was not persisted under the caller's UUID")
		}
		if stored.Name != req.Name || stored.Content != req.Content {
			t.Fatalf("created episode stored name/content = %q/%q, want the caller's %q/%q",
				stored.Name, stored.Content, req.Name, req.Content)
		}
		for _, mentions := range env.store.savedMentions() {
			if mentions.SourceNodeUUID != supplied {
				t.Fatalf("mentions edge references %q, want the caller's episode UUID", mentions.SourceNodeUUID)
			}
		}
	})

	t.Run("existing_uuid_still_re_adds", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		first, err := env.add()
		requireNoError(t, err)
		firstMentions := len(env.store.savedMentions())

		req := env.request()
		req.EpisodeUUID = &first.Episode.UUID
		req.Name = "caller-renamed"
		req.Content = "caller-rewritten content"
		second, err := env.g.AddEpisode(t.Context(), req)
		requireNoError(t, err)
		if second.Episode.Name == "caller-renamed" || second.Episode.Content == "caller-rewritten content" {
			t.Fatalf("existing UUID re-add adopted caller name/content: %+v", second.Episode)
		}
		if second.Episode.UUID != first.Episode.UUID {
			t.Fatalf("re-add UUID = %q, want the stored %q", second.Episode.UUID, first.Episode.UUID)
		}
		if got := len(env.store.savedMentions()); got <= firstMentions {
			t.Fatalf("re-add MENTIONS total = %d, want fresh edges beyond the first add's %d", got, firstMentions)
		}
	})

	t.Run("empty_supplied_uuid_is_validation_error", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		empty := ""
		req := env.request()
		req.EpisodeUUID = &empty
		_, err := env.g.AddEpisode(t.Context(), req)
		if err == nil {
			t.Fatal("empty supplied UUID must fail")
		}
		graphErr, ok := errors.AsType[*grapherr.Error](err)
		if !ok || graphErr.Kind != grapherr.KindValidation {
			t.Fatalf("empty supplied UUID must be Validation kind, got %v", err)
		}
		if got := env.store.writeOrder(); len(got) != 0 {
			t.Fatalf("empty supplied UUID must dispatch no writes, got %v", got)
		}
	})

	t.Run("read_failure_propagates_not_creates", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		env.store.getByUUIDFail = func(string) error {
			return &grapherr.Error{
				Kind:   grapherr.KindQuery,
				Op:     "episode-get",
				Detail: "scripted read failure",
				Cause:  errors.New("connection refused"),
			}
		}
		supplied := "eeee0000-0000-4000-8000-00000000000e"
		req := env.request()
		req.EpisodeUUID = &supplied
		_, err := env.g.AddEpisode(t.Context(), req)
		if err == nil {
			t.Fatal("a failed read must propagate, not create")
		}
		graphErr, ok := errors.AsType[*grapherr.Error](err)
		if !ok || graphErr.Kind != grapherr.KindQuery || graphErr.Detail != "scripted read failure" {
			t.Fatalf("the read failure must surface unchanged, got %v", err)
		}
		if got := env.store.writeOrder(); len(got) != 0 {
			t.Fatalf("a failed read must dispatch no writes, got %v", got)
		}
		if _, exists := env.store.getEpisode(supplied); exists {
			t.Fatal("a failed read must not create the episode")
		}
	})
}

func TestAddEpisodeSelfLoopRule(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	existing := models.EntityNode{
		UUID: "cccc0000-0000-4000-8000-00000000000c", GroupID: testGroupID,
		Name: "Lin Zhao", Labels: []string{"Entity"},
		CreatedAt: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC),
	}
	// "Lin Zhao" resolves through its exact-name candidate; "Lin Z." only
	// through the semantic candidates, escalating to the LLM dedupe.
	env.queries.nameCandidates[normalizeNameExact("Lin Zhao")] = []models.EntityNode{existing}
	env.queries.similarity = func([]float32) []models.EntityNode { return []models.EntityNode{existing} }
	env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[
		{"name":"Lin Zhao","entity_type_id":0,"episode_indices":[0]},
		{"name":"Lin Z.","entity_type_id":0,"episode_indices":[0]}]}`
	// Two distinct extracted endpoints collapse onto one resolved node
	// (dropped), plus one edge extracted self-referencing from the start
	// (kept).
	env.llm.responses["ExtractedEdges"] = `{"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Lin Z.","relation_type":"KNOWS","fact":"Lin Zhao knows Lin Z.","episode_indices":[0]},
		{"source_entity_name":"Lin Zhao","target_entity_name":"Lin Zhao","relation_type":"RIDES","fact":"Lin Zhao rides a bicycle","episode_indices":[0]}]}`
	// The dedupe prompt carries only the unresolved node, as relative id 0.
	env.llm.responses["NodeResolutions"] = `{"entity_resolutions":[
		{"id":0,"name":"Lin Z.","duplicate_candidate_id":0}]}`

	res, err := env.add()
	requireNoError(t, err)
	if len(res.Edges) != 1 {
		t.Fatalf("edges = %d, want only the extracted self-loop", len(res.Edges))
	}
	kept := res.Edges[0]
	if kept.SourceNodeUUID != existing.UUID || kept.TargetNodeUUID != existing.UUID {
		t.Fatalf("kept edge endpoints = %s/%s, want the resolved node on both", kept.SourceNodeUUID, kept.TargetNodeUUID)
	}
	if kept.Fact != "Lin Zhao rides a bicycle" {
		t.Fatalf("kept edge fact = %q, want the extracted self-referencing fact", kept.Fact)
	}
}

func TestAddEpisodeInvalidatedEdgeClassification(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[
		{"name":"Lin Zhao","entity_type_id":0,"episode_indices":[0]},
		{"name":"Vondelpark","entity_type_id":0,"episode_indices":[0]}]}`
	env.llm.responses["ExtractedEdges"] = `{"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin Zhao parks her bicycle at Vondelpark","valid_at":"2026-02-10T00:00:00Z","episode_indices":[0]}]}`

	sourceUUID := "cccc0000-0000-4000-8000-00000000000c"
	targetUUID := "dddd0000-0000-4000-8000-00000000000d"
	janFirst := time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC)
	existingEdge := models.EntityEdge{
		UUID: "eeee0000-0000-4000-8000-00000000000e", GroupID: testGroupID,
		SourceNodeUUID: sourceUUID, TargetNodeUUID: targetUUID,
		Name: "PARKED_AT", Fact: "Lin Zhao parked her bicycle at Vondelpark",
		Episodes:  []string{"aaaa0000-0000-4000-8000-00000000000a"},
		ValidAt:   &janFirst,
		CreatedAt: janFirst,
	}
	env.store.edges[existingEdge.UUID] = existingEdge
	env.searcher.candidates = func(_ search.Method, _ search.Query, hasEndpointFilter bool) ([]search.Candidate, error) {
		// The pair-filtered search finds nothing (no duplicate); the
		// unfiltered search surfaces the old fact as an invalidation
		// candidate.
		if hasEndpointFilter {
			return nil, nil
		}
		return []search.Candidate{{UUID: existingEdge.UUID, Score: 0.9}}, nil
	}
	// The old fact is the only invalidation candidate: continuous idx 0.
	env.llm.responses["EdgeDuplicate"] = `{"duplicate_facts":[],"contradicted_facts":[0]}`

	res, err := env.add()
	requireNoError(t, err)
	if len(res.Edges) != 2 {
		t.Fatalf("edges = %d, want resolved + invalidated", len(res.Edges))
	}
	var invalidated []models.EntityEdge
	for _, edge := range res.Edges {
		if edge.UUID == existingEdge.UUID {
			invalidated = append(invalidated, edge)
		}
	}
	if len(invalidated) != 1 {
		t.Fatalf("invalidated edge %s missing from the result", existingEdge.UUID)
	}
	got := invalidated[0]
	if got.InvalidAt == nil || !got.InvalidAt.Equal(time.Date(2026, 2, 10, 0, 0, 0, 0, time.UTC)) {
		t.Fatalf("invalidated edge invalid_at = %v, want the new edge's start", got.InvalidAt)
	}
	if got.ExpiredAt == nil {
		t.Fatal("invalidated edge must be expired")
	}
	saved := false
	for _, edge := range env.store.savedEdges() {
		if edge.UUID == existingEdge.UUID && edge.ExpiredAt != nil {
			saved = true
		}
	}
	if !saved {
		t.Fatal("the invalidated edge was not persisted with its new bounds")
	}
}

func TestAddEpisodePersistenceOrder(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	_, err := env.add()
	requireNoError(t, err)
	order := env.store.writeOrder()
	want := []string{"episode", "entity", "mentions", "relates"}
	if !slices.Equal(order, want) {
		t.Fatalf("persistence order = %v, want %v", order, want)
	}
}

func TestAddEpisodeBlankContentWhenRawDisabled(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t, withConfig(func(c *Config) {
		c.StoreRawEpisodeContent = false
	}))
	res, err := env.add()
	requireNoError(t, err)
	if res.Episode.Content != "" {
		t.Fatalf("returned episode content = %q, want blank", res.Episode.Content)
	}
	stored, ok := env.store.getEpisode(res.Episode.UUID)
	if !ok {
		t.Fatal("episode not persisted")
	}
	if stored.Content != "" {
		t.Fatalf("persisted episode content = %q, want blank", stored.Content)
	}
}

// TestAddEpisodeRawContentPersisted pins the raw-storage contract the
// single-writer flag governs: a first insert keeps the caller body, a re-add
// keeps the body already stored instead of adopting the caller's rewrite,
// and enabling storage never backfills a legacy blank row.
func TestAddEpisodeRawContentPersisted(t *testing.T) {
	t.Parallel()

	t.Run("first_insert_stores_the_caller_body", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t, withConfig(func(c *Config) {
			c.StoreRawEpisodeContent = true
		}))
		req := env.request()
		res, err := env.g.AddEpisode(t.Context(), req)
		requireNoError(t, err)
		if res.Episode.Content != req.Content {
			t.Fatalf("returned episode content = %q, want the caller body %q", res.Episode.Content, req.Content)
		}
		stored, ok := env.store.getEpisode(res.Episode.UUID)
		if !ok {
			t.Fatal("episode not persisted")
		}
		if stored.Content != req.Content {
			t.Fatalf("stored episode content = %q, want the caller body %q", stored.Content, req.Content)
		}
	})

	t.Run("re_add_keeps_the_stored_body", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		first, err := env.add()
		requireNoError(t, err)
		if first.Episode.Content == "" {
			t.Fatal("first insert stored no body; the re-add comparison would be blank against blank")
		}

		req := env.request()
		req.EpisodeUUID = &first.Episode.UUID
		req.Content = "caller rewrite that must not win"
		second, err := env.g.AddEpisode(t.Context(), req)
		requireNoError(t, err)

		if second.Episode.Content != first.Episode.Content {
			t.Fatalf("re-add content = %q, want the stored body %q", second.Episode.Content, first.Episode.Content)
		}
		stored, ok := env.store.getEpisode(first.Episode.UUID)
		if !ok {
			t.Fatal("re-add lost the stored episode")
		}
		if stored.Content != first.Episode.Content {
			t.Fatalf("stored content after re-add = %q, want the stored body %q", stored.Content, first.Episode.Content)
		}
	})

	t.Run("legacy_blank_body_stays_blank", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		legacy := models.EpisodicNode{
			UUID:              "aaaa0000-0000-4000-8000-00000000000b",
			Name:              "legacy-episode",
			Content:           "",
			GroupID:           testGroupID,
			Source:            models.SourceMessage,
			SourceDescription: "fixture conversation",
			ValidAt:           time.Date(2026, 1, 2, 8, 0, 0, 0, time.UTC),
			CreatedAt:         time.Date(2026, 1, 2, 8, 0, 0, 0, time.UTC),
		}
		requireNoError(t, env.store.SaveBatch(t.Context(), []models.EpisodicNode{legacy}))

		req := env.request()
		req.EpisodeUUID = &legacy.UUID
		req.Content = "content that must not be backfilled"
		res, err := env.g.AddEpisode(t.Context(), req)
		requireNoError(t, err)

		if res.Episode.Content != "" {
			t.Fatalf("re-added legacy episode returned content %q, want blank", res.Episode.Content)
		}
		stored, ok := env.store.getEpisode(legacy.UUID)
		if !ok {
			t.Fatal("legacy episode lost")
		}
		if stored.Content != "" {
			t.Fatalf("legacy episode content = %q after re-add, want blank", stored.Content)
		}
	})
}

func TestAddEpisodeSagaEdgesAndWatermarks(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t, withConfig(func(c *Config) {
		c.Saga = &SagaInput{Name: "amsterdam-trip"}
	}))
	first, err := env.add()
	requireNoError(t, err)

	saga, ok := env.store.saga("amsterdam-trip")
	if !ok {
		t.Fatal("saga node not created")
	}
	if saga.FirstEpisodeUUID != first.Episode.UUID || saga.LastEpisodeUUID != first.Episode.UUID {
		t.Fatalf("watermarks = %s/%s, want the first episode on both", saga.FirstEpisodeUUID, saga.LastEpisodeUUID)
	}
	if len(env.store.hasEdges) != 1 {
		t.Fatalf("HAS_EPISODE writes = %d, want 1", len(env.store.hasEdges))
	}
	if len(env.store.nextEdges) != 0 {
		t.Fatalf("first saga episode chained from %d predecessors, want 0", len(env.store.nextEdges))
	}

	// Second episode: the saga resolves by name and chains through
	// NEXT_EPISODE.
	env.queries.sagasByName["amsterdam-trip"] = saga
	env.queries.sagaPrev[saga.UUID] = first.Episode.UUID
	second, err := env.add()
	requireNoError(t, err)

	saga, ok = env.store.saga("amsterdam-trip")
	if !ok {
		t.Fatal("saga node lost")
	}
	if saga.FirstEpisodeUUID != first.Episode.UUID {
		t.Fatalf("first watermark moved to %s", saga.FirstEpisodeUUID)
	}
	if saga.LastEpisodeUUID != second.Episode.UUID {
		t.Fatalf("last watermark = %s, want %s", saga.LastEpisodeUUID, second.Episode.UUID)
	}
	if len(env.store.nextEdges) != 1 || env.store.nextEdges[0].SourceNodeUUID != first.Episode.UUID || env.store.nextEdges[0].TargetNodeUUID != second.Episode.UUID {
		t.Fatalf("NEXT_EPISODE chain = %+v, want first -> second", env.store.nextEdges)
	}
	if env.store.sagaCount() != 1 {
		t.Fatalf("saga count = %d, want the single get-or-created saga", env.store.sagaCount())
	}
}

func TestAddEpisodeUpdateCommunitiesDefaultFalse(t *testing.T) {
	t.Parallel()

	t.Run("default_off", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		res, err := env.add()
		requireNoError(t, err)
		if len(res.Communities) != 0 || len(res.CommunityEdges) != 0 {
			t.Fatalf("default add returned communities = %d/%d, want 0/0", len(res.Communities), len(res.CommunityEdges))
		}
	})

	t.Run("flag_without_seam_stays_empty", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		req := env.request()
		on := true
		req.UpdateCommunities = &on
		res, err := env.g.AddEpisode(t.Context(), req)
		requireNoError(t, err)
		if len(res.Communities) != 0 || len(res.CommunityEdges) != 0 {
			t.Fatalf("community update without the wiring returned %d/%d, want 0/0", len(res.Communities), len(res.CommunityEdges))
		}
	})

	t.Run("seam_receives_episode_and_nodes", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		var gotEpisode string
		var gotNodes int
		env.g.updateCommunities = func(_ context.Context, _ boundStorage, episode *models.EpisodicNode, nodes []models.EntityNode) ([]models.CommunityNode, []models.CommunityMembershipEdge, error) {
			gotEpisode = episode.UUID
			gotNodes = len(nodes)
			return []models.CommunityNode{{UUID: "comm-1", GroupID: testGroupID}},
				[]models.CommunityMembershipEdge{{UUID: "memb-1", GroupID: testGroupID}}, nil
		}
		req := env.request()
		on := true
		req.UpdateCommunities = &on
		res, err := env.g.AddEpisode(t.Context(), req)
		requireNoError(t, err)
		if gotEpisode != res.Episode.UUID {
			t.Fatalf("seam episode = %s, want %s", gotEpisode, res.Episode.UUID)
		}
		if gotNodes != len(res.Nodes) {
			t.Fatalf("seam nodes = %d, want %d", gotNodes, len(res.Nodes))
		}
		if len(res.Communities) != 1 || len(res.CommunityEdges) != 1 {
			t.Fatalf("community results = %d/%d, want the seam's 1/1", len(res.Communities), len(res.CommunityEdges))
		}
	})
}

func TestAddEpisodeTierRoutingAtCallSites(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t, withConfig(func(c *Config) {
		c.CustomEntityTypes = map[string][]models.FieldDescriptor{
			"Person": {{Name: "sector", Type: models.FieldString}},
		}
	}))
	env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[
		{"name":"Lin Zhao","entity_type_id":0,"episode_indices":[0]},
		{"name":"Tomás Janssen","entity_type_id":1,"episode_indices":[0]},
		{"name":"Vondelpark","entity_type_id":0,"episode_indices":[0]}]}`
	env.llm.responses["ExtractedEdges"] = `{"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin Zhao parked her bicycle at Vondelpark","episode_indices":[0]}]}`
	env.llm.responses["Person"] = `{"sector":"cycling"}`
	env.llm.responses["SummarizedEntities"] = `{"summaries":[{"name":"Tomás Janssen","summary":"Neighbor of Lin Zhao."}]}`

	_, err := env.add()
	requireNoError(t, err)
	calls := env.llm.callList()
	wantTiers := map[string]llm.Tier{
		"ExtractedEntities":  llm.TierDefault,
		"ExtractedEdges":     llm.TierDefault,
		"EdgeTimestamps":     llm.TierSmall,
		"Person":             llm.TierSmall, // node attributes
		"SummarizedEntities": llm.TierSmall, // node batch summaries
	}
	for _, call := range calls {
		want, ok := wantTiers[call.Schema]
		if !ok {
			t.Fatalf("unexpected schema %q in %v", call.Schema, calls)
		}
		if call.Tier != want {
			t.Fatalf("schema %q served by tier %d, want %d", call.Schema, call.Tier, want)
		}
	}
	for schema := range wantTiers {
		found := false
		for _, call := range calls {
			if call.Schema == schema {
				found = true
			}
		}
		if !found {
			t.Fatalf("schema %q never called: %v", schema, calls)
		}
	}
	// Edge dedupe routing: drive one call through the invalidation path.
	env2 := newScriptedEnv(t)
	env2.llm.responses["ExtractedEntities"] = `{"extracted_entities":[{"name":"Lin Zhao","entity_type_id":0,"episode_indices":[0]}]}`
	env2.llm.responses["ExtractedEdges"] = `{"edges":[{"source_entity_name":"Lin Zhao","target_entity_name":"Lin Zhao","relation_type":"RIDES","fact":"Lin Zhao rides a bicycle","episode_indices":[0]}]}`
	old := models.EntityEdge{
		UUID: "eeee0000-0000-4000-8000-00000000000e", GroupID: testGroupID,
		SourceNodeUUID: "cccc0000-0000-4000-8000-00000000000c",
		TargetNodeUUID: "dddd0000-0000-4000-8000-00000000000d",
		Name:           "RELATES_TO", Fact: "something else", CreatedAt: time.Now(),
	}
	env2.store.edges[old.UUID] = old
	env2.searcher.candidates = func(_ search.Method, _ search.Query, hasEndpointFilter bool) ([]search.Candidate, error) {
		if hasEndpointFilter {
			return nil, nil
		}
		return []search.Candidate{{UUID: old.UUID}}, nil
	}
	if _, err := env2.add(); err != nil {
		t.Fatalf("add: %v", err)
	}
	var dedupeTier *llm.Tier
	for _, call := range env2.llm.callList() {
		if call.Schema == "EdgeDuplicate" {
			tier := call.Tier
			dedupeTier = &tier
		}
	}
	if dedupeTier == nil || *dedupeTier != llm.TierSmall {
		t.Fatalf("edge dedupe tier = %v, want small", dedupeTier)
	}
}

func TestAddEpisodeFanOutBoundedPerSite(t *testing.T) {
	t.Parallel()

	// Twelve edges whose dedupe all hit the LLM: the per-edge fan-out
	// high-water must stay at the configured bound.
	const bound = 5
	env := newScriptedEnv(t, withConfig(func(c *Config) {
		c.MaxCoroutines = bound
	}))
	var edgeJSON strings.Builder
	edgeJSON.WriteString(`{"edges":[`)
	for i := range 12 {
		if i > 0 {
			edgeJSON.WriteString(",")
		}
		fmt.Fprintf(&edgeJSON,
			`{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark %d","relation_type":"RELATES_TO","fact":"fact number %d","episode_indices":[0]}`, i, i)
	}
	edgeJSON.WriteString(`]}`)
	env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[{"name":"Lin Zhao","entity_type_id":0,"episode_indices":[0]}]}`
	env.llm.responses["ExtractedEdges"] = edgeJSON.String()
	old := models.EntityEdge{
		UUID: "eeee0000-0000-4000-8000-00000000000e", GroupID: testGroupID,
		SourceNodeUUID: "cccc0000-0000-4000-8000-00000000000c",
		TargetNodeUUID: "dddd0000-0000-4000-8000-00000000000d",
		Name:           "RELATES_TO", Fact: "old fact", CreatedAt: time.Now(),
	}
	env.store.edges[old.UUID] = old
	env.searcher.candidates = func(_ search.Method, _ search.Query, hasEndpointFilter bool) ([]search.Candidate, error) {
		if hasEndpointFilter {
			return nil, nil
		}
		return []search.Candidate{{UUID: old.UUID}}, nil
	}
	if _, err := env.add(); err != nil {
		t.Fatalf("add: %v", err)
	}
	if peak := env.llm.peakInFlight(); peak > bound {
		t.Fatalf("LLM concurrency peak = %d, want <= %d", peak, bound)
	}

	t.Run("serial_limit_one_still_correct", func(t *testing.T) {
		t.Parallel()
		serial := newScriptedEnv(t, withConfig(func(c *Config) {
			c.MaxCoroutines = 1
		}))
		serial.llm.responses = maps.Clone(env.llm.responses)
		res, err := serial.add()
		if err != nil {
			t.Fatalf("serial add: %v", err)
		}
		if len(res.Edges) != 12 {
			t.Fatalf("serial run edges = %d, want 12", len(res.Edges))
		}
	})
}

func TestAddEpisodeFirstChronologicalError(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[{"name":"Lin Zhao","entity_type_id":0,"episode_indices":[0]}]}`
	env.llm.responses["ExtractedEdges"] = `{"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"RELATES_TO","fact":"fact a","episode_indices":[0]},
		{"source_entity_name":"Lin Zhao","target_entity_name":"Rijksmuseum","relation_type":"RELATES_TO","fact":"fact b","episode_indices":[0]}]}`
	old := models.EntityEdge{
		UUID: "eeee0000-0000-4000-8000-00000000000e", GroupID: testGroupID,
		SourceNodeUUID: "cccc0000-0000-4000-8000-00000000000c",
		TargetNodeUUID: "dddd0000-0000-4000-8000-00000000000d",
		Name:           "RELATES_TO", Fact: "old fact", CreatedAt: time.Now(),
	}
	env.store.edges[old.UUID] = old
	env.searcher.candidates = func(_ search.Method, _ search.Query, hasEndpointFilter bool) ([]search.Candidate, error) {
		if hasEndpointFilter {
			return nil, nil
		}
		return []search.Candidate{{UUID: old.UUID}}, nil
	}

	// The edge-dedupe call for the first edge blocks until the second
	// edge's call has already failed, then fails itself: the
	// chronologically first error is the second one, and that is what the
	// pipeline must report.
	secondFailed := make(chan struct{})
	seen := atomic.Int64{}
	env.llm.fail = func(call llmCall, _ int) error {
		if call.Schema != "EdgeDuplicate" {
			return nil
		}
		index := seen.Add(1)
		if index == 2 {
			close(secondFailed)
			return errors.New("second edge failed first")
		}
		<-secondFailed
		return errors.New("first edge failed later")
	}
	_, err := env.add()
	if err == nil {
		t.Fatal("expected the dedupe failure to fail the add")
	}
	if !strings.Contains(err.Error(), "second edge failed first") {
		t.Fatalf("returned error = %v, want the chronologically first failure", err)
	}
}

func TestAddEpisodeDeterministicOrdering(t *testing.T) {
	t.Parallel()
	run := func() string {
		env := newScriptedEnv(t)
		res, err := env.add()
		requireNoError(t, err)
		var uuids []string
		uuids = append(uuids, res.Episode.UUID)
		for _, edge := range res.EpisodicEdges {
			uuids = append(uuids, edge.UUID)
		}
		for _, node := range res.Nodes {
			uuids = append(uuids, node.UUID)
		}
		for _, edge := range res.Edges {
			uuids = append(uuids, edge.UUID)
		}
		for _, node := range res.Nodes {
			uuids = append(uuids, node.Name)
		}
		for _, edge := range res.Edges {
			uuids = append(uuids, edge.Fact)
		}
		return fmt.Sprintf("%v", uuids)
	}
	first := run()
	second := run()
	if first != second {
		t.Fatalf("two identical scripted runs diverged:\n%s\n%s", first, second)
	}
}

func TestAddEpisodeLogAndSkipSites(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[
		{"name":"Marisol Beckett","entity_type_id":0,"episode_indices":[0]},
		{"name":"Belmont Arts Center","entity_type_id":0,"episode_indices":[0]}]}`
	// Unparseable extracted valid_at: the edge survives without a start
	// bound and the warn lands in the logger.
	env.llm.responses["ExtractedEdges"] = corpusResponse(t, corpusModels, "edges_unparseable_timestamp")
	env.llm.responses["EdgeTimestamps"] = corpusResponse(t, corpusModels, "ts_unparseable")
	env.llm.responses["SummarizedEntities"] = `{"summaries":[{"name":"Nobody Real","summary":"never applied"}]}`

	res, err := env.add()
	requireNoError(t, err)
	if len(res.Edges) != 1 {
		t.Fatalf("edges = %d, want the one valid fact", len(res.Edges))
	}
	if res.Edges[0].ValidAt != nil {
		t.Fatalf("edge valid_at = %v, want nil after both parse failures", res.Edges[0].ValidAt)
	}
	for _, node := range res.Nodes {
		if node.Summary == "never applied" {
			t.Fatal("summary for an unknown entity must not be applied")
		}
	}
}

func TestAddEpisodeRequiredAbsentAttributeRaises(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t, withConfig(func(c *Config) {
		c.CustomEntityTypes = map[string][]models.FieldDescriptor{
			"OrganizationModel": {
				{Name: "industry", Type: models.FieldString, Required: true},
				{Name: "phones", Type: models.FieldStringArray},
				{Name: "sector", Type: models.FieldString},
			},
		}
	}))
	env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[
		{"name":"Lin Zhao","entity_type_id":0,"episode_indices":[0]},
		{"name":"Tomás Janssen","entity_type_id":1,"episode_indices":[0]},
		{"name":"Vondelpark","entity_type_id":0,"episode_indices":[0]}]}`
	env.llm.responses["ExtractedEdges"] = `{"edges":[]}`
	// The corpus response omits the required industry field.
	env.llm.responses["OrganizationModel"] = corpusResponse(t, corpusAttrs, "attrs_omits_fields__overlay")

	_, err := env.add()
	if err == nil {
		t.Fatal("a required custom field arriving absent must fail the add")
	}
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindValidation {
		t.Fatalf("error = %v, want a Validation-kind failure", err)
	}
	if !strings.Contains(err.Error(), "industry") {
		t.Fatalf("error must name the required field: %v", err)
	}
	if order := env.store.writeOrder(); len(order) != 0 {
		t.Fatalf("failed add persisted %v; nothing may be written", order)
	}
}

func TestAddEpisodeEmptySummaryRoutesToSummaryLLM(t *testing.T) {
	t.Parallel()

	// One fact-free node: its summary stays empty, so the summary prompt
	// must fire. Upstream skips that LLM only when no episode exists at
	// all; an episode with empty content still routes the node through.
	for _, tc := range []struct {
		name    string
		content string
	}{
		{name: "empty_episode_content", content: ""},
		{name: "non_empty_episode_content", content: "Lin: I parked my bicycle at Vondelpark last Tuesday."},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			env := newScriptedEnv(t)
			env.llm.responses["ExtractedEntities"] = `{"extracted_entities":[{"name":"Lin Zhao","entity_type_id":0,"episode_indices":[0]}]}`
			env.llm.responses["ExtractedEdges"] = `{"edges":[]}`
			env.llm.responses["SummarizedEntities"] = `{"summaries":[]}`
			req := env.request()
			req.Content = tc.content
			_, err := env.g.AddEpisode(t.Context(), req)
			requireNoError(t, err)
			if order := env.llm.schemaOrder(); !slices.Contains(order, "SummarizedEntities") {
				t.Fatalf("LLM calls = %v, want the summary prompt for an empty-summary node", order)
			}
		})
	}
}

func TestAddEpisodeTimestampCallFailureWarnsAndSkips(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	// One edge without extracted bounds: the timestamp prompt fires for it.
	env.llm.responses["ExtractedEdges"] = `{"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Vondelpark","relation_type":"RELATES_TO","fact":"Lin Zhao parked her bicycle at Vondelpark","episode_indices":[0]}]}`
	env.llm.fail = func(call llmCall, _ int) error {
		if call.Schema == "EdgeTimestamps" {
			return fmt.Errorf("timestamp model unavailable")
		}
		return nil
	}
	res, err := env.add()
	requireNoError(t, err)
	if len(res.Edges) != 1 {
		t.Fatalf("edges = %d, want the add to succeed with the one fact", len(res.Edges))
	}
	if res.Edges[0].ValidAt != nil || res.Edges[0].InvalidAt != nil {
		t.Fatal("a failed timestamp call must leave the edge undated")
	}
}

// countCalls returns how many recorded LLM calls carried the schema name.
func countCalls(calls []llmCall, schema string) int {
	count := 0
	for _, call := range calls {
		if call.Schema == schema {
			count++
		}
	}
	return count
}

// combinedTextEnv builds the scripted environment in combined mode with the
// given CombinedExtraction response and a text-source request: the request
// helper defaults to message source, so the text route is set explicitly.
func combinedTextEnv(t *testing.T, response string) (*scriptedEnv, AddEpisodeRequest) {
	t.Helper()
	env := newScriptedEnv(t, withConfig(func(c *Config) {
		c.SingleEpisodeExtraction = ExtractionModeCombinedEnglish
	}))
	env.llm.responses["CombinedExtraction"] = response
	req := env.request()
	req.Source = models.SourceText
	return env, req
}

func TestAddEpisodeCombinedModeCallCensus(t *testing.T) {
	t.Parallel()

	t.Run("combined_text_single_call", func(t *testing.T) {
		t.Parallel()
		env, req := combinedTextEnv(t, `{"extracted_entities":[
			{"name":"Lin Zhao","entity_type_id":0}],
		"edges":[
			{"source_entity_name":"Lin Zhao","target_entity_name":"Lin Zhao","relation_type":"RIDES","fact":"Lin Zhao rides a bicycle","episode_indices":[0]}]}`)
		res, err := env.g.AddEpisode(t.Context(), req)
		requireNoError(t, err)
		if len(res.Nodes) == 0 || len(res.Edges) == 0 {
			t.Fatalf("combined extraction produced nodes=%d edges=%d, want content", len(res.Nodes), len(res.Edges))
		}
		calls := env.llm.callList()
		if got := countCalls(calls, "CombinedExtraction"); got != 1 {
			t.Fatalf("CombinedExtraction calls = %d, want exactly 1", got)
		}
		for _, call := range calls {
			if call.Schema == "CombinedExtraction" && call.Tier != llm.TierDefault {
				t.Fatalf("CombinedExtraction tier = %d, want the default tier", call.Tier)
			}
		}
		if got := countCalls(calls, "ExtractedEntities"); got != 0 {
			t.Fatalf("ExtractedEntities calls = %d, want 0 on the combined text route", got)
		}
		if got := countCalls(calls, "ExtractedEdges"); got != 0 {
			t.Fatalf("ExtractedEdges calls = %d, want 0 on the combined text route", got)
		}
	})

	// Every non-text source kind keeps the separate route in combined mode;
	// the sub-tests reuse the default message-shaped scripted responses.
	separateRoute := func(t *testing.T, source models.SourceKind) {
		t.Helper()
		env := newScriptedEnv(t, withConfig(func(c *Config) {
			c.SingleEpisodeExtraction = ExtractionModeCombinedEnglish
		}))
		req := env.request()
		req.Source = source
		_, err := env.g.AddEpisode(t.Context(), req)
		requireNoError(t, err)
		calls := env.llm.callList()
		if got := countCalls(calls, "CombinedExtraction"); got != 0 {
			t.Fatalf("source %q issued %d CombinedExtraction calls, want 0", source, got)
		}
		if got := countCalls(calls, "ExtractedEntities"); got != 1 {
			t.Fatalf("source %q ExtractedEntities calls = %d, want 1", source, got)
		}
		if got := countCalls(calls, "ExtractedEdges"); got != 1 {
			t.Fatalf("source %q ExtractedEdges calls = %d, want 1", source, got)
		}
	}

	t.Run("combined_message_separate_route", func(t *testing.T) {
		t.Parallel()
		separateRoute(t, models.SourceMessage)
	})
	t.Run("combined_fact_triple_separate_route", func(t *testing.T) {
		t.Parallel()
		separateRoute(t, models.SourceFactTriple)
	})
	t.Run("combined_json_separate_route", func(t *testing.T) {
		t.Parallel()
		separateRoute(t, models.SourceJSON)
	})

	t.Run("separate_text_two_stage", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		req := env.request()
		req.Source = models.SourceText
		_, err := env.g.AddEpisode(t.Context(), req)
		requireNoError(t, err)
		got := env.llm.schemaOrder()
		want := []string{"ExtractedEntities", "ExtractedEdges"}
		if len(got) < 2 || !slices.Equal(got[:2], want) {
			t.Fatalf("separate-mode text call order = %v, want the two-stage prefix %v", got, want)
		}
		if got := countCalls(env.llm.callList(), "CombinedExtraction"); got != 0 {
			t.Fatalf("separate mode issued %d CombinedExtraction calls, want 0", got)
		}
	})
}

func TestAddEpisodeCombinedFuzzyRemapSingleResolution(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t, withConfig(func(c *Config) {
		c.SingleEpisodeExtraction = ExtractionModeCombinedEnglish
	}))
	existing := models.EntityNode{
		UUID: "cccc0000-0000-4000-8000-00000000000c", GroupID: testGroupID,
		Name: "Lin Zhao", Labels: []string{"Entity"},
		CreatedAt: time.Date(2026, 1, 1, 0, 0, 0, 0, time.UTC),
	}
	// "Lin Zhao" resolves through its exact-name candidate; the helper's
	// materialized "Lin Z." endpoint only through the semantic candidates,
	// escalating to the LLM dedupe.
	env.queries.nameCandidates[normalizeNameExact("Lin Zhao")] = []models.EntityNode{existing}
	env.queries.similarity = func([]float32) []models.EntityNode { return []models.EntityNode{existing} }
	env.llm.responses["CombinedExtraction"] = `{"extracted_entities":[
		{"name":"Lin Zhao","entity_type_id":0}],
	"edges":[
		{"source_entity_name":"Lin Zhao","target_entity_name":"Lin Z.","relation_type":"KNOWS","fact":"Lin Zhao knows her neighbor","episode_indices":[0]},
		{"source_entity_name":"Lin Zhao","target_entity_name":"Lin Zhao","relation_type":"RIDES","fact":"Lin Zhao rides a bicycle","episode_indices":[0]}]}`
	// The fuzzy endpoint maps onto the store node.
	env.llm.responses["NodeResolutions"] = `{"entity_resolutions":[
		{"id":0,"name":"Lin Z.","duplicate_candidate_id":0}]}`

	req := env.request()
	req.Source = models.SourceText
	res, err := env.g.AddEpisode(t.Context(), req)
	requireNoError(t, err)

	// The naive materialized-merge wiring would resolve the fuzzy endpoint a
	// second time; the empty materialized list keeps resolution to one pass.
	calls := env.llm.callList()
	if got := countCalls(calls, "NodeResolutions"); got != 1 {
		t.Fatalf("NodeResolutions calls = %d, want exactly 1", got)
	}
	for _, node := range res.Nodes {
		if node.UUID != existing.UUID {
			t.Fatalf("result node %q carries UUID %s, want the store node's %s", node.Name, node.UUID, existing.UUID)
		}
		if node.Name == "Lin Z." {
			t.Fatalf("the materialized name %q survived as a node name", node.Name)
		}
	}
	stored := storedEntityByName(env.store)
	if len(stored) != 1 {
		t.Fatalf("the store holds %d entities, want exactly the one store node", len(stored))
	}
	if _, ok := stored["Lin Z."]; ok {
		t.Fatal("the store holds a node named after the fuzzy endpoint")
	}

	// The extracted self-reference survives on the store node; the edge whose
	// two distinct endpoints collapsed onto one node is dropped.
	if len(res.Edges) != 1 {
		t.Fatalf("edges = %d, want only the extracted self-reference", len(res.Edges))
	}
	kept := res.Edges[0]
	if kept.SourceNodeUUID != existing.UUID || kept.TargetNodeUUID != existing.UUID {
		t.Fatalf("kept edge endpoints = %s/%s, want the store node on both", kept.SourceNodeUUID, kept.TargetNodeUUID)
	}
	if kept.Fact != "Lin Zhao rides a bicycle" {
		t.Fatalf("kept edge fact = %q, want the extracted self-referencing fact", kept.Fact)
	}
	persisted := false
	for _, edge := range env.store.savedEdges() {
		if edge.UUID == kept.UUID && edge.SourceNodeUUID == existing.UUID && edge.TargetNodeUUID == existing.UUID {
			persisted = true
		}
	}
	if !persisted {
		t.Fatal("the self-referencing edge was not persisted with its provenance")
	}
}

func TestAddEpisodeCombinedCapturedPromptPin(t *testing.T) {
	t.Parallel()

	t.Run("combined_user_message_carries_contract", func(t *testing.T) {
		t.Parallel()
		env, req := combinedTextEnv(t, `{"extracted_entities":[],"edges":[]}`)
		_, err := env.g.AddEpisode(t.Context(), req)
		requireNoError(t, err)
		var user string
		found := false
		for _, call := range env.llm.callList() {
			if call.Schema != "CombinedExtraction" {
				continue
			}
			if found {
				t.Fatal("more than one CombinedExtraction call was recorded")
			}
			user = call.User
			found = true
		}
		if !found {
			t.Fatal("no CombinedExtraction call was recorded")
		}
		for _, want := range []string{
			combinedEnglishInstructions,
			"<CUSTOM INSTRUCTIONS>",
			"the CUSTOM INSTRUCTION wins",
			"only when a statement is about one entity and no other extracted entity fits",
			"source_entity_name and target_entity_name must be names from extracted_entities",
			`Use "User" only when no name is available`,
		} {
			if !strings.Contains(user, want) {
				t.Fatalf("the captured combined user message misses the required fragment %q", want)
			}
		}
	})

	t.Run("separate_edge_prompt_carries_neither", func(t *testing.T) {
		t.Parallel()
		env := newScriptedEnv(t)
		_, err := env.add()
		requireNoError(t, err)
		var user string
		found := false
		for _, call := range env.llm.callList() {
			if call.Schema != "ExtractedEdges" {
				continue
			}
			if found {
				t.Fatal("more than one ExtractedEdges call was recorded")
			}
			user = call.User
			found = true
		}
		if !found {
			t.Fatal("no ExtractedEdges call was recorded; the absence assertions would be vacuous")
		}
		if strings.Contains(user, combinedEnglishInstructions) {
			t.Fatal("the separate edge prompt carries the combined English instructions")
		}
		if strings.Contains(user, "<CUSTOM INSTRUCTIONS>") {
			t.Fatal("the separate edge prompt carries a custom-instructions section")
		}
	})
}

func TestAddEpisodeCombinedPersistenceShapes(t *testing.T) {
	t.Parallel()
	// A "User" narrator self-fact, a two-entity fact, a dangling endpoint the
	// helper materializes, one edge with an out-of-range episode index, and
	// one initially extracted node without facts (live retention keeps it).
	env, req := combinedTextEnv(t, `{"extracted_entities":[
		{"name":"User","entity_type_id":0},
		{"name":"Marisol Beckett","entity_type_id":0},
		{"name":"Vondelpark Studio","entity_type_id":0}],
	"edges":[
		{"source_entity_name":"User","target_entity_name":"User","relation_type":"OWNS","fact":"User keeps a kick wheel in the garage studio","episode_indices":[0]},
		{"source_entity_name":"Marisol Beckett","target_entity_name":"User","relation_type":"TEACHES","fact":"Marisol Beckett teaches User to throw stoneware cups","episode_indices":[0]},
		{"source_entity_name":"Marisol Beckett","target_entity_name":"Damp Cloth Shelf","relation_type":"STORES_ON","fact":"Marisol Beckett dries cups on the damp cloth shelf","episode_indices":[7]}]}`)
	res, err := env.g.AddEpisode(t.Context(), req)
	requireNoError(t, err)

	stored := storedEntityByName(env.store)
	for _, name := range []string{"User", "Marisol Beckett", "Vondelpark Studio", "Damp Cloth Shelf"} {
		if _, ok := stored[name]; !ok {
			t.Fatalf("final node %q missing from the recorded store", name)
		}
		inResult := false
		for _, node := range res.Nodes {
			if node.Name == name {
				inResult = true
			}
		}
		if !inResult {
			t.Fatalf("final node %q missing from the result", name)
		}
	}

	// nodeEpisodeIdx is nil on the combined branch, so the missing-key
	// fallback gives every final node a current-episode MENTIONS edge.
	for _, node := range res.Nodes {
		mentioned := false
		for _, edge := range res.EpisodicEdges {
			if edge.SourceNodeUUID == res.Episode.UUID && edge.TargetNodeUUID == node.UUID {
				mentioned = true
			}
		}
		if !mentioned {
			t.Fatalf("node %q has no current-episode MENTIONS edge", node.Name)
		}
	}

	// The out-of-range episode index falls back to the current episode.
	outOfRangeFound := false
	for _, edge := range res.Edges {
		if edge.Fact != "Marisol Beckett dries cups on the damp cloth shelf" {
			continue
		}
		outOfRangeFound = true
		if !slices.Equal(edge.Episodes, []string{res.Episode.UUID}) {
			t.Fatalf("out-of-range edge episodes = %v, want the current episode %s", edge.Episodes, res.Episode.UUID)
		}
	}
	if !outOfRangeFound {
		t.Fatal("the out-of-range edge is missing from the result; its provenance cannot be checked")
	}

	order := env.llm.schemaOrder()
	if !slices.Contains(order, "EdgeTimestamps") {
		t.Fatalf("per-new-edge timestamping never fired: %v", order)
	}
	if !slices.Contains(order, "SummarizedEntities") {
		t.Fatalf("node summaries never ran: %v", order)
	}

	if got := env.store.writeOrder(); !slices.Equal(got, []string{"episode", "entity", "mentions", "relates"}) {
		t.Fatalf("persistence order = %v, want the separate path's [episode entity mentions relates]", got)
	}
}

func TestAddEpisodeCombinedEmptyAndSkipCounts(t *testing.T) {
	t.Parallel()

	t.Run("empty_extraction_warns_with_counts", func(t *testing.T) {
		t.Parallel()
		env, obs := observedEnv(t, func(c *Config) {
			c.SingleEpisodeExtraction = ExtractionModeCombinedEnglish
		})
		env.llm.responses["CombinedExtraction"] = `{"extracted_entities":[],"edges":[]}`
		req := env.request()
		req.Source = models.SourceText
		res, err := env.g.AddEpisode(t.Context(), req)
		requireNoError(t, err)
		if len(res.Nodes) != 0 || len(res.Edges) != 0 {
			t.Fatalf("empty combined extraction produced nodes=%d edges=%d, want 0/0", len(res.Nodes), len(res.Edges))
		}
		warns := obs.FilterMessage(emptyExtractionWarnMsg).All()
		if len(warns) != 1 {
			t.Fatalf("empty-extraction warn count = %d, want 1", len(warns))
		}
		fields := warns[0].ContextMap()
		for key, want := range map[string]int64{
			"nodes_parsed": 0, "nodes_skipped": 0, "edges_parsed": 0, "edges_skipped": 0,
		} {
			if fields[key] != want {
				t.Fatalf("%s = %v, want %d", key, fields[key], want)
			}
		}
		if !helperStoredEpisode(env.store, res.Episode.UUID) {
			t.Fatal("the episode itself must persist on an empty combined extraction")
		}
	})

	// Excluding the built-in Entity keeps the custom Person type
	// extractable; an out-of-range type id falls back to Entity and hits the
	// exclusion skip, because excluded types never appear in the rendered
	// type list an entity_type_id can name.
	excludeEntity := func(c *Config) {
		c.SingleEpisodeExtraction = ExtractionModeCombinedEnglish
		c.CustomEntityTypes = map[string][]models.FieldDescriptor{"Person": {}}
		c.ExcludedEntityTypes = []string{"Entity"}
	}

	t.Run("partial_skips_keep_survivors", func(t *testing.T) {
		t.Parallel()
		env, obs := observedEnv(t, excludeEntity)
		env.llm.responses["CombinedExtraction"] = `{"extracted_entities":[
			{"name":"   ","entity_type_id":0},
			{"name":"Fallback Entity","entity_type_id":7},
			{"name":"Lin","entity_type_id":0}],
		"edges":[
			{"source_entity_name":"Lin","target_entity_name":"","relation_type":"RELATES_TO","fact":"a fact with a blank target","episode_indices":[0]},
			{"source_entity_name":"Lin","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"   ","episode_indices":[0]},
			{"source_entity_name":"Lin","target_entity_name":"Vondelpark","relation_type":"PARKED_AT","fact":"Lin parked at Vondelpark","episode_indices":[0]}]}`
		req := env.request()
		req.Source = models.SourceText
		res, err := env.g.AddEpisode(t.Context(), req)
		requireNoError(t, err)
		if len(res.Nodes) != 2 || len(res.Edges) != 1 {
			t.Fatalf("partial-skip combined extraction produced nodes=%d edges=%d, want 2/1", len(res.Nodes), len(res.Edges))
		}
		if got := obs.FilterMessage(blankNameSkipWarnMsg).Len(); got != 1 {
			t.Fatalf("blank-name warn count = %d, want 1", got)
		}
		if got := obs.FilterMessage(excludedTypeSkipWarnMsg).Len(); got != 1 {
			t.Fatalf("excluded-type warn count = %d, want 1", got)
		}
		if got := obs.FilterMessage(blankEdgeSkipWarnMsg).Len(); got != 2 {
			t.Fatalf("blank-edge warn count = %d, want 2", got)
		}
		if got := obs.FilterMessage(emptyExtractionWarnMsg).Len(); got != 0 {
			t.Fatalf("a surviving extraction must not emit the empty-extraction warn, got %d", got)
		}
		stored := storedEntityByName(env.store)
		for _, name := range []string{"Lin", "Vondelpark"} {
			if _, ok := stored[name]; !ok {
				t.Fatalf("surviving node %q missing from the store", name)
			}
		}
	})

	t.Run("all_skipped_counts_reach_empty_warn", func(t *testing.T) {
		t.Parallel()
		env, obs := observedEnv(t, excludeEntity)
		env.llm.responses["CombinedExtraction"] = `{"extracted_entities":[
			{"name":"   ","entity_type_id":0},
			{"name":"Fallback Entity","entity_type_id":7}],
		"edges":[
			{"source_entity_name":"Ghost","target_entity_name":"","relation_type":"RELATES_TO","fact":"a fact with a blank target","episode_indices":[0]},
			{"source_entity_name":"Ghost","target_entity_name":"Other","relation_type":"RELATES_TO","fact":"   ","episode_indices":[0]}]}`
		req := env.request()
		req.Source = models.SourceText
		res, err := env.g.AddEpisode(t.Context(), req)
		requireNoError(t, err)
		if len(res.Nodes) != 0 || len(res.Edges) != 0 {
			t.Fatalf("all-skipped combined extraction produced nodes=%d edges=%d, want 0/0", len(res.Nodes), len(res.Edges))
		}
		warns := obs.FilterMessage(emptyExtractionWarnMsg).All()
		if len(warns) != 1 {
			t.Fatalf("empty-extraction warn count = %d, want 1", len(warns))
		}
		fields := warns[0].ContextMap()
		for key, want := range map[string]int64{
			"nodes_parsed": 2, "nodes_skipped": 2, "edges_parsed": 2, "edges_skipped": 2,
		} {
			if fields[key] != want {
				t.Fatalf("%s = %v, want %d", key, fields[key], want)
			}
		}
	})
}

func TestAddEpisodeCombinedMalformedFailsBeforePersistence(t *testing.T) {
	t.Parallel()
	env, req := combinedTextEnv(t, `{"extracted_entities":[{"name":"Lin Zhao","entity_type_id":0}]}`)
	_, err := env.g.AddEpisode(t.Context(), req)
	if err == nil {
		t.Fatal("a combined response missing the edges list must fail the add")
	}
	if got := env.store.writeOrder(); len(got) != 0 {
		t.Fatalf("malformed combined response dispatched writes %v; nothing may be written", got)
	}
	if got := len(env.store.episodes); got != 0 {
		t.Fatalf("malformed combined response created %d episodes, want 0", got)
	}
}

func TestAddEpisodeCombinedAnchorSurvival(t *testing.T) {
	t.Parallel()
	env, req := combinedTextEnv(t, `{"extracted_entities":[
		{"name":"User","entity_type_id":0},
		{"name":"Гжель","entity_type_id":0},
		{"name":"Сосновка","entity_type_id":0},
		{"name":"Кремона","entity_type_id":0}],
	"edges":[
		{"source_entity_name":"User","target_entity_name":"Гжель","relation_type":"GLAZES_WITH","fact":"User paints the rim with a Гжель-inspired blue glaze","episode_indices":[0]},
		{"source_entity_name":"User","target_entity_name":"Сосновка","relation_type":"KEEPS_HIVES_NEAR","fact":"User keeps four hives near the village of Сосновка","episode_indices":[0]},
		{"source_entity_name":"User","target_entity_name":"Кремона","relation_type":"BOUGHT_VIOLIN_IN","fact":"User bought the violin in a shop in Кремона","episode_indices":[0]}]}`)
	res, err := env.g.AddEpisode(t.Context(), req)
	requireNoError(t, err)

	stored := storedEntityByName(env.store)
	for _, anchor := range []string{"Гжель", "Сосновка", "Кремона"} {
		nameFound := false
		for _, node := range res.Nodes {
			if node.Name == anchor {
				nameFound = true
			}
		}
		if !nameFound {
			t.Fatalf("anchor %q missing verbatim from the returned node names", anchor)
		}
		factFound := false
		for _, edge := range res.Edges {
			if strings.Contains(edge.Fact, anchor) {
				factFound = true
			}
		}
		if !factFound {
			t.Fatalf("anchor %q missing verbatim from the returned edge facts", anchor)
		}
		node, ok := stored[anchor]
		if !ok {
			t.Fatalf("anchor %q missing from the stored entities after resolution and summary hydration", anchor)
		}
		if !strings.Contains(node.Summary, anchor) {
			t.Fatalf("stored node %q lost the anchor in its hydrated summary: %q", anchor, node.Summary)
		}
	}
}
