package search_test

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// keyedRows scripts the rows of one statement shape on one graph key,
// matched by a fragment of the dispatched Cypher.
type keyedRows struct {
	match string
	rows  []map[string]any
}

// keyedExecutor records every dispatch and answers from per-key scripted
// rows, so a test proves WHICH graph key each statement actually hit; an
// unscripted key answers empty, which is the wrong-routing sentinel.
type keyedExecutor struct {
	mu    sync.Mutex
	calls []execCall
	rows  map[string][]keyedRows
}

func (e *keyedExecutor) Execute(_ context.Context, key, query string, params map[string]any) ([]map[string]any, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.calls = append(e.calls, execCall{key: key, query: query, params: params})
	for _, scripted := range e.rows[key] {
		if strings.Contains(query, scripted.match) {
			return copyRows(scripted.rows), nil
		}
	}
	return nil, nil
}

func copyRows(rows []map[string]any) []map[string]any {
	out := make([]map[string]any, len(rows))
	for i, row := range rows {
		out[i] = maps.Clone(row)
	}
	return out
}

func (e *keyedExecutor) matching(match string) []execCall {
	e.mu.Lock()
	defer e.mu.Unlock()
	var out []execCall
	for _, call := range e.calls {
		if strings.Contains(call.query, match) {
			out = append(out, call)
		}
	}
	return out
}

func (e *keyedExecutor) allCalls() []execCall {
	e.mu.Lock()
	defer e.mu.Unlock()
	return slices.Clone(e.calls)
}

// taggedReader fakes hydration for one graph, recording every UUID list
// it was asked for so tests prove hydration ran through the right
// group's dependency set.
type taggedReader struct {
	key   string
	nodes map[string]models.EntityNode
	edges map[string]models.EntityEdge
	mu    sync.Mutex
	seen  [][]string
}

func (r *taggedReader) record(uuids []string) {
	r.mu.Lock()
	defer r.mu.Unlock()
	r.seen = append(r.seen, slices.Clone(uuids))
}

func (r *taggedReader) lookups() [][]string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.seen)
}

func (r *taggedReader) EdgesByUUIDs(_ context.Context, uuids []string) ([]models.EntityEdge, error) {
	r.record(uuids)
	return lookupEntities(uuids, func(uuid string) (models.EntityEdge, bool) {
		edge, ok := r.edges[uuid]
		return edge, ok
	}), nil
}

func (r *taggedReader) NodesByUUIDs(_ context.Context, uuids []string) ([]models.EntityNode, error) {
	r.record(uuids)
	return lookupEntities(uuids, func(uuid string) (models.EntityNode, bool) {
		node, ok := r.nodes[uuid]
		return node, ok
	}), nil
}

func (r *taggedReader) CommunitiesByUUIDs(_ context.Context, _ []string) ([]models.CommunityNode, error) {
	return nil, nil
}

func (r *taggedReader) EpisodesByUUIDs(_ context.Context, _ []string) ([]models.EpisodicNode, error) {
	return nil, nil
}

// multigraphEnv builds per-group production dependency sets over one
// recording executor, faking only hydration (the typed repositories live
// above this package). A group's graph key is the group ID itself; the
// no-filter scope uses the default key.
type multigraphEnv struct {
	exec        *keyedExecutor
	embed       *fakeEmbedder
	relVectors  bool
	resolved    []*string
	readers     map[string]*taggedReader
	nodesByGkey map[string]map[string]models.EntityNode
	edgesByGkey map[string]map[string]models.EntityEdge
	failing     map[string]error
}

func newMultigraphEnv() *multigraphEnv {
	return &multigraphEnv{
		exec:        &keyedExecutor{rows: map[string][]keyedRows{}},
		embed:       &fakeEmbedder{vector: []float32{1, 0}},
		readers:     map[string]*taggedReader{},
		nodesByGkey: map[string]map[string]models.EntityNode{},
		edgesByGkey: map[string]map[string]models.EntityEdge{},
		failing:     map[string]error{},
	}
}

func (env *multigraphEnv) depsFor(groupID *string) (search.Deps, error) {
	env.resolved = append(env.resolved, groupID)
	key := testDefaultKey
	if groupID != nil {
		key = *groupID
	}
	if err, scripted := env.failing[key]; scripted {
		return search.Deps{}, err
	}
	searchers, err := driver.NewProductionScopeSearchers(env.exec, fakeView{key: key}, func() bool { return env.relVectors })
	if err != nil {
		return search.Deps{}, err
	}
	reader := &taggedReader{
		key:   key,
		nodes: env.nodesByGkey[key],
		edges: env.edgesByGkey[key],
	}
	env.readers[key] = reader
	return search.Deps{Searchers: searchers, Reader: reader, Embedder: env.embed}, nil
}

// scriptNodeGraph scripts both node retrieval methods on one graph key
// with one disjoint node UUID, and registers that node for hydration. The
// similarity row is the eligible approximate call, whose group scoping is
// graph-key routing alone; the ANN row carries the RAW distance and 0.5
// transforms to similarity 0.75, clearing the cosine minimum.
func scriptNodeGraph(env *multigraphEnv, group, uuid string) {
	env.exec.rows[group] = []keyedRows{
		{match: "db.idx.fulltext.queryNodes('Entity'", rows: []map[string]any{{"uuid": uuid, "score": 2.0}}},
		{match: "db.idx.vector.queryNodes('Entity', 'name_embedding'", rows: []map[string]any{{"uuid": uuid, "score": 0.5}}},
	}
	env.nodesByGkey[group] = map[string]models.EntityNode{
		uuid: {UUID: uuid, Name: uuid, GroupID: group},
	}
}

// scriptEdgeGraph scripts the edge fulltext method plus the eligible
// approximate similarity call on one graph key with one disjoint edge
// UUID, and registers that edge for hydration. The ANN row carries the
// RAW distance; 0.5 transforms to similarity 0.75, clearing the 0.6
// minimum.
func scriptEdgeGraph(env *multigraphEnv, group, uuid string) {
	env.exec.rows[group] = []keyedRows{
		{match: "db.idx.vector.queryRelationships", rows: []map[string]any{{"uuid": uuid, "score": 0.5}}},
		{match: "db.idx.fulltext.queryRelationships", rows: []map[string]any{{"uuid": uuid, "score": 2.0}}},
	}
	env.edgesByGkey[group] = map[string]models.EntityEdge{
		uuid: {UUID: uuid, Fact: fmt.Sprintf("fact of %s", group), GroupID: group},
	}
}

// Each requested group's search must run on that group's OWN graph key:
// both retrieval methods dispatch per key carrying that group's
// membership conditions, hydration runs through the same group's reader,
// and the merged node list follows the input's group order. Nothing is
// scripted on the default key, so a statement dispatched on the wrong
// graph answers empty and fails the assertions.
func TestEntryMultigraphRoutesEachGroupToItsOwnGraph(t *testing.T) {
	t.Parallel()
	for _, order := range [][]string{{"a", "b"}, {"b", "a"}} {
		t.Run(fmt.Sprintf("order_%s_%s", order[0], order[1]), func(t *testing.T) {
			t.Parallel()
			env := newMultigraphEnv()
			scriptNodeGraph(env, "a", "node-a")
			scriptNodeGraph(env, "b", "node-b")

			got, err := search.EntryMultigraph(t.Context(), search.SearchInput{
				Query:    "shared needle",
				GroupIDs: order,
				Recipe:   &search.NodeHybridRRF,
			}, env.depsFor)
			if err != nil {
				t.Fatalf("search.EntryMultigraph: %v", err)
			}

			// The scopes resolved are the requested groups, in input
			// order; the no-filter scope never fired.
			if len(env.resolved) != 2 || env.resolved[0] == nil || env.resolved[1] == nil ||
				*env.resolved[0] != order[0] || *env.resolved[1] != order[1] {
				t.Fatalf("resolved groups = %v, want each of %v in order", env.resolved, order)
			}
			for _, call := range env.exec.allCalls() {
				if call.key != "a" && call.key != "b" {
					t.Fatalf("statement dispatched on unexpected graph key %q", call.key)
				}
			}
			// Both retrieval methods ran once per group, on that group's
			// own key. The groups' searches run concurrently, so statement
			// arrival order across groups is nondeterministic; the merged
			// result order is asserted below. The fulltext statement
			// carries that group's membership condition; the similarity
			// statement is the eligible approximate call, whose only group
			// scoping is graph-key routing, so it carries none.
			for _, match := range []string{
				"db.idx.fulltext.queryNodes('Entity'",
				"db.idx.vector.queryNodes('Entity', 'name_embedding'",
			} {
				calls := env.exec.matching(match)
				if len(calls) != 2 {
					t.Fatalf("%q dispatched %d times, want one per group", match, len(calls))
				}
				keys := []string{calls[0].key, calls[1].key}
				for _, group := range order {
					if !slices.Contains(keys, group) {
						t.Fatalf("%q dispatched on keys %v, want each requested group's own key %v", match, keys, order)
					}
				}
				if match == "db.idx.fulltext.queryNodes('Entity'" {
					for _, call := range calls {
						if !slices.Equal(call.params["group_ids"].([]string), []string{call.key}) {
							t.Fatalf("%q on key %q carried group conditions %v, want that group only", match, call.key, call.params["group_ids"])
						}
					}
				} else if _, grouped := calls[0].params["group_ids"]; grouped {
					t.Fatalf("%q carried group conditions %v, want routing-only scoping", match, calls[0].params["group_ids"])
				}
			}
			fulltext := env.exec.matching("db.idx.fulltext.queryNodes('Entity'")
			for _, call := range fulltext {
				if !strings.Contains(call.params["query"].(string), fmt.Sprintf("(@group_id:%q)", call.key)) {
					t.Fatalf("fulltext query param %v on key %q lacks the group prefix", call.params["query"], call.key)
				}
			}

			// Hydration of each group's node ran through that group's
			// own reader.
			for _, group := range order {
				uuid := fmt.Sprintf("node-%s", group)
				lookups := env.readers[group].lookups()
				if len(lookups) != 1 || !slices.Equal(lookups[0], []string{uuid}) {
					t.Fatalf("group %q hydration lookups = %v, want exactly its own node %q", group, lookups, uuid)
				}
			}

			// The merge is list concatenation in group order: disjoint
			// UUIDs come back in the input's order with aligned scores.
			var uuids []string
			for _, node := range got.Nodes {
				uuids = append(uuids, node.UUID)
			}
			want := []string{fmt.Sprintf("node-%s", order[0]), fmt.Sprintf("node-%s", order[1])}
			if !slices.Equal(uuids, want) {
				t.Fatalf("merged node order = %v, want group order %v", uuids, want)
			}
			for i, node := range got.Nodes {
				if node.GroupID != order[i] {
					t.Fatalf("node %s carries group %q, want the graph it came from %q", node.UUID, node.GroupID, order[i])
				}
			}
			if len(got.NodeScores) != len(got.Nodes) {
				t.Fatalf("scores %v not aligned with nodes %v", got.NodeScores, uuids)
			}
		})
	}
}

// The no-filter scope - no group IDs, the empty list and the singleton
// [""] alike - runs exactly once on the configured graph, unfiltered: no
// group membership conditions and no fulltext group prefix.
func TestEntryMultigraphNoFilterRunsOnceOnConfiguredGraph(t *testing.T) {
	t.Parallel()
	for name, groupIDs := range map[string][]string{
		"nil":       nil,
		"empty":     {},
		"singleton": {""},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			env := newMultigraphEnv()
			scriptNodeGraph(env, testDefaultKey, "node-default")

			got, err := search.EntryMultigraph(t.Context(), search.SearchInput{
				Query:    "configured graph needle",
				GroupIDs: groupIDs,
				Recipe:   &search.NodeHybridRRF,
			}, env.depsFor)
			if err != nil {
				t.Fatalf("search.EntryMultigraph: %v", err)
			}

			if len(env.resolved) != 1 || env.resolved[0] != nil {
				t.Fatalf("resolved groups = %v, want exactly the nil no-filter scope", env.resolved)
			}
			for _, match := range []string{
				"db.idx.fulltext.queryNodes('Entity'",
				"db.idx.vector.queryNodes('Entity', 'name_embedding'",
			} {
				calls := env.exec.matching(match)
				if len(calls) != 1 || calls[0].key != testDefaultKey {
					t.Fatalf("%q dispatch keys = %+v, want one statement on the configured key %q", match, calls, testDefaultKey)
				}
				if _, grouped := calls[0].params["group_ids"]; grouped {
					t.Fatalf("%q carried group conditions %v, want the unfiltered statement", match, calls[0].params["group_ids"])
				}
			}
			if len(got.Nodes) != 1 || got.Nodes[0].UUID != "node-default" {
				t.Fatalf("nodes = %+v, want the configured graph's node", got.Nodes)
			}
		})
	}
}

// A single requested group is the fan-out of one: its search runs on its
// own graph, not on the configured one.
func TestEntryMultigraphSingleGroupRoutesToItsOwnGraph(t *testing.T) {
	t.Parallel()
	env := newMultigraphEnv()
	scriptNodeGraph(env, "solo", "node-solo")

	got, err := search.EntryMultigraph(t.Context(), search.SearchInput{
		Query:    "needle",
		GroupIDs: []string{"solo"},
		Recipe:   &search.NodeHybridRRF,
	}, env.depsFor)
	if err != nil {
		t.Fatalf("search.EntryMultigraph: %v", err)
	}

	if len(env.resolved) != 1 || env.resolved[0] == nil || *env.resolved[0] != "solo" {
		t.Fatalf("resolved groups = %v, want exactly the requested group", env.resolved)
	}
	calls := env.exec.allCalls()
	if len(calls) == 0 {
		t.Fatal("the single-group search dispatched nothing")
	}
	for _, call := range calls {
		if call.key != "solo" {
			t.Fatalf("statement dispatched on graph key %q, want the requested group's own key", call.key)
		}
	}
	if len(got.Nodes) != 1 || got.Nodes[0].UUID != "node-solo" {
		t.Fatalf("nodes = %+v, want the requested group's node", got.Nodes)
	}
}

// An eligible edge similarity query rides the approximate index, whose
// statement omits the group membership condition: routing alone decides
// the graph. Each requested group's ANN call must therefore hit that
// group's own key - on a wrong key the scripted rows would not answer
// and the merge would lose that group's edges.
func TestEntryMultigraphRoutesEligibleEdgeANNPerGroup(t *testing.T) {
	t.Parallel()
	env := newMultigraphEnv()
	env.relVectors = true
	scriptEdgeGraph(env, "a", "edge-a")
	scriptEdgeGraph(env, "b", "edge-b")

	got, err := search.EntryMultigraph(t.Context(), search.SearchInput{
		Query:    "shared fact needle",
		GroupIDs: []string{"a", "b"},
		Recipe:   &search.EdgeHybridRRF,
	}, env.depsFor)
	if err != nil {
		t.Fatalf("search.EntryMultigraph: %v", err)
	}

	ann := env.exec.matching("db.idx.vector.queryRelationships")
	if len(ann) != 2 {
		t.Fatalf("ANN dispatched %d times, want one per group", len(ann))
	}
	// The groups' searches run concurrently, so arrival order across keys
	// is nondeterministic; each group's own key must carry exactly one.
	annKeys := []string{ann[0].key, ann[1].key}
	for _, group := range []string{"a", "b"} {
		if !slices.Contains(annKeys, group) {
			t.Fatalf("ANN dispatched on keys %v, want each requested group's own key", annKeys)
		}
	}
	for _, call := range ann {
		if strings.Contains(call.query, "group_id IN") {
			t.Fatalf("eligible ANN must carry no group membership condition:\n%s", call.query)
		}
	}

	var uuids []string
	for _, edge := range got.Edges {
		uuids = append(uuids, edge.UUID)
	}
	if !slices.Equal(uuids, []string{"edge-a", "edge-b"}) {
		t.Fatalf("merged edge order = %v, want group order [edge-a edge-b]", uuids)
	}
}

// A malformed group ID fails the whole call before any dependency set is
// built or any statement dispatched - the single-graph entry's
// front-loaded validation, kept on the fan-out path.
func TestEntryMultigraphInvalidGroupFailsBeforeAnyDispatch(t *testing.T) {
	t.Parallel()
	env := newMultigraphEnv()
	scriptNodeGraph(env, "a", "node-a")

	_, err := search.EntryMultigraph(t.Context(), search.SearchInput{
		Query:    "needle",
		GroupIDs: []string{"a", "bad group!"},
		Recipe:   &search.NodeHybridRRF,
	}, env.depsFor)
	if err == nil {
		t.Fatal("an invalid group ID must fail the search")
	}
	if len(env.resolved) != 0 {
		t.Fatalf("resolved groups = %v, want none before validation", env.resolved)
	}
	if calls := env.exec.allCalls(); len(calls) != 0 {
		t.Fatalf("invalid input dispatched %d statements", len(calls))
	}
}

// A dependency resolution failure on any group fails the call; a nil
// resolver is a validation error, not a panic.
func TestEntryMultigraphDepsFailureFailsCall(t *testing.T) {
	t.Parallel()
	env := newMultigraphEnv()
	scriptNodeGraph(env, "a", "node-a")
	env.failing["b"] = errors.New("no such graph")

	if _, err := search.EntryMultigraph(t.Context(), search.SearchInput{
		Query:    "needle",
		GroupIDs: []string{"a", "b"},
		Recipe:   &search.NodeHybridRRF,
	}, env.depsFor); err == nil {
		t.Fatal("a group whose dependencies cannot resolve must fail the search")
	}

	if _, err := search.EntryMultigraph(t.Context(), search.SearchInput{
		Query:    "needle",
		GroupIDs: []string{"a"},
		Recipe:   &search.NodeHybridRRF,
	}, nil); err == nil {
		t.Fatal("a nil group-scope resolver must fail the search")
	}
}

// holdNodeSearcher reports itself on the shared entered channel, then
// holds the call until its gate opens, so a test controls exactly when
// each group's search starts and finishes. A scripted err makes the
// group's search fail the moment it is released.
type holdNodeSearcher struct {
	entered chan<- string
	gate    chan struct{}
	group   string
	uuid    string
	err     error
}

func (s *holdNodeSearcher) NodeCandidates(_ context.Context, _ search.Method, _ search.Query, _ int, _ float64, _ *search.NodeSearchFilter) ([]search.Candidate, error) {
	s.entered <- s.group
	<-s.gate
	if s.err != nil {
		return nil, s.err
	}
	return []search.Candidate{{UUID: s.uuid}}, nil
}

// holdEnv wires one held group search: its own searcher, reader and
// dependency set, with a node its hydration can resolve.
func holdEnv(entered chan string, group string, maxCoroutines int, err error) (*holdNodeSearcher, *taggedReader, search.Deps) {
	uuid := fmt.Sprintf("node-%s", group)
	hold := &holdNodeSearcher{
		entered: entered,
		gate:    make(chan struct{}),
		group:   group,
		uuid:    uuid,
		err:     err,
	}
	reader := &taggedReader{nodes: map[string]models.EntityNode{
		uuid: {UUID: uuid, Name: uuid, GroupID: group},
	}}
	deps := search.Deps{
		Searchers:     &fakeScopeSearchers{set: search.ScopeSearcherSet{Node: hold}},
		Reader:        reader,
		MaxCoroutines: maxCoroutines,
	}
	return hold, reader, deps
}

// The per-group searches run concurrently up to the configured bound and
// merge in group order regardless of completion order: with three groups
// under the bound two, two searches run in flight together (neither
// released), the third cannot start until a slot frees, and releasing the
// groups so they finish out of order still concatenates the merged node
// list in the input's group order.
func TestEntryMultigraphGroupSearchesBoundedConcurrentOrderPreserved(t *testing.T) {
	t.Parallel()
	groups := []string{"g1", "g2", "g3"}
	entered := make(chan string)
	holds := map[string]*holdNodeSearcher{}
	readers := map[string]*taggedReader{}
	built := map[string]search.Deps{}
	for _, group := range groups {
		hold, reader, deps := holdEnv(entered, group, 2, nil)
		holds[group] = hold
		readers[group] = reader
		built[group] = deps
	}
	depsFor := func(groupID *string) (search.Deps, error) { return built[*groupID], nil } //nolint:unparam // the signature is fixed by the GroupScopeDeps seam and the fake never fails

	type outcome struct {
		results search.Results
		err     error
	}
	done := make(chan outcome, 1)
	go func() {
		res, err := search.EntryMultigraph(t.Context(), search.SearchInput{Query: "needle", GroupIDs: groups, Recipe: bm25OnlyRecipe()}, depsFor)
		done <- outcome{results: res, err: err}
	}()

	// Two groups run in flight together under the bound: both entered and
	// neither is released yet.
	inFlight := map[string]bool{}
	for range 2 {
		select {
		case group := <-entered:
			inFlight[group] = true
		case <-time.After(10 * time.Second):
			t.Fatal("two group searches must start concurrently under the bound 2")
		}
	}
	// The third group cannot start while both bound slots are held.
	for _, group := range groups {
		if inFlight[group] {
			continue
		}
		select {
		case <-entered:
			t.Fatalf("group %q started while both fan-out slots were held: the bound must cap concurrency", group)
		default:
		}
	}

	// Release one held group: it finishes and frees the slot, so the
	// waiting group starts and holds.
	var released string
	for group := range inFlight {
		released = group
		break
	}
	close(holds[released].gate)
	var pending string
	for _, group := range groups {
		if !inFlight[group] {
			pending = group
		}
	}
	select {
	case started := <-entered:
		if started != pending {
			t.Fatalf("group %q started after the release, want the waiting group %q", started, pending)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("the waiting group must start once a fan-out slot frees")
	}
	// Finish the run with the groups completing out of input order.
	for group, hold := range holds {
		if group != released {
			close(hold.gate)
		}
	}

	select {
	case got := <-done:
		if got.err != nil {
			t.Fatalf("search.EntryMultigraph: %v", got.err)
		}
		want := []string{"node-g1", "node-g2", "node-g3"}
		if !slices.Equal(nodeUUIDs(got.results.Nodes), want) {
			t.Fatalf("merged node order = %v, want group order %v", nodeUUIDs(got.results.Nodes), want)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("the search did not finish after every group was released")
	}
}

// A group whose search fails does not cancel its started sibling: the
// sibling runs to completion (its hydration is observable after the
// failure), the call returns the failing group's error, and no partial
// results leak.
func TestEntryMultigraphFailingGroupSparesStartedSibling(t *testing.T) {
	t.Parallel()
	sentinel := errors.New("group search failed: the graph view refused the statement")
	entered := make(chan string)
	okHold, okReader, okDeps := holdEnv(entered, "ok", 0, nil)
	boomHold, _, boomDeps := holdEnv(entered, "boom", 0, sentinel)
	built := map[string]search.Deps{"ok": okDeps, "boom": boomDeps}
	depsFor := func(groupID *string) (search.Deps, error) { return built[*groupID], nil } //nolint:unparam // the signature is fixed by the GroupScopeDeps seam and the fake never fails

	type outcome struct {
		results search.Results
		err     error
	}
	done := make(chan outcome, 1)
	go func() {
		res, err := search.EntryMultigraph(t.Context(), search.SearchInput{Query: "needle", GroupIDs: []string{"ok", "boom"}, Recipe: bm25OnlyRecipe()}, depsFor)
		done <- outcome{results: res, err: err}
	}()

	// Both groups' searches start; the failing one is released first, so
	// its error is recorded while the sibling is provably still held.
	started := map[string]bool{}
	for range 2 {
		select {
		case group := <-entered:
			started[group] = true
		case <-time.After(10 * time.Second):
			t.Fatal("both group searches must start")
		}
	}
	close(boomHold.gate)
	close(okHold.gate)

	select {
	case got := <-done:
		if !errors.Is(got.err, sentinel) {
			t.Fatalf("error = %v, want the failing group's error", got.err)
		}
		if len(got.results.Nodes) != 0 {
			t.Fatalf("partial results leaked on the group failure: %+v", got.results)
		}
		// The sibling ran to completion after the failure: its hydration
		// lookup happened, proving started groups are not canceled.
		lookups := okReader.lookups()
		if len(lookups) != 1 || !slices.Equal(lookups[0], []string{"node-ok"}) {
			t.Fatalf("sibling hydration lookups = %v, want its node after the sibling completed", lookups)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("the search did not finish after both groups were released")
	}
}

// execCall is one recorded statement dispatch.
type execCall struct {
	key    string
	query  string
	params map[string]any
}

// fakeView satisfies the adapter's view seam with a fixed graph key.
type fakeView struct {
	key string
}

func (v fakeView) GraphKey() string                    { return v.key }
func (v fakeView) EnsureReady(_ context.Context) error { return nil }

const testDefaultKey = "default_db"

// fakeEmbedder answers every batch with one fixed vector.
type fakeEmbedder struct {
	vector []float32
}

func (f *fakeEmbedder) EmbedBatch(_ context.Context, texts []string) ([][]float32, error) {
	return [][]float32{slices.Clone(f.vector)}, nil
}

// lookupEntities returns the found entities in the requested UUID order.
func lookupEntities[T any](uuids []string, fetch func(string) (T, bool)) []T {
	out := make([]T, 0, len(uuids))
	for _, uuid := range uuids {
		if entity, ok := fetch(uuid); ok {
			out = append(out, entity)
		}
	}
	return out
}

// fakeScopeSearchers binds one fixed searcher set for every group scope.
type fakeScopeSearchers struct {
	set search.ScopeSearcherSet
}

func (f *fakeScopeSearchers) Searchers(_ []string) (search.ScopeSearcherSet, error) {
	return f.set, nil
}

// bm25OnlyRecipe builds a recipe no vector consumer touches: fulltext
// alone with plain RRF, the shape that must take the zero-vector path.
func bm25OnlyRecipe() *search.Recipe {
	return &search.Recipe{Name: "bm25-only", Scope: search.ScopeNode, Methods: []search.Method{search.MethodBM25}, Reranker: search.RerankerRRF, Limit: 10}
}

func nodeUUIDs(nodes []models.EntityNode) []string {
	out := make([]string, len(nodes))
	for i, node := range nodes {
		out[i] = node.UUID
	}
	return out
}
