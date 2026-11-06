package graphmemory

import (
	"context"
	"errors"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/bolt"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// TestBoltPipelineConstructorsSatisfySimilaritySeam pins the ingestion
// similarity shape of both Bolt partition-bound constructors against the
// pipeline contract. The compile-time assertion in the storage file is the
// build-time gate; this test repeats the check through interface values so
// a drift is reported as a failing test naming the provider, and assigns
// each method value to the contract member's exact signature.
func TestBoltPipelineConstructorsSatisfySimilaritySeam(t *testing.T) {
	t.Parallel()

	memgraph := new(bolt.MemgraphPipelineQueries)
	neo4j := new(bolt.Neo4jPipelineQueries)

	// The contract member's exact signature, taken from the interface and
	// assigned from each constructor: a drift on either side breaks the
	// build. The interface assertions below then fail at run time if a
	// constructor loses a method the seam declares.
	//nolint:staticcheck // the explicit function types are the pin: an inferred type would follow a drift silently
	var (
		_ func(pipelineQueries, context.Context, []float32, int, float64) ([]models.EntityNode, error) = pipelineQueries.NodeSimilarity
		_ func(context.Context, []float32, int, float64) ([]models.EntityNode, error)                  = memgraph.NodeSimilarity
		_ func(context.Context, []float32, int, float64) ([]models.EntityNode, error)                  = neo4j.NodeSimilarity
	)

	for _, tc := range []struct {
		provider string
		value    any
	}{
		{provider: "memgraph", value: memgraph},
		{provider: "neo4j", value: neo4j},
	} {
		if _, ok := tc.value.(boltSimilaritySeam); !ok {
			t.Fatalf("the %s pipeline constructor no longer satisfies the ingestion similarity seam", tc.provider)
		}
	}
}

// recordingScopeSearchers records the group list each scope binding asked
// for and serves an empty searcher set: the delegation tests inspect the
// bound store views, not retrieval.
type recordingScopeSearchers struct {
	groups [][]string
}

func (r *recordingScopeSearchers) Searchers(groupIDs []string) (search.ScopeSearcherSet, error) {
	r.groups = append(r.groups, append([]string(nil), groupIDs...))
	return search.ScopeSearcherSet{}, nil
}

// newTestBoltStorage builds the boundary over a lazy transport root and the
// recording searcher factory. Nothing dials: construction is offline.
func newTestBoltStorage(t *testing.T) (*boltStorage, *recordingScopeSearchers) {
	t.Helper()
	root, err := bolt.NewMemgraph(bolt.Config{
		URI:             "bolt://127.0.0.1:1",
		VectorDimension: 4,
		Metric:          "cosine",
		ConnectTimeout:  time.Second,
		QueryTimeout:    time.Second,
	})
	if err != nil {
		t.Fatalf("bolt.NewMemgraph: %v", err)
	}
	t.Cleanup(func() { _ = root.Close() })

	searchers := &recordingScopeSearchers{}
	storage, err := NewBoltStorage(BoltStorageParts{
		Root:            root,
		Store:           bolt.NewStore(root),
		Searchers:       searchers,
		MemgraphQueries: bolt.NewMemgraphPipelineQueries,
	})
	if err != nil {
		t.Fatalf("NewBoltStorage: %v", err)
	}
	concrete, ok := storage.(*boltStorage)
	if !ok {
		t.Fatalf("NewBoltStorage returned %T, want the Bolt boundary", storage)
	}
	return concrete, searchers
}

// TestBoltScopeBindingDoesNotLeakGroups proves each Scope call binds its own
// group into every store-backed operation set, the hydration reader and the
// searcher factory: two scopes of one storage never share a binding.
func TestBoltScopeBindingDoesNotLeakGroups(t *testing.T) {
	t.Parallel()
	storage, searchers := newTestBoltStorage(t)

	first := storage.Scope(new("group-a"))
	second := storage.Scope(new("group-b"))
	defaultScope := storage.Scope(nil)

	if got := first.episodes.(boltEpisodes).group; got != "group-a" {
		t.Fatalf("first scope episodes bound group %q, want group-a", got)
	}
	if got := second.episodes.(boltEpisodes).group; got != "group-b" {
		t.Fatalf("second scope episodes bound group %q, want group-b", got)
	}
	if got := defaultScope.episodes.(boltEpisodes).group; got != defaultGroupSentinel {
		t.Fatalf("unset scope bound group %q, want the reserved default", got)
	}
	for name, got := range map[string]string{
		"entities":  first.entities.(boltEntities).group,
		"edges":     first.edges.(boltEdges).group,
		"queries":   first.queries.(boltPipelineQueries).group,
		"helpers":   first.helpers.(boltPipelineHelpers).group,
		"deletion":  first.deletion.(boltPipelineDeletion).group,
		"community": first.community.(boltPipelineCommunities).group,
		"reader":    first.reader.(boltHydrationReader).group,
	} {
		if got != "group-a" {
			t.Fatalf("%s bound group %q, want group-a", name, got)
		}
	}
	if second.reader.(boltHydrationReader).group == first.reader.(boltHydrationReader).group {
		t.Fatal("two scopes resolved the same hydration group")
	}

	// The searcher factory was asked once per scope, each with that scope's
	// own group, so a partition-bound searcher can never serve another
	// scope's retrieval.
	want := [][]string{{"group-a"}, {"group-b"}, {defaultGroupSentinel}}
	if len(searchers.groups) != len(want) {
		t.Fatalf("searcher factory calls = %v, want %v", searchers.groups, want)
	}
	for i := range want {
		if len(searchers.groups[i]) != 1 || searchers.groups[i][0] != want[i][0] {
			t.Fatalf("searcher factory call %d = %v, want %v", i, searchers.groups[i], want[i])
		}
	}
}

// fakeBoltReader is the by-UUID hydration surface the reader delegates to.
type fakeBoltReader struct {
	err     error
	group   string
	uuids   []string
	nodes   []models.EntityNode
	byUUIDs map[string]models.EntityNode
	calls   int
}

func (f *fakeBoltReader) GetEntityEdgeByUUIDs(context.Context, string, []string) ([]models.EntityEdge, error) {
	return nil, f.err
}

func (f *fakeBoltReader) GetEntityNodeByUUIDs(_ context.Context, groupID string, uuids []string) ([]models.EntityNode, error) {
	f.calls++
	f.group = groupID
	f.uuids = append([]string(nil), uuids...)
	if f.err != nil {
		return nil, f.err
	}
	return f.nodes, nil
}

func (f *fakeBoltReader) GetCommunityByUUIDs(context.Context, string, []string) ([]models.CommunityNode, error) {
	return nil, f.err
}

func (f *fakeBoltReader) GetEpisodeByUUIDs(context.Context, string, []string) ([]models.EpisodicNode, error) {
	return nil, f.err
}

// TestBoltReaderDelegatesScopeAndPropagatesErrors proves the hydration
// reader passes the bound group and the caller's UUIDs through unchanged,
// and returns the store's error untouched so the search layer classifies
// exactly what the store reported.
func TestBoltReaderDelegatesScopeAndPropagatesErrors(t *testing.T) {
	t.Parallel()
	sentinel := grapherr.NewTransportError("scripted-store", errors.New("connection reset"))
	reader := boltHydrationReader{store: &fakeBoltReader{err: sentinel}, group: "group-a"}

	_, err := reader.NodesByUUIDs(t.Context(), []string{"n1", "n2"})
	if !errors.Is(err, sentinel) {
		t.Fatalf("error = %v, want the store's own error", err)
	}

	store := &fakeBoltReader{}
	reader = boltHydrationReader{store: store, group: "group-b"}
	if _, err := reader.NodesByUUIDs(t.Context(), []string{"n1", "n2"}); err != nil {
		t.Fatalf("NodesByUUIDs: %v", err)
	}
	if store.group != "group-b" {
		t.Fatalf("reader delegated group %q, want group-b", store.group)
	}
	if len(store.uuids) != 2 || store.uuids[0] != "n1" || store.uuids[1] != "n2" {
		t.Fatalf("reader delegated uuids %v, want the caller's order", store.uuids)
	}
}

// TestBoltReaderPreservesHydrationOrder proves the reader returns the
// store's rows in the store's order: hydration is a plain projection, and
// any ordering belongs to the caller that scored the candidates.
func TestBoltReaderPreservesHydrationOrder(t *testing.T) {
	t.Parallel()
	store := &fakeBoltReader{nodes: []models.EntityNode{
		{UUID: "third", Name: "Third"},
		{UUID: "first", Name: "First"},
		{UUID: "second", Name: "Second"},
	}}
	reader := boltHydrationReader{store: store, group: "group-a"}

	nodes, err := reader.NodesByUUIDs(t.Context(), []string{"first", "second", "third"})
	if err != nil {
		t.Fatalf("NodesByUUIDs: %v", err)
	}
	want := []string{"third", "first", "second"}
	for i, node := range nodes {
		if node.UUID != want[i] {
			t.Fatalf("hydration order = %v, want the store's order %v", uuidsOf(nodes), want)
		}
	}
}

// uuidsOf projects the UUIDs of a node slice for failure messages.
func uuidsOf(nodes []models.EntityNode) []string {
	out := make([]string, 0, len(nodes))
	for _, node := range nodes {
		out = append(out, node.UUID)
	}
	return out
}

// TestBoltUnlabeledEndpointHasNoPath pins the documented asymmetry: Bolt
// renders label alternation as OR expressions, so the label-free fallback
// that exists for the FalkorDB plan reports no match without an error.
func TestBoltUnlabeledEndpointHasNoPath(t *testing.T) {
	t.Parallel()
	matched, err := boltScopeSupport{}.CommunityEndpointsUnlabeled(t.Context(), "community-1", "entity-1")
	if err != nil {
		t.Fatalf("the unlabeled path must not fail: %v", err)
	}
	if matched {
		t.Fatal("Bolt has no unlabeled match path, so no match may be reported")
	}
}

// TestNewBoltStorageRejectsIncompleteParts pins the construction validation.
func TestNewBoltStorageRejectsIncompleteParts(t *testing.T) {
	t.Parallel()
	root, err := bolt.NewMemgraph(bolt.Config{
		URI:             "bolt://127.0.0.1:1",
		VectorDimension: 4,
		Metric:          "cosine",
		ConnectTimeout:  time.Second,
		QueryTimeout:    time.Second,
	})
	if err != nil {
		t.Fatalf("bolt.NewMemgraph: %v", err)
	}
	t.Cleanup(func() { _ = root.Close() })
	store := bolt.NewStore(root)
	searchers := &recordingScopeSearchers{}

	for _, tc := range []struct {
		name  string
		parts BoltStorageParts
	}{
		{"no root", BoltStorageParts{Store: store, Searchers: searchers, MemgraphQueries: bolt.NewMemgraphPipelineQueries}},
		{"no store", BoltStorageParts{Root: root, Searchers: searchers, MemgraphQueries: bolt.NewMemgraphPipelineQueries}},
		{"no searchers", BoltStorageParts{Root: root, Store: store, MemgraphQueries: bolt.NewMemgraphPipelineQueries}},
		{"no pipeline constructor", BoltStorageParts{Root: root, Store: store, Searchers: searchers}},
		{
			"both pipeline constructors",
			BoltStorageParts{
				Root: root, Store: store, Searchers: searchers,
				MemgraphQueries: bolt.NewMemgraphPipelineQueries,
				Neo4jQueries:    bolt.NewNeo4jPipelineQueries,
			},
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if _, err := NewBoltStorage(tc.parts); err == nil {
				t.Fatal("incomplete parts must be rejected")
			}
		})
	}
}

// TestBoltScopeDelegationReachesTransport proves the bound seams are wired
// to the transport rather than left nil: a read and the ingestion
// similarity lookup both reach a dead address and return the transport's
// classified failure instead of panicking on a missing collaborator.
func TestBoltScopeDelegationReachesTransport(t *testing.T) {
	t.Parallel()
	storage, _ := newTestBoltStorage(t)
	scope := storage.Scope(new("group-a"))

	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()

	if _, err := scope.episodes.GetByUUID(ctx, "missing"); err == nil {
		t.Fatal("a read against a dead address must fail")
	} else if _, ok := errors.AsType[*grapherr.Error](err); !ok {
		t.Fatalf("read error %T is not classified: %v", err, err)
	}

	if _, err := scope.queries.NodeSimilarity(ctx, []float32{1, 0, 0, 0}, 5, 0.1); err == nil {
		t.Fatal("the vector similarity lookup against a dead address must fail")
	} else if _, ok := errors.AsType[*grapherr.Error](err); !ok {
		t.Fatalf("similarity error %T is not classified: %v", err, err)
	}
}

// TestBoltAssembledQueriesSatisfyPipelineContract is the drift gate for the
// pipeline contract at the composition root: the ASSEMBLED per-scope value
// (the store-backed lookups plus the partition-bound similarity seam)
// satisfies pipelineQueries directly, which a constructor-only assertion
// cannot show. Assigning the assembled value to the contract is checked at
// compile time; the call below then proves the assembled value is actually
// wired, because its similarity member reaches the transport and fails
// there instead of panicking on a nil collaborator.
func TestBoltAssembledQueriesSatisfyPipelineContract(t *testing.T) {
	t.Parallel()
	storage, _ := newTestBoltStorage(t)
	scope := storage.Scope(new("group-a"))

	// The scope's queries field is typed by the contract itself, so both
	// halves of the assembled value are exercised exactly as the pipeline
	// sees them: the store-backed lookup and the similarity seam. Each must
	// reach the transport and fail there, which is only true when the
	// assembly actually wired it.
	ctx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()

	if _, err := scope.queries.NodeSimilarity(ctx, []float32{1, 0, 0, 0}, 5, 0.1); err == nil {
		t.Fatal("the assembled similarity member must reach the transport and fail without a server")
	} else if _, ok := errors.AsType[*grapherr.Error](err); !ok {
		t.Fatalf("similarity error %T is not classified: %v", err, err)
	}

	if _, err := scope.queries.NodesByNames(ctx, []string{"anything"}); err == nil {
		t.Fatal("the assembled store-backed lookup must reach the transport and fail without a server")
	} else if _, ok := errors.AsType[*grapherr.Error](err); !ok {
		t.Fatalf("lookup error %T is not classified: %v", err, err)
	}
}

// failingScopeSearchers is a factory that rejects every scope.
type failingScopeSearchers struct{ err error }

func (f failingScopeSearchers) Searchers([]string) (search.ScopeSearcherSet, error) {
	return search.ScopeSearcherSet{}, f.err
}

// newBoltTestStorageWith builds the boundary over a lazy transport root and
// lets a test replace parts after the defaults are filled.
func newBoltTestStorageWith(t *testing.T, mutate func(*BoltStorageParts)) *boltStorage {
	t.Helper()
	root, err := bolt.NewMemgraph(bolt.Config{
		URI:             "bolt://127.0.0.1:1",
		VectorDimension: 4,
		Metric:          "cosine",
		ConnectTimeout:  time.Second,
		QueryTimeout:    time.Second,
	})
	if err != nil {
		t.Fatalf("bolt.NewMemgraph: %v", err)
	}
	t.Cleanup(func() { _ = root.Close() })

	parts := BoltStorageParts{
		Root:            root,
		Store:           bolt.NewStore(root),
		Searchers:       &recordingScopeSearchers{},
		MemgraphQueries: bolt.NewMemgraphPipelineQueries,
	}
	mutate(&parts)
	storage, err := NewBoltStorage(parts)
	if err != nil {
		t.Fatalf("NewBoltStorage: %v", err)
	}
	return storage.(*boltStorage)
}

// TestBoltPipelineConstructorFailureIsExplicit proves a rejected pipeline
// binding surfaces as a classified, actionable error at lookup time
// instead of leaving a nil seam that panics or answers with empty results.
func TestBoltPipelineConstructorFailureIsExplicit(t *testing.T) {
	t.Parallel()
	cause := errors.New("vector engine unavailable")
	storage := newBoltTestStorageWith(t, func(parts *BoltStorageParts) {
		parts.MemgraphQueries = func(*bolt.Root, bolt.SearchPartition, search.EntityReader) (*bolt.MemgraphPipelineQueries, error) {
			return nil, cause
		}
	})
	scope := storage.Scope(new("group-a"))

	_, err := scope.queries.NodeSimilarity(t.Context(), []float32{1, 0, 0, 0}, 5, 0.1)
	if err == nil {
		t.Fatal("a rejected pipeline binding must fail the similarity lookup")
	}
	if !errors.Is(err, cause) {
		t.Fatalf("error %v does not carry the constructor cause", err)
	}
	classified, ok := errors.AsType[*grapherr.Error](err)
	if !ok || classified.Kind != grapherr.KindValidation {
		t.Fatalf("error %T is not a classified Validation failure: %v", err, err)
	}
	if !strings.Contains(err.Error(), "ingestion similarity lookup is unavailable") {
		t.Fatalf("error %q does not state which lookup is unavailable", err)
	}
}

// TestBoltSearcherFactoryFailureIsExplicit proves a rejected scope searcher
// is reported by every support and community read, instead of those reads
// answering with an empty success.
func TestBoltSearcherFactoryFailureIsExplicit(t *testing.T) {
	t.Parallel()
	cause := errors.New("partition rejected")
	storage := newBoltTestStorageWith(t, func(parts *BoltStorageParts) {
		parts.Searchers = failingScopeSearchers{err: cause}
	})
	scope := storage.Scope(new("group-a"))

	ctx := t.Context()
	checks := map[string]error{
		"neighbor projection": func() error {
			_, err := scope.community.NeighborsWithCounts(ctx, "node-1")
			return err
		}(),
		"membership lookup": func() error {
			_, _, err := scope.community.MembershipCommunity(ctx, "entity-1")
			return err
		}(),
		"neighbor communities": func() error {
			_, err := scope.community.NeighborCommunities(ctx, "entity-1")
			return err
		}(),
		"labeled endpoint match": func() error {
			_, err := scope.community.CommunityEndpointsLabeled(ctx, "community-1", "entity-1")
			return err
		}(),
		"embedding load": func() error {
			_, err := scope.embeddings.NodeEmbeddingsByUUIDs(ctx, []string{"node-1"})
			return err
		}(),
		"mention count": func() error {
			_, err := scope.mentions.MentionCounts(ctx, []string{"node-1"})
			return err
		}(),
	}
	for name, err := range checks {
		if err == nil {
			t.Fatalf("%s answered with an empty success after the factory rejected the scope", name)
		}
		if !errors.Is(err, cause) {
			t.Fatalf("%s error %v does not carry the factory cause", name, err)
		}
		if _, ok := errors.AsType[*grapherr.Error](err); !ok {
			t.Fatalf("%s error %T is not classified", name, err)
		}
	}
}
