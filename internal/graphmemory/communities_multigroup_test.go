package graphmemory

import (
	"context"
	"fmt"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// Multi-group community rebuild regression (code review F01): each
// group's community nodes, HAS_MEMBER edges and endpoint matches must
// dispatch only through that group's own graph, never a borrowed view.
// The scripted seams record the dispatched graph keys; no live server is
// involved.

// viewRoutingRecorder captures the graph key every community write was
// dispatched through: the wrapped repos seam stamps one key per bundle.
type viewRoutingRecorder struct {
	mu       sync.Mutex
	nodeKeys []string // graph key per saved community node, in save order
	edgeKeys []string // graph key per saved membership edge, in save order
}

func (r *viewRoutingRecorder) recordNodes(key string, n int) {
	r.mu.Lock()
	for range n {
		r.nodeKeys = append(r.nodeKeys, key)
	}
	r.mu.Unlock()
}

func (r *viewRoutingRecorder) recordEdges(key string, n int) {
	r.mu.Lock()
	for range n {
		r.edgeKeys = append(r.edgeKeys, key)
	}
	r.mu.Unlock()
}

func (r *viewRoutingRecorder) routedNodeKeys() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.nodeKeys)
}

func (r *viewRoutingRecorder) routedEdgeKeys() []string {
	r.mu.Lock()
	defer r.mu.Unlock()
	return slices.Clone(r.edgeKeys)
}

// viewRoutedNodeStore and viewRoutedMembershipStore stamp the bundle's
// graph key onto each persisted value while delegating to the underlying
// fake, so the plain saved-value helpers keep working.
type viewRoutedNodeStore struct {
	inner communityNodeStore
	key   string
	rec   *viewRoutingRecorder
}

func (s viewRoutedNodeStore) SaveBatch(ctx context.Context, nodes []models.CommunityNode) error {
	if err := s.inner.SaveBatch(ctx, nodes); err != nil {
		return err
	}
	s.rec.recordNodes(s.key, len(nodes))
	return nil
}

type viewRoutedMembershipStore struct {
	inner membershipStore
	key   string
	rec   *viewRoutingRecorder
}

func (s viewRoutedMembershipStore) SaveMembershipBatch(ctx context.Context, edges []models.CommunityMembershipEdge) error {
	if err := s.inner.SaveMembershipBatch(ctx, edges); err != nil {
		return err
	}
	s.rec.recordEdges(s.key, len(edges))
	return nil
}

// wrapReposWithViewRouting rebinds the env's repos seam so community
// writes record the graph key of the view the bundle was built from.
// Must run after installCommunityFakes, which resets the seam.
func wrapReposWithViewRouting(env *scriptedEnv, rec *viewRoutingRecorder) {
	inner := env.g.reposFor
	env.g.reposFor = func(view *driver.GraphView) repoBundle {
		bundle := inner(view)
		key := view.GraphKey()
		bundle.communityNodes = viewRoutedNodeStore{inner: bundle.communityNodes, key: key, rec: rec}
		bundle.memberships = viewRoutedMembershipStore{inner: bundle.memberships, key: key, rec: rec}
		return bundle
	}
}

// seedMultigroupEntities seeds one fully connected entity cluster into a
// single group: the fake query seam returns it only for that group and
// the env store hydrates it. Label propagation folds the cluster into
// exactly one community with one membership edge per entity.
func seedMultigroupEntities(env *scriptedEnv, q *fakeCommunityQueries, groupID string, n int, prefix string) []models.EntityNode {
	entities := make([]models.EntityNode, 0, n)
	for i := range n {
		uuid := fmt.Sprintf("%s-%d", prefix, i)
		entities = append(entities, models.EntityNode{
			UUID:      uuid,
			GroupID:   groupID,
			Name:      fmt.Sprintf("%s entity %d", prefix, i),
			Summary:   fmt.Sprintf("Summary of %s entity %d", prefix, i),
			Labels:    []string{"Entity"},
			CreatedAt: time.Date(2026, 1, 15, 10, 0, 0, 0, time.UTC),
		})
	}
	for _, node := range entities {
		neighbors := make([]communityNeighbor, 0, n-1)
		for _, other := range entities {
			if other.UUID != node.UUID {
				neighbors = append(neighbors, communityNeighbor{NodeUUID: other.UUID, EdgeCount: 1})
			}
		}
		q.neighbors[node.UUID] = neighbors
		env.store.mu.Lock()
		env.store.entities[node.UUID] = node
		env.store.mu.Unlock()
	}
	q.entitiesByGroup[groupID] = entities
	return entities
}

func TestBuildCommunitiesMultiGroupWritesOwnGraph(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	q := newFakeCommunityQueries()
	s := newFakeCommunityStores()
	installCommunityFakes(env, q, s)
	summaryResponseEnv(env)

	// Disjoint entity UUIDs per group: a rebuild routed into the wrong
	// graph would resolve endpoints against entities that do not exist
	// there. Different cluster sizes (3 vs 4) keep the two groups
	// distinguishable in every assertion.
	const groupOne, groupTwo = "groupone", "grouptwo"
	q.entitiesByGroup = map[string][]models.EntityNode{}
	one := seedMultigroupEntities(env, q, groupOne, 3, "one")
	two := seedMultigroupEntities(env, q, groupTwo, 4, "two")

	rec := &viewRoutingRecorder{}
	wrapReposWithViewRouting(env, rec)

	communities, edges, err := env.g.BuildCommunities(t.Context(), []string{groupOne, groupTwo})
	if err != nil {
		t.Fatalf("BuildCommunities: %v", err)
	}

	// Both groups rebuilt: each group's old communities dropped exactly
	// once before its rebuild.
	if got := q.removalsFor(groupOne); got != 1 {
		t.Fatalf("remove ran %d times for %s, want 1", got, groupOne)
	}
	if got := q.removalsFor(groupTwo); got != 1 {
		t.Fatalf("remove ran %d times for %s, want 1", got, groupTwo)
	}

	// Return order matches the requested group order: one community per
	// group, group one's edges before group two's.
	if len(communities) != 2 {
		t.Fatalf("communities = %d, want one per group (2)", len(communities))
	}
	if communities[0].GroupID != groupOne || communities[1].GroupID != groupTwo {
		t.Fatalf("community group order = [%s %s], want [%s %s]",
			communities[0].GroupID, communities[1].GroupID, groupOne, groupTwo)
	}
	if len(edges) != len(one)+len(two) {
		t.Fatalf("membership edges = %d, want one per entity (%d)", len(edges), len(one)+len(two))
	}
	ownGroup := map[string]string{}
	for _, node := range one {
		ownGroup[node.UUID] = groupOne
	}
	for _, node := range two {
		ownGroup[node.UUID] = groupTwo
	}
	for i, edge := range edges {
		want := groupOne
		if i >= len(one) {
			want = groupTwo
		}
		if edge.GroupID != want {
			t.Fatalf("edge %d group = %s, want %s (requested group order)", i, edge.GroupID, want)
		}
		if own := ownGroup[edge.TargetNodeUUID]; own != want {
			t.Fatalf("edge %d targets entity of group %s, want a %s member", i, own, want)
		}
	}

	// Every community node persisted through its own group's graph, with
	// its name embedding already attached.
	savedNodes := s.savedCommunities()
	nodeKeys := rec.routedNodeKeys()
	if len(savedNodes) != 2 || len(nodeKeys) != len(savedNodes) {
		t.Fatalf("saved communities = %d with keys %v, want 2 paired saves", len(savedNodes), nodeKeys)
	}
	for i, node := range savedNodes {
		if nodeKeys[i] != node.GroupID {
			t.Fatalf("community of group %s saved through graph %q, want its own graph", node.GroupID, nodeKeys[i])
		}
		if node.NameEmbedding == nil {
			t.Fatalf("community of group %s saved without its name embedding", node.GroupID)
		}
	}

	// Every HAS_MEMBER edge persisted through its own group's graph.
	savedEdges := s.savedMemberships()
	edgeKeys := rec.routedEdgeKeys()
	if len(savedEdges) != len(one)+len(two) || len(edgeKeys) != len(savedEdges) {
		t.Fatalf("saved memberships = %d with keys %v, want %d paired saves", len(savedEdges), edgeKeys, len(one)+len(two))
	}
	for i, edge := range savedEdges {
		if edgeKeys[i] != edge.GroupID {
			t.Fatalf("membership of group %s saved through graph %q, want its own graph", edge.GroupID, edgeKeys[i])
		}
	}

	// Endpoint resolution stayed per group too: exactly one match per
	// membership edge, each through the edge's own graph.
	matchCounts := map[string]int{}
	for _, key := range q.matchGraphKeys() {
		matchCounts[key]++
	}
	if matchCounts[groupOne] != len(one) || matchCounts[groupTwo] != len(two) {
		t.Fatalf("endpoint match graph keys = %v, want %d through %s and %d through %s",
			q.matchGraphKeys(), len(one), groupOne, len(two), groupTwo)
	}
}
