package graphmemory

import (
	"context"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// falkorStorage binds the FalkorDB persistence adapter to the backend
// neutral storage contracts.
type falkorStorage struct {
	root   *driver.Root
	scoped func(groupID *string) scopedStorage
}

// newFalkorStorage assembles the FalkorDB storage boundary over the root
// the composition root constructed. similar serves the similarity
// candidate lookup the pipeline contract still exposes from this package.
//
// The adapter's operation sets are unexported and cannot be named here, so
// the per-scope assembly lives inside the closure below: it is the single
// place the bundle is put together.
func newFalkorStorage(root *driver.Root, similar similarityQueries) *falkorStorage {
	persistence := driver.NewFalkorPersistence(root)
	return &falkorStorage{
		root: root,
		scoped: func(groupID *string) scopedStorage {
			view := root.View(groupID)
			bound := persistence.Scope(groupID)
			lookups := bound.Lookups()
			community := bound.CommunityQueries()
			return scopedStorage{
				episodes:    bound.Episodes(),
				entities:    bound.Entities(),
				edges:       bound.Edges(),
				sagas:       bound.Sagas(),
				communities: bound.Communities(),
				memberships: bound.Memberships(),
				queries: scopedQueries{
					prior:    lookups.PriorEpisodes,
					names:    lookups.NodesByNames,
					saga:     lookups.SagaByName,
					previous: lookups.SagaPreviousEpisode,
					similar: func(ctx context.Context, vector []float32, limit int, minScore float64) ([]models.EntityNode, error) {
						return similar.nodeSimilarity(ctx, view, vector, view.GroupID(), limit, minScore)
					},
				},
				helpers:  bound.Helpers(),
				removal:  bound.Removal(),
				deletion: bound.Deletion(),
				community: scopedCommunities{
					groupEntities: community.GroupEntities,
					neighborsWithCounts: func(ctx context.Context, nodeUUID string) ([]NeighborCount, error) {
						neighbors, err := community.NeighborsWithCounts(ctx, nodeUUID)
						if err != nil {
							return nil, err
						}
						counts := make([]NeighborCount, 0, len(neighbors))
						for _, neighbor := range neighbors {
							counts = append(counts, NeighborCount{NodeUUID: neighbor.NodeUUID, EdgeCount: neighbor.EdgeCount})
						}
						return counts, nil
					},
					removeGroups:        community.RemoveGroups,
					membership:          community.MembershipCommunity,
					neighborCommunities: community.NeighborCommunities,
					endpointsLabeled:    community.CommunityEndpointsLabeled,
					endpointsUnlabeled:  community.CommunityEndpointsUnlabeled,
				},
			}
		},
	}
}

// Scope returns the operations bound to one group scope.
func (s *falkorStorage) Scope(groupID *string) scopedStorage {
	return s.scoped(groupID)
}

// VectorDimension reports the configured vector width of the backend.
func (s *falkorStorage) VectorDimension() int {
	return s.root.VectorDimension()
}

// DeleteGroup deletes one group's data from the backend.
func (s *falkorStorage) DeleteGroup(ctx context.Context, groupID string) error {
	return s.root.DeleteGroup(ctx, groupID)
}

// Close releases the backend's owned resources.
func (s *falkorStorage) Close() error {
	return s.root.Close()
}

var _ storage = (*falkorStorage)(nil)

// scopedQueries implements the pipeline query contract for one scope: the
// four store lookups delegate to the adapter, the similarity candidate
// lookup runs in this package until the search extraction owns it.
type scopedQueries struct {
	prior    func(context.Context, time.Time, models.SourceKind, int) ([]models.EpisodicNode, error)
	names    func(context.Context, []string) ([]models.EntityNode, error)
	similar  func(context.Context, []float32, int, float64) ([]models.EntityNode, error)
	saga     func(context.Context, string) (models.SagaNode, bool, error)
	previous func(context.Context, string, string) (string, bool, error)
}

// PriorEpisodes returns the prior-episode window of one source.
func (q scopedQueries) PriorEpisodes(ctx context.Context, reference time.Time, source models.SourceKind, limit int) ([]models.EpisodicNode, error) {
	return q.prior(ctx, reference, source, limit)
}

// NodesByNames looks up entity nodes by exact name.
func (q scopedQueries) NodesByNames(ctx context.Context, names []string) ([]models.EntityNode, error) {
	return q.names(ctx, names)
}

// NodeSimilarity returns the similarity candidates of one query vector.
func (q scopedQueries) NodeSimilarity(ctx context.Context, vector []float32, limit int, minScore float64) ([]models.EntityNode, error) {
	return q.similar(ctx, vector, limit, minScore)
}

// SagaByName returns the saga of one name.
func (q scopedQueries) SagaByName(ctx context.Context, name string) (models.SagaNode, bool, error) {
	return q.saga(ctx, name)
}

// SagaPreviousEpisode returns the saga's episode preceding the current one.
func (q scopedQueries) SagaPreviousEpisode(ctx context.Context, sagaUUID, currentEpisodeUUID string) (string, bool, error) {
	return q.previous(ctx, sagaUUID, currentEpisodeUUID)
}

// scopedCommunities implements the community machinery contract for one
// scope. The neighbor projection converts the adapter's element type into
// the contract's; every other operation is a direct delegation.
type scopedCommunities struct {
	groupEntities       func(context.Context) ([]models.EntityNode, error)
	neighborsWithCounts func(context.Context, string) ([]NeighborCount, error)
	removeGroups        func(context.Context) error
	membership          func(context.Context, string) (models.CommunityNode, bool, error)
	neighborCommunities func(context.Context, string) ([]models.CommunityNode, error)
	endpointsLabeled    func(context.Context, string, string) (bool, error)
	endpointsUnlabeled  func(context.Context, string, string) (bool, error)
}

// GroupEntities lists the bound scope's entities for the projection.
func (c scopedCommunities) GroupEntities(ctx context.Context) ([]models.EntityNode, error) {
	return c.groupEntities(ctx)
}

// NeighborsWithCounts returns the neighbor projection of one node.
func (c scopedCommunities) NeighborsWithCounts(ctx context.Context, nodeUUID string) ([]NeighborCount, error) {
	return c.neighborsWithCounts(ctx, nodeUUID)
}

// RemoveGroups deletes the bound scope's communities.
func (c scopedCommunities) RemoveGroups(ctx context.Context) error {
	return c.removeGroups(ctx)
}

// MembershipCommunity returns the community already containing one entity.
func (c scopedCommunities) MembershipCommunity(ctx context.Context, entityUUID string) (models.CommunityNode, bool, error) {
	return c.membership(ctx, entityUUID)
}

// NeighborCommunities returns the communities of one entity's neighbors.
func (c scopedCommunities) NeighborCommunities(ctx context.Context, entityUUID string) ([]models.CommunityNode, error) {
	return c.neighborCommunities(ctx, entityUUID)
}

// CommunityEndpointsLabeled reports the label-matched endpoint resolution.
func (c scopedCommunities) CommunityEndpointsLabeled(ctx context.Context, communityUUID, entityUUID string) (bool, error) {
	return c.endpointsLabeled(ctx, communityUUID, entityUUID)
}

// CommunityEndpointsUnlabeled reports the label-free fallback resolution.
func (c scopedCommunities) CommunityEndpointsUnlabeled(ctx context.Context, communityUUID, entityUUID string) (bool, error) {
	return c.endpointsUnlabeled(ctx, communityUUID, entityUUID)
}
