package graphmemory

import (
	"context"
	"errors"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// falkorStorage binds the FalkorDB persistence adapter to the backend
// neutral storage contracts.
type falkorStorage struct {
	root   *driver.Root
	scoped func(groupID *string) scopedStorage
}

// NewFalkorStorage wraps the FalkorDB root as the backend-neutral storage
// boundary. The root is lazy: no connection is established here. The
// caller keeps ownership of the value and must call Close.
func NewFalkorStorage(root *driver.Root) (Storage, error) {
	if root == nil {
		return nil, grapherr.NewValidationError(opNewGraphMemory, "the FalkorDB root is required: pass the root the composition root constructed")
	}
	return newFalkorStorage(root, similarityQueries{root: root}), nil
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
	exec := searchExecutor{root: root}
	return &falkorStorage{
		root: root,
		scoped: func(groupID *string) scopedStorage {
			view := root.View(groupID)
			bound := persistence.Scope(groupID)
			lookups := bound.Lookups()
			community := bound.CommunityQueries()
			searchers, reader, embeddings, distances, mentions := falkorSearchSeams(exec, view)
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
				userContext: scopedUserContext{
					names: lookups.FindUserContextNodes,
					facts: bound.Edges().ReadUserContextFacts,
				},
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
				searchers:  searchers,
				reader:     reader,
				embeddings: embeddings,
				distances:  distances,
				mentions:   mentions,
			}
		},
	}
}

type scopedUserContext struct {
	names func(context.Context, string) ([]string, error)
	facts func(context.Context, string, time.Time, int, []float32, float64) ([]models.EntityEdge, error)
}

func (r scopedUserContext) FindUserContextNodes(ctx context.Context, pattern string) ([]string, error) {
	return r.names(ctx, pattern)
}

func (r scopedUserContext) ReadUserContextFacts(ctx context.Context, nodeUUID string, at time.Time, limit int, vector []float32, minScore float64) ([]models.EntityEdge, error) {
	return r.facts(ctx, nodeUUID, at, limit, vector, minScore)
}

// falkorSearchSeams builds the search collaborator set of one scope over
// the scope's borrowed view. The four constructors reject only nil
// collaborators, and both are constructed here, so a rejection cannot
// occur; if one ever did, its seam stays nil and the search layer names
// the missing collaborator rather than degrading silently.
func falkorSearchSeams(exec searchExecutor, view *driver.GraphView) (search.ScopeSearchers, search.EntityReader, search.EmbeddingReader, search.NodeDistanceRanker, search.MentionCounter) {
	var (
		searchers  search.ScopeSearchers
		embeddings search.EmbeddingReader
		distances  search.NodeDistanceRanker
		mentions   search.MentionCounter
	)
	if built, err := driver.NewProductionScopeSearchers(exec, view, exec.root.RelationshipVectorSupported); err == nil {
		searchers = built
	}
	if built, err := driver.NewProductionEmbeddings(exec, view); err == nil {
		embeddings = built
	}
	if built, err := driver.NewProductionDistances(exec, view); err == nil {
		distances = built
	}
	if built, err := driver.NewProductionMentions(exec, view); err == nil {
		mentions = built
	}
	return searchers, viewReader{view: view}, embeddings, distances, mentions
}

// searchExecutor adapts the root driver's raw statement dispatch to the
// FalkorDB adapter's Executor seam; the searcher gates readiness through
// the view, so this adapter only dispatches.
type searchExecutor struct{ root *driver.Root }

// Execute dispatches one statement through the root.
func (e searchExecutor) Execute(ctx context.Context, key, query string, params map[string]any) ([]map[string]any, error) {
	return e.root.Execute(ctx, key, query, params)
}

// viewReader hydrates candidate UUIDs through the driver's typed
// repositories over the scope's view. The repositories' read projections
// omit the stored vectors; the MMR paths load those through the embedding
// reader instead.
type viewReader struct {
	view *driver.GraphView
}

// EdgesByUUIDs hydrates relationship candidates.
func (r viewReader) EdgesByUUIDs(ctx context.Context, uuids []string) ([]models.EntityEdge, error) {
	return r.view.Edges().GetEntityEdgeByUUIDs(ctx, uuids)
}

// NodesByUUIDs hydrates entity candidates.
func (r viewReader) NodesByUUIDs(ctx context.Context, uuids []string) ([]models.EntityNode, error) {
	return r.view.EntityNodes().GetByUUIDs(ctx, uuids)
}

// CommunitiesByUUIDs hydrates community candidates.
func (r viewReader) CommunitiesByUUIDs(ctx context.Context, uuids []string) ([]models.CommunityNode, error) {
	return r.view.Communities().GetByUUIDs(ctx, uuids)
}

// EpisodesByUUIDs hydrates episode candidates.
func (r viewReader) EpisodesByUUIDs(ctx context.Context, uuids []string) ([]models.EpisodicNode, error) {
	return r.view.Episodes().GetByUUIDs(ctx, uuids)
}

// isNotFound reports whether err marks a lookup that found no record. Two
// sentinels mean the same thing here: the shared taxonomy's
// grapherr.ErrNotFound, which every newer adapter wraps, and the FalkorDB
// adapter's own driver.ErrNotFound, which its not-found errors have wrapped
// since before the shared taxonomy existed. Accepting both keeps adapter
// packages out of the callers above the boundary and avoids rewriting
// adapter errors at the seam.
func isNotFound(err error) bool {
	return errors.Is(err, grapherr.ErrNotFound) || driver.IsNotFound(err)
}

// similarityQueries is the ingestion similarity candidate lookup: the one
// query the pipeline still runs through this package. The statement pair,
// the exact/approximate dispatch and the row decoding belong to the
// FalkorDB adapter; this seam keeps the query's width validation, which
// the root owns and which must run before any dispatch.
type similarityQueries struct{ root *driver.Root }

func (q similarityQueries) nodeSimilarity(ctx context.Context, view *driver.GraphView, vector []float32, groupID string, limit int, minScore float64) ([]models.EntityNode, error) {
	const op = "node-similarity"
	// The root's configured width is the authority: the index DDL builds
	// it and stored batches are prevalidated against it, so a deployment
	// on a non-default width must not have its queries rejected here.
	if err := embedder.CheckQuery(vector, q.root.VectorDimension()); err != nil {
		return nil, grapherr.NewValidationError(op, err.Error())
	}
	return q.root.IngestionNodeSimilarity(ctx, view, vector, groupID, limit, minScore)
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

var _ Storage = (*falkorStorage)(nil)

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
