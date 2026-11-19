// Backend-neutral storage contracts. These definitions are the operation
// boundary the storage adapters implement structurally; no adapter imports
// this file's types. Scope is bound once per operation by Scope; operation
// methods carry no scope, query text, or backend discriminator.
//
// The package doc lives in doc.go.

package graphmemory

import (
	"context"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// groupScope is the resolved, validated storage scope of one operation.
// Resolution rule shared by every backend: a nil caller group and the
// explicit underscore name both resolve to the reserved default sentinel;
// every other value, including the explicit empty string, is kept
// verbatim. Backends map the sentinel to their own default target
// (FalkorDB: graph key default_db; Bolt: the reserved default partition).
type groupScope struct {
	// GroupID is the in-graph group identifier: the default sentinel for
	// nil and underscore callers, the caller's value verbatim otherwise.
	GroupID string
	// Explicit reports whether the caller supplied the group explicitly
	// (underscore counts as explicit).
	Explicit bool
}

// defaultGroupSentinel names the reserved default group. It is the value
// stored in-graph for unset groups and must not collide with a real group.
const defaultGroupSentinel = "_"

// resolveGroupScopeValue applies the shared scope rule as a pure function.
// groupID nil means the default scope. The explicit empty string is
// preserved; entry-point validation of it happens at the public API, not
// here, matching today's FalkorDB mapping order.
func resolveGroupScopeValue(groupID *string) groupScope {
	// nil -> default sentinel, Explicit false; "_" -> default sentinel,
	// Explicit true; every other value (including "") verbatim, Explicit
	// true. Table-driven tests pin each row.
	if groupID == nil {
		return groupScope{GroupID: defaultGroupSentinel}
	}
	return groupScope{GroupID: *groupID, Explicit: true}
}

// Storage is the lifecycle boundary of the selected backend. Consumer:
// GraphMemory construction and lifecycle (Close, DeleteGroup) plus the
// composition root, which constructs the concrete adapter and injects it.
// Construction stays network-lazy: every method may establish the
// connection/readiness within the caller's context deadline.
//
// The name is exported because the composition root outside this package
// must name it as the parameter type it passes to New. Scope returns the
// unexported per-scope bundle, so only this package can implement the
// boundary: per-scope assembly stays consumer-owned, and adapters satisfy
// the bundle's seams structurally.
type Storage interface {
	// Scope resolves the storage operations bound to one validated group.
	// It performs no I/O beyond what readiness lazily requires and must be
	// safe for concurrent use.
	Scope(groupID *string) scopedStorage
	// VectorDimension reports the configured vector width that stored and
	// query vectors must carry (construction-time agreement check).
	VectorDimension() int
	// DeleteGroup deletes only the requested group's data, idempotently;
	// never shared schema, other groups, or the database itself.
	DeleteGroup(ctx context.Context, groupID string) error
	// Close stops admission, cancels owned work, drains admitted
	// operations, then closes owned resources exactly once.
	Close() error
}

// scopedStorage bundles every per-scope operation set. One resolved value
// serves one whole public operation. Consumer: GraphMemory orchestrator.
type scopedStorage struct {
	episodes    storeEpisodes
	entities    storeEntities
	edges       storeEdges
	sagas       storeSagas
	communities storeCommunities
	memberships storeMemberships
	queries     pipelineQueries
	helpers     pipelineHelpers
	removal     pipelineRemoval
	deletion    pipelineDeletion
	community   pipelineCommunities
	userContext participantReader
	// Search seams supply search.Deps' storage-backed members; the
	// orchestrator adds its own embedder, reranker, dimension and bound.
	searchers  search.ScopeSearchers
	reader     search.EntityReader
	embeddings search.EmbeddingReader
	distances  search.NodeDistanceRanker
	mentions   search.MentionCounter
}

type participantReader interface {
	FindUserContextNodes(ctx context.Context, namePattern string) ([]string, error)
	ReadUserContextFacts(ctx context.Context, nodeUUID string, evaluatedAt time.Time, limit int, vector []float32, minScore float64) ([]models.EntityEdge, error)
}

// storeEpisodes persists and retrieves episodic nodes. Consumer:
// AddEpisode/BulkAddEpisodes pipeline, episode removal, episode lookup.
// Mirrors today's episodesStore (graphmemory.go) minus the view parameter.
type storeEpisodes interface {
	GetByUUID(ctx context.Context, uuid string) (models.EpisodicNode, error)
	GetByUUIDs(ctx context.Context, uuids []string) ([]models.EpisodicNode, error)
	SaveBatch(ctx context.Context, episodes []models.EpisodicNode) error
}

// storeEntities persists entity nodes. Consumer: extraction pipeline,
// summary rebuilds, triplet endpoint resolution, node removal. Mirrors
// entitiesStore. GetByUUIDs is the group-scoped plural read; node removal
// reuses it with a one-element slice as its existence check, where an absent
// UUID and one owned by another group are both simply absent.
type storeEntities interface {
	SaveBatch(ctx context.Context, nodes []models.EntityNode) error
	GetByUUIDs(ctx context.Context, uuids []string) ([]models.EntityNode, error)
}

// storeEdges persists and retrieves relationships. Consumer: extraction
// pipeline, edge deletion support updates, incident reads. Mirrors
// edgesStore. Batch methods validate the complete batch before the first
// semantic write and preserve sequential-write partial outcomes.
type storeEdges interface {
	SaveEntityEdgeBatch(ctx context.Context, edges []models.EntityEdge) error
	SaveMentionsBatch(ctx context.Context, edges []models.MentionsEdge) error
	SaveNextEpisodeBatch(ctx context.Context, edges []models.NextEpisodeEdge) error
	SaveHasEpisodeBatch(ctx context.Context, edges []models.HasEpisodeEdge) error
	SaveEpisodeGetOrUpdate(ctx context.Context, episode models.EpisodicNode) (models.EpisodicNode, error)
	GetEntityEdgeByUUIDs(ctx context.Context, uuids []string) ([]models.EntityEdge, error)
}

// storeSagas persists saga nodes. Consumer: saga chain maintenance.
type storeSagas interface {
	Save(ctx context.Context, saga models.SagaNode) error
}

// storeCommunities persists community nodes. Consumer: community build and
// episode-driven updates.
type storeCommunities interface {
	SaveBatch(ctx context.Context, nodes []models.CommunityNode) error
}

// storeMemberships persists HAS_MEMBER edges with endpoint resolution
// inside the operation (the FalkorDB two-query label fallback is adapter
// internals and never surfaces here). Consumer: community build.
type storeMemberships interface {
	SaveMembershipBatch(ctx context.Context, edges []models.CommunityMembershipEdge) error
}

// pipelineQueries names the store lookups the extraction pipeline needs
// beyond typed repository CRUD. Consumer: resolve.go, addepisode.go,
// bulk.go. Mirrors graphQueries minus the view parameter; in-method group
// identifiers derive from the bound scope.
type pipelineQueries interface {
	PriorEpisodes(ctx context.Context, reference time.Time, source models.SourceKind, limit int) ([]models.EpisodicNode, error)
	NodesByNames(ctx context.Context, names []string) ([]models.EntityNode, error)
	NodeSimilarity(ctx context.Context, vector []float32, limit int, minScore float64) ([]models.EntityNode, error)
	SagaByName(ctx context.Context, name string) (models.SagaNode, bool, error)
	SagaPreviousEpisode(ctx context.Context, sagaUUID, currentEpisodeUUID string) (string, bool, error)
}

// pipelineHelpers names the episode maintenance operations. Consumer:
// RemoveEpisode, episode lookup, summary rebuilds, node removal. Mirrors
// episodeHelpers minus the view parameter. Deletes skip dispatch on empty
// inputs.
//
// DeleteEntityNodes is the group-aware detach shared by episode removal and
// node removal: it removes each node together with every remaining incident
// edge, membership edges included, and returns no affected-row count. A
// confirmed no-mutation refusal comes back as an error whose dynamic type has
// a KnownNoMutation() bool method; callers must honor that marker instead of
// reporting an unknown outcome.
type pipelineHelpers interface {
	MentionedNodes(ctx context.Context, episodeUUIDs []string) ([]models.EntityNode, error)
	NodeEpisodeCount(ctx context.Context, nodeUUID string) (int, error)
	EpisodesByNode(ctx context.Context, nodeUUID string) ([]models.EpisodicNode, error)
	DeleteEntityEdges(ctx context.Context, uuids []string) error
	DeleteEntityNodes(ctx context.Context, uuids []string) error
	DeleteEpisode(ctx context.Context, uuid string) error
	RetrieveEpisodes(ctx context.Context, reference time.Time, lastN int, source *models.SourceKind, saga *string) ([]models.EpisodicNode, error)
}

// pipelineRemoval widens the helpers with the incident RELATES_TO read of
// the retention rule. Consumer: RemoveEpisodeScoped. Mirrors
// episodeRemovalHelpers.
type pipelineRemoval interface {
	pipelineHelpers
	IncidentEntityEdges(ctx context.Context, nodeUUIDs []string) ([]models.EntityEdge, error)
}

// pipelineDeletion names the record-kind-restricted destructive helpers:
// a delete may remove only the one record kind it names, so a UUID
// collision with another kind can never authorize deleting the wrong
// record. Consumer: RemoveEpisodeScoped, DeleteEntityEdge.
type pipelineDeletion interface {
	DeleteRelatesToEdges(ctx context.Context, uuids []string) error
	DeleteEpisodicNode(ctx context.Context, uuid string) error
}

// pipelineCommunities names the community machinery lookups. Consumer:
// communities.go label propagation and episode-driven updates. Mirrors
// communityQueries minus view and group parameters (scope-derived).
// RemoveGroups deletes the bound scope's communities; multi-group rebuilds
// loop per scope consumer-side, never as one fused predicate.
type pipelineCommunities interface {
	GroupEntities(ctx context.Context) ([]models.EntityNode, error)
	NeighborsWithCounts(ctx context.Context, nodeUUID string) ([]NeighborCount, error)
	RemoveGroups(ctx context.Context) error
	MembershipCommunity(ctx context.Context, entityUUID string) (models.CommunityNode, bool, error)
	NeighborCommunities(ctx context.Context, entityUUID string) ([]models.CommunityNode, error)
	// The endpoint matches stay exposed because the membership-edge save
	// keeps its labeled-first-then-unlabeled fallback as a caller-side
	// algorithm: the fallback order and its failure reporting belong to
	// the consumer, not to the store write.
	CommunityEndpointsLabeled(ctx context.Context, communityUUID, entityUUID string) (bool, error)
	CommunityEndpointsUnlabeled(ctx context.Context, communityUUID, entityUUID string) (bool, error)
}

// NeighborCount is one neighbor projection entry of label propagation.
type NeighborCount struct {
	NodeUUID  string
	EdgeCount int
}
