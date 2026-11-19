package graphmemory

import (
	"context"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/bolt"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// This file is the single place where the root package names the Bolt
// adapter package, and it is the whole Bolt side of the consumer
// contracts. The Bolt adapter's mechanics take the group scope as an
// explicit parameter, so the binding is done here, once per Scope call,
// exactly as the FalkorDB wrapper binds its per-scope sets. No algorithm
// body of this package reads a Bolt value.

// Operation names of the Bolt binding failures: a rejected pipeline
// binding and a rejected scope searcher. They name the failing construction
// step so the caller can tell the two apart without parsing message text.
const (
	opBoltSimilarity = "bolt-pipeline-similarity"
	opBoltSupport    = "bolt-scope-support"
)

// BoltStorageParts carries what the composition root constructs for one
// Bolt provider. The engine and its support reads are partition-bound, so
// this value carries the unbound pieces only and the wrapper binds a
// partition per scope. Exactly one of the two pipeline constructors is
// set, matching the provider the composition root selected; a pipeline
// similarity lookup cannot be bound before a scope exists, which is why it
// arrives as a constructor rather than as a value.
type BoltStorageParts struct {
	Root      *bolt.Root
	Store     *bolt.Store
	Searchers search.ScopeSearchers
	// MemgraphQueries builds the partition-bound ingestion similarity
	// lookup of the Memgraph provider.
	MemgraphQueries func(*bolt.Root, bolt.SearchPartition, search.EntityReader) (*bolt.MemgraphPipelineQueries, error)
	// Neo4jQueries builds the partition-bound ingestion similarity lookup
	// of the Neo4j provider.
	Neo4jQueries func(*bolt.Root, bolt.SearchPartition, search.EntityReader) (*bolt.Neo4jPipelineQueries, error)
}

// boltSimilaritySeam is the ingestion similarity member of the pipeline
// contract, spelled as a standalone interface. The per-scope assembly
// assigns a Bolt value's NodeSimilarity method to the bundle field that
// satisfies the same contract member, so a signature drift on either side
// breaks this package's build instead of surfacing as a runtime mismatch at
// composition time. The remaining pipeline members are scope-derived store
// lookups the assembly supplies alongside it.
type boltSimilaritySeam interface {
	NodeSimilarity(ctx context.Context, vector []float32, limit int, minScore float64) ([]models.EntityNode, error)
}

// The pipeline contract is satisfied by the ASSEMBLED per-scope value, not
// by a Bolt constructor alone: the store-backed lookups and the similarity
// seam together make the bundle. The three assertions below form the gate.
// The first is the contract itself: a signature change on either side, or a
// method dropped from the assembly, breaks this package's build. The second
// is the narrower mirror for the constructor-produced similarity value, the
// only members a Bolt constructor can supply.
var (
	_ pipelineQueries = boltPipelineQueries{}

	_ boltSimilaritySeam = (*bolt.MemgraphPipelineQueries)(nil)
	_ boltSimilaritySeam = (*bolt.Neo4jPipelineQueries)(nil)
)

// The per-scope bundle fills its similarity member with these method
// values, and that bundle field is what satisfies the pipeline contract's
// NodeSimilarity. The assignments below are checked at compile time, so a
// signature change in either the contract or a Bolt constructor breaks this
// package's build.
var (
	_ = scopedQueries{similar: new(bolt.MemgraphPipelineQueries).NodeSimilarity}
	_ = scopedQueries{similar: new(bolt.Neo4jPipelineQueries).NodeSimilarity}
)

// boltEntityReader is the by-UUID hydration surface the search reader needs;
// the transport store supplies it.
type boltEntityReader interface {
	GetEntityEdgeByUUIDs(ctx context.Context, groupID string, uuids []string) ([]models.EntityEdge, error)
	GetEntityNodeByUUIDs(ctx context.Context, groupID string, uuids []string) ([]models.EntityNode, error)
	GetCommunityByUUIDs(ctx context.Context, groupID string, uuids []string) ([]models.CommunityNode, error)
	GetEpisodeByUUIDs(ctx context.Context, groupID string, uuids []string) ([]models.EpisodicNode, error)
}

// NewBoltStorage wraps the Bolt adapter pieces as the backend-neutral
// storage boundary. Close and the vector width delegate to the transport
// root, which owns the driver lifecycle and the configured dimension;
// scoped group deletion delegates to the store's partition-scoped sweep.
func NewBoltStorage(parts BoltStorageParts) (Storage, error) {
	if parts.Root == nil || parts.Store == nil || parts.Searchers == nil {
		return nil, grapherr.NewValidationError(opNewGraphMemory, "the Bolt storage parts are incomplete: pass the transport root, the store and the scope searchers the composition root constructed")
	}
	if (parts.MemgraphQueries == nil) == (parts.Neo4jQueries == nil) {
		return nil, grapherr.NewValidationError(opNewGraphMemory, "the Bolt storage parts must carry exactly one provider's pipeline constructor: pass the one matching the provider the composition root selected")
	}
	return &boltStorage{parts: parts}, nil
}

// boltStorage is the Bolt implementation of the storage boundary.
type boltStorage struct {
	parts BoltStorageParts
}

// Scope binds every operation set of one group. The binding applies the
// shared scope rule verbatim: nil and the explicit underscore both resolve
// to the reserved default partition, every other value, including the
// explicit empty string, keeps its own partition.
func (s *boltStorage) Scope(groupID *string) scopedStorage {
	group := resolveGroupScopeValue(groupID).GroupID
	store := s.parts.Store
	reader := boltEntityReaderFor(store, group)
	searchers := s.searcherSupport(group)
	similarity := s.similarity(boltPartition(group), reader)
	helpers := boltPipelineHelpers{store: store, group: group}
	return scopedStorage{
		episodes:    boltEpisodes{store: store, group: group},
		entities:    boltEntities{store: store, group: group},
		edges:       boltEdges{store: store, group: group},
		sagas:       boltSagas{store: store},
		communities: boltCommunities{store: store},
		memberships: boltMemberships{store: store},
		queries:     boltPipelineQueries{store: store, group: group, similar: similarity},
		helpers:     helpers,
		removal:     boltPipelineRemoval{boltPipelineHelpers: helpers},
		deletion:    boltPipelineDeletion{store: store, group: group},
		userContext: boltUserContext{store: store, group: group},
		community: boltPipelineCommunities{
			store:      store,
			group:      group,
			neighbors:  searchers,
			membership: searchers,
			clusters:   searchers,
			endpoints:  searchers,
		},
		searchers:  s.parts.Searchers,
		reader:     reader,
		embeddings: searchers,
		distances:  searchers,
		mentions:   searchers,
	}
}

type boltUserContext struct {
	store *bolt.Store
	group string
}

func (r boltUserContext) FindUserContextNodes(ctx context.Context, pattern string) ([]string, error) {
	return r.store.FindUserContextNodes(ctx, r.group, pattern)
}

func (r boltUserContext) ReadUserContextFacts(ctx context.Context, nodeUUID string, at time.Time, limit int, vector []float32, minScore float64) ([]models.EntityEdge, error) {
	return r.store.ReadUserContextFacts(ctx, r.group, nodeUUID, at, limit, vector, minScore)
}

// VectorDimension reports the transport's configured vector width.
func (s *boltStorage) VectorDimension() int {
	return s.parts.Root.VectorDimension()
}

// DeleteGroup deletes only the requested group's owned data. The contract
// spelling of the default partition is the reserved underscore, which the
// store's own resolver maps onto the same partition a nil pointer names.
func (s *boltStorage) DeleteGroup(ctx context.Context, groupID string) error {
	return s.parts.Store.DeleteGroup(ctx, &groupID)
}

// Close releases the transport root exactly once.
func (s *boltStorage) Close() error {
	return s.parts.Root.Close()
}

// boltPartition resolves the search binding's partition: the search entry
// treats the explicit empty group as the no-filter scope, so its binding
// runs on the reserved default partition while the persistence reads of the
// same scope stay on the empty partition.
func boltPartition(group string) bolt.SearchPartition {
	partitions, err := bolt.ResolveSearchPartitions([]string{group})
	if err != nil || len(partitions) != 1 {
		return bolt.SearchPartition{GroupID: defaultGroupSentinel}
	}
	return partitions[0]
}

// similarity builds the ingestion similarity lookup of one scope. A
// constructor rejection is carried into the returned seam instead of
// vanishing: that seam then fails every lookup with a classified,
// actionable error, so the pipeline surfaces the construction failure
// rather than dereferencing a nil collaborator.
func (s *boltStorage) similarity(partition bolt.SearchPartition, reader search.EntityReader) boltSimilaritySeam {
	if s.parts.MemgraphQueries != nil {
		built, err := s.parts.MemgraphQueries(s.parts.Root, partition, reader)
		if err != nil {
			return failedSimilarity{cause: err}
		}
		return built
	}
	built, err := s.parts.Neo4jQueries(s.parts.Root, partition, reader)
	if err != nil {
		return failedSimilarity{cause: err}
	}
	return built
}

// failedSimilarity is the stand-in seam of a scope whose pipeline
// constructor rejected its binding. Every lookup reports that failure
// instead of returning empty results.
type failedSimilarity struct{ cause error }

// NodeSimilarity reports the construction failure of the scope's pipeline
// binding.
func (f failedSimilarity) NodeSimilarity(context.Context, []float32, int, float64) ([]models.EntityNode, error) {
	return nil, grapherr.NewValidationErrorWithCause(opBoltSimilarity,
		"the ingestion similarity lookup is unavailable for this scope: the Bolt pipeline constructor rejected the binding, so candidate dedupe cannot run. Check the transport root and the store wiring, then rebuild the storage backend", f.cause)
}

// searcherSupport resolves the support seams and the community reads of one
// scope from the searcher the factory bound to it. The factory serves one
// partition per call, and its searcher is the same value behind every scope
// role, so one set supplies the embedding loader, the distance ranker, the
// mention counter and the community cluster reads. A factory rejection is
// carried into the returned value and reported by every read.
func (s *boltStorage) searcherSupport(group string) boltScopeSupport {
	set, err := s.parts.Searchers.Searchers([]string{group})
	if err != nil {
		return boltScopeSupport{err: err}
	}
	return boltScopeSupport{searcher: set.Edge}
}

// boltScopeSupport adapts the partition-bound searcher to the support
// seams. Every read first reports the factory failure, so a scope without a
// searcher never answers with an empty success.
type boltScopeSupport struct {
	searcher search.Searcher
	err      error
}

// ready reports why this scope cannot serve a read: the factory failure, or
// a factory that returned no searcher.
func (s boltScopeSupport) ready() error {
	if s.err != nil {
		return grapherr.NewValidationErrorWithCause(opBoltSupport,
			"the Bolt searcher factory rejected this scope, so its support and community reads cannot run. Check the group scope and the transport wiring, then rebuild the storage backend", s.err)
	}
	if s.searcher == nil {
		return grapherr.NewValidationError(opBoltSupport,
			"the Bolt searcher factory returned no searcher for this scope, so its support and community reads cannot run. Rebuild the storage backend with the provider's scope-searcher factory")
	}
	return nil
}

// NodeEmbeddingsByUUIDs, EdgeEmbeddingsByUUIDs and CommunityEmbeddingsByUUIDs
// implement the embedding loader.
func (s boltScopeSupport) NodeEmbeddingsByUUIDs(ctx context.Context, uuids []string) (map[string][]float64, error) {
	if err := s.ready(); err != nil {
		return nil, err
	}
	return s.embeddings().NodeEmbeddingsByUUIDs(ctx, uuids)
}

func (s boltScopeSupport) EdgeEmbeddingsByUUIDs(ctx context.Context, uuids []string) (map[string][]float64, error) {
	if err := s.ready(); err != nil {
		return nil, err
	}
	return s.embeddings().EdgeEmbeddingsByUUIDs(ctx, uuids)
}

func (s boltScopeSupport) CommunityEmbeddingsByUUIDs(ctx context.Context, uuids []string) (map[string][]float64, error) {
	if err := s.ready(); err != nil {
		return nil, err
	}
	return s.embeddings().CommunityEmbeddingsByUUIDs(ctx, uuids)
}

func (s boltScopeSupport) embeddings() search.EmbeddingReader {
	reader, _ := s.searcher.(search.EmbeddingReader)
	return reader
}

// RankByDistance implements the node-distance ranker.
func (s boltScopeSupport) RankByDistance(ctx context.Context, nodeUUIDs []string, centerNodeUUID string, minScore float64) ([]utils.ScoredID, error) {
	if err := s.ready(); err != nil {
		return nil, err
	}
	ranker, _ := s.searcher.(search.NodeDistanceRanker)
	return ranker.RankByDistance(ctx, nodeUUIDs, centerNodeUUID, minScore)
}

// MentionCounts implements the mention counter.
func (s boltScopeSupport) MentionCounts(ctx context.Context, nodeUUIDs []string) (map[string]int, error) {
	if err := s.ready(); err != nil {
		return nil, err
	}
	counter, _ := s.searcher.(search.MentionCounter)
	return counter.MentionCounts(ctx, nodeUUIDs)
}

// NeighborsWithCounts implements the label-propagation neighbor projection.
func (s boltScopeSupport) NeighborsWithCounts(ctx context.Context, nodeUUID string) ([]NeighborCount, error) {
	if err := s.ready(); err != nil {
		return nil, err
	}
	reader, _ := s.searcher.(interface {
		NeighborsWithCounts(ctx context.Context, nodeUUID string) ([]bolt.NeighborCount, error)
	})
	if reader == nil {
		return nil, grapherr.NewValidationError(opBoltSupport,
			"the Bolt searcher exposes no neighbor projection, so label propagation cannot run. Rebuild the storage backend with the provider's scope-searcher factory")
	}
	neighbors, err := reader.NeighborsWithCounts(ctx, nodeUUID)
	if err != nil {
		return nil, err
	}
	counts := make([]NeighborCount, 0, len(neighbors))
	for _, neighbor := range neighbors {
		counts = append(counts, NeighborCount{NodeUUID: neighbor.NodeUUID, EdgeCount: neighbor.EdgeCount})
	}
	return counts, nil
}

// MembershipCommunity returns the community already containing one entity.
func (s boltScopeSupport) MembershipCommunity(ctx context.Context, entityUUID string) (models.CommunityNode, bool, error) {
	if err := s.ready(); err != nil {
		return models.CommunityNode{}, false, err
	}
	reader, _ := s.searcher.(interface {
		MembershipCommunity(ctx context.Context, entityUUID string) (models.CommunityNode, bool, error)
	})
	if reader == nil {
		return models.CommunityNode{}, false, grapherr.NewValidationError(opBoltSupport,
			"the Bolt searcher exposes no membership lookup, so the community update cannot resolve an existing membership. Rebuild the storage backend with the provider's scope-searcher factory")
	}
	return reader.MembershipCommunity(ctx, entityUUID)
}

// NeighborCommunities returns the communities of one entity's neighbors.
func (s boltScopeSupport) NeighborCommunities(ctx context.Context, entityUUID string) ([]models.CommunityNode, error) {
	if err := s.ready(); err != nil {
		return nil, err
	}
	reader, _ := s.searcher.(interface {
		NeighborCommunities(ctx context.Context, entityUUID string) ([]models.CommunityNode, error)
	})
	if reader == nil {
		return nil, grapherr.NewValidationError(opBoltSupport,
			"the Bolt searcher exposes no neighbor-community lookup, so the community update cannot read adjacent clusters. Rebuild the storage backend with the provider's scope-searcher factory")
	}
	return reader.NeighborCommunities(ctx, entityUUID)
}

// CommunityEndpointsLabeled reports the label-matched endpoint resolution.
func (s boltScopeSupport) CommunityEndpointsLabeled(ctx context.Context, communityUUID, entityUUID string) (bool, error) {
	if err := s.ready(); err != nil {
		return false, err
	}
	matcher, _ := s.searcher.(interface {
		CommunityEndpointsLabeled(ctx context.Context, communityUUID, entityUUID string) (bool, error)
	})
	if matcher == nil {
		return false, grapherr.NewValidationError(opBoltSupport, "the Bolt searcher exposes no labeled endpoint match: the community membership save cannot resolve its endpoints. Rebuild the searcher with the provider's scope-searcher factory")
	}
	return matcher.CommunityEndpointsLabeled(ctx, communityUUID, entityUUID)
}

// CommunityEndpointsUnlabeled is the truthful no-path answer: Bolt renders
// label alternatives as OR expressions, so the label-free fallback query
// that exists for the FalkorDB plan has no Bolt counterpart. It reports no
// match without an error, because an error here would surface a failure
// where there is none.
func (s boltScopeSupport) CommunityEndpointsUnlabeled(context.Context, string, string) (bool, error) {
	return false, nil
}

// boltEntityReaderFor binds the hydration reader to the store and one
// group partition.
func boltEntityReaderFor(store boltEntityReader, group string) search.EntityReader {
	return boltHydrationReader{store: store, group: group}
}

// boltHydrationReader hydrates candidate UUIDs through the store's typed
// by-UUID reads, one group partition at a time.
type boltHydrationReader struct {
	store boltEntityReader
	group string
}

// EdgesByUUIDs hydrates relationship candidates.
func (r boltHydrationReader) EdgesByUUIDs(ctx context.Context, uuids []string) ([]models.EntityEdge, error) {
	return r.store.GetEntityEdgeByUUIDs(ctx, r.group, uuids)
}

// NodesByUUIDs hydrates entity candidates.
func (r boltHydrationReader) NodesByUUIDs(ctx context.Context, uuids []string) ([]models.EntityNode, error) {
	return r.store.GetEntityNodeByUUIDs(ctx, r.group, uuids)
}

// CommunitiesByUUIDs hydrates community candidates.
func (r boltHydrationReader) CommunitiesByUUIDs(ctx context.Context, uuids []string) ([]models.CommunityNode, error) {
	return r.store.GetCommunityByUUIDs(ctx, r.group, uuids)
}

// EpisodesByUUIDs hydrates episode candidates.
func (r boltHydrationReader) EpisodesByUUIDs(ctx context.Context, uuids []string) ([]models.EpisodicNode, error) {
	return r.store.GetEpisodeByUUIDs(ctx, r.group, uuids)
}

// boltEpisodes persists and retrieves episodic nodes of one partition.
type boltEpisodes struct {
	store *bolt.Store
	group string
}

func (e boltEpisodes) GetByUUID(ctx context.Context, uuid string) (models.EpisodicNode, error) {
	return e.store.GetEpisodeByUUID(ctx, e.group, uuid)
}

func (e boltEpisodes) GetByUUIDs(ctx context.Context, uuids []string) ([]models.EpisodicNode, error) {
	return e.store.GetEpisodeByUUIDs(ctx, e.group, uuids)
}

func (e boltEpisodes) SaveBatch(ctx context.Context, episodes []models.EpisodicNode) error {
	return e.store.SaveEpisodeBatch(ctx, episodes)
}

// boltEntities persists and retrieves entity nodes of one partition.
type boltEntities struct {
	store *bolt.Store
	group string
}

func (e boltEntities) SaveBatch(ctx context.Context, nodes []models.EntityNode) error {
	return e.store.SaveEntityNodeBatch(ctx, nodes)
}

func (e boltEntities) GetByUUIDs(ctx context.Context, uuids []string) ([]models.EntityNode, error) {
	return e.store.GetEntityNodeByUUIDs(ctx, e.group, uuids)
}

// boltEdges persists and retrieves relationships of one partition.
type boltEdges struct {
	store *bolt.Store
	group string
}

func (e boltEdges) SaveEntityEdgeBatch(ctx context.Context, edges []models.EntityEdge) error {
	return e.store.SaveEntityEdgeBatch(ctx, edges)
}

func (e boltEdges) SaveMentionsBatch(ctx context.Context, edges []models.MentionsEdge) error {
	return e.store.SaveMentionsBatch(ctx, edges)
}

func (e boltEdges) SaveNextEpisodeBatch(ctx context.Context, edges []models.NextEpisodeEdge) error {
	return e.store.SaveNextEpisodeBatch(ctx, edges)
}

func (e boltEdges) SaveHasEpisodeBatch(ctx context.Context, edges []models.HasEpisodeEdge) error {
	return e.store.SaveHasEpisodeBatch(ctx, edges)
}

func (e boltEdges) SaveEpisodeGetOrUpdate(ctx context.Context, episode models.EpisodicNode) (models.EpisodicNode, error) {
	return e.store.SaveEpisodeGetOrUpdate(ctx, episode)
}

func (e boltEdges) GetEntityEdgeByUUIDs(ctx context.Context, uuids []string) ([]models.EntityEdge, error) {
	return e.store.GetEntityEdgeByUUIDs(ctx, e.group, uuids)
}

// boltSagas persists saga nodes.
type boltSagas struct{ store *bolt.Store }

func (s boltSagas) Save(ctx context.Context, saga models.SagaNode) error {
	return s.store.SaveSaga(ctx, saga)
}

// boltCommunities persists community nodes.
type boltCommunities struct{ store *bolt.Store }

func (c boltCommunities) SaveBatch(ctx context.Context, nodes []models.CommunityNode) error {
	return c.store.SaveCommunityBatch(ctx, nodes)
}

// boltMemberships persists HAS_MEMBER edges.
type boltMemberships struct{ store *bolt.Store }

func (m boltMemberships) SaveMembershipBatch(ctx context.Context, edges []models.CommunityMembershipEdge) error {
	return m.store.SaveMembershipBatch(ctx, edges)
}

// boltPipelineQueries serves the extraction pipeline's lookups of one
// partition: the four store lookups, plus the ingestion similarity seam the
// vector engine provides.
type boltPipelineQueries struct {
	store   *bolt.Store
	group   string
	similar boltSimilaritySeam
}

func (q boltPipelineQueries) PriorEpisodes(ctx context.Context, reference time.Time, source models.SourceKind, limit int) ([]models.EpisodicNode, error) {
	return q.store.PriorEpisodes(ctx, q.group, reference, source, limit)
}

func (q boltPipelineQueries) NodesByNames(ctx context.Context, names []string) ([]models.EntityNode, error) {
	return q.store.GetEntityNodesByNames(ctx, q.group, names)
}

func (q boltPipelineQueries) NodeSimilarity(ctx context.Context, vector []float32, limit int, minScore float64) ([]models.EntityNode, error) {
	return q.similar.NodeSimilarity(ctx, vector, limit, minScore)
}

func (q boltPipelineQueries) SagaByName(ctx context.Context, name string) (models.SagaNode, bool, error) {
	return q.store.GetSagaByName(ctx, q.group, name)
}

func (q boltPipelineQueries) SagaPreviousEpisode(ctx context.Context, sagaUUID, currentEpisodeUUID string) (string, bool, error) {
	return q.store.SagaPreviousEpisode(ctx, q.group, sagaUUID, currentEpisodeUUID)
}

// boltPipelineHelpers serves the episode maintenance of one partition. The
// episode delete drops the incident UUID list the store returns: the
// contract's delete is a plain success-or-failure operation, and the
// scoped removal computes its cleanup from the persisted attribution lists.
type boltPipelineHelpers struct {
	store *bolt.Store
	group string
}

func (h boltPipelineHelpers) MentionedNodes(ctx context.Context, episodeUUIDs []string) ([]models.EntityNode, error) {
	return h.store.MentionedNodes(ctx, h.group, episodeUUIDs)
}

func (h boltPipelineHelpers) NodeEpisodeCount(ctx context.Context, nodeUUID string) (int, error) {
	return h.store.NodeEpisodeCount(ctx, h.group, nodeUUID)
}

func (h boltPipelineHelpers) EpisodesByNode(ctx context.Context, nodeUUID string) ([]models.EpisodicNode, error) {
	return h.store.EpisodesByNode(ctx, h.group, nodeUUID)
}

// DeleteEntityEdges hard-deletes the fact edges of the given UUIDs. The
// store's delete is kind-restricted by design, and the consumer of this
// helper passes fact-edge UUIDs only.
func (h boltPipelineHelpers) DeleteEntityEdges(ctx context.Context, uuids []string) error {
	return h.store.DeleteEntityEdges(ctx, &h.group, uuids)
}

func (h boltPipelineHelpers) DeleteEntityNodes(ctx context.Context, uuids []string) error {
	return h.store.DeleteEntityNodes(ctx, &h.group, uuids)
}

func (h boltPipelineHelpers) DeleteEpisode(ctx context.Context, uuid string) error {
	_, err := h.store.DeleteEpisodeNode(ctx, &h.group, uuid)
	return err
}

// RetrieveEpisodes returns the episode window of the scope's partition or,
// when a saga name is supplied, the window of that saga.
func (h boltPipelineHelpers) RetrieveEpisodes(ctx context.Context, reference time.Time, lastN int, source *models.SourceKind, saga *string) ([]models.EpisodicNode, error) {
	if saga != nil {
		return h.store.RetrieveEpisodeWindowSaga(ctx, h.group, *saga, reference, lastN, source)
	}
	return h.store.RetrieveEpisodeWindow(ctx, h.group, reference, lastN, source)
}

// boltPipelineRemoval widens the helpers with the incident relationship
// read of the retention rule.
type boltPipelineRemoval struct{ boltPipelineHelpers }

func (r boltPipelineRemoval) IncidentEntityEdges(ctx context.Context, nodeUUIDs []string) ([]models.EntityEdge, error) {
	return r.store.GetIncidentEntityEdges(ctx, r.group, nodeUUIDs)
}

// boltPipelineDeletion serves the record-kind-restricted destructive
// helpers of one partition.
type boltPipelineDeletion struct {
	store *bolt.Store
	group string
}

func (d boltPipelineDeletion) DeleteRelatesToEdges(ctx context.Context, uuids []string) error {
	return d.store.DeleteEntityEdges(ctx, &d.group, uuids)
}

func (d boltPipelineDeletion) DeleteEpisodicNode(ctx context.Context, uuid string) error {
	_, err := d.store.DeleteEpisodeNode(ctx, &d.group, uuid)
	return err
}

// boltPipelineCommunities serves the community machinery of one partition.
type boltPipelineCommunities struct {
	store      *bolt.Store
	group      string
	neighbors  boltScopeSupport
	membership boltScopeSupport
	clusters   boltScopeSupport
	endpoints  boltScopeSupport
}

// GroupEntities lists every entity of the partition. The store's group scan
// takes a row limit, and the projection needs the whole population, so the
// unbounded form is requested.
func (c boltPipelineCommunities) GroupEntities(ctx context.Context) ([]models.EntityNode, error) {
	return c.store.GetEntityNodesByGroups(ctx, []string{c.group}, -1)
}

func (c boltPipelineCommunities) NeighborsWithCounts(ctx context.Context, nodeUUID string) ([]NeighborCount, error) {
	return c.neighbors.NeighborsWithCounts(ctx, nodeUUID)
}

// RemoveGroups deletes the partition's communities.
func (c boltPipelineCommunities) RemoveGroups(ctx context.Context) error {
	return c.store.DeleteCommunities(ctx, &c.group)
}

func (c boltPipelineCommunities) MembershipCommunity(ctx context.Context, entityUUID string) (models.CommunityNode, bool, error) {
	return c.membership.MembershipCommunity(ctx, entityUUID)
}

func (c boltPipelineCommunities) NeighborCommunities(ctx context.Context, entityUUID string) ([]models.CommunityNode, error) {
	return c.clusters.NeighborCommunities(ctx, entityUUID)
}

func (c boltPipelineCommunities) CommunityEndpointsLabeled(ctx context.Context, communityUUID, entityUUID string) (bool, error) {
	return c.endpoints.CommunityEndpointsLabeled(ctx, communityUUID, entityUUID)
}

// CommunityEndpointsUnlabeled has no Bolt counterpart: see
// boltScopeSupport.CommunityEndpointsUnlabeled.
func (c boltPipelineCommunities) CommunityEndpointsUnlabeled(ctx context.Context, communityUUID, entityUUID string) (bool, error) {
	return c.endpoints.CommunityEndpointsUnlabeled(ctx, communityUUID, entityUUID)
}

var (
	_ Storage = (*boltStorage)(nil)

	_ storeEpisodes             = boltEpisodes{}
	_ storeEntities             = boltEntities{}
	_ storeEdges                = boltEdges{}
	_ storeSagas                = boltSagas{}
	_ storeCommunities          = boltCommunities{}
	_ storeMemberships          = boltMemberships{}
	_ pipelineQueries           = boltPipelineQueries{}
	_ pipelineHelpers           = boltPipelineHelpers{}
	_ pipelineRemoval           = boltPipelineRemoval{}
	_ pipelineDeletion          = boltPipelineDeletion{}
	_ pipelineCommunities       = boltPipelineCommunities{}
	_ search.EntityReader       = boltHydrationReader{}
	_ search.EmbeddingReader    = boltScopeSupport{}
	_ search.NodeDistanceRanker = boltScopeSupport{}
	_ search.MentionCounter     = boltScopeSupport{}
)
