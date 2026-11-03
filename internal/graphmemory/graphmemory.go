// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package graphmemory

import (
	"cmp"
	"context"
	"fmt"
	"maps"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/crossencoder"
	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/fanout"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
	"github.com/hornwind/tg-harness/pkg/logging"
)

const opNewGraphMemory = "graphmemory-new"

// EdgeKey is one edge-signature endpoint label pair: the source type and
// the target type. Named fields keep the pair's direction explicit at
// construction and use sites.
type EdgeKey struct {
	From string
	To   string
}

// Config carries the orchestrator defaults. The zero value is usable:
// MaxCoroutines 0 means the upstream default 20, a nil Logger resolves to
// the global structured logger, a nil Clock and UUIDSource fall back to
// the package defaults, and an empty GroupID means the unset group ("_").
type Config struct {
	GroupID                string
	MaxCoroutines          int // 0 means the upstream default 20
	StoreRawEpisodeContent bool
	Saga                   *SagaInput
	ExcludedEntityTypes    []string
	CustomEntityTypes      map[string][]models.FieldDescriptor
	// CustomEntityTypeDescriptions carries one extraction description per
	// custom entity type name. Every key must name a configured custom
	// type; a configured name without an entry renders with an empty
	// description, and the nil map renders every custom type empty.
	CustomEntityTypeDescriptions map[string]string
	EdgeTypes                    map[string]string // edge-type name -> description
	CustomEdgeTypes              map[string][]models.FieldDescriptor
	EdgeTypeMap                  map[EdgeKey][]string // From/To endpoint label pair -> edge-type names; default {(Entity,Entity): keys(EdgeTypes)}
	Logger                       *logging.Logger      // nil resolves to logging.GetLogger() once at construction
	Clock                        Clock                // nil means DefaultClock
	UUIDs                        UUIDSource           // nil means DefaultUUIDSource
}

// SagaInput opts the episode into a saga chain. The upstream
// pass-an-existing-SagaNode-object form is Python object plumbing (excluded
// surface); the Go surface names the saga and optionally pins its prior
// episode, skipping the prior-episode lookup query.
type SagaInput struct {
	Name                string
	PreviousEpisodeUUID string
}

// communityUpdater is the community update seam. It takes no receiver
// parameter because the community work assigns its bound method value
// (g.updateCommunitiesForEpisode) to the field; it returns the same two
// slices AddEpisodeResult carries and there is no separate
// CommunityResults type.
type communityUpdater func(ctx context.Context, view *driver.GraphView, episode *models.EpisodicNode, nodes []models.EntityNode) ([]models.CommunityNode, []models.CommunityMembershipEdge, error)

// GraphMemory is the synchronous orchestration entry point composing the
// LLM client, embedder, cross-encoder and root graph driver into the
// add-episode pipeline.
type GraphMemory struct {
	root *driver.Root
	gen  llm.LLMClient
	emb  embedder.Embedder
	ce   crossencoder.CrossEncoder // borrowed; the reranking recipes consume it

	groupID                string
	maxCoroutines          int
	storeRaw               bool
	saga                   *SagaInput
	excluded               map[string]struct{}
	entityTypes            map[string]models.FieldSet
	entityTypeDescriptions map[string]string // name -> extraction description; nil map renders every custom type empty
	edgeTypes              map[string]string
	customEdgeTypes        map[string]models.FieldSet
	edgeTypeMap            map[EdgeKey][]string
	edgeTypePairs          []EdgeKey // deterministic iteration order over edgeTypeMap
	defaultEdgeNames       []string  // sorted keys of edgeTypes, the default (Entity,Entity) signature

	logger *logging.Logger
	clock  Clock
	uuids  UUIDSource

	// Shutdown state: whole-operation admission plus the one context the
	// orchestrator owns. Generation, embedding and reranking clients run
	// inside public operations with contexts derived from both the caller
	// and the owned context, so Close interrupts their provider waits
	// while caller cancellation keeps working; the root driver is the only
	// owned dependency Close itself closes.
	closed         atomic.Bool
	mu             sync.Mutex // guards the admission decision together with wg
	wg             sync.WaitGroup
	closeMu        sync.Mutex // serializes Close so exactly one caller tears down
	closeDone      bool
	closeErr       error
	shutdownCtx    context.Context
	shutdownCancel context.CancelFunc

	// updateCommunities is the community update seam; New assigns this
	// task's bound method value, so a per-call flag set always runs the
	// real episode-driven update.
	updateCommunities communityUpdater

	// communities is the community store-lookup seam: the group entity
	// list, the N+1 neighbor projection, the remove-before-rebuild delete,
	// the membership and neighbor-community lookups and the community-edge
	// endpoint matches. Tests substitute scripted fakes.
	communities communityQueries

	// Seams the scripted tests substitute. reposFor resolves per call
	// against the borrowed view; newSearcher binds the production
	// FalkorSearcher over the injected root driver's dispatch adapter.
	reposFor    func(view *driver.GraphView) repoBundle
	queries     graphQueries
	newSearcher func(view *driver.GraphView, groupID string) (search.Searcher, error)
}

// New validates the configuration and returns the orchestrator. It performs
// no network request: the root driver's client is lazy and the searcher is
// constructed per call against the resolved group view. The cross-encoder
// may be nil until the reranking recipes that consume it are wired.
func New(root *driver.Root, gen llm.LLMClient, emb embedder.Embedder, ce crossencoder.CrossEncoder, cfg Config) (*GraphMemory, error) {
	if root == nil {
		return nil, grapherr.NewValidationError(opNewGraphMemory, "the root graph driver is required: pass the driver.Root owning the FalkorDB connection")
	}
	if gen == nil {
		return nil, grapherr.NewValidationError(opNewGraphMemory, "the LLM client is required: pass the generation client serving extraction, dedupe and attribute calls")
	}
	if emb == nil {
		return nil, grapherr.NewValidationError(opNewGraphMemory, "the embedder is required: pass the embedding client serving entity-name, fact and query vectors")
	}
	// One explicit vector dimension is composed through both the embedder
	// and the driver; when the embedder exposes its configured width it
	// must agree with the driver's, or every stored batch and query vector
	// would fail the width check later at runtime. Embedders that do not
	// expose a width pass through unchecked.
	if sized, ok := emb.(interface{ Dimension() int }); ok {
		if width := sized.Dimension(); width != root.VectorDimension() {
			return nil, grapherr.NewValidationError(opNewGraphMemory, fmt.Sprintf(
				"the embedder produces %d-float vectors but the root driver is configured for %d: pass the same explicit vector dimension to both (the shared default is %d)",
				width, root.VectorDimension(), embedder.DefaultDimension))
		}
	}
	entityTypes := make(map[string]models.FieldSet, len(cfg.CustomEntityTypes))
	for _, name := range slices.Sorted(maps.Keys(cfg.CustomEntityTypes)) {
		if name == "Entity" {
			return nil, grapherr.NewValidationError(opNewGraphMemory, fmt.Sprintf(
				"custom entity type %q collides with the built-in Entity label reserved for the fallback type; rename the custom type",
				name))
		}
		if err := models.ValidateLabel(name); err != nil {
			return nil, grapherr.NewValidationError(opNewGraphMemory, fmt.Sprintf("custom entity type %q is not a safe label: %s", name, err.Error()))
		}
		fs, err := models.NewFieldSet(name, cfg.CustomEntityTypes[name])
		if err != nil {
			return nil, grapherr.NewValidationError(opNewGraphMemory, fmt.Sprintf("custom entity type %q has invalid field descriptors: %s", name, err.Error()))
		}
		entityTypes[name] = fs
	}
	for _, name := range slices.Sorted(maps.Keys(cfg.CustomEntityTypeDescriptions)) {
		if _, ok := entityTypes[name]; !ok {
			return nil, grapherr.NewValidationError(opNewGraphMemory, fmt.Sprintf(
				"entity type description is configured for %q, which is not a configured custom entity type; remove the orphan description or configure the type",
				name))
		}
	}
	customEdgeTypes := make(map[string]models.FieldSet, len(cfg.CustomEdgeTypes))
	for _, name := range slices.Sorted(maps.Keys(cfg.CustomEdgeTypes)) {
		if err := models.ValidateLabel(name); err != nil {
			return nil, grapherr.NewValidationError(opNewGraphMemory, fmt.Sprintf("custom edge type %q is not a safe label: %s", name, err.Error()))
		}
		fs, err := models.NewFieldSet(name, cfg.CustomEdgeTypes[name])
		if err != nil {
			return nil, grapherr.NewValidationError(opNewGraphMemory, fmt.Sprintf("custom edge type %q has invalid field descriptors: %s", name, err.Error()))
		}
		customEdgeTypes[name] = fs
	}
	excluded := make(map[string]struct{}, len(cfg.ExcludedEntityTypes))
	for _, name := range cfg.ExcludedEntityTypes {
		if _, dup := excluded[name]; dup {
			return nil, grapherr.NewValidationError(opNewGraphMemory, fmt.Sprintf(
				"entity type %q is excluded more than once; excluded entity type names must be unique",
				name))
		}
		if name != "Entity" {
			if _, ok := entityTypes[name]; !ok {
				return nil, grapherr.NewValidationError(opNewGraphMemory, fmt.Sprintf(
					"excluded entity type %q is neither the built-in %q nor a configured custom entity type; remove it from ExcludedEntityTypes or configure the type",
					name, "Entity"))
			}
		}
		excluded[name] = struct{}{}
	}
	edgeTypes := cfg.EdgeTypes
	if edgeTypes == nil {
		edgeTypes = map[string]string{}
	}
	defaultEdgeNames := slices.Sorted(maps.Keys(edgeTypes))
	edgeTypeMap := make(map[EdgeKey][]string, len(cfg.EdgeTypeMap))
	var edgeTypePairs []EdgeKey
	if cfg.EdgeTypeMap != nil {
		edgeTypePairs = slices.Collect(maps.Keys(cfg.EdgeTypeMap))
		slices.SortFunc(edgeTypePairs, func(a, b EdgeKey) int {
			if a.From != b.From {
				return strings.Compare(a.From, b.From)
			}
			return strings.Compare(a.To, b.To)
		})
		for _, pair := range edgeTypePairs {
			edgeTypeMap[pair] = cfg.EdgeTypeMap[pair]
		}
	} else {
		edgeTypePairs = []EdgeKey{{From: "Entity", To: "Entity"}}
		edgeTypeMap[EdgeKey{From: "Entity", To: "Entity"}] = defaultEdgeNames
	}

	logger := cfg.Logger
	if logger == nil {
		logger = logging.GetLogger()
	}
	clock := cfg.Clock
	if clock == nil {
		clock = DefaultClock
	}
	uuids := cfg.UUIDs
	if uuids == nil {
		uuids = DefaultUUIDSource
	}
	shutdownCtx, shutdownCancel := context.WithCancel(context.Background())
	g := &GraphMemory{
		root:                   root,
		gen:                    gen,
		emb:                    emb,
		ce:                     ce,
		groupID:                cfg.GroupID,
		maxCoroutines:          cmp.Or(cfg.MaxCoroutines, fanout.MaxCoroutinesDefault),
		storeRaw:               cfg.StoreRawEpisodeContent,
		saga:                   cfg.Saga,
		excluded:               excluded,
		entityTypes:            entityTypes,
		entityTypeDescriptions: cfg.CustomEntityTypeDescriptions,
		edgeTypes:              edgeTypes,
		customEdgeTypes:        customEdgeTypes,
		edgeTypeMap:            edgeTypeMap,
		edgeTypePairs:          edgeTypePairs,
		defaultEdgeNames:       defaultEdgeNames,
		logger:                 logger,
		clock:                  clock,
		uuids:                  uuids,
		shutdownCtx:            shutdownCtx,
		shutdownCancel:         shutdownCancel,
		queries:                rootQueries{root: root},
		communities:            rootCommunityQueries{rootQueries: rootQueries{root: root}},
		newSearcher:            productionSearcher(root),
	}
	g.reposFor = viewRepos
	g.updateCommunities = g.updateCommunitiesForEpisode
	return g, nil
}

// beginOp is the whole-operation admission every public method runs
// before touching any dependency. It rejects once Close has stopped
// admission, and otherwise registers the operation in the drain waitgroup
// BEFORE any provider or store work, so Close either observes the work in
// its drain or the call never dispatches. The returned context merges the
// caller's cancellation and deadline with the orchestrator-owned shutdown
// leg: whichever fires first interrupts provider waits, while release
// keeps the operation tracked until actual completion. The returned
// release function must be called exactly once, however the operation
// ends; internal helpers never re-admit, so only public entry points call
// this.
func (g *GraphMemory) beginOp(ctx context.Context, op string) (context.Context, func(), error) {
	if g.closed.Load() {
		return nil, nil, g.shutdownError(op)
	}
	g.mu.Lock()
	if g.closed.Load() {
		g.mu.Unlock()
		return nil, nil, g.shutdownError(op)
	}
	g.wg.Add(1)
	g.mu.Unlock()

	// Owned-context cancellation interrupts provider waits the root's own
	// drain never sees. The watcher exits when the operation completes
	// (release cancels opCtx) or Close fires, so it never outlives the
	// drain.
	opCtx, cancel := context.WithCancel(ctx)
	go func() {
		select {
		case <-g.shutdownCtx.Done():
			cancel()
		case <-opCtx.Done():
		}
	}()
	return opCtx, func() {
		cancel()
		g.wg.Done()
	}, nil
}

// shutdownError is the post-close rejection: Canceled kind carrying the
// shutdown sentinel, so drain logic distinguishes shutdown from caller
// cancellation through errors.Is.
func (g *GraphMemory) shutdownError(op string) error {
	return grapherr.NewCancelledError(op, grapherr.ErrShutdown)
}

// Close is idempotent. It stops admitting new public calls (they fail
// fast with the Canceled kind carrying the shutdown sentinel before any
// dependency is invoked), cancels the contexts the orchestrator owns so
// blocked provider waits inside active operations return, drains every
// admitted whole operation, and then closes the owned root driver, which
// drains its own dispatch and initialization work. Generation, embedding
// and reranking clients and their transports are borrowed and NOT closed.
// Caller cancellation may stop a caller's own wait but never untracks
// draining work: the drain waits for actual completion. Server commands
// already dispatched when Close began cannot be revoked (the root's
// promise), and no goroutine the package started outlives a completed
// Close.
func (g *GraphMemory) Close() error {
	g.closeMu.Lock()
	defer g.closeMu.Unlock()
	if g.closeDone {
		return g.closeErr
	}
	g.closeDone = true

	g.mu.Lock()
	g.closed.Store(true)
	g.mu.Unlock()

	// Owned-context cancellation first: blocked provider waits inside
	// admitted operations return and release the drain.
	g.shutdownCancel()

	g.wg.Wait()

	err := g.root.Close()
	g.closeErr = err
	return err
}

// repos resolves the per-call bundle. A persist gate installed on the call
// context (only AddEpisode installs one) wraps every store so each semantic
// write anywhere in the invocation fires the gate first - including nested
// paths that resolve their own bundle, such as the community updates. A
// context without a gate returns the bundle unchanged.
func (g *GraphMemory) repos(ctx context.Context, view *driver.GraphView) repoBundle {
	bundle := g.reposFor(view)
	if gate := persistGateFrom(ctx); gate != nil {
		return bundle.withGate(gate)
	}
	return bundle
}

func viewRepos(view *driver.GraphView) repoBundle {
	return repoBundle{
		episodes:       view.Episodes(),
		entities:       view.EntityNodes(),
		edges:          view.Edges(),
		sagas:          view.Sagas(),
		communityNodes: view.Communities(),
		memberships:    view.Edges(),
	}
}

// searchExecutor adapts the injected root driver's raw statement dispatch
// to the search layer's Executor seam; the searcher gates readiness through
// the view, so this adapter only dispatches.
type searchExecutor struct{ root *driver.Root }

func (e searchExecutor) Execute(ctx context.Context, key, query string, params map[string]any) ([]map[string]any, error) {
	return e.root.Execute(ctx, key, query, params)
}

// productionSearcher binds the FalkorDB-backed searcher over the injected
// root driver's dispatch adapter, scoped to the call's group.
func productionSearcher(root *driver.Root) func(*driver.GraphView, string) (search.Searcher, error) {
	return func(view *driver.GraphView, groupID string) (search.Searcher, error) {
		return search.NewFalkorSearcher(searchExecutor{root: root}, view, []string{groupID}, root.RelationshipVectorSupported)
	}
}

// episodesStore, entitiesStore, edgesStore and sagasStore name the typed
// repository slices the pipeline consumes; the driver's per-view
// repositories satisfy them structurally and the scripted tests substitute
// recording fakes.
type episodesStore interface {
	GetByUUID(ctx context.Context, uuid string) (models.EpisodicNode, error)
	GetByUUIDs(ctx context.Context, uuids []string) ([]models.EpisodicNode, error)
	SaveBatch(ctx context.Context, episodes []models.EpisodicNode) error
}

type entitiesStore interface {
	SaveBatch(ctx context.Context, nodes []models.EntityNode) error
	GetByUUIDs(ctx context.Context, uuids []string) ([]models.EntityNode, error)
}

type edgesStore interface {
	SaveEntityEdgeBatch(ctx context.Context, edges []models.EntityEdge) error
	SaveMentionsBatch(ctx context.Context, edges []models.MentionsEdge) error
	SaveNextEpisodeBatch(ctx context.Context, edges []models.NextEpisodeEdge) error
	SaveHasEpisodeBatch(ctx context.Context, edges []models.HasEpisodeEdge) error
	SaveEpisodeGetOrUpdate(ctx context.Context, episode models.EpisodicNode) (models.EpisodicNode, error)
	GetEntityEdgeByUUIDs(ctx context.Context, uuids []string) ([]models.EntityEdge, error)
}

type sagasStore interface {
	Save(ctx context.Context, saga models.SagaNode) error
}

// communityNodeStore and membershipStore name the community write paths:
// community nodes and HAS_MEMBER edges. Test doubles predating the
// community work may leave them nil; the episode path only touches them
// once a community was found or created.
type communityNodeStore interface {
	SaveBatch(ctx context.Context, nodes []models.CommunityNode) error
}

type membershipStore interface {
	SaveMembershipBatch(ctx context.Context, edges []models.CommunityMembershipEdge) error
}

type repoBundle struct {
	episodes       episodesStore
	entities       entitiesStore
	edges          edgesStore
	sagas          sagasStore
	communityNodes communityNodeStore
	memberships    membershipStore
}

// graphQueries names the store lookups the pipeline needs beyond the typed
// repositories' CRUD: the prior-episode context window, node dedup
// candidate retrieval and the saga lookups. The production implementation
// dispatches fixed parameterized statements through the root driver; tests
// substitute scripted fakes.
type graphQueries interface {
	priorEpisodes(ctx context.Context, view *driver.GraphView, reference time.Time, source models.SourceKind, limit int) ([]models.EpisodicNode, error)
	nodesByNames(ctx context.Context, view *driver.GraphView, names []string, groupID string) ([]models.EntityNode, error)
	nodeSimilarity(ctx context.Context, view *driver.GraphView, vector []float32, groupID string, limit int, minScore float64) ([]models.EntityNode, error)
	sagaByName(ctx context.Context, view *driver.GraphView, name, groupID string) (models.SagaNode, bool, error)
	sagaPreviousEpisode(ctx context.Context, view *driver.GraphView, sagaUUID, currentEpisodeUUID string) (string, bool, error)
}

// rootQueries is the production graphQueries over the injected root driver.
// Every statement is fixed text with bound parameters; the view's readiness
// gate runs before dispatch, mirroring the search layer's exec path.
type rootQueries struct{ root *driver.Root }

const qPriorEpisodes = `
MATCH (e:Episodic)
WHERE e.valid_at <= $reference_time
AND e.group_id IN $group_ids
AND e.source = $source
RETURN
e.uuid AS uuid,
e.name AS name,
e.group_id AS group_id,
e.created_at AS created_at,
e.source AS source,
e.source_description AS source_description,
e.content AS content,
e.valid_at AS valid_at,
e.entity_edges AS entity_edges
ORDER BY e.valid_at DESC, e.created_at DESC
LIMIT $num_episodes`

const qNodesByNames = `
MATCH (n:Entity)
WHERE n.group_id IN $group_ids
AND n.name IN $names
RETURN
n.uuid AS uuid,
n.name AS name,
n.group_id AS group_id,
n.created_at AS created_at,
n.summary AS summary,
labels(n) AS labels,
properties(n) AS attributes`

const qNodeSimilarity = `
MATCH (n:Entity)
WHERE n.group_id IN $group_ids
WITH n, (2 - vec.cosineDistance(n.name_embedding, vecf32($search_vector)))/2 AS score
WHERE score > $min_score
RETURN
n.uuid AS uuid,
n.name AS name,
n.group_id AS group_id,
n.created_at AS created_at,
n.summary AS summary,
labels(n) AS labels,
properties(n) AS attributes
ORDER BY score DESC
LIMIT $limit`

// qNodeSimilarityANN is the approximate dispatch of the ingestion dedup
// similarity query over the Entity name vector index: the server returns
// at most k rows ordered by distance ascending, the score column is that
// raw distance, and the similarity minimum applies to the converted score
// after retrieval. The group membership condition of the exact scan is
// omitted: it is graph-key-redundant under routing, which keeps the
// group-scoped dedup query HNSW-eligible.
const qNodeSimilarityANN = `
CALL db.idx.vector.queryNodes('Entity', 'name_embedding', $k, vecf32($search_vector))
YIELD node AS n, score
RETURN
n.uuid AS uuid,
n.name AS name,
n.group_id AS group_id,
n.created_at AS created_at,
n.summary AS summary,
labels(n) AS labels,
properties(n) AS attributes,
score AS score`

const qSagaByName = `
MATCH (s:Saga {name: $name, group_id: $group_id})
RETURN s.uuid AS uuid, s.name AS name, s.group_id AS group_id, s.created_at AS created_at,
s.first_episode_uuid AS first_episode_uuid, s.last_episode_uuid AS last_episode_uuid`

const qSagaPreviousEpisode = `
MATCH (s:Saga {uuid: $saga_uuid})-[:HAS_EPISODE]->(e:Episodic)
WHERE e.uuid <> $current_episode_uuid
RETURN e.uuid AS uuid
ORDER BY e.valid_at DESC, e.created_at DESC
LIMIT 1`

// execViewQuery is the shared dispatch path of the fixed pipeline queries:
// cancellation check, readiness gate on the view, parameter conversion,
// then one raw statement through the root driver.
func (q rootQueries) execViewQuery(ctx context.Context, view *driver.GraphView, op, query string, params map[string]any) ([]map[string]any, error) {
	if err := ctx.Err(); err != nil {
		return nil, grapherr.NewCancelledError(op, err)
	}
	if err := view.EnsureReady(ctx); err != nil {
		return nil, err
	}
	converted, err := driver.ToParams(params)
	if err != nil {
		return nil, err
	}
	return q.root.Execute(ctx, view.GraphKey(), query, converted)
}

func (q rootQueries) priorEpisodes(ctx context.Context, view *driver.GraphView, reference time.Time, source models.SourceKind, limit int) ([]models.EpisodicNode, error) {
	const op = "prior-episodes"
	rows, err := q.execViewQuery(ctx, view, op, qPriorEpisodes, map[string]any{
		"reference_time": utils.FormatPythonISO(reference),
		"group_ids":      []string{view.GroupID()},
		"source":         string(source),
		"num_episodes":   limit,
	})
	if err != nil {
		return nil, err
	}
	episodes, err := episodesFromRows(rows)
	if err != nil {
		return nil, grapherr.QueryError(op, err)
	}
	// The query returns newest first; the pipeline consumes chronological
	// order, so reverse in place.
	slices.Reverse(episodes)
	return episodes, nil
}

func (q rootQueries) nodesByNames(ctx context.Context, view *driver.GraphView, names []string, groupID string) ([]models.EntityNode, error) {
	const op = "nodes-by-names"
	unique := make([]string, 0, len(names))
	for _, name := range names {
		if name != "" && !slices.Contains(unique, name) {
			unique = append(unique, name)
		}
	}
	slices.Sort(unique)
	if len(unique) == 0 {
		return nil, nil
	}
	rows, err := q.execViewQuery(ctx, view, op, qNodesByNames, map[string]any{
		"names":     unique,
		"group_ids": []string{groupID},
	})
	if err != nil {
		return nil, err
	}
	nodes, err := entityNodesFromRows(rows)
	if err != nil {
		return nil, grapherr.QueryError(op, err)
	}
	return nodes, nil
}

func (q rootQueries) nodeSimilarity(ctx context.Context, view *driver.GraphView, vector []float32, groupID string, limit int, minScore float64) ([]models.EntityNode, error) {
	const op = "node-similarity"
	// The root's configured width is the authority: the index DDL builds
	// it and stored batches are prevalidated against it, so a deployment
	// on a non-default width must not have its queries rejected here.
	if err := embedder.CheckQuery(vector, q.root.VectorDimension()); err != nil {
		return nil, grapherr.NewValidationError(op, err.Error())
	}
	// The dedup query is group-scoped with no filter fields, which makes
	// it HNSW-eligible under the exact/ANN dispatch contract; the exact
	// scan stays the path for filter-carrying callers should this seam
	// grow a filter surface.
	query, params, exact := nodeSimilarityDispatch(search.Eligible(nil), vector, groupID, limit, minScore)
	rows, err := q.execViewQuery(ctx, view, op, query, params)
	if err != nil {
		return nil, err
	}
	if !exact {
		rows, err = keepRowsAboveSimilarity(rows, minScore)
		if err != nil {
			return nil, grapherr.QueryError(op, err)
		}
	}
	nodes, err := entityNodesFromRows(rows)
	if err != nil {
		return nil, grapherr.QueryError(op, err)
	}
	return nodes, nil
}

// nodeSimilarityDispatch resolves the ingestion dedup similarity query's
// statement and parameters. The approximate path takes k equal to the
// caller's candidate budget, returns the raw index distance in the score
// column and omits the group membership condition; the exact path scores
// with the cosine distance function server-side and applies the group and
// minimum-score conditions inside the statement.
func nodeSimilarityDispatch(eligible bool, vector []float32, groupID string, limit int, minScore float64) (string, map[string]any, bool) {
	if eligible {
		return qNodeSimilarityANN, map[string]any{
			"k":             limit,
			"search_vector": vector,
		}, false
	}
	return qNodeSimilarity, map[string]any{
		"search_vector": vector,
		"group_ids":     []string{groupID},
		"limit":         limit,
		"min_score":     minScore,
	}, true
}

// keepRowsAboveSimilarity postfilters approximate rows by the similarity
// minimum: the score column holds the raw index distance, the monotonic
// transform to the similarity scale runs here, and the server's
// distance-ascending order equals similarity-descending, so filtering
// preserves the ranking.
func keepRowsAboveSimilarity(rows []map[string]any, minScore float64) ([]map[string]any, error) {
	out := make([]map[string]any, 0, len(rows))
	for i, row := range rows {
		distance, err := rowDistance(row, i)
		if err != nil {
			return nil, err
		}
		if search.SimilarityFromDistance(distance) > minScore {
			out = append(out, row)
		}
	}
	return out, nil
}

// rowDistance reads one approximate row's score column as the raw index
// distance. Like the search path's rowFloat, every numeric cell shape the
// pinned client returns converts - falkordb-go hands integer cells back as
// int64 - so an integer-typed score does not fail the whole dedup query.
func rowDistance(row map[string]any, i int) (float64, error) {
	value, present := row["score"]
	if !present {
		return 0, fmt.Errorf("row %d has no score column; the projection and the row reader disagree, report the full statement", i)
	}
	switch typed := value.(type) {
	case float64:
		return typed, nil
	case int64:
		return float64(typed), nil
	case int:
		return float64(typed), nil
	default:
		return 0, fmt.Errorf("row %d score column is %T, not a numeric distance; the projection and the row reader disagree, report the full statement", i, value)
	}
}

func (q rootQueries) sagaByName(ctx context.Context, view *driver.GraphView, name, groupID string) (models.SagaNode, bool, error) {
	const op = "saga-by-name"
	rows, err := q.execViewQuery(ctx, view, op, qSagaByName, map[string]any{
		"name":     name,
		"group_id": groupID,
	})
	if err != nil {
		return models.SagaNode{}, false, err
	}
	if len(rows) == 0 {
		return models.SagaNode{}, false, nil
	}
	row := rows[0]
	createdAt, err := rowTime(row, "created_at")
	if err != nil {
		return models.SagaNode{}, false, grapherr.QueryError(op, err)
	}
	return models.SagaNode{
		UUID:             rowStringDefault(row, "uuid"),
		GroupID:          rowStringDefault(row, "group_id"),
		Name:             rowStringDefault(row, "name"),
		CreatedAt:        createdAt,
		FirstEpisodeUUID: rowStringDefault(row, "first_episode_uuid"),
		LastEpisodeUUID:  rowStringDefault(row, "last_episode_uuid"),
	}, true, nil
}

func (q rootQueries) sagaPreviousEpisode(ctx context.Context, view *driver.GraphView, sagaUUID, currentEpisodeUUID string) (string, bool, error) {
	const op = "saga-previous-episode"
	rows, err := q.execViewQuery(ctx, view, op, qSagaPreviousEpisode, map[string]any{
		"saga_uuid":            sagaUUID,
		"current_episode_uuid": currentEpisodeUUID,
	})
	if err != nil {
		return "", false, err
	}
	if len(rows) == 0 {
		return "", false, nil
	}
	return rowStringDefault(rows[0], "uuid"), true, nil
}

// Row decoding for the fixed pipeline queries. The pinned client returns
// scalar properties, string lists for array properties and ISO strings for
// datetimes; timestamps parse through the shared flexible parser.

func episodesFromRows(rows []map[string]any) ([]models.EpisodicNode, error) {
	episodes := make([]models.EpisodicNode, 0, len(rows))
	for i, row := range rows {
		createdAt, err := rowTime(row, "created_at")
		if err != nil {
			return nil, fmt.Errorf("episode row %d: %s", i, err.Error())
		}
		validAt, err := rowTime(row, "valid_at")
		if err != nil {
			return nil, fmt.Errorf("episode row %d: %s", i, err.Error())
		}
		entityEdges, err := rowStringList(row, "entity_edges")
		if err != nil {
			return nil, fmt.Errorf("episode row %d: %s", i, err.Error())
		}
		episodes = append(episodes, models.EpisodicNode{
			UUID:              rowStringDefault(row, "uuid"),
			GroupID:           rowStringDefault(row, "group_id"),
			Name:              rowStringDefault(row, "name"),
			Content:           rowStringDefault(row, "content"),
			Source:            models.SourceKind(rowStringDefault(row, "source")),
			SourceDescription: rowStringDefault(row, "source_description"),
			ValidAt:           validAt,
			CreatedAt:         createdAt,
			EntityEdges:       entityEdges,
		})
	}
	return episodes, nil
}

func entityNodesFromRows(rows []map[string]any) ([]models.EntityNode, error) {
	nodes := make([]models.EntityNode, 0, len(rows))
	for i, row := range rows {
		createdAt, err := rowTime(row, "created_at")
		if err != nil {
			return nil, fmt.Errorf("entity node row %d: %s", i, err.Error())
		}
		labels, err := rowStringList(row, "labels")
		if err != nil {
			return nil, fmt.Errorf("entity node row %d: %s", i, err.Error())
		}
		// labels(n) carries the implicit Entity label plus any legacy
		// group-scoped label; the model keeps only the node's own labels.
		own := make([]string, 0, len(labels))
		dynamic := fmt.Sprintf("Entity_%s", strings.ReplaceAll(rowStringDefault(row, "group_id"), "-", ""))
		for _, label := range labels {
			if label != "Entity" && label != dynamic {
				own = append(own, label)
			}
		}
		attributes, err := driver.DecodeProperties(rowMap(row, "attributes"))
		if err != nil {
			return nil, fmt.Errorf("entity node row %d: %s", i, err.Error())
		}
		nodes = append(nodes, models.EntityNode{
			UUID:       rowStringDefault(row, "uuid"),
			GroupID:    rowStringDefault(row, "group_id"),
			Name:       rowStringDefault(row, "name"),
			Summary:    rowStringDefault(row, "summary"),
			Labels:     own,
			Attributes: attributes,
			CreatedAt:  createdAt,
		})
	}
	return nodes, nil
}

func rowTime(row map[string]any, column string) (time.Time, error) {
	switch value := row[column].(type) {
	case string:
		parsed, err := utils.ParseFlexible(value)
		if err != nil {
			return time.Time{}, fmt.Errorf("column %q holds timestamp %q the parser rejects", column, value)
		}
		return parsed, nil
	case nil:
		return time.Time{}, fmt.Errorf("column %q is missing", column)
	default:
		return time.Time{}, fmt.Errorf("column %q is %T, not a timestamp string", column, value)
	}
}

func rowStringList(row map[string]any, column string) ([]string, error) {
	switch value := row[column].(type) {
	case nil:
		return nil, nil
	case []any:
		out := make([]string, 0, len(value))
		for i, item := range value {
			text, ok := item.(string)
			if !ok {
				return nil, fmt.Errorf("column %q element %d is %T, not a string", column, i, item)
			}
			out = append(out, text)
		}
		return out, nil
	default:
		return nil, fmt.Errorf("column %q is %T, not a list", column, value)
	}
}

func rowStringDefault(row map[string]any, column string) string {
	text, _ := row[column].(string)
	return text
}

func rowMap(row map[string]any, column string) map[string]any {
	m, _ := row[column].(map[string]any)
	return m
}
