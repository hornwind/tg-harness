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

	"github.com/hornwind/tg-harness/internal/graphmemory/crossencoder"
	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/fanout"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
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
type communityUpdater func(ctx context.Context, bound boundStorage, episode *models.EpisodicNode, nodes []models.EntityNode) ([]models.CommunityNode, []models.CommunityMembershipEdge, error)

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

	// storage is the selected backend's operation boundary; bindScope binds
	// its per-group operation set. Production binds the backend adapter's
	// Scope method, scripted tests substitute their own assemblies.
	storage   storage
	bindScope func(groupID *string) scopedStorage

	// similarity is the ingestion similarity candidate lookup: it still
	// runs in this package and is the last query the search seam owns.
	similarity similarityQueries

	// updateCommunities is the community update seam; New assigns this
	// task's bound method value, so a per-call flag set always runs the
	// real episode-driven update.
	updateCommunities communityUpdater

	// newSearcher binds the production FalkorSearcher over the injected
	// root driver's dispatch adapter.
	newSearcher func(view *driver.GraphView, groupID string) (search.Searcher, error)
}

// boundStorage is the storage of one resolved group: the operation set
// bound to it, its in-graph group identifier, and the graph view the
// still view-bound search seam reads. The view leaves once search is
// extracted.
type boundStorage struct {
	group string
	ops   scopedStorage
	view  *driver.GraphView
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
		similarity:             similarityQueries{root: root},
		newSearcher:            productionSearcher(root),
	}
	g.storage = newFalkorStorage(root, g.similarity)
	g.bindScope = g.storage.Scope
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

// bound resolves the effective group, binds the backend's operation set to
// it and applies the call's persist gate. A persist gate installed on the
// call context (only AddEpisode installs one) wraps every store so each
// semantic write anywhere in the invocation fires the gate first -
// including nested paths that resolve their own binding, such as the
// community updates. A context without a gate returns the set unchanged.
func (g *GraphMemory) bound(ctx context.Context, groupID *string) (boundStorage, error) {
	group, err := g.resolveGroup(groupID)
	if err != nil {
		return boundStorage{}, err
	}
	ops := g.bindScope(group)
	if gate := persistGateFrom(ctx); gate != nil {
		ops = ops.withGate(gate)
	}
	return boundStorage{
		group: resolveGroupScopeValue(group).GroupID,
		ops:   ops,
		view:  g.root.View(group),
	}, nil
}

// searchExecutor adapts the injected root driver's raw statement dispatch
// to the FalkorDB adapter's Executor seam; the searcher gates readiness
// through the view, so this adapter only dispatches.
type searchExecutor struct{ root *driver.Root }

func (e searchExecutor) Execute(ctx context.Context, key, query string, params map[string]any) ([]map[string]any, error) {
	return e.root.Execute(ctx, key, query, params)
}

// productionSearcher binds the FalkorDB-backed searcher over the injected
// root driver's dispatch adapter, scoped to the call's group.
func productionSearcher(root *driver.Root) func(*driver.GraphView, string) (search.Searcher, error) {
	return func(view *driver.GraphView, groupID string) (search.Searcher, error) {
		return driver.NewFalkorSearcher(searchExecutor{root: root}, view, []string{groupID}, root.RelationshipVectorSupported)
	}
}

// similarityQueries is the ingestion similarity candidate lookup: the one
// query the pipeline still runs from this package. The statement pair, the
// exact/approximate dispatch and the row decoding belong to the FalkorDB
// adapter; this seam keeps the query's width validation, which the root
// owns and which must run before any dispatch.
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
