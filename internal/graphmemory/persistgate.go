package graphmemory

import (
	"context"
	"sync"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// persistGate carries one invocation's optional mutation-boundary hook: the
// first episode-semantic mutation dispatch fires it exactly once, and its
// error blocks every semantic write of the invocation. Community updates
// dispatch writes from concurrent goroutines, so firing is serialized and
// the outcome is sticky: after the hook ran, later writers see the settled
// result instead of rerunning the hook or proceeding after an abort.
type persistGate struct {
	mu    sync.Mutex
	hook  func(context.Context) error
	fired bool
	err   error
}

// beforeWrite fires the hook on the first semantic write and returns its
// outcome unchanged. The hook's error is relayed as-is: the caller owns the
// callback and therefore the failure's meaning, and the engine must not
// reinterpret it as one of its own operation kinds.
func (p *persistGate) beforeWrite(ctx context.Context) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.fired {
		return p.err
	}
	p.fired = true
	p.err = p.hook(ctx)
	return p.err
}

// persistGateKey is unexported so nothing outside this package can attach
// or read a gate; only AddEpisode installs one.
type persistGateKey struct{}

func withPersistGate(ctx context.Context, gate *persistGate) context.Context {
	return context.WithValue(ctx, persistGateKey{}, gate)
}

func persistGateFrom(ctx context.Context) *persistGate {
	gate, _ := ctx.Value(persistGateKey{}).(*persistGate)
	return gate
}

// The gated stores wrap exactly the write methods; reads promote through
// the embedded interface untouched, so lookups and the readiness/index
// setup that rides first-use dispatch never fire the hook.
type gatedEpisodes struct {
	storeEpisodes
	gate *persistGate
}

func (s gatedEpisodes) SaveBatch(ctx context.Context, episodes []models.EpisodicNode) error {
	if err := s.gate.beforeWrite(ctx); err != nil {
		return err
	}
	return s.storeEpisodes.SaveBatch(ctx, episodes)
}

type gatedEntities struct {
	storeEntities
	gate *persistGate
}

func (s gatedEntities) SaveBatch(ctx context.Context, nodes []models.EntityNode) error {
	if err := s.gate.beforeWrite(ctx); err != nil {
		return err
	}
	return s.storeEntities.SaveBatch(ctx, nodes)
}

type gatedEdges struct {
	storeEdges
	gate *persistGate
}

func (s gatedEdges) SaveEpisodeGetOrUpdate(ctx context.Context, episode models.EpisodicNode) (models.EpisodicNode, error) {
	if err := s.gate.beforeWrite(ctx); err != nil {
		return models.EpisodicNode{}, err
	}
	return s.storeEdges.SaveEpisodeGetOrUpdate(ctx, episode)
}

func (s gatedEdges) SaveMentionsBatch(ctx context.Context, edges []models.MentionsEdge) error {
	if err := s.gate.beforeWrite(ctx); err != nil {
		return err
	}
	return s.storeEdges.SaveMentionsBatch(ctx, edges)
}

func (s gatedEdges) SaveEntityEdgeBatch(ctx context.Context, edges []models.EntityEdge) error {
	if err := s.gate.beforeWrite(ctx); err != nil {
		return err
	}
	return s.storeEdges.SaveEntityEdgeBatch(ctx, edges)
}

func (s gatedEdges) SaveNextEpisodeBatch(ctx context.Context, edges []models.NextEpisodeEdge) error {
	if err := s.gate.beforeWrite(ctx); err != nil {
		return err
	}
	return s.storeEdges.SaveNextEpisodeBatch(ctx, edges)
}

func (s gatedEdges) SaveHasEpisodeBatch(ctx context.Context, edges []models.HasEpisodeEdge) error {
	if err := s.gate.beforeWrite(ctx); err != nil {
		return err
	}
	return s.storeEdges.SaveHasEpisodeBatch(ctx, edges)
}

type gatedSagas struct {
	storeSagas
	gate *persistGate
}

func (s gatedSagas) Save(ctx context.Context, saga models.SagaNode) error {
	if err := s.gate.beforeWrite(ctx); err != nil {
		return err
	}
	return s.storeSagas.Save(ctx, saga)
}

type gatedCommunities struct {
	storeCommunities
	gate *persistGate
}

func (s gatedCommunities) SaveBatch(ctx context.Context, nodes []models.CommunityNode) error {
	if err := s.gate.beforeWrite(ctx); err != nil {
		return err
	}
	return s.storeCommunities.SaveBatch(ctx, nodes)
}

type gatedMemberships struct {
	storeMemberships
	gate *persistGate
}

func (s gatedMemberships) SaveMembershipBatch(ctx context.Context, edges []models.CommunityMembershipEdge) error {
	if err := s.gate.beforeWrite(ctx); err != nil {
		return err
	}
	return s.storeMemberships.SaveMembershipBatch(ctx, edges)
}

// withGate wraps every store of the bundle so all semantic writes fire the
// gate first, whatever path fetched or holds the bundle.
func (b scopedStorage) withGate(gate *persistGate) scopedStorage {
	b.episodes = gatedEpisodes{storeEpisodes: b.episodes, gate: gate}
	b.entities = gatedEntities{storeEntities: b.entities, gate: gate}
	b.edges = gatedEdges{storeEdges: b.edges, gate: gate}
	b.sagas = gatedSagas{storeSagas: b.sagas, gate: gate}
	b.communities = gatedCommunities{storeCommunities: b.communities, gate: gate}
	b.memberships = gatedMemberships{storeMemberships: b.memberships, gate: gate}
	return b
}
