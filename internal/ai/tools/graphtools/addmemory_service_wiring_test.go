package graphtools

import (
	"context"
	"fmt"
	"path/filepath"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
)

// neverEngine fails the test if any engine method runs: add_memory
// admission and refusals never reach the engine.
type neverEngine struct{}

func (neverEngine) AddEpisode(context.Context, graphmemory.AddEpisodeRequest) (*graphmemory.AddEpisodeResult, error) {
	panic("the add_memory admission path must never reach the engine")
}
func (neverEngine) Search(context.Context, search.SearchInput) (search.Results, error) {
	panic("the add_memory admission path must never reach the engine")
}
func (neverEngine) RetrieveEpisodes(context.Context, graphmemory.EpisodeFilter) ([]models.EpisodicNode, error) {
	panic("the add_memory admission path must never reach the engine")
}
func (neverEngine) DeleteEntityEdge(context.Context, *string, string) (graphmemory.DeleteEntityEdgeResult, error) {
	panic("the add_memory admission path must never reach the engine")
}
func (neverEngine) GetNodesByUUIDs(context.Context, string, []string) ([]models.EntityNode, error) {
	panic("the add_memory admission path must never reach the engine")
}

var _ memory.EnginePort = neverEngine{}

func (neverEngine) GetEpisodeEntities(context.Context, string, []string) (graphmemory.EpisodeContents, error) {
	panic("the add_memory admission path must never reach the engine")
}
func (neverEngine) DeleteEpisode(context.Context, *string, string) (graphmemory.ScopedEpisodeRemovalResult, error) {
	panic("the add_memory admission path must never reach the engine")
}
func (neverEngine) AddTriplet(context.Context, graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error) {
	panic("the add_memory admission path must never reach the engine")
}

// Admission never reaches the engine; this method panics exactly like the other
// unscripted seams in this fake.
func (neverEngine) DeleteEntityNode(context.Context, string, string) (graphmemory.DeleteEntityNodeResult, error) {
	panic("the add_memory admission path must never reach the engine")
}

type seededScanRow struct {
	chatID int64
	key    string
	raw    []byte
}

// probeStore forwards every JournalStore method to the real repository
// while observing or gating the two the admission path exercises: the
// startup scan (fabricated rows install a local block with nothing
// persisted) and the durable admission (observed, optionally held).
type probeStore struct {
	memory.JournalStore

	mu           sync.Mutex
	scanSeed     []seededScanRow
	admitGate    chan struct{} // when set, the first admission blocks until closed
	admitEntered chan struct{} // closed once the first admission entered the store
	admits       atomic.Int64
}

func (s *probeStore) ForEachJournalRow(visit func(chatID int64, key string, raw []byte) error) error {
	s.mu.Lock()
	seed := slices.Clone(s.scanSeed)
	s.mu.Unlock()
	for _, r := range seed {
		if err := visit(r.chatID, r.key, r.raw); err != nil {
			return err
		}
	}
	return s.JournalStore.ForEachJournalRow(visit)
}

func (s *probeStore) AdmitJournalRow(chatID int64, adm bboltstor.JournalAdmission, limits bboltstor.JournalAdmissionLimits, now time.Time) (uint64, error) {
	s.admits.Add(1)
	s.mu.Lock()
	entered, gate := s.admitEntered, s.admitGate
	s.admitEntered, s.admitGate = nil, nil
	s.mu.Unlock()
	if entered != nil {
		close(entered)
	}
	if gate != nil {
		<-gate
	}
	return s.JournalStore.AdmitJournalRow(chatID, adm, limits, now)
}

// testTargetIdentity is the storage identity these fixtures bind their
// journal to. No graph destination is involved, so the value only has to
// agree between the stored binding and the service options.
func testTargetIdentity() memory.TargetIdentity {
	return memory.TargetIdentity{
		Provider: "falkordb",
		Endpoint: "127.0.0.1:6379",
		Database: "graph-keys",
		Routing:  "falkordb-graph-keys.v1",
	}
}

// bindTarget records the fixture binding on repo. A journal that already
// carries a binding is compared rather than scanned, so the probe's
// fabricated scan rows reach only the startup scan, which is the path
// these fixtures exercise.
func bindTarget(t *testing.T, repo *bboltstor.Repository) {
	t.Helper()
	at := time.Now().UTC()
	require.NoError(t, repo.PutJournalTarget(bboltstor.JournalTargetRecord{
		Version:   bboltstor.JournalTargetEntryVersion,
		Provider:  testTargetIdentity().Provider,
		Endpoint:  testTargetIdentity().Endpoint,
		Database:  testTargetIdentity().Database,
		Routing:   testTargetIdentity().Routing,
		CreatedAt: at,
		UpdatedAt: at,
	}))
}

// registerAddMemoryOverService mirrors the production register closure:
// a real *memory.Service over a temp bbolt repository, tools registered
// through RegisterTools with the same Deps shape tgrouter passes.
func registerAddMemoryOverService(t *testing.T, store *probeStore) (Tool, *memory.Service) {
	t.Helper()
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "data.db"), "contexts")
	require.NoError(t, err)
	t.Cleanup(func() { _ = repo.DB.Close() })
	store.JournalStore = repo
	bindTarget(t, repo)

	svc, err := memory.NewService(
		neverEngine{},
		store,
		bboltstor.JournalAdmissionLimits{PerChatLimit: 64, GlobalLimit: 1024, MaxEntryBytes: 64 * 1024},
		memory.SchedulerConfig{WorkerConcurrency: 1, RetryBase: time.Millisecond, RetryCap: 2 * time.Millisecond, MaxAttempts: 2, JobTimeout: 50 * time.Millisecond},
		memory.ServiceOptions{Repo: repo, DrainGrace: 50 * time.Millisecond, Target: testTargetIdentity()},
	)
	require.NoError(t, err)
	require.NoError(t, svc.Start(t.Context())) // scan runs; fabricated seeds install local blocks
	t.Cleanup(func() { _ = svc.Close() })

	var add Tool
	require.NoError(t, RegisterTools(func(tool Tool) error {
		if tool.Name() == ToolNameAddMemory {
			add = tool
		}
		return nil
	}, Deps{
		Submitter:           svc, // the production wiring under test
		Lifecycle:           svc,
		NodeSearcher:        &fakeNodeSearcher{},
		FactSearcher:        &fakeFactSearcher{},
		EpisodeLister:       &fakeEpisodeLister{},
		EdgeDeleter:         &fakeEdgeDeleter{},
		NodeDeleter:         svc, // the production wiring binds the service here too
		EpisodeEntityReader: svc, // the production wiring binds the service here too
		EpisodeDeleter:      svc, // the production wiring binds the service here too
		TripletAdder:        svc, // the production wiring binds the service here too
		ResultCaps:          ResultCaps{NodeCap: 10, FactsCap: 20, ResultBudgetBytes: 16 * 1024},
		Limits:              testLimits(),
		EpisodeLimits:       EpisodeLimits{Default: 10, Max: 50},
	}))
	require.NotNil(t, add)
	return add, svc
}

func TestAddMemoryRefusedWhileServiceClosing(t *testing.T) {
	store := &probeStore{}
	add, svc := registerAddMemoryOverService(t, store)

	// Hold one admitted caller so Close parks in its drain phase.
	require.NoError(t, svc.BeginCall())
	closeDone := make(chan error, 1)
	go func() { closeDone <- svc.Close() }()

	// Deterministically wait for the closed flip: the same admission
	// gate Submit uses starts refusing.
	require.Eventually(t, func() bool {
		if err := svc.BeginCall(); err != nil {
			return true
		}
		svc.EndCall()
		return false
	}, 2*time.Second, 5*time.Millisecond, "Close must flip admissions to refused")

	_, err := add.Call(mainScopeCtx(t, 42), `{"name":"n","text":"t"}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), phraseNotAccepted)
	assert.Contains(t, err.Error(), "shutting down")
	assert.Zero(t, store.admits.Load(), "a refused call must never reach durable storage admission")

	svc.EndCall() // release the held caller
	require.NoError(t, <-closeDone)
}

func TestAdmittedAddMemoryJoinsCloseDrainSet(t *testing.T) {
	store := &probeStore{}
	gate := make(chan struct{})
	entered := make(chan struct{})
	store.admitGate = gate
	store.admitEntered = entered
	add, svc := registerAddMemoryOverService(t, store)

	type callResult struct {
		out string
		err error
	}
	callDone := make(chan callResult, 1)
	go func() {
		out, err := add.Call(mainScopeCtx(t, 42), `{"name":"n","text":"t"}`)
		callDone <- callResult{out: out, err: err}
	}()

	<-entered // the submit passed admission counting and sits inside the store
	closeDone := make(chan error, 1)
	go func() { closeDone <- svc.Close() }()

	// Close must park in its drain: the counted submit has not returned.
	select {
	case err := <-closeDone:
		t.Fatalf("Close completed while an admitted add_memory was in flight: %v", err)
	case <-time.After(150 * time.Millisecond):
	}

	close(gate) // use the captured channel; the store nils its field on entry
	res := <-callDone
	require.NoError(t, res.err)
	assert.Contains(t, res.out, `"accepted":true`)
	require.NoError(t, <-closeDone)
}

func TestAddMemoryRefusedForLocallyBlockedChatBeforeStorage(t *testing.T) {
	const blockedChat, otherChat = int64(11), int64(22)
	now := time.Now().UTC()
	seed, err := bboltstor.EncodeJournalRow(bboltstor.JournalRow{
		Version:       bboltstor.JournalEntryVersion,
		UUID:          "seed-needs-reconciliation-1",
		Group:         fmt.Sprintf("%d", blockedChat),
		Sequence:      1,
		Name:          "seed",
		Content:       "seed",
		ReferenceTime: now,
		Actor:         bboltstor.JournalActor{Kind: "character", ID: fmt.Sprintf("%d", blockedChat)},
		State:         bboltstor.JournalStateNeedsReconciliation,
		// A nil MutationStarted is rejected by the row codec; the
		// explicit true marker is the shape a quarantined row carries.
		MutationStarted: new(true),
		CreatedAt:       now,
		UpdatedAt:       now,
	})
	require.NoError(t, err)
	store := &probeStore{scanSeed: []seededScanRow{{chatID: blockedChat, key: "seed-needs-reconciliation-1", raw: seed}}}
	add, svc := registerAddMemoryOverService(t, store)

	// The startup scan installed a local block; nothing was persisted.
	require.True(t, svc.MutationsBlocked(blockedChat))
	require.False(t, svc.MutationsBlocked(otherChat))

	_, err = add.Call(mainScopeCtx(t, blockedChat), `{"name":"n","text":"t"}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), phraseNotAccepted)
	assert.Contains(t, err.Error(), "blocked")
	assert.Zero(t, store.admits.Load(), "the local block must refuse before durable storage admission")

	// Chat-scoped: an unblocked chat still admits through the same tool.
	// Halt dispatch first so the admitted row never reaches the engine.
	svc.StopScheduling()
	out, err := add.Call(mainScopeCtx(t, otherChat), `{"name":"n","text":"t"}`)
	require.NoError(t, err)
	assert.Contains(t, out, `"accepted":true`)
	assert.Equal(t, int64(1), store.admits.Load())
}
