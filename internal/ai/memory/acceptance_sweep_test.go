package memory

import (
	"context"
	"fmt"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	grapherr "github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// sweepGraphEpisode is one stored episode in the fake engine's graph: the
// submitted name and fact content, exactly what a later read must observe
// again after the queued write recreates it.
type sweepGraphEpisode struct {
	name    string
	content string
}

// sweepEngine drives the service-level cross-layer sweeps: a tiny graph
// (episodes keyed by UUID), per-group in-call counters with peaks, a
// globally ordered event log, and channel-scripted blocking for the worker
// AddEpisode role (before the mutation boundary, gate held) and the
// synchronous episode deletion (inside the engine, gate held). Waits run on
// real time through channel closes; no LLM, no network, no dialed server.
type sweepEngine struct {
	mu       sync.Mutex
	rec      *orderRecorder
	episodes map[string]sweepGraphEpisode
	cur      map[string]int
	peak     map[string]int
	addCalls int
	delCalls int
	rdCalls  int

	addBlocks map[string]chan struct{} // episode UUID -> release; AddEpisode blocks before the boundary until closed
	delBlock  chan struct{}            // when set, DeleteEpisode blocks inside the engine until closed
}

func newSweepEngine(rec *orderRecorder) *sweepEngine {
	return &sweepEngine{
		rec:       rec,
		episodes:  make(map[string]sweepGraphEpisode),
		cur:       make(map[string]int),
		peak:      make(map[string]int),
		addBlocks: make(map[string]chan struct{}),
	}
}

var _ EnginePort = (*sweepEngine)(nil)

func (f *sweepEngine) enter(group string) {
	f.mu.Lock()
	f.cur[group]++
	f.peak[group] = max(f.peak[group], f.cur[group])
	f.mu.Unlock()
}

func (f *sweepEngine) exit(group string) {
	f.mu.Lock()
	f.cur[group]--
	f.mu.Unlock()
}

func (f *sweepEngine) peakFor(group string) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.peak[group]
}

func (f *sweepEngine) inCallFor(group string) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.cur[group]
}

func (f *sweepEngine) episodeContent(uuid string) (string, bool) {
	f.mu.Lock()
	defer f.mu.Unlock()
	ep, ok := f.episodes[uuid]
	return ep.content, ok
}

func (f *sweepEngine) hasEpisode(uuid string) bool {
	_, ok := f.episodeContent(uuid)
	return ok
}

func (f *sweepEngine) seedEpisode(uuid, content string) {
	f.mu.Lock()
	f.episodes[uuid] = sweepGraphEpisode{name: fmt.Sprintf("episode %s", uuid), content: content}
	f.mu.Unlock()
}

// blockAdd arms the pre-boundary block for one episode UUID and returns its
// release channel; closing it lets the worker AddEpisode proceed.
func (f *sweepEngine) blockAdd(uuid string) chan struct{} {
	release := make(chan struct{})
	f.mu.Lock()
	f.addBlocks[uuid] = release
	f.mu.Unlock()
	return release
}

func (f *sweepEngine) AddEpisode(ctx context.Context, req graphmemory.AddEpisodeRequest) (*graphmemory.AddEpisodeResult, error) {
	uuid, group := "", ""
	if req.EpisodeUUID != nil {
		uuid = *req.EpisodeUUID
	}
	if req.GroupID != nil {
		group = *req.GroupID
	}
	f.enter(group)
	defer f.exit(group)
	f.mu.Lock()
	f.addCalls++
	block := f.addBlocks[uuid]
	f.mu.Unlock()
	if block != nil {
		select {
		case <-block:
		case <-ctx.Done():
			return nil, grapherr.NewCancelledError("add-episode", ctx.Err())
		}
	}
	if req.BeforePersist != nil {
		if err := req.BeforePersist(ctx); err != nil {
			return nil, err
		}
	}
	name, content := req.Name, req.Content
	f.mu.Lock()
	f.episodes[uuid] = sweepGraphEpisode{name: name, content: content}
	f.mu.Unlock()
	f.rec.record(fmt.Sprintf("add:%s", uuid))
	return &graphmemory.AddEpisodeResult{}, nil
}

func (f *sweepEngine) DeleteEpisode(ctx context.Context, groupID *string, episodeUUID string) (graphmemory.ScopedEpisodeRemovalResult, error) {
	group := ""
	if groupID != nil {
		group = *groupID
	}
	f.enter(group)
	defer f.exit(group)
	f.mu.Lock()
	f.delCalls++
	block := f.delBlock
	f.mu.Unlock()
	if block != nil {
		select {
		case <-block:
		case <-ctx.Done():
			return graphmemory.ScopedEpisodeRemovalResult{}, typedBoundaryFailure("delete-episode", episodeUUID, ctx.Err().Error())
		}
	}
	f.mu.Lock()
	deleted := 0
	if _, ok := f.episodes[episodeUUID]; ok {
		delete(f.episodes, episodeUUID)
		deleted = 1
	}
	f.mu.Unlock()
	f.rec.record(fmt.Sprintf("delete:%s", episodeUUID))
	return graphmemory.ScopedEpisodeRemovalResult{
		EpisodeDeleted: deleted,
		SummaryRefresh: graphmemory.SummaryRefreshComplete,
	}, nil
}

func (f *sweepEngine) GetEpisodeEntities(_ context.Context, groupID string, episodeUUIDs []string) (graphmemory.EpisodeContents, error) {
	f.enter(groupID)
	defer f.exit(groupID)
	f.mu.Lock()
	f.rdCalls++
	nodes := make([]models.EntityNode, 0, len(episodeUUIDs))
	for _, uuid := range episodeUUIDs {
		if ep, ok := f.episodes[uuid]; ok {
			nodes = append(nodes, models.EntityNode{UUID: uuid, GroupID: groupID, Name: ep.name, Summary: ep.content})
		}
	}
	f.mu.Unlock()
	f.rec.record(fmt.Sprintf("read:%s", groupID))
	return graphmemory.EpisodeContents{Nodes: nodes}, nil
}

// The remaining port seams stay inert: the service sweeps never dispatch
// them, and the port contract only requires the methods to exist.
func (f *sweepEngine) Search(context.Context, search.SearchInput) (search.Results, error) {
	return search.Results{}, nil
}

func (f *sweepEngine) RetrieveEpisodes(context.Context, graphmemory.EpisodeFilter) ([]models.EpisodicNode, error) {
	return nil, nil
}

func (f *sweepEngine) DeleteEntityEdge(context.Context, *string, string) (graphmemory.DeleteEntityEdgeResult, error) {
	return graphmemory.DeleteEntityEdgeResult{}, nil
}

func (f *sweepEngine) DeleteEntityNode(context.Context, string, string) (graphmemory.DeleteEntityNodeResult, error) {
	return graphmemory.DeleteEntityNodeResult{}, nil
}

func (f *sweepEngine) GetNodesByUUIDs(context.Context, string, []string) ([]models.EntityNode, error) {
	return nil, nil
}

func (f *sweepEngine) AddTriplet(context.Context, graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error) {
	return graphmemory.ScopedTripletResult{Outcome: graphmemory.OutcomeCompleted}, nil
}

// sweepEnv bundles one temp bbolt repository, the sweep engine, and the
// service built over both. The scheduler launch decision belongs to each
// test: the retention-limit sweep keeps it unstarted so an accepted job
// stays durably queued, the gate sweep starts it up front.
type sweepEnv struct {
	repo *bboltstor.Repository
	eng  *sweepEngine
	svc  *Service
	rec  *orderRecorder
}

func newSweepEnv(t *testing.T, cfg SchedulerConfig, drainGrace time.Duration) *sweepEnv {
	t.Helper()
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "sweep.db"), "")
	require.NoError(t, err)
	rec := &orderRecorder{}
	eng := newSweepEngine(rec)
	svc, err := NewService(eng, JournalStore(repo), testLimits(), cfg, ServiceOptions{Repo: repo, DrainGrace: drainGrace, Target: testTargetIdentity()})
	require.NoError(t, err)
	t.Cleanup(func() {
		require.NoError(t, svc.Close())
		repo.Close()
	})
	return &sweepEnv{repo: repo, eng: eng, svc: svc, rec: rec}
}

// sweepSubmit admits one episode for the chat with the given fact content.
func sweepSubmit(t *testing.T, svc *Service, chatID int64, uuid, content string) SubmitResult {
	t.Helper()
	return svc.Submit(t.Context(), SubmitRequest{
		ChatID:  chatID,
		UUID:    uuid,
		Name:    fmt.Sprintf("sweep episode %s", uuid),
		Content: content,
		Actor:   bboltstor.JournalActor{Kind: "character", ID: fmt.Sprintf("%d", chatID)},
	})
}

// awaitRowGone waits until the journal holds no row for the UUID: rows
// disappear only through the completed-cleanup path of the state machine,
// so absence proves the job finished without quarantine or terminal
// failure.
func (env *sweepEnv) awaitRowGone(t *testing.T, chatID int64, uuid string) {
	t.Helper()
	require.Eventually(t, func() bool {
		_, err := env.svc.store.GetJournalRow(chatID, uuid)
		return err != nil
	}, 5*time.Second, 5*time.Millisecond, "the journal row for %s never completed and cleaned up", uuid)
}

// TestSweepQueuedAcceptedWriteRecreatesDeletedData proves the documented
// retention limit end to end: a synchronous episode deletion can run while
// an accepted add_memory job is still queued (the scheduler has not
// launched, so the job holds no gate token), and the later worker run
// recreates the deleted data through the normal journal state machine. No
// error surfaces to either caller.
func TestSweepQueuedAcceptedWriteRecreatesDeletedData(t *testing.T) {
	const chat = int64(42)
	const episodeUUID = "11111111-1111-1111-1111-111111111111"
	factText := "sweep fact: the queued accepted write recreates deleted data"
	env := newSweepEnv(t, fastCfg(1), 250*time.Millisecond)
	// The episode and its fact already live in the graph (written by an
	// earlier interaction); the synchronous deletion targets exactly this
	// record while the new write for the same fact sits queued.
	env.eng.seedEpisode(episodeUUID, factText)

	// The accepted admission is durable; the scheduler stays unlaunched, so
	// the queued job cannot run and holds no mutation gate token.
	res := sweepSubmit(t, env.svc, chat, episodeUUID, factText)
	require.Equal(t, SubmitAccepted, res.Outcome)
	require.NoError(t, res.Err)
	row, err := env.svc.store.GetJournalRow(chat, episodeUUID)
	require.NoError(t, err)
	assert.Equal(t, bboltstor.JournalStatePending, row.State, "the accepted row must sit durably pending before the worker runs")

	// The synchronous deletion completes while the accepted write is queued:
	// nothing holds the chat's gate, so the call cannot block.
	type deleteResult struct {
		res graphmemory.ScopedEpisodeRemovalResult
		err error
	}
	deleteDone := make(chan deleteResult, 1)
	go func() {
		res, err := env.svc.DeleteEpisode(context.Background(), chat, episodeUUID)
		deleteDone <- deleteResult{res: res, err: err}
	}()
	var del deleteResult
	select {
	case del = <-deleteDone:
	case <-time.After(2 * time.Second):
		t.Fatal("the queued accepted write must not block the synchronous deletion")
	}
	require.NoError(t, del.err)
	assert.Equal(t, 1, del.res.EpisodeDeleted, "the seeded episode was deleted synchronously")
	assert.False(t, env.eng.hasEpisode(episodeUUID), "the synchronous deletion removed the record")

	// Releasing the worker: the startup scan adopts the pending row and the
	// scheduler runs it to completed cleanup.
	require.NoError(t, env.svc.Start(t.Context()))
	env.awaitRowGone(t, chat, episodeUUID)
	assert.False(t, env.svc.MutationsBlocked(chat), "the normal completion path never blocks the chat")

	content, ok := env.eng.episodeContent(episodeUUID)
	require.True(t, ok, "the queued write must execute after the deletion")
	assert.Equal(t, factText, content, "the recreated record carries the accepted fact content")

	// A subsequent read observes the recreated record.
	contents, err := env.svc.GetEpisodeEntities(t.Context(), chat, []string{episodeUUID})
	require.NoError(t, err)
	require.Len(t, contents.Nodes, 1)
	assert.Equal(t, episodeUUID, contents.Nodes[0].UUID)
	assert.Equal(t, factText, contents.Nodes[0].Summary)
}

// TestSweepGateSerializesJournalJobWithSyncMutation proves the gate's two
// directions and its deliberate non-ordering, all through the real
// scheduler path on a single worker slot: a running journal job blocks a
// synchronous deletion until the job ends; a blocked synchronous deletion
// holds up a due journal job; and a synchronous deletion submitted after a
// queued job still completes before that job runs when the job cannot
// start (its only worker slot is occupied by another chat's running job).
// The per-group in-call peak must stay at one throughout.
func TestSweepGateSerializesJournalJobWithSyncMutation(t *testing.T) {
	const chat = int64(42)
	const otherChat = int64(41)
	const group = "42"
	const otherGroup = "41"
	const legAUUID = "11111111-1111-1111-1111-111111111111"
	const legBJobUUID = "22222222-2222-2222-2222-222222222222"
	const legCUUID = "33333333-3333-3333-3333-333333333333"
	const legCOtherUUID = "44444444-4444-4444-4444-444444444444"
	const legAEpisode = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
	const legBEpisode = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
	const legCEpisode = "cccccccc-cccc-cccc-cccc-cccccccccccc"

	cfg := fastCfg(1)
	cfg.JobTimeout = 10 * time.Second
	env := newSweepEnv(t, cfg, 250*time.Millisecond)
	require.NoError(t, env.svc.Start(t.Context()))

	t.Run("running journal job blocks the synchronous deletion", func(t *testing.T) {
		release := env.eng.blockAdd(legAUUID)
		res := sweepSubmit(t, env.svc, chat, legAUUID, "sweep leg a")
		require.Equal(t, SubmitAccepted, res.Outcome)
		require.Eventually(t, func() bool { return env.eng.inCallFor(group) == 1 },
			2*time.Second, 5*time.Millisecond, "the journal job must be running inside the engine")

		deleteDone := make(chan error, 1)
		go func() {
			env.rec.record("delete-a-requested")
			_, err := env.svc.DeleteEpisode(t.Context(), chat, legAEpisode)
			deleteDone <- err
		}()
		// Wait for the request marker before releasing: at that moment the
		// worker provably still holds the chat inside the engine, so the
		// parked deletion was requested against a busy chat.
		require.Eventually(t, func() bool { return env.rec.index("delete-a-requested") >= 0 },
			2*time.Second, 2*time.Millisecond, "the deletion request must be issued while the job holds the chat")

		close(release)
		require.NoError(t, <-deleteDone)
		env.awaitRowGone(t, chat, legAUUID)
		// The deletion was requested while the job still ran, its engine
		// entry followed the job's engine return, and the two never
		// overlapped in the engine.
		assert.Less(t, env.rec.index("delete-a-requested"), env.rec.index(fmt.Sprintf("add:%s", legAUUID)),
			"the deletion was requested while the job held the chat")
		assert.Less(t, env.rec.index(fmt.Sprintf("add:%s", legAUUID)), env.rec.index(fmt.Sprintf("delete:%s", legAEpisode)),
			"the deletion's engine call must follow the job's")
		assert.Equal(t, 1, env.eng.peakFor(group), "the job and the deletion must never overlap in the engine")
	})

	t.Run("blocked synchronous deletion holds up the due journal job", func(t *testing.T) {
		env.eng.seedEpisode(legBEpisode, "sweep leg b")
		release := make(chan struct{})
		env.eng.mu.Lock()
		env.eng.delBlock = release
		env.eng.mu.Unlock()

		deleteDone := make(chan error, 1)
		go func() {
			_, err := env.svc.DeleteEpisode(t.Context(), chat, legBEpisode)
			deleteDone <- err
		}()
		require.Eventually(t, func() bool { return env.eng.inCallFor(group) == 1 },
			2*time.Second, 5*time.Millisecond, "the synchronous deletion must be running inside the engine, holding the gate")

		res := sweepSubmit(t, env.svc, chat, legBJobUUID, "sweep leg b")
		require.Equal(t, SubmitAccepted, res.Outcome, "a due job is admitted while the gate is held; only its execution waits")
		assert.Equal(t, -1, env.rec.index(fmt.Sprintf("add:%s", legBJobUUID)),
			"the due job must not reach the engine while the synchronous deletion holds the chat")

		close(release)
		require.NoError(t, <-deleteDone)
		env.awaitRowGone(t, chat, legBJobUUID)
		assert.Less(t, env.rec.index(fmt.Sprintf("delete:%s", legBEpisode)), env.rec.index(fmt.Sprintf("add:%s", legBJobUUID)),
			"the job's engine call must follow the synchronous deletion's")
		assert.Equal(t, 1, env.eng.peakFor(group), "the deletion and the job must never overlap in the engine")
	})

	t.Run("synchronous deletion submitted after a queued job completes first", func(t *testing.T) {
		env.eng.seedEpisode(legCEpisode, "sweep leg c")
		otherRelease := env.eng.blockAdd(legCOtherUUID)
		res := sweepSubmit(t, env.svc, otherChat, legCOtherUUID, "sweep leg c other chat")
		require.Equal(t, SubmitAccepted, res.Outcome)
		require.Eventually(t, func() bool { return env.eng.inCallFor(otherGroup) == 1 },
			2*time.Second, 5*time.Millisecond, "the other chat's job must occupy the only worker slot")

		// The chat's job is accepted while the single worker slot is busy:
		// it stays queued and holds no gate token, so the later-submitted
		// synchronous deletion on the same chat completes before it runs.
		queued := sweepSubmit(t, env.svc, chat, legCUUID, "sweep leg c queued")
		require.Equal(t, SubmitAccepted, queued.Outcome)

		env.rec.record("delete-c-requested")
		delRes, err := env.svc.DeleteEpisode(t.Context(), chat, legCEpisode)
		require.NoError(t, err)
		assert.Equal(t, 1, delRes.EpisodeDeleted)
		assert.Equal(t, -1, env.rec.index(fmt.Sprintf("add:%s", legCUUID)),
			"the queued job must not have run while its worker slot was occupied")

		close(otherRelease)
		env.awaitRowGone(t, otherChat, legCOtherUUID)
		env.awaitRowGone(t, chat, legCUUID)
		assert.Less(t, env.rec.index(fmt.Sprintf("delete:%s", legCEpisode)), env.rec.index(fmt.Sprintf("add:%s", legCUUID)),
			"a synchronous deletion submitted after the queued job completed first: the gate does not order durable FIFO positions")
		assert.Equal(t, 1, env.eng.peakFor(group), "the two chat mutations ran serialized")
	})
}

// TestSweepShutdownCancelsReadsAndMutationsThenClosesDeps proves the
// shutdown half through the real lifecycle: an in-flight read (never gated,
// drain-set counted) and an in-flight post-boundary deletion are both
// canceled at drain-grace expiry, well before the job timeout, new
// admissions are refused from close onset, and the owned engine closes
// strictly after both callers quiesce.
func TestSweepShutdownCancelsReadsAndMutationsThenClosesDeps(t *testing.T) {
	cfg := fastCfg(2)
	cfg.JobTimeout = 10 * time.Second
	env := newSyncOpsEnv(t, cfg, 100*time.Millisecond)
	const chat = int64(61)
	const episodeUUID = "88888888-8888-8888-8888-888888888888"
	// Never closed: only the grace-expiry cancellation can end both calls,
	// which proves the cancel comes from the lifecycle, not the job timeout.
	release := make(chan struct{})
	env.eng.removeScript = &syncOpsScript{mode: syncOpsBlockCrossed, release: release}
	env.eng.readScript = &syncOpsScript{mode: syncOpsBlockPlain, release: release}

	deleteDone := make(chan error, 1)
	readDone := make(chan error, 1)
	go func() {
		_, err := env.svc.DeleteEpisode(context.Background(), chat, episodeUUID)
		env.rec.record("delete-returned")
		deleteDone <- err
	}()
	go func() {
		_, err := env.svc.GetEpisodeEntities(context.Background(), chat, []string{episodeUUID})
		env.rec.record("read-returned")
		readDone <- err
	}()
	require.Eventually(t, func() bool { return env.eng.removeCalls() == 1 && env.eng.readCalls() == 1 },
		2*time.Second, 5*time.Millisecond, "both callers must be blocked inside the engine")

	closed := make(chan error, 1)
	start := time.Now()
	go func() { closed <- env.svc.Close() }()

	// Admissions flip to refused at close onset, while both callers are
	// still parked in the engine. A probe that gets admitted must release
	// immediately or it would join the drain set the close path waits on.
	require.Eventually(t, func() bool {
		if err := env.svc.BeginCall(); err != nil {
			return true
		}
		env.svc.EndCall()
		return false
	}, 2*time.Second, 5*time.Millisecond, "new admissions must be refused once close has begun")

	select {
	case err := <-deleteDone:
		require.ErrorIs(t, err, ErrDeleteEpisodeUnknownOutcome,
			"grace-expiry cancellation of a boundary-crossed deletion reports the unknown outcome")
	case <-time.After(3 * time.Second):
		t.Fatal("the grace expiry never canceled the stuck deletion")
	}
	select {
	case err := <-readDone:
		require.ErrorIs(t, err, context.Canceled, "the in-flight read must observe the grace-expiry cancellation")
	case <-time.After(3 * time.Second):
		t.Fatal("the grace expiry never canceled the stuck read")
	}
	assert.Less(t, time.Since(start), 5*time.Second,
		"both cancellations must come from the drain grace, well before the job timeout")

	require.NoError(t, <-closed)
	assert.Equal(t, 1, env.closer.closeCount(), "the owned engine must close exactly once")
	assert.Less(t, env.rec.index("delete-returned"), env.rec.index("engine-closed"),
		"the engine closer must run strictly after the deletion returned")
	assert.Less(t, env.rec.index("read-returned"), env.rec.index("engine-closed"),
		"the engine closer must run strictly after the read returned")
}
