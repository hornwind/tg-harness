package memory

import (
	"context"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	grapherr "github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
)

// fakeOutcome selects the scripted result of one AddEpisode call.
type fakeOutcome int

const (
	// fakeSuccess invokes the hook (the boundary always fires first in
	// the real engine) and returns nil.
	fakeSuccess fakeOutcome = iota
	// fakeKindError returns a grapherr of the scripted kind without
	// invoking the hook: a failure proven before any semantic write.
	fakeKindError
	// fakeRelayHookError invokes the hook and returns its error verbatim,
	// modeling the gate contract's relay of a failed marker commit.
	fakeRelayHookError
	// fakeCommitThenError invokes the hook (the boundary crossed) and then
	// returns a kinded error: the remote-commit-then-error shape.
	fakeCommitThenError
	// fakeBlockThenSuccess waits for release or ctx: release fires the
	// hook and succeeds; ctx cancellation cuts the call down before the
	// mutation boundary.
	fakeBlockThenSuccess
	// fakeBlockThenCancelled waits for release or ctx: release fires the
	// hook and succeeds; ctx cancellation returns a cancellation-kind
	// error wrapping the context's cause, with no hook fired (the marker
	// stays false).
	fakeBlockThenCancelled
)

// fakeScript is one episode's scripted behavior. `then` replaces the
// script after its first use, scripting per-attempt sequences. result
// scripts the successful AddEpisodeResult; nil keeps the default empty
// result.
type fakeScript struct {
	outcome    fakeOutcome
	kind       grapherr.Kind
	release    chan struct{}
	then       *fakeScript
	duringCall func(chatID int64, uuid string) error
	result     *graphmemory.AddEpisodeResult
}

func successScript() *fakeScript { return &fakeScript{outcome: fakeSuccess} }

// fakeEngineCall records everything one AddEpisode invocation observed.
type fakeEngineCall struct {
	UUID              string
	EntryState        string
	EntryAttemptCount int
	EntryErr          error
	MarkerTrueOnHook  bool
	CtxErrAtExit      string
	Req               graphmemory.AddEpisodeRequest
	Err               error
}

// fakeEngine is the LLM-free engine seam: it asserts the durable claim at
// entry, optionally invokes the real BeforePersist callback (a real bbolt
// commit), applies a scripted outcome, and records call order. All waits
// run on real time with tiny durations.
type fakeEngine struct {
	store  JournalStore
	chatOf map[string]int64

	mu        sync.Mutex
	scripts   map[string]*fakeScript
	calls     []fakeEngineCall
	cur       map[int64]int
	peak      map[int64]int
	entries   int
	hookCalls []string
}

func newFakeEngine(store JournalStore, chatOf map[string]int64) *fakeEngine {
	return &fakeEngine{
		store:   store,
		chatOf:  chatOf,
		scripts: make(map[string]*fakeScript),
		cur:     make(map[int64]int),
		peak:    make(map[int64]int),
	}
}

func (f *fakeEngine) scriptFor(uuid string) *fakeScript {
	f.mu.Lock()
	defer f.mu.Unlock()
	sc := f.scripts[uuid]
	if sc == nil {
		return &fakeScript{outcome: fakeSuccess}
	}
	if sc.then != nil {
		f.scripts[uuid] = sc.then
	}
	return sc
}

func (f *fakeEngine) AddEpisode(ctx context.Context, req graphmemory.AddEpisodeRequest) (*graphmemory.AddEpisodeResult, error) {
	uuid := ""
	if req.EpisodeUUID != nil {
		uuid = *req.EpisodeUUID
	}
	sc := f.scriptFor(uuid)
	chat := f.chatOf[uuid]

	f.mu.Lock()
	f.entries++
	f.cur[chat]++
	if f.cur[chat] > f.peak[chat] {
		f.peak[chat] = f.cur[chat]
	}
	f.mu.Unlock()
	defer func() {
		f.mu.Lock()
		f.cur[chat]--
		f.mu.Unlock()
	}()

	call := fakeEngineCall{UUID: uuid, Req: req}
	if row, err := f.store.GetJournalRow(chat, uuid); err != nil {
		call.EntryErr = err
	} else {
		call.EntryState = row.State
		call.EntryAttemptCount = row.AttemptCount
	}

	// fireHook models reaching the mutation boundary: the real callback
	// commits the marker durably, and a journal read right after it sees
	// the true marker before any scripted write.
	fireHook := func() error {
		if req.BeforePersist == nil {
			return nil
		}
		herr := req.BeforePersist(ctx)
		f.mu.Lock()
		f.hookCalls = append(f.hookCalls, uuid)
		f.mu.Unlock()
		if herr == nil {
			if row, rerr := f.store.GetJournalRow(chat, uuid); rerr == nil {
				call.MarkerTrueOnHook = markerTrue(row)
			}
		}
		return herr
	}

	var err error
	switch sc.outcome {
	case fakeSuccess:
		err = fireHook()
	case fakeKindError:
		err = &grapherr.Error{Kind: sc.kind, Op: "add-episode", Detail: fmt.Sprintf("scripted %s failure", kindName(sc.kind))}
	case fakeRelayHookError:
		hookErr := fireHook()
		if hookErr != nil {
			err = hookErr
		}
	case fakeCommitThenError:
		if hookErr := fireHook(); hookErr != nil {
			err = hookErr
		} else {
			err = &grapherr.Error{Kind: sc.kind, Op: "add-episode", Detail: fmt.Sprintf("scripted %s failure after the boundary", kindName(sc.kind))}
		}
	case fakeBlockThenSuccess, fakeBlockThenCancelled:
		// Blocking happens before the boundary: a cancellation observed
		// here means the call was cut down during pre-write work, so the
		// marker stays false.
		select {
		case <-sc.release:
			err = fireHook()
		case <-ctx.Done():
			err = grapherr.NewCancelledError("add-episode", ctx.Err())
		}
	}
	call.CtxErrAtExit = fmt.Sprintf("%v", ctx.Err())
	if sc.duringCall != nil {
		if derr := sc.duringCall(chat, uuid); derr != nil && err == nil {
			err = derr
		}
	}
	call.Err = err

	f.mu.Lock()
	f.calls = append(f.calls, call)
	f.mu.Unlock()
	if err != nil {
		return nil, err
	}
	if sc.result != nil {
		return sc.result, nil
	}
	return &graphmemory.AddEpisodeResult{}, nil
}

func (f *fakeEngine) Search(context.Context, search.SearchInput) (search.Results, error) {
	return search.Results{}, nil
}

func (f *fakeEngine) RetrieveEpisodes(context.Context, graphmemory.EpisodeFilter) ([]models.EpisodicNode, error) {
	return nil, nil
}

func (f *fakeEngine) DeleteEntityEdge(context.Context, *string, string) (graphmemory.DeleteEntityEdgeResult, error) {
	return graphmemory.DeleteEntityEdgeResult{}, nil
}

// The node-delete seam is not scripted in this fake: no journal, scheduler, or
// gate test dispatches it. A test that needs scripted behavior adds it where it
// uses the seam.
func (f *fakeEngine) DeleteEntityNode(context.Context, string, string) (graphmemory.DeleteEntityNodeResult, error) {
	return graphmemory.DeleteEntityNodeResult{}, nil
}

func (f *fakeEngine) GetNodesByUUIDs(context.Context, string, []string) ([]models.EntityNode, error) {
	return nil, nil
}

// The scoped-operation seams below are not scripted in this fake: no
// journal, scheduler, or gate test exercises them. They return inert
// results so the widened port compiles; a test needing scripted behavior
// adds it where it uses it.
func (f *fakeEngine) GetEpisodeEntities(context.Context, string, []string) (graphmemory.EpisodeContents, error) {
	return graphmemory.EpisodeContents{}, nil
}

// The SummaryRefresh field has no valid zero value, so the stub spells
// out the complete state instead of leaking the empty-string one.
func (f *fakeEngine) DeleteEpisode(context.Context, *string, string) (graphmemory.ScopedEpisodeRemovalResult, error) {
	return graphmemory.ScopedEpisodeRemovalResult{SummaryRefresh: graphmemory.SummaryRefreshComplete}, nil
}

func (f *fakeEngine) AddTriplet(context.Context, graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error) {
	return graphmemory.ScopedTripletResult{}, nil
}

func (f *fakeEngine) callCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.calls)
}

func (f *fakeEngine) callUUIDs() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]string, 0, len(f.calls))
	for _, c := range f.calls {
		out = append(out, c.UUID)
	}
	return out
}

func (f *fakeEngine) snapshotCalls() []fakeEngineCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]fakeEngineCall, len(f.calls))
	copy(out, f.calls)
	return out
}

func (f *fakeEngine) peakConcurrency(chatID int64) int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.peak[chatID]
}

func (f *fakeEngine) entryCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.entries
}

// failingStore wraps a JournalStore to fail UpdateJournalRow from the
// n-th update of a given UUID (1-based) and/or every DeleteJournalRow.
type failingStore struct {
	JournalStore
	failUpdateFrom map[string]int // uuid -> 1-based update number to fail from
	failDeletes    bool
	mu             sync.Mutex
	updates        map[string]int
}

func newFailingStore(inner JournalStore) *failingStore {
	return &failingStore{
		JournalStore:   inner,
		failUpdateFrom: make(map[string]int),
		updates:        make(map[string]int),
	}
}

func (f *failingStore) UpdateJournalRow(chatID int64, uuid string, mutate func(*bboltstor.JournalRow) error) error {
	f.mu.Lock()
	f.updates[uuid]++
	n := f.updates[uuid]
	from, armed := f.failUpdateFrom[uuid]
	f.mu.Unlock()
	if armed && n >= from {
		return fmt.Errorf("scripted update failure %d for uuid %q", n, uuid)
	}
	return f.JournalStore.UpdateJournalRow(chatID, uuid, mutate)
}

func (f *failingStore) DeleteJournalRow(chatID int64, uuid string) error {
	if f.failDeletes {
		return fmt.Errorf("scripted delete failure for uuid %q", uuid)
	}
	return f.JournalStore.DeleteJournalRow(chatID, uuid)
}

// putPendingRow stores one valid pending row with an explicit false
// marker under the chosen durable sequence.
func putPendingRow(t testing.TB, store JournalStore, chatID int64, uuid string, sequence uint64, mut func(*bboltstor.JournalRow)) {
	t.Helper()
	row := bboltstor.JournalRow{
		Version:           bboltstor.JournalEntryVersion,
		UUID:              uuid,
		Group:             fmt.Sprintf("%d", chatID),
		Sequence:          sequence,
		Name:              fmtEpisodeName(uuid),
		Content:           fmtEpisodeContent(uuid),
		SourceDescription: "",
		ReferenceTime:     time.Date(2026, 3, 4, 5, 6, 7, 0, time.UTC),
		Actor:             bboltstor.JournalActor{Kind: "character", ID: fmt.Sprintf("%d", chatID)},
		State:             bboltstor.JournalStatePending,
		MutationStarted:   new(false),
		AttemptCount:      0,
		NextAttemptAt:     time.Time{},
		CreatedAt:         time.Date(2026, 3, 4, 5, 6, 7, 0, time.UTC),
		UpdatedAt:         time.Date(2026, 3, 4, 5, 6, 7, 0, time.UTC),
	}
	if mut != nil {
		mut(&row)
	}
	if err := store.InitJournalBucket(chatID); err != nil {
		t.Fatalf("initializing the journal bucket for chat %d failed: %v", chatID, err)
	}
	if err := store.PutJournalRow(chatID, row); err != nil {
		t.Fatalf("putting pending row %q failed: %v", uuid, err)
	}
}

// fmtEpisodeName and fmtEpisodeContent mirror the seed formulas used by
// putPendingRow so envelope assertions can name the expected values.
func fmtEpisodeName(uuid string) string    { return fmt.Sprintf("episode %s", uuid) }
func fmtEpisodeContent(uuid string) string { return fmt.Sprintf("content of %s", uuid) }
