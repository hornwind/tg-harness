package dreaming_test

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	graphmodels "github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// gateEngine is the LLM-free engine seam for the serialization test. Its
// AddEpisode and DeleteEntityEdge bracket the whole call — the mutation
// boundary hook and a real-speed hold that widens the interleaving window —
// with a per-chat in-section counter, so the test can prove the chat gate
// never lets two mutations for one chat overlap. The remaining seams answer
// zero values; no test dispatches them.
type gateEngine struct {
	hold time.Duration

	mu      sync.Mutex
	inside  map[int64]int
	peak    map[int64]int
	events  []string
	adds    int
	deletes int
}

func newGateEngine(hold time.Duration) *gateEngine {
	return &gateEngine{hold: hold, inside: map[int64]int{}, peak: map[int64]int{}}
}

// groupChat derives the canonical chat from the engine's group pointer.
func groupChat(group *string) int64 {
	if group == nil {
		return 0
	}
	chat, err := strconv.ParseInt(*group, 10, 64)
	if err != nil {
		return 0
	}
	return chat
}

// enter records one mutation entering the engine and returns its exit.
func (e *gateEngine) enter(chat int64, op string) func() {
	e.mu.Lock()
	e.inside[chat]++
	e.peak[chat] = max(e.peak[chat], e.inside[chat])
	e.events = append(e.events, fmt.Sprintf("%d %s enter", chat, op))
	if op == "add" {
		e.adds++
	} else {
		e.deletes++
	}
	e.mu.Unlock()
	return func() {
		e.mu.Lock()
		e.inside[chat]--
		e.events = append(e.events, fmt.Sprintf("%d %s exit", chat, op))
		e.mu.Unlock()
	}
}

func (e *gateEngine) AddEpisode(ctx context.Context, req graphmemory.AddEpisodeRequest) (*graphmemory.AddEpisodeResult, error) {
	exit := e.enter(groupChat(req.GroupID), "add")
	defer exit()
	// Fire the real mutation-boundary hook: it commits the journal marker, so
	// the scheduler completes the row instead of retrying it.
	if req.BeforePersist != nil {
		if err := req.BeforePersist(ctx); err != nil {
			return nil, err
		}
	}
	time.Sleep(e.hold)
	return &graphmemory.AddEpisodeResult{}, nil
}

func (e *gateEngine) DeleteEntityEdge(_ context.Context, groupID *string, _ string) (graphmemory.DeleteEntityEdgeResult, error) {
	exit := e.enter(groupChat(groupID), "delete")
	defer exit()
	time.Sleep(e.hold)
	return graphmemory.DeleteEntityEdgeResult{Deleted: 1}, nil
}

func (e *gateEngine) Search(context.Context, search.SearchInput) (search.Results, error) {
	return search.Results{}, nil
}

func (e *gateEngine) RetrieveEpisodes(context.Context, graphmemory.EpisodeFilter) ([]graphmodels.EpisodicNode, error) {
	return nil, nil
}

func (e *gateEngine) DeleteEntityNode(context.Context, string, string) (graphmemory.DeleteEntityNodeResult, error) {
	return graphmemory.DeleteEntityNodeResult{}, nil
}

func (e *gateEngine) GetNodesByUUIDs(context.Context, string, []string) ([]graphmodels.EntityNode, error) {
	return nil, nil
}

func (e *gateEngine) GetEpisodeEntities(context.Context, string, []string) (graphmemory.EpisodeContents, error) {
	return graphmemory.EpisodeContents{}, nil
}

func (e *gateEngine) DeleteEpisode(context.Context, *string, string) (graphmemory.ScopedEpisodeRemovalResult, error) {
	return graphmemory.ScopedEpisodeRemovalResult{}, nil
}

func (e *gateEngine) AddTriplet(context.Context, graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error) {
	return graphmemory.ScopedTripletResult{}, nil
}

func (e *gateEngine) peakOf(chat int64) int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.peak[chat]
}

func (e *gateEngine) counts() (adds, deletes int) {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.adds, e.deletes
}

// alternating reports whether one chat's enter/exit events strictly alternate,
// the explicit no-torn-interleaving shape.
func (e *gateEngine) alternating(chat int64) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	prefix := fmt.Sprintf("%d ", chat)
	wantEnter := true
	for _, event := range e.events {
		if !strings.HasPrefix(event, prefix) {
			continue
		}
		isEnter := strings.HasSuffix(event, " enter")
		if isEnter != wantEnter {
			return false
		}
		wantEnter = !wantEnter
	}
	return true
}

// TestGateSerializedConcurrentAddDeleteNoTornInterleaving drives concurrent
// add_memory admissions and delete_entity_edge calls on one chat through a
// real memory service over a fake engine, and proves the per-chat mutation
// gate serializes them: the engine never sees two mutations for the chat at
// once, and the enter/exit events strictly alternate.
//
// The A7 residual — a pre-existing pending or live add re-creating an edge a
// delete just removed — is accepted and NOT claimed tested here. There is no
// live-ingestion harness, so this test pins gate serialization only, not the
// re-creation race; the next run re-evaluates whatever the residual leaves.
func TestGateSerializedConcurrentAddDeleteNoTornInterleaving(t *testing.T) {
	installTestConfig(t)
	repo := openChatRepo(t)
	eng := newGateEngine(10 * time.Millisecond)
	cfg := memory.SchedulerConfig{
		WorkerConcurrency: 3,
		RetryBase:         40 * time.Millisecond,
		RetryCap:          200 * time.Millisecond,
		MaxAttempts:       5,
		JobTimeout:        2 * time.Second,
	}
	limits := bboltstor.JournalAdmissionLimits{PerChatLimit: 50, GlobalLimit: 500, MaxEntryBytes: 1 << 20}
	svc, err := memory.NewService(eng, repo, limits, cfg, memory.ServiceOptions{
		Repo:       repo,
		DrainGrace: 2 * time.Second,
		Target: memory.TargetIdentity{
			Provider: "falkordb",
			Endpoint: "127.0.0.1:6379",
			Database: "graph-keys",
			Routing:  "falkordb-graph-keys.v1",
		},
	})
	require.NoError(t, err)
	require.NoError(t, svc.Start(t.Context()))
	t.Cleanup(func() { _ = svc.Close() })

	const chat = runChatID
	const addCount, deleteCount = 8, 8
	group := strconv.FormatInt(chat, 10)

	var wg sync.WaitGroup
	for i := range addCount {
		wg.Go(func() {
			res := svc.Submit(t.Context(), memory.SubmitRequest{
				ChatID:  chat,
				UUID:    uuid.NewString(),
				Name:    "a fact",
				Content: fmt.Sprintf("fact number %d", i),
				Actor:   bboltstor.JournalActor{Kind: "character", ID: group},
			})
			assert.Equal(t, memory.SubmitAccepted, res.Outcome, "an unblocked chat admits every add")
		})
	}
	for range deleteCount {
		wg.Go(func() {
			_, delErr := svc.DeleteEntityEdge(t.Context(), chat, uuid.NewString())
			assert.NoError(t, delErr, "an unblocked chat admits every delete")
		})
	}
	wg.Wait()

	// Every admitted add dispatches to the engine exactly once.
	require.Eventually(t, func() bool { adds, _ := eng.counts(); return adds >= addCount },
		waitCeiling, pollInterval, "every admitted add must reach the engine")

	adds, deletes := eng.counts()
	assert.Equal(t, addCount, adds)
	assert.Equal(t, deleteCount, deletes)
	assert.Equal(t, 1, eng.peakOf(chat),
		"the chat gate serializes concurrent add and delete: no two mutations overlap (A7 re-creation residual accepted, not claimed tested)")
	assert.True(t, eng.alternating(chat), "the chat's engine enter/exit events strictly alternate: no torn interleaving")
}
