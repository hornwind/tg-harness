package graphtools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	grapherr "github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
)

// graphSweepEngine scripts the engine seams behind the real memory service
// for the full-stack sweeps. It counts every port call so the sweeps can
// prove the one-attempt contract, and it keeps a tiny episode/fact store so
// a script can commit its remote write and still return the typed
// unknown-outcome failure. Scripts are set before the call launches and
// never mutated while one is in flight. No LLM, no network, no dialed
// server.
type graphSweepEngine struct {
	mu         sync.Mutex
	episodes   map[string]string // episode UUID -> body
	facts      map[string]string // fact UUID -> text
	removeCnt  int
	tripletCnt int
	readCnt    int
	lookupCnt  int

	removeFn  func(ctx context.Context, uuid string) (graphmemory.ScopedEpisodeRemovalResult, error)
	tripletFn func(ctx context.Context, in graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error)
	readFn    func(ctx context.Context, groupID string, uuids []string) (graphmemory.EpisodeContents, error)
	lookupFn  func(ctx context.Context, groupID string, uuids []string) ([]models.EntityNode, error)
}

func newGraphSweepEngine() *graphSweepEngine {
	e := &graphSweepEngine{episodes: make(map[string]string), facts: make(map[string]string)}
	e.removeFn = func(context.Context, string) (graphmemory.ScopedEpisodeRemovalResult, error) {
		return graphmemory.ScopedEpisodeRemovalResult{EpisodeDeleted: 1, SummaryRefresh: graphmemory.SummaryRefreshComplete}, nil
	}
	e.tripletFn = func(context.Context, graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error) {
		return sweepTripletCompleted(), nil
	}
	e.readFn = func(_ context.Context, groupID string, uuids []string) (graphmemory.EpisodeContents, error) {
		nodes := make([]models.EntityNode, 0, len(uuids))
		for _, uuid := range uuids {
			nodes = append(nodes, models.EntityNode{UUID: uuid, GroupID: groupID, Name: "entity", Labels: []string{"Entity"}})
		}
		return graphmemory.EpisodeContents{Nodes: nodes}, nil
	}
	e.lookupFn = func(_ context.Context, groupID string, uuids []string) ([]models.EntityNode, error) {
		nodes := make([]models.EntityNode, 0, len(uuids))
		for _, uuid := range uuids {
			nodes = append(nodes, models.EntityNode{UUID: uuid, GroupID: groupID, Name: "entity", Labels: []string{"Entity"}})
		}
		return nodes, nil
	}
	return e
}

var _ memory.EnginePort = (*graphSweepEngine)(nil)

// sweepTypedFailure builds the engine's post-boundary unknown-outcome error
// exactly as its dispatch boundary does once the first semantic write was
// dispatched.
func sweepTypedFailure(op, target, cause string) error {
	return &graphmemory.PartialOrUnknownError{Op: op, TargetUUID: target, Err: errors.New(cause)}
}

// sweepTripletCompleted is the default confirmed completion: a retained
// edge between the two endpoints over stored nodes.
func sweepTripletCompleted() graphmemory.ScopedTripletResult {
	return graphmemory.ScopedTripletResult{
		Outcome:        graphmemory.OutcomeCompleted,
		EdgeUUID:       "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee",
		SourceNodeUUID: "123e4567-e89b-12d3-a456-426614174000",
		TargetNodeUUID: "987e6543-21c0-b19a-9c21-654321098765",
		NodesSaved:     2,
		EdgesSaved:     1,
		Nodes: []models.EntityNode{
			{UUID: "123e4567-e89b-12d3-a456-426614174000", Name: "Alicia", Labels: []string{"Entity"}},
			{UUID: "987e6543-21c0-b19a-9c21-654321098765", Name: "Bob", Labels: []string{"Entity"}},
		},
		Edges: []models.EntityEdge{{
			UUID: "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee", Name: "KNOWS", Fact: "Alicia knows Bob.",
			SourceNodeUUID: "123e4567-e89b-12d3-a456-426614174000",
			TargetNodeUUID: "987e6543-21c0-b19a-9c21-654321098765",
		}},
	}
}

func (e *graphSweepEngine) removeCalls() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.removeCnt
}

func (e *graphSweepEngine) tripletCalls() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.tripletCnt
}

func (e *graphSweepEngine) lookupCalls() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.lookupCnt
}

func (e *graphSweepEngine) seedEpisode(uuid, body string) {
	e.mu.Lock()
	e.episodes[uuid] = body
	e.mu.Unlock()
}

func (e *graphSweepEngine) hasEpisode(uuid string) bool { //nolint:unparam // every fault leg probes the one seeded episode UUID
	e.mu.Lock()
	defer e.mu.Unlock()
	_, ok := e.episodes[uuid]
	return ok
}

// commitEpisodeDeletion records the remote destructive statement landing;
// the caller still reports the unknown outcome.
func (e *graphSweepEngine) commitEpisodeDeletion(uuid string) {
	e.mu.Lock()
	delete(e.episodes, uuid)
	e.mu.Unlock()
}

// commitFact records the remote fact write landing; the caller still
// reports the unknown outcome.
func (e *graphSweepEngine) commitFact(uuid, text string) {
	e.mu.Lock()
	e.facts[uuid] = text
	e.mu.Unlock()
}

func (e *graphSweepEngine) factRecorded(uuid string) bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	_, ok := e.facts[uuid]
	return ok
}

// The port seams the sweeps never dispatch stay inert; the port contract
// only requires the methods to exist.
func (e *graphSweepEngine) AddEpisode(context.Context, graphmemory.AddEpisodeRequest) (*graphmemory.AddEpisodeResult, error) {
	return &graphmemory.AddEpisodeResult{}, nil
}

func (e *graphSweepEngine) Search(context.Context, search.SearchInput) (search.Results, error) {
	return search.Results{}, nil
}

func (e *graphSweepEngine) RetrieveEpisodes(context.Context, graphmemory.EpisodeFilter) ([]models.EpisodicNode, error) {
	return nil, nil
}

func (e *graphSweepEngine) DeleteEntityEdge(context.Context, *string, string) (graphmemory.DeleteEntityEdgeResult, error) {
	return graphmemory.DeleteEntityEdgeResult{}, nil
}

func (e *graphSweepEngine) GetNodesByUUIDs(ctx context.Context, groupID string, uuids []string) ([]models.EntityNode, error) {
	e.mu.Lock()
	e.lookupCnt++
	fn := e.lookupFn
	e.mu.Unlock()
	return fn(ctx, groupID, uuids)
}

func (e *graphSweepEngine) GetEpisodeEntities(ctx context.Context, groupID string, uuids []string) (graphmemory.EpisodeContents, error) {
	e.mu.Lock()
	e.readCnt++
	fn := e.readFn
	e.mu.Unlock()
	return fn(ctx, groupID, uuids)
}

func (e *graphSweepEngine) DeleteEpisode(ctx context.Context, _ *string, uuid string) (graphmemory.ScopedEpisodeRemovalResult, error) {
	e.mu.Lock()
	e.removeCnt++
	fn := e.removeFn
	e.mu.Unlock()
	return fn(ctx, uuid)
}

func (e *graphSweepEngine) AddTriplet(ctx context.Context, in graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error) {
	e.mu.Lock()
	e.tripletCnt++
	fn := e.tripletFn
	e.mu.Unlock()
	return fn(ctx, in)
}

// The sweeps never dispatch a node delete; the port contract only requires the
// method to exist, so it stays inert like the other unscripted seams.
func (e *graphSweepEngine) DeleteEntityNode(context.Context, string, string) (graphmemory.DeleteEntityNodeResult, error) {
	return graphmemory.DeleteEntityNodeResult{}, nil
}

// sweepStack wires the full production shape the router assembles: a real
// memory.Service over the scripted engine port and a temp bbolt
// repository, with the three new tools registered through RegisterTools
// using the same Deps binding the router passes.
type sweepStack struct {
	eng  *graphSweepEngine
	svc  *memory.Service
	read Tool
	del  Tool
	add  Tool
}

func newSweepStack(t *testing.T, tune func(*memory.SchedulerConfig), caps ResultCaps) *sweepStack {
	t.Helper()
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "sweep.db"), "contexts")
	require.NoError(t, err)
	t.Cleanup(func() { _ = repo.DB.Close() })
	eng := newGraphSweepEngine()
	cfg := memory.SchedulerConfig{
		WorkerConcurrency: 1,
		RetryBase:         time.Millisecond,
		RetryCap:          2 * time.Millisecond,
		MaxAttempts:       2,
		JobTimeout:        2 * time.Second,
	}
	if tune != nil {
		tune(&cfg)
	}
	svc, err := memory.NewService(
		eng,
		repo,
		bboltstor.JournalAdmissionLimits{PerChatLimit: 64, GlobalLimit: 1024, MaxEntryBytes: 64 * 1024},
		cfg,
		memory.ServiceOptions{Repo: repo, DrainGrace: 50 * time.Millisecond, Target: testTargetIdentity()},
	)
	require.NoError(t, err)
	require.NoError(t, svc.Start(t.Context()))
	t.Cleanup(func() { _ = svc.Close() })

	st := &sweepStack{eng: eng, svc: svc}
	require.NoError(t, RegisterTools(func(tool Tool) error {
		switch tool.Name() {
		case ToolNameGetEpisodeEntities:
			st.read = tool
		case ToolNameDeleteEpisode:
			st.del = tool
		case ToolNameAddTriplet:
			st.add = tool
		}
		return nil
	}, Deps{
		Submitter:           svc,
		Lifecycle:           svc,
		NodeSearcher:        &fakeNodeSearcher{},
		FactSearcher:        &fakeFactSearcher{},
		EpisodeLister:       &fakeEpisodeLister{},
		EdgeDeleter:         &fakeEdgeDeleter{},
		NodeDeleter:         svc,
		EpisodeEntityReader: svc,
		EpisodeDeleter:      svc,
		TripletAdder:        svc,
		ResultCaps:          caps,
		Limits:              testLimits(),
		EpisodeLimits:       EpisodeLimits{Default: 10, Max: 50},
	}))
	require.NotNil(t, st.read)
	require.NotNil(t, st.del)
	require.NotNil(t, st.add)
	return st
}

// noCountWording is the count vocabulary an unknown-outcome error must
// never carry, shared by both mutation tools.
var noCountWording = []string{`"deleted":`, "nodes_saved", "edges_saved", "facts_deleted", "affected"}

// TestSweepMutationFailureBoundaryEndToEnd drives the mutation failure
// boundary through the whole tool-to-service-to-engine stack over one
// scripted engine. Every fault location after the first semantic dispatch
// surfaces the unknown-outcome wording with no success envelope and exactly
// one engine attempt; every predispatch fault surfaces an operation-specific
// refusal with no counts. No automatic retry or rollback is ever observed.
func TestSweepMutationFailureBoundaryEndToEnd(t *testing.T) {
	const chat = int64(42)
	ctx := mainScopeCtx(t, chat)

	t.Run("delete_episode", func(t *testing.T) {
		st := newSweepStack(t, func(c *memory.SchedulerConfig) { c.JobTimeout = 120 * time.Millisecond }, testResultCaps())
		st.eng.seedEpisode(canonicalUUID, "sweep episode body")

		legs := []struct {
			name     string
			sentinel bool
			wantIn   []string
			call     func(context.Context) (string, error)
			verify   func(t *testing.T)
		}{
			{
				name:     "fault before the first dispatch",
				sentinel: false,
				wantIn:   []string{"delete_episode refused or failed before any graph change was dispatched", "scripted predispatch failure"},
				call: func(context.Context) (string, error) {
					st.eng.removeFn = func(context.Context, string) (graphmemory.ScopedEpisodeRemovalResult, error) {
						return graphmemory.ScopedEpisodeRemovalResult{}, grapherr.NewValidationError("delete-episode", "scripted predispatch failure")
					}
					return st.del.Call(ctx, episodeInput(canonicalUUID))
				},
				verify: func(t *testing.T) {
					assert.True(t, st.eng.hasEpisode(canonicalUUID), "a predispatch fault leaves the stored episode untouched")
				},
			},
			{
				name:     "fault after the first entity save batch",
				sentinel: true,
				call: func(context.Context) (string, error) {
					st.eng.removeFn = func(_ context.Context, uuid string) (graphmemory.ScopedEpisodeRemovalResult, error) {
						return graphmemory.ScopedEpisodeRemovalResult{}, sweepTypedFailure("delete-episode", uuid, "the entity save batch failed after the first node write")
					}
					return st.del.Call(ctx, episodeInput(canonicalUUID))
				},
				verify: func(t *testing.T) {
					assert.True(t, st.eng.hasEpisode(canonicalUUID))
				},
			},
			{
				name:     "fault between the edge save and the support update",
				sentinel: true,
				call: func(context.Context) (string, error) {
					st.eng.removeFn = func(_ context.Context, uuid string) (graphmemory.ScopedEpisodeRemovalResult, error) {
						return graphmemory.ScopedEpisodeRemovalResult{}, sweepTypedFailure("delete-episode", uuid, "the fact-edge save landed but the support update failed")
					}
					return st.del.Call(ctx, episodeInput(canonicalUUID))
				},
				verify: func(t *testing.T) {
					assert.True(t, st.eng.hasEpisode(canonicalUUID))
				},
			},
			{
				name:     "fault between the support statements",
				sentinel: true,
				call: func(context.Context) (string, error) {
					st.eng.removeFn = func(_ context.Context, uuid string) (graphmemory.ScopedEpisodeRemovalResult, error) {
						return graphmemory.ScopedEpisodeRemovalResult{}, sweepTypedFailure("delete-episode", uuid, "the first support statement committed, the second failed")
					}
					return st.del.Call(ctx, episodeInput(canonicalUUID))
				},
				verify: func(t *testing.T) {
					assert.True(t, st.eng.hasEpisode(canonicalUUID))
				},
			},
			{
				name:     "fault before the episode statement",
				sentinel: true,
				call: func(context.Context) (string, error) {
					st.eng.removeFn = func(_ context.Context, uuid string) (graphmemory.ScopedEpisodeRemovalResult, error) {
						return graphmemory.ScopedEpisodeRemovalResult{}, sweepTypedFailure("delete-episode", uuid, "all support cleanup landed, the episode statement failed")
					}
					return st.del.Call(ctx, episodeInput(canonicalUUID))
				},
				verify: func(t *testing.T) {
					assert.True(t, st.eng.hasEpisode(canonicalUUID))
				},
			},
			{
				name:     "remote commit then transport error",
				sentinel: true,
				call: func(context.Context) (string, error) {
					st.eng.removeFn = func(_ context.Context, uuid string) (graphmemory.ScopedEpisodeRemovalResult, error) {
						st.eng.commitEpisodeDeletion(uuid)
						return graphmemory.ScopedEpisodeRemovalResult{}, sweepTypedFailure("delete-episode", uuid, "transport connection reset after the destructive statement committed")
					}
					return st.del.Call(ctx, episodeInput(canonicalUUID))
				},
				verify: func(t *testing.T) {
					assert.False(t, st.eng.hasEpisode(canonicalUUID), "the remote write landed and was never rolled back")
				},
			},
			{
				name:     "operation deadline expires mid-dispatch",
				sentinel: true,
				call: func(context.Context) (string, error) {
					st.eng.removeFn = func(ctx context.Context, uuid string) (graphmemory.ScopedEpisodeRemovalResult, error) {
						<-ctx.Done()
						return graphmemory.ScopedEpisodeRemovalResult{}, sweepTypedFailure("delete-episode", uuid, ctx.Err().Error())
					}
					return st.del.Call(ctx, episodeInput(canonicalUUID))
				},
				verify: func(t *testing.T) {
					assert.True(t, st.eng.hasEpisode(canonicalUUID))
				},
			},
			{
				name:     "caller cancellation mid-dispatch",
				sentinel: true,
				call: func(context.Context) (string, error) {
					callCtx, cancel := context.WithCancel(ctx)
					defer cancel()
					entered := make(chan struct{})
					st.eng.removeFn = func(ctx context.Context, uuid string) (graphmemory.ScopedEpisodeRemovalResult, error) {
						close(entered)
						<-ctx.Done()
						return graphmemory.ScopedEpisodeRemovalResult{}, sweepTypedFailure("delete-episode", uuid, ctx.Err().Error())
					}
					go func() {
						<-entered
						cancel()
					}()
					return st.del.Call(callCtx, episodeInput(canonicalUUID))
				},
				verify: func(t *testing.T) {
					assert.True(t, st.eng.hasEpisode(canonicalUUID))
				},
			},
		}
		for _, leg := range legs {
			t.Run(leg.name, func(t *testing.T) {
				st.eng.seedEpisode(canonicalUUID, "sweep episode body")
				before := st.eng.removeCalls()

				out, err := leg.call(ctx)
				require.Error(t, err)
				assert.Empty(t, out, "no success envelope on any fault leg")
				assert.Contains(t, err.Error(), "delete_episode")
				for _, want := range leg.wantIn {
					assert.Contains(t, err.Error(), want)
				}
				if leg.sentinel {
					// The tool boundary surfaces the sentinel through its
					// wording: the call composes its own unknown-outcome
					// error carrying the cause span, so the sentinel's
					// message rides the text rather than the error chain.
					assert.Contains(t, err.Error(), memory.ErrDeleteEpisodeUnknownOutcome.Error())
					assert.Contains(t, err.Error(), "unknown outcome")
					assert.Contains(t, err.Error(), "Do not retry automatically")
					for _, banned := range noCountWording {
						assert.NotContains(t, err.Error(), banned, "no count may ride an unknown outcome")
					}
				} else {
					assert.NotContains(t, err.Error(), memory.ErrDeleteEpisodeUnknownOutcome.Error(), "a predispatch fault is definite, never unknown")
				}
				assert.Equal(t, before+1, st.eng.removeCalls(), "exactly one engine attempt, never retried")
				leg.verify(t)
			})
		}
	})

	t.Run("add_triplet", func(t *testing.T) {
		st := newSweepStack(t, func(c *memory.SchedulerConfig) { c.JobTimeout = 120 * time.Millisecond }, testResultCaps())
		uuidInput := fmt.Sprintf(
			`{"source_node_name":"Alice","edge_name":"KNOWS","fact":"Alice knows Bob.","target_node_name":"Bob","source_node_uuid":%q,"target_node_uuid":%q}`,
			canonicalUUID, canonicalUUID)

		legs := []struct {
			name        string
			sentinel    bool
			wantIn      []string
			wantAttempt int // expected delta on the triplet seam
			call        func(context.Context) (string, error)
			verify      func(t *testing.T)
		}{
			{
				name:        "preflight entity lookup fails",
				sentinel:    false,
				wantAttempt: 0,
				wantIn:      []string{"add_triplet was refused before any graph write was attempted", "the entity lookup for the supplied node UUIDs failed", "retry in a moment"},
				call: func(callCtx context.Context) (string, error) {
					st.eng.lookupFn = func(context.Context, string, []string) ([]models.EntityNode, error) {
						return nil, grapherr.NewTransportError("node-lookup", errors.New("scripted lookup transport failure"))
					}
					return st.add.Call(callCtx, uuidInput)
				},
				verify: func(t *testing.T) {
					assert.Equal(t, 1, st.eng.lookupCalls(), "the preflight lookup ran exactly once")
				},
			},
			{
				name:        "preflight resolves none of the supplied UUIDs",
				sentinel:    false,
				wantAttempt: 0,
				wantIn:      []string{"add_triplet was refused before any graph write was attempted", "does not identify an entity in this chat's graph memory"},
				call: func(callCtx context.Context) (string, error) {
					st.eng.lookupFn = func(_ context.Context, _ string, _ []string) ([]models.EntityNode, error) {
						return nil, nil
					}
					return st.add.Call(callCtx, uuidInput)
				},
			},
			{
				name:        "fault before the first dispatch",
				sentinel:    false,
				wantAttempt: 1,
				wantIn:      []string{"add_triplet was refused before any graph write was attempted", "scripted predispatch failure"},
				call: func(context.Context) (string, error) {
					st.eng.tripletFn = func(context.Context, graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error) {
						return graphmemory.ScopedTripletResult{}, grapherr.NewValidationError("add-triplet", "scripted predispatch failure")
					}
					return st.add.Call(ctx, validTripletInput())
				},
				verify: func(t *testing.T) {
					assert.False(t, st.eng.factRecorded("eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee"), "nothing was written on a predispatch fault")
				},
			},
			{
				name:        "fault after the first entity save batch",
				sentinel:    true,
				wantAttempt: 1,
				call: func(context.Context) (string, error) {
					st.eng.tripletFn = func(_ context.Context, in graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error) {
						return graphmemory.ScopedTripletResult{}, sweepTypedFailure("add-triplet", in.SourceNodeUUID, "the entity save batch failed after the first node write")
					}
					return st.add.Call(ctx, validTripletInput())
				},
			},
			{
				name:        "fault between the edge save and the support suppression",
				sentinel:    true,
				wantAttempt: 1,
				call: func(context.Context) (string, error) {
					st.eng.tripletFn = func(_ context.Context, in graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error) {
						return graphmemory.ScopedTripletResult{}, sweepTypedFailure("add-triplet", in.SourceNodeUUID, "the fact edge landed but the synthetic-support suppression failed")
					}
					return st.add.Call(ctx, validTripletInput())
				},
			},
			{
				name:        "remote commit then transport error",
				sentinel:    true,
				wantAttempt: 1,
				call: func(context.Context) (string, error) {
					st.eng.tripletFn = func(_ context.Context, in graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error) {
						st.eng.commitFact("eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee", in.Fact)
						return graphmemory.ScopedTripletResult{}, sweepTypedFailure("add-triplet", "", "transport connection reset after the fact edge committed")
					}
					return st.add.Call(ctx, validTripletInput())
				},
				verify: func(t *testing.T) {
					assert.True(t, st.eng.factRecorded("eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee"), "the remote write landed and was never rolled back")
				},
			},
			{
				name:        "operation deadline expires mid-dispatch",
				sentinel:    true,
				wantAttempt: 1,
				call: func(context.Context) (string, error) {
					st.eng.tripletFn = func(ctx context.Context, in graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error) {
						<-ctx.Done()
						return graphmemory.ScopedTripletResult{}, sweepTypedFailure("add-triplet", in.SourceNodeUUID, ctx.Err().Error())
					}
					return st.add.Call(ctx, validTripletInput())
				},
			},
			{
				name:        "caller cancellation mid-dispatch",
				sentinel:    true,
				wantAttempt: 1,
				call: func(context.Context) (string, error) {
					callCtx, cancel := context.WithCancel(ctx)
					defer cancel()
					entered := make(chan struct{})
					st.eng.tripletFn = func(ctx context.Context, in graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error) {
						close(entered)
						<-ctx.Done()
						return graphmemory.ScopedTripletResult{}, sweepTypedFailure("add-triplet", in.SourceNodeUUID, ctx.Err().Error())
					}
					go func() {
						<-entered
						cancel()
					}()
					return st.add.Call(callCtx, validTripletInput())
				},
			},
		}
		for _, leg := range legs {
			t.Run(leg.name, func(t *testing.T) {
				before := st.eng.tripletCalls()

				out, err := leg.call(ctx)
				require.Error(t, err)
				assert.Empty(t, out, "no success envelope on any fault leg")
				assert.Contains(t, err.Error(), "add_triplet")
				for _, want := range leg.wantIn {
					assert.Contains(t, err.Error(), want)
				}
				if leg.sentinel {
					// Wording-level sentinel, mirroring the episode deletion
					// boundary: the composed error carries the cause span,
					// not the chain.
					assert.Contains(t, err.Error(), memory.ErrAddTripletUnknownOutcome.Error())
					assert.Contains(t, err.Error(), "unknown outcome")
					assert.Contains(t, err.Error(), "may be fully or partially stored")
					assert.Contains(t, err.Error(), "search_memory_facts")
					for _, banned := range noCountWording {
						assert.NotContains(t, err.Error(), banned, "no count may ride an unknown outcome")
					}
				} else {
					assert.NotContains(t, err.Error(), memory.ErrAddTripletUnknownOutcome.Error(), "a predispatch fault is definite, never unknown")
				}
				assert.Equal(t, before+leg.wantAttempt, st.eng.tripletCalls(),
					"the engine attempt count must match the boundary: no retries, no dispatch past a preflight refusal")
				if leg.verify != nil {
					leg.verify(t)
				}
			})
		}
	})
}

// wideTripletFloorResult is a confirmed completion whose optional payloads
// are far larger than the codec floor: many wide node and fact records with
// canonical 36-byte UUIDs and worst-spelling counts, so a floor-sized
// budget must clip every optional array.
func wideTripletFloorResult() graphmemory.ScopedTripletResult {
	nodes := make([]models.EntityNode, 0, 12)
	for i := 1; i <= 12; i++ {
		nodes = append(nodes, models.EntityNode{
			UUID:    fmt.Sprintf("123e4567-e89b-12d3-a456-42661417%04d", i),
			Name:    fmt.Sprintf("Node %02d", i),
			Summary: strings.Repeat("s", 80),
			Labels:  []string{"Entity"},
		})
	}
	edges := make([]models.EntityEdge, 0, 25)
	edges = append(edges, models.EntityEdge{
		UUID: "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee", Name: "KNOWS", Fact: "Node 01 relates to Node 12.",
		SourceNodeUUID: "123e4567-e89b-12d3-a456-426614170001",
		TargetNodeUUID: "123e4567-e89b-12d3-a456-426614170012",
	})
	for i := 1; i <= 24; i++ {
		edges = append(edges, models.EntityEdge{
			UUID:           fmt.Sprintf("987e6543-21c0-b19a-9c21-65432109%04d", i),
			Fact:           fmt.Sprintf("changed fact %02d", i),
			SourceNodeUUID: "123e4567-e89b-12d3-a456-426614170001",
			TargetNodeUUID: "123e4567-e89b-12d3-a456-426614170002",
		})
	}
	return graphmemory.ScopedTripletResult{
		Outcome:        graphmemory.OutcomeCompleted,
		EdgeUUID:       "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee",
		SourceNodeUUID: "123e4567-e89b-12d3-a456-426614170001",
		TargetNodeUUID: "123e4567-e89b-12d3-a456-426614170012",
		NodesSaved:     math.MaxInt64,
		EdgesSaved:     math.MaxInt64,
		Nodes:          nodes,
		Edges:          edges,
	}
}

// TestSweepMinimalEnvelopeSurvivalAtFloor proves both mutation completion
// envelopes survive at exactly the computed nine-tool floor budget: every
// mandatory field rides through, the optional arrays encode as empty arrays
// never null, the truncation flag is set, and neither confirmed write is
// reported failed for size.
func TestSweepMinimalEnvelopeSurvivalAtFloor(t *testing.T) {
	floor := envelope.MinBudgetBytes(60)
	st := newSweepStack(t, nil, ResultCaps{NodeCap: 10, FactsCap: 20, ResultBudgetBytes: floor})
	const chat = int64(43)
	ctx := mainScopeCtx(t, chat)

	t.Run("delete_episode keeps its mandatory core", func(t *testing.T) {
		st.eng.removeFn = func(context.Context, string) (graphmemory.ScopedEpisodeRemovalResult, error) {
			return graphmemory.ScopedEpisodeRemovalResult{
				EpisodeDeleted:  1,
				FactsDeleted:    math.MaxInt64,
				FactsUpdated:    math.MaxInt64,
				EntitiesDeleted: math.MaxInt64,
				SummaryRefresh:  graphmemory.SummaryRefreshIncompleteOrUnknown,
			}, nil
		}

		out, err := st.del.Call(ctx, episodeInput(canonicalUUID))
		require.NoError(t, err, "a confirmed write is never reported failed for size")
		assert.LessOrEqual(t, len(out), floor)

		var doc envelope.EpisodeDeletionEnvelope
		require.NoError(t, json.Unmarshal([]byte(out), &doc))
		assert.Equal(t, "completed-with-warning", doc.Outcome)
		assert.Equal(t, canonicalUUID, doc.UUID)
		assert.Equal(t, 1, doc.Deleted)
		assert.Equal(t, math.MaxInt64, doc.Affected.FactsDeleted)
		assert.Equal(t, math.MaxInt64, doc.Affected.FactsUpdated)
		assert.Equal(t, math.MaxInt64, doc.Affected.EntitiesDeleted)
		assert.Equal(t, "incomplete-or-unknown", doc.SummaryRefresh)
		assert.True(t, doc.Truncated)
		assert.NotNil(t, doc.Warnings, "the warnings array must encode as an empty array, never null")
		for _, literal := range []string{`"warnings":[]`, `"truncated":true`} {
			assert.Contains(t, out, literal)
		}
	})

	t.Run("add_triplet keeps its mandatory core", func(t *testing.T) {
		st.eng.tripletFn = func(context.Context, graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error) {
			return wideTripletFloorResult(), nil
		}

		out, err := st.add.Call(ctx, validTripletInput())
		require.NoError(t, err, "a confirmed write is never reported failed for size")
		assert.LessOrEqual(t, len(out), floor)

		var doc envelope.TripletEnvelope
		require.NoError(t, json.Unmarshal([]byte(out), &doc))
		assert.Equal(t, "completed", doc.Outcome)
		assert.Equal(t, "123e4567-e89b-12d3-a456-426614170001", doc.SourceNodeUUID)
		assert.Equal(t, "123e4567-e89b-12d3-a456-426614170012", doc.TargetNodeUUID)
		assert.Equal(t, "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee", doc.EdgeUUID)
		assert.Equal(t, math.MaxInt64, doc.Affected.NodesSaved)
		assert.Equal(t, math.MaxInt64, doc.Affected.EdgesSaved)
		assert.True(t, doc.Truncated)
		assert.NotNil(t, doc.Nodes, "the nodes array must encode as an empty array, never null")
		assert.NotNil(t, doc.Edges, "the edges array must encode as an empty array, never null")
		assert.NotNil(t, doc.Warnings, "the warnings array must encode as an empty array, never null")
		for _, literal := range []string{`"nodes":[]`, `"edges":[]`, `"warnings":[]`, `"truncated":true`} {
			assert.Contains(t, out, literal)
		}
	})
}

// TestSweepObservabilityAcrossNewCalls aggregates the observability
// contract of the three new tools through the full stack: every exit,
// success and failure, increments the shared counter family exactly once
// with the expected label tuple and never double counts, and the captured
// logs carry the chat, UUIDs, operation, outcome, and counts while never
// carrying the seeded fact text or episode body.
func TestSweepObservabilityAcrossNewCalls(t *testing.T) {
	const chat = int64(44)
	chatLabel := fmt.Sprintf("%d", chat)
	ctx := mainScopeCtx(t, chat)
	const factSentinel = "SWEEP-FACT-4d1d9b"
	const bodySentinel = "SWEEP-EP-BODY-9c2e71"

	st := newSweepStack(t, nil, testResultCaps())
	logs := captureGraphToolLogs(t)

	calls := []struct {
		tool       Tool
		result     string
		input      string
		script     func()
		wantErr    bool
		wantErrMsg string
	}{
		{
			tool: st.read, result: "results", input: validEpisodeEntitiesInput(),
			script: func() {
				st.eng.readFn = func(_ context.Context, groupID string, uuids []string) (graphmemory.EpisodeContents, error) {
					nodes := make([]models.EntityNode, 0, len(uuids))
					for _, uuid := range uuids {
						nodes = append(nodes, models.EntityNode{UUID: uuid, GroupID: groupID, Name: "entity", Summary: bodySentinel, Labels: []string{"Entity"}})
					}
					return graphmemory.EpisodeContents{Nodes: nodes}, nil
				}
			},
		},
		{
			tool: st.read, result: "error", input: validEpisodeEntitiesInput(), wantErr: true,
			wantErrMsg: "get_episode_entities failed",
			script: func() {
				st.eng.readFn = func(context.Context, string, []string) (graphmemory.EpisodeContents, error) {
					return graphmemory.EpisodeContents{}, errors.New("scripted lookup failure")
				}
			},
		},
		{
			tool: st.del, result: "deleted", input: episodeInput(canonicalUUID),
			script: func() {
				st.eng.removeFn = func(context.Context, string) (graphmemory.ScopedEpisodeRemovalResult, error) {
					return graphmemory.ScopedEpisodeRemovalResult{EpisodeDeleted: 1, FactsDeleted: 2, FactsUpdated: 3, EntitiesDeleted: 4, SummaryRefresh: graphmemory.SummaryRefreshComplete}, nil
				}
			},
		},
		{
			tool: st.del, result: "error", input: episodeInput(canonicalUUID), wantErr: true,
			wantErrMsg: "unknown outcome",
			script: func() {
				st.eng.removeFn = func(_ context.Context, uuid string) (graphmemory.ScopedEpisodeRemovalResult, error) {
					return graphmemory.ScopedEpisodeRemovalResult{}, sweepTypedFailure("delete-episode", uuid, "scripted post-boundary failure")
				}
			},
		},
		{
			tool: st.add, result: "completed",
			input: fmt.Sprintf(`{"source_node_name":"Alice","edge_name":"KNOWS","fact":%q,"target_node_name":"Bob"}`, factSentinel),
			script: func() {
				st.eng.tripletFn = func(context.Context, graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error) {
					return sweepTripletCompleted(), nil
				}
			},
		},
		{
			tool: st.add, result: "error", input: validTripletInput(), wantErr: true,
			wantErrMsg: "unknown outcome",
			script: func() {
				st.eng.tripletFn = func(_ context.Context, in graphmemory.ScopedTripletInput) (graphmemory.ScopedTripletResult, error) {
					return graphmemory.ScopedTripletResult{}, sweepTypedFailure("add-triplet", in.SourceNodeUUID, "scripted post-boundary failure")
				}
			},
		},
	}

	beforeAll := sumGraphToolCalls(t)
	for _, call := range calls {
		call.script()
		before := tupleValue(chatLabel, call.tool.Name(), call.result)

		out, err := call.tool.Call(ctx, call.input)
		if call.wantErr {
			require.Error(t, err)
			assert.Empty(t, out)
			assert.Contains(t, err.Error(), call.wantErrMsg)
			assert.Contains(t, err.Error(), call.tool.Name(), "the error must name its operation")
		} else {
			require.NoError(t, err)
			assert.NotEmpty(t, out)
		}
		assert.Equal(t, before+1, tupleValue(chatLabel, call.tool.Name(), call.result),
			"%s must gain exactly one increment on its %s exit", call.tool.Name(), call.result)
	}
	assert.Equal(t, beforeAll+float64(len(calls)), sumGraphToolCalls(t),
		"exactly one increment per invocation across the graph tool family")

	// The mutation success entries carry the shape contract: chat, target,
	// outcome vocabulary, and counts.
	deleteEntries := logs.FilterMessage("episode deletion outcome").All()
	require.Len(t, deleteEntries, 2, "one success entry and one uncertain entry")
	fields := deleteEntries[0].ContextMap()
	assert.Equal(t, chat, fields["chat_id"])
	assert.Equal(t, canonicalUUID, fields["uuid"])
	assert.Equal(t, "completed", fields["outcome"])
	for _, count := range []string{"facts_deleted", "facts_updated", "entities_deleted"} {
		assert.Contains(t, fields, count, "the completed cleanup carries its counts")
	}
	assert.Equal(t, "partial-or-unknown", deleteEntries[1].ContextMap()["outcome"])

	tripletEntries := logs.FilterMessage("add_triplet outcome").All()
	require.Len(t, tripletEntries, 2, "one success entry and one uncertain entry")
	fields = tripletEntries[0].ContextMap()
	assert.Equal(t, chat, fields["chat_id"])
	assert.Equal(t, "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee", fields["edge_uuid"])
	assert.Equal(t, "completed", fields["outcome"])
	for _, field := range []string{"nodes_saved", "edges_saved", "truncated"} {
		assert.Contains(t, fields, field, "the completed write carries its counts and shape")
	}
	assert.Equal(t, "partial-or-unknown", tripletEntries[1].ContextMap()["outcome"])

	// No seeded fact text or episode body ever reaches a log message or a
	// log field, on any captured entry from either layer.
	entries := logs.All()
	require.NotEmpty(t, entries, "the instrumented calls must have logged")
	for _, entry := range entries {
		assert.NotContains(t, entry.Message, factSentinel)
		assert.NotContains(t, entry.Message, bodySentinel)
		for key, value := range entry.ContextMap() {
			assert.NotContains(t, fmt.Sprintf("%v", value), factSentinel, "field %s leaked the fact text", key)
			assert.NotContains(t, fmt.Sprintf("%v", value), bodySentinel, "field %s leaked the episode body", key)
		}
	}
}
