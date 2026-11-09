package graphtools

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
)

// fakeLifecycle records drain-admission pairing.
type fakeLifecycle struct {
	beginErr error
	opCtx    context.Context // nil means context.Background()
	begins   int
	ends     int
}

func (f *fakeLifecycle) BeginCall() error {
	if f.beginErr != nil {
		return f.beginErr
	}
	f.begins++
	return nil
}

func (f *fakeLifecycle) EndCall() { f.ends++ }

func (f *fakeLifecycle) OpContext() context.Context {
	if f.opCtx != nil {
		return f.opCtx
	}
	return context.Background()
}

type fakeNodeSearcher struct {
	group  string
	query  string
	calls  int
	result string
	err    error
}

func (f *fakeNodeSearcher) SearchNodes(_ context.Context, group, query string) (string, error) {
	f.calls++
	f.group, f.query = group, query
	return f.result, f.err
}

type fakeFactSearcher struct {
	group string
	query string
	calls int
}

func (f *fakeFactSearcher) SearchMemoryFacts(_ context.Context, group, query string) (string, error) {
	f.calls++
	f.group, f.query = group, query
	return `{"facts":[]}`, nil
}

type fakeEpisodeLister struct {
	group string
	limit *int
	calls int
}

func (f *fakeEpisodeLister) ListEpisodes(_ context.Context, group string, limit *int) (string, error) {
	f.calls++
	f.group, f.limit = group, limit
	return `{"episodes":[]}`, nil
}

type fakeEdgeDeleter struct {
	chatID   int64
	edgeUUID string
	calls    int
	deleted  int
	err      error
}

func (f *fakeEdgeDeleter) DeleteEntityEdge(_ context.Context, chatID int64, edgeUUID string) (int, error) {
	f.calls++
	f.chatID, f.edgeUUID = chatID, edgeUUID
	return f.deleted, f.err
}

// panicJournalStore stands in for the journal store during registration
// tests: registration constructs tools but never admits anything, so any
// storage call is a test bug.
type panicJournalStore struct{}

func (panicJournalStore) InitJournalBucket(int64) error {
	panic("journal store must not be touched during registration")
}

func (panicJournalStore) GetJournalRow(int64, string) (bboltstor.JournalRow, error) {
	panic("journal store must not be touched during registration")
}

func (panicJournalStore) PutJournalRow(int64, bboltstor.JournalRow) error {
	panic("journal store must not be touched during registration")
}

func (panicJournalStore) UpdateJournalRow(int64, string, func(*bboltstor.JournalRow) error) error {
	panic("journal store must not be touched during registration")
}

func (panicJournalStore) DeleteJournalRow(int64, string) error {
	panic("journal store must not be touched during registration")
}

func (panicJournalStore) ForEachJournalRow(func(int64, string, []byte) error) error {
	panic("journal store must not be touched during registration")
}

func (panicJournalStore) ForEachChatJournalRow(int64, func(string, []byte) error) error {
	panic("journal store must not be touched during registration")
}

func (panicJournalStore) AdmitJournalRow(int64, bboltstor.JournalAdmission, bboltstor.JournalAdmissionLimits, time.Time) (uint64, error) {
	panic("journal store must not be touched during registration")
}

func (panicJournalStore) GetJournalTarget() (bboltstor.JournalTargetRecord, error) {
	panic("journal store must not be touched during registration")
}

func (panicJournalStore) PutJournalTarget(bboltstor.JournalTargetRecord) error {
	panic("journal store must not be touched during registration")
}

// newRealSubmitter builds the concrete submitter Deps requires, over a
// store that fails the test if anything reaches it.
func newRealSubmitter(t *testing.T) *memory.Submitter {
	t.Helper()
	submitter, err := memory.NewSubmitter(
		panicJournalStore{},
		bboltstor.JournalAdmissionLimits{PerChatLimit: 1, GlobalLimit: 1, MaxEntryBytes: 64},
		nil,
	)
	require.NoError(t, err)
	return submitter
}

func testDeps(t *testing.T) Deps {
	t.Helper()
	return Deps{
		Submitter:           newRealSubmitter(t),
		Lifecycle:           &fakeLifecycle{},
		NodeSearcher:        &fakeNodeSearcher{},
		FactSearcher:        &fakeFactSearcher{},
		EpisodeLister:       &fakeEpisodeLister{},
		EdgeDeleter:         &fakeEdgeDeleter{},
		NodeDeleter:         &scriptedNodeDeleter{},
		EpisodeEntityReader: &fakeEpisodeEntityReader{},
		EpisodeDeleter:      &scriptedEpisodeDeleter{},
		TripletAdder:        &fakeTripletAdder{},
		ResultCaps:          ResultCaps{NodeCap: 10, FactsCap: 20, ResultBudgetBytes: 16 * 1024},
		Limits:              testLimits(),
		EpisodeLimits:       EpisodeLimits{Default: 10, Max: 50},
	}
}

func TestRegisterToolsRegistersAllNine(t *testing.T) {
	t.Run("registers the canonical names in order", func(t *testing.T) {
		var registered []string
		err := RegisterTools(func(tool Tool) error {
			registered = append(registered, tool.Name())
			return nil
		}, testDeps(t))
		require.NoError(t, err)
		assert.Equal(t, ToolNames(), registered)
	})

	t.Run("register error aborts and names the tool", func(t *testing.T) {
		err := RegisterTools(func(tool Tool) error {
			return errors.New("the registry is closed")
		}, testDeps(t))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "failed to register graph tool add_memory")
		assert.Contains(t, err.Error(), "the registry is closed")
	})
}

func TestDepsValidation(t *testing.T) {
	tests := []struct {
		name        string
		nilRegister bool
		mutate      func(*Deps)
		wantIn      string
	}{
		{name: "nil register function", nilRegister: true, wantIn: "non-nil register function"},
		{name: "nil submitter", mutate: func(d *Deps) { d.Submitter = nil }, wantIn: "Submitter is nil"},
		{name: "nil lifecycle", mutate: func(d *Deps) { d.Lifecycle = nil }, wantIn: "Lifecycle is nil"},
		{name: "nil node searcher", mutate: func(d *Deps) { d.NodeSearcher = nil }, wantIn: "NodeSearcher is nil"},
		{name: "nil fact searcher", mutate: func(d *Deps) { d.FactSearcher = nil }, wantIn: "FactSearcher is nil"},
		{name: "nil episode lister", mutate: func(d *Deps) { d.EpisodeLister = nil }, wantIn: "EpisodeLister is nil"},
		{name: "nil edge deleter", mutate: func(d *Deps) { d.EdgeDeleter = nil }, wantIn: "EdgeDeleter is nil"},
		{name: "nil node deleter", mutate: func(d *Deps) { d.NodeDeleter = nil }, wantIn: "NodeDeleter is nil"},
		{name: "nil episode entity reader", mutate: func(d *Deps) { d.EpisodeEntityReader = nil }, wantIn: "EpisodeEntityReader is nil"},
		{name: "nil episode deleter", mutate: func(d *Deps) { d.EpisodeDeleter = nil }, wantIn: "EpisodeDeleter is nil"},
		{name: "zero raw args cap", mutate: func(d *Deps) { d.Limits.MaxRawArgsBytes = 0 }, wantIn: "Limits.MaxRawArgsBytes must be positive"},
		{name: "zero name cap", mutate: func(d *Deps) { d.Limits.MaxNameBytes = 0 }, wantIn: "Limits.MaxNameBytes must be positive"},
		{name: "zero text cap", mutate: func(d *Deps) { d.Limits.MaxTextBytes = 0 }, wantIn: "Limits.MaxTextBytes must be positive"},
		{name: "zero source description cap", mutate: func(d *Deps) { d.Limits.MaxSourceDescriptionBytes = 0 }, wantIn: "Limits.MaxSourceDescriptionBytes must be positive"},
		{name: "zero query cap", mutate: func(d *Deps) { d.Limits.MaxQueryBytes = 0 }, wantIn: "Limits.MaxQueryBytes must be positive"},
		{name: "zero episode default", mutate: func(d *Deps) { d.EpisodeLimits.Default = 0 }, wantIn: "EpisodeLimits.Default must be positive"},
		{name: "zero episode max", mutate: func(d *Deps) { d.EpisodeLimits.Max = 0 }, wantIn: "EpisodeLimits.Max must be positive"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			deps := testDeps(t)
			if tt.mutate != nil {
				tt.mutate(&deps)
			}
			var registered []string
			var register RegisterFunc = func(tool Tool) error {
				registered = append(registered, tool.Name())
				return nil
			}
			if tt.nilRegister {
				register = nil
			}
			err := RegisterTools(register, deps)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.wantIn)
			assert.Empty(t, registered, "a rejected construction must register nothing")
		})
	}
}

func TestSearchAndDeleteToolsDelegateTrustedGroup(t *testing.T) {
	limits := testLimits()

	t.Run("search nodes derives the group from trusted state", func(t *testing.T) {
		for _, chatID := range []int64{123456789, -1001234567890} {
			searcher := &fakeNodeSearcher{result: `{"nodes":[]}`}
			life := &fakeLifecycle{}
			tool := NewSearchNodesTool(life, searcher, limits)

			out, err := tool.Call(mainScopeCtx(t, chatID), `{"query":"the smiths"}`)
			require.NoError(t, err)
			assert.Equal(t, `{"nodes":[]}`, out)
			assert.Equal(t, 1, searcher.calls)
			assert.Equal(t, strconv.FormatInt(chatID, 10), searcher.group)
			assert.Equal(t, "the smiths", searcher.query)
			assert.Equal(t, 1, life.begins)
			assert.Equal(t, 1, life.ends)
		}
	})

	t.Run("search memory facts derives the group from trusted state", func(t *testing.T) {
		searcher := &fakeFactSearcher{}
		life := &fakeLifecycle{}
		tool := NewSearchMemoryFactsTool(life, searcher, limits)

		_, err := tool.Call(mainScopeCtx(t, -1001234567890), `{"query":"owes whom"}`)
		require.NoError(t, err)
		assert.Equal(t, "-1001234567890", searcher.group)
		assert.Equal(t, 1, life.begins)
		assert.Equal(t, 1, life.ends)
	})

	t.Run("get episodes passes the raw limit across the seam", func(t *testing.T) {
		lister := &fakeEpisodeLister{}
		tool := NewGetEpisodesTool(&fakeLifecycle{}, lister, limits)

		_, err := tool.Call(mainScopeCtx(t, 3), `{}`)
		require.NoError(t, err)
		assert.Nil(t, lister.limit, "absent limit must cross as nil")

		_, err = tool.Call(mainScopeCtx(t, 3), `{"limit":999}`)
		require.NoError(t, err)
		require.NotNil(t, lister.limit)
		assert.Equal(t, 999, *lister.limit, "present limit must cross unclamped")
	})

	t.Run("delete passes the trusted chat id and canonical uuid", func(t *testing.T) {
		for _, chatID := range []int64{123456789, -1001234567890} {
			deleter := &fakeEdgeDeleter{deleted: 1}
			tool := NewDeleteEntityEdgeTool(deleter, limits)

			out, err := tool.Call(mainScopeCtx(t, chatID), fmt.Sprintf(`{"edge_uuid":%q}`, canonicalUUID))
			require.NoError(t, err)
			assert.JSONEq(t, `{"deleted":1}`, out)
			assert.Equal(t, 1, deleter.calls)
			assert.Equal(t, chatID, deleter.chatID)
			assert.Equal(t, canonicalUUID, deleter.edgeUUID)
		}
	})

	t.Run("node delete passes the trusted chat id and canonical uuid", func(t *testing.T) {
		for _, chatID := range []int64{123456789, -1001234567890} {
			deleter := &scriptedNodeDeleter{steps: []scriptedNodeDeleterStep{{deleted: 1}}}
			tool := NewDeleteEntityNodeTool(deleter, limits)

			out, err := tool.Call(mainScopeCtx(t, chatID), fmt.Sprintf(`{"node_uuid":%q}`, canonicalUUID))
			require.NoError(t, err)
			assert.JSONEq(t, `{"deleted":1}`, out)
			calls := deleter.recordedCalls()
			require.Len(t, calls, 1)
			assert.Equal(t, chatID, calls[0].ChatID)
			assert.Equal(t, canonicalUUID, calls[0].NodeUUID)
		}
	})

	t.Run("seam errors surface as self-contained tool errors", func(t *testing.T) {
		searcher := &fakeNodeSearcher{err: errors.New("the graph backend is unreachable")}
		tool := NewSearchNodesTool(&fakeLifecycle{}, searcher, limits)

		_, err := tool.Call(mainScopeCtx(t, 1), `{"query":"q"}`)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "search_nodes failed")
		assert.Contains(t, err.Error(), "the graph backend is unreachable")
	})

	t.Run("lifecycle refusal blocks the seam and skips end call", func(t *testing.T) {
		searcher := &fakeNodeSearcher{result: "{}"}
		life := &fakeLifecycle{beginErr: errors.New("memory service is shutting down")}
		tool := NewSearchNodesTool(life, searcher, limits)

		_, err := tool.Call(mainScopeCtx(t, 1), `{"query":"q"}`)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "the memory service refused the call")
		assert.Zero(t, searcher.calls)
		assert.Zero(t, life.ends)
	})

	t.Run("non-main scope blocks the seam", func(t *testing.T) {
		searcher := &fakeNodeSearcher{}
		life := &fakeLifecycle{}
		tool := NewSearchNodesTool(life, searcher, limits)

		leafCtx := requeststate.WithToolScope(mainScopeCtx(t, 1), requeststate.ScopeSubagentLeaf)
		_, err := tool.Call(leafCtx, `{"query":"q"}`)
		require.Error(t, err)
		assert.Zero(t, searcher.calls)
		assert.Zero(t, life.begins, "the guard runs before drain admission")
	})

	t.Run("invalid arguments block the seam", func(t *testing.T) {
		deleter := &fakeEdgeDeleter{}
		tool := NewDeleteEntityEdgeTool(deleter, limits)

		_, err := tool.Call(mainScopeCtx(t, 1), `{"edge_uuid":"nope"}`)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "delete_entity_edge failed argument validation")
		assert.Zero(t, deleter.calls)
	})
}
