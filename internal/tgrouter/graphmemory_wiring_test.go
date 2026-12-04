package tgrouter

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/require"
	bolt "go.etcd.io/bbolt"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

// eventLog is the mutex-guarded ordered event recorder shared by the fake
// handle and the fake deps; ordering and counts are the assertions.
type eventLog struct {
	mu     sync.Mutex
	events []string
}

func (l *eventLog) add(event string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.events = append(l.events, event)
}

func (l *eventLog) snapshot() []string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return slices.Clone(l.events)
}

// count reports how many handle-close events were recorded; every
// assertion in these suites counts exactly that one event.
func (l *eventLog) count() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	n := 0
	for _, e := range l.events {
		if e == "handle-close" {
			n++
		}
	}
	return n
}

// recordingHandle implements graphMemoryHandle, recording Start and Close
// into the shared log. Close count and ordering are the failure-bracket
// assertions; the wiring's only possible close is the handle close, so the
// log can never show a borrowed-resource close.
type recordingHandle struct {
	log *eventLog
}

func (h *recordingHandle) Start(_ context.Context) error {
	h.log.add("handle-start")
	return nil
}

func (h *recordingHandle) Close() error {
	h.log.add("handle-close")
	return nil
}

// recordingDeps wires graphMemoryDeps steps that append their label to the
// shared log before simulating success or the configured error.
type recordingDeps struct {
	enabled     bool
	buildErr    error
	startErr    error
	registerErr error
	log         *eventLog
	handle      *recordingHandle
}

func (d *recordingDeps) deps() graphMemoryDeps {
	return graphMemoryDeps{
		enabled: func() bool { return d.enabled },
		buildService: func(_ context.Context, _ *bboltstor.Repository) (graphMemoryHandle, error) {
			d.log.add("build")
			if d.buildErr != nil {
				return nil, d.buildErr
			}
			return d.handle, nil
		},
		start: func(_ context.Context, _ graphMemoryHandle) error {
			d.log.add("start")
			return d.startErr
		},
		register: func(_ *tools.ToolExecutor, _ graphMemoryHandle) error {
			d.log.add("register")
			return d.registerErr
		},
	}
}

func TestWireGraphMemoryDisabledZeroFootprint(t *testing.T) {
	log := &eventLog{}
	fake := &recordingDeps{enabled: false, log: log, handle: &recordingHandle{log: log}}

	h, err := wireGraphMemoryWith(t.Context(), new(tools.ToolExecutor), nil, fake.deps())

	require.NoError(t, err)
	require.Nil(t, h)
	// Zero recorded steps transitively proves no GraphMemory construction,
	// no embedder registry initialization (it lives inside the production
	// buildService closure, never invoked), no service, no journal scan,
	// and no tool registration.
	require.Empty(t, log.snapshot())
}

func TestWireGraphMemoryDisabledPreservesExistingJournal(t *testing.T) {
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "data.db"), "contexts")
	require.NoError(t, err)
	t.Cleanup(func() { _ = repo.DB.Close() })

	const chatID = int64(123456789)
	seed := map[string][]byte{
		"uuid-1": []byte(`{"version":1,"state":"pending"}`),
		"uuid-2": []byte(`{"version":1,"state":"needs-reconciliation"}`),
	}
	err = repo.DB.Update(func(tx *bolt.Tx) error {
		chat, err := tx.CreateBucketIfNotExists([]byte(fmt.Sprintf("%d", chatID)))
		if err != nil {
			return err
		}
		journal, err := chat.CreateBucketIfNotExists([]byte(bboltstor.JournalBucketName))
		if err != nil {
			return err
		}
		for key, value := range seed {
			if err := journal.Put([]byte(key), value); err != nil {
				return err
			}
		}
		return nil
	})
	require.NoError(t, err)

	beforeNames, beforeValues := snapshotDB(t, repo.DB)

	log := &eventLog{}
	fake := &recordingDeps{enabled: false, log: log, handle: &recordingHandle{log: log}}
	h, err := wireGraphMemoryWith(t.Context(), new(tools.ToolExecutor), repo, fake.deps())

	require.NoError(t, err)
	require.Nil(t, h)

	afterNames, afterValues := snapshotDB(t, repo.DB)
	require.Equal(t, beforeNames, afterNames)
	require.Equal(t, beforeValues, afterValues)
}

// snapshotDB captures every bucket path and raw value in the database so a
// before/after comparison proves byte-identical preservation.
func snapshotDB(t *testing.T, db *bolt.DB) ([]string, map[string][]byte) {
	t.Helper()
	names := []string{}
	values := make(map[string][]byte)
	err := db.View(func(tx *bolt.Tx) error {
		return tx.ForEach(func(name []byte, b *bolt.Bucket) error {
			return walkBucket(string(name), b, &names, values)
		})
	})
	require.NoError(t, err)
	slices.Sort(names)
	return names, values
}

func walkBucket(path string, b *bolt.Bucket, names *[]string, values map[string][]byte) error {
	*names = append(*names, path)
	return b.ForEach(func(k, v []byte) error {
		key := fmt.Sprintf("%s/%s", path, k)
		if v == nil {
			return walkBucket(key, b.Bucket(k), names, values)
		}
		values[key] = slices.Clone(v)
		return nil
	})
}

func TestWireGraphMemoryEnabledOrderingBeforeReturn(t *testing.T) {
	log := &eventLog{}
	handle := &recordingHandle{log: log}
	fake := &recordingDeps{enabled: true, log: log, handle: handle}

	h, err := wireGraphMemoryWith(t.Context(), new(tools.ToolExecutor), nil, fake.deps())

	require.NoError(t, err)
	require.Equal(t, handle, h)
	// The label lands only after wireGraphMemoryWith returned, so register
	// preceding it proves registration completed before return, with build
	// and start already observed in order.
	log.add("handle-returned")
	require.Equal(t, []string{"build", "start", "register", "handle-returned"}, log.snapshot())
}

// scriptedGraphSeams satisfies every graphtools.Deps seam with no-op
// methods: registration only checks the seams are non-nil, no method ever
// runs, so no engine, service, or LLM is involved.
type scriptedGraphSeams struct{}

func (scriptedGraphSeams) Submit(context.Context, memory.SubmitRequest) memory.SubmitResult {
	return memory.SubmitResult{}
}
func (scriptedGraphSeams) BeginCall() error { return nil }
func (scriptedGraphSeams) EndCall()         {}
func (scriptedGraphSeams) OpContext() context.Context {
	return context.Background()
}
func (scriptedGraphSeams) SearchNodes(context.Context, string, string) (string, error) {
	return "", nil
}
func (scriptedGraphSeams) SearchMemoryFacts(context.Context, string, string, *memory.FactSearchTemporal) (string, error) {
	return "", nil
}
func (scriptedGraphSeams) ListEpisodes(context.Context, string, *int, *memory.EpisodeWindow) (string, error) {
	return "", nil
}
func (scriptedGraphSeams) DeleteEntityEdge(context.Context, int64, string) (int, error) {
	return 0, nil
}
func (scriptedGraphSeams) DeleteEntityNode(context.Context, int64, string) (int, error) {
	return 0, nil
}
func (scriptedGraphSeams) GetEpisodeEntities(context.Context, int64, []string) (graphmemory.EpisodeContents, error) {
	return graphmemory.EpisodeContents{}, nil
}
func (scriptedGraphSeams) DeleteEpisode(context.Context, int64, string) (graphmemory.ScopedEpisodeRemovalResult, error) {
	return graphmemory.ScopedEpisodeRemovalResult{}, nil
}
func (scriptedGraphSeams) AddTriplet(context.Context, int64, memory.TripletRequest) (graphmemory.ScopedTripletResult, error) {
	return graphmemory.ScopedTripletResult{}, nil
}

// TestWireGraphMemoryRegisterStepRegistersAllGraphTools pins the register
// step's contract on the live executor: the real registration helper is
// asked for exactly the canonical graph names in order, every one is
// resolvable in the executor before wireGraphMemoryWith returns, and the
// step ordering still holds.
func TestWireGraphMemoryRegisterStepRegistersAllGraphTools(t *testing.T) {
	log := &eventLog{}
	handle := &recordingHandle{log: log}
	executor := newLifecycleExecutor(t)
	seams := scriptedGraphSeams{}
	for _, name := range graphtools.ToolNames() {
		t.Cleanup(func() { _ = executor.RemoveTool(name) })
	}

	var registered []string
	deps := graphMemoryDeps{
		enabled: func() bool { return true },
		buildService: func(context.Context, *bboltstor.Repository) (graphMemoryHandle, error) {
			log.add("build")
			return handle, nil
		},
		start: func(context.Context, graphMemoryHandle) error {
			log.add("start")
			return nil
		},
		register: func(exec *tools.ToolExecutor, _ graphMemoryHandle) error {
			log.add("register")
			return graphtools.RegisterTools(
				func(tool graphtools.Tool) error {
					registered = append(registered, tool.Name())
					return exec.RegisterTool(tool)
				},
				graphtools.Deps{
					Submitter:           seams,
					Lifecycle:           seams,
					NodeSearcher:        seams,
					FactSearcher:        seams,
					EpisodeLister:       seams,
					EdgeDeleter:         seams,
					NodeDeleter:         seams,
					EpisodeEntityReader: seams,
					EpisodeDeleter:      seams,
					TripletAdder:        seams,
					ResultCaps:          graphtools.ResultCaps{NodeCap: 10, FactsCap: 20, ResultBudgetBytes: 16 * 1024},
					Limits: config.GraphMemoryToolLimitsConfig{
						MaxRawArgsBytes:           16 * 1024,
						MaxNameBytes:              512,
						MaxTextBytes:              16 * 1024,
						MaxSourceDescriptionBytes: 512,
						MaxQueryBytes:             512,
					},
					EpisodeLimits: graphtools.EpisodeLimits{Default: 10, Max: 50},
				},
			)
		},
	}

	h, err := wireGraphMemoryWith(t.Context(), executor, nil, deps)

	require.NoError(t, err)
	require.Equal(t, handle, h)
	require.Equal(t, graphtools.ToolNames(), registered)
	log.add("handle-returned")
	require.Equal(t, []string{"build", "start", "register", "handle-returned"}, log.snapshot())
	names := executor.ListTools()
	for _, name := range graphtools.ToolNames() {
		require.Contains(t, names, name)
	}
}

func TestWireGraphMemoryNilExecutorRejected(t *testing.T) {
	log := &eventLog{}
	fake := &recordingDeps{enabled: true, log: log, handle: &recordingHandle{log: log}}

	h, err := wireGraphMemoryWith(t.Context(), nil, nil, fake.deps())

	require.Error(t, err)
	require.Nil(t, h)
	require.Contains(t, err.Error(), "tool executor")
	require.Contains(t, err.Error(), "graph_memory.enabled")
	require.Empty(t, log.snapshot())
}

func TestWireGraphMemoryDuplicateOwnerRejected(t *testing.T) {
	log := &eventLog{}
	duplicate := errors.New("memory service construction failed: the bbolt repository already has a live memory service owner")
	fake := &recordingDeps{enabled: true, buildErr: duplicate, log: log, handle: &recordingHandle{log: log}}

	h, err := wireGraphMemoryWith(t.Context(), new(tools.ToolExecutor), nil, fake.deps())

	require.Error(t, err)
	require.Nil(t, h)
	// Value identity: the wiring returns the service-layer rejection
	// unchanged, not a re-wrapped copy.
	require.ErrorIs(t, err, duplicate)
	require.Equal(t, duplicate, err)
	// The rejection surfaced inside buildService; no start, no register,
	// and no Close (nothing was built).
	require.Equal(t, []string{"build"}, log.snapshot())
}

func TestWireGraphMemoryStartFailureClosesService(t *testing.T) {
	log := &eventLog{}
	startErr := errors.New("journal scan failed")
	fake := &recordingDeps{enabled: true, startErr: startErr, log: log, handle: &recordingHandle{log: log}}

	h, err := wireGraphMemoryWith(t.Context(), new(tools.ToolExecutor), nil, fake.deps())

	require.Error(t, err)
	require.Nil(t, h)
	require.ErrorIs(t, err, startErr)
	require.Contains(t, err.Error(), "start")
	require.Equal(t, 1, log.count())
	require.NotContains(t, log.snapshot(), "register")
}

func TestWireGraphMemoryRegisterFailureClosesService(t *testing.T) {
	log := &eventLog{}
	registerErr := errors.New("graphtools deps are incomplete")
	fake := &recordingDeps{enabled: true, registerErr: registerErr, log: log, handle: &recordingHandle{log: log}}

	// The register-failure branch withdraws the graph names through the
	// executor's registry, so this test needs a real registry-backed
	// executor, not the zero value.
	h, err := wireGraphMemoryWith(t.Context(), newLifecycleExecutor(t), nil, fake.deps())

	require.Error(t, err)
	require.Nil(t, h)
	require.ErrorIs(t, err, registerErr)
	require.Contains(t, err.Error(), "register")
	require.Equal(t, 1, log.count())
}

// captureWiringLogs swaps the logging singleton's zap core for an
// observer; the original core is restored on cleanup so later tests in the
// package keep their logs.
func captureWiringLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, obs := observer.New(zapcore.DebugLevel)
	g := logging.GetLogger()
	orig := g.SugaredLogger
	g.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() { g.SugaredLogger = orig })
	return obs
}

func TestGraphMemoryStartupDecisionDegradesNotAborts(t *testing.T) {
	logs := captureWiringLogs(t)
	wiringErr := errors.New("failed to start graph memory service: journal scan failed")

	abortErr := graphMemoryStartupDecision(wiringErr)

	// Continue: the decision hands Run nil, so startup proceeds without
	// graph memory instead of aborting.
	require.Nil(t, abortErr)
	entries := logs.FilterMessage("Graph memory startup failed - continuing without graph memory tools").All()
	require.Len(t, entries, 1)
	require.Equal(t, zapcore.ErrorLevel, entries[0].Level)
	require.Equal(t, wiringErr.Error(), entries[0].ContextMap()["error"])
	require.Equal(t, "graphmemory", entries[0].ContextMap()["component"])
	require.Equal(t, "startup", entries[0].ContextMap()["stage"])

	// A successful wiring stays silent and keeps the continue decision.
	require.NoError(t, graphMemoryStartupDecision(nil))
	require.Len(t, logs.FilterMessage("Graph memory startup failed - continuing without graph memory tools").All(), 1)
}
