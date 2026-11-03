package tgrouter

import (
	"context"
	"errors"
	"path/filepath"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/require"
)

// fakeRegisteredTool is a minimal LangChainTool registered under an
// arbitrary name; registration and removal are the assertions, the Call
// path never runs.
type fakeRegisteredTool struct {
	name string
}

func (f fakeRegisteredTool) Name() string        { return f.name }
func (f fakeRegisteredTool) Description() string { return "fake tool for lifecycle tests" }
func (f fakeRegisteredTool) Call(context.Context, string) (string, error) {
	return "", errors.New("fake tool is never called")
}
func (f fakeRegisteredTool) GetOpenAISchema() llms.Tool              { return llms.Tool{} }
func (f fakeRegisteredTool) ValidateParameters(map[string]any) error { return nil }
func (f fakeRegisteredTool) HasRequestScopedState() bool             { return false }

// recordingRepo records the repository close for the shutdown-order
// assertions. Every other repository method stays the embedded interface's
// nil passthrough; the shutdown mirror never calls anything but Close.
type recordingRepo struct {
	models.Repository
	log *eventLog
}

func (r *recordingRepo) Close() {
	r.log.add("repo-close")
}

// snapshottingHandle closes like recordingHandle and additionally captures
// the executor's tool names at close time, proving whether a withdrawal
// already happened by the moment the handle closed.
type snapshottingHandle struct {
	log      *eventLog
	executor *tools.ToolExecutor
	closed   []string
}

func (h *snapshottingHandle) Start(context.Context) error { return nil }

func (h *snapshottingHandle) Close() error {
	h.log.add("handle-close")
	h.closed = h.executor.ListTools()
	return nil
}

// drainHandle simulates the service Close draining in-flight tool callers:
// Close announces itself, blocks until the simulated caller releases the
// drain gate, and only then records its completion.
type drainHandle struct {
	log          *eventLog
	closeStarted chan struct{}
	drainGate    chan struct{}
}

func (h *drainHandle) Start(context.Context) error { return nil }

func (h *drainHandle) Close() error {
	close(h.closeStarted)
	<-h.drainGate
	h.log.add("handle-close")
	return nil
}

// newLifecycleExecutor builds a real executor over a throwaway bbolt
// repository, mirroring the message handler's construction. The config
// singleton gets a minimal value for the construction window (executor
// initialization reads it before registering its tools) and is restored
// afterwards. Real registration and removal are the assertions; no tool
// Call path runs, so nothing executes against the repository.
func newLifecycleExecutor(t *testing.T) *tools.ToolExecutor {
	t.Helper()
	origCfg := config.GetConfig()
	t.Cleanup(func() { config.SetConfig(origCfg) })
	config.SetConfig(&config.Config{})

	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "data.db"), "contexts")
	require.NoError(t, err)
	t.Cleanup(repo.Close)
	executor, err := tools.NewToolExecutor(repo)
	require.NoError(t, err)
	return executor
}

// runShutdownMirror reproduces Run's defer registration order around the
// graph-memory wiring site: the repository-open defer first, the
// graph-memory close defer later. LIFO ordering then closes the service
// before the repository — the production shutdown-order mechanism, driven
// directly without running the whole of Run.
func runShutdownMirror(o *routerOptions) {
	defer o.DB.Close()
	defer o.closeGraphMemory()
}

func TestWireGraphMemoryRegisterFailureUnregistersOnlyGraphTools(t *testing.T) {
	executor := newLifecycleExecutor(t)

	const unrelated = "unrelated_fake_tool"
	require.NoError(t, executor.RegisterTool(fakeRegisteredTool{name: unrelated}))
	t.Cleanup(func() { _ = executor.RemoveTool(unrelated) })

	// Partial registration: two of the five graph names landed before the
	// failure; the registration helper registers eagerly and does not roll
	// back on its own.
	require.NoError(t, executor.RegisterTool(fakeRegisteredTool{name: graphtools.ToolNameAddMemory}))
	require.NoError(t, executor.RegisterTool(fakeRegisteredTool{name: graphtools.ToolNameSearchNodes}))

	log := &eventLog{}
	handle := &snapshottingHandle{log: log, executor: executor}
	registerErr := errors.New("registration failed midway")
	deps := graphMemoryDeps{
		enabled:      func() bool { return true },
		buildService: func(context.Context, *bboltstor.Repository) (graphMemoryHandle, error) { return handle, nil },
		start:        func(context.Context, graphMemoryHandle) error { return nil },
		register: func(*tools.ToolExecutor, graphMemoryHandle) error {
			log.add("register")
			return registerErr
		},
	}

	h, err := wireGraphMemoryWith(t.Context(), executor, nil, deps)

	require.Error(t, err)
	require.Nil(t, h)
	require.ErrorIs(t, err, registerErr)
	// The handle closed exactly once, and the close-time name snapshot no
	// longer contains the graph names: the withdrawal precedes the close.
	require.Equal(t, 1, log.count())
	require.NotContains(t, handle.closed, graphtools.ToolNameAddMemory)
	require.NotContains(t, handle.closed, graphtools.ToolNameSearchNodes)
	// Exactly the five graph names were withdrawal candidates: every graph
	// name is gone from the executor, while the unrelated tool registered
	// before the failure remains listed and resolvable.
	names := executor.ListTools()
	for _, name := range graphtools.ToolNames() {
		require.NotContains(t, names, name)
	}
	require.Contains(t, names, unrelated)
	_, getErr := executor.GetTool(unrelated)
	require.NoError(t, getErr)
	require.Equal(t, []string{"register", "handle-close"}, log.snapshot())
}

func TestUnregisterGraphToolsToleratesAbsentNames(t *testing.T) {
	executor := newLifecycleExecutor(t)

	const unrelated = "unrelated_fake_tool"
	require.NoError(t, executor.RegisterTool(fakeRegisteredTool{name: unrelated}))
	t.Cleanup(func() { _ = executor.RemoveTool(unrelated) })

	// All five graph names are absent: the not-found sentinel is the
	// expected never-registered case, and nothing unrelated moves.
	unregisterGraphTools(executor)

	names := executor.ListTools()
	for _, name := range graphtools.ToolNames() {
		require.NotContains(t, names, name)
	}
	require.Contains(t, names, unrelated)
}

func TestCloseGraphMemoryNilSafeAndIdempotent(t *testing.T) {
	// Zero-value options (disabled feature, failed startup): the shutdown
	// defer is a no-op, never a panic.
	o := &routerOptions{}
	o.closeGraphMemory()
	require.Nil(t, o.graphMemory)

	log := &eventLog{}
	o = &routerOptions{graphMemory: &recordingHandle{log: log}}
	o.closeGraphMemory()
	o.closeGraphMemory()

	require.Nil(t, o.graphMemory)
	require.Equal(t, 1, log.count())
}

func TestShutdownOrderServiceCloseBeforeRepositoryClose(t *testing.T) {
	log := &eventLog{}
	o := &routerOptions{
		graphMemory: &recordingHandle{log: log},
		DB:          &recordingRepo{log: log},
	}

	runShutdownMirror(o)

	// Exactly the two owned closes, in reverse registration order: the
	// service (with its owned engine) strictly before the repository. No
	// borrowed resource ever appears in the log.
	require.Equal(t, []string{"handle-close", "repo-close"}, log.snapshot())
}

func TestShutdownOrderDrainsInFlightCallerBeforeClose(t *testing.T) {
	log := &eventLog{}
	h := &drainHandle{
		log:          log,
		closeStarted: make(chan struct{}),
		drainGate:    make(chan struct{}),
	}
	o := &routerOptions{graphMemory: h, DB: &recordingRepo{log: log}}

	// The simulated in-flight tool caller finishes only once the service
	// close announces itself, and the close waits for the caller before it
	// completes: the recorded order proves the drain happens inside Close,
	// before it returns and before the repository closes.
	go func() {
		<-h.closeStarted
		log.add("caller-done")
		close(h.drainGate)
	}()

	runShutdownMirror(o)

	require.Equal(t, []string{"caller-done", "handle-close", "repo-close"}, log.snapshot())
}

func TestShutdownOrderNoopAfterFailedStartup(t *testing.T) {
	log := &eventLog{}
	executor := newLifecycleExecutor(t)
	registerErr := errors.New("registration failed midway")
	fake := &recordingDeps{
		enabled:     true,
		registerErr: registerErr,
		log:         log,
		handle:      &recordingHandle{log: log},
	}

	h, err := wireGraphMemoryWith(t.Context(), executor, nil, fake.deps())
	require.Error(t, err)
	require.Nil(t, h)

	// Run assigns the wiring's nil return, so the shutdown pair is a no-op
	// for the feature: the inline cleanup already closed the handle, and
	// the repository close proceeds unaffected by the failure.
	o := &routerOptions{DB: &recordingRepo{log: log}}
	before := len(log.snapshot())
	runShutdownMirror(o)

	require.Equal(t, []string{"repo-close"}, log.snapshot()[before:])
}
