package graphtools

import (
	"context"
	"errors"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/memory"
)

// closeableLifecycle mirrors the service close contract the tools rely
// on: admissions close, a drain grace, operation-context cancellation at
// grace expiry, then an unbounded wait for admitted callers to leave.
type closeableLifecycle struct {
	mu     sync.Mutex
	closed bool
	active sync.WaitGroup
	opCtx  context.Context
	cancel context.CancelFunc
	begins int
	ends   int
}

func newCloseableLifecycle(t *testing.T) *closeableLifecycle {
	t.Helper()
	ctx, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)
	return &closeableLifecycle{opCtx: ctx, cancel: cancel}
}

func (l *closeableLifecycle) BeginCall() error {
	l.mu.Lock()
	defer l.mu.Unlock()
	if l.closed {
		return errors.New("memory service is shutting down")
	}
	l.active.Add(1)
	l.begins++
	return nil
}

func (l *closeableLifecycle) EndCall() {
	l.mu.Lock()
	l.ends++
	l.mu.Unlock()
	l.active.Done()
}

func (l *closeableLifecycle) OpContext() context.Context { return l.opCtx }

// Close mirrors the grace-expiry path: refuse admissions, let the grace
// elapse, cancel the operation context, then wait for admitted callers.
func (l *closeableLifecycle) Close(grace time.Duration) {
	l.mu.Lock()
	l.closed = true
	l.mu.Unlock()
	time.Sleep(grace)
	l.cancel()
	l.active.Wait()
}

// blockingSeam records the context its owner received and signals entry;
// the read then blocks until that context is canceled.
type blockingSeam struct {
	entered chan struct{}
	seamCtx context.Context
}

func (b *blockingSeam) record(ctx context.Context) {
	b.seamCtx = ctx
	close(b.entered)
}

type blockingNodeSearcher struct{ blockingSeam }

func (f *blockingNodeSearcher) SearchNodes(ctx context.Context, _, _ string) (string, error) {
	f.record(ctx)
	<-ctx.Done()
	return "", ctx.Err()
}

type blockingFactSearcher struct{ blockingSeam }

func (f *blockingFactSearcher) SearchMemoryFacts(ctx context.Context, _, _ string, _ *memory.FactSearchTemporal) (string, error) {
	f.record(ctx)
	<-ctx.Done()
	return "", ctx.Err()
}

type blockingEpisodeLister struct{ blockingSeam }

func (f *blockingEpisodeLister) ListEpisodes(ctx context.Context, _ string, _ *int, _ *memory.EpisodeWindow) (string, error) {
	f.record(ctx)
	<-ctx.Done()
	return "", ctx.Err()
}

// callReadTool runs the tool on its own goroutine and reports Call's
// exit through a buffered channel.
func callReadTool(tool Tool, ctx context.Context, input string) <-chan error {
	done := make(chan error, 1)
	go func() {
		_, err := tool.Call(ctx, input)
		done <- err
	}()
	return done
}

// readToolCase builds one read tool over a blocking seam; it returns the
// seam (entry signal plus recorded context) and the Call-done channel.
type readToolCase struct {
	name string
	run  func(t *testing.T, life ToolLifecycle, callerCtx context.Context) (*blockingSeam, <-chan error)
}

func readToolCases() []readToolCase {
	newSeam := func() blockingSeam { return blockingSeam{entered: make(chan struct{})} }
	return []readToolCase{
		{name: "search_nodes", run: func(t *testing.T, life ToolLifecycle, callerCtx context.Context) (*blockingSeam, <-chan error) {
			t.Helper()
			seam := &blockingNodeSearcher{blockingSeam: newSeam()}
			tool := NewSearchNodesTool(life, seam, testLimits())
			return &seam.blockingSeam, callReadTool(tool, callerCtx, `{"query":"q"}`)
		}},
		{name: "search_memory_facts", run: func(t *testing.T, life ToolLifecycle, callerCtx context.Context) (*blockingSeam, <-chan error) {
			t.Helper()
			seam := &blockingFactSearcher{blockingSeam: newSeam()}
			tool := NewSearchMemoryFactsTool(life, seam, testLimits())
			return &seam.blockingSeam, callReadTool(tool, callerCtx, `{"query":"q"}`)
		}},
		{name: "get_episodes", run: func(t *testing.T, life ToolLifecycle, callerCtx context.Context) (*blockingSeam, <-chan error) {
			t.Helper()
			seam := &blockingEpisodeLister{blockingSeam: newSeam()}
			tool := NewGetEpisodesTool(life, seam, testLimits())
			return &seam.blockingSeam, callReadTool(tool, callerCtx, `{}`)
		}},
	}
}

// waitFor receives from ch inside the test's bounded patience, failing
// with reason when the channel never delivers.
func waitFor[T any](t *testing.T, ch <-chan T, reason string) T {
	t.Helper()
	select {
	case v := <-ch:
		return v
	case <-time.After(5 * time.Second):
		t.Fatal(reason)
	}
	var zero T
	return zero
}

func TestReadSeamContextCancelsAtGraceExpiry(t *testing.T) {
	const grace = 50 * time.Millisecond
	for _, tt := range readToolCases() {
		t.Run(tt.name, func(t *testing.T) {
			life := newCloseableLifecycle(t)
			// t.Context() carries no deadline, so the caller context
			// alone cannot end the blocked read.
			seam, done := tt.run(t, life, mainScopeCtx(t, 42))
			waitFor(t, seam.entered, "the seam was never entered")

			closed := make(chan struct{})
			go func() { life.Close(grace); close(closed) }()

			// The core assertion: close returns only after active.Wait,
			// which requires EndCall, which requires the read to exit,
			// which requires the seam context to cancel at grace expiry.
			waitFor(t, closed, "close did not complete: grace expiry never canceled the seam context")

			// Close returning does not mean Call returned: EndCall runs
			// in a defer inside Call, so bound the goroutine's tail
			// before reading shared counters.
			err := waitFor(t, done, "the tool call did not return after grace expiry canceled the seam context")
			require.Error(t, err)
			assert.Error(t, life.opCtx.Err(), "grace expiry must have canceled the operation context")
			assert.Error(t, seam.seamCtx.Err(), "the seam must observe the derived context's cancellation")
			assert.Equal(t, 1, life.begins)
			assert.Equal(t, 1, life.ends)
		})
	}
}

func TestReadSeamContextCancelsWithCallerAbandon(t *testing.T) {
	for _, tt := range readToolCases() {
		t.Run(tt.name, func(t *testing.T) {
			life := newCloseableLifecycle(t)
			callerCtx, abandonCaller := context.WithCancel(mainScopeCtx(t, 7))
			seam, done := tt.run(t, life, callerCtx)
			waitFor(t, seam.entered, "the seam was never entered")

			abandonCaller()

			err := waitFor(t, done, "the tool call did not return after the caller abandoned it")
			require.Error(t, err)
			assert.Error(t, seam.seamCtx.Err(), "the seam must observe the caller cancellation")
			assert.NoError(t, life.opCtx.Err(), "the operation context must survive caller abandonment")
			assert.Equal(t, 1, life.begins)
			assert.Equal(t, 1, life.ends)
		})
	}
}

// refusingLifecycle fails admission and counts OpContext reads, so a
// derived context created before admission would be observable.
type refusingLifecycle struct {
	opCtxReads int
}

func (l *refusingLifecycle) BeginCall() error {
	return errors.New("memory service is shutting down")
}

func (l *refusingLifecycle) EndCall() {}

func (l *refusingLifecycle) OpContext() context.Context {
	l.opCtxReads++
	return context.Background()
}

func TestRefusedReadDerivesNoSeamContext(t *testing.T) {
	limits := testLimits()
	nodeSeam := &fakeNodeSearcher{}
	factSeam := &fakeFactSearcher{}
	episodeSeam := &fakeEpisodeLister{}
	tests := []struct {
		name    string
		build   func(life ToolLifecycle) Tool
		input   string
		seamHit func() int
	}{
		{name: "search_nodes", build: func(life ToolLifecycle) Tool { return NewSearchNodesTool(life, nodeSeam, limits) }, input: `{"query":"q"}`, seamHit: func() int { return nodeSeam.calls }},
		{name: "search_memory_facts", build: func(life ToolLifecycle) Tool { return NewSearchMemoryFactsTool(life, factSeam, limits) }, input: `{"query":"q"}`, seamHit: func() int { return factSeam.calls }},
		{name: "get_episodes", build: func(life ToolLifecycle) Tool { return NewGetEpisodesTool(life, episodeSeam, limits) }, input: `{}`, seamHit: func() int { return episodeSeam.calls }},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			life := &refusingLifecycle{}
			_, err := tt.build(life).Call(mainScopeCtx(t, 1), tt.input)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "the memory service refused the call")
			assert.Zero(t, tt.seamHit(), "a refused call must not reach the seam")
			assert.Zero(t, life.opCtxReads, "derivation must happen only after admission succeeds")
		})
	}
}
