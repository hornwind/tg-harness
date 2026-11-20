package graphmemory

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// blockMarker routes one episode's generation calls into the blocking
// path of gatedGen, so a mixed-load scenario holds exactly the writers
// that carry it in their content.
const blockMarker = "hold-this-generation"

// gatedGen wraps the scripted LLM: calls whose prompt carries the marker
// report entry and block until the operation context is canceled (Close
// or the caller) or the test releases them; every other call passes
// straight through.
type gatedGen struct {
	inner   llm.LLMClient
	marker  string
	entered chan struct{}
	release chan struct{}
	calls   atomic.Int64
}

func (g *gatedGen) Generate(ctx context.Context, tier llm.Tier, messages []llm.Message, schema *llm.Schema) (string, error) {
	g.calls.Add(1)
	blocked := false
	for _, message := range messages {
		if strings.Contains(message.Text, g.marker) {
			blocked = true
			break
		}
	}
	if blocked {
		g.entered <- struct{}{}
		select {
		case <-ctx.Done():
			return "", grapherr.NewCancelledError("blocked-generation", ctx.Err())
		case <-g.release:
		}
	}
	return g.inner.Generate(ctx, tier, messages, schema)
}

// manualGen blocks unconditionally and ignores its context, so only the
// test's manual release ends the call. It proves Close's drain holds on
// work a caller cancellation cannot stop.
type manualGen struct {
	inner   llm.LLMClient
	entered chan struct{}
	release chan struct{}
	calls   atomic.Int64
}

func (m *manualGen) Generate(_ context.Context, tier llm.Tier, messages []llm.Message, schema *llm.Schema) (string, error) {
	m.calls.Add(1)
	m.entered <- struct{}{}
	<-m.release
	return m.inner.Generate(context.Background(), tier, messages, schema)
}

// blockingEmbedder reports entry on every batch and blocks until the
// operation context is canceled or the test releases it.
type blockingEmbedder struct {
	inner   embedder.Embedder
	entered chan struct{}
	release chan struct{}
	calls   atomic.Int64
}

func (b *blockingEmbedder) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	b.calls.Add(1)
	b.entered <- struct{}{}
	select {
	case <-ctx.Done():
		return nil, grapherr.NewCancelledError("blocked-embedding", ctx.Err())
	case <-b.release:
		return b.inner.EmbedBatch(ctx, texts)
	}
}

// isCancelledKind reports whether the error carries the Canceled kind.
func isCancelledKind(err error) bool {
	gErr, ok := errors.AsType[*grapherr.Error](err)
	return ok && gErr.Kind == grapherr.KindCancelled
}

// Close must interrupt generation blocked mid-provider-call and still
// drain: the operation finishes before Close returns, and no generation
// work runs after it.
func TestCloseInterruptsBlockedGenerationAndDrains(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	gen := &gatedGen{
		inner:   env.llm,
		marker:  blockMarker,
		entered: make(chan struct{}, 1),
		release: make(chan struct{}),
	}
	env.g.gen = gen
	req := env.request()
	req.Content = fmt.Sprintf("%s %s", req.Content, blockMarker)

	outcome := make(chan error, 1)
	go func() {
		_, err := env.g.AddEpisode(env.t.Context(), req)
		outcome <- err
	}()
	<-gen.entered

	if err := env.g.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	// The drain guarantees the operation finished before Close returned.
	select {
	case err := <-outcome:
		if !isCancelledKind(err) || !errors.Is(err, context.Canceled) {
			t.Fatalf("interrupted operation error = %v, want the Canceled kind wrapping the shutdown cancellation", err)
		}
	default:
		t.Fatal("the blocked operation was still running when Close returned")
	}

	// Post-close calls reject before any dependency runs.
	calls := gen.calls.Load()
	_, err := env.g.AddEpisode(env.t.Context(), env.request())
	if !errors.Is(err, grapherr.ErrShutdown) {
		t.Fatalf("post-close AddEpisode = %v, want the shutdown sentinel", err)
	}
	if gen.calls.Load() != calls {
		t.Fatal("generation ran after Close returned")
	}
}

// Close must interrupt embedding blocked mid-provider-call and drain the
// whole operation.
func TestCloseInterruptsBlockedEmbeddingAndDrains(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	emb := &blockingEmbedder{
		inner:   env.emb,
		entered: make(chan struct{}, 1),
		release: make(chan struct{}),
	}
	env.g.emb = emb

	outcome := make(chan error, 1)
	go func() {
		_, err := env.g.AddEpisode(env.t.Context(), env.request())
		outcome <- err
	}()
	<-emb.entered

	if err := env.g.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}

	select {
	case err := <-outcome:
		if !isCancelledKind(err) || !errors.Is(err, context.Canceled) {
			t.Fatalf("interrupted operation error = %v, want the Canceled kind wrapping the shutdown cancellation", err)
		}
	default:
		t.Fatal("the blocked operation was still running when Close returned")
	}

	calls := emb.calls.Load()
	_, err := env.g.AddEpisode(env.t.Context(), env.request())
	if !errors.Is(err, grapherr.ErrShutdown) {
		t.Fatalf("post-close AddEpisode = %v, want the shutdown sentinel", err)
	}
	if emb.calls.Load() != calls {
		t.Fatal("embedding ran after Close returned")
	}
}

// Caller cancellation must not untrack blocking work: Close holds until
// the operation actually finishes, even though the caller abandoned it.
func TestCallerCancellationDoesNotUntrackBlockingWork(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	gen := &manualGen{
		inner:   env.llm,
		entered: make(chan struct{}, 1),
		release: make(chan struct{}),
	}
	env.g.gen = gen

	callerCtx, cancelCaller := context.WithCancel(context.Background())
	defer cancelCaller()
	outcome := make(chan error, 1)
	go func() {
		_, err := env.g.AddEpisode(callerCtx, env.request())
		outcome <- err
	}()
	<-gen.entered
	cancelCaller()

	closed := make(chan error, 1)
	go func() { closed <- env.g.Close() }()
	select {
	case err := <-closed:
		t.Fatalf("Close returned while caller-canceled blocking work was still tracked: %v", err)
	case <-time.After(200 * time.Millisecond):
	}

	close(gen.release)
	select {
	case err := <-closed:
		if err != nil {
			t.Fatalf("Close: %v", err)
		}
	case <-time.After(10 * time.Second):
		t.Fatal("Close did not return after the blocking operation completed")
	}
	select {
	case err := <-outcome:
		if err != nil && !isCancelledKind(err) {
			t.Fatalf("blocking operation error = %v, want completion or the Canceled kind", err)
		}
	default:
		t.Fatal("the blocking operation had not finished when Close returned")
	}
}

// Every public operation rejects after Close with the Canceled kind
// carrying the shutdown sentinel, before any dependency is invoked, and
// Close is idempotent.
func TestCloseRejectsPostCloseCallsBeforeDependencies(t *testing.T) {
	t.Parallel()
	env := newHelpersEnv(t)
	if err := env.g.Close(); err != nil {
		t.Fatalf("Close: %v", err)
	}
	reference := time.Date(2026, 2, 1, 8, 30, 0, 0, time.UTC)
	ctx := env.t.Context()

	post := []struct {
		name string
		call func() error
	}{
		{"add-episode", func() error {
			_, err := env.g.AddEpisode(ctx, env.request())
			return err
		}},
		{"bulk-add-episodes", func() error {
			_, err := env.g.BulkAddEpisodes(ctx, nil, []BulkEpisodeInput{{Name: "after close", ReferenceTime: &reference}})
			return err
		}},
		{"remove-episode", func() error {
			return env.g.RemoveEpisode(ctx, "some-uuid")
		}},
		{"add-triplet", func() error {
			_, err := env.g.AddTriplet(ctx,
				models.EntityNode{Name: "source"},
				models.EntityNode{Name: "target"},
				models.EntityEdge{GroupID: testGroupID, Fact: "after close"}, nil)
			return err
		}},
		{"retrieve-episodes", func() error {
			_, err := env.g.RetrieveEpisodes(ctx, EpisodeFilter{EndTime: &reference})
			return err
		}},
		{"episode-contents", func() error {
			_, err := env.g.GetNodesAndEdgesByEpisode(ctx, "some-uuid")
			return err
		}},
		{"build-communities", func() error {
			_, _, err := env.g.BuildCommunities(ctx, nil)
			return err
		}},
	}
	for _, op := range post {
		err := op.call()
		if !errors.Is(err, grapherr.ErrShutdown) {
			t.Fatalf("post-close %s = %v, want the shutdown sentinel", op.name, err)
		}
		if !isCancelledKind(err) {
			t.Fatalf("post-close %s = %v, want the Canceled kind", op.name, err)
		}
	}

	// Nothing was invoked: no generation, no embedding, no store write.
	if calls := env.llm.callList(); len(calls) != 0 {
		t.Fatalf("post-close calls reached generation: %v", calls)
	}
	if writes := env.store.writeOrder(); len(writes) != 0 {
		t.Fatalf("post-close calls wrote to the store: %v", writes)
	}
	if peak := env.emb.(*fakeEmbedder).peak.Load(); peak != 0 {
		t.Fatalf("post-close calls reached embedding: peak in flight %d", peak)
	}

	// Close is idempotent: the second call returns the first outcome.
	if err := env.g.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}
}

// Mixed load under Close: blocked writers park inside generation, readers
// and free writers run to completion. Close drains everything before it
// returns, later calls reject with the sentinel, and no goroutine
// outlives the completed Close.
func TestCloseDrainsMixedLoadBeforeReturning(t *testing.T) {
	t.Parallel()
	goroutineBaseline := runtime.NumGoroutine()
	env := newHelpersEnv(t)
	helperSeedEpisode(env.store, "drainseed", helperTimeBase)
	gen := &gatedGen{
		inner:   env.llm,
		marker:  blockMarker,
		entered: make(chan struct{}, 4),
		release: make(chan struct{}),
	}
	env.g.gen = gen

	const blockedWriters = 2
	const readers = 2
	total := blockedWriters + readers
	started := make(chan struct{}, total)
	outcomes := make(chan error, total)
	endTime := helperTimeBase

	var wg sync.WaitGroup
	next := 0
	for range blockedWriters {
		i := next
		next++
		wg.Go(func() {
			started <- struct{}{}
			group := fmt.Sprintf("%sdrain%d", testGroupID, i)
			req := env.request()
			req.GroupID = &group
			req.Content = fmt.Sprintf("%s %s", req.Content, blockMarker)
			_, err := env.g.AddEpisode(env.t.Context(), req)
			outcomes <- err
		})
	}
	for range readers {
		i := next
		next++
		wg.Go(func() {
			started <- struct{}{}
			var err error
			if i == blockedWriters {
				_, err = env.g.RetrieveEpisodes(env.t.Context(), EpisodeFilter{EndTime: &endTime})
			} else {
				_, err = env.g.GetNodesAndEdgesByEpisode(env.t.Context(), "drainseed")
			}
			outcomes <- err
		})
	}

	// Readiness wait: every blocked writer sits inside generation, every
	// other operation has at least begun.
	for range blockedWriters {
		<-gen.entered
	}
	for range total {
		<-started
	}

	closeErr := env.g.Close()
	wg.Wait()

	if err := closeErr; err != nil {
		t.Fatalf("Close under load: %v", err)
	}
	// The core drain assertion: an outcome for every operation, none
	// missing after Close returned.
	completed, interrupted, rejected := 0, 0, 0
	for i := range total {
		select {
		case err := <-outcomes:
			switch {
			case err == nil:
				completed++
			case errors.Is(err, grapherr.ErrShutdown):
				rejected++
			case isCancelledKind(err):
				interrupted++
			default:
				t.Fatalf("in-flight operation failed with neither completion, cancellation nor the shutdown sentinel: %v", err)
			}
		default:
			t.Fatalf("outcome %d missing after Close returned", i)
		}
	}
	if interrupted != blockedWriters {
		t.Fatalf("interrupted operations = %d, want the %d blocked writers", interrupted, blockedWriters)
	}
	if completed+rejected != readers {
		t.Fatalf("reader outcomes: %d completed, %d rejected, want %d total", completed, rejected, readers)
	}

	// Post-close rejection and idempotency.
	calls := gen.calls.Load()
	if _, err := env.g.AddEpisode(env.t.Context(), env.request()); !errors.Is(err, grapherr.ErrShutdown) {
		t.Fatalf("post-close AddEpisode = %v, want the shutdown sentinel", err)
	}
	if gen.calls.Load() != calls {
		t.Fatal("generation ran after Close returned")
	}
	if err := env.g.Close(); err != nil {
		t.Fatalf("second Close: %v", err)
	}

	// No goroutine outlives the completed Close: the count settles back
	// to the pre-test baseline (small slack for the test binary's own
	// scaffolding).
	deadline := time.Now().Add(5 * time.Second)
	for {
		current := runtime.NumGoroutine()
		if current <= goroutineBaseline+2 {
			break
		}
		if time.Now().After(deadline) {
			t.Fatalf("goroutines did not settle: baseline %d, now %d", goroutineBaseline, current)
		}
		time.Sleep(20 * time.Millisecond)
	}
}
