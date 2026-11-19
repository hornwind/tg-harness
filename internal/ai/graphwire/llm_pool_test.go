package graphwire

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	agent "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// newRealPool builds the small-capacity real pool used by the lifecycle
// tests: one worker, one queue slot, nonblocking submission.
func newRealPool(t *testing.T) *agentpool.AgentPool {
	t.Helper()
	pool := agentpool.New(
		agentpool.WithNonBlocking(true),
		agentpool.WithMaxWorkers(1),
		agentpool.WithQueueSize(1),
	)
	t.Cleanup(pool.StopAndWait)
	return pool
}

// blockingAgent occupies a pool worker until release closes; started
// (when non-nil) closes once the agent begins executing.
type blockingAgent struct {
	release chan struct{}
	started chan struct{}
}

func (b *blockingAgent) Execute(_ context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
	if b.started != nil {
		close(b.started)
	}
	<-b.release
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "occupied"}}}, nil
}

func submitBlocker(t *testing.T, pool *agentpool.AgentPool, release, started chan struct{}) {
	t.Helper()
	history := []llms.MessageContent{}
	require.NoError(t, pool.Submit(t.Context(), &agentpool.AgentTask{
		Agent:   &blockingAgent{release: release, started: started},
		History: &history,
	}))
}

func TestOneGenerateContentPerExecute(t *testing.T) {
	srv, calls := newScriptedServer(t, []scriptedResp{
		{status: http.StatusTooManyRequests},
		{status: http.StatusOK, content: `{"answer":"ok"}`},
	})
	registerBackend(t, "graphwire-pool-single", false, srv.URL)
	pool := newRealPool(t)
	adapter := newTestAdapter(t, pool, "graphwire-pool-single", "graphwire-pool-single",
		func(context.Context, time.Duration) error { return nil }, func() float64 { return 0 })

	raw, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
	require.NoError(t, err)
	assert.Equal(t, `{"answer":"ok"}`, raw)

	// Every Execute performs exactly one model call: two attempts (429
	// then 200) crossed the wire, each as its own single-shot pool task.
	assert.EqualValues(t, 2, calls.Load())
	stats := pool.Stats()
	assert.EqualValues(t, 2, stats.SubmittedTasks)
	assert.EqualValues(t, 2, stats.CompletedTasks)
}

func TestPanicBecomesTerminalQuery(t *testing.T) {
	// A backend registered with a nil LLM makes the single
	// GenerateContent call panic (nil receiver dereference); the agent
	// recovers it as a terminal Query error, so the pool still reaches
	// exactly one completion callback.
	require.NoError(t, core.GetBackendRegistry().RegisterBackend(
		"graphwire-pool-panic",
		config.ModelConfig{Name: "graphwire-pool-panic"},
		true,
		models.ModelPurposeChat,
		nil,
	))
	pool := newRealPool(t)
	adapter := newTestAdapter(t, pool, "graphwire-pool-panic", "graphwire-pool-panic", nil, nil)

	_, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
	require.Error(t, err)
	ge, ok := errors.AsType[*grapherr.Error](err)
	require.True(t, ok)
	assert.Equal(t, grapherr.KindQuery, ge.Kind)
	assert.Contains(t, err.Error(), "panicked")

	// Exactly one callback: the adapter returned, and the pool recorded
	// one completed, failed task.
	stats := pool.Stats()
	assert.EqualValues(t, 1, stats.SubmittedTasks)
	assert.EqualValues(t, 1, stats.CompletedTasks)
	assert.EqualValues(t, 1, stats.FailedTasks)
}

func TestQueuedCancelBeforeHTTP(t *testing.T) {
	srv, calls := newScriptedServer(t, []scriptedResp{{status: http.StatusOK, content: `{"answer":"ok"}`}})
	registerBackend(t, "graphwire-pool-queued", false, srv.URL)
	pool := newRealPool(t)

	// Occupy the only worker, leaving the single queue slot.
	release := make(chan struct{})
	started := make(chan struct{})
	submitBlocker(t, pool, release, started)
	<-started

	ctx, cancel := context.WithCancel(t.Context())
	adapter := newTestAdapter(t, pool, "graphwire-pool-queued", "graphwire-pool-queued", nil, nil)
	result := make(chan error, 1)
	go func() {
		_, err := adapter.Generate(ctx, llm.TierDefault, baseMessages(), testSchema())
		result <- err
	}()

	// Wait until the attempt occupies the queue slot, then cancel while
	// it is still queued behind the blocker.
	require.Eventually(t, func() bool {
		return pool.Stats().SubmittedTasks == 2
	}, 5*time.Second, 5*time.Millisecond)
	cancel()

	// The only worker is still occupied, so the queued task cannot have
	// completed; the adapter must keep waiting for its callback.
	select {
	case err := <-result:
		t.Fatalf("adapter returned before the queued task completed: %v", err)
	default:
	}

	close(release)
	err := <-result
	ge, ok := errors.AsType[*grapherr.Error](err)
	require.True(t, ok)
	assert.Equal(t, grapherr.KindCancelled, ge.Kind)
	// The queued task checked its context before HTTP: zero requests.
	assert.EqualValues(t, 0, calls.Load())
}

func TestActiveCancelAwaitsCompletion(t *testing.T) {
	arrived := make(chan struct{})
	release := make(chan struct{})
	var once sync.Once
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		once.Do(func() { close(arrived) })
		<-release
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(chatBody(`{"answer":"ok"}`))
	}))
	t.Cleanup(srv.Close)
	registerBackend(t, "graphwire-pool-active", false, srv.URL)

	pool := newRealPool(t)
	ctx, cancel := context.WithCancel(t.Context())
	adapter := newTestAdapter(t, pool, "graphwire-pool-active", "graphwire-pool-active", nil, nil)
	result := make(chan error, 1)
	go func() {
		_, err := adapter.Generate(ctx, llm.TierDefault, baseMessages(), testSchema())
		result <- err
	}()
	<-arrived // the attempt is inside its single HTTP call
	cancel()

	err := <-result
	ge, ok := errors.AsType[*grapherr.Error](err)
	require.True(t, ok)
	assert.Equal(t, grapherr.KindCancelled, ge.Kind)
	// One attempt started; cancellation prevented a second.
	assert.EqualValues(t, 1, calls.Load())
	// The adapter returned only after the pool completed the task: its
	// completion callback (which feeds the adapter's result channel) had
	// fired.
	assert.EqualValues(t, 1, pool.Stats().CompletedTasks)
	close(release)
}

func TestPoolFullAndStopped(t *testing.T) {
	srv, calls := newScriptedServer(t, []scriptedResp{{status: http.StatusOK, content: `{"answer":"ok"}`}})
	registerBackend(t, "graphwire-pool-admission", false, srv.URL)

	// fillPool occupies the worker and the single queue slot with
	// blockers; the returned channel releases both.
	fillPool := func(t *testing.T) (*agentpool.AgentPool, chan struct{}) {
		release := make(chan struct{})
		pool := newRealPool(t)
		started := make(chan struct{})
		submitBlocker(t, pool, release, started)
		<-started
		submitBlocker(t, pool, release, nil)
		return pool, release
	}

	t.Run("full pool is terminal Query preserving the sentinel", func(t *testing.T) {
		pool, release := fillPool(t)
		defer close(release)
		adapter := newTestAdapter(t, pool, "graphwire-pool-admission", "graphwire-pool-admission", nil, nil)

		_, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
		require.Error(t, err)
		ge, ok := errors.AsType[*grapherr.Error](err)
		require.True(t, ok)
		assert.Equal(t, grapherr.KindQuery, ge.Kind)
		assert.ErrorIs(t, err, agentpool.ErrPoolFull)
		assert.EqualValues(t, 0, calls.Load()) // no direct-call bypass
	})

	t.Run("canceled caller context wins over the pool sentinel", func(t *testing.T) {
		pool, release := fillPool(t)
		defer close(release)
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		adapter := newTestAdapter(t, pool, "graphwire-pool-admission", "graphwire-pool-admission", nil, nil)

		_, err := adapter.Generate(ctx, llm.TierDefault, baseMessages(), testSchema())
		require.Error(t, err)
		ge, ok := errors.AsType[*grapherr.Error](err)
		require.True(t, ok)
		assert.Equal(t, grapherr.KindCancelled, ge.Kind)
		assert.NotErrorIs(t, err, agentpool.ErrPoolFull)
		assert.EqualValues(t, 0, calls.Load())
	})

	t.Run("stopped pool is terminal Query preserving the sentinel", func(t *testing.T) {
		pool := newRealPool(t)
		pool.Stop()
		adapter := newTestAdapter(t, pool, "graphwire-pool-admission", "graphwire-pool-admission", nil, nil)

		_, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
		require.Error(t, err)
		ge, ok := errors.AsType[*grapherr.Error](err)
		require.True(t, ok)
		assert.Equal(t, grapherr.KindQuery, ge.Kind)
		assert.ErrorIs(t, err, agentpool.ErrPoolStopped)
		assert.EqualValues(t, 0, calls.Load())
	})
}

func TestDrainOnStop(t *testing.T) {
	arrived := make(chan struct{})
	release := make(chan struct{})
	var once sync.Once
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		once.Do(func() { close(arrived) })
		<-release
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(chatBody(`{"answer":"ok"}`))
	}))
	t.Cleanup(srv.Close)
	registerBackend(t, "graphwire-pool-drain", false, srv.URL)
	pool := newRealPool(t)
	adapter := newTestAdapter(t, pool, "graphwire-pool-drain", "graphwire-pool-drain", nil, nil)

	type genResult struct {
		raw string
		err error
	}
	result := make(chan genResult, 1)
	go func() {
		raw, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
		result <- genResult{raw: raw, err: err}
	}()
	<-arrived // the attempt is in flight

	// Stop rejects new work but never kills accepted work: the in-flight
	// attempt must still complete and be observed by the adapter.
	pool.Stop()
	close(release)

	select {
	case res := <-result:
		require.NoError(t, res.err)
		assert.Equal(t, `{"answer":"ok"}`, res.raw)
	case <-time.After(10 * time.Second):
		t.Fatal("adapter did not observe the in-flight attempt's completion after pool Stop")
	}
	assert.EqualValues(t, 1, pool.Stats().CompletedTasks)
}

type emptyResponsePool struct {
	calls int
}

func (p *emptyResponsePool) Submit(_ context.Context, task *agentpool.AgentTask) error {
	p.calls++
	task.OnComplete(&agentpool.AgentResult{Error: agent.ErrNoContent})
	return nil
}

func TestAgentEmptyResponseRetainsRetryBudget(t *testing.T) {
	const name = "graphwire-agent-empty"
	require.NoError(t, core.GetBackendRegistry().RegisterBackend(name,
		config.ModelConfig{Name: name}, true, models.ModelPurposeChat, nil))
	pool := &emptyResponsePool{}
	adapter := newTestAdapter(t, pool, name, name,
		func(context.Context, time.Duration) error { return nil }, func() float64 { return 0 })
	_, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
	require.ErrorIs(t, err, errEmptyResponse)
	ge, ok := errors.AsType[*grapherr.Error](err)
	require.True(t, ok)
	assert.Equal(t, grapherr.KindTransport, ge.Kind)
	assert.Equal(t, maxAttempts, pool.calls)
}

func TestUnsolicitedToolCallsAreBounded(t *testing.T) {
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		calls.Add(1)
		body := chatBody("")
		choice := body["choices"].([]any)[0].(map[string]any)
		choice["message"].(map[string]any)["tool_calls"] = []any{map[string]any{
			"id": "unexpected-call", "type": "function",
			"function": map[string]any{"name": "unavailable", "arguments": "{}"},
		}}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(body)
	}))
	t.Cleanup(srv.Close)
	const name = "graphwire-unexpected-tools"
	registerBackend(t, name, false, srv.URL)
	pool := newRealPool(t)
	adapter := newTestAdapter(t, pool, name, name, nil, nil)
	_, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
	require.ErrorIs(t, err, agent.ErrMaxIterationsExceeded)
	ge, ok := errors.AsType[*grapherr.Error](err)
	require.True(t, ok)
	assert.Equal(t, grapherr.KindQuery, ge.Kind)
	assert.EqualValues(t, 2, calls.Load())
	assert.EqualValues(t, 1, pool.Stats().SubmittedTasks)
	assert.EqualValues(t, 1, pool.Stats().CompletedTasks)
}
