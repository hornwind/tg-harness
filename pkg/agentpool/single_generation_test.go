package agentpool_test

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type recordedGeneration struct {
	messages  []llms.MessageContent
	options   llms.CallOptions
	requestID string
}

// recordingModel is a concurrency-safe llms.Model that records each call and
// delegates behavior to generate when set.
type recordingModel struct {
	mu       sync.Mutex
	calls    int
	requests []recordedGeneration
	generate func(ctx context.Context, messages []llms.MessageContent, opts llms.CallOptions) (*llms.ContentResponse, error)
}

func (m *recordingModel) GenerateContent(ctx context.Context, messages []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	var opts llms.CallOptions
	for _, option := range options {
		if option != nil {
			option(&opts)
		}
	}
	requestID, _ := requeststate.GetRequestIDFromContext(ctx)

	m.mu.Lock()
	m.calls++
	m.requests = append(m.requests, recordedGeneration{
		messages:  slices.Clone(messages),
		options:   opts,
		requestID: requestID,
	})
	fn := m.generate
	m.mu.Unlock()

	if fn != nil {
		return fn(ctx, messages, opts)
	}
	return summaryResponse("summary"), nil
}

func (m *recordingModel) Call(context.Context, string, ...llms.CallOption) (string, error) {
	return "", errors.New("unexpected scalar model call")
}

func (m *recordingModel) callCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls
}

func (m *recordingModel) lastRequest() recordedGeneration {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.requests[len(m.requests)-1]
}

func (m *recordingModel) allRequests() []recordedGeneration {
	m.mu.Lock()
	defer m.mu.Unlock()
	return slices.Clone(m.requests)
}

func summaryResponse(content string) *llms.ContentResponse {
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{Content: content}},
	}
}

func newSingleGenRequest(model llms.Model, opts ...llms.CallOption) agentpool.SingleGenerationRequest {
	return agentpool.SingleGenerationRequest{
		Model: model,
		Messages: []llms.MessageContent{
			llms.TextParts(llms.ChatMessageTypeSystem, "Summarize the transcript."),
			llms.TextParts(llms.ChatMessageTypeHuman, "older transcript"),
		},
		Options: opts,
	}
}

func textPartOf(msg llms.MessageContent) string {
	for _, part := range msg.Parts {
		if text, ok := part.(llms.TextContent); ok {
			return text.Text
		}
	}
	return ""
}

type inlineHolder struct {
	op atomic.Pointer[agentpool.InlineSingleGeneration]
}

func (h *inlineHolder) bind(op *agentpool.InlineSingleGeneration) {
	h.op.Store(op)
}

func (h *inlineHolder) get() *agentpool.InlineSingleGeneration {
	return h.op.Load()
}

type ctxKey struct{ name string }

func waitFor[T any](t *testing.T, ch <-chan T, what string) T {
	t.Helper()
	select {
	case v := <-ch:
		return v
	case <-time.After(5 * time.Second):
		t.Fatalf("timed out waiting for %s", what)
		var zero T
		return zero
	}
}

func waitClosed(t *testing.T, ch <-chan struct{}, what string) {
	t.Helper()
	select {
	case <-ch:
	case <-time.After(5 * time.Second):
		t.Fatalf("timed out waiting for %s", what)
	}
}

func TestInlineSingleGenerationOneWorkerNestedBeforeTimeout(t *testing.T) {
	const requestID = "req_4242_1700000000000000000"
	parentCtx := requeststate.SetRequestIDInContext(t.Context(), requestID)
	parentCtx, cancel := context.WithTimeout(parentCtx, 2*time.Second)
	defer cancel()

	model := &recordingModel{generate: func(context.Context, []llms.MessageContent, llms.CallOptions) (*llms.ContentResponse, error) {
		return &llms.ContentResponse{Choices: []*llms.ContentChoice{{
			Content:        "compacted summary",
			GenerationInfo: map[string]any{"PromptTokens": int64(123)},
		}}}, nil
	}}
	holder := &inlineHolder{}
	parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent task")}
	before := slices.Clone(parentHistory)

	var cleanupResp *llms.ContentResponse
	var cleanupErr error
	var callbackCount atomic.Int32
	callbackDone := make(chan struct{})

	pool := agentpool.New(agentpool.WithMaxWorkers(1), agentpool.WithTaskTimeout(5*time.Second))
	defer pool.StopAndWait()

	parent := NewMockAgent()
	parent.ExecuteFunc = func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
		// Pass a detached caller context carrying a different request ID: the
		// inline call must still inherit the active task's request identity.
		detached := requeststate.SetRequestIDInContext(context.Background(), "req_9999_1")
		req := newSingleGenRequest(
			model,
			llms.WithModel("summary-model"),
			llms.WithTemperature(0.2),
			llms.WithThinkingMode(llms.ThinkingModeHigh),
		)
		req.Timeout = time.Second
		cleanupResp, cleanupErr = pool.RunSingleGeneration(detached, req, holder.get())
		return summaryResponse("parent done"), nil
	}

	task := &inlineTestTask{
		ID:                         "parent",
		Agent:                      parent,
		History:                    &parentHistory,
		BindInlineSingleGeneration: holder.bind,
		OnComplete: func(*agentpool.AgentResult) {
			callbackCount.Add(1)
			close(callbackDone)
		},
	}
	require.NoError(t, submitInlineTestTask(pool, parentCtx, task))
	waitClosed(t, callbackDone, "parent callback")

	require.NoError(t, cleanupErr)
	require.NotNil(t, cleanupResp)
	require.Len(t, cleanupResp.Choices, 1)
	assert.Equal(t, "compacted summary", cleanupResp.Choices[0].Content)
	assert.Equal(t, int64(123), cleanupResp.Choices[0].GenerationInfo["PromptTokens"])

	assert.Equal(t, 1, model.callCount())
	last := model.lastRequest()
	assert.Equal(t, requestID, last.requestID)
	assert.Equal(t, "summary-model", last.options.Model)
	assert.InDelta(t, 0.2, last.options.Temperature, 0)
	thinking := llms.GetThinkingConfig(&last.options)
	require.NotNil(t, thinking)
	assert.Equal(t, llms.ThinkingModeHigh, thinking.Mode)
	require.Len(t, last.messages, 2)
	assert.Equal(t, "Summarize the transcript.", textPartOf(last.messages[0]))
	assert.Equal(t, "older transcript", textPartOf(last.messages[1]))

	assert.Equal(t, before, parentHistory[:len(before)], "inline child must not mutate parent history")
	assert.Equal(t, int32(1), callbackCount.Load())
	stats := pool.Stats()
	assert.Equal(t, uint64(1), stats.SubmittedTasks)
	assert.Equal(t, uint64(1), stats.CompletedTasks)
	assert.Equal(t, uint64(0), stats.FailedTasks)
}

func TestInlineSingleGenerationThroughSubmitGroup(t *testing.T) {
	model := &recordingModel{}
	holder := &inlineHolder{}
	parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "group parent")}
	var cleanupErr error
	var callbackInlineErr error
	var callbackCount atomic.Int32
	callbackDone := make(chan struct{})

	pool := agentpool.New(agentpool.WithMaxWorkers(1))
	defer pool.StopAndWait()

	parent := NewMockAgent()
	parent.ExecuteFunc = func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
		var resp *llms.ContentResponse
		resp, cleanupErr = pool.RunSingleGeneration(ctx, newSingleGenRequest(model), holder.get())
		if cleanupErr != nil {
			return nil, cleanupErr
		}
		return resp, nil
	}
	task := &inlineTestTask{
		ID:                         "group-parent",
		Agent:                      parent,
		History:                    &parentHistory,
		BindInlineSingleGeneration: holder.bind,
		OnComplete: func(*agentpool.AgentResult) {
			callbackCount.Add(1)
			_, callbackInlineErr = pool.RunSingleGeneration(t.Context(), newSingleGenRequest(model), holder.get())
			close(callbackDone)
		},
	}

	require.NoError(t, submitInlineTestGroup(pool, t.Context(), []*inlineTestTask{task}))
	require.NoError(t, cleanupErr)
	require.ErrorIs(t, callbackInlineErr, agentpool.ErrInlineUnavailable)
	assert.Equal(t, 1, model.callCount())
	assert.Equal(t, int32(1), callbackCount.Load())
	stats := pool.Stats()
	assert.Equal(t, uint64(1), stats.SubmittedTasks)
	assert.Equal(t, uint64(1), stats.CompletedTasks)
	assert.Equal(t, uint64(0), stats.FailedTasks)
}

func TestInlineSingleGenerationAllWorkersBarrier(t *testing.T) {
	const workers = 4

	pool := agentpool.New(agentpool.WithMaxWorkers(workers), agentpool.WithTaskTimeout(5*time.Second))
	defer pool.StopAndWait()

	var parentsReady sync.WaitGroup
	parentsReady.Add(workers)
	allParentsReady := make(chan struct{})
	go func() {
		parentsReady.Wait()
		close(allParentsReady)
	}()

	var modelsReady sync.WaitGroup
	modelsReady.Add(workers)
	allModelsReady := make(chan struct{})
	go func() {
		modelsReady.Wait()
		close(allModelsReady)
	}()

	model := &recordingModel{generate: func(ctx context.Context, _ []llms.MessageContent, _ llms.CallOptions) (*llms.ContentResponse, error) {
		modelsReady.Done()
		select {
		case <-allModelsReady:
			return summaryResponse("summary"), nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}}

	holders := make([]inlineHolder, workers)
	var callbackCount atomic.Int32
	var callbacksDone sync.WaitGroup
	callbacksDone.Add(workers)
	var errsMu sync.Mutex
	var cleanupErrs []error

	for i := range workers {
		history := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, fmt.Sprintf("parent %d", i))}
		parent := NewMockAgent()
		parent.ExecuteFunc = func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
			parentsReady.Done()
			select {
			case <-allParentsReady:
			case <-ctx.Done():
				return nil, ctx.Err()
			}
			resp, err := pool.RunSingleGeneration(ctx, newSingleGenRequest(model), holders[i].get())
			errsMu.Lock()
			cleanupErrs = append(cleanupErrs, err)
			errsMu.Unlock()
			if err != nil {
				return nil, err
			}
			return resp, nil
		}
		task := &inlineTestTask{
			ID:                         fmt.Sprintf("parent-%d", i),
			Agent:                      parent,
			History:                    &history,
			BindInlineSingleGeneration: holders[i].bind,
			OnComplete: func(*agentpool.AgentResult) {
				callbackCount.Add(1)
				callbacksDone.Done()
			},
		}
		require.NoError(t, submitInlineTestTask(pool, t.Context(), task))
	}

	callbacksFinished := make(chan struct{})
	go func() {
		callbacksDone.Wait()
		close(callbacksFinished)
	}()
	waitClosed(t, callbacksFinished, "all parent callbacks")

	errsMu.Lock()
	require.Len(t, cleanupErrs, workers)
	for _, err := range cleanupErrs {
		require.NoError(t, err)
	}
	errsMu.Unlock()

	assert.Equal(t, workers, model.callCount())
	assert.Equal(t, int32(workers), callbackCount.Load())
	stats := pool.Stats()
	assert.Equal(t, uint64(workers), stats.SubmittedTasks)
	assert.Equal(t, uint64(workers), stats.CompletedTasks)
	assert.Equal(t, uint64(0), stats.FailedTasks)
}

func TestInlineSingleGenerationRejectsNestedReentry(t *testing.T) {
	pool := agentpool.New(agentpool.WithMaxWorkers(1))
	defer pool.StopAndWait()

	holder := &inlineHolder{}
	var nestedErr error
	var outerResp *llms.ContentResponse
	var outerErr error

	var model *recordingModel
	model = &recordingModel{generate: func(ctx context.Context, _ []llms.MessageContent, _ llms.CallOptions) (*llms.ContentResponse, error) {
		_, nestedErr = pool.RunSingleGeneration(ctx, newSingleGenRequest(model), holder.get())
		return summaryResponse("outer"), nil
	}}

	parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent")}
	callbackDone := make(chan struct{})
	parent := NewMockAgent()
	parent.ExecuteFunc = func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
		outerResp, outerErr = pool.RunSingleGeneration(ctx, newSingleGenRequest(model), holder.get())
		return summaryResponse("parent"), nil
	}
	task := &inlineTestTask{
		ID:                         "parent",
		Agent:                      parent,
		History:                    &parentHistory,
		BindInlineSingleGeneration: holder.bind,
		OnComplete: func(*agentpool.AgentResult) {
			close(callbackDone)
		},
	}
	require.NoError(t, submitInlineTestTask(pool, t.Context(), task))
	waitClosed(t, callbackDone, "parent callback")

	require.NoError(t, outerErr)
	require.NotNil(t, outerResp)
	assert.Equal(t, "outer", outerResp.Choices[0].Content)
	require.ErrorIs(t, nestedErr, agentpool.ErrInlineInProgress)
	assert.Equal(t, 1, model.callCount())
}

func TestInlineSingleGenerationRejectsConcurrentReuse(t *testing.T) {
	pool := agentpool.New(agentpool.WithMaxWorkers(1))
	defer pool.StopAndWait()

	holder := &inlineHolder{}
	entered := make(chan struct{})
	release := make(chan struct{})
	secondErrCh := make(chan error, 1)

	model := &recordingModel{generate: func(ctx context.Context, _ []llms.MessageContent, _ llms.CallOptions) (*llms.ContentResponse, error) {
		close(entered)
		<-release
		return summaryResponse("first"), nil
	}}

	var firstResp *llms.ContentResponse
	var firstErr error
	callbackDone := make(chan struct{})
	parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent")}
	parent := NewMockAgent()
	parent.ExecuteFunc = func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
		go func() {
			<-entered
			_, err := pool.RunSingleGeneration(ctx, newSingleGenRequest(model), holder.get())
			secondErrCh <- err
		}()
		firstResp, firstErr = pool.RunSingleGeneration(ctx, newSingleGenRequest(model), holder.get())
		return summaryResponse("parent"), nil
	}
	task := &inlineTestTask{
		ID:                         "parent",
		Agent:                      parent,
		History:                    &parentHistory,
		BindInlineSingleGeneration: holder.bind,
		OnComplete: func(*agentpool.AgentResult) {
			close(callbackDone)
		},
	}
	require.NoError(t, submitInlineTestTask(pool, t.Context(), task))
	waitClosed(t, entered, "first inline model call")
	secondErr := waitFor(t, secondErrCh, "concurrent reuse result")
	close(release)
	waitClosed(t, callbackDone, "parent callback")

	require.NoError(t, firstErr)
	require.NotNil(t, firstResp)
	assert.Equal(t, "first", firstResp.Choices[0].Content)
	require.ErrorIs(t, secondErr, agentpool.ErrInlineInProgress)
	assert.Equal(t, 1, model.callCount())
}

func TestInlineSingleGenerationRevokedBeforeCallbackAndAfterReturn(t *testing.T) {
	pool := agentpool.New(agentpool.WithMaxWorkers(1))
	defer pool.StopAndWait()

	holder := &inlineHolder{}
	model := &recordingModel{}
	var callbackInlineErr error
	var callbackCount atomic.Int32
	callbackDone := make(chan struct{})
	parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent")}

	parent := NewMockAgent()
	parent.ExecuteFunc = func(context.Context, *[]llms.MessageContent, ...llms.CallOption) (*llms.ContentResponse, error) {
		return summaryResponse("parent done"), nil
	}
	task := &inlineTestTask{
		ID:                         "parent",
		Agent:                      parent,
		History:                    &parentHistory,
		BindInlineSingleGeneration: holder.bind,
		OnComplete: func(*agentpool.AgentResult) {
			callbackCount.Add(1)
			_, callbackInlineErr = pool.RunSingleGeneration(t.Context(), newSingleGenRequest(model), holder.get())
			close(callbackDone)
		},
	}
	require.NoError(t, submitInlineTestTask(pool, t.Context(), task))
	waitClosed(t, callbackDone, "parent callback")

	_, afterReturnErr := pool.RunSingleGeneration(t.Context(), newSingleGenRequest(model), holder.get())
	require.ErrorIs(t, callbackInlineErr, agentpool.ErrInlineUnavailable)
	require.ErrorIs(t, afterReturnErr, agentpool.ErrInlineUnavailable)
	assert.Equal(t, 0, model.callCount())
	assert.Equal(t, int32(1), callbackCount.Load())
	stats := pool.Stats()
	assert.Equal(t, uint64(1), stats.SubmittedTasks)
	assert.Equal(t, uint64(1), stats.CompletedTasks)
	assert.Equal(t, uint64(0), stats.FailedTasks)
}

func TestInlineSingleGenerationCapabilityBoundToPool(t *testing.T) {
	poolA := agentpool.New(agentpool.WithMaxWorkers(1))
	poolB := agentpool.New(agentpool.WithMaxWorkers(1))
	defer poolA.StopAndWait()
	defer poolB.StopAndWait()

	holder := &inlineHolder{}
	model := &recordingModel{}
	started := make(chan struct{})
	proceed := make(chan struct{})
	callbackDone := make(chan struct{})
	parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent")}

	parent := NewMockAgent()
	parent.ExecuteFunc = func(context.Context, *[]llms.MessageContent, ...llms.CallOption) (*llms.ContentResponse, error) {
		close(started)
		<-proceed
		return summaryResponse("parent done"), nil
	}
	task := &inlineTestTask{
		ID:                         "parent",
		Agent:                      parent,
		History:                    &parentHistory,
		BindInlineSingleGeneration: holder.bind,
		OnComplete: func(*agentpool.AgentResult) {
			close(callbackDone)
		},
	}
	require.NoError(t, submitInlineTestTask(poolA, t.Context(), task))
	waitClosed(t, started, "parent start")

	_, err := poolB.RunSingleGeneration(t.Context(), newSingleGenRequest(model), holder.get())
	require.ErrorIs(t, err, agentpool.ErrInlineUnavailable)
	assert.Equal(t, 0, model.callCount())

	close(proceed)
	waitClosed(t, callbackDone, "parent callback")
}

func TestSingleGenerationCopiedContextDoesNotInlineOnSaturatedPool(t *testing.T) {
	pool := agentpool.New(
		agentpool.WithMaxWorkers(1),
		agentpool.WithQueueSize(1),
		agentpool.WithNonBlocking(true),
		agentpool.WithTaskTimeout(5*time.Second),
	)

	parentStarted := make(chan struct{})
	runChecks := make(chan struct{})
	errsCh := make(chan []error, 1)
	holder := &inlineHolder{}
	model := &recordingModel{}
	parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent")}

	parent := NewMockAgent()
	parent.ExecuteFunc = func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
		close(parentStarted)
		<-runChecks
		copied := context.WithValue(ctx, ctxKey{name: "copy"}, "yes")
		_, errCopied := pool.RunSingleGeneration(copied, newSingleGenRequest(model), nil)
		_, errDetached := pool.RunSingleGeneration(context.Background(), newSingleGenRequest(model), nil)
		childHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "generic child")}
		_, errSubmitSync := pool.SubmitSync(copied, &agentpool.AgentTask{Agent: NewMockAgent(), History: &childHistory})
		errsCh <- []error{errCopied, errDetached, errSubmitSync}
		return summaryResponse("parent done"), nil
	}
	task := &inlineTestTask{
		ID:                         "parent",
		Agent:                      parent,
		History:                    &parentHistory,
		BindInlineSingleGeneration: holder.bind,
	}
	require.NoError(t, submitInlineTestTask(pool, t.Context(), task))
	waitClosed(t, parentStarted, "parent start")

	// Occupy the single queue slot while the parent holds the only worker.
	fillerHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "filler")}
	queued := make(chan struct{})
	require.NoError(t, submitInlineTestTask(pool, t.Context(), &inlineTestTask{
		ID:      "filler",
		Agent:   NewMockAgent(),
		History: &fillerHistory,
		OnComplete: func(*agentpool.AgentResult) {
			close(queued)
		},
	}))
	close(runChecks)

	errs := waitFor(t, errsCh, "saturated checks")
	require.Len(t, errs, 3)
	for _, err := range errs {
		require.ErrorIs(t, err, agentpool.ErrPoolFull)
	}
	pool.StopAndWait()
	waitClosed(t, queued, "queued filler callback")
	assert.Equal(t, 0, model.callCount(), "copied or detached contexts must not acquire inline execution")
	stats := pool.Stats()
	assert.Equal(t, uint64(2), stats.SubmittedTasks, "rejected attempts must not be counted")
	assert.Equal(t, uint64(2), stats.CompletedTasks)
}

func TestInlineSingleGenerationStopDrainAllowsCleanupAndRevokesBeforeCallback(t *testing.T) {
	pool := agentpool.New(agentpool.WithMaxWorkers(1), agentpool.WithTaskTimeout(5*time.Second))

	holder := &inlineHolder{}
	model := &recordingModel{}
	parentStarted := make(chan struct{})
	runCleanup := make(chan struct{})
	callbackEntered := make(chan struct{})
	callbackGate := make(chan struct{})
	callbackDone := make(chan struct{})
	var callbackCount atomic.Int32

	var cleanupResp *llms.ContentResponse
	var cleanupErr error
	var callbackInlineErr, callbackSubmitErr error
	parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent")}

	parent := NewMockAgent()
	parent.ExecuteFunc = func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
		close(parentStarted)
		<-runCleanup
		cleanupResp, cleanupErr = pool.RunSingleGeneration(ctx, newSingleGenRequest(model), holder.get())
		if cleanupErr != nil {
			return nil, cleanupErr
		}
		return summaryResponse("parent done"), nil
	}
	task := &inlineTestTask{
		ID:                         "parent",
		Agent:                      parent,
		History:                    &parentHistory,
		BindInlineSingleGeneration: holder.bind,
		OnComplete: func(*agentpool.AgentResult) {
			callbackCount.Add(1)
			close(callbackEntered)
			_, callbackInlineErr = pool.RunSingleGeneration(t.Context(), newSingleGenRequest(model), holder.get())
			otherHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "new work")}
			callbackSubmitErr = submitInlineTestTask(pool, t.Context(), &inlineTestTask{Agent: NewMockAgent(), History: &otherHistory})
			<-callbackGate
			close(callbackDone)
		},
	}
	require.NoError(t, submitInlineTestTask(pool, t.Context(), task))
	waitClosed(t, parentStarted, "parent start")

	// Stop while the accepted parent is running, before its cleanup begins.
	pool.Stop()
	_, stoppedErr := pool.RunSingleGeneration(t.Context(), newSingleGenRequest(model), nil)
	require.ErrorIs(t, stoppedErr, agentpool.ErrPoolStopped)
	stoppedHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "external")}
	require.ErrorIs(t, submitInlineTestTask(pool, t.Context(), &inlineTestTask{Agent: NewMockAgent(), History: &stoppedHistory}), agentpool.ErrPoolStopped)

	stopAndWaitDone := make(chan struct{})
	go func() {
		pool.StopAndWait()
		close(stopAndWaitDone)
	}()

	close(runCleanup)
	waitClosed(t, callbackEntered, "parent callback entry")
	select {
	case <-stopAndWaitDone:
		t.Fatal("StopAndWait returned before the completion callback finished")
	case <-time.After(50 * time.Millisecond):
	}

	close(callbackGate)
	waitClosed(t, callbackDone, "parent callback completion")
	waitClosed(t, stopAndWaitDone, "StopAndWait")

	require.NoError(t, cleanupErr, "inline cleanup during drain must succeed")
	require.NotNil(t, cleanupResp)
	assert.Equal(t, "summary", cleanupResp.Choices[0].Content)
	assert.Equal(t, 1, model.callCount())
	assert.Equal(t, int32(1), callbackCount.Load(), "callback must run exactly once")
	require.ErrorIs(t, callbackInlineErr, agentpool.ErrInlineUnavailable)
	require.ErrorIs(t, callbackSubmitErr, agentpool.ErrPoolStopped)
}

func TestInlineSingleGenerationRejectsUseAfterParentCancellation(t *testing.T) {
	t.Run("already canceled parent", func(t *testing.T) {
		pool := agentpool.New(agentpool.WithMaxWorkers(1))
		defer pool.StopAndWait()

		holder := &inlineHolder{}
		model := &recordingModel{}
		started := make(chan struct{})
		callbackDone := make(chan struct{})
		var inlineErr error
		parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent")}

		parent := NewMockAgent()
		parent.ExecuteFunc = func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
			close(started)
			<-ctx.Done()
			_, inlineErr = pool.RunSingleGeneration(context.Background(), newSingleGenRequest(model), holder.get())
			return summaryResponse("parent done"), nil
		}
		task := &inlineTestTask{
			ID:                         "parent",
			Agent:                      parent,
			History:                    &parentHistory,
			BindInlineSingleGeneration: holder.bind,
			OnComplete: func(*agentpool.AgentResult) {
				close(callbackDone)
			},
		}

		callerCtx, cancel := context.WithCancel(t.Context())
		require.NoError(t, submitInlineTestTask(pool, callerCtx, task))
		waitClosed(t, started, "parent start")
		cancel()
		waitClosed(t, callbackDone, "parent callback")

		require.ErrorIs(t, inlineErr, context.Canceled)
		assert.ErrorIs(t, inlineErr, lightweight.ErrContextCancelled)
		assert.Equal(t, 0, model.callCount(), "canceled parent must reject before calling the model")
	})

	t.Run("canceled while child is running", func(t *testing.T) {
		pool := agentpool.New(agentpool.WithMaxWorkers(1))
		defer pool.StopAndWait()

		holder := &inlineHolder{}
		modelStarted := make(chan struct{})
		callbackDone := make(chan struct{})
		var inlineErr error
		var callbackErr error
		parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent")}

		model := &recordingModel{generate: func(ctx context.Context, _ []llms.MessageContent, _ llms.CallOptions) (*llms.ContentResponse, error) {
			close(modelStarted)
			<-ctx.Done()
			return nil, ctx.Err()
		}}
		parent := NewMockAgent()
		parent.ExecuteFunc = func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
			// Detached caller context: parent cancellation must still reach the child.
			_, inlineErr = pool.RunSingleGeneration(context.Background(), newSingleGenRequest(model), holder.get())
			return summaryResponse("parent after cancel"), nil
		}
		task := &inlineTestTask{
			ID:                         "parent",
			Agent:                      parent,
			History:                    &parentHistory,
			BindInlineSingleGeneration: holder.bind,
			OnComplete: func(result *agentpool.AgentResult) {
				callbackErr = result.Error
				close(callbackDone)
			},
		}

		callerCtx, cancel := context.WithCancel(t.Context())
		require.NoError(t, submitInlineTestTask(pool, callerCtx, task))
		waitClosed(t, modelStarted, "inline model start")
		cancel()
		waitClosed(t, callbackDone, "parent callback")

		require.ErrorIs(t, callbackErr, context.Canceled)
		require.ErrorIs(t, inlineErr, context.Canceled)
		assert.ErrorIs(t, inlineErr, lightweight.ErrContextCancelled)
		assert.Equal(t, 1, model.callCount())
	})
}

func TestInlineSingleGenerationChildTimeoutKeepsParentLive(t *testing.T) {
	pool := agentpool.New(agentpool.WithMaxWorkers(1), agentpool.WithTaskTimeout(5*time.Second))
	defer pool.StopAndWait()

	holder := &inlineHolder{}
	var calls atomic.Int32
	model := &recordingModel{generate: func(ctx context.Context, _ []llms.MessageContent, _ llms.CallOptions) (*llms.ContentResponse, error) {
		if calls.Add(1) == 1 {
			<-ctx.Done()
			return nil, ctx.Err()
		}
		return summaryResponse("second ok"), nil
	}}

	var firstErr, secondErr error
	var parentCtxLive bool
	var secondResp *llms.ContentResponse
	callbackDone := make(chan struct{})
	parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent")}

	parent := NewMockAgent()
	parent.ExecuteFunc = func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
		timeoutReq := newSingleGenRequest(model)
		timeoutReq.Timeout = 50 * time.Millisecond
		_, firstErr = pool.RunSingleGeneration(ctx, timeoutReq, holder.get())
		parentCtxLive = ctx.Err() == nil
		secondResp, secondErr = pool.RunSingleGeneration(ctx, newSingleGenRequest(model), holder.get())
		return summaryResponse("parent done"), nil
	}
	task := &inlineTestTask{
		ID:                         "parent",
		Agent:                      parent,
		History:                    &parentHistory,
		BindInlineSingleGeneration: holder.bind,
		OnComplete: func(*agentpool.AgentResult) {
			close(callbackDone)
		},
	}
	start := time.Now()
	require.NoError(t, submitInlineTestTask(pool, t.Context(), task))
	waitClosed(t, callbackDone, "parent callback")
	elapsed := time.Since(start)

	require.ErrorIs(t, firstErr, context.DeadlineExceeded)
	assert.ErrorIs(t, firstErr, lightweight.ErrContextCancelled)
	assert.True(t, parentCtxLive, "child timeout must not cancel the live parent")
	require.NoError(t, secondErr)
	require.NotNil(t, secondResp)
	assert.Equal(t, "second ok", secondResp.Choices[0].Content)
	assert.Less(t, elapsed, 2*time.Second)
	assert.Equal(t, 2, model.callCount())
	stats := pool.Stats()
	assert.Equal(t, uint64(1), stats.SubmittedTasks)
	assert.Equal(t, uint64(1), stats.CompletedTasks)
	assert.Equal(t, uint64(0), stats.FailedTasks)
}

func TestInlineSingleGenerationHonorsEarlierParentDeadline(t *testing.T) {
	pool := agentpool.New(agentpool.WithMaxWorkers(1), agentpool.WithTaskTimeout(100*time.Millisecond))
	defer pool.StopAndWait()

	holder := &inlineHolder{}
	var modelCtxErr error
	model := &recordingModel{generate: func(ctx context.Context, _ []llms.MessageContent, _ llms.CallOptions) (*llms.ContentResponse, error) {
		<-ctx.Done()
		modelCtxErr = ctx.Err()
		return nil, ctx.Err()
	}}

	var inlineErr error
	callbackDone := make(chan struct{})
	parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent")}

	parent := NewMockAgent()
	parent.ExecuteFunc = func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
		req := newSingleGenRequest(model)
		req.Timeout = 5 * time.Second
		start := time.Now()
		_, inlineErr = pool.RunSingleGeneration(ctx, req, holder.get())
		if elapsed := time.Since(start); elapsed > 2*time.Second {
			return nil, fmt.Errorf("inline child ignored earlier parent deadline: %s", elapsed)
		}
		return summaryResponse("parent done"), nil
	}
	task := &inlineTestTask{
		ID:                         "parent",
		Agent:                      parent,
		History:                    &parentHistory,
		BindInlineSingleGeneration: holder.bind,
		OnComplete: func(*agentpool.AgentResult) {
			close(callbackDone)
		},
	}
	require.NoError(t, submitInlineTestTask(pool, t.Context(), task))
	waitClosed(t, callbackDone, "parent callback")

	require.ErrorIs(t, inlineErr, context.DeadlineExceeded)
	assert.ErrorIs(t, inlineErr, lightweight.ErrContextCancelled)
	assert.ErrorIs(t, modelCtxErr, context.DeadlineExceeded)
}

// manualDeadlineTestContext exposes a deadline without a timer. Its done
// channel stays open until expire is called, so a child timer at the same
// instant can be distinguished from shared ancestor cancellation.
type manualDeadlineTestContext struct {
	deadline time.Time
	done     chan struct{}
}

func (c *manualDeadlineTestContext) Deadline() (time.Time, bool) {
	return c.deadline, true
}

func (c *manualDeadlineTestContext) Done() <-chan struct{} {
	return c.done
}

func (c *manualDeadlineTestContext) Err() error {
	select {
	case <-c.done:
		return context.DeadlineExceeded
	default:
		return nil
	}
}

func (c *manualDeadlineTestContext) Value(any) any {
	return nil
}

func (c *manualDeadlineTestContext) expire() {
	close(c.done)
}

// TestInlineSingleGenerationEqualParentDeadlineStaysLive verifies that a child
// whose earliest deadline is the parent's own deadline shares parent
// cancellation instead of installing an independent timer at the same instant.
// A duplicated timer fires immediately for an already-due parent deadline,
// canceling the child while the parent remains live.
func TestInlineSingleGenerationEqualParentDeadlineStaysLive(t *testing.T) {
	pool := agentpool.New(agentpool.WithMaxWorkers(1), agentpool.WithTaskTimeout(5*time.Second))
	defer pool.StopAndWait()

	holder := &inlineHolder{}
	modelStarted := make(chan struct{})
	allowModelFinish := make(chan struct{})
	model := &recordingModel{generate: func(ctx context.Context, _ []llms.MessageContent, _ llms.CallOptions) (*llms.ContentResponse, error) {
		close(modelStarted)
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-allowModelFinish:
			return summaryResponse("completed while parent live"), nil
		}
	}}

	var inlineResp *llms.ContentResponse
	var inlineErr error
	var parentCtxErrAfter error
	callbackDone := make(chan struct{})
	parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent")}

	parent := NewMockAgent()
	parent.ExecuteFunc = func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
		req := newSingleGenRequest(model)
		req.Timeout = 5 * time.Second
		inlineResp, inlineErr = pool.RunSingleGeneration(ctx, req, holder.get())
		parentCtxErrAfter = ctx.Err()
		return summaryResponse("parent done"), nil
	}
	task := &inlineTestTask{
		ID:                         "parent",
		Agent:                      parent,
		History:                    &parentHistory,
		BindInlineSingleGeneration: holder.bind,
		OnComplete: func(*agentpool.AgentResult) {
			close(callbackDone)
		},
	}
	parentCtx := &manualDeadlineTestContext{
		deadline: time.Now().Add(time.Second),
		done:     make(chan struct{}),
	}
	require.NoError(t, submitInlineTestTask(pool, parentCtx, task))

	select {
	case <-modelStarted:
		select {
		case <-callbackDone:
			t.Fatal("parent completed before the inline model was released")
		default:
		}
		close(allowModelFinish)
	case <-callbackDone:
		// The old equal-deadline timer canceled the child before model execution.
	case <-time.After(2 * time.Second):
		t.Fatal("timed out waiting for the inline model or parent")
	}
	waitClosed(t, callbackDone, "parent callback")

	require.NoError(t, inlineErr, "the child must stay live while its parent is live")
	require.NotNil(t, inlineResp)
	assert.Equal(t, "completed while parent live", inlineResp.Choices[0].Content)
	assert.NoError(t, parentCtxErrAfter)
	assert.Equal(t, 1, model.callCount())
	assert.NoError(t, parentCtx.Err())
}

// Caller cancellation remains connected when its deadline is earlier.
func TestInlineSingleGenerationCallerDeadlineUsesCallerCancellation(t *testing.T) {
	t.Run("stays live while caller is live", func(t *testing.T) {
		pool := agentpool.New(agentpool.WithMaxWorkers(1), agentpool.WithTaskTimeout(5*time.Second))
		defer pool.StopAndWait()

		holder := &inlineHolder{}
		modelStarted := make(chan struct{})
		allowModelFinish := make(chan struct{})
		model := &recordingModel{generate: func(ctx context.Context, _ []llms.MessageContent, _ llms.CallOptions) (*llms.ContentResponse, error) {
			close(modelStarted)
			select {
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-allowModelFinish:
				return summaryResponse("completed while caller live"), nil
			}
		}}

		callerCtx := &manualDeadlineTestContext{
			deadline: time.Now().Add(time.Second),
			done:     make(chan struct{}),
		}
		var inlineResp *llms.ContentResponse
		var inlineErr error
		var parentCtxErrAfter error
		var callerCtxErrAfter error
		callbackDone := make(chan struct{})
		parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent")}

		parent := NewMockAgent()
		parent.ExecuteFunc = func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
			req := newSingleGenRequest(model)
			req.Timeout = 5 * time.Second
			inlineResp, inlineErr = pool.RunSingleGeneration(callerCtx, req, holder.get())
			parentCtxErrAfter = ctx.Err()
			callerCtxErrAfter = callerCtx.Err()
			return summaryResponse("parent done"), nil
		}
		task := &inlineTestTask{
			ID:                         "parent",
			Agent:                      parent,
			History:                    &parentHistory,
			BindInlineSingleGeneration: holder.bind,
			OnComplete: func(*agentpool.AgentResult) {
				close(callbackDone)
			},
		}
		require.NoError(t, submitInlineTestTask(pool, t.Context(), task))

		select {
		case <-modelStarted:
			select {
			case <-callbackDone:
				t.Fatal("parent completed before the inline model was released")
			default:
			}
			close(allowModelFinish)
		case <-callbackDone:
			// The old caller-deadline timer canceled the child before model execution.
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for the inline model or parent")
		}
		waitClosed(t, callbackDone, "parent callback")

		require.NoError(t, inlineErr, "the child must stay live while its caller is live")
		require.NotNil(t, inlineResp)
		assert.Equal(t, "completed while caller live", inlineResp.Choices[0].Content)
		assert.NoError(t, parentCtxErrAfter)
		assert.NoError(t, callerCtxErrAfter)
		assert.Equal(t, 1, model.callCount())
		assert.NoError(t, callerCtx.Err())
	})

	t.Run("cancels child when caller expires", func(t *testing.T) {
		pool := agentpool.New(agentpool.WithMaxWorkers(1), agentpool.WithTaskTimeout(5*time.Second))
		defer pool.StopAndWait()

		holder := &inlineHolder{}
		modelStarted := make(chan struct{})
		var modelCtxErr error
		model := &recordingModel{generate: func(ctx context.Context, _ []llms.MessageContent, _ llms.CallOptions) (*llms.ContentResponse, error) {
			close(modelStarted)
			<-ctx.Done()
			modelCtxErr = ctx.Err()
			return nil, ctx.Err()
		}}

		callerCtx := &manualDeadlineTestContext{
			deadline: time.Now().Add(time.Second),
			done:     make(chan struct{}),
		}
		var inlineErr error
		var parentCtxErrAfter error
		callbackDone := make(chan struct{})
		parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent")}

		parent := NewMockAgent()
		parent.ExecuteFunc = func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
			req := newSingleGenRequest(model)
			req.Timeout = 5 * time.Second
			_, inlineErr = pool.RunSingleGeneration(callerCtx, req, holder.get())
			parentCtxErrAfter = ctx.Err()
			return summaryResponse("parent done"), nil
		}
		task := &inlineTestTask{
			ID:                         "parent",
			Agent:                      parent,
			History:                    &parentHistory,
			BindInlineSingleGeneration: holder.bind,
			OnComplete: func(*agentpool.AgentResult) {
				close(callbackDone)
			},
		}
		require.NoError(t, submitInlineTestTask(pool, t.Context(), task))

		select {
		case <-modelStarted:
			select {
			case <-callbackDone:
				t.Fatal("parent completed before caller expiration")
			default:
			}
			callerCtx.expire()
		case <-callbackDone:
			t.Fatal("child expired before the manual caller context")
		case <-time.After(2 * time.Second):
			t.Fatal("timed out waiting for the inline model or parent")
		}
		waitClosed(t, callbackDone, "parent callback")

		require.ErrorIs(t, inlineErr, context.DeadlineExceeded)
		assert.ErrorIs(t, inlineErr, lightweight.ErrContextCancelled)
		assert.ErrorIs(t, modelCtxErr, context.Canceled)
		assert.NoError(t, parentCtxErrAfter)
		assert.ErrorIs(t, callerCtx.Err(), context.DeadlineExceeded)
		assert.Equal(t, 1, model.callCount())
	})
}

func TestSingleGenerationSubmittedChildTimeout(t *testing.T) {
	pool := agentpool.New(agentpool.WithMaxWorkers(1), agentpool.WithTaskTimeout(5*time.Second))

	model := &recordingModel{generate: func(ctx context.Context, _ []llms.MessageContent, _ llms.CallOptions) (*llms.ContentResponse, error) {
		<-ctx.Done()
		return nil, ctx.Err()
	}}
	ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()

	start := time.Now()
	_, err := pool.RunSingleGeneration(ctx, newSingleGenRequest(model), nil)
	elapsed := time.Since(start)

	require.ErrorIs(t, err, context.DeadlineExceeded)
	assert.Less(t, elapsed, 2*time.Second)
	pool.StopAndWait()
	stats := pool.Stats()
	assert.Equal(t, uint64(1), stats.SubmittedTasks)
	assert.Equal(t, uint64(1), stats.CompletedTasks)
	assert.Equal(t, uint64(1), stats.FailedTasks)
}

func TestInlineSingleGenerationModelPanicIsRecovered(t *testing.T) {
	pool := agentpool.New(agentpool.WithMaxWorkers(1))
	defer pool.StopAndWait()

	holder := &inlineHolder{}
	var calls atomic.Int32
	model := &recordingModel{generate: func(context.Context, []llms.MessageContent, llms.CallOptions) (*llms.ContentResponse, error) {
		if calls.Add(1) == 1 {
			panic("summary boom")
		}
		return summaryResponse("recovered"), nil
	}}

	var firstErr, secondErr error
	var secondResp *llms.ContentResponse
	callbackDone := make(chan struct{})
	parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent")}
	parent := NewMockAgent()
	parent.ExecuteFunc = func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
		_, firstErr = pool.RunSingleGeneration(ctx, newSingleGenRequest(model), holder.get())
		secondResp, secondErr = pool.RunSingleGeneration(ctx, newSingleGenRequest(model), holder.get())
		return summaryResponse("parent done"), nil
	}
	task := &inlineTestTask{
		ID:                         "parent",
		Agent:                      parent,
		History:                    &parentHistory,
		BindInlineSingleGeneration: holder.bind,
		OnComplete: func(*agentpool.AgentResult) {
			close(callbackDone)
		},
	}
	require.NoError(t, submitInlineTestTask(pool, t.Context(), task))
	waitClosed(t, callbackDone, "parent callback")

	require.Error(t, firstErr)
	assert.Contains(t, firstErr.Error(), "panicked")
	require.NoError(t, secondErr)
	require.NotNil(t, secondResp)
	assert.Equal(t, "recovered", secondResp.Choices[0].Content)
	assert.Equal(t, int32(2), calls.Load())
	stats := pool.Stats()
	assert.Equal(t, uint64(1), stats.SubmittedTasks)
	assert.Equal(t, uint64(1), stats.CompletedTasks)
	assert.Equal(t, uint64(0), stats.FailedTasks)
}

func TestSingleGenerationSubmittedModelPanicIsRecovered(t *testing.T) {
	pool := agentpool.New()
	defer pool.StopAndWait()

	model := &recordingModel{generate: func(context.Context, []llms.MessageContent, llms.CallOptions) (*llms.ContentResponse, error) {
		panic("normal boom")
	}}
	_, err := pool.RunSingleGeneration(t.Context(), newSingleGenRequest(model), nil)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "panicked")
	stats := pool.Stats()
	assert.Equal(t, uint64(1), stats.SubmittedTasks)
	assert.Equal(t, uint64(1), stats.CompletedTasks)
	assert.Equal(t, uint64(1), stats.FailedTasks)
}

func TestSingleGenerationIndependentCallersUseBoundedSubmission(t *testing.T) {
	const callers = 2

	pool := agentpool.New(agentpool.WithMaxWorkers(callers))
	defer pool.StopAndWait()

	var ready sync.WaitGroup
	ready.Add(callers)
	allReady := make(chan struct{})
	go func() {
		ready.Wait()
		close(allReady)
	}()

	model := &recordingModel{generate: func(ctx context.Context, _ []llms.MessageContent, _ llms.CallOptions) (*llms.ContentResponse, error) {
		ready.Done()
		select {
		case <-allReady:
			return summaryResponse("independent"), nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}}

	respCh := make(chan *llms.ContentResponse, callers)
	errCh := make(chan error, callers)
	var callersDone sync.WaitGroup
	for i := range callers {
		i := i
		callersDone.Add(1)
		go func() {
			defer callersDone.Done()
			ctx := requeststate.SetRequestIDInContext(t.Context(), fmt.Sprintf("req_%d_1700000000000000000", i+1))
			resp, err := pool.RunSingleGeneration(ctx, newSingleGenRequest(model, llms.WithModel("summary-model")), nil)
			errCh <- err
			respCh <- resp
		}()
	}
	finished := make(chan struct{})
	go func() {
		callersDone.Wait()
		close(finished)
	}()
	waitClosed(t, finished, "independent callers")

	for range callers {
		require.NoError(t, waitFor(t, errCh, "caller error"))
		resp := waitFor(t, respCh, "caller response")
		require.NotNil(t, resp)
		assert.Equal(t, "independent", resp.Choices[0].Content)
	}

	requests := model.allRequests()
	require.Len(t, requests, callers)
	seen := make(map[string]bool, callers)
	for _, req := range requests {
		seen[req.requestID] = true
		assert.Equal(t, "summary-model", req.options.Model)
	}
	assert.True(t, seen["req_1_1700000000000000000"])
	assert.True(t, seen["req_2_1700000000000000000"])
	stats := pool.Stats()
	assert.Equal(t, uint64(callers), stats.SubmittedTasks)
	assert.Equal(t, uint64(callers), stats.CompletedTasks)
	assert.Equal(t, uint64(0), stats.FailedTasks)
}

func TestSingleGenerationSubmittedPoolFullAndStoppedErrors(t *testing.T) {
	pool := agentpool.New(
		agentpool.WithMaxWorkers(1),
		agentpool.WithQueueSize(1),
		agentpool.WithNonBlocking(true),
	)
	started := make(chan struct{})
	release := make(chan struct{})
	blockerHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "blocker")}
	blocker := NewMockAgent()
	blocker.ExecuteFunc = func(context.Context, *[]llms.MessageContent, ...llms.CallOption) (*llms.ContentResponse, error) {
		close(started)
		<-release
		return summaryResponse("blocker"), nil
	}
	require.NoError(t, submitInlineTestTask(pool, t.Context(), &inlineTestTask{Agent: blocker, History: &blockerHistory}))
	waitClosed(t, started, "blocker start")

	queuedHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "queued")}
	require.NoError(t, submitInlineTestTask(pool, t.Context(), &inlineTestTask{Agent: NewMockAgent(), History: &queuedHistory}))

	model := &recordingModel{}
	_, err := pool.RunSingleGeneration(t.Context(), newSingleGenRequest(model), nil)
	require.ErrorIs(t, err, agentpool.ErrPoolFull)

	close(release)
	pool.StopAndWait()
	assert.Equal(t, 0, model.callCount())

	_, err = pool.RunSingleGeneration(t.Context(), newSingleGenRequest(model), nil)
	require.ErrorIs(t, err, agentpool.ErrPoolStopped)
	assert.NotErrorIs(t, err, context.Canceled)
	assert.NotErrorIs(t, err, agentpool.ErrPoolFull)

	live := agentpool.New(agentpool.WithMaxWorkers(1))
	defer live.StopAndWait()
	canceled, cancel := context.WithCancel(t.Context())
	cancel()
	_, err = live.RunSingleGeneration(canceled, newSingleGenRequest(model), nil)
	require.ErrorIs(t, err, context.Canceled)
	assert.NotErrorIs(t, err, agentpool.ErrPoolStopped)
	assert.NotErrorIs(t, err, agentpool.ErrPoolFull)
}

func TestSingleGenerationRequestValidation(t *testing.T) {
	pool := agentpool.New(agentpool.WithMaxWorkers(1))
	defer pool.StopAndWait()

	model := &recordingModel{}
	toolsReq := newSingleGenRequest(model, llms.WithTools([]llms.Tool{{Type: "function"}}))
	missingModelReq := agentpool.SingleGenerationRequest{
		Messages: []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "x")},
	}

	_, err := pool.RunSingleGeneration(t.Context(), missingModelReq, nil)
	require.ErrorIs(t, err, agentpool.ErrInvalidSingleGeneration)
	_, err = pool.RunSingleGeneration(t.Context(), toolsReq, nil)
	require.ErrorIs(t, err, agentpool.ErrInvalidSingleGeneration)
	assert.Equal(t, 0, model.callCount())

	holder := &inlineHolder{}
	var inlineMissingModelErr, inlineToolsErr error
	callbackDone := make(chan struct{})
	parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent")}
	parent := NewMockAgent()
	parent.ExecuteFunc = func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
		_, inlineMissingModelErr = pool.RunSingleGeneration(ctx, missingModelReq, holder.get())
		_, inlineToolsErr = pool.RunSingleGeneration(ctx, toolsReq, holder.get())
		return summaryResponse("parent done"), nil
	}
	task := &inlineTestTask{
		ID:                         "parent",
		Agent:                      parent,
		History:                    &parentHistory,
		BindInlineSingleGeneration: holder.bind,
		OnComplete: func(*agentpool.AgentResult) {
			close(callbackDone)
		},
	}
	require.NoError(t, submitInlineTestTask(pool, t.Context(), task))
	waitClosed(t, callbackDone, "parent callback")

	require.ErrorIs(t, inlineMissingModelErr, agentpool.ErrInvalidSingleGeneration)
	require.ErrorIs(t, inlineToolsErr, agentpool.ErrInvalidSingleGeneration)
	assert.Equal(t, 0, model.callCount())
	stats := pool.Stats()
	assert.Equal(t, uint64(1), stats.SubmittedTasks)
	assert.Equal(t, uint64(1), stats.CompletedTasks)
}

func TestInlineSingleGenerationSkipsContextStatusAndToolExecution(t *testing.T) {
	pool := agentpool.New(agentpool.WithMaxWorkers(1))
	defer pool.StopAndWait()

	tracker := contextstatus.New(100000, contextstatus.InjectOn)
	callerCtx := contextstatus.Bind(t.Context(), tracker)

	model := &recordingModel{generate: func(context.Context, []llms.MessageContent, llms.CallOptions) (*llms.ContentResponse, error) {
		return &llms.ContentResponse{Choices: []*llms.ContentChoice{{
			Content:        "summary",
			GenerationInfo: map[string]any{"TotalTokens": int64(99000)},
			ToolCalls: []llms.ToolCall{{
				ID:           "call_1",
				Type:         "function",
				FunctionCall: &llms.FunctionCall{Name: "probe", Arguments: "{}"},
			}},
		}}}, nil
	}}

	holder := &inlineHolder{}
	parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent history")}
	before := slices.Clone(parentHistory)
	var inlineResp *llms.ContentResponse
	var inlineErr error
	callbackDone := make(chan struct{})
	parent := NewMockAgent()
	parent.ExecuteFunc = func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
		inlineResp, inlineErr = pool.RunSingleGeneration(ctx, newSingleGenRequest(model), holder.get())
		return summaryResponse("parent done"), nil
	}
	task := &inlineTestTask{
		ID:                         "parent",
		Agent:                      parent,
		History:                    &parentHistory,
		BindInlineSingleGeneration: holder.bind,
		OnComplete: func(*agentpool.AgentResult) {
			close(callbackDone)
		},
	}
	require.NoError(t, submitInlineTestTask(pool, callerCtx, task))
	waitClosed(t, callbackDone, "parent callback")

	require.NoError(t, inlineErr)
	require.NotNil(t, inlineResp)
	assert.Equal(t, "summary", inlineResp.Choices[0].Content)
	require.Len(t, inlineResp.Choices[0].ToolCalls, 1, "single generation must not append synthetic status calls")
	assert.Equal(t, before, parentHistory[:len(before)])
	assert.Equal(t, 1, model.callCount(), "a tool-call response must not trigger a tool loop or compaction call")

	snap := tracker.Snapshot()
	assert.Equal(t, uint64(0), snap.Seq, "single generation must not observe parent context status")
	assert.False(t, snap.WatermarkSet)
	assert.False(t, snap.UtilizationValid)

	// The submitted path also leaves the bound tracker untouched.
	_, err := pool.RunSingleGeneration(callerCtx, newSingleGenRequest(model), nil)
	require.NoError(t, err)
	snap = tracker.Snapshot()
	assert.Equal(t, uint64(0), snap.Seq)
	assert.False(t, snap.WatermarkSet)
}

func TestSingleGenerationPrivateMessagesAndCanceledWaiter(t *testing.T) {
	t.Run("inline model mutation stays on cloned messages", func(t *testing.T) {
		pool := agentpool.New(agentpool.WithMaxWorkers(1))
		defer pool.StopAndWait()

		holder := &inlineHolder{}
		model := &recordingModel{generate: func(_ context.Context, messages []llms.MessageContent, _ llms.CallOptions) (*llms.ContentResponse, error) {
			messages[0].Parts[0] = llms.TextContent{Text: "mutated part"}
			messages[0] = llms.TextParts(llms.ChatMessageTypeHuman, "mutated by child model")
			return summaryResponse("summary"), nil
		}}
		req := newSingleGenRequest(model)
		parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent history")}
		beforeParent := slices.Clone(parentHistory)
		callbackDone := make(chan struct{})
		var inlineErr error
		parent := NewMockAgent()
		parent.ExecuteFunc = func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
			_, inlineErr = pool.RunSingleGeneration(ctx, req, holder.get())
			return summaryResponse("parent done"), nil
		}
		task := &inlineTestTask{
			ID:                         "parent",
			Agent:                      parent,
			History:                    &parentHistory,
			BindInlineSingleGeneration: holder.bind,
			OnComplete: func(*agentpool.AgentResult) {
				close(callbackDone)
			},
		}
		require.NoError(t, submitInlineTestTask(pool, t.Context(), task))
		waitClosed(t, callbackDone, "parent callback")

		require.NoError(t, inlineErr)
		assert.Equal(t, "Summarize the transcript.", textPartOf(req.Messages[0]))
		assert.Equal(t, beforeParent, parentHistory[:len(beforeParent)])
	})

	t.Run("canceled waiter owns detached inputs until task returns", func(t *testing.T) {
		pool := agentpool.New(agentpool.WithMaxWorkers(1))

		started := make(chan struct{})
		finish := make(chan struct{})
		model := &recordingModel{generate: func(_ context.Context, messages []llms.MessageContent, _ llms.CallOptions) (*llms.ContentResponse, error) {
			close(started)
			<-finish
			messages[0] = llms.TextParts(llms.ChatMessageTypeHuman, "late child mutation")
			return summaryResponse("late"), nil
		}}

		ctx, cancel := context.WithCancel(t.Context())
		req := newSingleGenRequest(model)
		type callResult struct {
			resp *llms.ContentResponse
			err  error
		}
		resultCh := make(chan callResult, 1)
		go func() {
			resp, err := pool.RunSingleGeneration(ctx, req, nil)
			resultCh <- callResult{resp: resp, err: err}
		}()
		waitClosed(t, started, "submitted model start")
		cancel()
		first := waitFor(t, resultCh, "canceled waiter return")
		require.ErrorIs(t, first.err, context.Canceled)
		assert.Nil(t, first.resp, "canceled waiter must not publish a late result")

		close(finish)
		pool.StopAndWait()

		assert.Equal(t, "Summarize the transcript.", textPartOf(req.Messages[0]), "late child result must not mutate request inputs")
		stats := pool.Stats()
		assert.Equal(t, uint64(1), stats.SubmittedTasks)
		assert.Equal(t, uint64(1), stats.CompletedTasks)
		assert.Equal(t, uint64(1), stats.FailedTasks)
	})

	t.Run("late inline result after parent cancellation does not mutate history", func(t *testing.T) {
		pool := agentpool.New(agentpool.WithMaxWorkers(1))
		defer pool.StopAndWait()

		holder := &inlineHolder{}
		modelStarted := make(chan struct{})
		finish := make(chan struct{})
		model := &recordingModel{generate: func(_ context.Context, messages []llms.MessageContent, _ llms.CallOptions) (*llms.ContentResponse, error) {
			close(modelStarted)
			<-finish
			messages[0] = llms.TextParts(llms.ChatMessageTypeHuman, "late inline mutation")
			return summaryResponse("late inline"), nil
		}}
		req := newSingleGenRequest(model)
		parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent history")}
		before := slices.Clone(parentHistory)
		var inlineResp *llms.ContentResponse
		var inlineErr error
		callbackDone := make(chan struct{})
		parent := NewMockAgent()
		parent.ExecuteFunc = func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
			inlineResp, inlineErr = pool.RunSingleGeneration(ctx, req, holder.get())
			return summaryResponse("parent done"), nil
		}
		task := &inlineTestTask{
			ID:                         "parent",
			Agent:                      parent,
			History:                    &parentHistory,
			BindInlineSingleGeneration: holder.bind,
			OnComplete: func(*agentpool.AgentResult) {
				close(callbackDone)
			},
		}

		callerCtx, cancel := context.WithCancel(t.Context())
		require.NoError(t, submitInlineTestTask(pool, callerCtx, task))
		waitClosed(t, modelStarted, "inline model start")
		cancel()
		close(finish)
		waitClosed(t, callbackDone, "parent callback")

		require.ErrorIs(t, inlineErr, context.Canceled)
		assert.Nil(t, inlineResp, "canceled parent must not publish a late child result")
		assert.Equal(t, "Summarize the transcript.", textPartOf(req.Messages[0]))
		assert.Equal(t, before, parentHistory[:len(before)])
	})
}

// inlineTestCompactor keeps the legacy scenario bodies inside a real hook.
type inlineTestCompactor struct {
	agent agentpool.Agent
	bind  func(*agentpool.InlineSingleGeneration)
}

func (c *inlineTestCompactor) BeforeRequest(context.Context, *[]llms.MessageContent) error {
	return nil
}
func (c *inlineTestCompactor) ObserveResponse(context.Context, lightweight.ResponseObservation) error {
	return nil
}
func (c *inlineTestCompactor) BeforeRequestWithSingleGeneration(ctx context.Context, history *[]llms.MessageContent, operation lightweight.SingleGenerationOperation) error {
	c.bind(operation.(*agentpool.InlineSingleGeneration))
	_, err := c.agent.Execute(ctx, history)
	return err
}
func prepareInlineTestTask(task *inlineTestTask) *agentpool.AgentTask {
	if task.BindInlineSingleGeneration == nil {
		return &agentpool.AgentTask{ID: task.ID, Agent: task.Agent, History: task.History, LLMOptions: task.LLMOptions, Timeout: task.Timeout, OnComplete: task.OnComplete}
	}
	task.Agent = lightweight.New(&recordingModel{}, nil, lightweight.WithSessionCompactor(&inlineTestCompactor{agent: task.Agent, bind: task.BindInlineSingleGeneration}))
	return &agentpool.AgentTask{ID: task.ID, Agent: task.Agent, History: task.History, LLMOptions: task.LLMOptions, Timeout: task.Timeout, OnComplete: task.OnComplete}
}
func submitInlineTestTask(pool *agentpool.AgentPool, ctx context.Context, task *inlineTestTask) error {
	return pool.Submit(ctx, prepareInlineTestTask(task))
}
func submitInlineTestGroup(pool *agentpool.AgentPool, ctx context.Context, tasks []*inlineTestTask) error {
	prepared := make([]*agentpool.AgentTask, len(tasks))
	for i, task := range tasks {
		prepared[i] = prepareInlineTestTask(task)
	}
	return pool.SubmitGroup(ctx, prepared)
}

type inlineTestTask struct {
	ID                         string
	Agent                      agentpool.Agent
	History                    *[]llms.MessageContent
	LLMOptions                 []llms.CallOption
	Timeout                    time.Duration
	OnComplete                 func(*agentpool.AgentResult)
	BindInlineSingleGeneration func(*agentpool.InlineSingleGeneration)
}
