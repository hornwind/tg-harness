package orchestrator

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/adrianbrad/queue"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// observeLogs swaps the logging singleton's zap core for an observer;
// restored on cleanup.
func observeLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, obs := observer.New(zapcore.DebugLevel)
	g := logging.GetLogger()
	orig := g.SugaredLogger
	g.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() { g.SugaredLogger = orig })
	return obs
}

// runLLM is a scripted session LLM: sequential responses, optional error,
// panic, or a block-until-canceled mode. It records the option set of every
// GenerateContent call so option pins can materialize them.
type runLLM struct {
	mu           sync.Mutex
	responses    []*llms.ContentResponse
	calls        int
	err          error
	panicOn      bool
	block        bool
	capturedOpts [][]llms.CallOption
	sent         [][]llms.MessageContent
}

func (m *runLLM) GenerateContent(ctx context.Context, messages []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	m.mu.Lock()
	m.calls++
	call := m.calls
	m.sent = append(m.sent, append([]llms.MessageContent(nil), messages...))
	responses := m.responses
	err, panicOn, block := m.err, m.panicOn, m.block
	m.capturedOpts = append(m.capturedOpts, options)
	m.mu.Unlock()

	if panicOn && call == 1 {
		panic("session-llm-boom")
	}
	if block {
		<-ctx.Done()
		return nil, ctx.Err()
	}
	if err != nil {
		return nil, err
	}
	if call <= len(responses) {
		return responses[call-1], nil
	}
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "ran out of script"}}}, nil
}

func (m *runLLM) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	resp, err := m.GenerateContent(ctx, []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, prompt)}, options...)
	if err != nil {
		return "", err
	}
	if len(resp.Choices) == 0 {
		return "", nil
	}
	return resp.Choices[0].Content, nil
}

// optSets returns a copy of the recorded per-call option sets.
func (m *runLLM) optSets() [][]llms.CallOption {
	m.mu.Lock()
	defer m.mu.Unlock()
	return append([][]llms.CallOption(nil), m.capturedOpts...)
}

func (m *runLLM) sentMessages() [][]llms.MessageContent {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([][]llms.MessageContent, len(m.sent))
	for i, msgs := range m.sent {
		out[i] = append([]llms.MessageContent(nil), msgs...)
	}
	return out
}

// runBackend is a fake session backend. An unset thinkingMode reports a
// fixed non-default mode so option pins can tell a backend-derived value
// from any hardcoded literal.
type runBackend struct {
	llm          llms.Model
	ctxLen       int
	name         string
	thinkingMode llms.ThinkingMode
	maxTokens    int
	coreBackend  *core.Backend
}

func (b runBackend) GetLLM() llms.Model    { return b.llm }
func (b runBackend) GetContextLength() int { return b.ctxLen }
func (b runBackend) GetName() string       { return b.name }
func (b runBackend) GetThinkingMode() llms.ThinkingMode {
	if b.thinkingMode == "" {
		return llms.ThinkingModeMedium
	}
	return b.thinkingMode
}
func (b runBackend) GetMaxTokens() int          { return b.maxTokens }
func (b runBackend) CoreBackend() *core.Backend { return b.coreBackend }

// envelope is one captured terminal delivery.
type envelope struct {
	carriage  *models.Carriage
	toOutputs bool
}

// envelopeRecorder captures deliveries and can simulate full queues.
type envelopeRecorder struct {
	mu             sync.Mutex
	got            []envelope
	inputFullFor   int // first N Inputs offers return ErrQueueIsFull
	outputsFull    bool
	inputsOffered  int
	outputsOffered int
}

func (r *envelopeRecorder) offer(chatID int64, c *models.Carriage, toOutputs bool) error {
	r.mu.Lock()
	defer r.mu.Unlock()
	if toOutputs {
		r.outputsOffered++
		if r.outputsFull {
			return queue.ErrQueueIsFull
		}
	} else {
		r.inputsOffered++
		if r.inputsOffered <= r.inputFullFor {
			return queue.ErrQueueIsFull
		}
	}
	r.got = append(r.got, envelope{carriage: c, toOutputs: toOutputs})
	return nil
}

func (r *envelopeRecorder) all() []envelope {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]envelope(nil), r.got...)
}

// capturingBridge records the exclusion list the run loop passes.
type capturingBridge struct {
	*mockBridge
	mu        sync.Mutex
	exclusion []string
	schemas   []llms.Tool
}

func (b *capturingBridge) GetFilteredToolSchemas(excludeTools ...string) []llms.Tool {
	b.mu.Lock()
	b.exclusion = append([]string(nil), excludeTools...)
	b.mu.Unlock()
	return b.schemas
}

// runHarness assembles a Tool with all seams pointed at fakes and a config
// with compaction disabled unless overridden.
type runHarness struct {
	tool   *Tool
	llm    *runLLM
	bridge *capturingBridge
	rec    *envelopeRecorder
	chatID int64
}

func newRunHarness(t *testing.T, chatID int64, llm *runLLM) *runHarness {
	t.Helper()

	rec := &envelopeRecorder{}
	bridge := &capturingBridge{
		mockBridge: &mockBridge{results: make(map[string]any)},
		schemas: []llms.Tool{
			{Type: "function", Function: &llms.FunctionDefinition{Name: "delegate_task"}},
			{Type: "function", Function: &llms.FunctionDefinition{Name: "read_text_file"}},
		},
	}

	cfg := config.DefaultOrchestratorConfig()
	cfg.Compaction.Enabled = false
	cfg.MaxIterations = 10
	prev := config.GetConfig()
	config.SetConfig(&config.Config{Orchestrator: cfg, DelegateTask: config.DefaultDelegateTaskConfig()})
	t.Cleanup(func() { config.SetConfig(prev) })

	tool := NewTool(bridge)
	tool.offerCarriage = rec.offer
	tool.resolveBackend = func(core.AgentBackendOptions) (sessionBackend, error) {
		return runBackend{llm: llm, ctxLen: 100000, name: "test-backend"}, nil
	}
	tool.deliveryBackoff = time.Millisecond
	t.Cleanup(tool.Stop)

	return &runHarness{tool: tool, llm: llm, bridge: bridge, rec: rec, chatID: chatID}
}

// waitEnvelopes waits for an envelope with a generous deadline.
func waitEnvelopes(t *testing.T, rec *envelopeRecorder) []envelope {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for time.Since(deadline) < 0 {
		if got := rec.all(); len(got) >= 1 {
			return got
		}
		time.Sleep(2 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for an envelope, got %d", len(rec.all()))
	return nil
}

func delegateRound(calls ...llms.ToolCall) *llms.ContentResponse {
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{ToolCalls: calls}},
	}
}

func finalAnswer(text string) *llms.ContentResponse {
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{Content: text}},
	}
}

// TestRunLoop_HappyPath: ack, parallel delegate_task fan-out round, exactly
// one success envelope on the chat inputs as MsgTypeReply.
func TestRunLoop_HappyPath(t *testing.T) {
	const chatID int64 = 201
	leaf := newRecordingBackend(t, config.ModelConfig{
		Name:           "orchestrator-fanout-leaf",
		Model:          "fanout-leaf",
		Purpose:        models.ModelPurposeAgent,
		ContextLength:  100000,
		RequestTimeout: "5s",
	}, "LEAF-RESULT")
	llm := &runLLM{responses: []*llms.ContentResponse{
		delegateRound(
			llms.ToolCall{ID: "d1", FunctionCall: &llms.FunctionCall{Name: "delegate_task", Arguments: `{"prompt": "a"}`}},
			llms.ToolCall{ID: "d2", FunctionCall: &llms.FunctionCall{Name: "delegate_task", Arguments: `{"prompt": "b"}`}},
		),
		finalAnswer("FINAL-ANSWER"),
	}}
	h := newRunHarness(t, chatID, llm)

	beforeSessions := sumOrchestratorSessions(t)
	beforeSuccess := sessionTupleValue("201", "success")

	ack, err := h.tool.Call(controlCtx(t, chatID), `{"prompt": "orchestrate the report"}`)
	require.NoError(t, err)
	assert.Contains(t, ack, "orch_", "the ack carries the session key")
	assert.Contains(t, ack, "delivered", "the ack states async delivery")

	envs := waitEnvelopes(t, h.rec)
	require.Len(t, h.rec.all(), 1, "exactly one terminal envelope")
	c := envs[0].carriage
	assert.False(t, envs[0].toOutputs, "delivered to the chat inputs queue")
	assert.Equal(t, chatID, c.ChatID)
	assert.Equal(t, models.MsgTypeReply, c.MsgType)
	assert.Equal(t, "FINAL-ANSWER", c.Msg.Text)
	assert.Equal(t, orchestratorUsername, c.Msg.Username)
	_, err = time.Parse(time.RFC1123Z, c.Msg.Timestamp)
	require.NoError(t, err, "terminal envelope timestamp must be RFC1123Z")

	require.Len(t, leaf.captured(), 2)
	assert.Zero(t, h.bridge.forwarded(), "delegation must not fall through to the unbound registry")
	require.Len(t, llm.sentMessages(), 2)
	assert.Equal(t, 2, strings.Count(orchestratorMessageTexts(llm.sentMessages()[1]), "LEAF-RESULT"))

	require.Eventually(t, func() bool {
		_, found := h.tool.get(chatID)
		return !found
	}, 2*time.Second, 5*time.Millisecond, "session must leave the in-flight map after completion")

	// The semaphore slot is free again.
	entry, ok := h.tool.tryAcquire(chatID)
	require.True(t, ok)
	h.tool.release(entry)

	// Natural completion records exactly one success outcome.
	assert.Equal(t, beforeSuccess+1, sessionTupleValue("201", "success"),
		"one completed session must be exactly one success increment")
	assert.Equal(t, beforeSessions+1, sumOrchestratorSessions(t),
		"exactly one outcome increment per session")
}

func TestRunLoop_NestedDelegationRetainsSessionRestrictions(t *testing.T) {
	const chatID int64 = 220
	const firstLeaf = "FIRST-LEAF"
	const fork = `{"prompt":"FORK-ATTEMPT","fork_context":true}`
	const conflicting = `{"prompt":"FORK-ATTEMPT","fork_context":true,"FORK_CONTEXT":false}`
	const reversed = `{"prompt":"FORK-ATTEMPT","FORK_CONTEXT":false,"fork_context":true}`
	const duplicate = `{"prompt":"FORK-ATTEMPT","fork_context":true,"fork_context":false}`
	var requestsMu sync.Mutex
	var requests []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, "read failed", http.StatusBadRequest)
			return
		}
		requestsMu.Lock()
		requests = append(requests, string(body))
		requestsMu.Unlock()
		var request struct {
			Messages []struct {
				Role    string `json:"role"`
				Content string `json:"content"`
			} `json:"messages"`
		}
		if err := json.Unmarshal(body, &request); err != nil || len(request.Messages) == 0 {
			http.Error(w, "invalid messages", http.StatusBadRequest)
			return
		}
		last := request.Messages[len(request.Messages)-1]
		w.Header().Set("Content-Type", "application/json")
		if last.Role == "user" && last.Content == firstLeaf {
			_, _ = fmt.Fprintf(w, `{"choices":[{"index":0,"message":{"role":"assistant","tool_calls":[
				{"id":"child-fork","type":"function","function":{"name":"delegate_task","arguments":%q}},
				{"id":"child-conflict","type":"function","function":{"name":"delegate_task","arguments":%q}},
				{"id":"child-reversed","type":"function","function":{"name":"delegate_task","arguments":%q}},
				{"id":"child-duplicate","type":"function","function":{"name":"delegate_task","arguments":%q}},
				{"id":"child-isolated","type":"function","function":{"name":"delegate_task","arguments":"{\"prompt\":\"ISOLATED-GRANDCHILD\"}"}}
				]},"finish_reason":"tool_calls"}]}`, fork, conflicting, reversed, duplicate)
			return
		}
		_, _ = io.WriteString(w, `{"choices":[{"index":0,"message":{"role":"assistant","content":"LEAF-RESULT"},"finish_reason":"stop"}]}`)
	}))
	t.Cleanup(server.Close)
	cfg := config.ModelConfig{Name: "orchestrator-quota-leaf", Model: "quota-leaf", URL: server.URL, APIKey: "test-key", ContextLength: 100000, RequestTimeout: "5s"}
	client, err := openai.New(openai.WithModel(cfg.Model), openai.WithBaseURL(cfg.URL), openai.WithToken(cfg.APIKey))
	require.NoError(t, err)
	registry := core.GetBackendRegistry()
	require.NoError(t, registry.RegisterBackend(cfg.Name, cfg, true, models.ModelPurposeAgent, client))
	t.Cleanup(func() { require.NoError(t, registry.RemoveBackend(cfg.Name)) })
	backend, err := registry.GetBackend(cfg.Name)
	require.NoError(t, err)

	llm := &runLLM{responses: []*llms.ContentResponse{
		delegateRound(
			delegateCall("parent-fork", fork),
			delegateCall("parent-conflict", conflicting),
			delegateCall("parent-reversed", reversed),
		),
		delegateRound(delegateCall("parent-first", `{"prompt":"FIRST-LEAF"}`)),
		delegateRound(delegateCall("parent-second", `{"prompt":"SECOND-LEAF"}`)),
		finalAnswer("FINAL-ANSWER"),
	}}
	h := newRunHarness(t, chatID, llm)
	var session *Session
	h.tool.resolveBackend = func(core.AgentBackendOptions) (sessionBackend, error) {
		session, _ = h.tool.get(chatID)
		return runBackend{llm: llm, ctxLen: 100000, name: cfg.Name, coreBackend: backend}, nil
	}
	settings := *config.GetConfig()
	settings.DelegateTask.MaxDepth = 2
	settings.Orchestrator.MaxSubagents = 1
	config.SetConfig(&settings)
	pool := agentpool.GetManager().Pool()
	before := pool.Stats().SubmittedTasks
	_, err = h.tool.Call(controlCtx(t, chatID), `{"prompt":"orchestrator objective"}`)
	require.NoError(t, err)
	envelopes := waitEnvelopes(t, h.rec)
	require.Equal(t, "FINAL-ANSWER", envelopes[0].carriage.Msg.Text)

	require.NotNil(t, session)
	snapshot := session.dispatches.snapshot(session.Key, session.StartedAt)
	require.Len(t, snapshot.Entries, 1)
	assert.Equal(t, "parent-first", snapshot.Entries[0].ToolCallID)
	assert.Equal(t, 1, snapshot.Done)

	sent := llm.sentMessages()
	require.Len(t, sent, 4)
	firstRound := orchestratorMessageTexts(sent[1])
	assert.Equal(t, 1, strings.Count(firstRound, "fork_context is disabled during orchestration"))
	assert.Equal(t, 2, strings.Count(firstRound, `use the exact argument name "fork_context"`))
	assert.Contains(t, orchestratorMessageTexts(sent[2]), "LEAF-RESULT")
	assert.Contains(t, orchestratorMessageTexts(sent[3]), "allows at most 1 delegate_task dispatches")
	assert.Equal(t, before+1, pool.Stats().SubmittedTasks)
	requestsMu.Lock()
	defer requestsMu.Unlock()
	require.Len(t, requests, 2, "only the first isolated leaf and its continuation may reach the backend")
	assert.NotContains(t, requests[0], "orchestrator objective")
	assert.Contains(t, requests[1], "fork_context is disabled during orchestration")
	assert.Equal(t, 2, strings.Count(requests[1], `use the exact argument name \"fork_context\"`))
	assert.Contains(t, requests[1], "duplicate")
	assert.Contains(t, requests[1], "allows at most 1 delegate_task dispatches")
	assert.Zero(t, h.bridge.forwarded())
}

func TestRunLoop_DelegationDepthRefusalDoesNotConsumeQuota(t *testing.T) {
	const chatID int64 = 221
	llm := &runLLM{responses: []*llms.ContentResponse{
		delegateRound(delegateCall("first", `{"prompt":"first isolated task"}`)),
		delegateRound(delegateCall("second", `{"prompt":"second isolated task"}`)),
		finalAnswer("FINAL-ANSWER"),
	}}
	h := newRunHarness(t, chatID, llm)
	settings := *config.GetConfig()
	settings.DelegateTask.MaxDepth = 0
	settings.Orchestrator.MaxSubagents = 1
	config.SetConfig(&settings)

	entry, ok := h.tool.tryAcquire(chatID)
	require.True(t, ok)
	ctx, cancel := newSessionContext(chatID)
	s := &Session{
		Key: newSessionKey(chatID), ChatID: chatID, cancel: cancel, StartedAt: time.Now(),
		dispatches: newDispatchRegistry(settings.Orchestrator.MaxSubagents), semEntry: entry,
	}
	pool := agentpool.GetManager().Pool()
	before := pool.Stats().SubmittedTasks
	h.tool.runSession(ctx, s, "orchestrator objective", settings.Orchestrator)
	require.Equal(t, "FINAL-ANSWER", waitEnvelopes(t, h.rec)[0].carriage.Msg.Text)

	sent := llm.sentMessages()
	require.Len(t, sent, 3)
	assert.Equal(t, 2, strings.Count(orchestratorMessageTexts(sent[2]), "configured delegation depth limit; continue locally"))
	assert.Empty(t, s.dispatches.snapshot(s.Key, s.StartedAt).Entries)
	assert.Equal(t, before, pool.Stats().SubmittedTasks)
	assert.Zero(t, h.bridge.forwarded())
}

// TestRunLoop_LLMOpts_CarryBackendThinkingMode pins the session option set:
// every GenerateContent call the session makes carries exactly one
// thinking-mode option, equal to the resolved backend's configured mode.
// Options are opaque functions, so each one is applied to a fresh holder in
// isolation; only the mode option materializes the backend's non-default
// mode (budget and return-thinking options seed the provider-default mode
// instead, and tools options carry no thinking config at all).
func TestRunLoop_LLMOpts_CarryBackendThinkingMode(t *testing.T) {
	const chatID int64 = 222
	llm := &runLLM{responses: []*llms.ContentResponse{
		orchestratorToolCallFor("p1", "read_text_file"),
		finalAnswer("FINAL-ANSWER"),
	}}
	h := newRunHarness(t, chatID, llm)

	_, err := h.tool.Call(controlCtx(t, chatID), `{"prompt": "orchestrate the report"}`)
	require.NoError(t, err)
	waitEnvelopes(t, h.rec)

	want := runBackend{}.GetThinkingMode()
	for i, opts := range llm.optSets() {
		modeOpts := 0
		for _, opt := range opts {
			holder := &llms.CallOptions{}
			opt(holder)
			if cfg := llms.GetThinkingConfig(holder); cfg != nil && cfg.Mode == want {
				modeOpts++
			}
		}
		assert.Equal(t, 1, modeOpts, "call %d must carry exactly one mode option equal to the backend's mode", i)
	}
}

// TestRunLoop_SemaphoreDecline: a second Call while a session is active
// returns a non-error decline naming the active session.
func TestRunLoop_SemaphoreDecline(t *testing.T) {
	const chatID int64 = 202
	llm := &runLLM{block: true}
	h := newRunHarness(t, chatID, llm)

	ack, err := h.tool.Call(controlCtx(t, chatID), `{"prompt": "long work"}`)
	require.NoError(t, err)
	assert.Contains(t, ack, "orch_")

	active, found := h.tool.get(chatID)
	require.True(t, found)

	decline, err := h.tool.Call(controlCtx(t, chatID), `{"prompt": "more work"}`)
	require.NoError(t, err, "the decline is a non-error result")
	assert.Contains(t, decline, active.Key, "the decline names the active session")
	assert.Contains(t, decline, "orchestrator_stop")

	// Unblock the session and let it deliver its stopped envelope.
	active.cancel()
	waitEnvelopes(t, h.rec)
}

// TestRunLoop_MissingChatID: no chat in request state -> actionable error,
// no session created.
func TestRunLoop_MissingChatID(t *testing.T) {
	h := newRunHarness(t, 203, &runLLM{})

	out, err := h.tool.Call(t.Context(), `{"prompt": "p"}`)
	require.Error(t, err)
	assert.Empty(t, out)
	assert.Contains(t, err.Error(), "no chat ID in the request state")

	_, found := h.tool.get(203)
	assert.False(t, found)
}

func TestRunLoop_InputValidation(t *testing.T) {
	h := newRunHarness(t, 204, &runLLM{})

	_, err := h.tool.Call(controlCtx(t, 204), "not json")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "not valid JSON")

	_, err = h.tool.Call(controlCtx(t, 204), `{"prompt": ""}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "prompt is required")

	require.NoError(t, h.tool.ValidateParameters(map[string]any{"prompt": "x"}))
}

// TestRunLoop_FailureEnvelope: an erroring backend yields exactly one
// failure envelope.
func TestRunLoop_FailureEnvelope(t *testing.T) {
	const chatID int64 = 205
	llm := &runLLM{err: errors.New("provider exploded mid-run SECRET-ERROR-CANARY")}
	h := newRunHarness(t, chatID, llm)

	_, err := h.tool.Call(controlCtx(t, chatID), `{"prompt": "p"}`)
	require.NoError(t, err)

	envs := waitEnvelopes(t, h.rec)
	require.Len(t, h.rec.all(), 1)
	assert.Contains(t, envs[0].carriage.Msg.Text, "failed")
	assert.NotContains(t, envs[0].carriage.Msg.Text, "provider exploded")
	assert.NotContains(t, envs[0].carriage.Msg.Text, "SECRET-ERROR-CANARY")
}

// TestRunLoop_StoppedEnvelope: canceling the session context mid-run
// (as orchestrator_stop would) yields exactly one stopped envelope.
func TestRunLoop_StoppedEnvelope(t *testing.T) {
	const chatID int64 = 206
	llm := &runLLM{block: true}
	h := newRunHarness(t, chatID, llm)

	beforeSessions := sumOrchestratorSessions(t)
	beforeStopped := sessionTupleValue("206", "stopped")

	_, err := h.tool.Call(controlCtx(t, chatID), `{"prompt": "p"}`)
	require.NoError(t, err)

	s, found := h.tool.get(chatID)
	require.True(t, found)
	s.cancel()

	envs := waitEnvelopes(t, h.rec)
	require.Len(t, h.rec.all(), 1)
	assert.Contains(t, envs[0].carriage.Msg.Text, "was stopped")

	// A stopped session records exactly one stopped outcome.
	assert.Equal(t, beforeStopped+1, sessionTupleValue("206", "stopped"),
		"one stopped session must be exactly one stopped increment")
	assert.Equal(t, beforeSessions+1, sumOrchestratorSessions(t),
		"exactly one outcome increment per session")
}

// TestRunLoop_StopRacingCompletion: cancel fired concurrently with natural
// completion still yields exactly one terminal envelope.
func TestRunLoop_StopRacingCompletion(t *testing.T) {
	const chatID int64 = 207
	llm := &runLLM{responses: []*llms.ContentResponse{finalAnswer("done racing")}}
	// Slow the LLM so the cancel has a real chance to interleave: wrap the
	// scripted flow with a short sleep.
	slow := &slowLLM{inner: llm, delay: 30 * time.Millisecond}
	h := newRunHarness(t, chatID, llm)
	h.tool.resolveBackend = func(core.AgentBackendOptions) (sessionBackend, error) {
		return runBackend{llm: slow, ctxLen: 100000, name: "test-backend"}, nil
	}

	_, err := h.tool.Call(controlCtx(t, chatID), `{"prompt": "p"}`)
	require.NoError(t, err)

	s, found := h.tool.get(chatID)
	require.True(t, found)
	time.AfterFunc(10*time.Millisecond, s.cancel)

	envs := waitEnvelopes(t, h.rec)
	require.Len(t, h.rec.all(), 1, "exactly one terminal envelope regardless of who wins the race")
	_ = envs
}

// slowLLM wraps a scripted LLM with a delay, so completion and
// cancellation genuinely race.
type slowLLM struct {
	inner *runLLM
	delay time.Duration
}

func (m *slowLLM) GenerateContent(ctx context.Context, messages []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	select {
	case <-time.After(m.delay):
	case <-ctx.Done():
		return nil, ctx.Err()
	}
	return m.inner.GenerateContent(ctx, messages, options...)
}

func (m *slowLLM) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	resp, err := m.GenerateContent(ctx, []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, prompt)}, options...)
	if err != nil {
		return "", err
	}
	if len(resp.Choices) == 0 {
		return "", nil
	}
	return resp.Choices[0].Content, nil
}

// TestFinishRun_Classification: each error class maps to the right envelope
// text through the real delivery path.
func TestFinishRun_Classification(t *testing.T) {
	tests := []struct {
		name     string
		resp     *llms.ContentResponse
		err      error
		contains []string
		absent   string
	}{
		{
			name:     "success",
			resp:     finalAnswer("THE-RESULT"),
			contains: []string{"THE-RESULT"},
		},
		{
			name:     "stopped",
			err:      context.Canceled,
			contains: []string{"was stopped"},
			absent:   "iteration limit",
		},
		{
			name:     "bare deadline exceeded fails",
			err:      context.DeadlineExceeded,
			contains: []string{"failed", "deadline"},
			absent:   "was stopped",
		},
		{
			name:     "wrapped provider timeout fails",
			err:      fmt.Errorf("request timeout: %w", context.DeadlineExceeded),
			contains: []string{"failed", "request timeout"},
			absent:   "was stopped",
		},
		{
			name:     "parent deadline stop sentinel stops",
			err:      fmt.Errorf("%w: %w", lightweight.ErrContextCancelled, context.DeadlineExceeded),
			contains: []string{"was stopped"},
			absent:   "iteration limit",
		},
		{
			name:     "context canceled sentinel stopped",
			err:      lightweight.ErrContextCancelled,
			contains: []string{"was stopped"},
			absent:   "iteration limit",
		},
		{
			name:     "compaction storm",
			err:      fmt.Errorf("wrapped: %w", lightweight.ErrCompactionStorm),
			contains: []string{"compaction storm"},
			absent:   "iteration limit",
		},
		{
			name:     "mandatory budget",
			err:      fmt.Errorf("wrapped: %w", lightweight.ErrMandatoryBudgetExceeded),
			contains: []string{"mandatory session content", "models[].context_length", "generation_reserve"},
			absent:   "iteration limit",
		},
		{
			name:     "storage failed",
			err:      fmt.Errorf("wrapped: %w", lightweight.ErrCompactionStorageFailed),
			contains: []string{"compaction could not publish", "archive_dir"},
			absent:   "iteration limit",
		},
		{
			name:     "max iterations",
			err:      lightweight.ErrMaxIterationsExceeded,
			contains: []string{"iteration limit"},
		},
		{
			name:     "generic failure",
			err:      errors.New("backend 429: SECRET-ERROR-CANARY"),
			contains: []string{"failed", "model backend returned an error"},
			absent:   "SECRET-ERROR-CANARY",
		},
	}

	for i, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			chatID := int64(300 + i)
			h := newRunHarness(t, chatID, &runLLM{})
			s := &Session{
				Key:        newSessionKey(chatID),
				ChatID:     chatID,
				cancel:     func() {},
				StartedAt:  time.Now(),
				dispatches: newDispatchRegistry(16),
			}
			h.tool.finishRun(t.Context(), s, tc.resp, tc.err)

			envs := waitEnvelopes(t, h.rec)
			text := envs[0].carriage.Msg.Text
			for _, want := range tc.contains {
				assert.Contains(t, text, want)
			}
			if tc.absent != "" {
				assert.NotContains(t, text, tc.absent)
			}
		})
	}
}

// TestFinishRun_ProviderTimeoutRecordsFailedNotStopped: a provider timeout
// that wraps context.DeadlineExceeded while the session context is live is a
// failure, not a user stop.
func TestFinishRun_ProviderTimeoutRecordsFailedNotStopped(t *testing.T) {
	const chatID int64 = 320
	h := newRunHarness(t, chatID, &runLLM{})
	s := &Session{
		Key:        newSessionKey(chatID),
		ChatID:     chatID,
		cancel:     func() {},
		StartedAt:  time.Now(),
		dispatches: newDispatchRegistry(16),
	}

	beforeFailed := sessionTupleValue("320", "failed")
	beforeStopped := sessionTupleValue("320", "stopped")

	h.tool.finishRun(t.Context(), s, nil, fmt.Errorf("provider request timeout: %w", context.DeadlineExceeded))

	envs := waitEnvelopes(t, h.rec)
	require.Len(t, envs, 1)
	assert.Contains(t, envs[0].carriage.Msg.Text, "failed")
	assert.NotContains(t, envs[0].carriage.Msg.Text, "was stopped")
	assert.Equal(t, beforeFailed+1, sessionTupleValue("320", "failed"))
	assert.Equal(t, beforeStopped, sessionTupleValue("320", "stopped"),
		"a provider timeout must not be counted as a stopped session")
}

// TestDeliver_ExactlyOnce: a second terminal attempt on the same session is
// a no-op.
func TestDeliver_ExactlyOnce(t *testing.T) {
	const chatID int64 = 310
	h := newRunHarness(t, chatID, &runLLM{})
	s := &Session{
		Key:        newSessionKey(chatID),
		ChatID:     chatID,
		cancel:     func() {},
		StartedAt:  time.Now(),
		dispatches: newDispatchRegistry(16),
	}

	beforeSessions := sumOrchestratorSessions(t)
	beforeSuccess := sessionTupleValue("310", "success")

	h.tool.finishRun(t.Context(), s, finalAnswer("first"), nil)
	h.tool.finishRun(t.Context(), s, nil, errors.New("second attempt"))

	waitEnvelopes(t, h.rec)
	time.Sleep(20 * time.Millisecond)
	require.Len(t, h.rec.all(), 1, "exactly one terminal envelope per session")
	assert.Contains(t, h.rec.all()[0].carriage.Msg.Text, "first")

	// Two terminal attempts, one outcome increment: the once-only guard
	// makes double recording structurally impossible.
	assert.Equal(t, beforeSuccess+1, sessionTupleValue("310", "success"),
		"the second attempt must not record a second outcome")
	assert.Equal(t, beforeSessions+1, sumOrchestratorSessions(t),
		"exactly one outcome increment per session despite two delivery attempts")
}

// TestRunLoop_PanicRecoveredAndCleanup: a panicking session delivers one
// failure envelope and still releases its slot and map entry.
func TestRunLoop_PanicRecoveredAndCleanup(t *testing.T) {
	const chatID int64 = 211
	llm := &runLLM{panicOn: true}
	h := newRunHarness(t, chatID, llm)

	_, err := h.tool.Call(controlCtx(t, chatID), `{"prompt": "p"}`)
	require.NoError(t, err)

	envs := waitEnvelopes(t, h.rec)
	require.Len(t, h.rec.all(), 1)
	assert.Contains(t, envs[0].carriage.Msg.Text, "panic recovered")

	// Cleanup ran despite the panic: map entry gone, slot re-acquirable.
	require.Eventually(t, func() bool {
		_, found := h.tool.get(chatID)
		return !found
	}, 2*time.Second, 5*time.Millisecond)

	entry, ok := h.tool.tryAcquire(chatID)
	require.True(t, ok, "semaphore must be released after a panicking session")
	h.tool.release(entry)
}

// TestDeliver_BackpressureFallsBackToOutputs: three full Inputs offers,
// then the envelope lands on Outputs.
func TestDeliver_BackpressureFallsBackToOutputs(t *testing.T) {
	const chatID int64 = 212
	h := newRunHarness(t, chatID, &runLLM{})
	h.rec.inputFullFor = 3

	s := &Session{
		Key:        newSessionKey(chatID),
		ChatID:     chatID,
		cancel:     func() {},
		StartedAt:  time.Now(),
		dispatches: newDispatchRegistry(16),
	}
	h.tool.finishRun(t.Context(), s, finalAnswer("fallback"), nil)

	envs := waitEnvelopes(t, h.rec)
	require.Len(t, h.rec.all(), 1)
	assert.True(t, envs[0].toOutputs, "after three full Inputs the envelope goes to Outputs")
	assert.Equal(t, 3, h.rec.inputsOffered)
	assert.Equal(t, 1, h.rec.outputsOffered)
}

// TestDeliver_BothQueuesFullLogOnly: every offer fails; the session ends
// without panicking and without an envelope.
func TestDeliver_BothQueuesFullLogOnly(t *testing.T) {
	const chatID int64 = 213
	h := newRunHarness(t, chatID, &runLLM{})
	h.rec.inputFullFor = 1 << 30
	h.rec.outputsFull = true

	s := &Session{
		Key:        newSessionKey(chatID),
		ChatID:     chatID,
		cancel:     func() {},
		StartedAt:  time.Now(),
		dispatches: newDispatchRegistry(16),
	}
	require.NotPanics(t, func() {
		h.tool.finishRun(t.Context(), s, finalAnswer("lost"), nil)
	})

	time.Sleep(30 * time.Millisecond)
	assert.Empty(t, h.rec.all(), "no envelope can be delivered when both queues are full")
	assert.Equal(t, 3, h.rec.inputsOffered)
	assert.Equal(t, 1, h.rec.outputsOffered)
}

// TestRunLoop_FR32Warning: a toolset without file-read capability triggers
// the warning; the session still runs to completion.
func TestRunLoop_FR32Warning(t *testing.T) {
	const chatID int64 = 214
	llm := &runLLM{responses: []*llms.ContentResponse{finalAnswer("done")}}

	// The Tool caches its derived logger at construction, so the observer
	// must be installed before the harness builds the tool.
	obs := observeLogs(t)

	h := newRunHarness(t, chatID, llm)
	h.bridge.schemas = []llms.Tool{
		{Type: "function", Function: &llms.FunctionDefinition{Name: "websearch"}},
	}

	_, err := h.tool.Call(controlCtx(t, chatID), `{"prompt": "p"}`)
	require.NoError(t, err)

	waitEnvelopes(t, h.rec)
	warned := false
	for _, e := range obs.FilterLevelExact(zapcore.WarnLevel).All() {
		if strings.Contains(e.Message, "no file-read tool") {
			warned = true
		}
	}
	assert.True(t, warned, "a session toolset without file-read capability must be flagged")
}

// TestRunLoop_BackendMissing: no resolvable backend -> failure envelope.
func TestRunLoop_BackendMissing(t *testing.T) {
	const chatID int64 = 215
	h := newRunHarness(t, chatID, &runLLM{})
	h.tool.resolveBackend = func(core.AgentBackendOptions) (sessionBackend, error) {
		return nil, errors.New("no AI backend available for orchestration: no backends registered")
	}

	beforeSessions := sumOrchestratorSessions(t)
	beforeFailed := sessionTupleValue("215", "failed")

	_, err := h.tool.Call(controlCtx(t, chatID), `{"prompt": "p"}`)
	require.NoError(t, err)

	envs := waitEnvelopes(t, h.rec)
	require.Len(t, h.rec.all(), 1)
	assert.Contains(t, envs[0].carriage.Msg.Text, "failed")
	assert.Contains(t, envs[0].carriage.Msg.Text, "no AI backend")

	// The backend-resolve early return bypasses the normal finish flow but
	// still flows through the once-guarded terminal delivery, so it must
	// record exactly one failed outcome.
	assert.Equal(t, beforeFailed+1, sessionTupleValue("215", "failed"),
		"a backend-resolve failure must land exactly one failed increment")
	assert.Equal(t, beforeSessions+1, sumOrchestratorSessions(t),
		"exactly one outcome increment per session")
}

// TestRunLoop_ToolsetExclusion: the session toolset excludes exactly the
// sixteen pinned names; delegate_task is not among them.
func TestRunLoop_ToolsetExclusion(t *testing.T) {
	const chatID int64 = 216
	llm := &runLLM{responses: []*llms.ContentResponse{finalAnswer("done")}}
	h := newRunHarness(t, chatID, llm)

	_, err := h.tool.Call(controlCtx(t, chatID), `{"prompt": "p"}`)
	require.NoError(t, err)
	waitEnvelopes(t, h.rec)

	h.bridge.mu.Lock()
	defer h.bridge.mu.Unlock()
	want := []string{
		"agent", "aletheia", "image_generation",
		"context_compaction", "orchestrator_status", "orchestrator_stop",
		"attach_files", "send_message", "send_sticker",
		"add_memory", "search_nodes", "search_memory_facts",
		"get_episodes", "delete_entity_edge",
		"get_episode_entities", "delete_episode", "add_triplet",
		"delete_entity_node",
	}
	assert.ElementsMatch(t, want, h.bridge.exclusion)
	assert.NotContains(t, h.bridge.exclusion, "delegate_task")
}

// TestRunLoop_ToolsetExclusion_DelegatedGraphTools: with the graph-tools
// switch on, the exclusion the run loop passes to the bridge lacks the nine
// graph names and keeps the other seven.
func TestRunLoop_ToolsetExclusion_DelegatedGraphTools(t *testing.T) {
	const chatID int64 = 217
	llm := &runLLM{responses: []*llms.ContentResponse{finalAnswer("done")}}
	h := newRunHarness(t, chatID, llm)
	// Installed after the harness: the harness installs its own root config
	// and would reset the switch to off if it ran later.
	setAllowDelegated(t, true)

	_, err := h.tool.Call(controlCtx(t, chatID), `{"prompt": "p"}`)
	require.NoError(t, err)
	waitEnvelopes(t, h.rec)

	h.bridge.mu.Lock()
	defer h.bridge.mu.Unlock()
	assert.ElementsMatch(t, []string{
		"agent", "aletheia", "image_generation",
		"context_compaction", "orchestrator_status", "orchestrator_stop",
		"attach_files", "send_message", "send_sticker",
	}, h.bridge.exclusion)
	assert.NotContains(t, h.bridge.exclusion, "delegate_task")
}
