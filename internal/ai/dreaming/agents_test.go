package dreaming

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zaptest/observer"
)

// fakePoolBackend names the dead-URL backend the package's registry helper
// registers. Pass tests on the recording fake pool resolve it by name; that
// pool never executes a task, so no model is ever called.
const fakePoolBackend = "dreaming-test-summarization"

// consolidatedSample is a complete consolidator output for the pass tests.
var consolidatedSample = fmt.Sprintf("text: Alice works at Acme\nauthor: Alice\n%s", consolidatorSentinel)

// shippedDefinitions is the definition source the pass tests run against:
// the shipped files, read through an independent loader bound to the
// repository's agents directory, three levels above this package's test
// working directory.
func shippedDefinitions(t *testing.T) agentDefinitions {
	t.Helper()
	loader := agents.NewAgentLoader(filepath.Join("..", "..", "..", "agents"))
	require.NoError(t, loader.Scan())
	return loader
}

func loadDefinition(t *testing.T, name string) *agents.Agent {
	t.Helper()
	def, err := shippedDefinitions(t).GetAgent(name)
	require.NoError(t, err)
	return def
}

// agentsRig is a coordinator ready for the pass tests, with the chat's
// ownership taken the way RunDreaming takes it. The test owns finishing the
// run.
type agentsRig struct {
	coord *Coordinator
	run   *runState
	repo  *bboltstor.Repository
	logs  *observer.ObservedLogs
}

func newAgentsRig(t *testing.T, pool TaskPool, cfg *config.DreamingConfig, executor *tools.ToolExecutor) agentsRig {
	t.Helper()
	// The context manager constructor reads the global config without a nil
	// check, and the tool executor was built against one.
	prev := config.GetConfig()
	t.Cleanup(func() { config.SetConfig(prev) })
	config.SetConfig(&config.Config{
		CharacterName: "TestBot",
		AgentsDir:     t.TempDir(),
		TgToken:       "test_token",
		DBPath:        "/tmp/test.db",
		Models:        []config.ModelConfig{},
		OpenAIAPIKey:  "test_api_key",
		LogLevel:      "error",
		ImageGeneration: config.ImageGenerationConfig{
			Endpoint: "https://127.0.0.1:8080",
			Model:    "qwen-image-3.0",
		},
		ImagesDir: "/tmp/generated_images",
	})
	logs := captureLogs(t)
	repo := newTestRepo(t)
	c := NewCoordinator(CoordinatorDeps{
		Config:          cfg,
		Buffer:          &fakeBuffer{},
		Pool:            pool,
		Gate:            &fakeGate{},
		Registry:        core.GetBackendRegistry(),
		Repo:            repo,
		Executor:        executor,
		Lifecycle:       context.Background(),
		PoolTaskTimeout: 30 * time.Minute,
	})
	run, admitted := c.guard.acquire(testChatID, testJobName, time.Now().Add(time.Hour))
	require.True(t, admitted, "the test chat's ownership must be free")
	return agentsRig{coord: c, run: run, repo: repo, logs: logs}
}

// newFakePoolRig builds a rig whose pool only records tasks. Tests complete
// the tasks by hand through the returned pool.
func newFakePoolRig(t *testing.T, executor *tools.ToolExecutor) (agentsRig, *fakePool, agentSources) {
	t.Helper()
	backends := newTestBackendRegistry(t)
	pool := newFakePool(nil)
	rig := newAgentsRig(t, pool, &config.DreamingConfig{Model: fakePoolBackend}, executor)
	return rig, pool, agentSources{Defs: shippedDefinitions(t), Backends: backends}
}

// passLog is the logger the run flow hands its phases.
func passLog(c *Coordinator) *logging.Logger {
	return c.log.WithInt64("chat_id", testChatID).WithString("job_name", testJobName)
}

func guardHeldFor(c *Coordinator) bool {
	c.guard.mu.Lock()
	defer c.guard.mu.Unlock()
	_, held := c.guard.runs[testChatID]
	return held
}

// runPassAsync runs one pass the way the run flow does, on its own
// goroutine, and delivers its error.
func runPassAsync(pass func() error) chan error {
	done := make(chan error, 1)
	go func() { done <- pass() }()
	return done
}

func awaitPass(t *testing.T, done chan error) error {
	t.Helper()
	select {
	case err := <-done:
		return err
	case <-time.After(10 * time.Second):
		t.Fatal("timed out waiting for the agent pass to return")
		return nil
	}
}

// passCtx bounds a synchronous pass call, so a pass that never returns
// fails its test instead of hanging the package.
func passCtx(t *testing.T) context.Context {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	t.Cleanup(cancel)
	return ctx
}

// poolTask returns the i-th task the fake pool recorded.
func poolTask(pool *fakePool, i int) *agentpool.AgentTask {
	pool.mu.Lock()
	defer pool.mu.Unlock()
	return pool.tasks[i]
}

// callOptions applies call options the way a model client would, so a test
// can read what a task advertises.
func callOptions(t *testing.T, opts []llms.CallOption) llms.CallOptions {
	t.Helper()
	var applied llms.CallOptions
	for _, opt := range opts {
		opt(&applied)
	}
	return applied
}

func historyRoles(history []llms.MessageContent) []string {
	roles := make([]string, 0, len(history))
	for _, msg := range history {
		roles = append(roles, string(msg.Role))
	}
	return roles
}

func textOf(msg llms.MessageContent) string {
	var b strings.Builder
	for _, part := range msg.Parts {
		if text, ok := part.(llms.TextContent); ok {
			b.WriteString(text.Text)
		}
	}
	return b.String()
}

// statusCallsIn counts the context_status calls a history asked for.
func statusCallsIn(history []llms.MessageContent) int {
	n := 0
	for _, msg := range history {
		for _, part := range msg.Parts {
			if call, ok := part.(llms.ToolCall); ok && call.FunctionCall != nil {
				if call.FunctionCall.Name == contextstatus.ToolName {
					n++
				}
			}
		}
	}
	return n
}

// scriptedLLM is an in-process model answering with its responses in order
// and counting its calls.
type scriptedLLM struct {
	mu        sync.Mutex
	responses []*llms.ContentResponse
	calls     int
}

func (m *scriptedLLM) GenerateContent(_ context.Context, _ []llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.calls >= len(m.responses) {
		return nil, errors.New("the scripted model ran out of responses")
	}
	resp := m.responses[m.calls]
	m.calls++
	return resp, nil
}

func (m *scriptedLLM) Call(context.Context, string, ...llms.CallOption) (string, error) {
	return "", errors.New("the scripted model only implements GenerateContent")
}

func (m *scriptedLLM) callCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls
}

// usageResponse is a model response reporting a total token count.
func usageResponse(totalTokens int64, content string, calls ...llms.ToolCall) *llms.ContentResponse {
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{
		Content:        content,
		ToolCalls:      calls,
		GenerationInfo: map[string]any{"TotalTokens": totalTokens},
	}}}
}

// executorCall is one tool call as the recording executor saw it.
type executorCall struct {
	name             string
	capacityValid    bool
	utilizationValid bool
}

// recordingExecutor answers every tool call with a canned result and
// records what each call observed of the context-status tracker.
type recordingExecutor struct {
	mu    sync.Mutex
	calls []executorCall
}

func (e *recordingExecutor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	call := executorCall{name: tc.FunctionCall.Name}
	if tracker, ok := contextstatus.FromContext(ctx); ok {
		snapshot := tracker.Snapshot()
		call.capacityValid, call.utilizationValid = snapshot.CapacityValid, snapshot.UtilizationValid
	}
	e.mu.Lock()
	e.calls = append(e.calls, call)
	e.mu.Unlock()
	return "ok", nil
}

func (e *recordingExecutor) names() []string {
	e.mu.Lock()
	defer e.mu.Unlock()
	names := make([]string, 0, len(e.calls))
	for _, call := range e.calls {
		names = append(names, call.name)
	}
	return names
}

func (e *recordingExecutor) callsNamed(name string) []executorCall {
	e.mu.Lock()
	defer e.mu.Unlock()
	var found []executorCall
	for _, call := range e.calls {
		if call.name == name {
			found = append(found, call)
		}
	}
	return found
}

// stubDefinitions answers every lookup with one prepared result.
type stubDefinitions struct {
	def *agents.Agent
	err error
}

func (s stubDefinitions) GetAgent(string) (*agents.Agent, error) { return s.def, s.err }

// wireToolCall is one tool call in a canned chat completion.
type wireToolCall struct {
	Name string
	Args string
}

// wireResponse is one canned chat completion: a final answer, or tool calls
// that keep an agent looping.
type wireResponse struct {
	Content     string
	ToolCalls   []wireToolCall
	TotalTokens int
}

// wireRequest is the chat-completions request a fake backend received.
type wireRequest struct {
	Model       string        `json:"model"`
	Messages    []wireMessage `json:"messages"`
	Tools       []wireTool    `json:"tools"`
	Temperature float64       `json:"temperature"`
}

type wireMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

type wireTool struct {
	Function struct {
		Name string `json:"name"`
	} `json:"function"`
}

func wireRoles(messages []wireMessage) []string {
	roles := make([]string, 0, len(messages))
	for _, msg := range messages {
		roles = append(roles, msg.Role)
	}
	return roles
}

func wireToolNames(tools []wireTool) []string {
	names := make([]string, 0, len(tools))
	for _, tool := range tools {
		names = append(names, tool.Function.Name)
	}
	return names
}

// chatCompletion is the chat-completions body carrying one canned response.
func chatCompletion(resp wireResponse) map[string]any {
	message := map[string]any{"role": "assistant", "content": resp.Content}
	finish := "stop"
	if len(resp.ToolCalls) > 0 {
		finish = "tool_calls"
		calls := make([]map[string]any, 0, len(resp.ToolCalls))
		for i, call := range resp.ToolCalls {
			calls = append(calls, map[string]any{
				"id":       fmt.Sprintf("call_%d", i+1),
				"type":     "function",
				"function": map[string]any{"name": call.Name, "arguments": call.Args},
			})
		}
		message["tool_calls"] = calls
	}
	return map[string]any{
		"id":      "chatcmpl-dreaming-test",
		"object":  "chat.completion",
		"created": 1,
		"model":   "test-model",
		"choices": []any{map[string]any{"index": 0, "finish_reason": finish, "message": message}},
		"usage": map[string]any{
			"prompt_tokens":     resp.TotalTokens / 2,
			"completion_tokens": resp.TotalTokens / 2,
			"total_tokens":      resp.TotalTokens,
		},
	}
}

// fakeBackend answers chat-completions requests from a script and records
// every request it receives. newFakeBackend serves them over loopback, so a
// request context's deadline reaches the model call; newHoldingBackend
// answers from a transport that ignores its request context, which is what
// a task that does not honor cancellation looks like to the run.
type fakeBackend struct {
	name   string
	script []wireResponse
	// gate, when non-nil, holds every response back until it is closed.
	gate       chan struct{}
	unblockOne sync.Once

	mu       sync.Mutex
	requests []wireRequest
	served   int
}

// answer records one request and returns the index of its response.
func (b *fakeBackend) answer(body []byte) (int, error) {
	var req wireRequest
	if err := json.Unmarshal(body, &req); err != nil {
		return 0, err
	}
	b.mu.Lock()
	defer b.mu.Unlock()
	b.requests = append(b.requests, req)
	index := min(b.served, len(b.script)-1)
	b.served++
	return index, nil
}

// wait blocks until the backend is unblocked; a backend without a gate
// answers at once.
func (b *fakeBackend) wait() {
	if b.gate != nil {
		<-b.gate
	}
}

// unblock lets every held response through. It is safe to call more than
// once.
func (b *fakeBackend) unblock() {
	b.unblockOne.Do(func() { close(b.gate) })
}

func newBackendScript(t *testing.T, name string, script []wireResponse) *fakeBackend {
	t.Helper()
	require.NotEmpty(t, script)
	return &fakeBackend{name: name, script: script}
}

func registerTestBackend(t *testing.T, name string, purpose models.ModelPurpose, temperature float32, url string, llm *openai.LLM) {
	t.Helper()
	registry := core.GetBackendRegistry()
	require.NoError(t, registry.RegisterBackend(name, config.ModelConfig{Name: name, URL: url, Model: fmt.Sprintf("%s-model", name)}, true, purpose, llm))
	backend, err := registry.GetBackend(name)
	require.NoError(t, err)
	backend.SetTemperature(temperature)
	t.Cleanup(func() {
		if _, getErr := registry.GetBackend(name); getErr == nil {
			require.NoError(t, registry.RemoveBackend(name))
		}
	})
}

// newFakeBackend registers a backend that the production model client
// reaches over loopback.
func newFakeBackend(t *testing.T, name string, purpose models.ModelPurpose, temperature float32, script ...wireResponse) *fakeBackend {
	t.Helper()
	b := newBackendScript(t, name, script)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		index, err := b.answer(body)
		if err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(chatCompletion(b.script[index]))
	}))
	t.Cleanup(server.Close)
	llm, err := openai.New(
		openai.WithToken("test-token"),
		openai.WithModel(fmt.Sprintf("%s-model", name)),
		openai.WithBaseURL(fmt.Sprintf("%s/v1", server.URL)),
	)
	require.NoError(t, err)
	registerTestBackend(t, name, purpose, temperature, server.URL, llm)
	return b
}

// holdingTransport is an HTTP transport that never leaves the process: it
// hands each request to the backend and waits for the answer, ignoring the
// request context.
type holdingTransport struct{ backend *fakeBackend }

func (tr *holdingTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	body, err := io.ReadAll(req.Body)
	if err != nil {
		return nil, err
	}
	index, err := tr.backend.answer(body)
	if err != nil {
		return nil, err
	}
	tr.backend.wait()
	encoded, err := json.Marshal(chatCompletion(tr.backend.script[index]))
	if err != nil {
		return nil, err
	}
	return &http.Response{
		StatusCode:    http.StatusOK,
		Status:        "200 OK",
		Header:        http.Header{"Content-Type": []string{"application/json"}},
		Body:          io.NopCloser(bytes.NewReader(encoded)),
		ContentLength: int64(len(encoded)),
		Request:       req,
	}, nil
}

// newHoldingBackend registers a backend whose model calls ignore their
// request context: each one blocks until the backend is unblocked, whatever
// deadline or cancellation the caller carries. Create the pool before it, so
// that the backend is unblocked before the pool waits for its task at
// cleanup.
func newHoldingBackend(t *testing.T, name string, purpose models.ModelPurpose, script ...wireResponse) *fakeBackend {
	t.Helper()
	b := newBackendScript(t, name, script)
	b.gate = make(chan struct{})
	t.Cleanup(b.unblock)
	llm, err := openai.New(
		openai.WithToken("test-token"),
		openai.WithModel("test-model"),
		openai.WithBaseURL("http://dreaming-test.invalid/v1"),
		openai.WithHTTPClient(&http.Client{Transport: &holdingTransport{backend: b}}),
	)
	require.NoError(t, err)
	registerTestBackend(t, name, purpose, 0, "", llm)
	return b
}

func (b *fakeBackend) requestCount() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return len(b.requests)
}

func (b *fakeBackend) received() []wireRequest {
	b.mu.Lock()
	defer b.mu.Unlock()
	return slices.Clone(b.requests)
}

// newRealPool builds a real pool the pass tests submit to.
func newRealPool(t *testing.T) *agentpool.AgentPool {
	t.Helper()
	pool := agentpool.New(agentpool.WithMaxWorkers(2), agentpool.WithQueueSize(4))
	t.Cleanup(pool.StopAndWait)
	return pool
}

func TestAgentsIterationCapsPerTask(t *testing.T) {
	t.Run("both agents are built with a cap and without a context capacity", func(t *testing.T) {
		apply := func(opts []lightweight.Option) lightweight.Options {
			var o lightweight.Options
			for _, opt := range opts {
				opt(&o)
			}
			return o
		}
		consolidator := apply(agentOptions(consolidatorMaxIterations))
		assert.Equal(t, 1, consolidator.MaxIterations)
		assert.Zero(t, consolidator.ContextCapacity)
		graph := apply(agentOptions(12))
		assert.Equal(t, 12, graph.MaxIterations)
		assert.Zero(t, graph.ContextCapacity)
	})

	t.Run("the graph cap follows the configuration", func(t *testing.T) {
		unset := (&Coordinator{cfg: &config.DreamingConfig{}}).graphMaxIterations()
		assert.Equal(t, 64, unset, "an unset cap selects the configured default")
		assert.Equal(t, config.DefaultDreamingConfig().GraphAgentMaxIterations, unset)
		configured := (&Coordinator{cfg: &config.DreamingConfig{GraphAgentMaxIterations: 12}}).graphMaxIterations()
		assert.Equal(t, 12, configured)
	})

	t.Run("the graph agent stops after its cap", func(t *testing.T) {
		const iterationCap = 3
		looping := make([]*llms.ContentResponse, iterationCap+2)
		for i := range looping {
			looping[i] = usageResponse(100, "", toolCall("search_nodes"))
		}
		llm := &scriptedLLM{responses: looping}
		exec := &recordingExecutor{}
		history := lightweight.BuildHistory("sys", "task", nil)

		agent := newGraphAgent(llm, Envelope{Executor: exec}, iterationCap)
		_, err := agent.Execute(t.Context(), &history)

		require.ErrorIs(t, err, lightweight.ErrMaxIterationsExceeded)
		assert.Equal(t, iterationCap+1, llm.callCount(), "one generation per iteration, then the stop")
		assert.Len(t, exec.calls, iterationCap, "one tool round per iteration")
	})

	t.Run("each task gets its own agent", func(t *testing.T) {
		rig, pool, src := newFakePoolRig(t, newEnvelopeExecutor(t))
		for range 2 {
			done := runPassAsync(func() error {
				_, err := rig.coord.runConsolidator(t.Context(), rig.run, passLog(rig.coord), src, nil)
				return err
			})
			pool.awaitSubmission(t).OnComplete(textResult(consolidatorSentinel))
			require.NoError(t, awaitPass(t, done))
		}
		first, second := poolTask(pool, 0), poolTask(pool, 1)
		assert.NotSame(t, first.Agent, second.Agent, "every task is built afresh")
		assert.NotSame(t, first.History, second.History)
		rig.coord.guard.finish(rig.run)
	})
}

func TestAgentsContextCapacityZeroNoSyntheticContextStatus(t *testing.T) {
	// The utilization a tracker with a capacity would compare against its
	// 70 percent threshold.
	const referenceCapacity = int64(100000)
	values := []struct {
		name   string
		tokens int64
	}{
		{"a tiny count", 1},
		{"a small count", 500},
		{"half of the capacity", 50000},
		{"exactly the threshold", 70000},
		{"just above the threshold", 70001},
		{"near the capacity", 90000},
		{"at the capacity", 100000},
		{"far over the capacity", 250000},
	}

	// exercise runs an agent over a tool-calling response and a final
	// answer that both report the token count.
	exercise := func(t *testing.T, tokens int64, build func(llms.Model) *lightweight.Agent) []llms.MessageContent {
		t.Helper()
		llm := &scriptedLLM{responses: []*llms.ContentResponse{
			usageResponse(tokens, "", toolCall("search_nodes")),
			usageResponse(tokens, "done"),
		}}
		history := lightweight.BuildHistory("sys", "task", nil)
		_, err := build(llm).Execute(t.Context(), &history)
		require.NoError(t, err)
		return history
	}

	t.Run("the graph agent never receives a synthetic call", func(t *testing.T) {
		for _, v := range values {
			t.Run(v.name, func(t *testing.T) {
				exec := &recordingExecutor{}
				history := exercise(t, v.tokens, func(llm llms.Model) *lightweight.Agent {
					return newGraphAgent(llm, Envelope{Executor: exec}, 8)
				})
				assert.Equal(t, []string{"search_nodes"}, exec.names(), "only the model's own call reaches a tool")
				assert.Zero(t, statusCallsIn(history))
				require.Len(t, exec.calls, 1)
				assert.False(t, exec.calls[0].capacityValid, "no capacity means no percentage")
				assert.False(t, exec.calls[0].utilizationValid)
			})
		}
	})

	t.Run("the consolidator never receives a synthetic call", func(t *testing.T) {
		for _, v := range values {
			t.Run(v.name, func(t *testing.T) {
				llm := &scriptedLLM{responses: []*llms.ContentResponse{
					usageResponse(v.tokens, "", toolCall("search_nodes")),
				}}
				history := lightweight.BuildHistory("sys", "task", nil)

				_, err := newConsolidatorAgent(llm).Execute(t.Context(), &history)

				require.ErrorIs(t, err, lightweight.ErrUnexpectedToolCalls)
				assert.Equal(t, 1, llm.callCount(), "the tool-calling response is rejected before any continuation")
				assert.Equal(t, []string{"system", "human"}, historyRoles(history))
				assert.Zero(t, statusCallsIn(history))
			})
		}
	})

	t.Run("control: the same counts inject once a capacity is set", func(t *testing.T) {
		for _, v := range values {
			t.Run(v.name, func(t *testing.T) {
				exec := &recordingExecutor{}
				history := exercise(t, v.tokens, func(llm llms.Model) *lightweight.Agent {
					return lightweight.New(llm, exec, lightweight.WithMaxIterations(8), lightweight.WithContextCapacity(referenceCapacity))
				})
				want := 0
				if float64(v.tokens) > 0.70*float64(referenceCapacity) {
					want = 1
				}
				assert.Len(t, exec.callsNamed(contextstatus.ToolName), want, "above the threshold a tracker with a capacity injects")
				assert.Equal(t, want, statusCallsIn(history))
			})
		}
	})
}

func TestConsolidatorZeroToolsSingleGeneration(t *testing.T) {
	t.Run("the pass advertises no tools", func(t *testing.T) {
		rig, pool, src := newFakePoolRig(t, newBaseExecutor(t))
		done := runPassAsync(func() error {
			_, err := rig.coord.runConsolidator(t.Context(), rig.run, passLog(rig.coord), src, nil)
			return err
		})
		task := pool.awaitSubmission(t)

		assert.Empty(t, schemaNames(callOptions(t, task.LLMOptions).Tools), "the consolidator's generation carries no tool schema")

		task.OnComplete(textResult(consolidatorSentinel))
		require.NoError(t, awaitPass(t, done))
		rig.coord.guard.finish(rig.run)
	})

	t.Run("one generation finishes the task", func(t *testing.T) {
		llm := &scriptedLLM{responses: []*llms.ContentResponse{
			usageResponse(10, fmt.Sprintf("text: a\n%s", consolidatorSentinel)),
		}}
		history := lightweight.BuildHistory("sys", "task", nil)

		_, err := newConsolidatorAgent(llm).Execute(t.Context(), &history)

		require.NoError(t, err)
		assert.Equal(t, 1, llm.callCount())
		assert.Equal(t, []string{"system", "human", "ai"}, historyRoles(history), "the two input messages and the final answer")
	})

	t.Run("a tool-calling model cannot loop", func(t *testing.T) {
		llm := &scriptedLLM{responses: []*llms.ContentResponse{
			usageResponse(10, "", toolCall("search_nodes")),
			usageResponse(10, "", toolCall("search_nodes")),
		}}
		history := lightweight.BuildHistory("sys", "task", nil)

		_, err := newConsolidatorAgent(llm).Execute(t.Context(), &history)

		require.ErrorIs(t, err, lightweight.ErrUnexpectedToolCalls)
		assert.Equal(t, 1, llm.callCount(), "the unsupported tool call is rejected immediately")
		assert.Equal(t, []string{"system", "human"}, historyRoles(history), "no tool ran: the consolidator has no executor")
	})
}

func TestConsolidatorBackendBinding(t *testing.T) {
	t.Run("the consolidator's request reaches the summarization backend", func(t *testing.T) {
		canned := fmt.Sprintf("text: a\nauthor: unknown\n%s", consolidatorSentinel)
		summarization := newFakeBackend(t, "dreaming-test-binding-summarization", models.ModelPurposeSummarization, 0.2,
			wireResponse{Content: canned, TotalTokens: 4321})
		chat := newFakeBackend(t, "dreaming-test-binding-chat", models.ModelPurposeChat, 0.9,
			wireResponse{Content: canned})
		rig := newAgentsRig(t, newRealPool(t), &config.DreamingConfig{}, newBaseExecutor(t))
		feed := []windowFile{
			{Name: "100-compaction.md", Content: "first fact"},
			{Name: "200-tail.md", Content: "second fact"},
		}

		out, err := rig.coord.runConsolidator(passCtx(t), rig.run, passLog(rig.coord),
			agentSources{Defs: shippedDefinitions(t), Backends: core.GetBackendRegistry()}, feed)

		require.NoError(t, err)
		rig.coord.guard.finish(rig.run)
		assert.False(t, guardHeldFor(rig.coord), "the observed task releases the ownership")
		assert.Equal(t, canned, out.Text, "the output comes back verbatim, sentinel included")
		assert.Equal(t, 4321, out.GenerationInfo["TotalTokens"], "the usage is handed to the run")
		assert.Zero(t, chat.requestCount(), "no other backend is consulted")

		requests := summarization.received()
		require.Len(t, requests, 1)
		req := requests[0]
		assert.Empty(t, wireToolNames(req.Tools), "no tools are advertised")
		assert.Equal(t, float64(float32(0.2)), req.Temperature, "the backend's configured temperature reaches the wire")
		assert.Equal(t, []string{"system", "system", "user"}, wireRoles(req.Messages), "definition, skills reminder, task")
		assert.Equal(t, loadDefinition(t, consolidatorAgentName).Content, req.Messages[0].Content)
		assert.Equal(t, consolidatorInput(feed), req.Messages[len(req.Messages)-1].Content)
	})
}

func TestGraphBackendBinding(t *testing.T) {
	t.Run("a backend without a model client is refused", func(t *testing.T) {
		_, err := backendModel(&core.Backend{})
		require.ErrorContains(t, err, "carries no LLM client")
	})

	t.Run("the graph agent's request reaches the configured backend", func(t *testing.T) {
		chatAnswer := "OUTCOME SUMMARY\nadded: 0\nsource: chat backend"
		namedAnswer := "OUTCOME SUMMARY\nadded: 1\nsource: named backend"
		chat := newFakeBackend(t, "dreaming-test-binding-default-chat", models.ModelPurposeChat, 0.1,
			wireResponse{Content: chatAnswer}, wireResponse{Content: chatAnswer})
		named := newFakeBackend(t, "dreaming-test-graph-model-binding", models.ModelPurposeVision, 0.6,
			wireResponse{Content: namedAnswer})
		pool := newRealPool(t)
		cases := []struct {
			name   string
			model  string
			answer string
		}{
			{"an unset model", "", chatAnswer},
			{"a named model", named.name, namedAnswer},
			{"an absent configured name", "Dreaming-Test-Graph-Model-Binding", chatAnswer},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				rig := newAgentsRig(t, pool, &config.DreamingConfig{Model: tc.model}, newEnvelopeExecutor(t))
				out, err := rig.coord.runGraphAgent(passCtx(t), rig.run, passLog(rig.coord),
					agentSources{Defs: shippedDefinitions(t), Backends: core.GetBackendRegistry()}, consolidatedSample)
				require.NoError(t, err)
				rig.coord.guard.finish(rig.run)
				assert.Equal(t, tc.answer, out.Text, "the final answer comes back verbatim")
			})
		}
		assert.Equal(t, 2, chat.requestCount())
		assert.Equal(t, 1, named.requestCount(), "each request went to its own configured backend")
	})

	t.Run("the request advertises exactly the allowlist at the backend's settings", func(t *testing.T) {
		backend := newFakeBackend(t, "dreaming-test-binding-wire", models.ModelPurposeChat, 0.6,
			wireResponse{Content: "OUTCOME SUMMARY\nadded: 0"})
		rig := newAgentsRig(t, newRealPool(t), &config.DreamingConfig{Model: backend.name}, newEnvelopeExecutor(t))

		_, err := rig.coord.runGraphAgent(passCtx(t), rig.run, passLog(rig.coord),
			agentSources{Defs: shippedDefinitions(t), Backends: core.GetBackendRegistry()}, consolidatedSample)

		require.NoError(t, err)
		rig.coord.guard.finish(rig.run)
		requests := backend.received()
		require.Len(t, requests, 1)
		req := requests[0]
		assert.ElementsMatch(t, allowlist, wireToolNames(req.Tools), "exactly the allowlist is advertised")
		assert.Equal(t, float64(float32(0.6)), req.Temperature, "the backend's configured temperature reaches the wire")
		assert.Equal(t, []string{"system", "system", "user"}, wireRoles(req.Messages), "definition, skills reminder, task")
		assert.Equal(t, loadDefinition(t, graphAgentName).Content, req.Messages[0].Content)
		assert.Equal(t, graphInput(consolidatedSample), req.Messages[len(req.Messages)-1].Content)
	})
}

func TestAgentPassesUseTheirOwnFilePurposes(t *testing.T) {
	consolidator := newFakeBackend(t, "dreaming-custom-consolidator", "dreaming-custom-first", 0.3,
		wireResponse{Content: consolidatedSample})
	graph := newFakeBackend(t, "dreaming-custom-graph", "dreaming-custom-second", 0.7,
		wireResponse{Content: "graph result"})
	tail := newFakeBackend(t, "dreaming-original-tail", models.ModelPurposeSummarization, 0.1,
		wireResponse{Content: "tail summary"})

	pool := newRealPool(t)
	rig := newAgentsRig(t, pool, &config.DreamingConfig{Model: tail.name}, newEnvelopeExecutor(t))
	src := agentSources{Backends: core.GetBackendRegistry()}
	tailSummary, err := rig.coord.summarizeTail(passCtx(t), rig.run,
		[]*models.Message{{Role: "user", Text: "tail message"}}, passLog(rig.coord))
	require.NoError(t, err)
	assert.Equal(t, "tail summary", tailSummary)

	consolidatorDef := loadDefinition(t, consolidatorAgentName)
	consolidatorDef.Model = " Dreaming-Custom-First "
	src.Defs = stubDefinitions{def: consolidatorDef}
	out, err := rig.coord.runConsolidator(passCtx(t), rig.run, passLog(rig.coord), src, nil)
	require.NoError(t, err)
	require.Equal(t, consolidatedSample, out.Text)

	graphDef := loadDefinition(t, graphAgentName)
	graphDef.Model = " Dreaming-Custom-Second "
	src.Defs = stubDefinitions{def: graphDef}
	out, err = rig.coord.runGraphAgent(passCtx(t), rig.run, passLog(rig.coord), src, out.Text)
	require.NoError(t, err)
	assert.Equal(t, "graph result", out.Text)
	rig.coord.guard.finish(rig.run)

	first, second := consolidator.received(), graph.received()
	require.Len(t, first, 1)
	require.Len(t, second, 1)
	assert.Equal(t, "dreaming-custom-consolidator-model", first[0].Model)
	assert.Equal(t, "dreaming-custom-graph-model", second[0].Model)
	assert.Equal(t, consolidatorDef.Content, first[0].Messages[0].Content)
	assert.Equal(t, graphDef.Content, second[0].Messages[0].Content)
	assert.Equal(t, graphInput(consolidatedSample), second[0].Messages[len(second[0].Messages)-1].Content)
	tailRequests := tail.received()
	require.Len(t, tailRequests, 1)
	assert.Equal(t, "dreaming-original-tail-model", tailRequests[0].Model)
	assert.Equal(t, tailPrompt(), tailRequests[0].Messages[0].Content)
}

func TestAgentPassesUseNamedDefaultWithoutPurposeMatches(t *testing.T) {
	const graphAnswer = "graph result from named default"
	provider := newFakeBackend(t, "dreaming-test-terminal-fallback", models.ModelPurposeVision, 0.3,
		wireResponse{Content: consolidatedSample}, wireResponse{Content: graphAnswer})
	backend, err := core.GetBackendRegistry().GetBackend(provider.name)
	require.NoError(t, err)
	registry := &core.BackendRegistry{}
	require.NoError(t, registry.RegisterBackend("default", config.ModelConfig{ContextLength: 16000},
		true, models.ModelPurposeVision, backend.GetLLM()))

	rig := newAgentsRig(t, newRealPool(t), &config.DreamingConfig{Model: "missing-backend-name"}, newEnvelopeExecutor(t))
	src := agentSources{Defs: shippedDefinitions(t), Backends: registry}
	feed := []windowFile{{Name: "tail.md", Content: "tail content"}}
	consolidated, err := rig.coord.runConsolidator(passCtx(t), rig.run, passLog(rig.coord), src, feed)
	require.NoError(t, err)
	require.Equal(t, consolidatedSample, consolidated.Text)
	out, err := rig.coord.runGraphAgent(passCtx(t), rig.run, passLog(rig.coord), src, consolidated.Text)
	require.NoError(t, err)
	require.Equal(t, graphAnswer, out.Text)
	rig.coord.guard.finish(rig.run)

	requests := provider.received()
	require.Len(t, requests, 2)
	assert.Equal(t, "dreaming-test-terminal-fallback-model", requests[0].Model)
	assert.Equal(t, requests[0].Model, requests[1].Model)
	assert.Equal(t, loadDefinition(t, consolidatorAgentName).Content, requests[0].Messages[0].Content)
	assert.Equal(t, loadDefinition(t, graphAgentName).Content, requests[1].Messages[0].Content)
	assert.Equal(t, consolidatorInput(feed), requests[0].Messages[len(requests[0].Messages)-1].Content)
	assert.Equal(t, graphInput(consolidatedSample), requests[1].Messages[len(requests[1].Messages)-1].Content)
}

func TestAgentPassesFailWithoutAnyBackend(t *testing.T) {
	rig, pool, src := newFakePoolRig(t, newEnvelopeExecutor(t))
	src.Backends = &core.BackendRegistry{}
	_, err := rig.coord.runConsolidator(passCtx(t), rig.run, passLog(rig.coord), src, nil)
	require.ErrorContains(t, err, "the consolidator backend is unavailable")
	_, err = rig.coord.runGraphAgent(passCtx(t), rig.run, passLog(rig.coord), src, consolidatedSample)
	require.ErrorContains(t, err, "the graph agent backend is unavailable")
	assert.Zero(t, pool.count(), "a terminal lookup failure must not submit an agent")
}

func TestAgentsTwoPassesSubmitIsolatedTasksInOrder(t *testing.T) {
	rig, pool, src := newFakePoolRig(t, newEnvelopeExecutor(t))
	const liveMessage = "live message that no agent may see"
	seedTailMessages(t, rig.repo, rig.run.chatID, liveMessage)
	feed := []windowFile{
		{Name: "100-compaction.md", Content: "first fact"},
		{Name: "200-tail.md", Content: "second fact"},
	}
	consolidated := fmt.Sprintf("text: first fact\ntext: second fact\n%s", consolidatorSentinel)

	consolidatorDone := runPassAsync(func() error {
		_, err := rig.coord.runConsolidator(t.Context(), rig.run, passLog(rig.coord), src, feed)
		return err
	})
	consolidatorTask := pool.awaitSubmission(t)
	assert.Equal(t, 1, pool.count(), "the consolidator is submitted alone")
	consolidatorTask.OnComplete(textResult(consolidated))
	require.NoError(t, awaitPass(t, consolidatorDone))

	graphDone := runPassAsync(func() error {
		_, err := rig.coord.runGraphAgent(t.Context(), rig.run, passLog(rig.coord), src, consolidated)
		return err
	})
	graphTask := pool.awaitSubmission(t)
	graphTask.OnComplete(textResult("OUTCOME SUMMARY\nadded: 0"))
	require.NoError(t, awaitPass(t, graphDone))
	rig.coord.guard.finish(rig.run)

	assert.Equal(t, 2, pool.count(), "exactly two pooled agent tasks: the consolidator, then the graph agent")
	assert.False(t, guardHeldFor(rig.coord))

	cases := []struct {
		name   string
		task   *agentpool.AgentTask
		prompt string
	}{
		{"consolidator", consolidatorTask, loadDefinition(t, consolidatorAgentName).Content},
		{"graph", graphTask, loadDefinition(t, graphAgentName).Content},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			history := *tc.task.History
			assert.Equal(t, []string{"system", "system", "human"}, historyRoles(history), "an isolated context: the definition, the skills reminder, the task")
			assert.Equal(t, tc.prompt, textOf(history[0]), "the system prompt is the definition")
			for _, msg := range history {
				assert.NotContains(t, textOf(msg), liveMessage, "no conversation history is read")
			}
			assert.Equal(t, 30*time.Minute, tc.task.Timeout, "the pool task timeout, below the remaining run deadline")
			assert.True(t, strings.HasPrefix(tc.task.ID, fmt.Sprintf("dreaming-%s-%d-", tc.name, testChatID)), "the task ID names the pass and the chat: %s", tc.task.ID)
		})
	}

	assert.Equal(t, consolidatorInput(feed), textOf((*consolidatorTask.History)[2]), "the window files, oldest first, each marked with its source")
	assert.Empty(t, schemaNames(callOptions(t, consolidatorTask.LLMOptions).Tools), "the consolidator has no tools")
	assert.Equal(t, graphInput(consolidated), textOf((*graphTask.History)[2]))
	assert.Contains(t, textOf((*graphTask.History)[2]), consolidated, "the hand-off carries the consolidator output verbatim")
	assert.ElementsMatch(t, allowlist, schemaNames(callOptions(t, graphTask.LLMOptions).Tools), "the graph agent sees exactly the allowlist")
	assert.NotSame(t, consolidatorTask.Agent, graphTask.Agent)
}

// TestConsolidatorInputCarriesWindowOldestFirstWithSourceMarkers pins the
// consolidator's task message: the instruction first, then every window file
// in feed order, each verbatim inside an envelope that names its file.
func TestConsolidatorInputCarriesWindowOldestFirstWithSourceMarkers(t *testing.T) {
	feed := []windowFile{
		{Name: "100-compaction.md", Content: "oldest fact\non two lines"},
		{Name: "200-compaction.md", Content: "middle fact"},
		{Name: "300-tail.md", Content: "current tail"},
	}

	// The expected message is written out by hand instead of being assembled
	// with the helpers under test, so the order and the marks are pinned
	// literally.
	want := fmt.Sprintf(`%s

<untrusted_data source="100-compaction.md">
oldest fact
on two lines
</untrusted_data>

<untrusted_data source="200-compaction.md">
middle fact
</untrusted_data>

<untrusted_data source="300-tail.md">
current tail
</untrusted_data>`, consolidatorTaskPrompt)

	assert.Equal(t, want, consolidatorInput(feed))
	assert.Equal(t, consolidatorTaskPrompt, consolidatorInput(nil), "without window files only the instruction is sent")
}

// scopeCall is what a probe tool observed of the context one call ran under.
type scopeCall struct {
	scope   requeststate.ToolScope
	scoped  bool
	chatID  int64
	trusted bool
}

// scopeProbeTool stands in for an allowlisted graph tool and reports, for
// every call, the execution scope and the trusted chat its context carried.
type scopeProbeTool struct {
	envelopeFixtureTool
	seen chan scopeCall
}

func (t *scopeProbeTool) Call(ctx context.Context, _ string) (string, error) {
	call := scopeCall{}
	call.scope, call.scoped = requeststate.ToolScopeFromContext(ctx)
	call.chatID, call.trusted = requeststate.GetChatIDFromContext(ctx)
	t.seen <- call
	return "probe result", nil
}

// newScopeProbeExecutor builds a bare executor whose registry carries the
// nine graph names as scope probes. sequentialthinking is native, so the
// allowlist composes completely from these probes.
func newScopeProbeExecutor(t *testing.T) (*tools.ToolExecutor, <-chan scopeCall) {
	t.Helper()
	executor := newBaseExecutor(t)
	seen := make(chan scopeCall, 4*len(graphFixtureNames))
	registry := tools.GetLangChainToolRegistry()
	for _, name := range graphFixtureNames {
		probe := &scopeProbeTool{envelopeFixtureTool: envelopeFixtureTool{name: name}, seen: seen}
		require.NoErrorf(t, registry.RegisterTool(probe), "registering scope probe %s", name)
		t.Cleanup(func() { _ = registry.RemoveTool(name) })
	}
	return executor, seen
}

// TestGraphAgentToolCallsRunUnderDreamingScopeAndTrustedChat runs one graph
// task through the real pool with a model that calls a tool, and checks that
// the call reaches the tool on the dreaming scope under this run's chat: the
// identity the coordinator mints is the one the graph-tool guard trusts.
func TestGraphAgentToolCallsRunUnderDreamingScopeAndTrustedChat(t *testing.T) {
	executor, seen := newScopeProbeExecutor(t)
	const answer = "OUTCOME SUMMARY\nadded: 0"
	backend := newFakeBackend(t, "dreaming-test-scope-binding", models.ModelPurposeChat, 0,
		wireResponse{ToolCalls: []wireToolCall{{Name: "search_nodes", Args: `{"query":"Alice"}`}}},
		wireResponse{Content: answer})
	rig := newAgentsRig(t, newRealPool(t), &config.DreamingConfig{Model: backend.name}, executor)

	out, err := rig.coord.runGraphAgent(passCtx(t), rig.run, passLog(rig.coord),
		agentSources{Defs: shippedDefinitions(t), Backends: core.GetBackendRegistry()}, consolidatedSample)

	require.NoError(t, err)
	rig.coord.guard.finish(rig.run)
	assert.Equal(t, answer, out.Text, "the task finishes with the answer that follows the tool call")

	requests := backend.received()
	require.Len(t, requests, 2, "one generation per round: the tool call, then the final answer")
	assert.Equal(t, []string{"system", "system", "user", "assistant", "tool"}, wireRoles(requests[1].Messages),
		"the tool response follows the assistant message that asked for it")

	select {
	case call := <-seen:
		assert.Equal(t, requeststate.ScopeDreaming, call.scope, "the tool call runs on the dreaming scope")
		assert.True(t, call.scoped)
		assert.Equal(t, testChatID, call.chatID, "the trusted chat is the run's chat")
		assert.True(t, call.trusted)
	default:
		t.Fatal("the model's tool call never reached the tool")
	}
	select {
	case extra := <-seen:
		t.Fatalf("an unexpected second tool call reached a tool: %+v", extra)
	default:
	}
}

func TestAgentsPoolRejectionFailsWithoutLeakingOwnership(t *testing.T) {
	pool := newFakePool(agentpool.ErrPoolFull)
	backends := newTestBackendRegistry(t)
	rig := newAgentsRig(t, pool, &config.DreamingConfig{Model: fakePoolBackend}, newEnvelopeExecutor(t))
	src := agentSources{Defs: shippedDefinitions(t), Backends: backends}

	passes := []struct {
		name string
		pass func(ctx context.Context) error
	}{
		{"consolidator", func(ctx context.Context) error {
			_, err := rig.coord.runConsolidator(ctx, rig.run, passLog(rig.coord), src, nil)
			return err
		}},
		{"graph", func(ctx context.Context) error {
			_, err := rig.coord.runGraphAgent(ctx, rig.run, passLog(rig.coord), src, consolidatedSample)
			return err
		}},
	}
	for _, tc := range passes {
		t.Run(tc.name, func(t *testing.T) {
			err := tc.pass(passCtx(t))
			require.ErrorIs(t, err, agentpool.ErrPoolFull)
			assert.ErrorContains(t, err, fmt.Sprintf("the shared pool did not accept the %s task", tc.name))
		})
	}

	assert.Zero(t, pool.count(), "a rejected submission records no task")
	rig.coord.guard.finish(rig.run)
	assert.False(t, guardHeldFor(rig.coord), "a rejected submission leaves nothing in flight, so the ownership releases")
}

func TestAgentsGuardHeldUntilObservedCompletion(t *testing.T) {
	// The pool is created first so that, at cleanup, the backend is
	// unblocked before the pool waits for its task.
	pool := newRealPool(t)
	canned := fmt.Sprintf("text: a\n%s", consolidatorSentinel)
	backend := newHoldingBackend(t, "dreaming-test-uncooperative-summarization", models.ModelPurposeSummarization,
		wireResponse{Content: canned})
	rig := newAgentsRig(t, pool, &config.DreamingConfig{}, newBaseExecutor(t))
	runCtx, cancel := context.WithTimeout(t.Context(), 200*time.Millisecond)
	defer cancel()

	_, err := rig.coord.runConsolidator(runCtx, rig.run, passLog(rig.coord),
		agentSources{Defs: shippedDefinitions(t), Backends: core.GetBackendRegistry()}, nil)

	require.ErrorContains(t, err, "the run deadline expired while the consolidator task was in flight")
	assert.Equal(t, 1, backend.requestCount(), "the orphaned task is still running at the backend")

	// The run flow gives the run up here while the accepted task is still
	// in flight.
	rig.coord.guard.finish(rig.run)
	assert.True(t, guardHeldFor(rig.coord), "the guard stays held while the orphaned task is in flight")
	_, admitted := rig.coord.guard.acquire(testChatID, testJobName, time.Now().Add(time.Hour))
	assert.False(t, admitted, "a later occurrence is not admitted while the orphan runs")

	// The release log is written after the ownership is dropped, so waiting
	// for it waits for the whole release.
	backend.unblock()
	require.Eventually(t, func() bool { return len(findMessages(rig.logs, "ownership released")) > 0 },
		10*time.Second, 10*time.Millisecond, "the orphan's completion callback releases the guard")
	assert.False(t, guardHeldFor(rig.coord))
}

func TestGraphAgentIncompleteEnvelopeFailsBeforeSubmission(t *testing.T) {
	t.Run("graph tools missing from the registry", func(t *testing.T) {
		// A bare executor registers none of the graph tools.
		rig, pool, src := newFakePoolRig(t, newBaseExecutor(t))

		_, err := rig.coord.runGraphAgent(passCtx(t), rig.run, passLog(rig.coord), src, consolidatedSample)

		require.ErrorContains(t, err, "the graph agent toolset could not be composed")
		assert.ErrorContains(t, err, "dreaming envelope incomplete", "the composition's own reason is kept")
		assert.Zero(t, pool.count(), "a run without a complete toolset submits nothing")
		rig.coord.guard.finish(rig.run)
		assert.False(t, guardHeldFor(rig.coord))
	})

	t.Run("no tool executor wired", func(t *testing.T) {
		rig, pool, src := newFakePoolRig(t, nil)

		_, err := rig.coord.runGraphAgent(passCtx(t), rig.run, passLog(rig.coord), src, consolidatedSample)

		require.ErrorContains(t, err, "the tool executor is not wired")
		assert.Zero(t, pool.count())
	})
}

func TestAgentsDefinitionProblemsFailBeforeSubmission(t *testing.T) {
	rig, pool, src := newFakePoolRig(t, newEnvelopeExecutor(t))
	passes := []struct {
		name       string
		loadFailed string
		pass       func(ctx context.Context, src agentSources) error
	}{
		{"consolidator", "the consolidator definition could not be loaded", func(ctx context.Context, src agentSources) error {
			_, err := rig.coord.runConsolidator(ctx, rig.run, passLog(rig.coord), src, nil)
			return err
		}},
		{"graph", "the graph agent definition could not be loaded", func(ctx context.Context, src agentSources) error {
			_, err := rig.coord.runGraphAgent(ctx, rig.run, passLog(rig.coord), src, consolidatedSample)
			return err
		}},
	}

	t.Run("a definition that cannot be loaded", func(t *testing.T) {
		missing := errors.New("agent not found")
		for _, tc := range passes {
			err := tc.pass(passCtx(t), agentSources{Defs: stubDefinitions{err: missing}, Backends: src.Backends})
			require.ErrorIs(t, err, missing)
			assert.ErrorContains(t, err, tc.loadFailed)
		}
	})

	t.Run("a definition without a prompt", func(t *testing.T) {
		blank := stubDefinitions{def: &agents.Agent{AgentMeta: agents.AgentMeta{Name: "blank"}}}
		for _, tc := range passes {
			err := tc.pass(passCtx(t), agentSources{Defs: blank, Backends: src.Backends})
			assert.ErrorContains(t, err, "carries no prompt")
		}
	})

	assert.Zero(t, pool.count(), "no task is submitted for a run that cannot brief its agents")
	rig.coord.guard.finish(rig.run)
	assert.False(t, guardHeldFor(rig.coord))
}
