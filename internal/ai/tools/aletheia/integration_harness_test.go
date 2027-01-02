package aletheia

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

type fixtureToolCall struct {
	ID   string
	Name string
	Args string
}

type scriptedReply struct {
	status      int
	content     string
	reasoning   string
	toolCalls   []fixtureToolCall
	usage       int
	started     chan struct{}
	release     chan struct{}
	startOnce   sync.Once
	releaseOnce sync.Once
	waitCancel  bool // hold the HTTP handler until the request context is canceled
}

func (r *scriptedReply) signalStart() {
	if r.started != nil {
		r.startOnce.Do(func() { close(r.started) })
	}
}

func (r *scriptedReply) unblock() {
	if r.release != nil {
		r.releaseOnce.Do(func() { close(r.release) })
	}
}

type wireMessage struct {
	Role             string `json:"role"`
	Content          string `json:"content"`
	ReasoningContent string `json:"reasoning_content"`
	ToolCalls        []struct {
		ID       string `json:"id"`
		Type     string `json:"type"`
		Function struct {
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		} `json:"function"`
	} `json:"tool_calls"`
	ToolCallID string `json:"tool_call_id"`
	Name       string `json:"name"`
}

type recordedRequest struct {
	Raw      string
	Model    string
	Messages []wireMessage
	Tools    []string
}

type scriptedServer struct {
	mu       sync.Mutex
	script   []*scriptedReply
	next     int
	received []recordedRequest
	http     *httptest.Server
}

func newScriptedServer(t *testing.T, replies ...*scriptedReply) *scriptedServer {
	t.Helper()
	server := &scriptedServer{script: replies}
	server.http = httptest.NewServer(http.HandlerFunc(server.serve))
	t.Cleanup(server.http.Close)
	t.Cleanup(server.unblockAll)
	return server
}

func (s *scriptedServer) unblockAll() {
	for _, reply := range s.script {
		if reply != nil {
			reply.unblock()
		}
	}
}

func (s *scriptedServer) URL() string { return s.http.URL }

func (s *scriptedServer) serve(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, "read failed", http.StatusInternalServerError)
		return
	}
	var parsed struct {
		Model    string        `json:"model"`
		Messages []wireMessage `json:"messages"`
		Tools    []struct {
			Function struct {
				Name string `json:"name"`
			} `json:"function"`
		} `json:"tools"`
	}
	_ = json.Unmarshal(body, &parsed)
	names := make([]string, 0, len(parsed.Tools))
	for _, tool := range parsed.Tools {
		names = append(names, tool.Function.Name)
	}
	s.mu.Lock()
	s.received = append(s.received, recordedRequest{
		Raw: string(body), Model: parsed.Model, Messages: parsed.Messages, Tools: names,
	})
	index := s.next
	s.next++
	var reply *scriptedReply
	if index < len(s.script) {
		reply = s.script[index]
	}
	s.mu.Unlock()

	w.Header().Set("Content-Type", "application/json")
	if reply == nil {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = io.WriteString(w, `{"error":{"message":"unexpected scripted request"}}`)
		return
	}
	reply.signalStart()
	if reply.release != nil {
		<-reply.release
	}
	if reply.waitCancel {
		<-r.Context().Done()
		w.WriteHeader(http.StatusRequestTimeout)
		return
	}
	if reply.status != 0 && reply.status != http.StatusOK {
		w.WriteHeader(reply.status)
		_, _ = io.WriteString(w, `{"error":{"message":"PROVIDER-SECRET-BODY-MARKER"}}`)
		return
	}
	message := map[string]any{"role": "assistant", "content": reply.content}
	if reply.reasoning != "" {
		message["reasoning_content"] = reply.reasoning
	}
	finish := "stop"
	if len(reply.toolCalls) > 0 {
		finish = "tool_calls"
		calls := make([]map[string]any, 0, len(reply.toolCalls))
		for _, call := range reply.toolCalls {
			calls = append(calls, map[string]any{
				"id": call.ID, "type": "function",
				"function": map[string]any{"name": call.Name, "arguments": call.Args},
			})
		}
		message["tool_calls"] = calls
	}
	payload := map[string]any{
		"id": "chatcmpl-aletheia-tool-test", "object": "chat.completion",
		"created": 1700000000, "model": parsed.Model,
		"choices": []map[string]any{{
			"index": 0, "message": message, "finish_reason": finish,
		}},
		"usage": map[string]any{
			"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": reply.usage,
		},
	}
	encoded, encodeErr := json.Marshal(payload)
	if encodeErr != nil {
		http.Error(w, "encode failed", http.StatusInternalServerError)
		return
	}
	_, _ = w.Write(encoded)
}

func (s *scriptedServer) requests() []recordedRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]recordedRequest(nil), s.received...)
}

func (s *scriptedServer) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.received)
}

func waitScriptedStart(t *testing.T, reply *scriptedReply) {
	t.Helper()
	select {
	case <-reply.started:
	case <-time.After(10 * time.Second):
		t.Fatal("timed out waiting for scripted request to start")
	}
}

func roleContent(t *testing.T, decision, content string) string {
	t.Helper()
	raw, err := json.Marshal(map[string]string{"decision": decision, "content": content})
	require.NoError(t, err)
	return string(raw)
}

func roleReply(t *testing.T, decision, content string, totalTokens int) *scriptedReply {
	t.Helper()
	return &scriptedReply{content: roleContent(t, decision, content), usage: totalTokens}
}

func toolCallReply(totalTokens int, calls ...fixtureToolCall) *scriptedReply {
	return &scriptedReply{toolCalls: calls, usage: totalTokens}
}

func registerIntegrationBackend(t *testing.T, registry *core.BackendRegistry, name, serverURL string, contextLength int) *core.Backend {
	t.Helper()
	cfg := config.ModelConfig{
		Name: name, Model: "test-model", URL: serverURL, APIKey: "test-key",
		Purpose: models.ModelPurposeDefault, ContextLength: contextLength, MaxTokens: 512,
		Temperature: 0.3, TopP: 0.9, FrequencyPenalty: 0.2, PresencePenalty: 0.4,
		RequestTimeout: "10s",
	}
	client, err := openai.New(
		openai.WithModel(cfg.Model),
		openai.WithBaseURL(cfg.URL),
		openai.WithToken(cfg.APIKey),
		openai.WithHTTPClient(&http.Client{Timeout: 10 * time.Second}),
	)
	require.NoError(t, err)
	require.NoError(t, registry.RegisterBackend(name, cfg, true, cfg.Purpose, client))
	backend, err := registry.GetBackend(name)
	require.NoError(t, err)
	return backend
}

func newIntegrationPool(t *testing.T) *agentpool.AgentPool {
	t.Helper()
	pool := agentpool.New(
		agentpool.WithMaxWorkers(4),
		agentpool.WithTaskTimeout(30*time.Second),
	)
	t.Cleanup(pool.StopAndWait)
	return pool
}

type integrationOffer struct {
	chatID   int64
	carriage *models.Carriage
}

type integrationRecordingSink struct {
	mu     sync.Mutex
	offers []integrationOffer
	notify chan integrationOffer
}

func newIntegrationRecordingSink() *integrationRecordingSink {
	return &integrationRecordingSink{notify: make(chan integrationOffer, 8)}
}

func (s *integrationRecordingSink) Offer(chatID int64, carriage *models.Carriage) error {
	offer := integrationOffer{chatID: chatID, carriage: carriage}
	s.mu.Lock()
	s.offers = append(s.offers, offer)
	s.mu.Unlock()
	s.notify <- offer
	return nil
}

var _ DeliverySink = (*integrationRecordingSink)(nil)

func (s *integrationRecordingSink) count() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.offers)
}

func waitForOffer(t *testing.T, sink *integrationRecordingSink) integrationOffer {
	t.Helper()
	select {
	case offer := <-sink.notify:
		require.NotNil(t, offer.carriage)
		return offer
	case <-time.After(10 * time.Second):
		t.Fatal("timed out waiting for terminal delivery")
		return integrationOffer{}
	}
}

func waitIntegrationJobIdle(t *testing.T, tool *Tool) {
	t.Helper()
	owner, ok := tool.admitter.(*jobOwner)
	require.True(t, ok, "production tool must expose the job owner")
	require.Eventually(t, func() bool { return owner.activeJobs() == 0 }, 10*time.Second, 10*time.Millisecond)
}

func integrationOutcomeEntry(t *testing.T, logs *observer.ObservedLogs) observer.LoggedEntry {
	t.Helper()
	var entries []observer.LoggedEntry
	for _, entry := range logs.All() {
		fields := entry.ContextMap()
		if fields["component"] != logComponent {
			continue
		}
		if _, ok := fields["duration_ms"]; ok {
			entries = append(entries, entry)
		}
	}
	require.Len(t, entries, 1, "expected exactly one aletheia outcome log entry")
	return entries[0]
}

func captureIntegrationLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	observedCore, logs := observer.New(zapcore.DebugLevel)
	logger := logging.GetLogger()
	original := logger.SugaredLogger
	logger.SugaredLogger = zap.New(observedCore).Sugar()
	t.Cleanup(func() { logger.SugaredLogger = original })
	return logs
}

func incomingCallContext(t *testing.T, chatID int64, actor string) context.Context {
	t.Helper()
	ctx := requeststate.SetRequestIDInContext(t.Context(), requeststate.GenerateRequestID(chatID))
	return requeststate.WithActor(ctx, actor)
}

func callArgs(t *testing.T, fields map[string]any) string {
	t.Helper()
	raw, err := json.Marshal(fields)
	require.NoError(t, err)
	return string(raw)
}

type integrationOptions struct {
	// generator is required in every scenario: it registers the generator
	// backend used for construction even when the scenario expects zero
	// generator requests (verify-only and solve-with-candidate cases).
	generator *scriptedServer
	// verifier is optional. Nil leaves VerifierBackend empty so it inherits
	// the generator backend.
	verifier *scriptedServer
	// reviser is optional. Nil leaves ReviserBackend empty so it inherits
	// the generator backend.
	reviser *scriptedServer
	// cfg, when nonzero, is authoritative: it must carry valid MaxSteps and
	// Timeout, and every non-empty role backend name must have a registered
	// backend (matching scripted server provided here, or empty to inherit).
	cfg        config.AletheiaConfig
	compaction config.CompactionConfig
	source     *fixtureToolSource
}

// newIntegrationToolForTest wires local registry backends, pool, compaction
// config, fixture source, integration recording sink, and the production tool constructor.
func newIntegrationToolForTest(t *testing.T, opts integrationOptions) (*Tool, *integrationRecordingSink) {
	t.Helper()
	require.NotNil(t, opts.generator, "every scenario must register a generator backend")

	cfg := opts.cfg
	if cfg == (config.AletheiaConfig{}) {
		cfg = config.DefaultAletheiaConfig()
		cfg.GeneratorBackend = "it-generator"
		if opts.verifier != nil {
			cfg.VerifierBackend = "it-verifier"
		} else {
			cfg.VerifierBackend = ""
		}
		if opts.reviser != nil {
			cfg.ReviserBackend = "it-reviser"
		} else {
			cfg.ReviserBackend = ""
		}
	}

	registry := &core.BackendRegistry{}
	registerIntegrationBackend(t, registry, cfg.GeneratorBackend, opts.generator.URL(), 200000)
	if opts.verifier != nil && cfg.VerifierBackend != "" {
		registerIntegrationBackend(t, registry, cfg.VerifierBackend, opts.verifier.URL(), 100000)
	}
	if opts.reviser != nil && cfg.ReviserBackend != "" {
		registerIntegrationBackend(t, registry, cfg.ReviserBackend, opts.reviser.URL(), 100000)
	}

	compaction := opts.compaction
	if compaction == (config.CompactionConfig{}) {
		compaction = config.CompactionConfig{
			TargetRatio: 0.5, TriggerRatio: 0.75,
			GenerationReserve: 200, ArchiveDir: t.TempDir(),
		}
	}
	source := opts.source
	if source == nil {
		source = newFixtureToolSource()
	}
	pool := newIntegrationPool(t) // registers t.Cleanup(pool.StopAndWait)
	sink := newIntegrationRecordingSink()

	tool, err := NewTool(Dependencies{
		Config:     cfg,
		Source:     source,
		Registry:   registry,
		Pool:       pool,
		Compaction: compaction,
		Sink:       sink,
	})
	require.NoError(t, err)
	t.Cleanup(func() {
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
		defer cancel()
		require.NoError(t, tool.Shutdown(shutdownCtx))
	})
	// Registered after Shutdown: t.Cleanup is LIFO, so held replies are
	// unblocked before tool.Shutdown drains jobs.
	for _, server := range []*scriptedServer{opts.generator, opts.verifier, opts.reviser} {
		if server != nil {
			t.Cleanup(server.unblockAll)
		}
	}
	return tool, sink
}

type fixtureTool struct {
	name  string
	call  func(context.Context, string) (string, error)
	calls atomic.Int64
}

func (f *fixtureTool) Name() string        { return f.name }
func (f *fixtureTool) Description() string { return fmt.Sprintf("integration fixture tool %s", f.name) }
func (f *fixtureTool) Call(ctx context.Context, input string) (string, error) {
	f.calls.Add(1)
	if f.call != nil {
		return f.call(ctx, input)
	}
	return "ok", nil
}
func (f *fixtureTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{Type: "function", Function: &llms.FunctionDefinition{
		Name: f.name, Description: f.Description(),
		Parameters: map[string]any{"type": "object", "properties": map[string]any{}},
	}}
}

type fixtureToolSource struct {
	mu      sync.Mutex
	order   []string
	tools   map[string]RoleTool
	lookups []string
}

func newFixtureToolSource(tools ...RoleTool) *fixtureToolSource {
	source := &fixtureToolSource{tools: make(map[string]RoleTool, len(tools))}
	for _, tool := range tools {
		source.add(tool)
	}
	return source
}

func (s *fixtureToolSource) add(tool RoleTool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	name := tool.Name()
	if _, exists := s.tools[name]; !exists {
		s.order = append(s.order, name)
	}
	s.tools[name] = tool
}

func (s *fixtureToolSource) ListTools() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.order...)
}

func (s *fixtureToolSource) GetTool(name string) (RoleTool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.lookups = append(s.lookups, name)
	tool, ok := s.tools[name]
	if !ok {
		return nil, fmt.Errorf("fixture tool %q not found", name)
	}
	return tool, nil
}

func (s *fixtureToolSource) lookupNames() []string {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]string(nil), s.lookups...)
}

func toolMessageContent(req recordedRequest, callID string) string {
	for _, msg := range req.Messages {
		if msg.Role == "tool" && msg.ToolCallID == callID {
			return msg.Content
		}
	}
	return ""
}
