package aletheia_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/aletheia"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/graph"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
)

const (
	harnessSystemInstructions = "PROTECTED-INSTRUCTIONS-MARKER"
	harnessProblemMarker      = "PROTECTED-PROBLEM-MARKER"
	harnessContextMarker      = "PROTECTED-CONTEXT-MARKER"
	harnessCriteriaMarker     = "PROTECTED-CRITERIA-MARKER"
)

type harnessToolCall struct {
	ID   string
	Name string
	Args string
}

func harnessCall(id, name, args string) harnessToolCall {
	return harnessToolCall{ID: id, Name: name, Args: args}
}

type scriptedResponse struct {
	status      int
	content     string
	reasoning   string
	toolCalls   []harnessToolCall
	legacyCall  bool
	usage       map[string]any
	started     chan struct{}
	release     chan struct{}
	startOnce   sync.Once
	releaseOnce sync.Once
}

func (r *scriptedResponse) signalStart() {
	if r.started != nil {
		r.startOnce.Do(func() { close(r.started) })
	}
}

func (r *scriptedResponse) unblock() {
	if r.release != nil {
		r.releaseOnce.Do(func() { close(r.release) })
	}
}

func roleContent(t *testing.T, decision, content string) string {
	t.Helper()
	raw, err := json.Marshal(map[string]string{"decision": decision, "content": content})
	require.NoError(t, err)
	return string(raw)
}

func roleResponse(t *testing.T, decision, content string, usage map[string]any) *scriptedResponse {
	t.Helper()
	return &scriptedResponse{content: roleContent(t, decision, content), usage: usage}
}

func textResponse(content string, usage map[string]any) *scriptedResponse {
	return &scriptedResponse{content: content, usage: usage}
}

func rawResponse(content string, usage map[string]any) *scriptedResponse {
	return &scriptedResponse{content: content, usage: usage}
}

func toolResponse(usage map[string]any, calls ...harnessToolCall) *scriptedResponse {
	return &scriptedResponse{toolCalls: calls, usage: usage}
}

func errorResponse(status int) *scriptedResponse {
	return &scriptedResponse{status: status}
}

func usageMap(prompt, completion, total int) map[string]any {
	return map[string]any{
		"prompt_tokens":     prompt,
		"completion_tokens": completion,
		"total_tokens":      total,
	}
}

func totalUsage(total int) map[string]any {
	return map[string]any{"total_tokens": total}
}

func fixedWidth(marker string, size int) string {
	if len(marker) > size {
		panic(fmt.Sprintf("marker %q exceeds size %d", marker, size))
	}
	return fmt.Sprintf("%s%s", marker, strings.Repeat("x", size-len(marker)))
}

type wireMessage struct {
	Role             string         `json:"role"`
	Content          string         `json:"content"`
	ReasoningContent string         `json:"reasoning_content"`
	ToolCalls        []wireToolCall `json:"tool_calls"`
	ToolCallID       string         `json:"tool_call_id"`
	Name             string         `json:"name"`
}

type wireToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type wireTool struct {
	Type     string `json:"type"`
	Function struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Parameters  json.RawMessage `json:"parameters"`
		Strict      bool            `json:"strict"`
	} `json:"function"`
}

type recordedRequest struct {
	Raw                 string
	Model               string
	Messages            []wireMessage
	Tools               []wireTool
	ToolChoice          json.RawMessage
	Functions           json.RawMessage
	ResponseFormat      json.RawMessage
	Temperature         *float64
	TopP                *float64
	FrequencyPenalty    *float64
	PresencePenalty     *float64
	ReasoningEffort     string
	MaxTokens           *int
	MaxCompletionTokens *int
	fields              map[string]json.RawMessage
}

func parseRecordedRequest(body []byte) recordedRequest {
	var parsed struct {
		Model               string          `json:"model"`
		Messages            []wireMessage   `json:"messages"`
		Tools               []wireTool      `json:"tools"`
		ToolChoice          json.RawMessage `json:"tool_choice"`
		Functions           json.RawMessage `json:"functions"`
		Temperature         *float64        `json:"temperature"`
		TopP                *float64        `json:"top_p"`
		FrequencyPenalty    *float64        `json:"frequency_penalty"`
		PresencePenalty     *float64        `json:"presence_penalty"`
		ReasoningEffort     string          `json:"reasoning_effort"`
		MaxTokens           *int            `json:"max_tokens"`
		MaxCompletionTokens *int            `json:"max_completion_tokens"`
		ResponseFormat      json.RawMessage `json:"response_format"`
	}
	_ = json.Unmarshal(body, &parsed)
	var fields map[string]json.RawMessage
	_ = json.Unmarshal(body, &fields)
	return recordedRequest{
		Raw:                 string(body),
		Model:               parsed.Model,
		Messages:            parsed.Messages,
		Tools:               parsed.Tools,
		ToolChoice:          parsed.ToolChoice,
		Functions:           parsed.Functions,
		ResponseFormat:      parsed.ResponseFormat,
		Temperature:         parsed.Temperature,
		TopP:                parsed.TopP,
		FrequencyPenalty:    parsed.FrequencyPenalty,
		PresencePenalty:     parsed.PresencePenalty,
		ReasoningEffort:     parsed.ReasoningEffort,
		MaxTokens:           parsed.MaxTokens,
		MaxCompletionTokens: parsed.MaxCompletionTokens,
		fields:              fields,
	}
}

func (r recordedRequest) hasField(name string) bool {
	_, present := r.fields[name]
	return present
}

func (r recordedRequest) toolNames() []string {
	names := make([]string, len(r.Tools))
	for i, tool := range r.Tools {
		names[i] = tool.Function.Name
	}
	return names
}

func (r recordedRequest) responseFormat(t *testing.T) map[string]any {
	t.Helper()
	require.NotEmpty(t, r.ResponseFormat, "request has no response_format")
	var format map[string]any
	require.NoError(t, json.Unmarshal(r.ResponseFormat, &format))
	return format
}

func (r recordedRequest) systemTexts() []string {
	var texts []string
	for _, msg := range r.Messages {
		if msg.Role == "system" {
			texts = append(texts, msg.Content)
		}
	}
	return texts
}

func (r recordedRequest) humanTexts() []string {
	var texts []string
	for _, msg := range r.Messages {
		if msg.Role == "user" {
			texts = append(texts, msg.Content)
		}
	}
	return texts
}

func (r recordedRequest) allContent() string {
	var builder strings.Builder
	for _, msg := range r.Messages {
		builder.WriteString(msg.Content)
		builder.WriteByte('\n')
		builder.WriteString(msg.ReasoningContent)
		builder.WriteByte('\n')
		for _, call := range msg.ToolCalls {
			builder.WriteString(call.Function.Name)
			builder.WriteByte('\n')
			builder.WriteString(call.Function.Arguments)
			builder.WriteByte('\n')
		}
	}
	return builder.String()
}

func humanJSON(t *testing.T, req recordedRequest) map[string]any {
	t.Helper()
	texts := req.humanTexts()
	require.NotEmpty(t, texts)
	var out map[string]any
	require.NoError(t, json.Unmarshal([]byte(texts[len(texts)-1]), &out))
	return out
}

func assertKeys(t *testing.T, got map[string]any, want ...string) {
	t.Helper()
	keys := make([]string, 0, len(got))
	for key := range got {
		keys = append(keys, key)
	}
	slices.Sort(keys)
	slices.Sort(want)
	assert.Equal(t, want, keys)
}

func harnessChatBody(model string, resp *scriptedResponse) (string, error) {
	message := map[string]any{"role": "assistant", "content": resp.content}
	if resp.reasoning != "" {
		message["reasoning_content"] = resp.reasoning
	}
	finishReason := "stop"
	if resp.legacyCall {
		finishReason = "function_call"
		message["function_call"] = map[string]any{"name": "lookup", "arguments": "{}"}
	}
	if len(resp.toolCalls) > 0 {
		finishReason = "tool_calls"
		calls := make([]map[string]any, len(resp.toolCalls))
		for i, call := range resp.toolCalls {
			calls[i] = map[string]any{
				"id":   call.ID,
				"type": "function",
				"function": map[string]any{
					"name":      call.Name,
					"arguments": call.Args,
				},
			}
		}
		message["tool_calls"] = calls
	}
	body := map[string]any{
		"id":      "chatcmpl-aletheia-public",
		"object":  "chat.completion",
		"created": 1700000000,
		"model":   model,
		"choices": []map[string]any{{
			"index":         0,
			"message":       message,
			"finish_reason": finishReason,
		}},
	}
	if resp.usage != nil {
		body["usage"] = resp.usage
	}
	raw, err := json.Marshal(body)
	if err != nil {
		return "", err
	}
	return string(raw), nil
}

type scriptedServer struct {
	t        *testing.T
	mu       sync.Mutex
	script   []*scriptedResponse
	next     int
	received []recordedRequest
	http     *httptest.Server
}

func newScriptedServer(t *testing.T, responses ...*scriptedResponse) *scriptedServer {
	t.Helper()
	server := &scriptedServer{t: t, script: responses}
	server.http = httptest.NewServer(http.HandlerFunc(server.serve))
	t.Cleanup(server.http.Close)
	for _, resp := range responses {
		if resp.release != nil {
			t.Cleanup(resp.unblock)
		}
	}
	return server
}

func (s *scriptedServer) push(responses ...*scriptedResponse) {
	s.mu.Lock()
	s.script = append(s.script, responses...)
	s.mu.Unlock()
	for _, resp := range responses {
		if resp.release != nil {
			s.t.Cleanup(resp.unblock)
		}
	}
}

func (s *scriptedServer) URL() string {
	return s.http.URL
}

func (s *scriptedServer) serve(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, "read failed", http.StatusInternalServerError)
		return
	}
	req := parseRecordedRequest(body)
	s.mu.Lock()
	s.received = append(s.received, req)
	index := s.next
	s.next++
	var resp *scriptedResponse
	if index < len(s.script) {
		resp = s.script[index]
	}
	s.mu.Unlock()

	w.Header().Set("Content-Type", "application/json")
	if resp == nil {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = io.WriteString(w, `{"error":{"message":"unexpected scripted request"}}`)
		return
	}
	resp.signalStart()
	if resp.release != nil {
		<-resp.release
	}
	if resp.status != 0 && resp.status != http.StatusOK {
		w.WriteHeader(resp.status)
		_, _ = io.WriteString(w, `{"error":{"message":"scripted provider failure"}}`)
		return
	}
	encoded, err := harnessChatBody(req.Model, resp)
	if err != nil {
		http.Error(w, "encode failed", http.StatusInternalServerError)
		return
	}
	_, _ = io.WriteString(w, encoded)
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

func defaultModelConfig(name, serverURL, model string) config.ModelConfig {
	return config.ModelConfig{
		Name:             name,
		URL:              serverURL,
		APIKey:           "test-key",
		Model:            model,
		Purpose:          models.ModelPurposeChat,
		ContextLength:    20000,
		MaxTokens:        500,
		Temperature:      0.3,
		TopP:             0.9,
		FrequencyPenalty: 0.2,
		PresencePenalty:  0.4,
		ThinkingMode:     "high",
		RequestTimeout:   "10s",
	}
}

func (s *scriptedServer) backend(
	t *testing.T,
	registry *core.BackendRegistry,
	name, model string,
	mutate func(*config.ModelConfig),
) *core.Backend {
	t.Helper()
	cfg := defaultModelConfig(name, s.URL(), model)
	if mutate != nil {
		mutate(&cfg)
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

func newTestPool(t *testing.T, workers int) *agentpool.AgentPool {
	t.Helper()
	pool := agentpool.New(
		agentpool.WithMaxWorkers(workers),
		agentpool.WithTaskTimeout(30*time.Second),
	)
	t.Cleanup(pool.StopAndWait)
	return pool
}

func validCompactionConfig(t *testing.T) config.CompactionConfig {
	t.Helper()
	return config.CompactionConfig{
		Enabled:           false,
		LeafEnabled:       false,
		TargetRatio:       0.5,
		TriggerRatio:      0.75,
		GenerationReserve: 200,
		ArchiveDir:        t.TempDir(),
	}
}

func newTestSolver(t *testing.T, deps aletheia.Dependencies, opts ...aletheia.Option) *aletheia.Solver {
	t.Helper()
	solver, err := aletheia.New(deps, opts...)
	require.NoError(t, err)
	return solver
}

type roleFixture struct {
	t          *testing.T
	registry   *core.BackendRegistry
	pool       *agentpool.AgentPool
	deps       aletheia.Dependencies
	compaction config.CompactionConfig
	generator  *scriptedServer
	verifier   *scriptedServer
	reviser    *scriptedServer
	genBackend *core.Backend
	verBackend *core.Backend
	revBackend *core.Backend
}

func newRoleFixture(t *testing.T, gen, ver, rev []*scriptedResponse) *roleFixture {
	t.Helper()
	registry := &core.BackendRegistry{}
	generator := newScriptedServer(t, gen...)
	verifier := newScriptedServer(t, ver...)
	reviser := newScriptedServer(t, rev...)
	genBackend := generator.backend(t, registry, "generator-backend", "generator-model", nil)
	verBackend := verifier.backend(t, registry, "verifier-backend", "verifier-model", nil)
	revBackend := reviser.backend(t, registry, "reviser-backend", "reviser-model", nil)
	pool := newTestPool(t, 2)
	compaction := validCompactionConfig(t)
	deps := aletheia.Dependencies{
		Backend:    genBackend,
		Registry:   registry,
		Pool:       pool,
		Compaction: compaction,
	}
	return &roleFixture{
		t:          t,
		registry:   registry,
		pool:       pool,
		deps:       deps,
		compaction: compaction,
		generator:  generator,
		verifier:   verifier,
		reviser:    reviser,
		genBackend: genBackend,
		verBackend: verBackend,
		revBackend: revBackend,
	}
}

func (f *roleFixture) solver(t *testing.T, extra ...aletheia.Option) *aletheia.Solver {
	t.Helper()
	opts := []aletheia.Option{
		aletheia.WithVerifierBackend(f.verBackend),
		aletheia.WithReviserBackend(f.revBackend),
	}
	opts = append(opts, extra...)
	return newTestSolver(t, f.deps, opts...)
}

func (f *roleFixture) requestCounts() (gen, ver, rev int) {
	return f.generator.count(), f.verifier.count(), f.reviser.count()
}

type scriptedExecutor struct {
	mu          sync.Mutex
	calls       []llms.ToolCall
	process     func(context.Context, llms.ToolCall) (any, error)
	entered     chan struct{}
	release     chan struct{}
	enteredOnce sync.Once
}

func (e *scriptedExecutor) ProcessToolCall(ctx context.Context, call llms.ToolCall) (any, error) {
	e.mu.Lock()
	e.calls = append(e.calls, call)
	e.mu.Unlock()
	if e.entered != nil {
		e.enteredOnce.Do(func() { close(e.entered) })
	}
	if e.release != nil {
		<-e.release
	}
	if e.process != nil {
		return e.process(ctx, call)
	}
	return []byte("ok"), nil
}

func (e *scriptedExecutor) callsCopy() []llms.ToolCall {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]llms.ToolCall(nil), e.calls...)
}

func (e *scriptedExecutor) callIDs() []string {
	calls := e.callsCopy()
	ids := make([]string, len(calls))
	for i, call := range calls {
		ids[i] = call.ID
	}
	return ids
}

func (e *scriptedExecutor) count() int {
	return len(e.callsCopy())
}

func testTool(name string) llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        name,
			Description: fmt.Sprintf("tool %s", name),
			Parameters:  map[string]any{"type": "object"},
		},
	}
}

func testTools(names ...string) []llms.Tool {
	tools := make([]llms.Tool, len(names))
	for i, name := range names {
		tools[i] = testTool(name)
	}
	return tools
}

type recordedEvent struct {
	Observer  string
	Kind      graph.EventKind
	GraphName string
	Node      graph.NodeID
	NodeLabel string
	Next      graph.NodeID
	Label     string
	Step      int
	Err       error
}

type eventRecorder struct {
	mu      sync.Mutex
	records []recordedEvent
}

func (r *eventRecorder) observer(label string) graph.Observer {
	return func(_ context.Context, event graph.Event) {
		r.mu.Lock()
		r.records = append(r.records, recordedEvent{
			Observer:  label,
			Kind:      event.Kind,
			GraphName: event.GraphName,
			Node:      event.Node,
			NodeLabel: event.NodeLabel,
			Next:      event.Next,
			Label:     event.Label,
			Step:      event.Step,
			Err:       event.Err,
		})
		r.mu.Unlock()
	}
}

func (r *eventRecorder) snapshot() []recordedEvent {
	r.mu.Lock()
	defer r.mu.Unlock()
	return append([]recordedEvent(nil), r.records...)
}

func (r *eventRecorder) reset() {
	r.mu.Lock()
	r.records = nil
	r.mu.Unlock()
}

func (r *eventRecorder) countKind(kind graph.EventKind) int {
	count := 0
	for _, record := range r.snapshot() {
		if record.Kind == kind {
			count++
		}
	}
	return count
}

func (r *eventRecorder) nodeEvents() []string {
	var out []string
	for _, record := range r.snapshot() {
		if record.Kind == graph.NodeStarted {
			out = append(out, string(record.Node))
		}
	}
	return out
}

func (r *eventRecorder) lastEvent() recordedEvent {
	records := r.snapshot()
	return records[len(records)-1]
}

func (r *eventRecorder) eventText() string {
	var builder strings.Builder
	for _, record := range r.snapshot() {
		builder.WriteString(string(record.Kind))
		builder.WriteByte(' ')
		builder.WriteString(record.GraphName)
		builder.WriteByte(' ')
		builder.WriteString(string(record.Node))
		builder.WriteByte(' ')
		builder.WriteString(record.NodeLabel)
		builder.WriteByte(' ')
		builder.WriteString(string(record.Next))
		builder.WriteByte(' ')
		builder.WriteString(record.Label)
		builder.WriteByte('\n')
	}
	return builder.String()
}

func assertNoSensitiveMarkers(t *testing.T, text string, markers ...string) {
	t.Helper()
	for _, marker := range markers {
		assert.NotContains(t, text, marker, "sensitive marker %q leaked", marker)
	}
}

func assertNoToolRequest(t *testing.T, req recordedRequest, label string) {
	t.Helper()
	assert.False(t, req.hasField("tools"), label)
	assert.False(t, req.hasField("functions"), label)
	assert.False(t, req.hasField("tool_choice"), label)
	assert.Empty(t, req.Tools, label)
	assert.Empty(t, req.Functions, label)
	assert.Empty(t, req.ToolChoice, label)
}

func assertSameWireSettings(t *testing.T, first, other recordedRequest, label string) {
	t.Helper()
	assert.Equal(t, first.Model, other.Model, label)
	assert.Equal(t, string(first.ResponseFormat), string(other.ResponseFormat), label)
	assert.Equal(t, first.Temperature, other.Temperature, label)
	assert.Equal(t, first.TopP, other.TopP, label)
	assert.Equal(t, first.FrequencyPenalty, other.FrequencyPenalty, label)
	assert.Equal(t, first.PresencePenalty, other.PresencePenalty, label)
	assert.Equal(t, first.ReasoningEffort, other.ReasoningEffort, label)
}

func archiveDirs(t *testing.T, archiveDir string) []string {
	t.Helper()
	entries, err := os.ReadDir(archiveDir)
	require.NoError(t, err)
	dirs := make([]string, 0, len(entries))
	for _, entry := range entries {
		require.True(t, entry.IsDir(), "unexpected archive entry %q", entry.Name())
		dirs = append(dirs, entry.Name())
	}
	slices.Sort(dirs)
	return dirs
}

func archiveContents(t *testing.T, archiveDir string) string {
	t.Helper()
	var builder strings.Builder
	err := filepath.WalkDir(archiveDir, func(path string, entry os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if entry.IsDir() {
			return nil
		}
		data, readErr := os.ReadFile(path)
		if readErr != nil {
			return readErr
		}
		builder.Write(data)
		return nil
	})
	require.NoError(t, err)
	return builder.String()
}

var generatorIdentityPattern = regexp.MustCompile(`^generator_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)
