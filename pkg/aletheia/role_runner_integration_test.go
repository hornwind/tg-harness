package aletheia

import (
	"context"
	"encoding/json"
	"errors"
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
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/structuredoutput"
)

const (
	runnerSystemMarker = "SYS-PROTECTED-MARKER"
	runnerTaskMarker   = "TASK-PROTECTED-MARKER"
)

type runnerToolCall struct {
	id   string
	name string
	args string
}

func runnerCall(id, name, args string) runnerToolCall {
	return runnerToolCall{id: id, name: name, args: args}
}

type runnerResponse struct {
	status    int
	content   string
	reasoning string
	toolCalls []runnerToolCall
	usage     map[string]any
	rawBody   string
	started   chan struct{}
	release   chan struct{}
}

func runnerTextReply(content string, usage map[string]any) *runnerResponse {
	return &runnerResponse{content: content, usage: usage}
}

func runnerToolReply(calls ...runnerToolCall) *runnerResponse {
	return &runnerResponse{toolCalls: calls}
}

func runnerToolReplyWithUsage(usage map[string]any, calls ...runnerToolCall) *runnerResponse {
	return &runnerResponse{toolCalls: calls, usage: usage}
}

func runnerErrorReply(status int) *runnerResponse {
	return &runnerResponse{status: status}
}

func runnerUsageMap(prompt, completion, total int) map[string]any {
	return map[string]any{
		"prompt_tokens":     prompt,
		"completion_tokens": completion,
		"total_tokens":      total,
	}
}

func runnerTotalUsage(total int) map[string]any {
	return map[string]any{"total_tokens": total}
}

func runnerPartialPromptUsage(prompt int) map[string]any {
	return map[string]any{"prompt_tokens": prompt}
}

func runnerFixedWidth(marker string, size int) string {
	if len(marker) > size {
		panic(fmt.Sprintf("marker %q exceeds size %d", marker, size))
	}
	return fmt.Sprintf("%s%s", marker, strings.Repeat("x", size-len(marker)))
}

type runnerWireMessage struct {
	Role             string               `json:"role"`
	Content          string               `json:"content"`
	ReasoningContent string               `json:"reasoning_content"`
	ToolCalls        []runnerWireToolCall `json:"tool_calls"`
	ToolCallID       string               `json:"tool_call_id"`
	Name             string               `json:"name"`
}

type runnerWireToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type runnerWireTool struct {
	Type     string `json:"type"`
	Function struct {
		Name        string          `json:"name"`
		Description string          `json:"description"`
		Parameters  json.RawMessage `json:"parameters"`
		Strict      bool            `json:"strict"`
	} `json:"function"`
}

type runnerWireRequest struct {
	fields              map[string]json.RawMessage
	Model               string
	Messages            []runnerWireMessage
	Tools               []runnerWireTool
	ToolChoice          json.RawMessage
	Functions           json.RawMessage
	Temperature         *float64
	TopP                *float64
	FrequencyPenalty    *float64
	PresencePenalty     *float64
	ReasoningEffort     string
	MaxTokens           *int
	MaxCompletionTokens *int
	ResponseFormat      json.RawMessage
}

func runnerParseRequest(body []byte) runnerWireRequest {
	var parsed struct {
		Model               string              `json:"model"`
		Messages            []runnerWireMessage `json:"messages"`
		Tools               []runnerWireTool    `json:"tools"`
		ToolChoice          json.RawMessage     `json:"tool_choice"`
		Functions           json.RawMessage     `json:"functions"`
		Temperature         *float64            `json:"temperature"`
		TopP                *float64            `json:"top_p"`
		FrequencyPenalty    *float64            `json:"frequency_penalty"`
		PresencePenalty     *float64            `json:"presence_penalty"`
		ReasoningEffort     string              `json:"reasoning_effort"`
		MaxTokens           *int                `json:"max_tokens"`
		MaxCompletionTokens *int                `json:"max_completion_tokens"`
		ResponseFormat      json.RawMessage     `json:"response_format"`
	}
	_ = json.Unmarshal(body, &parsed)
	var fields map[string]json.RawMessage
	_ = json.Unmarshal(body, &fields)
	return runnerWireRequest{
		fields:              fields,
		Model:               parsed.Model,
		Messages:            parsed.Messages,
		Tools:               parsed.Tools,
		ToolChoice:          parsed.ToolChoice,
		Functions:           parsed.Functions,
		Temperature:         parsed.Temperature,
		TopP:                parsed.TopP,
		FrequencyPenalty:    parsed.FrequencyPenalty,
		PresencePenalty:     parsed.PresencePenalty,
		ReasoningEffort:     parsed.ReasoningEffort,
		MaxTokens:           parsed.MaxTokens,
		MaxCompletionTokens: parsed.MaxCompletionTokens,
		ResponseFormat:      parsed.ResponseFormat,
	}
}

func (r runnerWireRequest) hasField(name string) bool {
	_, present := r.fields[name]
	return present
}

func (r runnerWireRequest) toolNames() []string {
	names := make([]string, len(r.Tools))
	for i, tool := range r.Tools {
		names[i] = tool.Function.Name
	}
	return names
}

func runnerResponseFormat(t *testing.T, req runnerWireRequest) map[string]any {
	t.Helper()
	require.NotEmpty(t, req.ResponseFormat)
	var format map[string]any
	require.NoError(t, json.Unmarshal(req.ResponseFormat, &format))
	return format
}

func runnerChatBody(model string, resp *runnerResponse) (string, error) {
	if resp.rawBody != "" {
		return resp.rawBody, nil
	}
	message := map[string]any{"role": "assistant", "content": resp.content}
	if resp.reasoning != "" {
		message["reasoning_content"] = resp.reasoning
	}
	finishReason := "stop"
	if len(resp.toolCalls) > 0 {
		finishReason = "tool_calls"
		calls := make([]map[string]any, len(resp.toolCalls))
		for i, call := range resp.toolCalls {
			calls[i] = map[string]any{
				"id":   call.id,
				"type": "function",
				"function": map[string]any{
					"name":      call.name,
					"arguments": call.args,
				},
			}
		}
		message["tool_calls"] = calls
	}
	body := map[string]any{
		"id":      "chatcmpl-runner",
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

type runnerServer struct {
	mu       sync.Mutex
	script   []*runnerResponse
	next     int
	received []runnerWireRequest
	http     *httptest.Server
}

func newRunnerServer(t *testing.T, responses ...*runnerResponse) *runnerServer {
	t.Helper()
	server := &runnerServer{script: responses}
	server.http = httptest.NewServer(http.HandlerFunc(server.serve))
	t.Cleanup(server.http.Close)
	return server
}

func (s *runnerServer) URL() string {
	return s.http.URL
}

func (s *runnerServer) serve(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, "read failed", http.StatusInternalServerError)
		return
	}
	req := runnerParseRequest(body)
	s.mu.Lock()
	s.received = append(s.received, req)
	index := s.next
	s.next++
	var resp *runnerResponse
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
	if resp.started != nil {
		close(resp.started)
	}
	if resp.started != nil || resp.release != nil {
		select {
		case <-resp.release:
		case <-r.Context().Done():
			return
		}
	}
	if resp.status != 0 && resp.status != http.StatusOK {
		w.WriteHeader(resp.status)
		_, _ = io.WriteString(w, `{"error":{"message":"scripted provider failure"}}`)
		return
	}
	encoded, err := runnerChatBody(req.Model, resp)
	if err != nil {
		http.Error(w, "encode failed", http.StatusInternalServerError)
		return
	}
	_, _ = io.WriteString(w, encoded)
}

func (s *runnerServer) requests() []runnerWireRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]runnerWireRequest(nil), s.received...)
}

func (s *runnerServer) requestCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.received)
}

func runnerRegisterBackend(
	t *testing.T,
	registry *core.BackendRegistry,
	name, serverURL, model string,
	mutate func(*config.ModelConfig),
) *core.Backend {
	t.Helper()
	cfg := config.ModelConfig{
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

func runnerNewPool(t *testing.T, taskTimeout time.Duration) *agentpool.AgentPool {
	t.Helper()
	opts := []agentpool.Option{agentpool.WithMaxWorkers(1)}
	if taskTimeout > 0 {
		opts = append(opts, agentpool.WithTaskTimeout(taskTimeout))
	}
	pool := agentpool.New(opts...)
	t.Cleanup(pool.StopAndWait)
	return pool
}

func runnerEdgePolicy(archiveDir string) config.CompactionConfig {
	return config.CompactionConfig{
		Enabled:           false,
		LeafEnabled:       false,
		TargetRatio:       0.5,
		TriggerRatio:      0.75,
		GenerationReserve: 200,
		ArchiveDir:        archiveDir,
	}
}

func runnerCompactionPolicy(archiveDir string) config.CompactionConfig {
	return config.CompactionConfig{
		Enabled:           false,
		LeafEnabled:       false,
		TargetRatio:       0.5,
		TriggerRatio:      0.65,
		GenerationReserve: 200,
		ArchiveDir:        archiveDir,
	}
}

func runnerSimpleFormat(t *testing.T, backend *core.Backend) structuredoutput.Format {
	t.Helper()
	protocol := mustRoleProtocol(t, "", nil)
	_, format, err := protocol.formatFor(roleGenerator, backend)
	require.NoError(t, err)
	return format
}

func runnerConfigFor(
	t *testing.T,
	backend *core.Backend,
	history func(runState) ([]llms.MessageContent, error),
	tools []llms.Tool,
	executor lightweight.ToolExecutor,
	decode func(string) (reply, error),
) roleConfig {
	t.Helper()
	if decode == nil {
		decode = func(raw string) (reply, error) {
			return reply{decision: "test-decision", content: raw}, nil
		}
	}
	return roleConfig{
		name:     "generator",
		backend:  backend,
		tools:    tools,
		executor: executor,
		format:   runnerSimpleFormat(t, backend),
		decode:   decode,
		history:  history,
	}
}

func runnerProtocolGeneratorConfig(
	t *testing.T,
	protocol *roleProtocol,
	backend *core.Backend,
	in generatorInput,
	tools []llms.Tool,
	executor lightweight.ToolExecutor,
) roleConfig {
	t.Helper()
	prepared, err := protocol.prepareGenerator(backend, in)
	require.NoError(t, err)
	return roleConfig{
		name:     "generator",
		backend:  backend,
		tools:    tools,
		executor: executor,
		format:   prepared.Format,
		decode: func(raw string) (reply, error) {
			decoded, err := protocol.decodeGenerator(raw)
			if err != nil {
				return reply{}, err
			}
			return reply{decision: decoded.Decision, content: decoded.Content}, nil
		},
		history: func(runState) ([]llms.MessageContent, error) {
			return slices.Clone(prepared.History), nil
		},
	}
}

func runnerStaticHistory(system, task string) func(runState) ([]llms.MessageContent, error) {
	return func(runState) ([]llms.MessageContent, error) {
		return []llms.MessageContent{
			llms.TextParts(llms.ChatMessageTypeSystem, system),
			llms.TextParts(llms.ChatMessageTypeHuman, task),
		}, nil
	}
}

// runnerExecutor is a scripted tool executor. It can block on release to
// model a worker that keeps running after its caller returns.
type runnerExecutor struct {
	mu          sync.Mutex
	calls       []llms.ToolCall
	process     func(context.Context, llms.ToolCall) (any, error)
	entered     chan struct{}
	release     chan struct{}
	enteredOnce sync.Once
}

func (e *runnerExecutor) ProcessToolCall(ctx context.Context, call llms.ToolCall) (any, error) {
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

func (e *runnerExecutor) callsCopy() []llms.ToolCall {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]llms.ToolCall(nil), e.calls...)
}

func (e *runnerExecutor) callCount() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return len(e.calls)
}

type runnerBoundRound struct {
	history         []llms.MessageContent
	capacity        int
	protectedPrefix int
}

type runnerBinderExecutor struct {
	mu     sync.Mutex
	rounds []runnerBoundRound
	bound  lightweight.ToolExecutor
}

func (e *runnerBinderExecutor) ProcessToolCall(context.Context, llms.ToolCall) (any, error) {
	return nil, errors.New("unexpected unbound dispatch")
}

func (e *runnerBinderExecutor) BindToolRound(round lightweight.ToolRound) lightweight.ToolExecutor {
	e.mu.Lock()
	e.rounds = append(e.rounds, runnerBoundRound{
		history:         append([]llms.MessageContent(nil), round.History...),
		capacity:        cap(round.History),
		protectedPrefix: round.ProtectedPrefix,
	})
	e.mu.Unlock()
	return e.bound
}

func (e *runnerBinderExecutor) roundsCopy() []runnerBoundRound {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]runnerBoundRound(nil), e.rounds...)
}

func runnerArchiveDirs(t *testing.T, archiveDir string) []string {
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

func runnerArchiveContents(t *testing.T, archiveDir string) string {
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

var runnerUUIDIdentityPattern = regexp.MustCompile(`^generator_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)

func TestRunRole_DirectAnswerRequestCaptureAndIndependentInvocations(t *testing.T) {
	protocol := mustRoleProtocol(t, "", nil)

	t.Run("json object mode and independent invocations", func(t *testing.T) {
		server := newRunnerServer(t,
			runnerTextReply(roleProtocolRawJSON(t, "propose", "CANDIDATE-ONE"), runnerUsageMap(11, 7, 18)),
			runnerTextReply(roleProtocolRawJSON(t, "unsolved", "CANDIDATE-TWO"), runnerUsageMap(21, 13, 34)),
		)
		registry := &core.BackendRegistry{}
		backend := runnerRegisterBackend(t, registry, "runner-direct", server.URL(), "gpt-4", nil)
		pool := runnerNewPool(t, 0)
		solver := &Solver{deps: Dependencies{
			Backend:    backend,
			Registry:   registry,
			Pool:       pool,
			Compaction: runnerEdgePolicy(t.TempDir()),
		}}
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{
			Problem:  "FIRST-PROBLEM-MARKER",
			Context:  "FIRST-CONTEXT",
			Criteria: "FIRST-CRITERIA",
		}, nil, nil)

		first, err := solver.runRole(t.Context(), cfg, runState{problem: "FIRST-PROBLEM-MARKER"})
		require.NoError(t, err)
		assert.Equal(t, generatorPropose, first.decision)
		assert.Equal(t, "CANDIDATE-ONE", first.content)
		assert.Equal(t, lightweight.TokenUsage{PromptTokens: 11, CompletionTokens: 7, TotalTokens: 18}, first.usage.working.Current)
		assert.Zero(t, first.usage.working.Compacted)
		assert.Zero(t, first.usage.summary)

		secondCfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{
			Problem: "SECOND-PROBLEM-MARKER",
		}, nil, nil)
		second, err := solver.runRole(t.Context(), secondCfg, runState{problem: "SECOND-PROBLEM-MARKER"})
		require.NoError(t, err)
		assert.Equal(t, generatorUnsolved, second.decision)
		assert.Equal(t, "CANDIDATE-TWO", second.content)
		assert.Equal(t, lightweight.TokenUsage{PromptTokens: 21, CompletionTokens: 13, TotalTokens: 34}, second.usage.working.Current)
		assert.Zero(t, second.usage.summary)

		requests := server.requests()
		require.Len(t, requests, 2)
		firstReq := requests[0]
		assert.Equal(t, "gpt-4", firstReq.Model)
		require.Len(t, firstReq.Messages, 2)
		assert.Equal(t, "system", firstReq.Messages[0].Role)
		assert.Equal(t, "user", firstReq.Messages[1].Role)
		assert.Contains(t, firstReq.Messages[0].Content, generatorDefaultBase)
		assert.Contains(t, firstReq.Messages[0].Content, `"decision"`)
		assert.Contains(t, firstReq.Messages[1].Content, "FIRST-PROBLEM-MARKER")
		assert.Equal(t, 1, strings.Count(firstReq.Messages[0].Content, `"additionalProperties":false`), "schema instructions must appear once")
		assert.False(t, firstReq.hasField("tools"))
		assert.False(t, firstReq.hasField("tool_choice"))
		assert.False(t, firstReq.hasField("functions"))
		assert.False(t, firstReq.hasField("max_tokens"))
		assert.False(t, firstReq.hasField("max_completion_tokens"))
		require.NotNil(t, firstReq.Temperature)
		assert.InDelta(t, 0.3, *firstReq.Temperature, 1e-6)
		require.NotNil(t, firstReq.FrequencyPenalty)
		assert.InDelta(t, 0.2, *firstReq.FrequencyPenalty, 1e-6)
		require.NotNil(t, firstReq.PresencePenalty)
		assert.InDelta(t, 0.4, *firstReq.PresencePenalty, 1e-6)
		assert.False(t, firstReq.hasField("top_p"), "the in-tree adapter does not serialize top_p; options are covered by unit tests")
		format := runnerResponseFormat(t, firstReq)
		assert.Equal(t, "json_object", format["type"])
		assert.NotContains(t, format, "json_schema")

		secondReq := requests[1]
		require.Len(t, secondReq.Messages, 2)
		assert.Contains(t, secondReq.Messages[1].Content, "SECOND-PROBLEM-MARKER")
		assert.NotContains(t, secondReq.Messages[1].Content, "FIRST-PROBLEM-MARKER")
		assert.NotContains(t, secondReq.Messages[0].Content, "FIRST-CONTEXT")
	})

	t.Run("json schema mode", func(t *testing.T) {
		server := newRunnerServer(t,
			runnerTextReply(roleProtocolRawJSON(t, "propose", "CANDIDATE-SCHEMA"), runnerUsageMap(5, 3, 8)),
		)
		registry := &core.BackendRegistry{}
		backend := runnerRegisterBackend(t, registry, "runner-schema", server.URL(), "gpt-4", func(cfg *config.ModelConfig) {
			cfg.JSONSchemaResponseFormat = true
		})
		pool := runnerNewPool(t, 0)
		solver := &Solver{deps: Dependencies{
			Backend:    backend,
			Registry:   registry,
			Pool:       pool,
			Compaction: runnerEdgePolicy(t.TempDir()),
		}}
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "SCHEMA-PROBLEM"}, nil, nil)

		got, err := solver.runRole(t.Context(), cfg, runState{problem: "SCHEMA-PROBLEM"})
		require.NoError(t, err)
		assert.Equal(t, generatorPropose, got.decision)
		requests := server.requests()
		require.Len(t, requests, 1)
		req := requests[0]
		format := runnerResponseFormat(t, req)
		assert.Equal(t, "json_schema", format["type"])
		schema, ok := format["json_schema"].(map[string]any)
		require.True(t, ok)
		assert.Equal(t, generatorSchemaName, schema["name"])
		assert.Equal(t, false, schema["strict"])
		assert.Equal(t, 0, strings.Count(req.Messages[0].Content, `"additionalProperties":false`), "json_schema mode must not duplicate the schema in the prompt")
		assert.False(t, req.hasField("tools"))
	})
}

func TestRunRole_ThinkingReplayAndProviderRejection(t *testing.T) {
	protocol := mustRoleProtocol(t, "", nil)

	t.Run("gpt-5 replays reasoning and tools in order", func(t *testing.T) {
		first := &runnerResponse{
			toolCalls: []runnerToolCall{runnerCall("call_reason", "lookup", `{"q":"x"}`)},
			reasoning: "PLAN-REASONING-MARKER",
			usage:     runnerUsageMap(10, 5, 15),
		}
		server := newRunnerServer(t,
			first,
			runnerTextReply(roleProtocolRawJSON(t, "propose", "FINAL-REASONED"), runnerUsageMap(20, 10, 30)),
		)
		registry := &core.BackendRegistry{}
		backend := runnerRegisterBackend(t, registry, "runner-thinking", server.URL(), "gpt-5", nil)
		pool := runnerNewPool(t, 0)
		solver := &Solver{deps: Dependencies{
			Backend:    backend,
			Registry:   registry,
			Pool:       pool,
			Compaction: runnerEdgePolicy(t.TempDir()),
		}}
		tools := []llms.Tool{simpleTool("lookup"), simpleTool("search")}
		executor := &runnerExecutor{process: func(context.Context, llms.ToolCall) (any, error) {
			return []byte("TOOL-RESULT"), nil
		}}
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "THINK-PROBLEM"}, tools, executor)

		got, err := solver.runRole(t.Context(), cfg, runState{problem: "THINK-PROBLEM"})
		require.NoError(t, err)
		assert.Equal(t, generatorPropose, got.decision)
		assert.Equal(t, "FINAL-REASONED", got.content)
		assert.Equal(t, 1, executor.callCount())

		requests := server.requests()
		require.Len(t, requests, 2)
		for i, req := range requests {
			assert.Equal(t, "gpt-5", req.Model, "request %d", i)
			assert.Equal(t, []string{"lookup", "search"}, req.toolNames(), "request %d", i)
			assert.Equal(t, "high", req.ReasoningEffort, "request %d", i)
			assert.False(t, req.hasField("temperature"), "request %d must omit temperature for reasoning models", i)
			assert.False(t, req.hasField("max_tokens"), "request %d", i)
			assert.False(t, req.hasField("max_completion_tokens"), "request %d", i)
			require.NotNil(t, req.FrequencyPenalty)
			assert.InDelta(t, 0.2, *req.FrequencyPenalty, 1e-6)
			require.NotNil(t, req.PresencePenalty)
			assert.InDelta(t, 0.4, *req.PresencePenalty, 1e-6)
			format := runnerResponseFormat(t, req)
			assert.Equal(t, "json_object", format["type"], "request %d", i)
		}
		assert.Equal(t, string(requests[0].ResponseFormat), string(requests[1].ResponseFormat))

		second := requests[1]
		var assistant *runnerWireMessage
		var toolMessage *runnerWireMessage
		for i := range second.Messages {
			msg := &second.Messages[i]
			if msg.Role == "assistant" && len(msg.ToolCalls) > 0 {
				assistant = msg
			}
			if msg.Role == "tool" {
				toolMessage = msg
			}
		}
		require.NotNil(t, assistant)
		assert.Equal(t, "PLAN-REASONING-MARKER", assistant.ReasoningContent)
		require.Len(t, assistant.ToolCalls, 1)
		assert.Equal(t, "call_reason", assistant.ToolCalls[0].ID)
		assert.Equal(t, "lookup", assistant.ToolCalls[0].Function.Name)
		assert.Equal(t, `{"q":"x"}`, assistant.ToolCalls[0].Function.Arguments)
		require.NotNil(t, toolMessage)
		assert.Equal(t, "call_reason", toolMessage.ToolCallID)
		assert.Equal(t, "TOOL-RESULT", toolMessage.Content)
	})

	t.Run("provider rejection returns error without retry", func(t *testing.T) {
		server := newRunnerServer(t, runnerErrorReply(http.StatusBadRequest))
		registry := &core.BackendRegistry{}
		backend := runnerRegisterBackend(t, registry, "runner-reject", server.URL(), "gpt-4", nil)
		pool := runnerNewPool(t, 0)
		solver := &Solver{deps: Dependencies{
			Backend:    backend,
			Registry:   registry,
			Pool:       pool,
			Compaction: runnerEdgePolicy(t.TempDir()),
		}}
		decodeCalls := 0
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "REJECT-PROBLEM"}, nil, nil)
		inner := cfg.decode
		cfg.decode = func(raw string) (reply, error) {
			decodeCalls++
			return inner(raw)
		}

		got, err := solver.runRole(t.Context(), cfg, runState{problem: "REJECT-PROBLEM"})
		require.Error(t, err)
		assert.Empty(t, got.content)
		assert.Zero(t, decodeCalls)
		providerErr, ok := errors.AsType[*openai.APIStatusError](err)
		require.True(t, ok, "expected provider status error, got %v", err)
		assert.Equal(t, http.StatusBadRequest, providerErr.StatusCode)
		assert.Len(t, server.requests(), 1)
		assert.Zero(t, got.usage.working.Current)
	})
}

func TestRunRole_ToolRoundExecutorAndProtocol(t *testing.T) {
	protocol := mustRoleProtocol(t, "", nil)

	newSolver := func(t *testing.T, serverURL string) (*Solver, *core.Backend) {
		t.Helper()
		registry := &core.BackendRegistry{}
		backend := runnerRegisterBackend(t, registry, "runner-tools", serverURL, "gpt-4", nil)
		pool := runnerNewPool(t, 0)
		return &Solver{deps: Dependencies{
			Backend:    backend,
			Registry:   registry,
			Pool:       pool,
			Compaction: runnerEdgePolicy(t.TempDir()),
		}}, backend
	}

	t.Run("successful calls preserve output structure and order", func(t *testing.T) {
		server := newRunnerServer(t,
			runnerToolReplyWithUsage(
				runnerUsageMap(10, 5, 15),
				runnerCall("call_a", "alpha", `{"x":1}`),
				runnerCall("call_b", "beta", `{}`),
			),
			runnerTextReply(roleProtocolRawJSON(t, "propose", "FINAL-TOOL-ANSWER"), runnerUsageMap(25, 12, 37)),
		)
		solver, backend := newSolver(t, server.URL())
		tools := []llms.Tool{simpleTool("alpha"), simpleTool("beta")}
		executor := &runnerExecutor{process: func(_ context.Context, call llms.ToolCall) (any, error) {
			switch call.FunctionCall.Name {
			case "alpha":
				return map[string]any{"ok": true, "n": 1}, nil
			case "beta":
				return []byte("RAW-BYTES"), nil
			default:
				return nil, fmt.Errorf("unexpected tool %q", call.FunctionCall.Name)
			}
		}}
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "TOOL-PROBLEM"}, tools, executor)

		got, err := solver.runRole(t.Context(), cfg, runState{problem: "TOOL-PROBLEM"})
		require.NoError(t, err)
		assert.Equal(t, generatorPropose, got.decision)
		assert.Equal(t, "FINAL-TOOL-ANSWER", got.content)
		assert.Equal(t, lightweight.TokenUsage{PromptTokens: 25, CompletionTokens: 12, TotalTokens: 37}, got.usage.working.Current)
		assert.Zero(t, got.usage.working.Compacted)
		assert.Zero(t, got.usage.summary)

		calls := executor.callsCopy()
		require.Len(t, calls, 2)
		assert.Equal(t, "call_a", calls[0].ID)
		assert.Equal(t, "call_b", calls[1].ID)

		requests := server.requests()
		require.Len(t, requests, 2)
		for i, req := range requests {
			assert.Equal(t, []string{"alpha", "beta"}, req.toolNames(), "request %d", i)
		}
		second := requests[1]
		var assistant *runnerWireMessage
		var toolMessages []runnerWireMessage
		for i := range second.Messages {
			msg := second.Messages[i]
			if msg.Role == "assistant" && len(msg.ToolCalls) > 0 {
				assistant = &second.Messages[i]
			}
			if msg.Role == "tool" {
				toolMessages = append(toolMessages, msg)
			}
		}
		require.NotNil(t, assistant)
		require.Len(t, assistant.ToolCalls, 2)
		assert.Equal(t, "call_a", assistant.ToolCalls[0].ID)
		assert.Equal(t, "alpha", assistant.ToolCalls[0].Function.Name)
		assert.Equal(t, "call_b", assistant.ToolCalls[1].ID)
		assert.Equal(t, "beta", assistant.ToolCalls[1].Function.Name)
		require.Len(t, toolMessages, 2)
		assert.Equal(t, "call_a", toolMessages[0].ToolCallID)
		assert.JSONEq(t, `{"ok":true,"n":1}`, toolMessages[0].Content)
		assert.Equal(t, "call_b", toolMessages[1].ToolCallID)
		assert.Equal(t, "RAW-BYTES", toolMessages[1].Content)
	})

	t.Run("executor refusal becomes one error result", func(t *testing.T) {
		server := newRunnerServer(t,
			runnerToolReply(runnerCall("call_bad", "forbidden", `{}`)),
			runnerTextReply(roleProtocolRawJSON(t, "propose", "RECOVERED-AFTER-REFUSAL"), runnerUsageMap(9, 4, 13)),
		)
		solver, backend := newSolver(t, server.URL())
		executor := &runnerExecutor{process: func(_ context.Context, call llms.ToolCall) (any, error) {
			if call.FunctionCall.Name != "alpha" {
				return nil, errors.New("executor refused undeclared tool")
			}
			return []byte("ok"), nil
		}}
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "REFUSAL-PROBLEM"}, []llms.Tool{simpleTool("alpha")}, executor)

		got, err := solver.runRole(t.Context(), cfg, runState{problem: "REFUSAL-PROBLEM"})
		require.NoError(t, err)
		assert.Equal(t, "RECOVERED-AFTER-REFUSAL", got.content)
		assert.Equal(t, 1, executor.callCount())
		requests := server.requests()
		require.Len(t, requests, 2)
		assert.Equal(t, []string{"alpha"}, requests[0].toolNames())
		var results []runnerWireMessage
		for _, msg := range requests[1].Messages {
			if msg.Role == "tool" {
				results = append(results, msg)
			}
		}
		require.Len(t, results, 1)
		assert.Equal(t, "call_bad", results[0].ToolCallID)
		assert.Equal(t, "executor refused undeclared tool", results[0].Content)
	})

	t.Run("round binder receives submitted prefix and protected boundary", func(t *testing.T) {
		server := newRunnerServer(t,
			runnerToolReplyWithUsage(runnerUsageMap(4, 2, 6), runnerCall("call_bind", "probe", `{}`)),
			runnerTextReply(roleProtocolRawJSON(t, "propose", "BOUND-FINAL"), runnerUsageMap(7, 3, 10)),
		)
		solver, backend := newSolver(t, server.URL())
		bound := &runnerExecutor{process: func(context.Context, llms.ToolCall) (any, error) {
			return []byte("BOUND-RESULT"), nil
		}}
		binder := &runnerBinderExecutor{bound: bound}
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "BINDER-PROBLEM"}, []llms.Tool{simpleTool("probe")}, binder)

		got, err := solver.runRole(t.Context(), cfg, runState{problem: "BINDER-PROBLEM"})
		require.NoError(t, err)
		assert.Equal(t, "BOUND-FINAL", got.content)
		rounds := binder.roundsCopy()
		require.Len(t, rounds, 1)
		round := rounds[0]
		assert.Equal(t, len(round.history), round.capacity, "the borrowed prefix must have no spare capacity")
		assert.Equal(t, 2, round.protectedPrefix)
		require.Len(t, round.history, 2)
		requests := server.requests()
		require.Len(t, requests, 2)
		require.Len(t, requests[0].Messages, 2)
		assert.Equal(t, string(round.history[0].Role), requests[0].Messages[0].Role)
		assert.Equal(t, "user", requests[0].Messages[1].Role)
		assert.Equal(t, llms.ChatMessageTypeHuman, round.history[1].Role)
		assert.Equal(t, requests[0].Messages[0].Content, roleProtocolMessageText(t, round.history[0]))
		assert.Equal(t, requests[0].Messages[1].Content, roleProtocolMessageText(t, round.history[1]))
		assert.Equal(t, 1, bound.callCount())
	})

	t.Run("context status call is routed through bound executor and can be refused", func(t *testing.T) {
		server := newRunnerServer(t,
			runnerToolReplyWithUsage(runnerTotalUsage(9000), runnerCall("call_ctx", "probe", `{}`)),
			runnerTextReply(roleProtocolRawJSON(t, "propose", "STATUS-FINAL"), runnerUsageMap(7, 3, 10)),
		)
		registry := &core.BackendRegistry{}
		backend := runnerRegisterBackend(t, registry, "runner-status", server.URL(), "gpt-4", func(cfg *config.ModelConfig) {
			cfg.ContextLength = 10000
		})
		pool := runnerNewPool(t, 0)
		solver := &Solver{deps: Dependencies{
			Backend:    backend,
			Registry:   registry,
			Pool:       pool,
			Compaction: runnerEdgePolicy(t.TempDir()),
		}}
		bound := &runnerExecutor{process: func(_ context.Context, call llms.ToolCall) (any, error) {
			if call.FunctionCall.Name == "context_status" {
				return nil, errors.New("context_status refused for this role")
			}
			return []byte("PROBE-OK"), nil
		}}
		binder := &runnerBinderExecutor{bound: bound}
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "STATUS-PROBLEM"}, []llms.Tool{simpleTool("probe")}, binder)

		got, err := solver.runRole(t.Context(), cfg, runState{problem: "STATUS-PROBLEM"})
		require.NoError(t, err)
		assert.Equal(t, "STATUS-FINAL", got.content)
		assert.Len(t, binder.roundsCopy(), 1)
		assert.Equal(t, 2, bound.callCount())

		requests := server.requests()
		require.Len(t, requests, 2)
		var assistant *runnerWireMessage
		var results []runnerWireMessage
		for i := range requests[1].Messages {
			msg := requests[1].Messages[i]
			if msg.Role == "assistant" && len(msg.ToolCalls) > 0 {
				assistant = &requests[1].Messages[i]
			}
			if msg.Role == "tool" {
				results = append(results, msg)
			}
		}
		require.NotNil(t, assistant)
		require.Len(t, assistant.ToolCalls, 2)
		assert.Equal(t, "probe", assistant.ToolCalls[0].Function.Name)
		assert.Equal(t, contextstatus.ToolName, assistant.ToolCalls[1].Function.Name)
		assert.True(t, strings.HasPrefix(assistant.ToolCalls[1].ID, "call_ctxstatus_"))
		require.Len(t, results, 2)
		assert.Equal(t, "call_ctx", results[0].ToolCallID)
		assert.Equal(t, "PROBE-OK", results[0].Content)
		assert.Equal(t, assistant.ToolCalls[1].ID, results[1].ToolCallID)
		assert.Equal(t, "context_status refused for this role", results[1].Content)
	})
}

var errRunnerDecodeIntegration = errors.New("runner decode integration failure")

func TestRunRole_ResponseClassification(t *testing.T) {
	protocol := mustRoleProtocol(t, "", nil)

	newClassificationSolver := func(t *testing.T, serverURL string) (*Solver, *core.Backend) {
		t.Helper()
		registry := &core.BackendRegistry{}
		backend := runnerRegisterBackend(t, registry, "runner-classify", serverURL, "gpt-4", nil)
		pool := runnerNewPool(t, 0)
		return &Solver{deps: Dependencies{
			Backend:    backend,
			Registry:   registry,
			Pool:       pool,
			Compaction: runnerEdgePolicy(t.TempDir()),
		}}, backend
	}

	t.Run("malformed terminal text surfaces validation error", func(t *testing.T) {
		cases := []struct {
			name    string
			content string
		}{
			{name: "empty content", content: ""},
			{name: "malformed json", content: "not-json"},
			{name: "whitespace text", content: "   "},
			{name: "blank content in valid object", content: `{"decision":"propose","content":"   "}`},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				server := newRunnerServer(t, runnerTextReply(tc.content, runnerUsageMap(4, 2, 6)))
				solver, backend := newClassificationSolver(t, server.URL())
				cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "CLASSIFY-PROBLEM"}, nil, nil)

				got, err := solver.runRole(t.Context(), cfg, runState{problem: "CLASSIFY-PROBLEM"})
				require.Error(t, err)
				assert.Empty(t, got.content)
				validation, ok := errors.AsType[*structuredoutput.ValidationError](err)
				require.True(t, ok, "expected validation error, got %T: %v", err, err)
				assert.NotEmpty(t, validation.CorrectionMessage())
				assert.Len(t, server.requests(), 1, "the interim runner must not retry malformed output")
			})
		}
	})

	t.Run("non-validation decode failure stops", func(t *testing.T) {
		server := newRunnerServer(t, runnerTextReply(roleProtocolRawJSON(t, "propose", "VALID"), runnerUsageMap(4, 2, 6)))
		solver, backend := newClassificationSolver(t, server.URL())
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "DECODE-PROBLEM"}, nil, nil)
		cfg.decode = func(string) (reply, error) {
			return reply{}, errRunnerDecodeIntegration
		}

		got, err := solver.runRole(t.Context(), cfg, runState{problem: "DECODE-PROBLEM"})
		require.ErrorIs(t, err, errRunnerDecodeIntegration)
		assert.Empty(t, got.content)
		assert.Len(t, server.requests(), 1)
	})

	t.Run("provider error never reaches decoder", func(t *testing.T) {
		server := newRunnerServer(t, runnerErrorReply(http.StatusInternalServerError))
		solver, backend := newClassificationSolver(t, server.URL())
		decodeCalls := 0
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "PROVIDER-PROBLEM"}, nil, nil)
		cfg.decode = func(string) (reply, error) {
			decodeCalls++
			return reply{}, nil
		}

		_, err := solver.runRole(t.Context(), cfg, runState{problem: "PROVIDER-PROBLEM"})
		require.Error(t, err)
		assert.Zero(t, decodeCalls)
		assert.Len(t, server.requests(), 1)
	})

	t.Run("empty choices is a technical error", func(t *testing.T) {
		server := newRunnerServer(t, &runnerResponse{
			rawBody: `{"id":"chatcmpl-empty","object":"chat.completion","created":1,"model":"gpt-4","choices":[]}`,
		})
		solver, backend := newClassificationSolver(t, server.URL())
		decodeCalls := 0
		cfg := runnerProtocolGeneratorConfig(t, protocol, backend, generatorInput{Problem: "EMPTY-CHOICES-PROBLEM"}, nil, nil)
		cfg.decode = func(string) (reply, error) {
			decodeCalls++
			return reply{}, nil
		}

		got, err := solver.runRole(t.Context(), cfg, runState{problem: "EMPTY-CHOICES-PROBLEM"})
		require.Error(t, err)
		assert.Empty(t, got.content)
		assert.Zero(t, decodeCalls)
		_, isValidation := errors.AsType[*structuredoutput.ValidationError](err)
		assert.False(t, isValidation)
		assert.Len(t, server.requests(), 1)
	})
}

func runnerCompactionFixture(t *testing.T, archiveDir string, working, summaries *runnerServer) (*Solver, *core.Backend) {
	t.Helper()
	return runnerCompactionFixtureWithPolicy(t, working, summaries, runnerCompactionPolicy(archiveDir))
}

func runnerCompactionFixtureWithPolicy(
	t *testing.T,
	working, summaries *runnerServer,
	policy config.CompactionConfig,
) (*Solver, *core.Backend) {
	t.Helper()
	registry := &core.BackendRegistry{}
	backend := runnerRegisterBackend(t, registry, "runner-work", working.URL(), "gpt-4", func(cfg *config.ModelConfig) {
		cfg.ContextLength = 1400
	})
	runnerRegisterBackend(t, registry, "runner-summary", summaries.URL(), "gpt-4", func(cfg *config.ModelConfig) {
		cfg.Purpose = models.ModelPurposeSummarization
		cfg.ContextLength = 8000
	})
	pool := runnerNewPool(t, 0)
	return &Solver{deps: Dependencies{
		Backend:    backend,
		Registry:   registry,
		Pool:       pool,
		Compaction: policy,
	}}, backend
}

func TestRunRole_CompactionAlwaysOnAndArchive(t *testing.T) {
	archiveDir := t.TempDir()
	working := newRunnerServer(t,
		runnerToolReplyWithUsage(runnerUsageMap(6, 4, 10), runnerCall("call_c1", "probe", `{}`)),
		runnerToolReplyWithUsage(runnerUsageMap(9, 6, 15), runnerCall("call_c2", "probe", `{}`)),
		runnerTextReply("FINAL-AFTER-COMPACTION", runnerUsageMap(5, 3, 8)),
	)
	summaries := newRunnerServer(t, runnerTextReply("SUMMARY-MARKER", runnerUsageMap(3, 4, 7)))
	solver, backend := runnerCompactionFixture(t, archiveDir, working, summaries)
	tools := []llms.Tool{simpleTool("probe")}
	executor := &runnerExecutor{process: func(_ context.Context, call llms.ToolCall) (any, error) {
		if call.ID == "call_c1" {
			return []byte(runnerFixedWidth("REMOVED-TOOL-MARKER", 650)), nil
		}
		return []byte(runnerFixedWidth("RETAINED-TOOL-MARKER", 100)), nil
	}}
	cfg := runnerConfigFor(t, backend,
		runnerStaticHistory(runnerFixedWidth(runnerSystemMarker, 50), runnerFixedWidth(runnerTaskMarker, 200)),
		tools, executor, nil)

	got, err := solver.runRole(t.Context(), cfg, runState{})
	require.NoError(t, err)
	assert.Equal(t, "FINAL-AFTER-COMPACTION", got.content)
	assert.Equal(t, "test-decision", got.decision)
	assert.Equal(t, lightweight.ExecutionUsage{
		Compacted: lightweight.TokenUsage{PromptTokens: 9, CompletionTokens: 6, TotalTokens: 15},
		Current:   lightweight.TokenUsage{PromptTokens: 5, CompletionTokens: 3, TotalTokens: 8},
	}, got.usage.working)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 3, CompletionTokens: 4, TotalTokens: 7}, got.usage.summary)

	workingRequests := working.requests()
	require.Len(t, workingRequests, 3)
	assert.Equal(t, 1, summaries.requestCount())
	summaryReq := summaries.requests()[0]
	assert.False(t, summaryReq.hasField("tools"), "compaction must not advertise tools")
	assert.Contains(t, summaryReq.Messages[1].Content, "REMOVED-TOOL-MARKER")
	for i, req := range workingRequests {
		assert.Equal(t, []string{"probe"}, req.toolNames(), "working request %d", i)
	}
	third := workingRequests[2]
	require.Len(t, third.Messages, 5)
	assert.Equal(t, "system", third.Messages[0].Role)
	assert.Contains(t, third.Messages[0].Content, runnerSystemMarker)
	assert.Contains(t, third.Messages[1].Content, runnerTaskMarker)
	assert.Equal(t, "user", third.Messages[2].Role)
	assert.Contains(t, third.Messages[2].Content, "SUMMARY-MARKER")
	assert.Contains(t, third.Messages[2].Content, "Earlier session history was compacted.")
	assert.Equal(t, "assistant", third.Messages[3].Role)
	assert.Equal(t, "tool", third.Messages[4].Role)
	assert.Contains(t, third.Messages[4].Content, "RETAINED-TOOL-MARKER")
	for _, msg := range third.Messages {
		assert.NotContains(t, msg.Content, "REMOVED-TOOL-MARKER")
	}

	dirs := runnerArchiveDirs(t, archiveDir)
	require.Len(t, dirs, 1)
	assert.Regexp(t, runnerUUIDIdentityPattern, dirs[0])
	archived := runnerArchiveContents(t, archiveDir)
	assert.Contains(t, archived, "REMOVED-TOOL-MARKER")
}

func TestRunRole_CompactionSmallInputSkipsSummaryAndTools(t *testing.T) {
	archiveDir := t.TempDir()
	working := newRunnerServer(t, runnerTextReply("SMALL-FINAL", runnerUsageMap(4, 2, 6)))
	summaries := newRunnerServer(t)
	solver, backend := runnerCompactionFixture(t, archiveDir, working, summaries)
	history := runnerStaticHistory(runnerFixedWidth(runnerSystemMarker, 50), runnerFixedWidth(runnerTaskMarker, 200))
	cfg := runnerConfigFor(t, backend, history, nil, &runnerExecutor{}, nil)

	got, err := solver.runRole(t.Context(), cfg, runState{})
	require.NoError(t, err)
	assert.Equal(t, "SMALL-FINAL", got.content)
	assert.Zero(t, summaries.requestCount())
	assert.Zero(t, got.usage.summary)
	requests := working.requests()
	require.Len(t, requests, 1)
	assert.False(t, requests[0].hasField("tools"))
	require.Len(t, requests[0].Messages, 2)
	assert.Equal(t, "system", requests[0].Messages[0].Role)
	assert.Contains(t, requests[0].Messages[0].Content, runnerSystemMarker)
	assert.Equal(t, "user", requests[0].Messages[1].Role)
	assert.Contains(t, requests[0].Messages[1].Content, runnerTaskMarker)
	entries, err := os.ReadDir(archiveDir)
	require.NoError(t, err)
	assert.Empty(t, entries)
}

func TestRunRole_CompactionInlineOnOneWorker(t *testing.T) {
	archiveDir := t.TempDir()
	working := newRunnerServer(t,
		runnerToolReplyWithUsage(runnerUsageMap(6, 4, 10), runnerCall("call_i1", "probe", `{}`)),
		runnerToolReplyWithUsage(runnerUsageMap(9, 6, 15), runnerCall("call_i2", "probe", `{}`)),
		runnerTextReply("FINAL-INLINE-1", runnerUsageMap(5, 3, 8)),
		runnerToolReplyWithUsage(runnerUsageMap(6, 4, 10), runnerCall("call_i3", "probe", `{}`)),
		runnerToolReplyWithUsage(runnerUsageMap(9, 6, 15), runnerCall("call_i4", "probe", `{}`)),
		runnerTextReply("FINAL-INLINE-2", runnerUsageMap(5, 3, 8)),
	)
	summaries := newRunnerServer(t,
		runnerTextReply("INLINE-SUMMARY-1", runnerUsageMap(3, 4, 7)),
		runnerTextReply("INLINE-SUMMARY-2", runnerUsageMap(3, 4, 7)),
	)
	registry := &core.BackendRegistry{}
	backend := runnerRegisterBackend(t, registry, "runner-inline-work", working.URL(), "gpt-4", func(cfg *config.ModelConfig) {
		cfg.ContextLength = 1400
	})
	runnerRegisterBackend(t, registry, "runner-inline-summary", summaries.URL(), "gpt-4", func(cfg *config.ModelConfig) {
		cfg.Purpose = models.ModelPurposeSummarization
		cfg.ContextLength = 8000
	})
	pool := runnerNewPool(t, 0)
	solver := &Solver{deps: Dependencies{
		Backend:    backend,
		Registry:   registry,
		Pool:       pool,
		Compaction: runnerCompactionPolicy(archiveDir),
	}}
	tools := []llms.Tool{simpleTool("probe")}
	executor := &runnerExecutor{process: func(_ context.Context, call llms.ToolCall) (any, error) {
		if call.ID == "call_i1" || call.ID == "call_i3" {
			return []byte(runnerFixedWidth("INLINE-REMOVED", 650)), nil
		}
		return []byte(runnerFixedWidth("INLINE-RETAINED", 100)), nil
	}}
	cfg := runnerConfigFor(t, backend,
		runnerStaticHistory(runnerFixedWidth(runnerSystemMarker, 50), runnerFixedWidth(runnerTaskMarker, 200)),
		tools, executor, nil)

	runWithDeadline := func(t *testing.T, wantContent string) {
		t.Helper()
		ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
		defer cancel()
		type outcome struct {
			result reply
			err    error
		}
		done := make(chan outcome, 1)
		go func() {
			result, err := solver.runRole(ctx, cfg, runState{})
			done <- outcome{result: result, err: err}
		}()
		select {
		case out := <-done:
			require.NoError(t, out.err)
			require.Equal(t, wantContent, out.result.content)
		case <-time.After(3 * time.Second):
			cancel()
			t.Fatal("inline summary deadlocked on a one-worker pool")
		}
	}
	runWithDeadline(t, "FINAL-INLINE-1")
	runWithDeadline(t, "FINAL-INLINE-2")

	assert.Equal(t, 2, summaries.requestCount())
	for _, req := range summaries.requests() {
		assert.False(t, req.hasField("tools"))
	}
	for _, req := range working.requests() {
		assert.Equal(t, []string{"probe"}, req.toolNames())
	}
	dirs := runnerArchiveDirs(t, archiveDir)
	require.Len(t, dirs, 2)
	assert.NotEqual(t, dirs[0], dirs[1])
	for _, dir := range dirs {
		assert.Regexp(t, runnerUUIDIdentityPattern, dir)
	}
	assert.Contains(t, runnerArchiveContents(t, archiveDir), "INLINE-REMOVED")
}

func TestRunRole_CompactionInitializationFailure(t *testing.T) {
	t.Run("invalid context capacity", func(t *testing.T) {
		working := newRunnerServer(t, runnerTextReply("MUST-NOT-RUN", nil))
		registry := &core.BackendRegistry{}
		backend := runnerRegisterBackend(t, registry, "runner-tiny", working.URL(), "gpt-4", func(cfg *config.ModelConfig) {
			cfg.ContextLength = 2
		})
		pool := runnerNewPool(t, 0)
		solver := &Solver{deps: Dependencies{
			Backend:    backend,
			Registry:   registry,
			Pool:       pool,
			Compaction: runnerCompactionPolicy(t.TempDir()),
		}}
		cfg := runnerConfigFor(t, backend,
			runnerStaticHistory("sys", "task"), nil, nil, nil)

		got, err := solver.runRole(t.Context(), cfg, runState{})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "initialize role session")
		assert.Contains(t, err.Error(), "derive session compaction limits")
		assert.Empty(t, got.content)
		assert.Zero(t, working.requestCount())
	})

	t.Run("nil registry", func(t *testing.T) {
		working := newRunnerServer(t, runnerTextReply("MUST-NOT-RUN", nil))
		backend := runnerRegisterBackend(t, &core.BackendRegistry{}, "runner-nil-registry", working.URL(), "gpt-4", nil)
		pool := runnerNewPool(t, 0)
		solver := &Solver{deps: Dependencies{
			Backend:    backend,
			Registry:   nil,
			Pool:       pool,
			Compaction: runnerCompactionPolicy(t.TempDir()),
		}}
		cfg := runnerConfigFor(t, backend,
			runnerStaticHistory("sys", "task"), nil, nil, nil)

		_, err := solver.runRole(t.Context(), cfg, runState{})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "initialize role session")
		assert.Contains(t, err.Error(), "requires a backend registry")
		assert.Zero(t, working.requestCount())
	})
}

func TestRunRole_CompactionStorageRefusal(t *testing.T) {
	archiveRoot := filepath.Join(t.TempDir(), "archive-root")
	require.NoError(t, os.WriteFile(archiveRoot, []byte("not a directory"), 0o600))
	working := newRunnerServer(t,
		runnerToolReplyWithUsage(runnerUsageMap(6, 4, 10), runnerCall("call_s1", "probe", `{}`)),
		runnerToolReplyWithUsage(runnerUsageMap(9, 6, 15), runnerCall("call_s2", "probe", `{}`)),
		runnerTextReply("MUST-NOT-BE-ACCEPTED", nil),
	)
	summaries := newRunnerServer(t, runnerTextReply("UNUSED-SUMMARY", nil))
	solver, backend := runnerCompactionFixture(t, archiveRoot, working, summaries)
	executor := &runnerExecutor{process: func(_ context.Context, call llms.ToolCall) (any, error) {
		if call.ID == "call_s1" {
			return []byte(runnerFixedWidth("STORAGE-ROUND-1", 700)), nil
		}
		return []byte(runnerFixedWidth("STORAGE-ROUND-2", 700)), nil
	}}
	cfg := runnerConfigFor(t, backend,
		runnerStaticHistory(runnerFixedWidth(runnerSystemMarker, 50), runnerFixedWidth(runnerTaskMarker, 200)),
		[]llms.Tool{simpleTool("probe")}, executor, nil)

	got, err := solver.runRole(t.Context(), cfg, runState{})
	require.ErrorIs(t, err, lightweight.ErrCompactionStorageFailed)
	assert.Empty(t, got.decision)
	assert.Empty(t, got.content)
	assert.Equal(t, 2, working.requestCount(), "no fallback request may follow a storage failure")
	assert.Zero(t, summaries.requestCount())
	assert.Equal(t, 2, executor.callCount())
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 9, CompletionTokens: 6, TotalTokens: 15}, got.usage.working.Current)
}

func TestRunRole_CompactionMandatoryBudget(t *testing.T) {
	working := newRunnerServer(t, runnerTextReply("MUST-NOT-RUN", nil))
	summaries := newRunnerServer(t)
	solver, backend := runnerCompactionFixture(t, t.TempDir(), working, summaries)
	initial := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem, runnerFixedWidth("SYS-MANDATORY", 50)),
		llms.TextParts(llms.ChatMessageTypeHuman, runnerFixedWidth("TASK-MANDATORY", 3000)),
	}
	var built []llms.MessageContent
	history := func(runState) ([]llms.MessageContent, error) {
		built = append([]llms.MessageContent(nil), initial...)
		return built, nil
	}
	cfg := runnerConfigFor(t, backend, history, nil, nil, nil)

	got, err := solver.runRole(t.Context(), cfg, runState{})
	require.ErrorIs(t, err, lightweight.ErrMandatoryBudgetExceeded)
	assert.Empty(t, got.decision)
	assert.Zero(t, working.requestCount())
	assert.Zero(t, summaries.requestCount())
	require.Len(t, built, len(initial))
	for i := range initial {
		assert.Equal(t, roleProtocolMessageText(t, initial[i]), roleProtocolMessageText(t, built[i]))
	}
}

func TestRunRole_CompactionStormPropagation(t *testing.T) {
	hugeSummary := strings.Repeat("S", 5000)
	working := newRunnerServer(t,
		runnerToolReplyWithUsage(runnerTotalUsage(10), runnerCall("call_st1", "probe", `{}`)),
		runnerToolReplyWithUsage(runnerTotalUsage(15), runnerCall("call_st2", "probe", `{}`)),
		runnerToolReplyWithUsage(runnerTotalUsage(8), runnerCall("call_st3", "probe", `{}`)),
		runnerTextReply("MUST-NOT-RUN", nil),
	)
	summaries := newRunnerServer(t,
		runnerTextReply(hugeSummary, runnerTotalUsage(7)),
		runnerTextReply(hugeSummary, runnerTotalUsage(7)),
	)
	solver, backend := runnerCompactionFixture(t, t.TempDir(), working, summaries)
	executor := &runnerExecutor{process: func(_ context.Context, call llms.ToolCall) (any, error) {
		switch call.ID {
		case "call_st1":
			return []byte(runnerFixedWidth("STORM-ROUND-1", 450)), nil
		case "call_st2":
			return []byte(runnerFixedWidth("STORM-ROUND-2", 120)), nil
		default:
			return []byte(runnerFixedWidth("STORM-ROUND-3", 20)), nil
		}
	}}
	cfg := runnerConfigFor(t, backend,
		runnerStaticHistory(runnerFixedWidth(runnerSystemMarker, 50), runnerFixedWidth(runnerTaskMarker, 200)),
		[]llms.Tool{simpleTool("probe")}, executor, nil)

	got, err := solver.runRole(t.Context(), cfg, runState{})
	require.ErrorIs(t, err, lightweight.ErrCompactionStorm)
	assert.Empty(t, got.content)
	assert.Equal(t, 3, working.requestCount(), "the working model must not be called after the storm aborts the loop")
	assert.Equal(t, 2, summaries.requestCount())
	assert.Equal(t, 3, executor.callCount())
}

func TestRunRole_CompactionRecoverableRewriteFailure(t *testing.T) {
	archiveDir := t.TempDir()
	working := newRunnerServer(t,
		runnerToolReplyWithUsage(runnerUsageMap(6, 4, 10), runnerCall("call_r1", "probe", `{}`)),
		runnerToolReplyWithUsage(runnerUsageMap(9, 6, 15), runnerCall("call_r2", "probe", `{}`)),
		runnerTextReply("FINAL-UNCHANGED", runnerUsageMap(5, 3, 8)),
	)
	summaries := newRunnerServer(t, runnerErrorReply(http.StatusInternalServerError))
	solver, backend := runnerCompactionFixture(t, archiveDir, working, summaries)
	// Mark the running backend unavailable so the summary resolver has only the
	// summarization candidate; otherwise a failed summary falls back to running.
	backend.SetBackendAvailability(false)
	executor := &runnerExecutor{process: func(_ context.Context, call llms.ToolCall) (any, error) {
		if call.ID == "call_r1" {
			return []byte(runnerFixedWidth("UNCHANGED-ROUND-1", 600)), nil
		}
		return []byte(runnerFixedWidth("UNCHANGED-ROUND-2", 200)), nil
	}}
	cfg := runnerConfigFor(t, backend,
		runnerStaticHistory(runnerFixedWidth(runnerSystemMarker, 50), runnerFixedWidth(runnerTaskMarker, 200)),
		[]llms.Tool{simpleTool("probe")}, executor, nil)

	got, err := solver.runRole(t.Context(), cfg, runState{})
	require.NoError(t, err)
	assert.Equal(t, "FINAL-UNCHANGED", got.content)
	assert.Equal(t, 3, working.requestCount())
	assert.Equal(t, 1, summaries.requestCount())
	assert.Equal(t, 2, executor.callCount())
	assert.Zero(t, got.usage.summary)

	last := working.requests()[2]
	require.Len(t, last.Messages, 6)
	assert.Equal(t, []string{"probe"}, last.toolNames())
	assert.Contains(t, last.Messages[3].Content, "UNCHANGED-ROUND-1")
	assert.Contains(t, last.Messages[5].Content, "UNCHANGED-ROUND-2")
	for _, msg := range last.Messages {
		assert.NotContains(t, msg.Content, "Earlier session history was compacted.")
	}
}

func TestRunRole_UsageWorkedExampleAndAddTo(t *testing.T) {
	working := newRunnerServer(t,
		runnerToolReplyWithUsage(runnerTotalUsage(10), runnerCall("call_w1", "probe", `{}`)),
		runnerToolReplyWithUsage(runnerTotalUsage(15), runnerCall("call_w2", "probe", `{}`)),
		runnerTextReply("FINAL-USAGE", runnerTotalUsage(8)),
	)
	summaries := newRunnerServer(t, runnerTextReply("SUMMARY-USAGE", runnerUsageMap(3, 4, 7)))
	archiveDir := t.TempDir()
	solver, backend := runnerCompactionFixture(t, archiveDir, working, summaries)
	executor := &runnerExecutor{process: func(_ context.Context, call llms.ToolCall) (any, error) {
		if call.ID == "call_w1" {
			return []byte(runnerFixedWidth("USAGE-ROUND-1", 650)), nil
		}
		return []byte(runnerFixedWidth("USAGE-ROUND-2", 100)), nil
	}}
	cfg := runnerConfigFor(t, backend,
		runnerStaticHistory(runnerFixedWidth(runnerSystemMarker, 50), runnerFixedWidth(runnerTaskMarker, 200)),
		[]llms.Tool{simpleTool("probe")}, executor, nil)

	got, err := solver.runRole(t.Context(), cfg, runState{})
	require.NoError(t, err)
	assert.Equal(t, "FINAL-USAGE", got.content)
	assert.Equal(t, lightweight.ExecutionUsage{
		Compacted: lightweight.TokenUsage{TotalTokens: 15},
		Current:   lightweight.TokenUsage{TotalTokens: 8},
	}, got.usage.working)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 3, CompletionTokens: 4, TotalTokens: 7}, got.usage.summary)

	var roleTotal, compactionTotal lightweight.TokenUsage
	got.usage.addTo(&roleTotal, &compactionTotal)
	assert.Equal(t, lightweight.TokenUsage{TotalTokens: 23}, roleTotal)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 3, CompletionTokens: 4, TotalTokens: 7}, compactionTotal)

	requests := working.requests()
	require.Len(t, requests, 3)
	last := requests[2]
	require.Len(t, last.Messages, 5)
	assert.Contains(t, last.Messages[0].Content, runnerSystemMarker)
	assert.Contains(t, last.Messages[1].Content, runnerTaskMarker)
	assert.Contains(t, last.Messages[2].Content, "SUMMARY-USAGE")
	assert.Equal(t, "assistant", last.Messages[3].Role)
	assert.Equal(t, "tool", last.Messages[4].Role)
}

func TestRunRole_UsageMissingProviderData(t *testing.T) {
	working := newRunnerServer(t,
		runnerToolReplyWithUsage(runnerTotalUsage(10), runnerCall("call_m1", "probe", `{}`)),
		runnerTextReply("FINAL-MISSING-USAGE", nil),
	)
	summaries := newRunnerServer(t)
	solver, backend := runnerCompactionFixture(t, t.TempDir(), working, summaries)
	executor := &runnerExecutor{process: func(context.Context, llms.ToolCall) (any, error) {
		return []byte(runnerFixedWidth("MISSING-ROUND", 300)), nil
	}}
	cfg := runnerConfigFor(t, backend,
		runnerStaticHistory(runnerFixedWidth(runnerSystemMarker, 50), runnerFixedWidth(runnerTaskMarker, 200)),
		[]llms.Tool{simpleTool("probe")}, executor, nil)

	got, err := solver.runRole(t.Context(), cfg, runState{})
	require.NoError(t, err)
	assert.Equal(t, "FINAL-MISSING-USAGE", got.content)
	assert.Equal(t, lightweight.TokenUsage{TotalTokens: 10}, got.usage.working.Current)
	assert.Zero(t, got.usage.working.Compacted)
	assert.Zero(t, got.usage.summary)
	assert.Equal(t, 2, working.requestCount())
	assert.Zero(t, summaries.requestCount())
}

func TestRunRole_UsageFailedInvocationKeepsSnapshot(t *testing.T) {
	working := newRunnerServer(t,
		runnerToolReplyWithUsage(runnerTotalUsage(10), runnerCall("call_f1", "probe", `{}`)),
		runnerToolReplyWithUsage(runnerTotalUsage(15), runnerCall("call_f2", "probe", `{}`)),
		runnerToolReplyWithUsage(runnerTotalUsage(8), runnerCall("call_f3", "probe", `{}`)),
		runnerErrorReply(http.StatusInternalServerError),
	)
	summaries := newRunnerServer(t, runnerTextReply("SUMMARY-FAILED-RUN", runnerUsageMap(3, 4, 7)))
	archiveDir := t.TempDir()
	solver, backend := runnerCompactionFixtureWithPolicy(
		t, working, summaries, runnerEdgePolicy(archiveDir))
	executor := &runnerExecutor{process: func(_ context.Context, call llms.ToolCall) (any, error) {
		switch call.ID {
		case "call_f1":
			return []byte(runnerFixedWidth("FAIL-ROUND-1", 800)), nil
		case "call_f2":
			return []byte(runnerFixedWidth("FAIL-ROUND-2", 50)), nil
		default:
			return []byte(runnerFixedWidth("FAIL-ROUND-3", 20)), nil
		}
	}}
	cfg := runnerConfigFor(t, backend,
		runnerStaticHistory(runnerFixedWidth(runnerSystemMarker, 50), runnerFixedWidth(runnerTaskMarker, 200)),
		[]llms.Tool{simpleTool("probe")}, executor, nil)

	got, err := solver.runRole(t.Context(), cfg, runState{})
	require.Error(t, err)
	providerErr, ok := errors.AsType[*openai.APIStatusError](err)
	require.True(t, ok, "got %T: %v", err, err)
	assert.Equal(t, http.StatusInternalServerError, providerErr.StatusCode)
	assert.Empty(t, got.content)
	assert.Equal(t, 4, working.requestCount())
	assert.Equal(t, 1, summaries.requestCount())
	assert.Equal(t, 3, executor.callCount())
	assert.Equal(t, lightweight.ExecutionUsage{
		Compacted: lightweight.TokenUsage{TotalTokens: 15},
		Current:   lightweight.TokenUsage{TotalTokens: 8},
	}, got.usage.working)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 3, CompletionTokens: 4, TotalTokens: 7}, got.usage.summary)

	var roleTotal, compactionTotal lightweight.TokenUsage
	got.usage.addTo(&roleTotal, &compactionTotal)
	assert.Equal(t, lightweight.TokenUsage{TotalTokens: 23}, roleTotal)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 3, CompletionTokens: 4, TotalTokens: 7}, compactionTotal)
}

func TestRunRole_SummaryPartialReporting(t *testing.T) {
	working := newRunnerServer(t,
		runnerToolReplyWithUsage(runnerTotalUsage(10), runnerCall("call_p1", "probe", `{}`)),
		runnerToolReplyWithUsage(runnerTotalUsage(15), runnerCall("call_p2", "probe", `{}`)),
		runnerTextReply("FINAL-PARTIAL", runnerTotalUsage(8)),
	)
	summaries := newRunnerServer(t, runnerTextReply("PARTIAL-SUMMARY", runnerPartialPromptUsage(12)))
	solver, backend := runnerCompactionFixture(t, t.TempDir(), working, summaries)
	executor := &runnerExecutor{process: func(_ context.Context, call llms.ToolCall) (any, error) {
		if call.ID == "call_p1" {
			return []byte(runnerFixedWidth("PARTIAL-ROUND-1", 650)), nil
		}
		return []byte(runnerFixedWidth("PARTIAL-ROUND-2", 100)), nil
	}}
	cfg := runnerConfigFor(t, backend,
		runnerStaticHistory(runnerFixedWidth(runnerSystemMarker, 50), runnerFixedWidth(runnerTaskMarker, 200)),
		[]llms.Tool{simpleTool("probe")}, executor, nil)

	got, err := solver.runRole(t.Context(), cfg, runState{})
	require.NoError(t, err)
	assert.Equal(t, "FINAL-PARTIAL", got.content)
	assert.Equal(t, 1, summaries.requestCount())
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 12}, got.usage.summary)
	assert.Equal(t, lightweight.ExecutionUsage{
		Compacted: lightweight.TokenUsage{TotalTokens: 15},
		Current:   lightweight.TokenUsage{TotalTokens: 8},
	}, got.usage.working)

	var roleTotal, compactionTotal lightweight.TokenUsage
	got.usage.addTo(&roleTotal, &compactionTotal)
	assert.Equal(t, lightweight.TokenUsage{TotalTokens: 23}, roleTotal)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 12}, compactionTotal)
}

func TestRunRole_CancellationBeforeStart(t *testing.T) {
	working := newRunnerServer(t, runnerTextReply("MUST-NOT-RUN", nil))
	solver, backend := runnerCompactionFixture(t, t.TempDir(), working, newRunnerServer(t))
	historyCalls := 0
	cfg := runnerConfigFor(t, backend,
		func(runState) ([]llms.MessageContent, error) {
			historyCalls++
			return runnerStaticHistory("sys", "task")(runState{})
		}, nil, nil, nil)
	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	got, err := solver.runRole(ctx, cfg, runState{})
	require.ErrorIs(t, err, context.Canceled)
	assert.Empty(t, got.content)
	assert.Zero(t, historyCalls)
	assert.Zero(t, working.requestCount())
	assert.Zero(t, got.usage.working.Current)
	assert.Zero(t, got.usage.summary)
}

func TestRunRole_CancellationWhileWorkerBlocked(t *testing.T) {
	working := newRunnerServer(t,
		runnerToolReplyWithUsage(runnerTotalUsage(10), runnerCall("call_cancel", "probe", `{}`)),
		runnerTextReply("MUST-NOT-BE-CALLED", nil),
	)
	solver, backend := runnerCompactionFixture(t, t.TempDir(), working, newRunnerServer(t))
	entered := make(chan struct{})
	release := make(chan struct{})
	executor := &runnerExecutor{
		entered: entered,
		release: release,
		process: func(context.Context, llms.ToolCall) (any, error) {
			return []byte("released"), nil
		},
	}
	cfg := runnerConfigFor(t, backend,
		runnerStaticHistory(runnerFixedWidth(runnerSystemMarker, 50), runnerFixedWidth(runnerTaskMarker, 200)),
		[]llms.Tool{simpleTool("probe")}, executor, nil)
	ctx, cancel := context.WithCancel(t.Context())
	resultCh := make(chan struct {
		result reply
		err    error
	}, 1)
	go func() {
		result, err := solver.runRole(ctx, cfg, runState{})
		resultCh <- struct {
			result reply
			err    error
		}{result: result, err: err}
	}()
	select {
	case <-entered:
	case <-time.After(3 * time.Second):
		cancel()
		t.Fatal("executor did not start")
	}
	cancel()
	var outcome struct {
		result reply
		err    error
	}
	select {
	case outcome = <-resultCh:
	case <-time.After(3 * time.Second):
		t.Fatal("runRole did not return after caller cancellation")
	}
	require.ErrorIs(t, outcome.err, context.Canceled)
	assert.Equal(t, lightweight.TokenUsage{TotalTokens: 10}, outcome.result.usage.working.Current)
	recorded := outcome.result.usage

	close(release)
	solver.deps.Pool.StopAndWait()
	assert.Equal(t, recorded, outcome.result.usage)
	assert.Equal(t, 1, working.requestCount(), "no continuation may be requested after cancellation")
	assert.Equal(t, 1, executor.callCount())
}

func TestRunRole_PoolTaskTimeout(t *testing.T) {
	response := &runnerResponse{started: make(chan struct{})}
	working := newRunnerServer(t, response)
	summaries := newRunnerServer(t)
	registry := &core.BackendRegistry{}
	backend := runnerRegisterBackend(t, registry, "runner-timeout", working.URL(), "gpt-4", nil)
	runnerRegisterBackend(t, registry, "runner-timeout-summary", summaries.URL(), "gpt-4", func(cfg *config.ModelConfig) {
		cfg.Purpose = models.ModelPurposeSummarization
		cfg.ContextLength = 8000
	})
	pool := runnerNewPool(t, 100*time.Millisecond)
	solver := &Solver{deps: Dependencies{
		Backend:    backend,
		Registry:   registry,
		Pool:       pool,
		Compaction: runnerCompactionPolicy(t.TempDir()),
	}}
	cfg := runnerConfigFor(t, backend,
		runnerStaticHistory(runnerFixedWidth(runnerSystemMarker, 50), runnerFixedWidth(runnerTaskMarker, 200)),
		[]llms.Tool{simpleTool("probe")}, &runnerExecutor{}, nil)

	got, err := solver.runRole(t.Context(), cfg, runState{})
	require.Error(t, err)
	assert.ErrorIs(t, err, lightweight.ErrContextCancelled)
	assert.ErrorIs(t, err, context.DeadlineExceeded)
	assert.Empty(t, got.content)
	assert.Equal(t, 1, working.requestCount())
	assert.Zero(t, got.usage.working.Current)
}

func TestRunRole_CancellationDuringInlineSummary(t *testing.T) {
	summaryResponse := &runnerResponse{
		started: make(chan struct{}),
		content: "NEVER-COMPLETES",
	}
	working := newRunnerServer(t,
		runnerToolReplyWithUsage(runnerTotalUsage(10), runnerCall("call_ics1", "probe", `{}`)),
		runnerToolReplyWithUsage(runnerTotalUsage(15), runnerCall("call_ics2", "probe", `{}`)),
		runnerTextReply("MUST-NOT-RUN", nil),
	)
	summaries := newRunnerServer(t, summaryResponse)
	registry := &core.BackendRegistry{}
	backend := runnerRegisterBackend(t, registry, "runner-ics-work", working.URL(), "gpt-4", func(cfg *config.ModelConfig) {
		cfg.ContextLength = 1400
	})
	runnerRegisterBackend(t, registry, "runner-ics-summary", summaries.URL(), "gpt-4", func(cfg *config.ModelConfig) {
		cfg.Purpose = models.ModelPurposeSummarization
		cfg.ContextLength = 8000
	})
	pool := runnerNewPool(t, 0)
	solver := &Solver{deps: Dependencies{
		Backend:    backend,
		Registry:   registry,
		Pool:       pool,
		Compaction: runnerCompactionPolicy(t.TempDir()),
	}}
	executor := &runnerExecutor{process: func(_ context.Context, call llms.ToolCall) (any, error) {
		if call.ID == "call_ics1" {
			return []byte(runnerFixedWidth("ICS-ROUND-1", 650)), nil
		}
		return []byte(runnerFixedWidth("ICS-ROUND-2", 100)), nil
	}}
	cfg := runnerConfigFor(t, backend,
		runnerStaticHistory(runnerFixedWidth(runnerSystemMarker, 50), runnerFixedWidth(runnerTaskMarker, 200)),
		[]llms.Tool{simpleTool("probe")}, executor, nil)
	ctx, cancel := context.WithCancel(t.Context())
	resultCh := make(chan struct {
		result reply
		err    error
	}, 1)
	go func() {
		result, err := solver.runRole(ctx, cfg, runState{})
		resultCh <- struct {
			result reply
			err    error
		}{result: result, err: err}
	}()
	select {
	case <-summaryResponse.started:
	case <-time.After(3 * time.Second):
		cancel()
		t.Fatal("inline summary did not start")
	}
	cancel()
	select {
	case out := <-resultCh:
		require.ErrorIs(t, out.err, context.Canceled)
		assert.Empty(t, out.result.content)
	case <-time.After(3 * time.Second):
		t.Fatal("runRole did not return after cancellation during inline summary")
	}
	assert.Equal(t, 2, working.requestCount())
}
