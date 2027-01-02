package sessionrewrite_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/sessionrewrite"
	"github.com/hornwind/tg-harness/internal/ai/summaryroute"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/contextestimator"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

type srwWireRequest struct {
	Model    string `json:"model"`
	Messages []struct {
		Role    string `json:"role"`
		Content string `json:"content"`
	} `json:"messages"`
	Tools []json.RawMessage `json:"tools"`
}

type srwScriptedServer struct {
	mu       sync.Mutex
	requests []srwWireRequest
	status   int
	content  string
}

func srwNewScriptedServer(t *testing.T, status int, content string) (*srwScriptedServer, *httptest.Server) {
	t.Helper()
	record := &srwScriptedServer{status: status, content: content}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, "read failed", http.StatusInternalServerError)
			return
		}
		var request srwWireRequest
		_ = json.Unmarshal(body, &request)
		record.mu.Lock()
		record.requests = append(record.requests, request)
		record.mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		if status := record.status; status != http.StatusOK {
			w.WriteHeader(status)
			_ = json.NewEncoder(w).Encode(map[string]any{
				"error": map[string]any{"message": "scripted backend failure"},
			})
			return
		}
		response := map[string]any{
			"id":      "chatcmpl-test",
			"object":  "chat.completion",
			"created": 1700000000,
			"model":   request.Model,
			"choices": []map[string]any{{
				"index": 0,
				"message": map[string]any{
					"role":    "assistant",
					"content": record.content,
				},
				"finish_reason": "stop",
			}},
			"usage": map[string]any{
				"prompt_tokens":     12,
				"completion_tokens": 3,
				"total_tokens":      15,
			},
		}
		_ = json.NewEncoder(w).Encode(response)
	}))
	t.Cleanup(server.Close)
	return record, server
}

func (s *srwScriptedServer) captured() []srwWireRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]srwWireRequest(nil), s.requests...)
}

func srwRegisterBackend(
	t *testing.T,
	registry *core.BackendRegistry,
	name string,
	serverURL string,
	purpose models.ModelPurpose,
) *core.Backend {
	t.Helper()
	return srwRegisterSizedBackend(t, registry, name, serverURL, purpose, 8000, 1000)
}

func srwRegisterSizedBackend(t *testing.T, registry *core.BackendRegistry, name, serverURL string, purpose models.ModelPurpose, capacity, hint int) *core.Backend {
	t.Helper()
	cfg := config.ModelConfig{
		Name:           name,
		URL:            serverURL,
		APIKey:         "test-key",
		Model:          "gpt-4",
		Purpose:        purpose,
		ContextLength:  capacity,
		MaxTokens:      hint,
		RequestTimeout: "5s",
	}
	client, err := openai.New(
		openai.WithModel(cfg.Model),
		openai.WithBaseURL(cfg.URL),
		openai.WithToken(cfg.APIKey),
	)
	require.NoError(t, err)
	require.NoError(t, registry.RegisterBackend(name, cfg, true, purpose, client))
	backend, err := registry.GetBackend(name)
	require.NoError(t, err)
	return backend
}

func srwRewriteFixture(t *testing.T, reasonCanary string) (sessioncompact.RewriteInput, string) {
	t.Helper()
	limits, err := sessioncompact.ComputeLimits(sessioncompact.LimitInput{
		Backend: "primary", ContextTokens: 2000, TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 200,
	}, nil)
	require.NoError(t, err)
	state := contextestimator.New().State()
	shape := sessioncompact.RequestShape{ReplayReasoning: true}
	planner, err := sessioncompact.NewPlanner(limits, state, shape)
	require.NoError(t, err)
	removed := strings.Repeat("x", 2600)
	history := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem, "STATIC"),
		llms.TextParts(llms.ChatMessageTypeHuman, "TASK"),
		llms.TextParts(llms.ChatMessageTypeHuman, fmt.Sprintf("removed-%s", removed)),
		llms.TextParts(llms.ChatMessageTypeAI, "retained-assistant"),
		llms.TextParts(llms.ChatMessageTypeHuman, "recent"),
	}
	retainedReasoning := ""
	if reasonCanary != "" {
		history[2].ReasoningContent = reasonCanary
		retainedReasoning = fmt.Sprintf("%s-RETAINED", reasonCanary)
		history[3].ReasoningContent = retainedReasoning
	}
	layout := sessioncompact.NewMinimalLayout(2)
	plan, err := planner.Plan(sessioncompact.PlanInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.NoError(t, err)
	require.NotEmpty(t, plan.Regions)
	input := sessioncompact.RewriteInput{
		History:     history,
		Layout:      layout,
		Plan:        plan,
		Shape:       shape,
		UnseenStart: len(history),
	}
	return input, "CUSTOM WIRE SYSTEM PROMPT"
}

func TestNew_RejectsNilResolverAndAllowsNilRunning(t *testing.T) {
	rewriter, err := sessionrewrite.New(sessionrewrite.Config{
		ArchiveDir: t.TempDir(),
		Identity:   "missing-resolver",
	})
	require.Error(t, err)
	assert.Nil(t, rewriter)
	assert.Contains(t, err.Error(), "resolver")

	resolver := summaryroute.NewResolver(&core.BackendRegistry{}, nil)
	rewriter, err = sessionrewrite.New(sessionrewrite.Config{
		Resolver:   resolver,
		ArchiveDir: t.TempDir(),
		Identity:   "nil-running",
	})
	require.NoError(t, err)
	require.NotNil(t, rewriter)
}

func TestRewriter_RealRouteUsesAbsentToolsAndNoCanary(t *testing.T) {
	const canary = "WIRE-REASONING-CANARY-44aa"
	record, server := srwNewScriptedServer(t, http.StatusOK, "WIRE SUMMARY")
	registry := &core.BackendRegistry{}
	srwRegisterBackend(t, registry, "summarizer", server.URL, models.ModelPurposeSummarization)
	pool := agentpool.New(agentpool.WithTaskTimeout(5*time.Second), agentpool.WithMaxWorkers(2))
	t.Cleanup(pool.StopAndWait)
	resolver := summaryroute.NewResolver(registry, pool)
	input, prompt := srwRewriteFixture(t, canary)
	dir := t.TempDir()
	rewriter, err := sessionrewrite.New(sessionrewrite.Config{
		Resolver:      resolver,
		CleanupPrompt: prompt,
		ArchiveDir:    dir,
		Identity:      "wire",
		TaskTimeout:   2 * time.Second,
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.NotNil(t, result.History)
	assert.Equal(t, 1, result.SummaryCalls)
	assert.Equal(t, int64(12), result.SummaryUsage.PromptTokens)
	assert.True(t, result.SummaryUsage.PromptReported)
	assert.Equal(t, 1, len(record.captured()))
	request := record.captured()[0]
	assert.Empty(t, request.Tools, "summary requests must not advertise tools")
	require.Len(t, request.Messages, 2)
	assert.Equal(t, "system", request.Messages[0].Role)
	assert.Equal(t, prompt, request.Messages[0].Content)
	assert.Equal(t, "user", request.Messages[1].Role)
	assert.Contains(t, request.Messages[1].Content, "BEGIN TRANSCRIPT DATA")
	retainedCanary := fmt.Sprintf("%s-RETAINED", canary)
	assert.NotContains(t, request.Messages[1].Content, canary)
	assert.NotContains(t, request.Messages[0].Content, canary)
	assert.NotContains(t, request.Messages[1].Content, retainedCanary)
	assert.Contains(t, srwRenderHistory(result.History), "WIRE SUMMARY")
	assert.NotContains(t, srwRenderHistory(result.History), fmt.Sprintf("%s\n", canary), "removed reasoning canary must not appear in candidate")
	assert.Contains(t, srwRenderHistory(result.History), retainedCanary, "retained live reasoning survives")
	entries, err := srwReadDirFiles(dir)
	require.NoError(t, err)
	require.NotEmpty(t, entries)
	archiveData, err := srwReadFileBytes(entries[0])
	require.NoError(t, err)
	assert.Contains(t, string(archiveData), canary, "local archive preserves removed reasoning")
}

func TestRewriter_FallbackMapsAttemptFailureAcrossTargets(t *testing.T) {
	const canary = "FALLBACK-CANARY-a819"
	firstRecord, firstServer := srwNewScriptedServer(t, http.StatusInternalServerError, "")
	secondRecord, secondServer := srwNewScriptedServer(t, http.StatusOK, "FALLBACK WIRE SUMMARY")
	registry := &core.BackendRegistry{}
	srwRegisterBackend(t, registry, "broken-summarizer", firstServer.URL, models.ModelPurposeSummarization)
	running := srwRegisterBackend(t, registry, "session-work", secondServer.URL, models.ModelPurposeChat)
	pool := agentpool.New(agentpool.WithTaskTimeout(5*time.Second), agentpool.WithMaxWorkers(2))
	t.Cleanup(pool.StopAndWait)
	resolver := summaryroute.NewResolver(registry, pool)
	input, prompt := srwRewriteFixture(t, canary)
	rewriter, err := sessionrewrite.New(sessionrewrite.Config{
		Resolver:      resolver,
		Running:       running,
		CleanupPrompt: prompt,
		ArchiveDir:    t.TempDir(),
		Identity:      "fallback",
		TaskTimeout:   2 * time.Second,
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.NotNil(t, result.History)
	assert.Equal(t, 2, result.SummaryCalls)
	require.Len(t, firstRecord.captured(), 1)
	require.Len(t, secondRecord.captured(), 1)
	for _, request := range []srwWireRequest{firstRecord.captured()[0], secondRecord.captured()[0]} {
		assert.Empty(t, request.Tools)
		assert.NotContains(t, request.Messages[1].Content, canary)
		assert.NotContains(t, request.Messages[1].Content, fmt.Sprintf("%s-RETAINED", canary))
	}
	assert.Contains(t, srwRenderHistory(result.History), "FALLBACK WIRE SUMMARY")
}

func TestRewriter_FallbackAggregatesUsage(t *testing.T) {
	const canary = "FALLBACK-USAGE-CANARY-b7c1"
	firstRecord, firstServer := srwNewScriptedServer(t, http.StatusOK, "   ")
	secondRecord, secondServer := srwNewScriptedServer(t, http.StatusOK, "FALLBACK WIRE SUMMARY")
	registry := &core.BackendRegistry{}
	srwRegisterBackend(t, registry, "empty-summarizer", firstServer.URL, models.ModelPurposeSummarization)
	running := srwRegisterBackend(t, registry, "session-work", secondServer.URL, models.ModelPurposeChat)
	pool := agentpool.New(agentpool.WithTaskTimeout(5*time.Second), agentpool.WithMaxWorkers(2))
	t.Cleanup(pool.StopAndWait)
	resolver := summaryroute.NewResolver(registry, pool)
	input, prompt := srwRewriteFixture(t, canary)
	rewriter, err := sessionrewrite.New(sessionrewrite.Config{
		Resolver:      resolver,
		Running:       running,
		CleanupPrompt: prompt,
		ArchiveDir:    t.TempDir(),
		Identity:      "fallback-usage",
		TaskTimeout:   2 * time.Second,
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.NotNil(t, result.History)
	assert.Equal(t, 2, result.SummaryCalls)
	assert.Equal(t, sessioncompact.SummaryUsage{
		PromptTokens:       24,
		CompletionTokens:   6,
		TotalTokens:        30,
		PromptReported:     true,
		CompletionReported: true,
		TotalReported:      true,
	}, result.SummaryUsage)
	require.Len(t, firstRecord.captured(), 1)
	require.Len(t, secondRecord.captured(), 1)
	for _, request := range []srwWireRequest{firstRecord.captured()[0], secondRecord.captured()[0]} {
		assert.Empty(t, request.Tools)
		assert.NotContains(t, request.Messages[1].Content, canary)
		assert.NotContains(t, request.Messages[1].Content, fmt.Sprintf("%s-RETAINED", canary))
	}
	assert.Contains(t, srwRenderHistory(result.History), "FALLBACK WIRE SUMMARY")
	assert.Equal(t, "session-work", result.SummaryBackend)
	assert.Equal(t, "session", result.SummarySource)
}

type srwRewriteAgent struct {
	rewriter *sessionrewrite.Rewriter
	input    sessioncompact.RewriteInput
	result   sessioncompact.RewriteResult
	err      error
}

func (a *srwRewriteAgent) Execute(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
	a.result, a.err = a.rewriter.Rewrite(ctx, a.input)
	if a.err != nil {
		return nil, a.err
	}
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "done"}}}, nil
}

func TestRewriter_InlineBindingRunsOnActiveWorker(t *testing.T) {
	record, server := srwNewScriptedServer(t, http.StatusOK, "INLINE SUMMARY")
	registry := &core.BackendRegistry{}
	srwRegisterBackend(t, registry, "summarizer", server.URL, models.ModelPurposeSummarization)
	pool := agentpool.New(agentpool.WithTaskTimeout(5*time.Second), agentpool.WithMaxWorkers(1))
	t.Cleanup(pool.StopAndWait)
	resolver := summaryroute.NewResolver(registry, pool)
	input, prompt := srwRewriteFixture(t, "")
	rewriter, err := sessionrewrite.New(sessionrewrite.Config{
		Resolver:      resolver,
		CleanupPrompt: prompt,
		ArchiveDir:    t.TempDir(),
		Identity:      "inline",
		TaskTimeout:   2 * time.Second,
	})
	require.NoError(t, err)
	agent := &srwRewriteAgent{rewriter: rewriter, input: input}
	history := []llms.MessageContent{}
	done := make(chan *agentpool.AgentResult, 1)
	task := &agentpool.AgentTask{
		Agent:   lightweight.New(srwInlineModel{}, nil, lightweight.WithSessionCompactor(agent)),
		History: &history,
		OnComplete: func(result *agentpool.AgentResult) {
			rewriter.BindSingleGeneration(nil)
			done <- result
		},
	}
	start := time.Now()
	require.NoError(t, pool.Submit(t.Context(), task))
	var result *agentpool.AgentResult
	select {
	case result = <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("inline summary call deadlocked on a one-worker pool")
	}
	require.Less(t, time.Since(start), 3*time.Second)
	require.NotNil(t, result)
	require.NoError(t, result.Error)
	require.NoError(t, agent.err)
	require.NotNil(t, agent.result.History)
	assert.Equal(t, 1, len(record.captured()))
	assert.Contains(t, srwRenderHistory(agent.result.History), "INLINE SUMMARY")
}

type srwBlockingAgent struct {
	started chan struct{}
	release chan struct{}
	once    sync.Once
}

func srwNewBlockingAgent() *srwBlockingAgent {
	return &srwBlockingAgent{started: make(chan struct{}), release: make(chan struct{})}
}

func (a *srwBlockingAgent) Execute(context.Context, *[]llms.MessageContent, ...llms.CallOption) (*llms.ContentResponse, error) {
	a.once.Do(func() { close(a.started) })
	<-a.release
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "blocker"}}}, nil
}

func TestRewriter_QueueWaitSharesCleanupDeadline(t *testing.T) {
	record, server := srwNewScriptedServer(t, http.StatusOK, "SHOULD NOT RUN")
	registry := &core.BackendRegistry{}
	srwRegisterBackend(t, registry, "summarizer", server.URL, models.ModelPurposeSummarization)
	pool := agentpool.New(agentpool.WithTaskTimeout(5*time.Second), agentpool.WithMaxWorkers(1))
	blocker := srwNewBlockingAgent()
	blockerHistory := []llms.MessageContent{}
	require.NoError(t, pool.Submit(t.Context(), &agentpool.AgentTask{Agent: blocker, History: &blockerHistory}))
	select {
	case <-blocker.started:
	case <-time.After(5 * time.Second):
		t.Fatal("blocker did not start")
	}
	resolver := summaryroute.NewResolver(registry, pool)
	input, prompt := srwRewriteFixture(t, "")
	parent, cancel := context.WithCancel(context.Background())
	defer cancel()
	rewriter, err := sessionrewrite.New(sessionrewrite.Config{
		Resolver:      resolver,
		CleanupPrompt: prompt,
		ArchiveDir:    t.TempDir(),
		Identity:      "queue",
		TaskTimeout:   40 * time.Millisecond,
	})
	require.NoError(t, err)
	start := time.Now()
	result, err := rewriter.Rewrite(parent, input)
	elapsed := time.Since(start)
	require.Error(t, err)
	assert.Nil(t, result.History)
	assert.NoError(t, parent.Err(), "parent stays live when cleanup deadline expires")
	assert.NotErrorIs(t, err, context.Canceled)
	assert.Less(t, elapsed, 2*time.Second)
	close(blocker.release)
	pool.StopAndWait()
	assert.Empty(t, record.captured(), "queued summary call must not reach the model after cleanup deadline")
}

func srwRenderHistory(history []llms.MessageContent) string {
	var sb strings.Builder
	for _, message := range history {
		for _, part := range message.Parts {
			if text, ok := part.(llms.TextContent); ok {
				sb.WriteString(text.Text)
				sb.WriteString("\n")
			}
		}
		if message.ReasoningContent != "" {
			sb.WriteString(message.ReasoningContent)
			sb.WriteString("\n")
		}
	}
	return sb.String()
}

func srwReadDirFiles(dir string) ([]string, error) {
	var files []string
	err := filepath.WalkDir(dir, func(path string, entry os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if entry.IsDir() {
			return nil
		}
		files = append(files, path)
		return nil
	})
	if err != nil {
		return nil, err
	}
	return files, nil
}

func srwReadFileBytes(path string) ([]byte, error) {
	return os.ReadFile(path)
}

type srwResultWriter struct {
	base    string
	written [][]byte
}

func (w *srwResultWriter) EstimateResultPath(ctx context.Context, offset int) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	return fmt.Sprintf("%s_%03d.txt", w.base, offset+1), nil
}

func (w *srwResultWriter) WriteResult(ctx context.Context, content []byte) (sessioncompact.ArchiveReference, error) {
	if err := ctx.Err(); err != nil {
		return sessioncompact.ArchiveReference{}, err
	}
	w.written = append(w.written, append([]byte(nil), content...))
	return sessioncompact.ArchiveReference{Path: fmt.Sprintf("%s_%03d.txt", w.base, len(w.written))}, nil
}

func TestRewriter_InjectedResultWriterReceivesOversizedToolResult(t *testing.T) {
	limits, err := sessioncompact.ComputeLimits(sessioncompact.LimitInput{
		Backend: "primary", ContextTokens: 1000, TargetRatio: 0.10, TriggerRatio: 0.50, GenerationReserve: 400,
	}, nil)
	require.NoError(t, err)
	state := contextestimator.New().State()
	shape := sessioncompact.RequestShape{}
	layout := sessioncompact.NewForkLayout(sessioncompact.ForkCounts{ProtectedStatic: 1, ProtectedTask: 1})
	content := strings.Repeat("x", 2000)
	history := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem, "SYSTEM"),
		llms.TextParts(llms.ChatMessageTypeHuman, "TASK"),
		{
			Role: llms.ChatMessageTypeAI,
			Parts: []llms.ContentPart{llms.ToolCall{
				ID:           "call-1",
				Type:         "function",
				FunctionCall: &llms.FunctionCall{Name: "read_file", Arguments: `{"k":"v"}`},
			}},
		},
		{
			Role: llms.ChatMessageTypeTool,
			Parts: []llms.ContentPart{llms.ToolCallResponse{
				ToolCallID: "call-1", Name: "read_file", Content: content,
			}},
		},
	}
	planner, err := sessioncompact.NewPlanner(limits, state, shape)
	require.NoError(t, err)
	plan, err := planner.Plan(sessioncompact.PlanInput{
		History: history, Layout: layout, UnseenStart: 2,
	})
	require.NoError(t, err)
	require.True(t, plan.Triggered)
	require.False(t, plan.FitsInputLimit)
	require.Empty(t, plan.Regions)
	input := sessioncompact.RewriteInput{
		History: history, Layout: layout, Plan: plan, Shape: shape, UnseenStart: 2,
	}
	writer := &srwResultWriter{base: filepath.Join(t.TempDir(), "injected-result")}
	rewriter, err := sessionrewrite.New(sessionrewrite.Config{
		Resolver:     summaryroute.NewResolver(&core.BackendRegistry{}, nil),
		ResultWriter: writer,
		ArchiveDir:   t.TempDir(),
		Identity:     "wired",
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.NotNil(t, result.History)
	require.Equal(t, 1, len(writer.written))
	assert.Equal(t, content, string(writer.written[0]))
	response, ok := result.History[3].Parts[0].(llms.ToolCallResponse)
	require.True(t, ok)
	assert.Equal(t, "call-1", response.ToolCallID)
	assert.Equal(t, "read_file", response.Name)
	assert.Contains(t, response.Content, fmt.Sprintf("%s_001.txt", writer.base))
	assert.True(t, strings.HasPrefix(response.Content, "[PARTIAL TOOL RESULT PREVIEW"))
}

func (a *srwRewriteAgent) BeforeRequest(context.Context, *[]llms.MessageContent) error { return nil }
func (a *srwRewriteAgent) ObserveResponse(context.Context, lightweight.ResponseObservation) error {
	return nil
}
func (a *srwRewriteAgent) BeforeRequestWithSingleGeneration(ctx context.Context, h *[]llms.MessageContent, op lightweight.SingleGenerationOperation) error {
	a.rewriter.BindSingleGeneration(op)
	defer a.rewriter.BindSingleGeneration(nil)
	_, err := a.Execute(ctx, h)
	return err
}

type srwInlineModel struct{}

func (srwInlineModel) GenerateContent(context.Context, []llms.MessageContent, ...llms.CallOption) (*llms.ContentResponse, error) {
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "done"}}}, nil
}
func (srwInlineModel) Call(context.Context, string, ...llms.CallOption) (string, error) {
	return "done", nil
}

func TestCleanupReserveAppliesToInitialAndFallbackRequests(t *testing.T) {
	for _, policy := range []struct {
		name          string
		reserve, hint int
	}{{"explicit", 8192, 0}, {"corrected", 0, 65536}} {
		t.Run(policy.name, func(t *testing.T) {
			first, s1 := srwNewScriptedServer(t, http.StatusInternalServerError, "")
			second, s2 := srwNewScriptedServer(t, http.StatusOK, "fallback")
			registry := &core.BackendRegistry{}
			srwRegisterSizedBackend(t, registry, "summary", s1.URL, models.ModelPurposeSummarization, 32768, policy.hint)
			running := srwRegisterSizedBackend(t, registry, "worker", s2.URL, models.ModelPurposeAgent, 32768, policy.hint)
			pool := agentpool.New(agentpool.WithMaxWorkers(1))
			t.Cleanup(pool.StopAndWait)
			app, err := sessionrewrite.NewSession(sessionrewrite.SessionParams{
				Registry: registry, Running: running, Pool: pool, BackendName: "worker", ContextTokens: 32768, MaxTokensHint: policy.hint,
				Layout: sessioncompact.NewMinimalLayout(1), Identity: "reserve",
				Compaction: config.CompactionConfig{TargetRatio: .5, TriggerRatio: .75, GenerationReserve: policy.reserve, ArchiveDir: t.TempDir(), CleanupPrompt: "compact"},
			})
			require.NoError(t, err)
			for _, size := range []int{26000, 23000} {
				h := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeSystem, "system"), llms.TextParts(llms.ChatMessageTypeHuman, strings.Repeat("x", size))}
				layout := sessioncompact.NewMinimalLayout(1)
				limits, err := sessioncompact.ComputeLimits(sessioncompact.LimitInput{ContextTokens: 2000, TargetRatio: .5, TriggerRatio: .75, GenerationReserve: 200}, nil)
				require.NoError(t, err)
				planner, err := sessioncompact.NewPlanner(limits, contextestimator.New().State(), sessioncompact.RequestShape{})
				require.NoError(t, err)
				plan, err := planner.Plan(sessioncompact.PlanInput{History: h, Layout: layout, UnseenStart: 2})
				require.NoError(t, err)
				result, err := app.Rewriter.Rewrite(t.Context(), sessioncompact.RewriteInput{History: h, Layout: layout, UnseenStart: 2, Plan: plan})
				require.NoError(t, err)
				if size == 26000 {
					require.Empty(t, first.captured())
					require.Empty(t, second.captured())
					require.Contains(t, srwRenderHistory(result.History), "No summary is available.")
					continue
				}
				require.Len(t, first.captured(), 1)
				require.Len(t, second.captured(), 1)
				require.Contains(t, srwRenderHistory(result.History), "fallback")
			}
		})
	}
}
