package msghandler

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/messagestorage"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type forkWireRequest struct {
	Model        string  `json:"model"`
	ThinkingMode string  `json:"reasoning_effort"`
	Temperature  float64 `json:"temperature"`
	Messages     []struct {
		Role      string `json:"role"`
		Content   string `json:"content"`
		Reasoning string `json:"reasoning_content"`
	} `json:"messages"`
}

func registerForkWireBackend(t *testing.T, name string, purpose models.ModelPurpose, cfg config.ModelConfig, respond func(forkWireRequest) string) (*core.Backend, func() []forkWireRequest) {
	t.Helper()
	var mu sync.Mutex
	var requests []forkWireRequest
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req forkWireRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, "invalid request", http.StatusBadRequest)
			return
		}
		mu.Lock()
		requests = append(requests, req)
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, respond(req))
	}))
	t.Cleanup(server.Close)
	cfg.Name, cfg.URL, cfg.APIKey = name, server.URL, "test-key"
	client, err := openai.New(openai.WithModel(cfg.Model), openai.WithBaseURL(cfg.URL), openai.WithToken(cfg.APIKey))
	require.NoError(t, err)
	registry := core.GetBackendRegistry()
	require.NoError(t, registry.RegisterBackend(name, cfg, true, purpose, client))
	t.Cleanup(func() { _ = registry.RemoveBackend(name) })
	backend, err := registry.GetBackend(name)
	require.NoError(t, err)
	return backend, func() []forkWireRequest {
		mu.Lock()
		defer mu.Unlock()
		return append([]forkWireRequest(nil), requests...)
	}
}

func TestImmediateResponse_ForkUsesCallingBackend(t *testing.T) {
	dir := t.TempDir()
	systemPrompt := filepath.Join(dir, "prompt.md")
	require.NoError(t, os.WriteFile(systemPrompt, []byte("main instructions"), 0o600))
	previous := config.GetConfig()
	config.SetConfig(&config.Config{MainSystemPromptFilePath: systemPrompt, CharacterName: "test-bot"})
	t.Cleanup(func() { config.SetConfig(previous) })

	const (
		chatID           = 990013
		parentModel      = "fork-parent-model"
		historyMarker    = "INHERITED-CHAT-MARKER"
		reasoningMarker  = "PARENT-SAVED-REASONING"
		forkPrompt       = "FORK-TASK-MARKER"
		forkResponse     = `{"choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_fork","type":"function","function":{"name":"delegate_task","arguments":"{\"prompt\":\"FORK-TASK-MARKER\",\"fork_context\":true}"}}]},"finish_reason":"tool_calls"}]}`
		capacityResponse = `{"choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_capacity","type":"function","function":{"name":"context_status","arguments":"{}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`
	)
	parent, parentRequests := registerForkWireBackend(t, "default", models.ModelPurposeDefault,
		config.ModelConfig{
			Model: parentModel, ThinkingMode: "low", ContextLength: 200000, Temperature: 0.3,
			Scaling: &config.ScalingConfig{Temperature: config.ScalingRange{Default: 0.6, StartVal: 0.6, EndVal: 1}},
		},
		func(req forkWireRequest) string {
			last := req.Messages[len(req.Messages)-1]
			if last.Role != "user" {
				return wirePlainResponse
			}
			if last.Content == forkPrompt {
				return capacityResponse
			}
			return forkResponse
		})
	_, agentRequests := registerForkWireBackend(t, "fork-wire-agent", models.ModelPurposeAgent,
		config.ModelConfig{Model: "fork-agent-model", ThinkingMode: "high", ContextLength: 100000},
		func(forkWireRequest) string { return wirePlainResponse })

	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(dir, "chat.db"), "contexts")
	require.NoError(t, err)
	t.Cleanup(repo.Close)
	bucket, err := repo.GetCtxBucket("990013")
	require.NoError(t, err)
	saved, err := messagestorage.NewGeneration(models.Message{}, parent.ChatOrigin(), []json.RawMessage{
		json.RawMessage(`{"role":"assistant","content":"INHERITED-CHAT-MARKER","reasoning_content":"PARENT-SAVED-REASONING"}`),
	}, nil)
	require.NoError(t, err)
	require.NoError(t, bucket.StoreMessages("", []models.Message{{Role: "user", Text: "earlier user question"}, saved}))
	executor, err := tools.NewToolExecutor(repo)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, executor.Close()) })
	handler := &MessageHandler{storage: repo, toolExecutor: executor, stateManager: requeststate.NewDefaultRequestStateManager()}
	require.NoError(t, handler.storeContextLength(chatID, 100000))
	ctx := requeststate.SetRequestIDInContext(t.Context(), requeststate.GenerateRequestID(chatID))
	_, err = handler.HandleImmediateResponse(ctx, chatID, &models.Carriage{
		MsgType: models.MsgTypePrivate, ChatID: chatID, Recipient: "test_recipient",
		Msg: &models.Message{ID: 1, Username: "testuser", Role: "user", Text: "start the fork"},
	})
	require.NoError(t, err)

	assert.Empty(t, agentRequests(), "the agent-purpose endpoint must not receive the fork")
	got := parentRequests()
	require.Len(t, got, 4, "the calling endpoint must receive both main and both fork requests")
	fork := got[1]
	assert.Equal(t, parentModel, fork.Model)
	assert.Equal(t, "low", fork.ThinkingMode)
	assert.InDelta(t, 0.8, got[0].Temperature, 1e-6)
	assert.Equal(t, got[0].Temperature, fork.Temperature)
	require.NotEmpty(t, got[2].Messages)
	assert.Contains(t, got[2].Messages[len(got[2].Messages)-1].Content, "15 / 200,000 tokens")
	require.NotEmpty(t, fork.Messages)
	assert.Equal(t, forkPrompt, fork.Messages[len(fork.Messages)-1].Content)
	for _, message := range fork.Messages {
		if message.Content == historyMarker {
			assert.Equal(t, reasoningMarker, message.Reasoning)
			return
		}
	}
	t.Fatal("fork request is missing inherited chat history")
}

func TestToolCallHandler_PreservesConcurrentCallerBackends(t *testing.T) {
	previous := config.GetConfig()
	config.SetConfig(&config.Config{})
	t.Cleanup(func() { config.SetConfig(previous) })

	executor, err := tools.NewToolExecutor(NewMockRepository())
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, executor.Close()) })
	arrived := make(chan context.Context, 4)
	release := make(chan struct{})
	probe := &simpleProbeTool{
		name: "caller_backend_dispatch_probe",
		call: func(ctx context.Context, _ string) (string, error) {
			select {
			case arrived <- ctx:
			case <-ctx.Done():
				return "", ctx.Err()
			}
			select {
			case <-release:
				return "ok", nil
			case <-ctx.Done():
				return "", ctx.Err()
			}
		},
	}
	require.NoError(t, executor.RegisterTool(probe))
	t.Cleanup(func() { require.NoError(t, executor.RemoveTool(probe.Name())) })
	handler := &MessageHandler{toolExecutor: executor}
	declarations := []llms.Tool{probe.GetOpenAISchema()}
	respond := func(forkWireRequest) string { return wirePlainResponse }
	cfg := config.ModelConfig{Model: "unused-model", ContextLength: 100000}
	defaultBackend, _ := registerForkWireBackend(t, "default", models.ModelPurposeDefault, cfg, respond)
	agentBackend, _ := registerForkWireBackend(t, "dispatch-agent", models.ModelPurposeAgent, cfg, respond)
	left, _ := registerForkWireBackend(t, "dispatch-left", models.ModelPurposeChat, cfg, respond)
	right, _ := registerForkWireBackend(t, "dispatch-right", models.ModelPurposeChat, cfg, respond)

	ctx, cancel := context.WithTimeout(t.Context(), 10*time.Second)
	var workers sync.WaitGroup
	defer func() {
		cancel()
		workers.Wait()
	}()
	deadline, _ := ctx.Deadline()
	type caller struct {
		chatID  int64
		actor   string
		backend *core.Backend
		params  core.ScaledParameters
	}
	callers := map[string]caller{
		requeststate.GenerateRequestID(101): {101, "left-actor", left, core.ScaledParameters{Temperature: 0.2}},
		requeststate.GenerateRequestID(202): {202, "right-actor", right, core.ScaledParameters{Temperature: 0.8}},
	}
	done := make(chan error, len(callers))
	for requestID, caller := range callers {
		assert.NotSame(t, defaultBackend, caller.backend)
		assert.NotSame(t, agentBackend, caller.backend)
		child := requeststate.SetRequestIDInContext(ctx, requestID)
		child = requeststate.WithActor(child, caller.actor)
		child = requeststate.WithGraphToolsGrant(requeststate.WithToolScope(child, requeststate.ScopeMain))
		workers.Go(func() {
			history := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "start")}
			round := 0
			generate := func(_ context.Context, backend *core.Backend, _ []llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
				assert.Same(t, caller.backend, backend)
				round++
				if round <= 2 {
					return &llms.ContentResponse{Choices: []*llms.ContentChoice{{ToolCalls: makeToolCalls(probe.Name())}}}, nil
				}
				return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "done"}}}, nil
			}
			empty := &llms.ContentResponse{Choices: []*llms.ContentChoice{{}}}
			_, err := handler.toolCallHandler(child, caller.chatID, caller.backend, &history, &declarations, empty, caller.params, false, nil, nil, generate)
			done <- err
		})
	}

	seen := make(map[string]int, len(callers))
	for i := range 4 {
		select {
		case observed := <-arrived:
			requestID, ok := requeststate.GetRequestIDFromContext(observed)
			require.True(t, ok)
			want, ok := callers[requestID]
			require.True(t, ok)
			seen[requestID]++
			gotBackend, gotParams := core.ToolBackendFromContext(observed)
			require.Same(t, want.backend, gotBackend)
			assert.Equal(t, want.params, gotParams)
			assert.Equal(t, want.actor, requeststate.ActorFromContext(observed))
			scope, ok := requeststate.ToolScopeFromContext(observed)
			assert.True(t, ok)
			assert.Equal(t, requeststate.ScopeMain, scope)
			assert.True(t, requeststate.GraphToolsGrantFromContext(observed))
			actualDeadline, ok := observed.Deadline()
			assert.True(t, ok)
			assert.Equal(t, deadline, actualDeadline)
			if i == 1 {
				require.Len(t, seen, 2, "both first dispatches must overlap")
				close(release)
			}
		case <-ctx.Done():
			t.Fatal("timed out waiting for concurrent tool dispatch")
		}
	}
	for requestID := range callers {
		require.Equal(t, 2, seen[requestID], "expected dispatch after the empty retry and after the continuation")
		require.NoError(t, <-done)
	}
}
