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
	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/skills"
	"github.com/hornwind/tg-harness/internal/ai/steering"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendmessage"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendsticker"
	"github.com/hornwind/tg-harness/internal/messagestorage"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

type forkWireRequest struct {
	Model            string          `json:"model"`
	ThinkingMode     string          `json:"reasoning_effort"`
	Temperature      float64         `json:"temperature"`
	FrequencyPenalty float64         `json:"frequency_penalty"`
	PresencePenalty  float64         `json:"presence_penalty"`
	Messages         []wireMessage   `json:"messages"`
	Tools            json.RawMessage `json:"tools"`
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
	config.SetConfig(&config.Config{
		MainSystemPromptFilePath: systemPrompt,
		CharacterName:            "test-bot",
		EnableMerkleCompaction:   true,
		ContextCompactionPrompt:  "Summarize the conversation",
		DelegateTask:             config.DefaultDelegateTaskConfig(),
		GraphMemory: config.GraphMemoryConfig{
			Enabled: true, UserContext: config.GraphMemoryUserContextConfig{Enabled: true},
		},
	})
	t.Cleanup(func() { config.SetConfig(previous) })
	loader := skills.GetLoader()
	previousSkillsDir := loader.SkillsDir
	loader.SkillsDir = dir
	t.Cleanup(func() {
		loader.SkillsDir = previousSkillsDir
		assert.NoError(t, loader.Scan())
	})
	skillDir := filepath.Join(dir, "summary-answering-rules")
	require.NoError(t, os.Mkdir(skillDir, 0o700))
	require.NoError(t, os.WriteFile(filepath.Join(skillDir, "SKILL.md"), []byte("---\nname: summary-answering-rules\ndescription: Test-only summary skill\n---\nEPHEMERAL-SKILL-MARKER\n"), 0o600))
	require.NoError(t, loader.Scan())

	const (
		chatID           = 990013
		parentModel      = "fork-parent-model"
		historyMarker    = "INHERITED-CHAT-MARKER"
		reasoningMarker  = "PARENT-SAVED-REASONING"
		enrichmentMarker = "UNSAVED-GRAPH-MARKER"
		steeringMarker   = "PREVIOUS-STEERING-MARKER"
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
			if last.Content == forkPrompt {
				return capacityResponse
			}
			if last.Role == "user" {
				return statusToolCallScript("null", "first_round", 15)
			}
			for _, msg := range req.Messages {
				if msg.ToolCallID == "call_fork" || msg.ToolCallID == "call_capacity" {
					return wirePlainResponse
				}
			}
			return forkResponse
		})
	_, agentRequests := registerForkWireBackend(t, "fork-wire-agent", models.ModelPurposeAgent,
		config.ModelConfig{Model: "fork-agent-model", ThinkingMode: "high", ContextLength: 100000},
		func(forkWireRequest) string { return wirePlainResponse })
	_, summaryRequests := registerForkWireBackend(t, "fork-wire-summary", models.ModelPurposeSummarization,
		config.ModelConfig{Model: "fork-summary-model", ContextLength: 100000},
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
	require.NoError(t, bucket.Set(ctxbuild.KeyMerkleTree, staleMerkleEnvelope()))
	require.NoError(t, bucket.Set(ctxbuild.KeyPinnedMemory, []byte("PINNED-MEMORY-MARKER")))
	executor, err := tools.NewToolExecutor(repo)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, executor.Close()) })
	require.NoError(t, executor.RegisterTool(sendmessage.New()))
	require.NoError(t, executor.RegisterTool(sendsticker.New(nil)))
	require.NoError(t, executor.RegisterTool(&simpleProbeTool{name: "noop_probe", call: func(context.Context, string) (string, error) {
		return "FIRST-TOOL-RESULT", nil
	}}))
	handler := &MessageHandler{storage: repo, toolExecutor: executor, stateManager: requeststate.NewDefaultRequestStateManager()}
	handler.SetUserContextReader(userContextReaderFunc(func(context.Context, int64, string, string) (memory.UserContextResult, error) {
		return memory.UserContextResult{XML: fmt.Sprintf("<graph_memory>%s</graph_memory>", enrichmentMarker), NicknameFacts: 1}, nil
	}))
	require.NoError(t, handler.storeContextLength(chatID, 100000))
	ctx := requeststate.SetRequestIDInContext(t.Context(), requeststate.GenerateRequestID(chatID))
	followup := &models.Carriage{
		MsgType: models.MsgTypePrivate, ChatID: chatID,
		Msg: &models.Message{ID: 2, Username: "other", Role: "user", Text: steeringMarker},
	}
	ctx = steering.Bind(ctx, func(_ context.Context, accept func(*models.Carriage) bool) ([]*models.Carriage, error) {
		if followup == nil || !accept(followup) {
			return nil, nil
		}
		claimed := followup
		followup = nil
		return []*models.Carriage{claimed}, nil
	})
	_, err = handler.HandleImmediateResponse(ctx, chatID, &models.Carriage{
		MsgType: models.MsgTypeSummary, ChatID: chatID, Recipient: "test_recipient",
		Msg: &models.Message{ID: 1, Username: "testuser", Role: "user", Text: "start the fork"},
	})
	require.NoError(t, err)

	assert.Empty(t, agentRequests())
	require.Len(t, summaryRequests(), 1, "the stale context must be rebuilt using the summary")
	got := parentRequests()
	require.Len(t, got, 5, "three chat requests and two requests for the fork")
	fork := got[2]
	assert.Equal(t, parentModel, fork.Model)
	assert.Equal(t, "low", fork.ThinkingMode)
	assert.GreaterOrEqual(t, got[0].Temperature, 0.6)
	assert.LessOrEqual(t, got[0].Temperature, 1.0)
	assert.Equal(t, got[1].Temperature, fork.Temperature)
	require.JSONEq(t, string(got[1].Tools), string(fork.Tools))
	assert.Contains(t, string(fork.Tools), `"name":"delegate_task"`)
	assert.NotContains(t, string(fork.Tools), `"name":"send_message"`)
	assert.NotContains(t, string(fork.Tools), `"name":"send_sticker"`)
	require.NotEmpty(t, got[3].Messages)
	assert.Contains(t, got[3].Messages[len(got[3].Messages)-1].Content, "15 / 200,000 tokens")
	require.Len(t, fork.Messages, len(got[1].Messages)+1)
	assert.Equal(t, got[1].Messages, fork.Messages[:len(got[1].Messages)])
	assert.Equal(t, forkPrompt, fork.Messages[len(fork.Messages)-1].Content)
	prefix, err := json.Marshal(got[1].Messages)
	require.NoError(t, err)
	for _, marker := range []string{
		"PINNED-MEMORY-MARKER", "context_summary", historyMarker, reasoningMarker,
		"EPHEMERAL-SKILL-MARKER", enrichmentMarker, "start the fork", "FIRST-TOOL-RESULT", steeringMarker,
	} {
		assert.Contains(t, string(prefix), marker)
	}
	assert.NotContains(t, string(prefix), "call_fork")
	for _, message := range fork.Messages {
		if message.Content == historyMarker {
			assert.Equal(t, reasoningMarker, message.ReasoningContent)
			return
		}
	}
	t.Fatal("fork request is missing inherited chat history")
}

func TestSummarizationForkUsesFixedSampling(t *testing.T) {
	previous := config.GetConfig()
	config.SetConfig(&config.Config{
		DelegateTask:        config.DefaultDelegateTaskConfig(),
		SummarizationPrompt: "Summarize the conversation",
	})
	t.Cleanup(func() { config.SetConfig(previous) })

	executor, err := tools.NewToolExecutor(NewMockRepository())
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, executor.Close()) })
	handler := &MessageHandler{toolExecutor: executor}
	messages := []*models.Message{{Role: "user", Text: "Conversation to summarize"}}
	_, isolatedRequests := registerForkWireBackend(t, "summary-fork-isolated", models.ModelPurposeAgent,
		config.ModelConfig{Model: "isolated-model"},
		func(forkWireRequest) string { return wirePlainResponse })

	const (
		chatID       = 990015
		model        = "summary-model"
		forkPrompt   = "Summarize the decisions"
		forkResponse = `{"choices":[{"index":0,"message":{"role":"assistant","content":null,"reasoning_content":"planning the summary","tool_calls":[{"id":"summary_fork","type":"function","function":{"name":"delegate_task","arguments":"{\"prompt\":\"Summarize the decisions\",\"fork_context\":true}"}}]},"finish_reason":"tool_calls"}]}`
	)
	for _, route := range []struct {
		name string
		run  func(context.Context) (string, error)
	}{
		{"reply", func(ctx context.Context) (string, error) {
			return handler.summarizeMessages(ctx, chatID, "Summarize the conversation", messages)
		}},
		{"compaction", func(ctx context.Context) (string, error) {
			return handler.summarizeMessagesWithInstructions(ctx, chatID, messages, "keep decisions")
		}},
	} {
		for _, sampling := range []struct {
			name                string
			temperature, topP   float32
			frequency, presence float32
		}{
			{name: "nonzero", temperature: 0.5, topP: 0.75, frequency: -0.5, presence: 0.25},
			{name: "zero"},
		} {
			t.Run(fmt.Sprintf("%s/%s", route.name, sampling.name), func(t *testing.T) {
				backend, capture := registerForkWireBackend(t, "summary-fork-parent", models.ModelPurposeSummarization,
					config.ModelConfig{
						Model: model, ThinkingMode: "low", ContextLength: 100000,
						Temperature: sampling.temperature, TopP: sampling.topP,
						FrequencyPenalty: sampling.frequency, PresencePenalty: sampling.presence,
						Scaling: &config.ScalingConfig{
							Temperature:      config.ScalingRange{Default: 1},
							TopP:             config.ScalingRange{Default: 1},
							FrequencyPenalty: config.ScalingRange{Default: 1},
							PresencePenalty:  config.ScalingRange{Default: 1},
						},
					},
					func(req forkWireRequest) string {
						last := req.Messages[len(req.Messages)-1]
						switch {
						case last.Role == "tool":
							return wirePlainResponse
						case last.Content == forkPrompt:
							return fmt.Sprintf(statusToolCallBody, "null", "summary_fork_status", "context_status", 15)
						default:
							return forkResponse
						}
					})

				// The OpenAI client does not serialize top-p, so check it at the call option boundary.
				params, options := initialSummaryOptions(backend, nil)
				var opts llms.CallOptions
				for _, apply := range options {
					apply(&opts)
				}
				assert.Equal(t, float64(sampling.topP), opts.TopP)
				assert.Equal(t, opts.TopP, params.TopP)

				summary, err := route.run(t.Context())
				require.NoError(t, err)
				require.NotEmpty(t, summary)
				requests := capture()
				require.Len(t, requests, 4, "initial summary, fork, fork continuation, and summary continuation")
				for i, req := range requests {
					assert.Equal(t, model, req.Model)
					assert.Equal(t, "low", req.ThinkingMode)
					assert.Equal(t, float64(sampling.temperature), req.Temperature, "request %d", i)
					assert.Equal(t, float64(sampling.frequency), req.FrequencyPenalty, "request %d", i)
					assert.Equal(t, float64(sampling.presence), req.PresencePenalty, "request %d", i)
				}
				initial, fork, forkContinuation, summaryContinuation := requests[0], requests[1], requests[2], requests[3]
				require.Len(t, fork.Messages, len(initial.Messages)+1)
				assert.Equal(t, initial.Messages, fork.Messages[:len(initial.Messages)])
				assert.Equal(t, forkPrompt, fork.Messages[len(initial.Messages)].Content)
				require.Len(t, forkContinuation.Messages, len(fork.Messages)+2)
				assert.Equal(t, "weighing the request", forkContinuation.Messages[len(fork.Messages)].ReasoningContent)
				assert.Equal(t, "summary_fork_status", forkContinuation.Messages[len(fork.Messages)+1].ToolCallID)
				require.Len(t, summaryContinuation.Messages, len(initial.Messages)+2)
				assert.Equal(t, "planning the summary", summaryContinuation.Messages[len(initial.Messages)].ReasoningContent)
				assert.Equal(t, "summary_fork", summaryContinuation.Messages[len(initial.Messages)+1].ToolCallID)
			})
		}
	}
	assert.Empty(t, isolatedRequests())
}

func TestToolCallHandler_PreservesConcurrentCallerContext(t *testing.T) {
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
