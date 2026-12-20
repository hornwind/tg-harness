package msghandler

import (
	"context"
	"encoding/json"
	"fmt"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendmessage"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
)

// Scripted wire bodies: a tool-call answer and a plain answer, both with
// controllable total_tokens usage so the utilization scenarios are exact.

const statusToolCallBody = `{"id":"chatcmpl-status","object":"chat.completion","created":1700000000,"model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":%s,"reasoning_content":"weighing the request","tool_calls":[{"id":"%s","type":"function","function":{"name":"%s","arguments":"{}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":%d}}`

const statusPlainBody = `{"id":"chatcmpl-status","object":"chat.completion","created":1700000000,"model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":"%s"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":%d}}`

const statusBothEmptyBody = `{"id":"chatcmpl-status","object":"chat.completion","created":1700000000,"model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":null},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":%d}}`

func statusToolCallScript(content, callID string, totalTokens int) string {
	return fmt.Sprintf(statusToolCallBody, content, callID, "noop_probe", totalTokens)
}

// newStatusCaptureServer starts an OpenAI-compatible fake that records every
// request body and answers with the scripted response bodies in order.
func newStatusCaptureServer(t *testing.T, scripted ...string) (*httptest.Server, func() []string) {
	t.Helper()
	var mu sync.Mutex
	var bodies []string
	served := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		mu.Lock()
		bodies = append(bodies, string(body))
		idx := served
		if idx >= len(scripted) {
			idx = len(scripted) - 1
		}
		served++
		mu.Unlock()

		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprint(w, scripted[idx])
	}))
	t.Cleanup(server.Close)
	return server, func() []string {
		mu.Lock()
		defer mu.Unlock()
		return append([]string(nil), bodies...)
	}
}

// newFailingServer always answers with a server error.
func newFailingServer(t *testing.T) *httptest.Server {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = fmt.Fprint(w, `{"error":{"message":"upstream exploded"}}`)
	}))
	t.Cleanup(server.Close)
	return server
}

// registerStatusBackend points a registry backend with the given context
// capacity at the fake server and removes it when the test ends.
func registerStatusBackend(t *testing.T, name string, purpose models.ModelPurpose, serverURL string, contextLength int) {
	t.Helper()
	fakeLLM, err := openai.New(
		openai.WithModel("test-model"),
		openai.WithBaseURL(serverURL),
		openai.WithToken("test-key"),
	)
	require.NoError(t, err)
	modelCfg := config.ModelConfig{
		Name:          "test-model",
		Model:         "test-model",
		URL:           serverURL,
		APIKey:        "test-key",
		ThinkingMode:  "low",
		ContextLength: contextLength,
	}
	require.NoError(t, core.GetBackendRegistry().RegisterBackend(name, modelCfg, true, purpose, fakeLLM))
	t.Cleanup(func() {
		_ = core.GetBackendRegistry().RemoveBackend(name)
	})
}

// noopProbeTool is a registered no-op tool the scripted model can call.
type noopProbeTool struct{}

func (n *noopProbeTool) Name() string        { return "noop_probe" }
func (n *noopProbeTool) Description() string { return "Test helper tool that returns a fixed answer." }

func (n *noopProbeTool) Call(ctx context.Context, input string) (string, error) {
	return "noop", nil
}

func (n *noopProbeTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        n.Name(),
			Description: n.Description(),
			Parameters: map[string]interface{}{
				"type":       "object",
				"properties": map[string]interface{}{},
			},
		},
	}
}

func (n *noopProbeTool) ValidateParameters(params map[string]interface{}) error { return nil }
func (n *noopProbeTool) HasRequestScopedState() bool                            { return false }

// newStatusTestHandler builds a handler with a real tool executor (so the
// registered status adapter resolves synthetic calls) and a no-op probe tool.
func newStatusTestHandler(t *testing.T) *MessageHandler {
	t.Helper()
	tempDir := t.TempDir()
	systemPromptFile := filepath.Join(tempDir, "system_prompt.txt")
	require.NoError(t, os.WriteFile(systemPromptFile, []byte("You are a helpful assistant."), 0o644))

	origCfg := config.GetConfig()
	config.SetConfig(&config.Config{
		MainSystemPromptFilePath: systemPromptFile,
		CharacterName:            "TestBot",
	})
	t.Cleanup(func() { config.SetConfig(origCfg) })

	repo := NewMockRepository()
	executor, err := tools.NewToolExecutor(repo)
	require.NoError(t, err)
	require.NoError(t, executor.RegisterTool(&noopProbeTool{}))

	return &MessageHandler{
		storage:      repo,
		toolExecutor: executor,
		stateManager: requeststate.NewDefaultRequestStateManager(),
	}
}

func statusCarriage(chatID int64) *models.Carriage {
	return &models.Carriage{
		MsgType:   models.MsgTypePrivate,
		ChatID:    chatID,
		Recipient: "test_recipient",
		Msg: &models.Message{
			ID:       1,
			Username: "testuser",
			Role:     "user",
			Text:     "hello",
		},
	}
}

// wireMessage is the subset of one request message the assertions need.
type wireMessage struct {
	Role      string `json:"role"`
	Content   any    `json:"content"`
	ToolCalls []struct {
		ID       string `json:"id"`
		Type     string `json:"type"`
		Function struct {
			Name      string `json:"name"`
			Arguments string `json:"arguments"`
		} `json:"function"`
	} `json:"tool_calls"`
	Name             string `json:"name"`
	ToolCallID       string `json:"tool_call_id"`
	ReasoningContent string `json:"reasoning_content"`
}

func parseWireMessages(t *testing.T, body string) []wireMessage {
	t.Helper()
	var req struct {
		Messages []wireMessage `json:"messages"`
	}
	require.NoError(t, json.Unmarshal([]byte(body), &req))
	return req.Messages
}

func wireText(v any) string {
	s, _ := v.(string)
	return s
}

// statusResults returns the tool results produced by context_status calls,
// in message order. Under the current fork serialization wire tool messages
// carry no tool name (the fork's name field is omitempty), so results are
// matched by the call IDs the assistant messages declared.
func statusResults(msgs []wireMessage) []string {
	ids := make(map[string]bool)
	for _, m := range msgs {
		if m.Role != "assistant" {
			continue
		}
		for _, tc := range m.ToolCalls {
			if tc.Function.Name == contextstatus.ToolName {
				ids[tc.ID] = true
			}
		}
	}
	var out []string
	for _, m := range msgs {
		if m.Role == "tool" && ids[m.ToolCallID] {
			out = append(out, wireText(m.Content))
		}
	}
	return out
}

// assistantToolCallMessages returns indices of assistant messages carrying
// tool calls.
func assistantToolCallMessages(msgs []wireMessage) []int {
	var out []int
	for i, m := range msgs {
		if m.Role == "assistant" && len(m.ToolCalls) > 0 {
			out = append(out, i)
		}
	}
	return out
}

func TestMainChatBoundary(t *testing.T) {
	t.Run("exactly 70 percent stays silent", func(t *testing.T) {
		mh := newStatusTestHandler(t)
		server, requests := newStatusCaptureServer(t,
			statusToolCallScript("null", "model-call-1", 70000),
			fmt.Sprintf(statusPlainBody, "done", 40000),
		)
		registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 100000)

		result, err := mh.HandleImmediateResponse(t.Context(), int64(991001), statusCarriage(991001))
		require.NoError(t, err)
		require.NotNil(t, result)

		bodies := requests()
		require.Len(t, bodies, 2, "one tool round only; a synthetic call would add no round")
		msgs := parseWireMessages(t, bodies[1])
		assert.Empty(t, statusResults(msgs), "exactly 70% must not inject")
		for _, i := range assistantToolCallMessages(msgs) {
			for _, tc := range msgs[i].ToolCalls {
				assert.NotEqual(t, contextstatus.ToolName, tc.Function.Name)
			}
		}
	})

	t.Run("70.01 percent injects once", func(t *testing.T) {
		mh := newStatusTestHandler(t)
		server, requests := newStatusCaptureServer(t,
			statusToolCallScript("null", "model-call-1", 70010),
			fmt.Sprintf(statusPlainBody, "done", 40000),
		)
		registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 100000)

		result, err := mh.HandleImmediateResponse(t.Context(), int64(991002), statusCarriage(991002))
		require.NoError(t, err)
		require.NotNil(t, result)

		bodies := requests()
		require.Len(t, bodies, 2)
		msgs := parseWireMessages(t, bodies[1])

		// Exactly one synthetic call appended after the model's call, with
		// the provider-compatible wire shape, and exactly one matching
		// tool result.
		calls := assistantToolCallMessages(msgs)
		require.Len(t, calls, 1)
		toolCalls := msgs[calls[0]].ToolCalls
		require.Len(t, toolCalls, 2)
		assert.Equal(t, "model-call-1", toolCalls[0].ID)
		assert.Equal(t, "noop_probe", toolCalls[0].Function.Name)
		assert.Equal(t, contextstatus.ToolName, toolCalls[1].Function.Name)
		assert.Equal(t, "function", toolCalls[1].Type)
		assert.Equal(t, "{}", toolCalls[1].Function.Arguments)
		assert.True(t, strings.HasPrefix(toolCalls[1].ID, "call_ctxstatus_"))

		results := statusResults(msgs)
		require.Len(t, results, 1)
		assert.Contains(t, results[0], "Context usage: 70.0% (70,010 / 100,000 tokens)")
	})
}

func TestMainChatTerminalObservation(t *testing.T) {
	t.Run("text-only final at 99 percent", func(t *testing.T) {
		mh := newStatusTestHandler(t)
		// The final response sits at 99% of capacity, which also crosses
		// the existing auto-compaction trigger: that second request is the
		// compaction helper's generation, not a status roundtrip. Its
		// scripted answer is text-only.
		server, requests := newStatusCaptureServer(t,
			fmt.Sprintf(statusPlainBody, "final answer", 99000),
			fmt.Sprintf(statusPlainBody, "compaction summary", 40000),
		)
		registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 100000)

		result, err := mh.HandleImmediateResponse(t.Context(), int64(991003), statusCarriage(991003))
		require.NoError(t, err)
		require.NotNil(t, result)
		assert.Equal(t, "final answer", result.Msg.Text)

		// One status-free conversation round plus the existing compaction
		// round: no extra model roundtrip is added solely to report
		// utilization.
		bodies := requests()
		require.Len(t, bodies, 2)
		for _, body := range bodies {
			msgs := parseWireMessages(t, body)
			assert.Empty(t, statusResults(msgs))
			for _, i := range assistantToolCallMessages(msgs) {
				for _, tc := range msgs[i].ToolCalls {
					assert.NotEqual(t, contextstatus.ToolName, tc.Function.Name)
				}
			}
		}
	})

	t.Run("both-empty regenerate path", func(t *testing.T) {
		mh := newStatusTestHandler(t)
		server, requests := newStatusCaptureServer(t,
			fmt.Sprintf(statusBothEmptyBody, 85000),
			fmt.Sprintf(statusPlainBody, "recovered", 40000),
		)
		registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 100000)

		result, err := mh.HandleImmediateResponse(t.Context(), int64(991004), statusCarriage(991004))
		require.NoError(t, err)
		require.NotNil(t, result)
		assert.Equal(t, "recovered", result.Msg.Text)

		// The empty first response is observed but never injected: the
		// regenerate round carries no synthetic call and no status result.
		bodies := requests()
		require.Len(t, bodies, 2)
		msgs := parseWireMessages(t, bodies[1])
		assert.Empty(t, statusResults(msgs))
	})

	t.Run("both-empty superseded attempt is neither persisted nor replayed", func(t *testing.T) {
		mh := newStatusTestHandler(t)
		server, requests := newStatusCaptureServer(t,
			fmt.Sprintf(statusBothEmptyBody, 85000),
			fmt.Sprintf(statusPlainBody, "recovered", 40000),
		)
		registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 100000)

		result, err := mh.HandleImmediateResponse(t.Context(), int64(991006), statusCarriage(991006))
		require.NoError(t, err)
		require.NotNil(t, result)
		assert.Equal(t, "recovered", result.Msg.Text)

		bodies := requests()
		require.Len(t, bodies, 2)
		firstRequest := parseWireMessages(t, bodies[0])
		retryRequest := parseWireMessages(t, bodies[1])
		assert.Equal(t, firstRequest, retryRequest,
			"the retry must reuse clean history without an empty assistant placeholder")

		bucket, err := mh.storage.GetCtxBucket("991006")
		require.NoError(t, err)
		stored, err := bucket.GetCurrentContext("")
		require.NoError(t, err)
		require.Len(t, stored, 2, "only the user input and the accepted answer are durable")
		assert.Equal(t, "user", stored[0].Role)
		assert.Equal(t, "hello", stored[0].Text)
		assert.Equal(t, "assistant", stored[1].Role)
		assert.Equal(t, "recovered", stored[1].Text)
	})

	t.Run("both-empty after retry fails closed without persistence", func(t *testing.T) {
		mh := newStatusTestHandler(t)
		server, requests := newStatusCaptureServer(t,
			fmt.Sprintf(statusBothEmptyBody, 85000),
			fmt.Sprintf(statusBothEmptyBody, 40000),
		)
		registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 100000)

		result, err := mh.HandleImmediateResponse(t.Context(), int64(991007), statusCarriage(991007))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "empty response after retry")
		assert.Nil(t, result)
		assert.Len(t, requests(), 2)

		bucket, err := mh.storage.GetCtxBucket("991007")
		require.NoError(t, err)
		stored, err := bucket.GetCurrentContext("")
		require.NoError(t, err)
		assert.Empty(t, stored, "a failed empty retry must not persist a partial turn")
	})

	t.Run("seam observes terminal and empty responses directly", func(t *testing.T) {
		// The terminal and both-empty responses are observed by the seam:
		// the tracker advances and the response's call list stays empty.
		tracker := contextstatus.New(100000, contextstatus.InjectOn)
		ctx := contextstatus.Bind(t.Context(), tracker)

		terminal := &llms.ContentResponse{Choices: []*llms.ContentChoice{{
			Content:        "final answer",
			GenerationInfo: map[string]any{"TotalTokens": 99000},
		}}}
		observeAndInjectStatus(ctx, terminal)
		snap := tracker.Snapshot()
		assert.Equal(t, uint64(1), snap.Seq)
		assert.True(t, snap.UtilizationValid)
		assert.Equal(t, 0.99, snap.Utilization)
		assert.Empty(t, terminal.Choices[0].ToolCalls)

		empty := &llms.ContentResponse{Choices: []*llms.ContentChoice{{
			GenerationInfo: map[string]any{"TotalTokens": 85000},
		}}}
		observeAndInjectStatus(ctx, empty)
		snap = tracker.Snapshot()
		assert.Equal(t, uint64(2), snap.Seq, "the both-empty response is still observed")
		assert.Equal(t, 0.85, snap.Utilization)
		assert.Empty(t, empty.Choices[0].ToolCalls)
	})
}

func TestMainChatLatestObservation(t *testing.T) {
	mh := newStatusTestHandler(t)
	server, requests := newStatusCaptureServer(t,
		statusToolCallScript("null", "c1", 71000),
		statusToolCallScript("null", "c2", 78000),
		statusToolCallScript("null", "c3", 80000),
		fmt.Sprintf(statusPlainBody, "done", 40000),
	)
	registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 100000)

	result, err := mh.HandleImmediateResponse(t.Context(), int64(991005), statusCarriage(991005))
	require.NoError(t, err)
	require.NotNil(t, result)

	bodies := requests()
	require.Len(t, bodies, 4, "three tool rounds plus the final answer")

	// Round one reported 71%; round two reported 78% (five points over the
	// acknowledged 0.71); round three at 80% stayed silent (two points over
	// 0.78). Every status result reflects its own response's usage, never
	// an older one.
	assert.Len(t, statusResults(parseWireMessages(t, bodies[1])), 1)
	assert.Contains(t, statusResults(parseWireMessages(t, bodies[1]))[0],
		"Context usage: 71.0% (71,000 / 100,000 tokens)")

	round2 := statusResults(parseWireMessages(t, bodies[2]))
	require.Len(t, round2, 2)
	assert.Contains(t, round2[0], "71.0% (71,000 / 100,000 tokens)")
	assert.Contains(t, round2[1], "78.0% (78,000 / 100,000 tokens)")

	round3 := statusResults(parseWireMessages(t, bodies[3]))
	assert.Len(t, round3, 2, "80% is under watermark-plus-five: no new status result")
}

func TestMainChatHistoryPreserved(t *testing.T) {
	mh := newStatusTestHandler(t)
	server, requests := newStatusCaptureServer(t,
		statusToolCallScript("\"let me check\"", "model-call-1", 72000),
		fmt.Sprintf(statusPlainBody, "done", 40000),
	)
	registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 100000)

	result, err := mh.HandleImmediateResponse(t.Context(), int64(991006), statusCarriage(991006))
	require.NoError(t, err)
	require.NotNil(t, result)

	bodies := requests()
	require.Len(t, bodies, 2)
	msgs := parseWireMessages(t, bodies[1])

	// The assistant message keeps its text, its original call with the
	// model's ID first, and gains the synthetic status call last; the two
	// tool results follow in call order with matching IDs.
	calls := assistantToolCallMessages(msgs)
	require.Len(t, calls, 1)
	i := calls[0]
	assert.Equal(t, "let me check", wireText(msgs[i].Content))
	assert.Equal(t, "weighing the request", msgs[i].ReasoningContent,
		"the assistant's separate reasoning survives the injected append into the next request")

	toolCalls := msgs[i].ToolCalls
	require.Len(t, toolCalls, 2)
	assert.Equal(t, "model-call-1", toolCalls[0].ID)
	assert.Equal(t, "function", toolCalls[0].Type)
	assert.Equal(t, contextstatus.ToolName, toolCalls[1].Function.Name)
	assert.Equal(t, "function", toolCalls[1].Type)

	require.Greater(t, len(msgs), i+2)
	assert.Equal(t, "tool", msgs[i+1].Role)
	assert.Equal(t, "model-call-1", msgs[i+1].ToolCallID)
	assert.Equal(t, "tool", msgs[i+2].Role)
	assert.Equal(t, toolCalls[1].ID, msgs[i+2].ToolCallID)
	assert.Contains(t, wireText(msgs[i+2].Content), "Context usage: 72.0% (72,000 / 100,000 tokens)")
}

func TestHelperLoopsIsolated(t *testing.T) {
	// The helper backend has its own capacity so its percentages differ
	// visibly from any main-chat numbers.
	sumMessages := []*models.Message{
		models.NewMessage(false, 1, "user", "user", "one", "", ""),
		models.NewMessage(false, 2, "user", "assistant", "two", "", ""),
	}

	t.Run("summarization helper binds its own backend capacity", func(t *testing.T) {
		mh := newStatusTestHandler(t)
		require.NoError(t, mh.toolExecutor.RegisterTool(sendmessage.New()))
		server, requests := newStatusCaptureServer(t,
			statusToolCallScript("null", "s1", 180000),
			fmt.Sprintf(statusPlainBody, "summary text", 181000),
		)
		registerStatusBackend(t, "summarizer", models.ModelPurposeSummarization, server.URL, 200000)

		// No outer tracker exists yet: the reply helper runs before the
		// main handler binds anything.
		summary, err := mh.summarizeMessages(t.Context(), int64(991007), "summarize", sumMessages)
		require.NoError(t, err)
		assert.Equal(t, "summary text", summary)

		bodies := requests()
		require.Len(t, bodies, 2)
		for _, body := range bodies {
			require.NotContains(t, body, `"name":"send_message"`)
		}
		results := statusResults(parseWireMessages(t, bodies[1]))
		require.Len(t, results, 1)
		assert.Contains(t, results[0], "Context usage: 90.0% (180,000 / 200,000 tokens)",
			"the helper reports against its own backend capacity, not a conversation's")
	})

	t.Run("compaction helper shadows the outer binding", func(t *testing.T) {
		mh := newStatusTestHandler(t)
		require.NoError(t, mh.toolExecutor.RegisterTool(sendmessage.New()))
		server, requests := newStatusCaptureServer(t,
			statusToolCallScript("null", "k1", 160000),
			fmt.Sprintf(statusPlainBody, "cleaned context", 161000),
		)
		registerStatusBackend(t, "summarizer", models.ModelPurposeSummarization, server.URL, 200000)

		// The outer conversation's tracker is live with a 0.99 watermark:
		// an inherited binding could never inject at 80%.
		outer := contextstatus.New(999999, contextstatus.InjectOn)
		outer.Acknowledge(contextstatus.Snapshot{Utilization: 0.99, UtilizationValid: true})
		ctx := contextstatus.Bind(t.Context(), outer)

		summary, err := mh.summarizeMessagesWithInstructions(ctx, int64(991008), sumMessages, "")
		require.NoError(t, err)
		assert.Equal(t, "cleaned context", summary)

		bodies := requests()
		require.Len(t, bodies, 2)
		for _, body := range bodies {
			require.NotContains(t, body, `"name":"send_message"`)
		}
		results := statusResults(parseWireMessages(t, bodies[1]))
		require.Len(t, results, 1, "the helper's fresh tracker injected where the inherited one could not")
		assert.Contains(t, results[0], "Context usage: 80.0% (160,000 / 200,000 tokens)")

		outerSnap := outer.Snapshot()
		assert.Equal(t, uint64(0), outerSnap.Seq, "the helper never observes through the outer tracker")
		assert.True(t, outerSnap.WatermarkSet)
		assert.Equal(t, 0.99, outerSnap.Watermark, "the helper never advances the outer watermark")
	})
}

func TestMainChatFailurePaths(t *testing.T) {
	t.Run("generation error produces no injection", func(t *testing.T) {
		mh := newStatusTestHandler(t)
		server := newFailingServer(t)
		registerStatusBackend(t, "default", models.ModelPurposeDefault, server.URL, 100000)

		result, err := mh.HandleImmediateResponse(t.Context(), int64(991009), statusCarriage(991009))
		require.Error(t, err)
		assert.Nil(t, result)
	})

	t.Run("seam guards nil and empty responses", func(t *testing.T) {
		tracker := contextstatus.New(100000, contextstatus.InjectOn)
		ctx := contextstatus.Bind(t.Context(), tracker)

		// Neither a nil response nor one without choices may panic or
		// inject; existing failure handling stays with the caller.
		observeAndInjectStatus(ctx, nil)
		observeAndInjectStatus(ctx, &llms.ContentResponse{})
		assert.Equal(t, uint64(0), tracker.Snapshot().Seq, "a failed response is never observed")
	})
}
