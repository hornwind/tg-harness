package msghandler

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
	"sync/atomic"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/messagestorage"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	agent "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/require"
)

type roundtripProbe struct {
	noopProbeTool
	calls atomic.Int32
}

func TestMessageStorage_StreamedChoiceRoundTripAfterReopen(t *testing.T) {
	dir := t.TempDir()
	prompt := filepath.Join(dir, "system.txt")
	require.NoError(t, os.WriteFile(prompt, []byte("Configured system rule."), 0o600))
	oldConfig := config.GetConfig()
	config.SetConfig(&config.Config{MainSystemPromptFilePath: prompt, CharacterName: "TestBot"})
	t.Cleanup(func() { config.SetConfig(oldConfig) })
	const stream = `data: {"choices":[{"index":0,"delta":{"role":"assistant","content":null,"reasoning_content":"first ","future":{"id":9007199254740993},"tool_calls":[{"index":0,"id":"stream_a","type":"function","function":{"name":"noop_probe","arguments":"{\"value\":"}},{"index":1,"id":"stream_b","type":"function","function":{"name":"noop_probe","arguments":"{\"value\":"}}]}}]}

data: {"choices":[{"index":0,"delta":{"reasoning_content":"second","tool_calls":[{"index":1,"function":{"arguments":"\"B\"}"}},{"index":0,"function":{"arguments":"\"A\"}"}}]},"finish_reason":"tool_calls"}]}

data: [DONE]

`
	var calls atomic.Int32
	requests := make(chan []byte, 3)
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, "read request", http.StatusInternalServerError)
			return
		}
		requests <- body
		if calls.Add(1) == 1 {
			w.Header().Set("Content-Type", "text/event-stream")
			_, _ = io.WriteString(w, stream)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, wirePlainResponse)
	}))
	t.Cleanup(server.Close)
	registerWireBackend(t, "default", models.ModelPurposeDefault, server.URL, "low")
	backend, err := core.GetBackendRegistry().GetBackend("default")
	require.NoError(t, err)
	history := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "stream input")}
	pool := agentpool.New(agentpool.WithMaxWorkers(1))
	defer pool.StopAndWait()
	result, err := pool.SubmitSync(t.Context(), &agentpool.AgentTask{
		Agent: agent.New(backend.GetLLM(), nil, agent.WithSingleGeneration()), History: &history,
		LLMOptions: []llms.CallOption{llms.WithReturnThinking(true), llms.WithStreamingFunc(func(context.Context, []byte) error { return nil })},
	})
	require.NoError(t, err)
	choice := result.Response.Choices[0]
	require.NoError(t, choice.NativeCaptureError)
	require.Empty(t, choice.Content)
	require.Len(t, choice.ToolCalls, 2)
	const expected = `{"role":"assistant","content":null,"reasoning_content":"first second","future":{"id":9007199254740993},"tool_calls":[{"id":"stream_a","type":"function","function":{"name":"noop_probe","arguments":"{\"value\":\"A\"}"}},{"id":"stream_b","type":"function","function":{"name":"noop_probe","arguments":"{\"value\":\"B\"}"}}]}`
	require.JSONEq(t, expected, string(choice.NativeMessage))
	require.Contains(t, string(choice.NativeMessage), `"id":9007199254740993`)
	dbPath := filepath.Join(dir, "stream.db")
	repo, err := bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)
	t.Cleanup(func() { repo.Close() })
	probe := &roundtripProbe{}
	newHandler := func(repo *bboltstor.Repository) *MessageHandler {
		executor, err := tools.NewToolExecutor(repo)
		require.NoError(t, err)
		require.NoError(t, executor.RegisterTool(probe))
		return &MessageHandler{storage: repo, toolExecutor: executor, stateManager: requeststate.NewDefaultRequestStateManager()}
	}
	handler := newHandler(repo)
	stage := newTurnStage(backend.ChatOrigin())
	declarations := []llms.Tool{probe.GetOpenAISchema()}
	terminal, err := handler.toolCallHandler(t.Context(), 990012, backend, &history, &declarations, result.Response, core.ScaledParameters{}, false, nil, stage, generatePooled)
	require.NoError(t, err)
	require.EqualValues(t, 2, probe.calls.Load())
	require.Equal(t, "Here is your answer.", terminal.Choices[0].Content)
	rows, err := stage.build()
	require.NoError(t, err)
	require.NoError(t, validateMessageBatch(rows))
	require.Len(t, rows, 4)
	bucket, err := repo.GetCtxBucket("990012")
	require.NoError(t, err)
	require.NoError(t, bucket.StoreMessages("", append([]models.Message{{Role: "user", Text: "stream input"}}, rows...)))
	repo.Close()
	repo, err = bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)
	bucket, err = repo.GetCtxBucket("990012")
	require.NoError(t, err)
	stored, err := bucket.GetCurrentContext("")
	require.NoError(t, err)
	require.Len(t, stored, 5)
	for i, want := range map[int]string{1: expected, 4: string(terminal.Choices[0].NativeMessage)} {
		var record struct {
			Data struct {
				Items []json.RawMessage `json:"items"`
			} `json:"data"`
		}
		require.NoError(t, json.Unmarshal(stored[i].StorageRecord, &record))
		require.Len(t, record.Data.Items, 1)
		require.JSONEq(t, want, string(record.Data.Items[0]))
		if i == 1 {
			require.Contains(t, string(record.Data.Items[0]), `"id":9007199254740993`)
		}
	}
	_, err = newHandler(repo).HandleImmediateResponse(t.Context(), 990012, &models.Carriage{ChatID: 990012, MsgType: models.MsgTypePrivate, Msg: &models.Message{Role: "user", Text: "next input"}})
	require.NoError(t, err)
	require.EqualValues(t, 3, calls.Load())
	require.EqualValues(t, 2, probe.calls.Load(), "replay never dispatches tools")
	<-requests
	continuation, replay := <-requests, <-requests
	exchanges := func(body []byte) []json.RawMessage {
		var request struct {
			Messages []json.RawMessage `json:"messages"`
		}
		require.NoError(t, json.Unmarshal(body, &request))
		var exchange []json.RawMessage
		for _, message := range request.Messages {
			if strings.Contains(string(message), "stream_a") || strings.Contains(string(message), "stream_b") {
				exchange = append(exchange, message)
			}
		}
		return exchange
	}
	before, after := exchanges(continuation), exchanges(replay)
	require.Len(t, before, 3)
	require.Len(t, after, 3)
	for i := range before {
		require.JSONEq(t, string(before[i]), string(after[i]))
	}
	require.Contains(t, string(before[0]), "first second")
	require.Contains(t, string(before[1]), `result:`)
	require.NotEqual(t, string(before[1]), string(before[2]))
	require.Equal(t, 1, strings.Count(string(replay), "Here is your answer."))
	require.NotContains(t, string(replay), "9007199254740993", "unknown capture fields stay off the request wire")
}

func TestMessageStorage_TrustedAndHistoricalRolesOnWire(t *testing.T) {
	for _, model := range []string{"test-model", "o1"} {
		t.Run(model, func(t *testing.T) {
			dir := t.TempDir()
			prompt := filepath.Join(dir, "system.txt")
			require.NoError(t, os.WriteFile(prompt, []byte("TRUSTED-CONFIGURED-RULE"), 0o600))
			oldConfig := config.GetConfig()
			config.SetConfig(&config.Config{MainSystemPromptFilePath: prompt, CharacterName: "TestBot"})
			t.Cleanup(func() { config.SetConfig(oldConfig) })
			server, requests := newStatusCaptureServer(t, wirePlainResponse)
			llm, err := openai.New(openai.WithModel(model), openai.WithBaseURL(server.URL), openai.WithToken("test-key"))
			require.NoError(t, err)
			require.NoError(t, core.GetBackendRegistry().RegisterBackend("default", config.ModelConfig{Name: "default", Model: model, URL: server.URL}, true, models.ModelPurposeDefault, llm))
			t.Cleanup(func() { require.NoError(t, core.GetBackendRegistry().RemoveBackend("default")) })
			repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(dir, "roles.db"), "contexts")
			require.NoError(t, err)
			t.Cleanup(repo.Close)
			bucket, err := repo.GetCtxBucket("990011")
			require.NoError(t, err)
			legacy, err := messagestorage.Decode([]byte(`{"role":"system","text":"LEGACY-HISTORICAL-NOTE"}`))
			require.NoError(t, err)
			require.NoError(t, bucket.StoreMessages("", []models.Message{
				legacy,
				{Role: "system", Text: "V1-HISTORICAL-NOTE"},
				{Role: "assistant", Text: "HISTORICAL-ASSISTANT-REPLY"},
			}))
			handler := &MessageHandler{storage: repo, stateManager: requeststate.NewDefaultRequestStateManager()}
			_, err = handler.HandleImmediateResponse(t.Context(), 990011, &models.Carriage{
				ChatID: 990011, MsgType: models.MsgTypePrivate,
				Msg: &models.Message{Role: "user", Username: "alice", Text: "CURRENT-INPUT"},
			})
			require.NoError(t, err)
			bodies := requests()
			require.Len(t, bodies, 1)
			var request struct {
				Messages []struct {
					Role    string          `json:"role"`
					Content json.RawMessage `json:"content"`
				} `json:"messages"`
			}
			require.NoError(t, json.Unmarshal([]byte(bodies[0]), &request))
			markers := map[string]string{"TRUSTED-CONFIGURED-RULE": "system", "LEGACY-HISTORICAL-NOTE": "user", "V1-HISTORICAL-NOTE": "user", "HISTORICAL-ASSISTANT-REPLY": "assistant"}
			if model == "o1" {
				markers["TRUSTED-CONFIGURED-RULE"] = "user"
			}
			firstUser := -1
			for i, message := range request.Messages {
				if message.Role == "user" {
					firstUser = i
					break
				}
			}
			require.NotEqual(t, -1, firstUser)
			for marker, role := range markers {
				seen := 0
				for i, message := range request.Messages {
					if !strings.Contains(string(message.Content), marker) {
						continue
					}
					seen++
					require.Equal(t, role, message.Role, marker)
					if model == "o1" && marker == "TRUSTED-CONFIGURED-RULE" {
						require.Equal(t, firstUser, i)
						var parts []struct {
							Type string `json:"type"`
							Text string `json:"text"`
						}
						require.NoError(t, json.Unmarshal(message.Content, &parts), "merged system and human content uses a parts array")
						require.NotEmpty(t, parts)
						require.Equal(t, "text", parts[0].Type)
						require.Contains(t, parts[0].Text, marker)
					}
				}
				require.Equal(t, 1, seen, marker)
			}
		})
	}
}

func (p *roundtripProbe) Call(_ context.Context, input string) (string, error) {
	p.calls.Add(1)
	return "result:" + input, nil
}

func TestMessageStorage_HandlerRoundTripAfterReopen(t *testing.T) {
	for _, legacy := range []bool{false, true} {
		t.Run(fmt.Sprintf("legacy=%t", legacy), func(t *testing.T) {
			dir := t.TempDir()
			prompt := filepath.Join(dir, "system.txt")
			require.NoError(t, os.WriteFile(prompt, []byte("Follow the configured rules."), 0o600))
			oldConfig := config.GetConfig()
			config.SetConfig(&config.Config{MainSystemPromptFilePath: prompt, CharacterName: "TestBot", ReplyAnswerPrompt: "AUTOMATIC-INSTRUCTION"})
			t.Cleanup(func() { config.SetConfig(oldConfig) })

			const native = `{"role":"assistant","content":null,"reasoning_content":"check both","future":{"id":9007199254740993},"tool_calls":[{"id":"call_a","type":"function","function":{"name":"noop_probe","arguments":"{\"value\":\"A\"}"}},{"id":"call_b","type":"function","function":{"name":"noop_probe","arguments":"{\"value\":\"B\"}"}}]}`
			const terminal = `{"role":"assistant","content":"ROUNDTRIP-FINAL"}`
			completion := func(message, finish string) string {
				return fmt.Sprintf(`{"id":"recorded","object":"chat.completion","model":"test-model","choices":[{"index":0,"message":%s,"finish_reason":%q}],"usage":{"total_tokens":15}}`, message, finish)
			}
			server, requests := newStatusCaptureServer(t, completion(native, "tool_calls"), completion(terminal, "stop"), completion(`{"role":"assistant","content":"NEXT-ANSWER"}`, "stop"))
			registerWireBackend(t, "default", models.ModelPurposeDefault, server.URL, "low")
			path := filepath.Join(dir, "history.db")
			repo, err := bboltstor.OpenOrCreateRepository(path, "contexts")
			require.NoError(t, err)
			t.Cleanup(func() { repo.Close() })
			bucket, err := repo.GetCtxBucket("990010")
			require.NoError(t, err)
			if legacy {
				row, err := messagestorage.Decode([]byte(`{"role":"user","text":"LEGACY-PREFIX","instructions":"LEGACY-INSTRUCTION"}`))
				require.NoError(t, err)
				require.NoError(t, bucket.StoreMessages("", []models.Message{row}))
			}
			probe := &roundtripProbe{}
			newHandler := func(repo *bboltstor.Repository) *MessageHandler {
				executor, err := tools.NewToolExecutor(repo)
				require.NoError(t, err)
				require.NoError(t, executor.RegisterTool(probe))
				return &MessageHandler{storage: repo, toolExecutor: executor, stateManager: requeststate.NewDefaultRequestStateManager()}
			}
			carriage := func(text, instruction string) *models.Carriage {
				return &models.Carriage{ChatID: 990010, MsgType: models.MsgTypePrivate, Msg: &models.Message{Role: "user", Username: "alice", Text: text, Instructions: instruction}}
			}
			answer, err := newHandler(repo).HandleImmediateResponse(t.Context(), 990010, carriage("first", "EXPLICIT-INSTRUCTION"))
			require.NoError(t, err)
			require.Equal(t, "ROUNDTRIP-FINAL", answer.Msg.Text)
			require.EqualValues(t, 2, probe.calls.Load())
			rows, err := bucket.GetCurrentContext("")
			require.NoError(t, err)
			var captures []json.RawMessage
			for _, row := range rows {
				var record struct {
					Data struct {
						Items []json.RawMessage `json:"items"`
					} `json:"data"`
				}
				require.NoError(t, json.Unmarshal(row.StorageRecord, &record))
				captures = append(captures, record.Data.Items...)
			}
			require.Len(t, captures, 2)
			require.JSONEq(t, native, string(captures[0]))
			require.Contains(t, string(captures[0]), `"id":9007199254740993`)
			require.JSONEq(t, terminal, string(captures[1]))
			repo.Close()
			repo, err = bboltstor.OpenOrCreateRepository(path, "contexts")
			require.NoError(t, err)
			_, err = newHandler(repo).HandleImmediateResponse(t.Context(), 990010, carriage("next", ""))
			require.NoError(t, err)
			require.EqualValues(t, 2, probe.calls.Load(), "replay must not execute tools")
			bodies := requests()
			require.Len(t, bodies, 3)
			exchanges := func(body string) []json.RawMessage {
				var request struct {
					Messages []json.RawMessage `json:"messages"`
				}
				require.NoError(t, json.Unmarshal([]byte(body), &request))
				var result []json.RawMessage
				for _, message := range request.Messages {
					if strings.Contains(string(message), "call_a") || strings.Contains(string(message), "call_b") {
						result = append(result, message)
					}
				}
				return result
			}
			before, after := exchanges(bodies[1]), exchanges(bodies[2])
			require.Len(t, before, 3)
			require.Len(t, after, 3)
			for i := range before {
				require.JSONEq(t, string(before[i]), string(after[i]))
			}
			require.Contains(t, string(before[1]), `result:`)
			require.NotEqual(t, string(before[1]), string(before[2]))
			require.NotContains(t, bodies[2], "EXPLICIT-INSTRUCTION")
			require.NotContains(t, bodies[2], "LEGACY-INSTRUCTION")
			require.Equal(t, 1, strings.Count(bodies[2], "ROUNDTRIP-FINAL"))
		})
	}
}
