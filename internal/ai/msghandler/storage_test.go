package msghandler

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/messagestorage"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestTurnStage_AcceptChoice_RequiresValidNativeCapture(t *testing.T) {
	validNative := json.RawMessage(`{"role":"assistant","content":"hello","reasoning_content":"think","future":{"id":9007199254740993}}`)
	validChoice := func() *llms.ContentChoice {
		return &llms.ContentChoice{
			Content:          "hello",
			ReasoningContent: "think",
			NativeMessage:    append(json.RawMessage(nil), validNative...),
		}
	}

	t.Run("missing capture", func(t *testing.T) {
		stage := newTurnStage(messagestorage.Origin{API: "openai_chat", Backend: "backend", Model: "model"})
		choice := validChoice()
		choice.NativeMessage = nil
		_, err := stage.acceptChoice(choice)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "missing")
		assert.Empty(t, stage.groups)
	})
	t.Run("null capture", func(t *testing.T) {
		stage := newTurnStage(messagestorage.Origin{API: "openai_chat", Backend: "backend", Model: "model"})
		choice := validChoice()
		choice.NativeMessage = json.RawMessage("null")
		_, err := stage.acceptChoice(choice)
		require.Error(t, err)
		assert.Empty(t, stage.groups)
	})
	t.Run("capture error", func(t *testing.T) {
		stage := newTurnStage(messagestorage.Origin{API: "openai_chat", Backend: "backend", Model: "model"})
		choice := validChoice()
		choice.NativeCaptureError = errors.New("malformed chunk")
		_, err := stage.acceptChoice(choice)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "malformed chunk")
		assert.Empty(t, stage.groups)
	})
	t.Run("invalid capture json", func(t *testing.T) {
		stage := newTurnStage(messagestorage.Origin{API: "openai_chat", Backend: "backend", Model: "model"})
		choice := validChoice()
		choice.NativeMessage = json.RawMessage(`{"role":`)
		_, err := stage.acceptChoice(choice)
		require.Error(t, err)
		assert.Empty(t, stage.groups)
	})
	t.Run("unsupported capture projection", func(t *testing.T) {
		stage := newTurnStage(messagestorage.Origin{API: "openai_chat", Backend: "backend", Model: "model"})
		choice := validChoice()
		choice.NativeMessage = json.RawMessage(`{"role":"assistant","content":null,"function_call":{"name":"f","arguments":"{}"}}`)
		_, err := stage.acceptChoice(choice)
		require.Error(t, err)
		assert.Empty(t, stage.groups)
	})
	t.Run("content mismatch", func(t *testing.T) {
		stage := newTurnStage(messagestorage.Origin{API: "openai_chat", Backend: "backend", Model: "model"})
		choice := validChoice()
		choice.Content = "different"
		_, err := stage.acceptChoice(choice)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "content")
		assert.Empty(t, stage.groups)
	})
	t.Run("reasoning mismatch", func(t *testing.T) {
		stage := newTurnStage(messagestorage.Origin{API: "openai_chat", Backend: "backend", Model: "model"})
		choice := validChoice()
		choice.ReasoningContent = "other"
		_, err := stage.acceptChoice(choice)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "reasoning")
		assert.Empty(t, stage.groups)
	})
	t.Run("tool argument mismatch", func(t *testing.T) {
		stage := newTurnStage(messagestorage.Origin{API: "openai_chat", Backend: "backend", Model: "model"})
		choice := &llms.ContentChoice{
			NativeMessage: json.RawMessage(`{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"probe","arguments":"{\"a\":1}"}}]}`),
			ToolCalls: []llms.ToolCall{{
				ID:   "call_1",
				Type: "function",
				FunctionCall: &llms.FunctionCall{
					Name:      "probe",
					Arguments: `{"a":2}`,
				},
			}},
		}
		_, err := stage.acceptChoice(choice)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "tool call")
		assert.Empty(t, stage.groups)
	})
	t.Run("valid capture keeps original bytes", func(t *testing.T) {
		stage := newTurnStage(messagestorage.Origin{API: "openai_chat", Backend: "backend", Model: "model"})
		choice := validChoice()
		generation, err := stage.acceptChoice(choice)
		require.NoError(t, err)
		require.NotNil(t, generation)
		require.Len(t, stage.groups, 1)
		assert.JSONEq(t, string(validNative), string(generation.native))
		assert.Contains(t, string(generation.native), "9007199254740993")
	})
}

func TestTurnStage_BuildSeparatesNativeAndSyntheticCalls(t *testing.T) {
	native := json.RawMessage(`{"role":"assistant","content":null,"reasoning_content":"planned","future":{"id":9007199254740993},"tool_calls":[` +
		`{"id":"call_a","type":"function","function":{"name":"first","arguments":"{\"z\": 1,\"a\": 2}"}},` +
		`{"id":"call_b","type":"function","function":{"name":"second","arguments":"{}"}}]}`)
	stage := newTurnStage(messagestorage.Origin{API: "openai_chat", Backend: "backend", Model: "model"})
	generation, err := stage.acceptChoice(&llms.ContentChoice{
		ReasoningContent: "planned",
		NativeMessage:    native,
		ToolCalls: []llms.ToolCall{
			{ID: "call_a", Type: "function", FunctionCall: &llms.FunctionCall{Name: "first", Arguments: `{"z": 1,"a": 2}`}},
			{ID: "call_b", Type: "function", FunctionCall: &llms.FunctionCall{Name: "second", Arguments: `{}`}},
		},
	})
	require.NoError(t, err)
	require.NoError(t, generation.addSynthetic(llms.ToolCall{
		ID: "call_ctxstatus_1", Type: "function",
		FunctionCall: &llms.FunctionCall{Name: "context_status", Arguments: "{}"},
	}, "context_status"))
	require.NoError(t, generation.addSynthetic(llms.ToolCall{
		ID: "call_steering_1", Type: "function",
		FunctionCall: &llms.FunctionCall{Name: "incoming_message", Arguments: "{}"},
	}, "steering"))
	generation.addResult("call_a", "first", "alpha", boolPtr(false))
	generation.addResult("call_b", "second", "beta", boolPtr(true))
	generation.addResult("call_ctxstatus_1", "context_status", `{"used":1}`, boolPtr(false))
	generation.addResult("call_steering_1", "incoming_message", `{"content":"steer"}`, nil)

	rows, err := stage.build()
	require.NoError(t, err)
	require.Len(t, rows, 5)
	require.NoError(t, validateMessageBatch(rows))

	var record struct {
		V    int `json:"v"`
		Data struct {
			Origin         messagestorage.Origin          `json:"origin"`
			Items          []json.RawMessage              `json:"items"`
			SyntheticCalls []messagestorage.SyntheticCall `json:"synthetic_calls"`
		} `json:"data"`
	}
	require.NoError(t, json.Unmarshal(rows[0].StorageRecord, &record))
	assert.Equal(t, 1, record.V)
	assert.Equal(t, "openai_chat", record.Data.Origin.API)
	require.Len(t, record.Data.Items, 1)
	require.JSONEq(t, string(native), string(record.Data.Items[0]))
	assert.Contains(t, string(rows[0].StorageRecord), `9007199254740993`)
	require.Equal(t, []messagestorage.SyntheticCall{
		{CallID: "call_ctxstatus_1", Name: "context_status", Arguments: "{}", Source: "context_status"},
		{CallID: "call_steering_1", Name: "incoming_message", Arguments: "{}", Source: "steering"},
	}, record.Data.SyntheticCalls)

	rowsMeta := func(index int) (callID, output string, isError *bool) {
		var data struct {
			CallID string `json:"call_id"`
			Output struct {
				Kind string `json:"kind"`
				Text string `json:"text"`
			} `json:"output"`
			IsError *bool `json:"is_error"`
		}
		var envelope struct {
			Role string          `json:"role"`
			Data json.RawMessage `json:"data"`
		}
		require.NoError(t, json.Unmarshal(rows[index].StorageRecord, &envelope))
		assert.Equal(t, "tool", envelope.Role)
		require.NoError(t, json.Unmarshal(envelope.Data, &data))
		assert.Equal(t, "text", data.Output.Kind)
		return data.CallID, data.Output.Text, data.IsError
	}
	callID, output, isError := rowsMeta(1)
	assert.Equal(t, "call_a", callID)
	assert.Equal(t, "alpha", output)
	require.NotNil(t, isError)
	assert.False(t, *isError)
	callID, output, isError = rowsMeta(2)
	assert.Equal(t, "call_b", callID)
	assert.Equal(t, "beta", output)
	require.NotNil(t, isError)
	assert.True(t, *isError)
	callID, output, isError = rowsMeta(3)
	assert.Equal(t, "call_ctxstatus_1", callID)
	assert.Equal(t, `{"used":1}`, output)
	require.NotNil(t, isError)
	assert.False(t, *isError)
	callID, output, isError = rowsMeta(4)
	assert.Equal(t, "call_steering_1", callID)
	assert.Equal(t, `{"content":"steer"}`, output)
	assert.Nil(t, isError, "is_error is omitted when the outcome is not known")
	assert.NotContains(t, string(rows[4].StorageRecord), `"is_error"`)
}

func TestStageToolOutcomes_RecordsKnownErrorsInOrder(t *testing.T) {
	history := []llms.MessageContent{
		{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{llms.ToolCallResponse{ToolCallID: "a", Name: "first", Content: "ok"}}},
		{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{llms.ToolCallResponse{ToolCallID: "b", Name: "second", Content: "failed"}}},
	}
	generation := &stagedGeneration{}
	require.NoError(t, stageToolOutcomes(&history, []bool{false, true}, generation))
	require.Len(t, generation.results, 2)
	assert.Equal(t, "a", generation.results[0].callID)
	require.NotNil(t, generation.results[0].isError)
	assert.False(t, *generation.results[0].isError)
	assert.Equal(t, "b", generation.results[1].callID)
	require.NotNil(t, generation.results[1].isError)
	assert.True(t, *generation.results[1].isError)

	malformed := []llms.MessageContent{{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{llms.TextContent{Text: "no response"}}}}
	err := stageToolOutcomes(&malformed, []bool{true}, &stagedGeneration{})
	require.Error(t, err)
}

func TestAttributedVisibleText_IncludesSafeContentOnly(t *testing.T) {
	localRaw, err := messagestorage.Encode(models.Message{
		Role:         "user",
		Username:     "alice",
		Timestamp:    "Mon, 02 Jan 2006 15:04:05 +0300",
		Text:         "ORIGINAL-TEXT",
		Instructions: "PRIVATE-INSTRUCTION",
		RelatedMsg:   "RELATED-TEXT",
		ReplyContext: "REPLY-CONTEXT",
	})
	require.NoError(t, err)
	local, err := messagestorage.Decode(localRaw)
	require.NoError(t, err)
	localText, err := attributedVisibleText(&local)
	require.NoError(t, err)
	assert.Contains(t, localText, "ORIGINAL-TEXT")
	assert.Contains(t, localText, "RELATED-TEXT")
	assert.Equal(t, 1, strings.Count(localText, "REPLY-CONTEXT"))
	assert.Contains(t, localText, "<timestamp>Mon, 02 Jan 2006 15:04:05 +0300</timestamp>")
	assert.Contains(t, localText, "<username>alice</username>")
	assert.NotContains(t, localText, "PRIVATE-INSTRUCTION")

	assistant, err := messagestorage.NewGeneration(
		models.Message{Username: "TestBot", Timestamp: "Mon, 02 Jan 2006 15:04:05 +0300"},
		messagestorage.Origin{API: "openai_chat", Backend: "backend", Model: "model"},
		[]json.RawMessage{json.RawMessage(`{"role":"assistant","content":"VISIBLE-ANSWER","reasoning_content":"PRIVATE-REASONING"}`)},
		nil,
	)
	require.NoError(t, err)
	assistantText, err := attributedVisibleText(&assistant)
	require.NoError(t, err)
	assert.Contains(t, assistantText, "VISIBLE-ANSWER")
	assert.NotContains(t, assistantText, "PRIVATE-REASONING")

	toolResult, err := messagestorage.NewToolResult(
		models.Message{Username: "TestBot", Timestamp: "Mon, 02 Jan 2006 15:04:05 +0300"},
		"call_1", "probe", "TOOL-OUTPUT", nil,
	)
	require.NoError(t, err)
	resultText, err := attributedVisibleText(&toolResult)
	require.NoError(t, err)
	assert.Contains(t, resultText, "TOOL-OUTPUT")

	preparedTool := models.Message{Role: "tool", Text: "COMPACTED-TOOL-SUMMARY"}
	preparedText, err := attributedVisibleText(&preparedTool)
	require.NoError(t, err)
	assert.Contains(t, preparedText, "COMPACTED-TOOL-SUMMARY")
}

func TestRenderIncomingText_ReplyContextOnceAndCleanDurableCopy(t *testing.T) {
	origCfg := config.GetConfig()
	config.SetConfig(&config.Config{
		CharacterName:        "TestBot",
		ReplyAnswerPrompt:    "REPLY-PROMPT",
		CooldownAnswerPrompt: "COOLDOWN-PROMPT",
	})
	t.Cleanup(func() { config.SetConfig(origCfg) })

	carriage := &models.Carriage{
		MsgType: models.MsgTypeReply,
		Msg: &models.Message{
			Role:         "user",
			Username:     "alice",
			Timestamp:    "Mon, 02 Jan 2006 15:04:05 +0300",
			Text:         "ORIGINAL-TEXT",
			Instructions: "EXPLICIT-INSTRUCTION",
			RelatedMsg:   "RELATED-TEXT",
			ReplyContext: "ACCUMULATED-SUMMARY",
		},
	}
	durable := durableIncomingMessage(carriage)
	assert.Equal(t, "EXPLICIT-INSTRUCTION", durable.Instructions)
	assert.Equal(t, "ACCUMULATED-SUMMARY", durable.ReplyContext)
	assert.Equal(t, "ORIGINAL-TEXT", durable.Text)
	assert.Equal(t, "EXPLICIT-INSTRUCTION", carriage.Msg.Instructions, "carriage must not be mutated")

	rendered := renderIncomingText(carriage.Msg, incomingRequestInstructions(carriage))
	assert.Equal(t, 1, strings.Count(rendered, "EXPLICIT-INSTRUCTION"))
	assert.Contains(t, rendered, "EXPLICIT-INSTRUCTION\nREPLY-PROMPT</instructions>")
	assert.Equal(t, 1, strings.Count(rendered, "ORIGINAL-TEXT"))
	assert.Equal(t, 1, strings.Count(rendered, "RELATED-TEXT"))
	assert.Equal(t, 1, strings.Count(rendered, "ACCUMULATED-SUMMARY"))
	assert.Contains(t, rendered, "ORIGINAL-TEXT\n<reply_context>\nACCUMULATED-SUMMARY\n</reply_context>")

	summaryCarriage := &models.Carriage{
		MsgType: models.MsgTypeSummary,
		Msg:     &models.Message{Role: "user", Text: "SUMMARY-TEXT", Instructions: "COOLDOWN-PROMPT"},
	}
	assert.Equal(t, "", durableIncomingMessage(summaryCarriage).Instructions,
		"the automatic cooldown prompt must not be durable")
	summaryRequest := renderIncomingText(summaryCarriage.Msg, incomingRequestInstructions(summaryCarriage))
	assert.Contains(t, summaryRequest, "COOLDOWN-PROMPT\nREPLY-PROMPT</instructions>")
	assert.Equal(t, 1, strings.Count(summaryRequest, "COOLDOWN-PROMPT"))

	greeting := &models.Carriage{
		MsgType: models.MsgTypeMention,
		Msg:     &models.Message{Role: "user", Text: "", Instructions: "Greet the newcomer"},
	}
	assert.Equal(t, "Greet the newcomer", durableIncomingMessage(greeting).Instructions)
	instructionOnly := renderIncomingText(greeting.Msg, incomingRequestInstructions(greeting))
	assert.Contains(t, instructionOnly, "Greet the newcomer\nREPLY-PROMPT</instructions>")
	assert.NotContains(t, instructionOnly, "ORIGINAL-TEXT")
}

func TestAccumulationTurnCapability_RefusesMissingAtomicCommit(t *testing.T) {
	var legacy legacyTurnBucket
	_, err := accumulationTurnCapability(&legacy)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "atomic accumulation turn commit")
}

func TestReplyTurn_ReplyContextPersistedSeparatelyAndRenderedOnce(t *testing.T) {
	for _, summarized := range []bool{false, true} {
		name := "concatenated"
		if summarized {
			name = "summarized"
		}
		t.Run(name, func(t *testing.T) {
			dir := t.TempDir()
			prompt := filepath.Join(dir, "system.txt")
			require.NoError(t, os.WriteFile(prompt, []byte("SYSTEM-PROMPT"), 0o600))
			origCfg := config.GetConfig()
			config.SetConfig(&config.Config{
				MainSystemPromptFilePath: prompt,
				CharacterName:            "TestBot",
				ReplyAnswerPrompt:        "REPLY-PROMPT",
				SummarizationPrompt:      "Summarize",
			})
			t.Cleanup(func() { config.SetConfig(origCfg) })

			defaultServer, defaultBodies := newStatusCaptureServer(t, wirePlainResponse, wirePlainResponse)
			registerWireBackend(t, "default", models.ModelPurposeDefault, defaultServer.URL, "low")
			var sumBodies func() []string
			if summarized {
				sumServer, bodies := newStatusCaptureServer(t, `{"id":"summary","object":"chat.completion","model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":"UNIQUE-SUMMARY-TEXT"},"finish_reason":"stop"}]}`)
				sumBodies = bodies
				registerWireBackend(t, "summary-test", models.ModelPurposeSummarization, sumServer.URL, "low")
			}

			repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(dir, "reply-context.db"), "contexts")
			require.NoError(t, err)
			t.Cleanup(repo.Close)
			chatID := int64(600030)
			bucket, err := repo.GetCtxBucket("600030")
			require.NoError(t, err)
			if summarized {
				require.NoError(t, bucket.StoreMessages("accumulation", []models.Message{
					{ID: 1, Role: "user", Username: "bob", Text: "SUMMARY-INPUT-FACT-1"},
					{ID: 2, Role: "user", Username: "bob", Text: "SUMMARY-INPUT-FACT-2"},
					{ID: 3, Role: "user", Username: "bob", Text: "SUMMARY-INPUT-FACT-3"},
					{ID: 4, Role: "user", Username: "bob", Text: "SUMMARY-INPUT-FACT-4"},
					{ID: 5, Role: "user", Username: "bob", Text: "SUMMARY-INPUT-FACT-5"},
				}))
			} else {
				require.NoError(t, bucket.StoreMessages("accumulation", []models.Message{
					{ID: 1, Role: "user", Username: "bob", Text: "REPLY-CONTEXT-MARKER"},
				}))
			}
			mh := &MessageHandler{storage: repo, stateManager: requeststate.NewDefaultRequestStateManager()}
			carriage := &models.Carriage{
				MsgType:   models.MsgTypeReply,
				ChatID:    chatID,
				Recipient: "rcpt",
				Msg: &models.Message{
					Role:         "user",
					Username:     "alice",
					Text:         "ORIGINAL-USER-TEXT",
					Instructions: "EXPLICIT-INSTRUCTION",
				},
			}
			answer, err := mh.HandleReplyResponse(t.Context(), chatID, carriage)
			require.NoError(t, err)
			require.NotNil(t, answer)
			assert.Equal(t, "EXPLICIT-INSTRUCTION", carriage.Msg.Instructions)

			marker := "REPLY-CONTEXT-MARKER"
			if summarized {
				marker = "UNIQUE-SUMMARY-TEXT"
				sumRequests := sumBodies()
				require.Len(t, sumRequests, 1)
				assert.Equal(t, 1, strings.Count(sumRequests[0], "SUMMARY-INPUT-FACT-1"))
			}

			messageContents := func(body string) []string {
				var request struct {
					Messages []struct {
						Role    string `json:"role"`
						Content string `json:"content"`
					} `json:"messages"`
				}
				require.NoError(t, json.Unmarshal([]byte(body), &request))
				out := make([]string, 0, len(request.Messages))
				for _, m := range request.Messages {
					out = append(out, m.Content)
				}
				return out
			}
			findContent := func(body, needle string) string {
				for _, content := range messageContents(body) {
					if strings.Contains(content, needle) {
						return content
					}
				}
				t.Fatalf("request has no message containing %q", needle)
				return ""
			}
			firstBodies := defaultBodies()
			require.Len(t, firstBodies, 1)
			initial := findContent(firstBodies[0], "ORIGINAL-USER-TEXT")
			assert.Equal(t, 1, strings.Count(initial, "ORIGINAL-USER-TEXT"))
			assert.Contains(t, initial, "EXPLICIT-INSTRUCTION\nREPLY-PROMPT</instructions>")
			assert.Equal(t, 1, strings.Count(initial, "<reply_context>"))
			assert.Equal(t, 1, strings.Count(initial, "</reply_context>"))
			assert.Equal(t, 1, strings.Count(initial, marker))
			openAt := strings.Index(initial, "<reply_context>")
			markerAt := strings.Index(initial, marker)
			closeAt := strings.Index(initial, "</reply_context>")
			assert.Less(t, openAt, markerAt)
			assert.Less(t, markerAt, closeAt)

			rows, err := bucket.GetCurrentContext("")
			require.NoError(t, err)
			require.NotEmpty(t, rows)
			var durable *models.Message
			for _, row := range rows {
				if row.Role == "user" {
					durable = row
					break
				}
			}
			require.NotNil(t, durable)
			assert.Equal(t, "ORIGINAL-USER-TEXT", durable.Text)
			assert.Equal(t, "EXPLICIT-INSTRUCTION", durable.Instructions)
			assert.Contains(t, durable.ReplyContext, marker)
			raw := string(durable.StorageRecord)
			assert.Equal(t, 1, strings.Count(raw, `"reply_context"`))
			assert.NotContains(t, raw, "REPLY-PROMPT")
			assert.Equal(t, 1, strings.Count(raw, marker))

			next := &models.Carriage{
				MsgType: models.MsgTypePrivate,
				ChatID:  chatID,
				Msg:     &models.Message{Role: "user", Username: "alice", Text: "SECOND-INPUT"},
			}
			_, err = mh.HandleImmediateResponse(t.Context(), chatID, next)
			require.NoError(t, err)
			allBodies := defaultBodies()
			require.Len(t, allBodies, 2)
			replay := findContent(allBodies[1], "ORIGINAL-USER-TEXT")
			assert.Equal(t, 1, strings.Count(replay, "ORIGINAL-USER-TEXT"))
			assert.Equal(t, 1, strings.Count(replay, "<reply_context>"))
			assert.Equal(t, 1, strings.Count(replay, marker))
			assert.NotContains(t, replay, "REPLY-PROMPT")
			assert.NotContains(t, allBodies[1], "EXPLICIT-INSTRUCTION")
			assert.Contains(t, allBodies[1], "REPLY-PROMPT")
		})
	}
}

// func TestReplyTurn_AssistantRoleDoesNotConsumeAccumulation(t *testing.T) {
// 	dir := t.TempDir()
// 	prompt := filepath.Join(dir, "system.txt")
// 	require.NoError(t, os.WriteFile(prompt, []byte("SYSTEM-PROMPT"), 0o600))
// 	origCfg := config.GetConfig()
// 	config.SetConfig(&config.Config{
// 		MainSystemPromptFilePath: prompt,
// 		CharacterName:            "TestBot",
// 		ReplyAnswerPrompt:        "REPLY-PROMPT",
// 		SummarizationPrompt:      "Summarize",
// 	})
// 	t.Cleanup(func() { config.SetConfig(origCfg) })

// 	server, _ := newStatusCaptureServer(t, wirePlainResponse)
// 	registerWireBackend(t, "default", models.ModelPurposeDefault, server.URL, "low")

// 	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(dir, "assistant-reply.db"), "contexts")
// 	require.NoError(t, err)
// 	t.Cleanup(repo.Close)
// 	chatID := int64(600031)
// 	bucket, err := repo.GetCtxBucket("600031")
// 	require.NoError(t, err)
// 	require.NoError(t, bucket.StoreMessages("accumulation", []models.Message{
// 		{ID: 1, Role: "user", Username: "bob", Text: "ACCUMULATED-CHATTER"},
// 	}))

// 	mh := &MessageHandler{storage: repo, stateManager: requeststate.NewDefaultRequestStateManager()}
// 	carriage := &models.Carriage{
// 		MsgType: models.MsgTypeReply,
// 		ChatID:  chatID,
// 		Msg: &models.Message{
// 			Role:     "assistant",
// 			Username: "agent_aletheia",
// 			Text:     "ALETHEIA-RESULT",
// 		},
// 	}
// 	ctx := steering.Bind(t.Context(), func(context.Context, func(*models.Carriage) bool) ([]*models.Carriage, error) {
// 		return nil, nil
// 	})
// 	answer, err := mh.HandleReplyResponse(ctx, chatID, carriage)
// 	require.NoError(t, err)
// 	require.NotNil(t, answer)
// 	require.NotNil(t, answer.Msg)
// 	assert.Equal(t, "Here is your answer.", answer.Msg.Text)

// 	accumulated, err := bucket.GetCurrentContext("accumulation")
// 	require.NoError(t, err)
// 	require.Len(t, accumulated, 1)
// 	assert.Equal(t, "ACCUMULATED-CHATTER", accumulated[0].Text)

// 	rows, err := bucket.GetCurrentContext("")
// 	require.NoError(t, err)
// 	var durable *models.Message
// 	for _, row := range rows {
// 		if row.Role == "assistant" && row.Text == "ALETHEIA-RESULT" {
// 			durable = row
// 			break
// 		}
// 	}
// 	require.NotNil(t, durable)
// 	assert.NotContains(t, string(durable.StorageRecord), `"reply_context"`)
// }

// legacyTurnBucket exposes only the base ContextBucket interface, so it
// deliberately lacks CommitAccumulationTurn.
type legacyTurnBucket struct {
	models.ContextBucket
}

func boolPtr(value bool) *bool { return &value }
