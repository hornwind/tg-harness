package msghandler

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestHandleImmediateResponse_StoresEnrichedInstructions proves that the
// user message persisted by HandleImmediateResponse carries the same
// Instructions value that was rendered into the outgoing LLM history.
//
// The handler enriches the caller's message in place through a pointer
// alias, so after the call carriage.Msg.Instructions is exactly the value
// the LLM saw. The stored copy must be byte-identical to it. Today the
// storage append takes a value copy of the message before the enrichment
// runs, so the stored copy keeps the pre-enrichment Instructions and this
// test fails.
//
// All five turn types that funnel into this single storage site are
// covered: plain private messages, replies with an injected summary,
// cooldown summary answers, group greetings, and cron task prompts.
func TestHandleImmediateResponse_StoresEnrichedInstructions(t *testing.T) {
	tempDir := t.TempDir()
	systemPromptFile := filepath.Join(tempDir, "system_prompt.txt")
	require.NoError(t, os.WriteFile(systemPromptFile, []byte("You are a helpful assistant."), 0644))

	origCfg := config.GetConfig()
	config.SetConfig(&config.Config{
		MainSystemPromptFilePath: systemPromptFile,
		CharacterName:            "TestBot",
		ReplyAnswerPrompt:        "ANSWER-PROMPT-MARKER",
	})
	defer config.SetConfig(origCfg)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprint(w, `{
			"id": "chatcmpl-instructions",
			"object": "chat.completion",
			"created": 1700000000,
			"model": "test-model",
			"choices": [
				{
					"index": 0,
					"message": {"role": "assistant", "content": "Here is your answer."},
					"finish_reason": "stop"
				}
			],
			"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
		}`)
	}))
	defer server.Close()

	fakeLLM, err := openai.New(
		openai.WithModel("test-model"),
		openai.WithBaseURL(server.URL),
		openai.WithToken("test-key"),
	)
	require.NoError(t, err)

	registry := core.GetBackendRegistry()
	modelCfg := config.ModelConfig{
		Name:   "test-model",
		Model:  "test-model",
		URL:    server.URL,
		APIKey: "test-key",
	}
	require.NoError(t, registry.RegisterBackend("default", modelCfg, true, models.ModelPurposeDefault, fakeLLM))
	t.Cleanup(func() { assert.NoError(t, registry.RemoveBackend("default")) })

	mgr := requeststate.NewDefaultRequestStateManager()
	mh := &MessageHandler{storage: NewMockRepository(), stateManager: mgr}

	testCases := []struct {
		name         string
		chatID       int64
		msgType      models.MsgType
		instructions string
		text         string
	}{
		{
			name:         "plain private message",
			chatID:       999001,
			msgType:      models.MsgTypePrivate,
			instructions: "",
			text:         "hello there",
		},
		{
			name:         "reply with injected summary",
			chatID:       999002,
			msgType:      models.MsgTypeReply,
			instructions: "Context: earlier the group discussed deploy plans\n\nOriginal message: reply to me",
			text:         "reply to me",
		},
		{
			name:         "cooldown summary answer",
			chatID:       999003,
			msgType:      models.MsgTypeSummary,
			instructions: "Cooldown answer prompt text",
			text:         "Summary of accumulated backlog",
		},
		{
			name:         "group greet mention",
			chatID:       999004,
			msgType:      models.MsgTypeMention,
			instructions: "Greet the new member warmly",
			text:         "",
		},
		{
			name:         "cron scheduled task",
			chatID:       999005,
			msgType:      models.MsgTypeCron,
			instructions: "",
			text:         "Scheduled task prompt",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			carriage := &models.Carriage{
				MsgType:   tc.msgType,
				ChatID:    tc.chatID,
				Recipient: "test_recipient",
				Msg: &models.Message{
					ID:           1,
					Username:     "testuser",
					Role:         "user",
					Text:         tc.text,
					Instructions: tc.instructions,
				},
			}

			requestID := fmt.Sprintf("req-instr-%s", tc.name)
			ctx := requeststate.SetRequestIDInContext(t.Context(), requestID)
			result, err := mh.HandleImmediateResponse(ctx, tc.chatID, carriage)
			require.NoError(t, err)
			require.NotNil(t, result)

			// The handler stores under the default prefix; element 0 is the
			// user-message copy, later elements are the assistant reply.
			ctxBkt, err := mh.storage.GetCtxBucket(strconv.FormatInt(tc.chatID, 10))
			require.NoError(t, err)
			stored, err := ctxBkt.GetCurrentContext("")
			require.NoError(t, err)
			require.NotEmpty(t, stored)

			// The in-place enrichment mutated the caller's message, so this
			// is exactly the value that was rendered for the LLM.
			sent := carriage.Msg.Instructions
			wantEnriched := fmt.Sprintf("%s\n%s", tc.instructions, "ANSWER-PROMPT-MARKER")
			assert.Equal(t, wantEnriched, sent,
				"sent Instructions must be the enriched form (control: upstream behavior, unchanged by the fix)")
			assert.Equal(t, sent, stored[0].Instructions,
				"stored user message must be byte-identical to the sent one")
		})
	}
}
