package msghandler

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/attachfiles"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestDrainAttachments covers the drain contract in isolation: silent skip
// without a request ID, nil for missing and empty entries, snapshot-and-clear
// for a populated entry, and a warning-free nil (no panic) for a wrong-typed
// entry.
func TestDrainAttachments(t *testing.T) {
	mgr := requeststate.NewDefaultRequestStateManager()
	mh := &MessageHandler{stateManager: mgr}

	t.Run("empty request ID returns nil", func(t *testing.T) {
		assert.Nil(t, mh.drainAttachments(""))
	})

	t.Run("missing entry returns nil", func(t *testing.T) {
		assert.Nil(t, mh.drainAttachments("req-drain-missing"))
	})

	t.Run("populated entry drains and clears", func(t *testing.T) {
		fl := attachfiles.NewFileList()
		require.True(t, fl.Add("/abs/a.pdf"))
		require.True(t, fl.Add("/abs/b.txt"))
		require.NoError(t, mgr.SetState("req-drain-1", attachfiles.ToolName, fl))

		got := mh.drainAttachments("req-drain-1")
		assert.Equal(t, []string{"/abs/a.pdf", "/abs/b.txt"}, got)

		// The accumulator was cleared: a second drain is a no-op.
		assert.Nil(t, mh.drainAttachments("req-drain-1"))

		// The entry itself survives until the per-request cleanup; only its
		// accumulated paths are gone.
		state, ok := mgr.GetState("req-drain-1", attachfiles.ToolName)
		require.True(t, ok)
		remaining, isFL := state.(*attachfiles.FileList)
		require.True(t, isFL)
		assert.Empty(t, remaining.Snapshot())
	})

	t.Run("empty entry returns nil", func(t *testing.T) {
		fl := attachfiles.NewFileList()
		require.NoError(t, mgr.SetState("req-drain-empty", attachfiles.ToolName, fl))
		assert.Nil(t, mh.drainAttachments("req-drain-empty"))
	})

	t.Run("wrong type warns and returns nil", func(t *testing.T) {
		require.NoError(t, mgr.SetState("req-drain-wrong", attachfiles.ToolName, "not a file list"))
		var got []string
		require.NotPanics(t, func() {
			got = mh.drainAttachments("req-drain-wrong")
		})
		assert.Nil(t, got)

		// A type mismatch changes nothing: the offending entry stays as-is.
		state, ok := mgr.GetState("req-drain-wrong", attachfiles.ToolName)
		require.True(t, ok)
		assert.Equal(t, "not a file list", state)
	})
}

// TestHandleImmediateResponse_DrainWiresBothReturnSites drives
// HandleImmediateResponse through both MsgType branches with a fake LLM
// backend and asserts the drained files reach the returned carriage on
// either return site, with the entry cleared afterwards.
func TestHandleImmediateResponse_DrainWiresBothReturnSites(t *testing.T) {
	tempDir := t.TempDir()
	systemPromptFile := filepath.Join(tempDir, "system_prompt.txt")
	require.NoError(t, os.WriteFile(systemPromptFile, []byte("You are a helpful assistant."), 0644))

	origCfg := config.GetConfig()
	config.SetConfig(&config.Config{
		MainSystemPromptFilePath: systemPromptFile,
		CharacterName:            "TestBot",
	})
	defer config.SetConfig(origCfg)

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprint(w, `{
			"id": "chatcmpl-drain",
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
		Url:    server.URL,
		ApiKey: "test-key",
	}
	require.NoError(t, registry.RegisterBackend("default", modelCfg, true, models.ModelPurposeDefault, fakeLLM))
	t.Cleanup(func() { assert.NoError(t, registry.RemoveBackend("default")) })

	mgr := requeststate.NewDefaultRequestStateManager()
	mh := &MessageHandler{storage: NewMockRepository(), stateManager: mgr}

	testCases := []struct {
		name            string
		requestID       string
		chatID          int64
		msgType         models.MsgType
		replyTo         int
		expectedMsgType models.MsgType
		files           []string
	}{
		{
			name:            "reply carriage takes the reply-response return site",
			requestID:       "req-drain-reply",
			chatID:          888001,
			msgType:         models.MsgTypeReply,
			replyTo:         4242,
			expectedMsgType: models.MsgTypeReplyResponse,
			files:           []string{"/abs/report.pdf"},
		},
		{
			name:            "plain carriage takes the interval-response return site",
			requestID:       "req-drain-interval",
			chatID:          888002,
			msgType:         models.MsgTypePrivate,
			replyTo:         0,
			expectedMsgType: models.MsgTypeIntervalResponse,
			files:           []string{"/abs/first.txt", "/abs/second.png"},
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			fl := attachfiles.NewFileList()
			for _, p := range tc.files {
				require.True(t, fl.Add(p))
			}
			require.NoError(t, mgr.SetState(tc.requestID, attachfiles.ToolName, fl))

			carriage := &models.Carriage{
				MsgType:   tc.msgType,
				ChatID:    tc.chatID,
				ReplyTo:   tc.replyTo,
				Recipient: "test_recipient",
				Msg: &models.Message{
					ID:       1,
					Username: "testuser",
					Role:     "user",
					Text:     "please attach the files",
				},
			}

			ctx := requeststate.SetRequestIDInContext(t.Context(), tc.requestID)
			result, err := mh.HandleImmediateResponse(ctx, tc.chatID, carriage)

			require.NoError(t, err)
			require.NotNil(t, result)
			assert.Equal(t, tc.expectedMsgType, result.MsgType)
			assert.Equal(t, tc.files, result.Files)

			// The entry is cleared afterwards: either the deferred
			// per-request cleanup already removed it, or what remains is an
			// empty accumulator.
			state, ok := mgr.GetState(tc.requestID, attachfiles.ToolName)
			if ok {
				remaining, isFL := state.(*attachfiles.FileList)
				require.True(t, isFL)
				assert.Empty(t, remaining.Snapshot())
			}
		})
	}
}
