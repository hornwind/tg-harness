package msghandler

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// Explicit creation instructions and automatic request additions are
// separate: only the explicit string is durable, ReplyAnswerPrompt and the
// automatic cooldown answering prompt stay on the fresh request copy.
func TestHandleImmediateResponse_PersistsExplicitInstructionsOnly(t *testing.T) {
	tempDir := t.TempDir()
	systemPromptFile := filepath.Join(tempDir, "system_prompt.txt")
	require.NoError(t, os.WriteFile(systemPromptFile, []byte("You are a helpful assistant."), 0644))

	origCfg := config.GetConfig()
	config.SetConfig(&config.Config{
		MainSystemPromptFilePath: systemPromptFile,
		CharacterName:            "TestBot",
		ReplyAnswerPrompt:        "ANSWER-PROMPT-MARKER",
		CooldownAnswerPrompt:     "COOLDOWN-PROMPT-MARKER",
	})
	defer config.SetConfig(origCfg)

	var mu sync.Mutex
	var requests []string
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, readErr := io.ReadAll(r.Body)
		if readErr != nil {
			http.Error(w, readErr.Error(), http.StatusBadRequest)
			return
		}
		mu.Lock()
		requests = append(requests, string(body))
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprint(w, wirePlainResponse)
	}))
	defer server.Close()
	registerWireBackend(t, "default", models.ModelPurposeDefault, server.URL, "low")

	mgr := requeststate.NewDefaultRequestStateManager()
	mh := &MessageHandler{storage: NewMockRepository(), stateManager: mgr}

	testCases := []struct {
		name             string
		chatID           int64
		msgType          models.MsgType
		instructions     string
		text             string
		wantRequestBase  string
		wantPersistedIns string
	}{
		{
			name:            "plain private message",
			chatID:          999001,
			msgType:         models.MsgTypePrivate,
			instructions:    "",
			text:            "hello there",
			wantRequestBase: "",
		},
		{
			name:             "reply with explicit creation instructions",
			chatID:           999002,
			msgType:          models.MsgTypeReply,
			instructions:     "EXPLICIT-CREATION-INSTRUCTION",
			text:             "reply to me",
			wantRequestBase:  "EXPLICIT-CREATION-INSTRUCTION",
			wantPersistedIns: "EXPLICIT-CREATION-INSTRUCTION",
		},
		{
			name:            "cooldown summary answer",
			chatID:          999003,
			msgType:         models.MsgTypeSummary,
			instructions:    "COOLDOWN-PROMPT-MARKER",
			text:            "Summary of accumulated backlog",
			wantRequestBase: "COOLDOWN-PROMPT-MARKER",
		},
		{
			name:             "group greet mention",
			chatID:           999004,
			msgType:          models.MsgTypeMention,
			instructions:     "Greet the new member warmly",
			text:             "",
			wantRequestBase:  "Greet the new member warmly",
			wantPersistedIns: "Greet the new member warmly",
		},
		{
			name:            "cron scheduled task",
			chatID:          999005,
			msgType:         models.MsgTypeCron,
			instructions:    "",
			text:            "Scheduled task prompt",
			wantRequestBase: "",
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			mu.Lock()
			before := len(requests)
			mu.Unlock()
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

			assert.Equal(t, tc.instructions, carriage.Msg.Instructions,
				"request preparation must not mutate the creation instructions")
			mu.Lock()
			require.Greater(t, len(requests), before)
			request := requests[before]
			mu.Unlock()
			var sent struct {
				Messages []struct {
					Role    string `json:"role"`
					Content string `json:"content"`
				} `json:"messages"`
			}
			require.NoError(t, json.Unmarshal([]byte(request), &sent))
			require.NotEmpty(t, sent.Messages)
			current := sent.Messages[len(sent.Messages)-1]
			assert.Contains(t, current.Content, fmt.Sprintf("<instructions>%s\n%s</instructions>",
				tc.wantRequestBase, "ANSWER-PROMPT-MARKER"))

			ctxBkt, err := mh.storage.GetCtxBucket(strconv.FormatInt(tc.chatID, 10))
			require.NoError(t, err)
			stored, err := ctxBkt.GetCurrentContext("")
			require.NoError(t, err)
			require.NotEmpty(t, stored)
			assert.Equal(t, tc.wantPersistedIns, stored[0].Instructions)
			assert.Equal(t, tc.text, stored[0].Text)
			assert.Equal(t, "user", stored[0].Role)
			assert.False(t, strings.Contains(stored[0].Instructions, "ANSWER-PROMPT-MARKER"))
			if tc.msgType == models.MsgTypeSummary {
				assert.False(t, strings.Contains(stored[0].Instructions, "COOLDOWN-PROMPT-MARKER"))
			}
		})
	}
}
