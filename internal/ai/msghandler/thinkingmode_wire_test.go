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
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const wirePlainResponse = `{"id":"chatcmpl-wire","object":"chat.completion","created":1700000000,"model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":"Here is your answer."},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`

// A plain-content first answer makes the tool-call handler early-return, so
// the immediate-path tests that must reach the shared tool-loop option set
// script this body first: one tool call, then plain content.
const wireToolCallResponse = `{"id":"chatcmpl-wire","object":"chat.completion","created":1700000000,"model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"call_1","type":"function","function":{"name":"noop_tool","arguments":"{}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`

// newWireCaptureServer starts an OpenAI-compatible fake that records every
// request's reasoning_effort and answers with the scripted response bodies
// in order; the last script entry repeats once the script is exhausted.
func newWireCaptureServer(t *testing.T, scripted ...string) (*httptest.Server, func() []string) {
	t.Helper()
	var mu sync.Mutex
	var efforts []string
	served := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		var req struct {
			ReasoningEffort string `json:"reasoning_effort"`
		}
		_ = json.Unmarshal(body, &req)
		mu.Lock()
		efforts = append(efforts, req.ReasoningEffort)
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
		return append([]string(nil), efforts...)
	}
}

// registerWireBackend points a registry backend at the fake server with the
// given thinking mode and removes it when the test ends.
func registerWireBackend(t *testing.T, name string, purpose models.ModelPurpose, serverURL, thinkingMode string) {
	t.Helper()
	fakeLLM, err := openai.New(
		openai.WithModel("test-model"),
		openai.WithBaseURL(serverURL),
		openai.WithToken("test-key"),
	)
	require.NoError(t, err)
	modelCfg := config.ModelConfig{
		Name:         "test-model",
		Model:        "test-model",
		URL:          serverURL,
		APIKey:       "test-key",
		ThinkingMode: thinkingMode,
	}
	require.NoError(t, core.GetBackendRegistry().RegisterBackend(name, modelCfg, true, purpose, fakeLLM))
	t.Cleanup(func() {
		_ = core.GetBackendRegistry().RemoveBackend(name)
	})
}

// TestImmediateResponse_ReasoningEffort_FollowsBackendMode drives the
// immediate-response path against a backend configured with an explicit
// non-default mode. The first scripted response carries a tool call so the
// shared tool-loop handler fires a second request: both the immediate and
// the tool-loop option sets must carry the backend's mode on the wire.
func TestImmediateResponse_ReasoningEffort_FollowsBackendMode(t *testing.T) {
	tempDir := t.TempDir()
	systemPromptFile := filepath.Join(tempDir, "system_prompt.txt")
	require.NoError(t, os.WriteFile(systemPromptFile, []byte("You are a helpful assistant."), 0644))

	origCfg := config.GetConfig()
	config.SetConfig(&config.Config{
		MainSystemPromptFilePath: systemPromptFile,
		CharacterName:            "TestBot",
	})
	defer config.SetConfig(origCfg)

	server, efforts := newWireCaptureServer(t, wireToolCallResponse, wirePlainResponse)
	registerWireBackend(t, "default", models.ModelPurposeDefault, server.URL, "low")

	repo := NewMockRepository()
	executor, err := tools.NewToolExecutor(repo)
	require.NoError(t, err)
	t.Cleanup(func() { require.NoError(t, executor.Close()) })
	mh := &MessageHandler{storage: repo, toolExecutor: executor, stateManager: requeststate.NewDefaultRequestStateManager()}
	chatID := int64(990001)
	carriage := &models.Carriage{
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

	result, err := mh.HandleImmediateResponse(t.Context(), chatID, carriage)
	require.NoError(t, err)
	require.NotNil(t, result)

	got := efforts()
	require.Len(t, got, 2)
	for i, effort := range got {
		assert.Equal(t, "low", effort, "request %d reasoning_effort", i)
	}
}

// TestImmediateResponse_ReasoningEffort_DefaultsToXHigh registers the
// default backend with thinkingMode unset and asserts the normalized
// default reaches the wire end-to-end.
func TestImmediateResponse_ReasoningEffort_DefaultsToXHigh(t *testing.T) {
	tempDir := t.TempDir()
	systemPromptFile := filepath.Join(tempDir, "system_prompt.txt")
	require.NoError(t, os.WriteFile(systemPromptFile, []byte("You are a helpful assistant."), 0644))

	origCfg := config.GetConfig()
	config.SetConfig(&config.Config{
		MainSystemPromptFilePath: systemPromptFile,
		CharacterName:            "TestBot",
	})
	defer config.SetConfig(origCfg)

	server, efforts := newWireCaptureServer(t, wirePlainResponse)
	registerWireBackend(t, "default", models.ModelPurposeDefault, server.URL, "")

	mh := &MessageHandler{storage: NewMockRepository(), stateManager: requeststate.NewDefaultRequestStateManager()}
	chatID := int64(990002)
	carriage := &models.Carriage{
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

	result, err := mh.HandleImmediateResponse(t.Context(), chatID, carriage)
	require.NoError(t, err)
	require.NotNil(t, result)

	got := efforts()
	require.Len(t, got, 1)
	assert.Equal(t, "xhigh", got[0])
}

// TestCompactionSummarization_ReasoningEffort_FollowsBackendMode drives the
// live force-compaction flow, which summarizes through the reply
// summarizer, and asserts the summarization backend's configured mode
// reaches the wire.
func TestCompactionSummarization_ReasoningEffort_FollowsBackendMode(t *testing.T) {
	origCfg := config.GetConfig()
	defer config.SetConfig(origCfg)
	config.SetConfig(&config.Config{
		CharacterName: "TestBot",
		AgentsDir:     t.TempDir(),
	})

	dbPath := filepath.Join(t.TempDir(), "test.db")
	repo, err := bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)
	defer repo.Close()

	chatID := int64(990003)
	ctxBkt, err := repo.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	require.NoError(t, ctxBkt.StoreMessages("", []models.Message{
		{Role: "user", Username: "alice", Text: "first message"},
		{Role: "assistant", Username: "bot", Text: "second message"},
	}))

	server, efforts := newWireCaptureServer(t, wirePlainResponse)
	registerWireBackend(t, "test-wire-summarization", models.ModelPurposeSummarization, server.URL, "low")

	mh := &MessageHandler{storage: repo}
	compacted, err := mh.ForceCompaction(t.Context(), chatID)
	require.NoError(t, err)
	assert.True(t, compacted)

	got := efforts()
	require.Len(t, got, 1)
	assert.Equal(t, "low", got[0])
}

// TestCompactionInstructionSummarization_ReasoningEffort_FollowsBackendMode
// calls the instructions-based summarizer directly: it currently has no
// production callers, so its option set is only reachable from tests.
func TestCompactionInstructionSummarization_ReasoningEffort_FollowsBackendMode(t *testing.T) {
	origCfg := config.GetConfig()
	defer config.SetConfig(origCfg)
	config.SetConfig(&config.Config{
		CharacterName:       "TestBot",
		SummarizationPrompt: "Summarize the conversation.",
	})

	server, efforts := newWireCaptureServer(t, wirePlainResponse)
	registerWireBackend(t, "test-wire-instr-summarization", models.ModelPurposeSummarization, server.URL, "low")

	mh := &MessageHandler{}
	summary, err := mh.summarizeMessagesWithInstructions(
		t.Context(),
		990004,
		[]*models.Message{{Role: "user", Username: "alice", Text: "first message"}},
		"keep the tone",
	)
	require.NoError(t, err)
	assert.Equal(t, "Here is your answer.", summary)

	got := efforts()
	require.Len(t, got, 1)
	assert.Equal(t, "low", got[0])
}
