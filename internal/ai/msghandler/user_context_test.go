package msghandler

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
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

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	bolt "go.etcd.io/bbolt"
)

type userContextReaderFunc func(context.Context, int64, string, string) (memory.UserContextResult, error)

func (f userContextReaderFunc) ReadUserContext(ctx context.Context, chatID int64, username, message string) (memory.UserContextResult, error) {
	return f(ctx, chatID, username, message)
}

func TestHandleImmediateResponse_UserContextNotPersisted(t *testing.T) {
	for _, withTools := range []bool{false, true} {
		t.Run(fmt.Sprintf("tools=%t", withTools), func(t *testing.T) {
			t.Chdir(t.TempDir())
			promptPath := filepath.Join(t.TempDir(), "system.txt")
			require.NoError(t, os.WriteFile(promptPath, []byte("Test system prompt"), 0o600))
			origCfg := config.GetConfig()
			t.Cleanup(func() { config.SetConfig(origCfg) })
			config.SetConfig(&config.Config{
				MainSystemPromptFilePath: promptPath,
				CharacterName:            "TestBot", ReplyAnswerPrompt: "BASELINE-REPLY-PROMPT",
				ContextCompactionPrompt: "Summarize the stored conversation",
				AgentsDir:               t.TempDir(),
				GraphMemory:             config.GraphMemoryConfig{Enabled: true, UserContext: config.GraphMemoryUserContextConfig{Enabled: true}},
			})
			repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "context.db"), "contexts")
			require.NoError(t, err)
			t.Cleanup(repo.Close)

			var requestMu sync.Mutex
			var requests [][]byte
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body, readErr := io.ReadAll(r.Body)
				if readErr != nil {
					http.Error(w, readErr.Error(), http.StatusBadRequest)
					return
				}
				requestMu.Lock()
				requests = append(requests, bytes.Clone(body))
				first := len(requests) == 1
				requestMu.Unlock()
				w.Header().Set("Content-Type", "application/json")
				response := wirePlainResponse
				if withTools && first {
					response = wireToolCallResponse
				}
				_, _ = io.WriteString(w, response)
			}))
			t.Cleanup(server.Close)
			registerWireBackend(t, "default", models.ModelPurposeDefault, server.URL, "low")
			registerWireBackend(t, "user-context-summary", models.ModelPurposeSummarization, server.URL, "low")
			mh := &MessageHandler{storage: repo, stateManager: requeststate.NewDefaultRequestStateManager()}
			if withTools {
				mh.toolExecutor, err = tools.NewToolExecutor(repo)
				require.NoError(t, err)
				t.Cleanup(func() { require.NoError(t, mh.toolExecutor.Close()) })
			}
			const chatID int64 = 1729001
			const sentinel = "GRAPH-CONTEXT-SENTINEL"
			const rawText = "Tell me how the project is going today"
			readCalls := 0
			mh.SetUserContextReader(userContextReaderFunc(func(_ context.Context, gotChat int64, username, message string) (memory.UserContextResult, error) {
				readCalls++
				assert.Equal(t, chatID, gotChat)
				assert.Equal(t, "alice", username)
				assert.Equal(t, rawText, message)
				return memory.UserContextResult{XML: fmt.Sprintf("<graph_memory>\n- %s\n</graph_memory>", sentinel), NicknameFacts: 1}, nil
			}))
			carriage := &models.Carriage{ChatID: chatID, MsgType: models.MsgTypePrivate, Msg: &models.Message{
				Role: "user", Username: "alice", Text: rawText, Instructions: "EXISTING-INSTRUCTIONS",
			}}
			_, err = mh.HandleImmediateResponse(t.Context(), chatID, carriage)
			require.NoError(t, err)
			require.Equal(t, 1, readCalls)
			requestMu.Lock()
			firstRequest := bytes.Clone(requests[0])
			requestMu.Unlock()
			var sent struct {
				Messages []struct {
					Role    string `json:"role"`
					Content string `json:"content"`
				} `json:"messages"`
			}
			require.NoError(t, json.Unmarshal(firstRequest, &sent))
			require.NotEmpty(t, sent.Messages)
			current := sent.Messages[len(sent.Messages)-1]
			assert.Equal(t, "user", current.Role)
			assert.Equal(t, 1, strings.Count(current.Content, sentinel))
			assert.Contains(t, current.Content, fmt.Sprintf("%s\n\n<graph_memory>", rawText))
			assert.Contains(t, current.Content, "<username>alice</username>")
			assert.Contains(t, current.Content, "EXISTING-INSTRUCTIONS\nBASELINE-REPLY-PROMPT")
			assert.Equal(t, "EXISTING-INSTRUCTIONS", carriage.Msg.Instructions,
				"request preparation must not mutate the incoming creation instructions")
			assert.Equal(t, rawText, carriage.Msg.Text)

			bucket, err := repo.GetCtxBucket(strconv.FormatInt(chatID, 10))
			require.NoError(t, err)
			stored, err := bucket.GetCurrentContext("")
			require.NoError(t, err)
			require.GreaterOrEqual(t, len(stored), 2)
			assert.Equal(t, "user", stored[0].Role)
			assert.Equal(t, "alice", stored[0].Username)
			assert.Equal(t, rawText, stored[0].Text)
			assert.Equal(t, "EXISTING-INSTRUCTIONS", stored[0].Instructions,
				"only the explicit creation instructions are durable")
			for _, msg := range stored {
				encoded, marshalErr := json.Marshal(msg)
				require.NoError(t, marshalErr)
				assert.NotContains(t, string(encoded), sentinel)
				assert.NotContains(t, string(encoded), "graph_memory")
			}
			if withTools {
				require.Greater(t, len(stored), 2, "the saved tool suffix must also be checked")
			}
			require.NoError(t, repo.DB.View(func(tx *bolt.Tx) error {
				chat := tx.Bucket([]byte(strconv.FormatInt(chatID, 10)))
				return chat.Bucket(chat.Get([]byte("current"))).ForEach(func(_, value []byte) error {
					assert.NotContains(t, string(value), sentinel)
					assert.NotContains(t, string(value), "graph_memory")
					return nil
				})
			}))

			replay, _, err := mh.ctxBuild(t.Context(), chatID, nil)
			require.NoError(t, err)
			encodedReplay, err := json.Marshal(replay)
			require.NoError(t, err)
			assert.NotContains(t, string(encodedReplay), sentinel)
			assert.Contains(t, string(encodedReplay), rawText)
			assert.Equal(t, 1, readCalls, "rebuilding history cannot retrieve graph context")

			archiveDir := t.TempDir()
			mgr := ctxbuild.New(repo, ctxbuild.WithArchiveDir(archiveDir))
			plan, err := mgr.PrepareCompaction(t.Context(), chatID, 100)
			require.NoError(t, err)
			require.NotEmpty(t, plan.Head)
			requestMu.Lock()
			beforeSummary := len(requests)
			requestMu.Unlock()
			require.NoError(t, mh.summarizeAndCommit(t.Context(), mgr, chatID, plan))
			requestMu.Lock()
			summaryRequests := append([][]byte(nil), requests[beforeSummary:]...)
			requestMu.Unlock()
			require.NotEmpty(t, summaryRequests)
			for _, request := range summaryRequests {
				assert.NotContains(t, string(request), sentinel)
				assert.NotContains(t, string(request), "graph_memory")
			}
			archives, err := filepath.Glob(filepath.Join(archiveDir, "context_*", "*.jsonl"))
			require.NoError(t, err)
			require.NotEmpty(t, archives)
			for _, path := range archives {
				contents, readErr := os.ReadFile(path)
				require.NoError(t, readErr)
				assert.NotContains(t, string(contents), sentinel)
				assert.NotContains(t, string(contents), "graph_memory")
			}
			assert.Equal(t, 1, readCalls)
		})
	}
}

func TestUserContextEligibility(t *testing.T) {
	origCfg := config.GetConfig()
	t.Cleanup(func() { config.SetConfig(origCfg) })
	config.SetConfig(&config.Config{GraphMemory: config.GraphMemoryConfig{Enabled: true, UserContext: config.GraphMemoryUserContextConfig{Enabled: true}}})
	for _, tc := range []struct {
		name     string
		msgType  models.MsgType
		scope    *requeststate.ToolScope
		username string
		chatID   int64
		want     bool
	}{
		{name: "private without scope", msgType: models.MsgTypePrivate, username: "alice", chatID: 42, want: true},
		{name: "reply", msgType: models.MsgTypeReply, username: "alice", chatID: 42, want: true},
		{name: "mention", msgType: models.MsgTypeMention, username: "alice", chatID: 42, want: true},
		{name: "explicit main", msgType: models.MsgTypePrivate, scope: new(requeststate.ScopeMain), username: "alice", chatID: 42, want: true},
		{name: "subagent", msgType: models.MsgTypePrivate, scope: new(requeststate.ScopeSubagentLeaf), username: "alice", chatID: 42},
		{name: "cron scope", msgType: models.MsgTypePrivate, scope: new(requeststate.ScopeCron), username: "alice", chatID: 42},
		{name: "summary", msgType: models.MsgTypeSummary, username: "alice", chatID: 42},
		{name: "cron", msgType: models.MsgTypeCron, username: "alice", chatID: 42},
		{name: "missing nickname", msgType: models.MsgTypePrivate, username: " ", chatID: 42},
		{name: "missing chat", msgType: models.MsgTypePrivate, username: "alice"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			ctx := t.Context()
			if tc.scope != nil {
				ctx = requeststate.WithToolScope(ctx, *tc.scope)
			}
			carriage := &models.Carriage{ChatID: tc.chatID, MsgType: tc.msgType, Msg: &models.Message{Role: "user", Username: tc.username, Text: "raw text", Instructions: "summary text"}}
			calls := 0
			mh := &MessageHandler{}
			mh.SetUserContextReader(userContextReaderFunc(func(_ context.Context, chatID int64, username, message string) (memory.UserContextResult, error) {
				calls++
				assert.Equal(t, "raw text", message)
				return memory.UserContextResult{XML: "<graph_memory>fact</graph_memory>", NicknameFacts: 1}, nil
			}))
			original := llms.GenericChatMessage{Role: "user", Name: tc.username, Content: "original"}
			got, err := mh.withUserContext(ctx, tc.chatID, carriage, original)
			require.NoError(t, err)
			assert.Equal(t, tc.want, calls == 1)
			assert.Equal(t, tc.want, strings.Contains(got.GetContent(), "graph_memory"))
			assert.Equal(t, "original", original.Content)
			assert.Equal(t, "summary text", carriage.Msg.Instructions)
		})
	}
}

func TestUserContextGatesAndFailure(t *testing.T) {
	origCfg := config.GetConfig()
	t.Cleanup(func() { config.SetConfig(origCfg) })
	for _, tc := range []struct {
		name                                                     string
		graphEnabled, enrichmentEnabled, readerAvailable, cancel bool
		readErr                                                  error
		wantCalls                                                int
		wantErr                                                  bool
	}{
		{name: "graph disabled", enrichmentEnabled: true, readerAvailable: true},
		{name: "enrichment disabled", graphEnabled: true, readerAvailable: true},
		{name: "reader unavailable", graphEnabled: true, enrichmentEnabled: true},
		{name: "read error", graphEnabled: true, enrichmentEnabled: true, readerAvailable: true, readErr: errors.New("graph unavailable"), wantCalls: 1},
		{name: "deadline", graphEnabled: true, enrichmentEnabled: true, readerAvailable: true, readErr: context.DeadlineExceeded, wantCalls: 1},
		{name: "parent canceled", graphEnabled: true, enrichmentEnabled: true, readerAvailable: true, cancel: true, wantErr: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			config.SetConfig(&config.Config{GraphMemory: config.GraphMemoryConfig{Enabled: tc.graphEnabled, UserContext: config.GraphMemoryUserContextConfig{Enabled: tc.enrichmentEnabled}}})
			calls := 0
			mh := &MessageHandler{}
			if tc.readerAvailable {
				mh.SetUserContextReader(userContextReaderFunc(func(context.Context, int64, string, string) (memory.UserContextResult, error) {
					calls++
					return memory.UserContextResult{}, tc.readErr
				}))
			}
			ctx, cancel := context.WithCancel(t.Context())
			defer cancel()
			if tc.cancel {
				cancel()
			}
			carriage := &models.Carriage{ChatID: 42, MsgType: models.MsgTypePrivate, Msg: &models.Message{Role: "user", Username: "alice", Text: "hello"}}
			original := llms.GenericChatMessage{Role: "user", Name: "alice", Content: "original"}
			got, err := mh.withUserContext(ctx, 42, carriage, original)
			assert.Equal(t, tc.wantErr, err != nil)
			assert.Equal(t, tc.wantCalls, calls)
			assert.Equal(t, original, got)
		})
	}
}

func TestHandleImmediateResponse_UserContextSkippedWhenBuildFails(t *testing.T) {
	origCfg := config.GetConfig()
	t.Cleanup(func() { config.SetConfig(origCfg) })
	config.SetConfig(&config.Config{GraphMemory: config.GraphMemoryConfig{
		Enabled: true, UserContext: config.GraphMemoryUserContextConfig{Enabled: true},
	}})
	repo := NewMockRepository()
	repo.SetErrorOnGet(true)
	mh := &MessageHandler{storage: repo}
	calls := 0
	mh.SetUserContextReader(userContextReaderFunc(func(context.Context, int64, string, string) (memory.UserContextResult, error) {
		calls++
		return memory.UserContextResult{XML: "<graph_memory>unused</graph_memory>", NicknameFacts: 1}, nil
	}))
	carriage := &models.Carriage{ChatID: 42, MsgType: models.MsgTypePrivate, Msg: &models.Message{
		Role: "user", Username: "alice", Text: "hello", Instructions: "original",
	}}
	result, err := mh.HandleImmediateResponse(t.Context(), 42, carriage)
	require.Error(t, err)
	require.Nil(t, result)
	assert.Contains(t, err.Error(), "context build failed")
	assert.Zero(t, calls)
	assert.Equal(t, "original", carriage.Msg.Instructions)
}
