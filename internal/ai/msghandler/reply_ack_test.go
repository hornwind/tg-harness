package msghandler

import (
	"context"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendsticker"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The consuming turns (accumulation answer and enhanced reply) must never
// destroy accumulation records before the replacement history is committed.
// The durable intent (identities + stage) is written before any work, the
// stage advances to committed after history persistence, and the
// acknowledgment removes exactly the intent's identities. Acknowledgment
// retries after commit are idempotent and never regenerate.

// ackTestEnv holds one real bboltstor repository plus a configuration with
// a valid system prompt, so a context build succeeds and turns can reach
// summarization and generation.
type ackTestEnv struct {
	t          *testing.T
	repo       *bboltstor.Repository
	dbPath     string
	bucket     *bboltstor.ContextBucket
	chatID     int64
	mh         *MessageHandler
	sumServer  *httptest.Server
	sumCalls   int
	sumRespond func(w http.ResponseWriter)
}

func newAckTestEnv(t *testing.T, chatID int64) *ackTestEnv {
	t.Helper()

	origInterval := ackRetryInterval
	ackRetryInterval = 5 * time.Millisecond
	t.Cleanup(func() { ackRetryInterval = origInterval })

	sysPromptFile := filepath.Join(t.TempDir(), "system_prompt.txt")
	require.NoError(t, os.WriteFile(sysPromptFile, []byte("test system prompt"), 0o644))

	origCfg := config.GetConfig()
	config.SetConfig(&config.Config{
		MainSystemPromptFilePath: sysPromptFile,
		CharacterName:            "TestBot",
		SummarizationPrompt:      "Summarize the conversation",
		ReplyAnswerPrompt:        "ANSWER-PROMPT-MARKER",
	})
	t.Cleanup(func() { config.SetConfig(origCfg) })

	dbPath := filepath.Join(t.TempDir(), "ack.db")
	repo, err := bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)
	env := &ackTestEnv{t: t, repo: repo, dbPath: dbPath, chatID: chatID}
	t.Cleanup(func() {
		if env.repo != nil {
			env.repo.Close()
			env.repo = nil
		}
	})

	bucketAny, err := repo.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	env.bucket = bucketAny.(*bboltstor.ContextBucket)
	env.mh = &MessageHandler{storage: repo}

	env.sumServer = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		env.sumCalls++
		if env.sumRespond != nil {
			env.sumRespond(w)
			return
		}
		writeFakeCompletion(w, "This is a summary.")
	}))
	t.Cleanup(env.sumServer.Close)

	env.registerPurposeBackend("ack-test-summarization", models.ModelPurposeSummarization, env.sumServer.URL)
	return env
}

func writeFakeCompletion(w http.ResponseWriter, content string) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(http.StatusOK)
	_, _ = fmt.Fprintf(w, `{
		"id": "chatcmpl-test",
		"object": "chat.completion",
		"created": 1700000000,
		"model": "test-model",
		"choices": [
			{
				"index": 0,
				"message": {"role": "assistant", "content": %q},
				"finish_reason": "stop"
			}
		],
		"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
	}`, content)
}

func writeFakeError(w http.ResponseWriter) {
	http.Error(w, "upstream unavailable", http.StatusInternalServerError)
}

func (e *ackTestEnv) registerPurposeBackend(name string, purpose models.ModelPurpose, url string) {
	e.t.Helper()
	fakeLLM, err := openai.New(
		openai.WithModel("test-model"),
		openai.WithBaseURL(url),
		openai.WithToken("test-key"),
	)
	require.NoError(e.t, err)
	registry := core.GetBackendRegistry()
	modelCfg := config.ModelConfig{Name: "test-model", Model: "test-model", URL: url, APIKey: "test-key"}
	require.NoError(e.t, registry.RegisterBackend(name, modelCfg, true, purpose, fakeLLM))
	e.t.Cleanup(func() { assert.NoError(e.t, registry.RemoveBackend(name)) })
}

// registerDefaultBackend registers a working default backend and returns a
// control for observing and failing its calls.
func (e *ackTestEnv) registerDefaultBackend() *defaultBackendControl {
	e.t.Helper()
	t := e.t
	ctrl := &defaultBackendControl{}
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		ctrl.mu.Lock()
		fail := ctrl.fail
		ctrl.calls++
		calls := ctrl.calls
		ctrl.mu.Unlock()

		if fail {
			writeFakeError(w)
			return
		}
		if calls > 2 {
			// Every legit path generates at most one answer per turn; a
			// regeneration bug shows up as extra calls before this guard.
			t.Errorf("default backend called %d times, expected at most 2", calls)
		}
		writeFakeCompletion(w, "Here is your answer.")
	}))
	e.t.Cleanup(server.Close)
	// The answer-generation path resolves its backend by the literal name
	// "default", so the fake must sit under that exact name.
	e.registerPurposeBackend("default", models.ModelPurposeDefault, server.URL)
	return ctrl
}

type defaultBackendControl struct {
	mu    sync.Mutex
	calls int
	fail  bool
}

func (c *defaultBackendControl) callCount() int {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.calls
}

func (e *ackTestEnv) seedAccumulation(texts ...string) {
	e.t.Helper()
	msgs := make([]models.Message, 0, len(texts))
	for i, text := range texts {
		msgs = append(msgs, models.Message{
			ID:       i + 1,
			Role:     "user",
			Username: "tester",
			Text:     text,
		})
	}
	require.NoError(e.t, e.bucket.StoreMessages("accumulation", msgs))
}

func (e *ackTestEnv) accumulationTexts() []string {
	e.t.Helper()
	msgs, err := e.bucket.GetCurrentContext("accumulation")
	require.NoError(e.t, err)
	texts := make([]string, 0, len(msgs))
	for _, m := range msgs {
		texts = append(texts, m.Text)
	}
	return texts
}

func (e *ackTestEnv) readIntent() *ackIntent {
	e.t.Helper()
	raw, err := e.bucket.Get(ackIntentKey)
	require.NoError(e.t, err)
	if len(raw) == 0 {
		return nil
	}
	var intent ackIntent
	require.NoError(e.t, json.Unmarshal(raw, &intent))
	return &intent
}

func (e *ackTestEnv) identitiesOf(texts ...string) []bboltstor.RecordIdentity {
	e.t.Helper()
	keyed, err := e.bucket.GetCurrentContextWithKeys("accumulation")
	require.NoError(e.t, err)
	ids := make([]bboltstor.RecordIdentity, 0, len(texts))
	for _, km := range keyed {
		for _, text := range texts {
			if km.Msg.Text == text {
				ids = append(ids, km.Identity)
			}
		}
	}
	require.Len(e.t, ids, len(texts))
	return ids
}

// P4: summarization failure - the error is returned and the records plus a
// generating intent stay in place for the retry.
func TestAccumulationTurn_SummarizationFailure_RecordsAndIntentIntact(t *testing.T) {
	env := newAckTestEnv(t, 600001)
	env.sumRespond = writeFakeError
	env.seedAccumulation("m1", "m2", "m3")

	carriage, err := env.mh.HandleAccumulationResponse(t.Context(), env.chatID)

	require.Error(t, err)
	assert.Nil(t, carriage)
	assert.Equal(t, []string{"m1", "m2", "m3"}, env.accumulationTexts(),
		"records must survive a summarization failure")

	intent := env.readIntent()
	require.NotNil(t, intent, "a generating intent must be durable before summarization")
	assert.Equal(t, ackStageGenerating, intent.Stage)
	assert.Len(t, intent.Identities, 3)
}

// P5: generation/persistence failure - same invariants as P4.
func TestAccumulationTurn_GenerationFailure_RecordsAndIntentIntact(t *testing.T) {
	env := newAckTestEnv(t, 600002)
	ctrl := env.registerDefaultBackend()
	env.seedAccumulation("m1", "m2", "m3")

	ctrl.mu.Lock()
	ctrl.fail = true
	ctrl.mu.Unlock()

	carriage, err := env.mh.HandleAccumulationResponse(t.Context(), env.chatID)

	require.Error(t, err)
	assert.Nil(t, carriage)
	assert.Equal(t, []string{"m1", "m2", "m3"}, env.accumulationTexts(),
		"records must survive a generation failure")

	intent := env.readIntent()
	require.NotNil(t, intent, "a generating intent must be durable before generation")
	assert.Equal(t, ackStageGenerating, intent.Stage)
	assert.Len(t, intent.Identities, 3)
}

// P6: a record arriving after the snapshot survives the acknowledgment, the
// intent is written before the summarization work runs, and a successful
// turn clears the intent.
func TestAccumulationTurn_ConcurrentArrivalSurvivesAck(t *testing.T) {
	env := newAckTestEnv(t, 600003)
	env.registerDefaultBackend()
	env.seedAccumulation("m1", "m2")

	// The summarization endpoint is hit after the snapshot and intent write:
	// from here, inject a concurrent arrival and pin the ordering fact.
	env.sumRespond = func(w http.ResponseWriter) {
		intent := env.readIntent()
		if intent == nil {
			t.Error("intent must be written before the summarization work runs")
		} else if intent.Stage != ackStageGenerating {
			t.Errorf("intent stage at summarization time = %q, want %q", intent.Stage, ackStageGenerating)
		}
		require.NoError(t, env.bucket.StoreMessages("accumulation", []models.Message{
			{ID: 99, Role: "user", Username: "late", Text: "arrived-late"},
		}))
		writeFakeCompletion(w, "This is a summary.")
	}

	carriage, err := env.mh.HandleAccumulationResponse(t.Context(), env.chatID)
	require.NoError(t, err)
	require.NotNil(t, carriage)

	assert.Equal(t, []string{"arrived-late"}, env.accumulationTexts(),
		"acknowledgment removes only the snapshot's records")

	raw, err := env.bucket.Get(ackIntentKey)
	require.NoError(t, err)
	assert.Empty(t, raw, "a successful turn clears the intent")
}

// P7a: a transient removal failure after commit retries idempotently, the
// generation runs exactly once, and new arrivals survive.
func TestAccumulationTurn_AckRemovalFailureRetriesIdempotently(t *testing.T) {
	env := newAckTestEnv(t, 600004)
	env.registerDefaultBackend()
	env.seedAccumulation("m1", "m2")

	flaky := &flakyAckBucket{ContextBucket: env.bucket, failRemovals: 1}
	env.swapStorage(flaky)

	carriage, err := env.mh.HandleAccumulationResponse(t.Context(), env.chatID)
	require.NoError(t, err)
	require.NotNil(t, carriage, "the completed answer is held until the ack succeeds")

	flaky.mu.Lock()
	calls := flaky.removeCalls
	flaky.mu.Unlock()
	assert.GreaterOrEqual(t, calls, 2, "the removal must have been retried")

	raw, err := env.bucket.Get(ackIntentKey)
	require.NoError(t, err)
	assert.Empty(t, raw, "the intent clears after the retry succeeds")
}

// P7b: a clear failing after a successful removal also retries; removal of
// already-missing identities is a no-op, so the retry converges.
func TestAccumulationTurn_AckClearFailureRetriesIdempotently(t *testing.T) {
	env := newAckTestEnv(t, 600005)
	env.registerDefaultBackend()
	env.seedAccumulation("m1", "m2")

	flaky := &flakyAckBucket{ContextBucket: env.bucket, failClears: 1}
	env.swapStorage(flaky)

	carriage, err := env.mh.HandleAccumulationResponse(t.Context(), env.chatID)
	require.NoError(t, err)
	require.NotNil(t, carriage)

	raw, err := env.bucket.Get(ackIntentKey)
	require.NoError(t, err)
	assert.Empty(t, raw, "the clear retry succeeds and empties the intent")
}

// An atomic commit failure never partially applies history or the committed
// stage: the generating intent and records survive, and no history row lands.
func TestAccumulationTurn_AtomicCommitFailure_LeavesRecordsAndGeneratingIntent(t *testing.T) {
	env := newAckTestEnv(t, 600006)
	ctrl := env.registerDefaultBackend()
	env.seedAccumulation("m1")

	flaky := &flakyAckBucket{ContextBucket: env.bucket, failCommits: 1000}
	env.swapStorage(flaky)

	_, err := env.mh.HandleAccumulationResponse(t.Context(), env.chatID)
	require.Error(t, err)
	require.ErrorContains(t, err, "commit accumulation turn")

	assert.Equal(t, 1, ctrl.callCount(), "a failed commit returned the error after one generation")

	history, historyErr := env.bucket.GetCurrentContext("")
	require.NoError(t, historyErr)
	assert.Empty(t, history, "atomic commit failure must not append history")

	assert.Equal(t, []string{"m1"}, env.accumulationTexts())
	intent := env.readIntent()
	require.NotNil(t, intent)
	assert.Equal(t, ackStageGenerating, intent.Stage,
		"a failed atomic commit keeps the intent at generating")
	assert.Equal(t, 0, flaky.removeCount(), "no acknowledgment removal may run before the atomic commit succeeds")
}

// An intent-write failure aborts the turn before any consumption work.
func TestAccumulationTurn_IntentWriteFailure_AbortsBeforeWork(t *testing.T) {
	env := newAckTestEnv(t, 600007)
	env.registerDefaultBackend()
	env.seedAccumulation("m1")

	flaky := &flakyAckBucket{ContextBucket: env.bucket, failWrites: 1000}
	env.swapStorage(flaky)

	_, err := env.mh.HandleAccumulationResponse(t.Context(), env.chatID)
	require.Error(t, err)
	assert.Equal(t, 0, env.sumCalls, "no summarization may run without a durable intent")
	assert.Equal(t, []string{"m1"}, env.accumulationTexts())
}

// A removal that never succeeds exhausts the bounded retries and returns an
// error, with the generation still run exactly once.
func TestAccumulationTurn_RemovalNeverSucceeds_BoundedAndNeverRegenerates(t *testing.T) {
	env := newAckTestEnv(t, 600008)
	ctrl := env.registerDefaultBackend()
	env.seedAccumulation("m1")

	flaky := &flakyAckBucket{ContextBucket: env.bucket, failRemovals: 1000}
	env.swapStorage(flaky)

	_, err := env.mh.HandleAccumulationResponse(t.Context(), env.chatID)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "remove consumed records")

	assert.Equal(t, 1, ctrl.callCount(), "a committed turn is never regenerated")

	assert.Equal(t, []string{"m1"}, env.accumulationTexts(),
		"records stay until the acknowledgment eventually succeeds")
	intent := env.readIntent()
	require.NotNil(t, intent)
	assert.Equal(t, ackStageCommitted, intent.Stage)
}

// P8: recovery after reopen from disk completes a committed intent without
// any generation (no backends are registered at all: an accidental
// regeneration would fail the recovery).
func TestRecoverAccumulationAck_CommittedIntent_CompletesWithoutGeneration(t *testing.T) {
	dbPath := filepath.Join(t.TempDir(), "reopen.db")
	repo, err := bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)

	chatID := int64(600009)
	bucketAny, err := repo.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	bucket := bucketAny.(*bboltstor.ContextBucket)
	require.NoError(t, bucket.StoreMessages("accumulation", []models.Message{
		{ID: 1, Role: "user", Username: "tester", Text: "consumed"},
	}))

	keyed, err := bucket.GetCurrentContextWithKeys("accumulation")
	require.NoError(t, err)
	require.Len(t, keyed, 1)

	intentData, err := json.Marshal(ackIntent{
		Identities: []bboltstor.RecordIdentity{keyed[0].Identity},
		Stage:      ackStageCommitted,
	})
	require.NoError(t, err)
	require.NoError(t, bucket.Set(ackIntentKey, intentData))
	repo.Close()

	// Reopen from disk: the intent and records must both have survived.
	repo2, err := bboltstor.OpenOrCreateRepository(dbPath, "contexts")
	require.NoError(t, err)
	defer repo2.Close()

	require.NoError(t, RecoverAccumulationAck(t.Context(), repo2, chatID))

	bucket2Any, err := repo2.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	bucket2 := bucket2Any.(*bboltstor.ContextBucket)
	remaining, err := bucket2.GetCurrentContext("accumulation")
	require.NoError(t, err)
	assert.Empty(t, remaining, "the committed intent's records are acknowledged")

	raw, err := bucket2.Get(ackIntentKey)
	require.NoError(t, err)
	assert.Empty(t, raw, "the completed intent is cleared")
}

// A generating intent whose records no longer exist clears as a no-op.
func TestRecoverAccumulationAck_GeneratingIntentMissingRecords_ClearedAsNoOp(t *testing.T) {
	env := newAckTestEnv(t, 600010)

	// No backends registered: a no-op recovery must not need any.
	intentData, err := json.Marshal(ackIntent{
		Identities: []bboltstor.RecordIdentity{{Incarnation: "gone", Sequence: 1}},
		Stage:      ackStageGenerating,
	})
	require.NoError(t, err)
	require.NoError(t, bucketSet(env.bucket, intentData))

	require.NoError(t, RecoverAccumulationAck(t.Context(), env.repo, env.chatID))

	raw, err := env.bucket.Get(ackIntentKey)
	require.NoError(t, err)
	assert.Empty(t, raw, "a stale generating intent clears without generation")
	assert.Equal(t, 0, env.sumCalls)
}

// A generating intent whose records still exist is left for the retry.
func TestRecoverAccumulationAck_GeneratingIntentWithRecords_StaysReusable(t *testing.T) {
	env := newAckTestEnv(t, 600011)
	env.seedAccumulation("reusable")
	ids := env.identitiesOf("reusable")

	intentData, err := json.Marshal(ackIntent{Identities: ids, Stage: ackStageGenerating})
	require.NoError(t, err)
	require.NoError(t, bucketSet(env.bucket, intentData))

	require.NoError(t, RecoverAccumulationAck(t.Context(), env.repo, env.chatID))

	assert.Equal(t, []string{"reusable"}, env.accumulationTexts(),
		"reusable records are not acknowledged by recovery")
	intent := env.readIntent()
	require.NotNil(t, intent, "the generating intent stays for the retry")
	assert.Equal(t, ackStageGenerating, intent.Stage)
}

// A corrupt intent fails closed with an actionable error naming the key and
// the chat; nothing is reset silently.
func TestRecoverAccumulationAck_CorruptIntent_FailsClosed(t *testing.T) {
	env := newAckTestEnv(t, 600012)
	env.seedAccumulation("m1")
	require.NoError(t, bucketSet(env.bucket, []byte("not-json")))

	err := RecoverAccumulationAck(t.Context(), env.repo, env.chatID)
	require.Error(t, err)
	assert.Contains(t, err.Error(), ackIntentKey)
	assert.Contains(t, err.Error(), strconv.FormatInt(env.chatID, 10))
}

// An intent with an unknown stage fails closed the same way.
func TestRecoverAccumulationAck_UnknownStage_FailsClosed(t *testing.T) {
	env := newAckTestEnv(t, 600013)
	intentData, err := json.Marshal(ackIntent{
		Identities: []bboltstor.RecordIdentity{{Incarnation: "x", Sequence: 1}},
		Stage:      "halfway",
	})
	require.NoError(t, err)
	require.NoError(t, bucketSet(env.bucket, intentData))

	err = RecoverAccumulationAck(t.Context(), env.repo, env.chatID)
	require.Error(t, err)
	assert.Contains(t, err.Error(), ackIntentKey)
	assert.Contains(t, err.Error(), "halfway")
}

// Reply mode, summarization failure: the error is returned (no fallback
// generation) and the records plus generating intent stay intact.
func TestReplyTurn_SummarizationFailure_ReturnsErrorRecordsIntact(t *testing.T) {
	env := newAckTestEnv(t, 600014)
	env.registerDefaultBackend()
	env.seedAccumulation("m1", "m2", "m3", "m4", "m5")
	env.sumRespond = writeFakeError

	carriage := &models.Carriage{
		MsgType:   models.MsgTypeReply,
		ChatID:    env.chatID,
		Recipient: "rcpt",
		Msg:       &models.Message{Role: "user", Username: "u", Text: "reply text"},
	}

	result, err := env.mh.HandleReplyResponse(t.Context(), env.chatID, carriage)
	require.Error(t, err)
	assert.Nil(t, result)

	assert.Len(t, env.accumulationTexts(), 5, "records must survive")
	intent := env.readIntent()
	require.NotNil(t, intent)
	assert.Equal(t, ackStageGenerating, intent.Stage)
}

// Reply mode, generation failure: records and generating intent stay - the
// old flow cleared the accumulation before this boundary.
func TestReplyTurn_GenerationFailure_RecordsAndIntentIntact(t *testing.T) {
	env := newAckTestEnv(t, 600015)
	ctrl := env.registerDefaultBackend()
	env.seedAccumulation("m1", "m2", "m3", "m4", "m5")

	ctrl.mu.Lock()
	ctrl.fail = true
	ctrl.mu.Unlock()

	carriage := &models.Carriage{
		MsgType:   models.MsgTypeReply,
		ChatID:    env.chatID,
		Recipient: "rcpt",
		Msg:       &models.Message{Role: "user", Username: "u", Text: "reply text"},
	}

	result, err := env.mh.HandleReplyResponse(t.Context(), env.chatID, carriage)
	require.Error(t, err)
	assert.Nil(t, result)

	assert.Len(t, env.accumulationTexts(), 5,
		"records must survive an enhanced-turn generation failure")
	intent := env.readIntent()
	require.NotNil(t, intent)
	assert.Equal(t, ackStageGenerating, intent.Stage)
}

// Reply mode, success: the intent is written before the summarization work,
// the acknowledgment follows the committed enhanced turn, and the records
// are removed only after it.
func TestReplyTurn_SuccessOrder_IntentBeforeWorkThenAck(t *testing.T) {
	env := newAckTestEnv(t, 600016)
	env.registerDefaultBackend()
	env.seedAccumulation("m1", "m2", "m3", "m4", "m5")
	executor, err := tools.NewToolExecutor(env.repo)
	require.NoError(t, err)
	env.mh.toolExecutor = executor
	checkedSender := false
	require.NoError(t, executor.RegisterTool(&nestedSendProbe{check: func(ctx context.Context) {
		checkedSender = true
		_, sender := sendsticker.Consume(ctx)
		require.Nil(t, sender, "summarization tools cannot inherit the interactive sticker sender")
	}}))

	sawStage := make(chan string, 1)
	env.sumRespond = func(w http.ResponseWriter) {
		if env.sumCalls > 1 {
			writeFakeCompletion(w, "This is a summary.")
			return
		}
		intent := env.readIntent()
		if intent != nil {
			sawStage <- intent.Stage
		} else {
			sawStage <- "missing"
		}
		_, _ = w.Write([]byte(`{"choices":[{"message":{"role":"assistant","tool_calls":[{"id":"probe","type":"function","function":{"name":"nested_send_probe","arguments":"{}"}}]}}]}`))
	}

	carriage := &models.Carriage{MsgType: models.MsgTypeReply, ChatID: env.chatID, Recipient: "rcpt", Msg: &models.Message{Role: "user", Username: "u", Text: "reply text"}}
	ctx := sendsticker.Bind(t.Context(), func(context.Context, string) error { t.Fatal("summarization must not send a sticker"); return nil })
	result, err := env.mh.HandleReplyResponse(ctx, env.chatID, carriage)
	require.NoError(t, err)
	require.NotNil(t, result)
	require.True(t, checkedSender)

	assert.Equal(t, ackStageGenerating, <-sawStage,
		"the intent must be durable before the summarization work runs")
	assert.Empty(t, env.accumulationTexts(), "the consumed records are acknowledged")

	raw, err := env.bucket.Get(ackIntentKey)
	require.NoError(t, err)
	assert.Empty(t, raw)
}

func TestReplyTurn_ForwardedContentAtSummaryBoundary(t *testing.T) {
	const forwarded = `<forwarded_message origin="channel" source="SpaceX" date="2026-12-01T12:00:00Z">Launch announcement.</forwarded_message>`
	for _, count := range []int{4, 5} {
		t.Run(strconv.Itoa(count), func(t *testing.T) {
			env := newAckTestEnv(t, 600030)
			texts := []string{forwarded, "m2", "m3", "m4", "m5"}
			env.seedAccumulation(texts[:count]...)
			var calls atomic.Int32
			server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				if calls.Add(1) == 1 {
					var request struct {
						Messages []wireMessage `json:"messages"`
					}
					if assert.NoError(t, json.NewDecoder(r.Body).Decode(&request)) {
						var content string
						for _, msg := range request.Messages {
							content += wireText(msg.Content) + "\n"
						}
						assert.Contains(t, content, forwarded)
						assert.Contains(t, content, "tester")
					}
				}
				writeFakeCompletion(w, "Here is your answer.")
			}))
			t.Cleanup(server.Close)
			env.registerPurposeBackend("default", models.ModelPurposeDefault, server.URL)
			llm, err := openai.New(openai.WithModel("test-model"), openai.WithBaseURL(server.URL), openai.WithToken("test-key"))
			require.NoError(t, err)
			require.NoError(t, core.GetBackendRegistry().RegisterBackend("ack-test-summarization", config.ModelConfig{Name: "test-model", Model: "test-model", URL: server.URL}, true, models.ModelPurposeSummarization, llm))
			carriage := &models.Carriage{MsgType: models.MsgTypeReply, ChatID: env.chatID, Recipient: "rcpt", Msg: &models.Message{Role: "user", Username: "u", Text: "What do you think?"}}
			result, err := env.mh.HandleReplyResponse(t.Context(), env.chatID, carriage)
			require.NoError(t, err)
			require.NotNil(t, result)
			wantCalls := int32(1)
			if count == 5 {
				wantCalls = 2
			}
			assert.Equal(t, wantCalls, calls.Load())
		})
	}
}

// A failed atomic commit in the threshold flow leaves the generating intent,
// records and empty history intact; after a restart the retry commits once.
func TestAccumulationTurn_AtomicCommitFailure_ReopenRetryCommitsOnce(t *testing.T) {
	env := newAckTestEnv(t, 600020)
	ctrl := env.registerDefaultBackend()
	env.seedAccumulation("m1")

	flaky := &flakyAckBucket{ContextBucket: env.bucket, failCommits: 1000}
	env.swapStorage(flaky)

	_, err := env.mh.HandleAccumulationResponse(t.Context(), env.chatID)
	require.Error(t, err)
	require.ErrorContains(t, err, "commit accumulation turn")

	assert.Equal(t, 1, ctrl.callCount())
	assert.Empty(t, env.historyTexts())
	assert.Equal(t, []string{"m1"}, env.accumulationTexts())
	intent := env.readIntent()
	require.NotNil(t, intent)
	assert.Equal(t, ackStageGenerating, intent.Stage)
	assert.Equal(t, 0, flaky.removeCount())

	env.reopen()

	carriage, err := env.mh.HandleAccumulationResponse(t.Context(), env.chatID)
	require.NoError(t, err)
	require.NotNil(t, carriage)
	assert.Equal(t, 2, ctrl.callCount(), "the retry after a failed commit performs one new generation")
	assert.Len(t, env.historyTexts(), 2)
	assert.Empty(t, env.accumulationTexts())
	assert.Nil(t, env.readIntent())
}

// A failed atomic commit in the reply flow behaves the same way across a
// restart: the retry commits the enhanced turn once.
func TestReplyTurn_AtomicCommitFailure_ReopenRetryCommitsOnce(t *testing.T) {
	env := newAckTestEnv(t, 600021)
	ctrl := env.registerDefaultBackend()
	env.seedAccumulation("m1", "m2", "m3", "m4", "m5")
	carriage := &models.Carriage{
		MsgType:   models.MsgTypeReply,
		ChatID:    env.chatID,
		Recipient: "rcpt",
		Msg:       &models.Message{Role: "user", Username: "u", Text: "reply text"},
	}

	flaky := &flakyAckBucket{ContextBucket: env.bucket, failCommits: 1000}
	env.swapStorage(flaky)

	result, err := env.mh.HandleReplyResponse(t.Context(), env.chatID, carriage)
	require.Error(t, err)
	require.ErrorContains(t, err, "commit accumulation turn")
	assert.Nil(t, result)

	assert.Equal(t, 1, ctrl.callCount())
	assert.Empty(t, env.historyTexts())
	assert.Len(t, env.accumulationTexts(), 5)
	intent := env.readIntent()
	require.NotNil(t, intent)
	assert.Equal(t, ackStageGenerating, intent.Stage)
	assert.Equal(t, 0, flaky.removeCount())

	env.reopen()

	result, err = env.mh.HandleReplyResponse(t.Context(), env.chatID, carriage)
	require.NoError(t, err)
	require.NotNil(t, result)
	assert.Equal(t, 2, ctrl.callCount(), "the retry after a failed commit performs one new generation")
	assert.Len(t, env.historyTexts(), 2)
	assert.Empty(t, env.accumulationTexts())
	assert.Nil(t, env.readIntent())
}

// A committed threshold-flow intent whose acknowledgment failed is completed
// after reopen without regenerating or appending history.
func TestAccumulationTurn_CommittedIntentAckFailure_ReopenRecoversWithoutRegeneration(t *testing.T) {
	env := newAckTestEnv(t, 600022)
	ctrl := env.registerDefaultBackend()
	env.seedAccumulation("m1")

	flaky := &flakyAckBucket{ContextBucket: env.bucket, failRemovals: 1000}
	env.swapStorage(flaky)

	_, err := env.mh.HandleAccumulationResponse(t.Context(), env.chatID)
	require.Error(t, err)
	require.ErrorContains(t, err, "remove consumed records")
	assert.Equal(t, 1, ctrl.callCount())
	intent := env.readIntent()
	require.NotNil(t, intent)
	assert.Equal(t, ackStageCommitted, intent.Stage)
	before := env.historyTexts()
	require.Len(t, before, 2)

	env.reopen()
	require.NoError(t, RecoverAccumulationAck(t.Context(), env.repo, env.chatID))

	assert.Equal(t, 1, ctrl.callCount(), "recovery of a committed intent never regenerates")
	assert.Equal(t, before, env.historyTexts(), "recovery never appends history")
	assert.Empty(t, env.accumulationTexts())
	assert.Nil(t, env.readIntent())

	carriage, err := env.mh.HandleAccumulationResponse(t.Context(), env.chatID)
	require.NoError(t, err)
	assert.Nil(t, carriage)
	assert.Equal(t, 1, ctrl.callCount(), "an emptied accumulation requires no generation")
}

// The reply flow's committed intent is recovered after reopen without
// regenerating, and its already committed history stays intact.
func TestReplyTurn_CommittedIntentAckFailure_ReopenRecoversWithoutRegeneration(t *testing.T) {
	env := newAckTestEnv(t, 600023)
	ctrl := env.registerDefaultBackend()
	env.seedAccumulation("m1", "m2", "m3", "m4", "m5")
	carriage := &models.Carriage{
		MsgType:   models.MsgTypeReply,
		ChatID:    env.chatID,
		Recipient: "rcpt",
		Msg:       &models.Message{Role: "user", Username: "u", Text: "reply text"},
	}

	flaky := &flakyAckBucket{ContextBucket: env.bucket, failRemovals: 1000}
	env.swapStorage(flaky)

	result, err := env.mh.HandleReplyResponse(t.Context(), env.chatID, carriage)
	require.Error(t, err)
	require.ErrorContains(t, err, "remove consumed records")
	assert.Nil(t, result)
	assert.Equal(t, 1, ctrl.callCount())
	intent := env.readIntent()
	require.NotNil(t, intent)
	assert.Equal(t, ackStageCommitted, intent.Stage)
	before := env.historyTexts()
	require.NotEmpty(t, before)

	env.reopen()
	require.NoError(t, RecoverAccumulationAck(t.Context(), env.repo, env.chatID))

	assert.Equal(t, 1, ctrl.callCount(), "recovery of a committed reply intent never regenerates")
	assert.Equal(t, before, env.historyTexts(), "recovery never appends history")
	assert.Empty(t, env.accumulationTexts())
	assert.Nil(t, env.readIntent())
}

// A bucket without the atomic turn-commit capability fails before any
// consuming work, with no fallback generation and no intent written.
func TestAccumulationTurn_MissingCapability_FailsBeforeConsumption(t *testing.T) {
	env := newAckTestEnv(t, 600025)
	ctrl := env.registerDefaultBackend()
	env.seedAccumulation("m1")

	env.mh.storage = &ackRepoWrapper{Repository: env.repo, bucket: &legacyAckBucket{ContextBucket: env.bucket}}

	_, err := env.mh.HandleAccumulationResponse(t.Context(), env.chatID)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "atomic accumulation turn commit")

	carriage := &models.Carriage{
		MsgType:   models.MsgTypeReply,
		ChatID:    env.chatID,
		Recipient: "rcpt",
		Msg:       &models.Message{Role: "user", Username: "u", Text: "reply text"},
	}
	result, err := env.mh.HandleReplyResponse(t.Context(), env.chatID, carriage)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "atomic accumulation turn commit")
	assert.Nil(t, result)

	assert.Equal(t, 0, ctrl.callCount(), "missing capability must not generate or consume")
	assert.Equal(t, []string{"m1"}, env.accumulationTexts())
	assert.Nil(t, env.readIntent())
}

// legacyAckBucket exposes only the base ContextBucket interface, hiding the
// atomic commit and identity-bearing methods.
type legacyAckBucket struct {
	models.ContextBucket
}

// New accumulation arrivals during a reply turn survive its atomic commit and
// later acknowledgment.
func TestReplyTurn_ConcurrentArrivalSurvivesAck(t *testing.T) {
	env := newAckTestEnv(t, 600024)
	env.registerDefaultBackend()
	env.seedAccumulation("m1", "m2", "m3", "m4", "m5")

	env.sumRespond = func(w http.ResponseWriter) {
		intent := env.readIntent()
		if intent == nil {
			t.Error("intent must be written before summarization")
		} else if intent.Stage != ackStageGenerating {
			t.Errorf("intent stage at summarization time = %q, want %q", intent.Stage, ackStageGenerating)
		}
		require.NoError(t, env.bucket.StoreMessages("accumulation", []models.Message{
			{ID: 99, Role: "user", Username: "late", Text: "arrived-late"},
		}))
		writeFakeCompletion(w, "This is a summary.")
	}

	carriage := &models.Carriage{
		MsgType:   models.MsgTypeReply,
		ChatID:    env.chatID,
		Recipient: "rcpt",
		Msg:       &models.Message{Role: "user", Username: "u", Text: "reply text"},
	}
	result, err := env.mh.HandleReplyResponse(t.Context(), env.chatID, carriage)
	require.NoError(t, err)
	require.NotNil(t, result)

	assert.Equal(t, []string{"arrived-late"}, env.accumulationTexts(),
		"acknowledgment removes only the reply snapshot's records")
	assert.Nil(t, env.readIntent())
	assert.Contains(t, env.historyTexts(), "Here is your answer.")
}

// bucketSet writes the intent bytes directly.
func bucketSet(bucket *bboltstor.ContextBucket, data []byte) error {
	return bucket.Set(ackIntentKey, data)
}

// swapStorage routes the handler through a wrapping repository whose bucket
// is the flaky adapter, so every handler-internal GetCtxBucket call sees it.
func (e *ackTestEnv) swapStorage(flaky *flakyAckBucket) {
	e.t.Helper()
	e.mh.storage = &ackRepoWrapper{Repository: e.repo, bucket: flaky}
}

// reopen simulates a process restart on the same database file: the old
// repository is closed, a fresh one opens the durable state, and the handler
// is rebuilt on top of it.
func (e *ackTestEnv) reopen() {
	e.t.Helper()
	old := e.repo
	e.repo = nil
	old.Close()
	repo, err := bboltstor.OpenOrCreateRepository(e.dbPath, "contexts")
	require.NoError(e.t, err)
	e.repo = repo
	bucketAny, err := repo.GetCtxBucket(strconv.FormatInt(e.chatID, 10))
	require.NoError(e.t, err)
	e.bucket = bucketAny.(*bboltstor.ContextBucket)
	e.mh = &MessageHandler{storage: repo}
}

func (e *ackTestEnv) historyTexts() []string {
	e.t.Helper()
	msgs, err := e.bucket.GetCurrentContext("")
	require.NoError(e.t, err)
	texts := make([]string, 0, len(msgs))
	for _, m := range msgs {
		texts = append(texts, m.Text)
	}
	return texts
}

type ackRepoWrapper struct {
	models.Repository
	bucket models.ContextBucket
}

func (w *ackRepoWrapper) GetCtxBucket(string) (models.ContextBucket, error) {
	return w.bucket, nil
}

// flakyAckBucket wraps the real bucket and injects transient failures into
// the acknowledgment protocol's own writes only: intent writes (generating
// stage), stage advances (committed stage), clears (empty value), and
// removals. Every other operation delegates unchanged.
type flakyAckBucket struct {
	*bboltstor.ContextBucket

	mu           sync.Mutex
	failWrites   int // fail the first N generating-stage intent writes
	failStages   int // fail the first N committed-stage writes
	failClears   int // fail the first N clears
	failRemovals int // fail the first N removals
	failCommits  int // fail the first N atomic turn commits

	removeCalls int
	commitCalls int
}

func (f *flakyAckBucket) CommitAccumulationTurn(messages []models.Message, key string, expected, committed []byte) error {
	f.mu.Lock()
	f.commitCalls++
	fail := f.commitCalls <= f.failCommits
	f.mu.Unlock()
	if fail {
		return fmt.Errorf("injected atomic commit failure")
	}
	return f.ContextBucket.CommitAccumulationTurn(messages, key, expected, committed)
}

func (f *flakyAckBucket) removeCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.removeCalls
}

func (f *flakyAckBucket) RemoveRecordsByIdentities(prefix string, ids []bboltstor.RecordIdentity) error {
	f.mu.Lock()
	f.removeCalls++
	fail := f.removeCalls <= f.failRemovals
	f.mu.Unlock()
	if fail {
		return fmt.Errorf("injected transient removal failure")
	}
	return f.ContextBucket.RemoveRecordsByIdentities(prefix, ids)
}

func (f *flakyAckBucket) Set(key string, value []byte) error {
	if key != ackIntentKey {
		return f.ContextBucket.Set(key, value)
	}
	f.mu.Lock()
	defer f.mu.Unlock()
	switch {
	case len(value) == 0:
		f.failClears--
		if f.failClears >= 0 {
			return fmt.Errorf("injected transient clear failure")
		}
	default:
		var intent ackIntent
		if err := json.Unmarshal(value, &intent); err != nil {
			return err
		}
		if intent.Stage == ackStageCommitted {
			f.failStages--
			if f.failStages >= 0 {
				return fmt.Errorf("injected transient stage failure")
			}
		} else {
			f.failWrites--
			if f.failWrites >= 0 {
				return fmt.Errorf("injected transient intent-write failure")
			}
		}
	}
	return f.ContextBucket.Set(key, value)
}

// Compile-time checks for the structural capability: the real bucket and
// the flaky adapter both satisfy it without any concrete-type coupling.
var (
	_ accumulationAckStorage = (*bboltstor.ContextBucket)(nil)
	_ accumulationAckStorage = (*flakyAckBucket)(nil)
)
