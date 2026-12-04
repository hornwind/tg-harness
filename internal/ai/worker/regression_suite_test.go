package worker

import (
	"context"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/msghandler"
	"github.com/hornwind/tg-harness/internal/ai/notifier"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The real-handler integration tests share one process-wide repository: the
// message handler initializes exactly once per process with the first
// repository it is handed, so every regression test that drives the real
// handler must hand it the same instance. Chat buckets are per chat, so the
// tests stay isolated by using distinct chat IDs.
var regressionRepo *bboltstor.Repository

func TestMain(m *testing.M) {
	dir, err := os.MkdirTemp("", "worker-regression-*")
	if err != nil {
		fmt.Fprintf(os.Stderr, "regression suite setup failed: %v\n", err)
		os.Exit(1)
	}
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(dir, "regression.db"), "contexts")
	if err != nil {
		fmt.Fprintf(os.Stderr, "regression suite repository failed: %v\n", err)
		if err := os.RemoveAll(dir); err != nil {
			fmt.Fprintf(os.Stderr, "regression suite cleanup failed: %v\n", err)
		}
		os.Exit(1)
	}
	regressionRepo = repo
	code := m.Run()
	repo.Close()
	if err := os.RemoveAll(dir); err != nil {
		fmt.Fprintf(os.Stderr, "regression suite cleanup failed: %v\n", err)
		code = 1
	}
	os.Exit(code)
}

// regressionRealHandlerEnv installs everything the real message handler
// needs and returns the handler plus the fake backend's hit counter. The
// process cwd moves to an empty temp root (no ./rules directory: the context
// build loads zero rule files and succeeds), the config singleton carries
// prompt files for the duration of the test, and two fake LLM backends are
// registered: the "default" backend every generation turn resolves through,
// and the summarization-purpose backend the accumulation summary resolves
// through. Every request the backends serve is counted, so a test can prove
// exactly which real calls ran.
func regressionRealHandlerEnv(t *testing.T) (*msghandler.MessageHandler, *atomic.Int64) {
	t.Helper()
	t.Chdir(t.TempDir())

	sysPrompt := filepath.Join(t.TempDir(), "system_prompt.txt")
	require.NoError(t, os.WriteFile(sysPrompt, []byte("You are a helpful assistant."), 0o644))
	origCfg := config.GetConfig()
	config.SetConfig(&config.Config{
		MainSystemPromptFilePath: sysPrompt,
		CharacterName:            "RegBot",
		ReplyAnswerPrompt:        "ANSWER-PROMPT",
		SummarizationPrompt:      "Summarize the conversation concisely.",
		CooldownAnswerPrompt:     "COOLDOWN-PROMPT",
	})
	t.Cleanup(func() { config.SetConfig(origCfg) })

	var hits atomic.Int64
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		hits.Add(1)
		w.Header().Set("Content-Type", "application/json")
		_, _ = fmt.Fprint(w, `{
			"id": "chatcmpl-regression",
			"object": "chat.completion",
			"created": 1700000000,
			"model": "test-model",
			"choices": [
				{
					"index": 0,
					"message": {"role": "assistant", "content": "regression answer"},
					"finish_reason": "stop"
				}
			],
			"usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}
		}`)
	}))
	t.Cleanup(server.Close)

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
	require.NoError(t, registry.RegisterBackend("regression-summary", modelCfg, true, models.ModelPurposeSummarization, fakeLLM))
	t.Cleanup(func() {
		_ = registry.RemoveBackend("default")
		_ = registry.RemoveBackend("regression-summary")
	})

	return msghandler.NewMessageHandler(regressionRepo), &hits
}

// regressionConsumerConfig installs the consumer configuration whose seam
// routes accumulation turns to the real message handler while every other
// entry point stays the test's fake.
func regressionConsumerConfig(t *testing.T, fh *fakeHandler) {
	t.Helper()
	withStartConfig(t, &ConsumerConfig{
		Repository: regressionRepo,
		Handler:    fh,
		RecoverAccumulationAck: func(ctx context.Context, chatID int64) error {
			return msghandler.RecoverAccumulationAck(ctx, regressionRepo, chatID)
		},
	})
}

// shortCheckCadence shortens the accumulation-check cadence for one test and
// restores it afterwards. The swap happens before actors exist and the
// restore after they joined, so no goroutine reads the value concurrently.
func shortCheckCadence(t *testing.T, d time.Duration) {
	t.Helper()
	prev := answerCooldown
	answerCooldown = d
	t.Cleanup(func() { answerCooldown = prev })
}

// regressionQueue creates the chat's queue in the pool singleton (the worker
// is never a producer; tests seed messages through the producer entry) and
// removes it when the test ends so later discovery passes never see it.
func regressionQueue(t *testing.T, chatID int64) *queuepool.ChatQueue {
	t.Helper()
	q := queuepool.GetQueuePool().GetChatQueue(chatID)
	t.Cleanup(func() {
		delete(queuepool.GetQueuePool().ChatQueues, chatID)
	})
	return q
}

// drainOutput polls the chat's output queue until a carriage arrives.
func drainOutput(t *testing.T, q *queuepool.ChatQueue, what string) *models.Carriage {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for {
		c, err := q.Outputs.Get()
		if err == nil {
			return c
		}
		if time.Now().After(deadline) {
			t.Fatalf("no output arrived for %s within the deadline", what)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// assertNoMoreOutput verifies the queue stays empty for a quiet window.
func assertNoMoreOutput(t *testing.T, q *queuepool.ChatQueue, what string) {
	t.Helper()
	time.Sleep(300 * time.Millisecond)
	if _, err := q.Outputs.Get(); err == nil {
		t.Fatalf("unexpected extra output for %s", what)
	}
}

// drainAnswer polls the output queue until a real answer carriage arrives,
// skipping the typing notifier's periodic notification carriages: every real
// handler turn starts a notification goroutine that enqueues them alongside
// the answer.
func drainAnswer(t *testing.T, q *queuepool.ChatQueue, what string) *models.Carriage {
	t.Helper()
	deadline := time.Now().Add(10 * time.Second)
	for {
		c, err := q.Outputs.Get()
		if err == nil && c.MsgType != models.MsgTypeNotifier {
			return c
		}
		if time.Now().After(deadline) {
			t.Fatalf("no answer arrived for %s within the deadline", what)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// countAnswers drains everything currently queued and returns how many
// carriages are real answers (notifier carriages excluded).
func countAnswers(q *queuepool.ChatQueue) int {
	n := 0
	for {
		c, err := q.Outputs.Get()
		if err != nil {
			return n
		}
		if c.MsgType != models.MsgTypeNotifier {
			n++
		}
	}
}

// pollUntil runs check until it returns true or the timeout expires.
func pollUntil(t *testing.T, timeout time.Duration, what string, check func() bool) {
	t.Helper()
	deadline := time.Now().Add(timeout)
	for !check() {
		if time.Now().After(deadline) {
			t.Fatalf("condition not met within timeout: %s", what)
		}
		time.Sleep(20 * time.Millisecond)
	}
}

// spawnCapture records every actor spawn the supervisor's manager performs,
// so a test can observe generations and cancel one actor handle without
// reaching into manager internals from another goroutine.
type spawnCapture struct {
	mu     sync.Mutex
	spawns []capturedSpawn
}

type capturedSpawn struct {
	chatID     int64
	generation uint64
	cancel     context.CancelFunc
}

func (c *spawnCapture) wrap(s *Supervisor) {
	s.manager.spawnActor = func(ctx context.Context, chatID int64, generation uint64) *actorHandle {
		h := s.spawnActor(ctx, chatID, generation)
		c.mu.Lock()
		c.spawns = append(c.spawns, capturedSpawn{chatID: chatID, generation: generation, cancel: h.cancel})
		c.mu.Unlock()
		return h
	}
}

func (c *spawnCapture) countFor(chatID int64) int {
	c.mu.Lock()
	defer c.mu.Unlock()
	n := 0
	for _, s := range c.spawns {
		if s.chatID == chatID {
			n++
		}
	}
	return n
}

func (c *spawnCapture) generationFor(chatID int64, idx int) uint64 {
	c.mu.Lock()
	defer c.mu.Unlock()
	seen := 0
	for _, s := range c.spawns {
		if s.chatID != chatID {
			continue
		}
		if seen == idx {
			return s.generation
		}
		seen++
	}
	return 0
}

func (c *spawnCapture) cancelFor(chatID int64, idx int) bool {
	c.mu.Lock()
	var cancel context.CancelFunc
	seen := 0
	for _, s := range c.spawns {
		if s.chatID != chatID {
			continue
		}
		if seen == idx {
			cancel = s.cancel
			break
		}
		seen++
	}
	c.mu.Unlock()
	if cancel == nil {
		return false
	}
	cancel()
	return true
}

// seedAccumulation stores a threshold-crossing batch: more words than the
// accumulation limit, so the next check dispatches the real handler.
func seedAccumulation(t *testing.T, chatID int64, words int) {
	t.Helper()
	msg := *models.NewMessage(true, 1, "u", "user", strings.TrimSpace(strings.Repeat("word ", words)), "", "")
	bucket, err := regressionRepo.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	require.NoError(t, bucket.StoreMessages("accumulation", []models.Message{msg}))
}

// R1 (saturation end-to-end + the nested-acquisition risk): five chats
// through the real supervisor, its pool of two slots, and real actors. Four
// chats take the fake immediate path; the fifth accumulates a
// threshold-crossing batch whose answer turn runs the REAL message handler:
// summarization and the nested immediate dispatch both execute inside the
// single pool task the actor submitted, without reacquiring the pool. Every
// chat receives exactly one answer; after the idle window no lifecycle
// record and no pool worker remains.
func TestRegression_MoreChatsThanSlots_AllCompleteThenRetire(t *testing.T) {
	real, hits := regressionRealHandlerEnv(t)

	privateChats := []int64{-9960000011, -9960000012, -9960000013, -9960000014}
	const accChat = int64(-9960000015)

	fh := &fakeHandler{
		immediateFunc: func(_ context.Context, chatID int64, c *models.Carriage) (*models.Carriage, error) {
			return &models.Carriage{
				ChatID:    chatID,
				MsgType:   models.MsgTypeIntervalResponse,
				Recipient: c.Recipient,
				Msg:       models.NewMessage(true, 0, "", "assistant", fmt.Sprintf("answer for chat %d", chatID), "", ""),
			}, nil
		},
		accumulationFunc: func(ctx context.Context, chatID int64) (*models.Carriage, error) {
			return real.HandleAccumulationResponse(ctx, chatID)
		},
		cleanupFunc: func(ctx context.Context, chatID int64) error {
			return real.CleanupAccumulation(ctx, chatID)
		},
	}
	regressionConsumerConfig(t, fh)

	shortCheckCadence(t, 120*time.Millisecond)

	// Queues are created and their singleton cleanup registered BEFORE the
	// supervisor starts, so the cleanup order stops discovery before the
	// queues leave the pool map.
	queues := make(map[int64]*queuepool.ChatQueue, 5)
	for _, id := range append(privateChats, accChat) {
		queues[id] = regressionQueue(t, id)
	}

	s := NewSupervisor(t.Context(), SupervisorOptions{
		PoolMaxWorkers:    2,
		PoolQueueSize:     2,
		IdleRetireTimeout: 600 * time.Millisecond,
		SuspendCooldown:   time.Minute,
	})
	require.NoError(t, s.Start(0))
	t.Cleanup(s.Stop)

	for _, id := range privateChats {
		require.NoError(t, queues[id].Inputs.Offer(&models.Carriage{
			ChatID:    id,
			MsgType:   models.MsgTypePrivate,
			Recipient: "rcpt",
			Msg:       models.NewMessage(false, 1, "u", "user", "hello", "", ""),
		}))
	}
	require.NoError(t, queues[accChat].Inputs.Offer(&models.Carriage{
		ChatID:    accChat,
		MsgType:   models.MsgTypeGroup,
		Recipient: "rcpt",
		Msg:       models.NewMessage(false, 1, "u", "user", strings.TrimSpace(strings.Repeat("word ", 900)), "", ""),
	}))

	// Every chat answers exactly once.
	for _, id := range privateChats {
		got := drainOutput(t, queues[id], fmt.Sprintf("private chat %d", id))
		require.NotNil(t, got.Msg)
	}
	accAnswer := drainAnswer(t, queues[accChat], "the accumulation chat")
	require.NotNil(t, accAnswer.Msg)

	// The real accumulation turn ran the real handler end to end: one
	// summarization call plus one nested generation call, nothing more.
	pollUntil(t, 5*time.Second, "real backend hits reach two", func() bool {
		return hits.Load() == 2
	})
	for _, id := range privateChats {
		assertNoMoreOutput(t, queues[id], fmt.Sprintf("private chat %d", id))
	}
	// Stop the typing notifier the real turn started, then verify no second
	// answer arrived: the notifier's periodic carriages are transport noise,
	// not answers.
	notifier.GetNotifier().NotifyStop(accChat)
	time.Sleep(300 * time.Millisecond)
	assert.Zero(t, countAnswers(queues[accChat]), "the accumulation chat answers exactly once")
	assert.EqualValues(t, 2, hits.Load(), "exactly one summarization and one nested generation call")

	// All turns finished; the idle window retires every actor; a stopped
	// supervisor leaves no lifecycle records behind. The wait must exceed
	// the check cadence's growth: every actor's check timer disarms the
	// idle timer on each fire, so retirement happens in the first interval
	// gap wide enough for the full idle window.
	pollUntil(t, 10*time.Second, "pool workers drain", func() bool {
		return s.pool.RunningWorkers() == 0
	})
	time.Sleep(7 * time.Second)
	s.Stop()
	assert.Empty(t, s.manager.records, "every chat retired cleanly and its record was evicted")

	bucket, err := regressionRepo.GetCtxBucket(strconv.FormatInt(accChat, 10))
	require.NoError(t, err)
	remaining, readErr := bucket.GetCurrentContext("accumulation")
	require.NoError(t, readErr)
	assert.Empty(t, remaining, "the durable acknowledgment consumed the accumulated records")
}

// R2 (full-pipeline burst, wave release, clean Stop under saturation): six
// turn-gated chats through the real supervisor and its 2/2 pool. Two turns
// run, two queue, two park at admission; releasing the gates lets every chat
// complete. A second seeded wave then stops the supervisor with two chats
// parked at admission and actors running mid-wait: Stop joins cleanly, and
// no parked or running chat acquires failure history.
func TestRegression_BurstSaturation_ParkProceed_StopJoinsClean(t *testing.T) {
	entered := make(chan int64, 16)
	gates := make(map[int64]chan struct{})
	var mu sync.Mutex
	immediate := func(ctx context.Context, chatID int64, c *models.Carriage) (*models.Carriage, error) {
		entered <- chatID
		mu.Lock()
		gate := gates[chatID]
		mu.Unlock()
		select {
		case <-gate:
			return &models.Carriage{
				ChatID:    chatID,
				MsgType:   models.MsgTypeIntervalResponse,
				Recipient: c.Recipient,
				Msg:       models.NewMessage(true, 0, "", "assistant", "done", "", ""),
			}, nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}

	repo, err := bboltstor.OpenOrCreateRepository(
		filepath.Join(t.TempDir(), "regression_burst.db"), "contexts",
	)
	require.NoError(t, err)
	t.Cleanup(repo.Close)
	withStartConfig(t, &ConsumerConfig{
		Repository:             repo,
		Handler:                &fakeHandler{immediateFunc: immediate},
		RecoverAccumulationAck: func(context.Context, int64) error { return nil },
	})

	// Queues are created and their singleton cleanup registered BEFORE the
	// supervisor starts, so the cleanup order stops discovery before the
	// queues leave the pool map.
	wave1 := []int64{-9960000021, -9960000022, -9960000023, -9960000024, -9960000025, -9960000026}
	wave2 := []int64{-9960000031, -9960000032, -9960000033, -9960000034, -9960000035, -9960000036}
	queues := make(map[int64]*queuepool.ChatQueue, 11)
	for _, id := range append(wave1, wave2...) {
		queues[id] = regressionQueue(t, id)
	}

	s := NewSupervisor(t.Context(), SupervisorOptions{
		PoolMaxWorkers:    2,
		PoolQueueSize:     2,
		IdleRetireTimeout: 10 * time.Minute,
		SuspendCooldown:   time.Minute,
	})
	require.NoError(t, s.Start(0))
	t.Cleanup(s.Stop)

	var epMu sync.Mutex
	var episodes []int64
	// Only this test's chats count: an earlier test's still-armed admission
	// helper can fire its parked episode while this test's swap is active.
	owned := make(map[int64]bool, len(wave1)+len(wave2))
	for _, id := range append(wave1, wave2...) {
		owned[id] = true
	}
	prevLog := logParkedEpisode
	logParkedEpisode = func(chatID int64, _ time.Duration) {
		if !owned[chatID] {
			return
		}
		epMu.Lock()
		episodes = append(episodes, chatID)
		epMu.Unlock()
	}
	t.Cleanup(func() { logParkedEpisode = prevLog })

	enqueue := func(ids ...int64) {
		for _, id := range ids {
			mu.Lock()
			gates[id] = make(chan struct{})
			mu.Unlock()
			require.NoError(t, queues[id].Inputs.Offer(&models.Carriage{
				ChatID:    id,
				MsgType:   models.MsgTypePrivate,
				Recipient: "rcpt",
				Msg:       models.NewMessage(false, 1, "u", "user", "turn", "", ""),
			}))
		}
	}

	awaitEntered := func(n int, what string) map[int64]bool {
		seen := make(map[int64]bool, n)
		deadline := time.After(10 * time.Second)
		for len(seen) < n {
			select {
			case id := <-entered:
				seen[id] = true
			case <-deadline:
				t.Fatalf("only %d of %d turns started: %s", len(seen), n, what)
			}
		}
		return seen
	}
	release := func(ids ...int64) {
		mu.Lock()
		defer mu.Unlock()
		for _, id := range ids {
			close(gates[id])
		}
	}

	// Wave one: six chats, pool 2/2. Two run, two occupy the queue, two
	// park at admission.
	enqueue(wave1...)
	running := awaitEntered(2, "the first two turns hold both slots")
	pollUntil(t, 5*time.Second, "two turns sit in the pool queue", func() bool {
		return s.pool.WaitingTasks() == 2
	})
	time.Sleep(parkedAdmissionLogAfter + 300*time.Millisecond)
	epMu.Lock()
	parked := append([]int64(nil), episodes...)
	epMu.Unlock()
	for _, id := range parked {
		assert.False(t, running[id], "a running chat must not also park")
	}
	// At least the two chats beyond running+queue capacity logged parked
	// admissions. The exact total is scheduling-dependent: a parked
	// submitter can wake on a capacity signal, find the queue full again,
	// and re-enter the blocking admission - benign submitter-side churn.
	assert.GreaterOrEqual(t, len(parked), 2,
		"the chats beyond running+queued capacity must park at admission")

	// Wave release: freeing the running slots admits the queued turns, then
	// the parked ones; every chat completes and answers exactly once. The
	// first two entries were already consumed above, so four more follow.
	release(wave1...)
	awaitEntered(4, "the remaining four turns complete after the release")
	for _, id := range wave1 {
		got := drainOutput(t, queues[id], fmt.Sprintf("chat %d answer", id))
		require.NotNil(t, got.Msg)
	}

	// Stop phase: two chats hold both slots mid-wait, two occupy the queue,
	// two park. Stop must join everything without turning a parked
	// admission or a canceled turn into a failure.
	enqueue(wave2...)
	awaitEntered(2, "the stop-phase running turns hold both slots")
	pollUntil(t, 5*time.Second, "two stop-phase turns sit in the pool queue", func() bool {
		return s.pool.WaitingTasks() == 2
	})
	time.Sleep(parkedAdmissionLogAfter + 300*time.Millisecond)
	epMu.Lock()
	totalEpisodes := len(episodes)
	epMu.Unlock()
	assert.GreaterOrEqual(t, totalEpisodes, 4, "two more chats must be parked at admission when Stop fires")

	stopDone := make(chan struct{})
	go func() {
		s.Stop()
		close(stopDone)
	}()
	select {
	case <-stopDone:
	case <-time.After(10 * time.Second):
		t.Fatal("Stop did not join parked admissions and running actors within the deadline")
	}

	for id, rec := range s.manager.records {
		assert.NotContains(t, []chatState{chatRestartWait, chatSuspended}, rec.state,
			"chat %d must not be in a failure state after Stop", id)
		assert.Empty(t, rec.failures, "chat %d must carry no failure history after Stop", id)
	}
}

// R3 (expiry clock across restart): the expiry decision comes from the
// stored records, not from actor memory. A chat with records older than the
// flush window gets its cleanup injected as a non-destructive failure: the
// first actor decides expiry and the records survive; the actor is canceled
// and the real manager re-admits the chat with a fresh generation and a
// fresh ruler (a fresh lastAnswer by construction); the second actor reaches
// the identical decision on the same durable records. Permitting the cleanup
// then lets the chat clear its accumulation and retire.
func TestRegression_ExpiryClock_SurvivesActorRestart(t *testing.T) {
	const chatID = int64(-9960000041)

	repo, err := bboltstor.OpenOrCreateRepository(
		filepath.Join(t.TempDir(), "regression_expiry.db"), "contexts",
	)
	require.NoError(t, err)
	t.Cleanup(repo.Close)

	bucket, err := repo.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	oldStamp := time.Now().Add(-4 * time.Hour).Format(time.RFC1123Z)
	aged := models.Message{ID: 1, Role: "user", Username: "u", Text: "stale batch", Timestamp: oldStamp}
	require.NoError(t, bucket.StoreMessages("accumulation", []models.Message{aged}))

	snapshotFor := func() []string {
		t.Helper()
		normalizer, ok := bucket.(accumulationNormalizer)
		require.True(t, ok, "the real repository must provide normalized reads")
		keyed, err := normalizer.GetCurrentContextWithNormalizedTimestamps("accumulation", time.Now())
		require.NoError(t, err)
		out := make([]string, 0, len(keyed))
		for _, km := range keyed {
			out = append(out, fmt.Sprintf("%+v|%s", km.Identity, km.Msg.Timestamp))
		}
		return out
	}

	cleanupCalls := make(chan struct{}, 16)
	var failCleanup atomic.Bool
	failCleanup.Store(true)
	fh := &fakeHandler{
		cleanupFunc: func(_ context.Context, _ int64) error {
			select {
			case cleanupCalls <- struct{}{}:
			default:
			}
			if failCleanup.Load() {
				return errors.New("injected non-destructive cleanup failure")
			}
			return bucket.StoreAndSwitchContext("accumulation", []*models.Message{})
		},
	}
	withStartConfig(t, &ConsumerConfig{
		Repository:             repo,
		Handler:                fh,
		RecoverAccumulationAck: func(context.Context, int64) error { return nil },
	})

	shortCheckCadence(t, 100*time.Millisecond)

	// The queue is created and its singleton cleanup registered BEFORE the
	// supervisor starts, so the cleanup order stops discovery before the
	// queue leaves the pool map.
	regressionQueue(t, chatID)

	spawns := &spawnCapture{}
	s := NewSupervisor(t.Context(), SupervisorOptions{
		PoolMaxWorkers:    1,
		PoolQueueSize:     1,
		IdleRetireTimeout: 500 * time.Millisecond,
		SuspendCooldown:   time.Minute,
	})
	spawns.wrap(s)
	require.NoError(t, s.Start(0))
	t.Cleanup(s.Stop)

	// First generation: discovery admits the chat because of its stored
	// records; the expiry check decides "expired" and the injected cleanup
	// failure leaves every record intact.
	pollUntil(t, 8*time.Second, "the first actor spawns", func() bool {
		return spawns.countFor(chatID) >= 1
	})
	select {
	case <-cleanupCalls:
	case <-time.After(8 * time.Second):
		t.Fatal("the first actor never attempted the expiry cleanup")
	}
	snapshotA := snapshotFor()
	require.NotEmpty(t, snapshotA, "the fixture must exist before the restart comparison")

	// Cancel the first actor: the exit is clean, the real manager re-admits
	// the chat on a later discovery tick with a fresh generation.
	require.True(t, spawns.cancelFor(chatID, 0), "the first actor handle must be captured")
	pollUntil(t, 8*time.Second, "the chat is re-admitted with a fresh generation", func() bool {
		return spawns.countFor(chatID) >= 2
	})
	gen1 := spawns.generationFor(chatID, 0)
	gen2 := spawns.generationFor(chatID, 1)
	require.Greater(t, gen2, gen1, "the respawn must carry a fresh manager generation")

	// Drain late attempts from the first actor so the next observed attempt
	// belongs to the second actor alone.
	for drained := true; drained; {
		select {
		case <-cleanupCalls:
		default:
			drained = false
		}
	}
	select {
	case <-cleanupCalls:
	case <-time.After(8 * time.Second):
		t.Fatal("the second actor never re-decided the expiry")
	}
	snapshotB := snapshotFor()
	assert.Equal(t, snapshotA, snapshotB,
		"the second actor must see the identical durable records, never an empty bucket")

	// Permit the cleanup: the records clear, the chat goes fully idle, and
	// it retires through the real lifecycle - no third spawn. The wait
	// exceeds the check cadence's growth for the same reason as in the
	// saturation test: the check timer disarms the idle timer on each fire.
	failCleanup.Store(false)
	pollUntil(t, 8*time.Second, "the accumulation clears after the permitted cleanup", func() bool {
		return len(snapshotFor()) == 0
	})
	time.Sleep(6 * time.Second)
	s.Stop()
	assert.Equal(t, 2, spawns.countFor(chatID),
		"the chat must retire cleanly, not respawn a third time")
	assert.NotContains(t, s.manager.records, dedicatedID(chatID),
		"a retired chat leaves no lifecycle record")
}

// R4 (deferred deep race row): one successful accumulation turn through the
// real message handler, driven by the production timer-case shape: the check
// runs inside a pool task (the same dispatch the actor loop performs), the
// nested immediate dispatch runs inside that single task without reacquiring
// the pool, and the success path resets the policy so the next check is due
// after the initial interval again. Jitter is disabled on the ruler's policy
// so the reset contract is observable as exact fire times.
func TestRegression_AccumulationSuccess_NoPolicyRace_DeepPath(t *testing.T) {
	real, hits := regressionRealHandlerEnv(t)

	const chatID = int64(-9960000051)
	fh := &fakeHandler{
		accumulationFunc: func(ctx context.Context, chatID int64) (*models.Carriage, error) {
			return real.HandleAccumulationResponse(ctx, chatID)
		},
		cleanupFunc: func(ctx context.Context, chatID int64) error {
			return real.CleanupAccumulation(ctx, chatID)
		},
	}
	regressionConsumerConfig(t, fh)

	q := regressionQueue(t, chatID)
	trigger := make(chan struct{}, 1)
	mr, err := NewMessageRuler(chatID, trigger)
	require.NoError(t, err)
	// Test-only policy tuning: a fast cadence with jitter disabled makes
	// the interval sequence deterministic (production keeps the 30s
	// cooldown and the default jitter).
	mr.backoff.InitialInterval = 60 * time.Millisecond
	mr.backoff.MaxInterval = backoffMaxInterval
	mr.backoff.RandomizationFactor = 0
	mr.backoff.Reset()

	s := NewSupervisor(t.Context(), SupervisorOptions{
		PoolMaxWorkers: 1,
		PoolQueueSize:  1,
	})
	t.Cleanup(s.Stop)

	a := &actor{chatID: chatID, mr: mr, queue: mr.queue, pool: s.pool, idleTimeout: time.Minute}
	mr.offer = a.offerWithRetry

	// The loop mirrors the actor's check-timer case: fire, run the check
	// through the one pool boundary, rearm from the policy. The policy is
	// touched only on this goroutine (the check's Reset included), which is
	// the single-owner rule the race detector verifies.
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	fires := make(chan time.Time, 32)
	loopDone := make(chan struct{})
	go func() {
		defer close(loopDone)
		timer := time.NewTimer(mr.backoff.NextBackOff())
		defer timer.Stop()
		for {
			select {
			case <-ctx.Done():
				return
			case <-timer.C:
			}
			select {
			case fires <- time.Now():
			case <-ctx.Done():
				return
			}
			if mr.queue.Inputs.IsEmpty() {
				if err := a.dispatchTurn(ctx, func() error { return mr.checkAccumulation(ctx) }); err != nil {
					if ctx.Err() != nil {
						return
					}
				}
			}
			rearmTimer(timer, mr.backoff)
		}
	}()

	nextFire := func(what string) time.Time {
		select {
		case ts := <-fires:
			return ts
		case <-time.After(5 * time.Second):
			t.Fatalf("timer never fired again: %s", what)
		}
		return time.Time{}
	}

	// Five empty ticks let the intervals grow (60, 90, 135, 202, 303ms):
	// the grown gaps prove the contrast for the post-success assertion.
	_ = nextFire("first tick")
	f2 := nextFire("second tick")
	f3 := nextFire("third tick")
	gapBefore := f3.Sub(f2)
	assert.GreaterOrEqual(t, gapBefore, 80*time.Millisecond,
		"pre-success intervals must already be grown")
	_ = nextFire("fourth tick")
	f5 := nextFire("fifth tick")

	// Seed a threshold-crossing batch: the next tick completes a real
	// accumulation-success turn inside one pool task.
	seedAccumulation(t, chatID, 900)
	fSuccess := nextFire("success tick")
	gapSuccess := fSuccess.Sub(f5)
	assert.GreaterOrEqual(t, gapSuccess, 400*time.Millisecond,
		"the success tick must follow the fully grown interval")
	pollUntil(t, 5*time.Second, "the real summarization and nested generation both run", func() bool {
		return hits.Load() == 2
	})
	answer := drainAnswer(t, q, "the deep-path summary answer")
	require.NotNil(t, answer.Msg)

	// The reset contract: after a successful turn the next check is due
	// after the initial interval again (plus the nested turn's dispatch
	// time), never after the further-grown interval (~680ms here).
	fAfter := nextFire("post-success tick")
	gapAfter := fAfter.Sub(fSuccess)
	assert.LessOrEqual(t, gapAfter, 200*time.Millisecond,
		"the success reset must rearm the check at the initial interval")

	cancel()
	select {
	case <-loopDone:
	case <-time.After(5 * time.Second):
		t.Fatal("the check loop never stopped")
	}

	bucket, err := regressionRepo.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	remaining, readErr := bucket.GetCurrentContext("accumulation")
	require.NoError(t, readErr)
	assert.Empty(t, remaining, "the durable acknowledgment consumed the seeded batch")
}
