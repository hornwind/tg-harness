package dreaming_test

import (
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/ctxwiring"
	"github.com/hornwind/tg-harness/internal/ai/dreaming"
	"github.com/hornwind/tg-harness/internal/ai/msghandler"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/contextcompaction"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// newCaptureRepo opens a real bbolt repository in a temp directory,
// matching the established msghandler compaction-test pattern.
func newCaptureRepo(t *testing.T) models.Repository {
	t.Helper()
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "test.db"), "contexts")
	require.NoError(t, err)
	t.Cleanup(repo.Close)
	return repo
}

// seedCaptureHistory stores two messages so PrepareCompaction yields a
// non-empty head.
func seedCaptureHistory(t *testing.T, repo models.Repository, chatID int64) {
	t.Helper()
	bkt, err := repo.GetCtxBucket(strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	require.NoError(t, bkt.StoreMessages("", []models.Message{
		{Role: "user", Username: "alice", Text: "first message"},
		{Role: "assistant", Username: "bot", Text: "second message"},
	}))
}

// setDreamingTestConfig installs a minimal global config whose dreaming
// section carries one job per listed chat (or none when empty), restoring
// the previous config on cleanup.
func setDreamingTestConfig(t *testing.T, chatIDs ...int64) {
	t.Helper()
	prev := config.GetConfig()
	t.Cleanup(func() { config.SetConfig(prev) })
	jobs := make([]config.DreamingJobConfig, 0, len(chatIDs))
	for _, id := range chatIDs {
		jobs = append(jobs, config.DreamingJobConfig{
			ChatID:   strconv.FormatInt(id, 10),
			Schedule: "TZ=UTC 0 3 * * *",
		})
	}
	config.SetConfig(&config.Config{
		CharacterName: "TestBot",
		AgentsDir:     t.TempDir(),
		Dreaming:      config.DreamingConfig{Jobs: jobs},
	})
}

// captureManager builds an under-optioned ctxbuild manager carrying the
// capture callback, mirroring the option shape of msghandler's
// newCtxManager.
func captureManager(repo models.Repository, capture ctxbuild.CaptureFunc, archiveDir string, extra ...ctxbuild.Option) ctxbuild.Manager {
	opts := append([]ctxbuild.Option{
		ctxbuild.WithCharacterName("TestBot"),
		ctxbuild.WithArchiveDir(archiveDir),
		ctxbuild.WithCompactionCapture(capture),
	}, extra...)
	return ctxbuild.New(repo, opts...)
}

// assertCapturedCompaction asserts the chat holds exactly one final
// compaction file whose content is the committed summary.
func assertCapturedCompaction(t *testing.T, buf *dreaming.Buffer, chatID int64, wantSummary string) {
	t.Helper()
	files, err := buf.ListFinal(chatID)
	require.NoError(t, err)
	require.Len(t, files, 1, "chat %d: expected exactly one captured compaction file", chatID)
	assert.Equal(t, dreaming.KindCompaction, files[0].Kind)
	results := buf.Classify(chatID, []string{files[0].Name})
	require.Len(t, results, 1)
	require.True(t, results[0].Valid, "captured file must classify valid, got reason %q", results[0].Reason)
	assert.Equal(t, wantSummary, results[0].Content)
}

func TestCaptureWriteWithoutSwitchNeverCaptures(t *testing.T) {
	setDreamingTestConfig(t, 314)
	repo := newCaptureRepo(t)

	var captured []string
	mgr := captureManager(repo, func(chatID int64, summary string) error {
		captured = append(captured, summary)
		return nil
	}, t.TempDir())

	// A direct compacted_context write plus stored history: neither is a
	// CommitCompaction, so the capture callback must never fire.
	bkt, err := repo.GetCtxBucket(strconv.FormatInt(314, 10))
	require.NoError(t, err)
	require.NoError(t, bkt.Set(ctxbuild.KeyCompactedContext, []byte("stale summary")))
	require.NoError(t, bkt.StoreMessages("", []models.Message{{Role: "user", Text: "hi"}}))

	plan, err := mgr.PrepareCompaction(t.Context(), 314, 75)
	require.NoError(t, err)
	require.NotEmpty(t, plan.Head)

	assert.Empty(t, captured, "writes and plans outside CommitCompaction must not capture")
}

func TestCaptureEmptySummaryNoFile(t *testing.T) {
	setDreamingTestConfig(t, 271)
	repo := newCaptureRepo(t)
	seedCaptureHistory(t, repo, 271)

	buf := dreaming.NewBuffer(t.TempDir())
	mgr := captureManager(repo, buf.CaptureFunc(), t.TempDir())

	plan, err := mgr.PrepareCompaction(t.Context(), 271, 75)
	require.NoError(t, err)
	require.NoError(t, mgr.CommitCompaction(t.Context(), 271, "", plan))

	files, err := buf.ListFinal(271)
	require.NoError(t, err)
	assert.Empty(t, files, "an empty summary must produce no capture")
}

func TestCaptureBetweenMerkleAndArchive(t *testing.T) {
	setDreamingTestConfig(t, 618)
	repo := newCaptureRepo(t)
	seedCaptureHistory(t, repo, 618)
	archiveDir := t.TempDir()

	var merkleSeen, archiveSeenAtCapture bool
	capture := func(chatID int64, summary string) error {
		bkt, err := repo.GetCtxBucket(strconv.FormatInt(chatID, 10))
		require.NoError(t, err)
		_, err = bkt.Get(ctxbuild.KeyMerkleTree)
		merkleSeen = (err == nil)
		entries, err := os.ReadDir(filepath.Join(archiveDir, fmt.Sprintf("context_%d", chatID)))
		archiveSeenAtCapture = (err == nil && len(entries) > 0)
		return nil
	}
	mgr := captureManager(repo, capture, archiveDir)

	plan, err := mgr.PrepareCompaction(t.Context(), 618, 75)
	require.NoError(t, err)
	plan.MerkleEnvelope = []byte(`{"version":1}`)
	require.NoError(t, mgr.CommitCompaction(t.Context(), 618, "summary content", plan))

	assert.True(t, merkleSeen, "capture must run after the merkle envelope write")
	assert.False(t, archiveSeenAtCapture, "capture must run before the archive step")

	entries, err := os.ReadDir(filepath.Join(archiveDir, fmt.Sprintf("context_%d", 618)))
	require.NoError(t, err)
	assert.NotEmpty(t, entries, "the archive step still ran after capture")
}

func TestCaptureFailureNeverFailsCompaction(t *testing.T) {
	setDreamingTestConfig(t, 828)
	repo := newCaptureRepo(t)
	seedCaptureHistory(t, repo, 828)

	// A real buffer rooted under a regular file: publication must fail
	// inside MkdirAll, exercising the non-fatal error path.
	blocker := filepath.Join(t.TempDir(), "blocker")
	require.NoError(t, os.WriteFile(blocker, []byte("x"), 0o644))
	buf := dreaming.NewBuffer(filepath.Join(blocker, "nested"))

	obsCore, obs := observer.New(zapcore.DebugLevel)
	mgr := captureManager(repo, buf.CaptureFunc(), t.TempDir(),
		ctxbuild.WithLogger(&logging.Logger{SugaredLogger: zap.New(obsCore).Sugar()}),
	)

	plan, err := mgr.PrepareCompaction(t.Context(), 828, 75)
	require.NoError(t, err)
	require.NoError(t, mgr.CommitCompaction(t.Context(), 828, "summary text", plan),
		"a capture failure must never fail the compaction commit")

	found := false
	for _, entry := range obs.FilterLevelExact(zapcore.WarnLevel).All() {
		if strings.Contains(entry.Message, "coverage loss") {
			found = true
		}
	}
	assert.True(t, found, "a capture failure must be warned about as a coverage loss")
}

func TestCaptureArchiveFailureDoesNotBlock(t *testing.T) {
	setDreamingTestConfig(t, 999)
	repo := newCaptureRepo(t)
	seedCaptureHistory(t, repo, 999)

	buf := dreaming.NewBuffer(t.TempDir())

	// The archive base path is a regular file, so the archive step fails
	// to create its directory and aborts (non-fatal by design).
	archiveBlocker := filepath.Join(t.TempDir(), "archive")
	require.NoError(t, os.WriteFile(archiveBlocker, []byte("x"), 0o644))
	mgr := captureManager(repo, buf.CaptureFunc(), archiveBlocker)

	plan, err := mgr.PrepareCompaction(t.Context(), 999, 75)
	require.NoError(t, err)
	require.NoError(t, mgr.CommitCompaction(t.Context(), 999, "captured despite archive failure", plan))

	assertCapturedCompaction(t, buf, 999, "captured despite archive failure")
}

func TestCaptureEnablementGateNoBackfill(t *testing.T) {
	repo := newCaptureRepo(t)
	chat := int64(515)
	seedCaptureHistory(t, repo, chat)

	buf := dreaming.NewBuffer(t.TempDir())
	capture := buf.CaptureFunc()

	// No dreaming job for the chat: nothing may be captured.
	setDreamingTestConfig(t)
	mgr := captureManager(repo, capture, t.TempDir())
	plan, err := mgr.PrepareCompaction(t.Context(), chat, 75)
	require.NoError(t, err)
	require.NoError(t, mgr.CommitCompaction(t.Context(), chat, "first summary", plan))
	files, err := buf.ListFinal(chat)
	require.NoError(t, err)
	assert.Empty(t, files, "a chat without a dreaming job must not capture")

	// Enablement is evaluated at capture time: the chat now has a job, so
	// the NEXT compaction captures - and only that one, with no backfill
	// of the earlier disabled-commit summary.
	setDreamingTestConfig(t, chat)
	plan, err = mgr.PrepareCompaction(t.Context(), chat, 75)
	require.NoError(t, err)
	require.NoError(t, mgr.CommitCompaction(t.Context(), chat, "second summary", plan))
	assertCapturedCompaction(t, buf, chat, "second summary")
}

func TestCaptureSetterSeamReachesAllFourPaths(t *testing.T) {
	// The real constructors hardcode "./archive" as the archive base, so the
	// test must not run from the package directory or the archive writes
	// pollute the source tree. Chdir into a temp dir for the whole test
	// (this test and its subtests stay non-parallel).
	t.Chdir(t.TempDir())

	// Shared fake summarization backend (OpenAI-shaped httptest server),
	// the established no-real-LLM pattern for compaction paths.
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusOK)
		_, _ = fmt.Fprint(w, `{
			"id": "chatcmpl-test",
			"object": "chat.completion",
			"created": 1700000000,
			"model": "test-model",
			"choices": [
				{
					"index": 0,
					"message": {"role": "assistant", "content": "This is a summary."},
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
	backendName := "test-dreaming-capture-backend"
	modelCfg := config.ModelConfig{
		Name:   "test-model",
		Model:  "test-model",
		Url:    server.URL,
		ApiKey: "test-key",
	}
	require.NoError(t, registry.RegisterBackend(backendName, modelCfg, true, models.ModelPurposeSummarization, fakeLLM))
	t.Cleanup(func() { assert.NoError(t, registry.RemoveBackend(backendName)) })

	setDreamingTestConfig(t, 111, 222, 333, 444)
	repo := newCaptureRepo(t)
	buf := dreaming.NewBuffer(t.TempDir())
	capture := buf.CaptureFunc()

	// Both setter seams carry ONE closure: the MessageHandler setter feeds
	// newCtxManager-built compaction managers, the package-level ctxwiring
	// setter feeds the manager the static-context path commits on.
	msghandler.NewMessageHandler(repo).SetDreamingCaptureFunc(capture)
	t.Cleanup(func() { msghandler.GetMessageHandler().SetDreamingCaptureFunc(nil) })
	ctxwiring.SetCaptureFunc(capture)
	t.Cleanup(func() { ctxwiring.SetCaptureFunc(nil) })

	seedCaptureHistory(t, repo, 111)
	seedCaptureHistory(t, repo, 222)
	seedCaptureHistory(t, repo, 333)
	seedCaptureHistory(t, repo, 444)

	t.Run("tool path", func(t *testing.T) {
		mh := msghandler.GetMessageHandler()
		tool := contextcompaction.NewContextCompactionTool(mh)
		ctx := requeststate.SetRequestIDInContext(t.Context(), requeststate.GenerateRequestID(111))
		_, err := tool.Call(ctx, "{}")
		require.NoError(t, err)
		assertCapturedCompaction(t, buf, 111, "This is a summary.")
	})

	t.Run("on-demand compact path", func(t *testing.T) {
		compacted, err := msghandler.GetMessageHandler().ForceCompaction(t.Context(), 222)
		require.NoError(t, err)
		assert.True(t, compacted)
		assertCapturedCompaction(t, buf, 222, "This is a summary.")
	})

	t.Run("on-demand full-compaction path", func(t *testing.T) {
		compacted, err := msghandler.GetMessageHandler().ForceFullCompaction(t.Context(), 333)
		require.NoError(t, err)
		assert.True(t, compacted)
		assertCapturedCompaction(t, buf, 333, "This is a summary.")
	})

	t.Run("static-context path", func(t *testing.T) {
		// The static-context path commits on a manager built by
		// ctxwiring.NewManager; drive its exact commit (summarize then
		// CommitCompaction) with the plan the same manager prepares.
		mgr := ctxwiring.NewManager(repo, true, requeststate.ScopeMain)
		plan, err := mgr.PrepareCompaction(t.Context(), 444, 75)
		require.NoError(t, err)
		require.NoError(t, mgr.CommitCompaction(t.Context(), 444, "static summary", plan))
		assertCapturedCompaction(t, buf, 444, "static summary")
	})
}
