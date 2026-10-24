package ctxbuild

import (
	"context"
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"go.uber.org/zap/zaptest/observer"
)

// =============================================================================
// Archive, Accumulation, and Wiki Index tests.
// Covers CleanupAccumulation, AppendWikiIndexToContext,
// and the internal archiveContextMessages helper.
// =============================================================================

// --- Cycles 1-4, Regression Lock 4: archiveContextMessages ---

func TestArchiveContextMessages_EmptyMessages_NoOp(t *testing.T) {
	// Cycle 1: empty messages slice must create no files.
	dir := t.TempDir()
	mgr, _ := newManagerWithArchiveDir(dir)

	mgr.archiveContextMessages(123, nil)

	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("ReadDir failed: %v", err)
	}
	if len(entries) != 0 {
		t.Fatalf("expected no files in ArchiveDir for empty messages, got %d", len(entries))
	}
}

func TestArchiveContextMessages_WritesJSONL(t *testing.T) {
	// Cycle 2: archiving N messages creates a JSONL file with N lines at the
	// expected path format: context_<chatID>/<timestamp>_<chatID>.jsonl
	dir := t.TempDir()
	mgr, _ := newManagerWithArchiveDir(dir)

	msgs := []*models.Message{
		{Role: "user", Text: "hello"},
		{Role: "assistant", Text: "world"},
		{Role: "system", Text: "ctx"},
	}
	mgr.archiveContextMessages(456, msgs)

	chatDir := filepath.Join(dir, "context_456")
	entries, err := os.ReadDir(chatDir)
	if err != nil {
		t.Fatalf("expected directory %s to exist: %v", chatDir, err)
	}
	if len(entries) != 1 {
		t.Fatalf("expected exactly 1 file in %s, got %d", chatDir, len(entries))
	}

	name := entries[0].Name()
	if !strings.HasSuffix(name, "_456.jsonl") {
		t.Fatalf("expected filename ending in _456.jsonl, got %q", name)
	}

	data, err := os.ReadFile(filepath.Join(chatDir, name))
	if err != nil {
		t.Fatalf("ReadFile failed: %v", err)
	}
	lines := strings.Split(strings.TrimRight(string(data), "\n"), "\n")
	if len(lines) != len(msgs) {
		t.Fatalf("expected %d JSON lines, got %d", len(msgs), len(lines))
	}

	for i, line := range lines {
		var msg models.Message
		if err := json.Unmarshal([]byte(line), &msg); err != nil {
			t.Fatalf("line %d is not valid JSON: %v", i, err)
		}
		if msg.Text != msgs[i].Text {
			t.Fatalf("line %d: expected Text %q, got %q", i, msgs[i].Text, msg.Text)
		}
	}
}

func TestArchiveContextMessages_DirCreationFails_LogsWarn(t *testing.T) {
	// Cycle 3: invalid ArchiveDir (a file path prefix) must log Warn, not panic.
	tmp := t.TempDir()
	filePath := filepath.Join(tmp, "iamfile")
	if err := os.WriteFile(filePath, []byte("x"), 0644); err != nil {
		t.Fatalf("setup WriteFile failed: %v", err)
	}
	// ArchiveDir is the file itself; MkdirAll(".../iamfile/context_1") fails.
	mgr, obs := newManagerWithArchiveDir(filePath)
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("archiveContextMessages panicked: %v", r)
		}
	}()

	mgr.archiveContextMessages(1, []*models.Message{{Role: "user", Text: "x"}})

	if !hasLogMessage(obs.All(), "failed to create context archive directory") {
		t.Fatalf("expected Warn about directory creation failure")
	}
}

func TestArchiveContextMessages_ArchiveWriteFailure_LogsWarn(t *testing.T) {
	// Regression Lock 4: encode/sync errors are non-fatal (Warn logged, no panic).
	// We create a read-only directory so OpenFile fails.
	tmp := t.TempDir()
	chatDir := filepath.Join(tmp, "context_1")
	if err := os.MkdirAll(chatDir, 0755); err != nil {
		t.Fatalf("MkdirAll failed: %v", err)
	}
	// Make the chat directory read-only so file creation fails.
	if err := os.Chmod(chatDir, 0555); err != nil {
		t.Fatalf("Chmod failed: %v", err)
	}
	defer func() {
		if err := os.Chmod(chatDir, 0755); err != nil {
			t.Errorf("failed to restore archive directory permissions: %v", err)
		}
	}()

	mgr, obs := newManagerWithArchiveDir(tmp)
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("archiveContextMessages panicked: %v", r)
		}
	}()

	mgr.archiveContextMessages(1, []*models.Message{{Role: "user", Text: "x"}})

	if !hasLogMessage(obs.All(), "failed to open context archive file") {
		t.Fatalf("expected Warn about archive file open failure; got logs: %v", obs.All())
	}
}

// --- Cycles 5-7: CleanupAccumulation ---

func TestCleanupAccumulation_ContextCancelled(t *testing.T) {
	// Cycle 5: a canceled context must return ctx.Err() immediately.
	mgr := newManagerWithRepo(NewMockRepository())
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	err := mgr.CleanupAccumulation(ctx, 789)
	if err != context.Canceled {
		t.Fatalf("expected context.Canceled, got %v", err)
	}
}

func TestCleanupAccumulation_NilBucket_Error(t *testing.T) {
	// Cycle 6: when GetCtxBucket returns a nil bucket, the error must be
	// actionable (mention operation, chatID, cause).
	repo := NewMockRepository()
	repo.SetErrorOnGet(true) // forces nil bucket via error path
	mgr := newManagerWithRepo(repo)

	err := mgr.CleanupAccumulation(context.Background(), 42)
	if err == nil {
		t.Fatalf("expected error for nil/error bucket, got nil")
	}
	if !strings.Contains(err.Error(), "cleanup accumulation") {
		t.Fatalf("error should name the operation; got %q", err.Error())
	}
	if !strings.Contains(err.Error(), "42") {
		t.Fatalf("error should mention chatID; got %q", err.Error())
	}
}

func TestCleanupAccumulation_Success(t *testing.T) {
	// Cycle 7: on success, StoreAndSwitchContext clears the accumulation prefix.
	repo := NewMockRepository()
	bkt, err := repo.GetCtxBucket("100")
	if err != nil {
		t.Fatalf("GetCtxBucket failed: %v", err)
	}
	mockBkt := bkt.(*MockContextBucket)
	// Pre-populate the accumulation prefix.
	mockBkt.messages[KeyAccumulationPrefix] = []*models.Message{
		{Role: "user", Text: "pending"},
	}
	mgr := newManagerWithRepo(repo)

	if err := mgr.CleanupAccumulation(context.Background(), 100); err != nil {
		t.Fatalf("CleanupAccumulation failed: %v", err)
	}

	cleared := mockBkt.messages[KeyAccumulationPrefix]
	if len(cleared) != 0 {
		t.Fatalf("expected accumulation prefix cleared, got %d messages", len(cleared))
	}
}

// --- Cycles 8-11, Regression Lock 12: AppendWikiIndexToContext ---

func TestAppendWikiIndexToContext_EmptyWikiDir_NoOp(t *testing.T) {
	// Cycle 8: WikiDir == "" must be a no-op.
	repo := NewMockRepository()
	mgr := newManagerWithOptions(repo, "")

	mgr.AppendWikiIndexToContext(1)

	bkt, _ := repo.GetCtxBucket("1")
	if msgs, _ := bkt.GetCurrentContext(""); len(msgs) != 0 {
		t.Fatalf("expected no messages stored, got %d", len(msgs))
	}
}

func TestAppendWikiIndexToContext_IndexAbsent_NoOp(t *testing.T) {
	// Cycle 9: WikiDir set but no index.md present => Warn + no-op.
	wikiDir := t.TempDir()
	repo := NewMockRepository()
	mgr, obs := newManagerWithWikiDir(repo, wikiDir, "prompt")

	mgr.AppendWikiIndexToContext(5)

	bkt, _ := repo.GetCtxBucket("5")
	if msgs, _ := bkt.GetCurrentContext(""); len(msgs) != 0 {
		t.Fatalf("expected no messages when index absent, got %d", len(msgs))
	}
	if !hasLogMessage(obs.All(), "failed to read wiki index") {
		t.Fatalf("expected Warn about missing wiki index")
	}
}

func TestAppendWikiIndexToContext_Success(t *testing.T) {
	// Cycle 10: index.md present => system_reminder message stored with prompt
	// prefix and index body.
	wikiDir := t.TempDir()
	chatSubdir := filepath.Join(wikiDir, "7")
	if err := os.MkdirAll(chatSubdir, 0755); err != nil {
		t.Fatalf("MkdirAll failed: %v", err)
	}
	indexBody := "This is the wiki index content."
	indexPath := filepath.Join(chatSubdir, "index.md")
	if err := os.WriteFile(indexPath, []byte(indexBody), 0644); err != nil {
		t.Fatalf("WriteFile failed: %v", err)
	}

	repo := NewMockRepository()
	mgr, _ := newManagerWithWikiDir(repo, wikiDir, "WIKI PROMPT TEXT")

	mgr.AppendWikiIndexToContext(7)

	bkt, _ := repo.GetCtxBucket("7")
	msgs, err := bkt.GetCurrentContext("")
	if err != nil {
		t.Fatalf("GetCurrentContext failed: %v", err)
	}
	if len(msgs) != 1 {
		t.Fatalf("expected 1 stored message, got %d", len(msgs))
	}
	msg := msgs[0]
	if msg.Role != "system" {
		t.Fatalf("expected Role %q, got %q", "system", msg.Role)
	}
	if msg.Username != "system_reminder" {
		t.Fatalf("expected Username %q, got %q", "system_reminder", msg.Username)
	}
	if !strings.Contains(msg.Text, "WIKI PROMPT TEXT") {
		t.Fatalf("expected text to contain WikiIndexPrompt; got %q", msg.Text)
	}
	if !strings.Contains(msg.Text, "## Wiki Index:") {
		t.Fatalf("expected text to contain wiki header; got %q", msg.Text)
	}
	if !strings.Contains(msg.Text, indexBody) {
		t.Fatalf("expected text to contain index body; got %q", msg.Text)
	}
}

func TestAppendWikiIndexToContext_EmptyPrompt(t *testing.T) {
	// Cycle 11: empty WikiIndexPrompt => message starts directly with header,
	// no leading blank line.
	wikiDir := t.TempDir()
	chatSubdir := filepath.Join(wikiDir, "9")
	if err := os.MkdirAll(chatSubdir, 0755); err != nil {
		t.Fatalf("MkdirAll failed: %v", err)
	}
	if err := os.WriteFile(filepath.Join(chatSubdir, "index.md"), []byte("body"), 0644); err != nil {
		t.Fatalf("WriteFile failed: %v", err)
	}

	repo := NewMockRepository()
	mgr, _ := newManagerWithWikiDir(repo, wikiDir, "")

	mgr.AppendWikiIndexToContext(9)

	bkt, _ := repo.GetCtxBucket("9")
	msgs, _ := bkt.GetCurrentContext("")
	if len(msgs) != 1 {
		t.Fatalf("expected 1 message, got %d", len(msgs))
	}
	if !strings.HasPrefix(msgs[0].Text, "## Wiki Index:") {
		t.Fatalf("expected text to start with '## Wiki Index:' with no leading newline; got %q", msgs[0].Text)
	}
}

func TestAppendWikiIndexToContext_BucketError_NoOp(t *testing.T) {
	// Regression Lock 12: repository error on GetCtxBucket is non-fatal;
	// Warn logged, no panic.
	wikiDir := t.TempDir()
	chatSubdir := filepath.Join(wikiDir, "11")
	if err := os.MkdirAll(chatSubdir, 0755); err != nil {
		t.Fatalf("MkdirAll failed: %v", err)
	}
	if err := os.WriteFile(filepath.Join(chatSubdir, "index.md"), []byte("body"), 0644); err != nil {
		t.Fatalf("WriteFile failed: %v", err)
	}

	repo := NewMockRepository()
	repo.SetErrorOnGet(true)
	mgr, obs := newManagerWithWikiDir(repo, wikiDir, "prompt")
	defer func() {
		if r := recover(); r != nil {
			t.Fatalf("AppendWikiIndexToContext panicked: %v", r)
		}
	}()

	mgr.AppendWikiIndexToContext(11)

	if !hasLogMessage(obs.All(), "failed to get context bucket for wiki index, skipping") {
		t.Fatalf("expected Warn about bucket failure; got logs: %v", obs.All())
	}
}

// =============================================================================
// Test helpers
// =============================================================================

// newManagerWithArchiveDir builds a manager with a custom ArchiveDir and
// observer logger for log assertions.
func newManagerWithArchiveDir(dir string) (*manager, *observer.ObservedLogs) {
	repo := NewMockRepository()
	logger, obs := newTestLogger()
	m := &manager{
		repo:   repo,
		opts:   defaultOptions(),
		logger: logger,
	}
	m.opts.ArchiveDir = dir
	return m, obs
}

// newManagerWithRepo builds a manager with the given repo and default options.
func newManagerWithRepo(repo *MockRepository) *manager {
	logger, _ := newTestLogger()
	m := &manager{
		repo:   repo,
		opts:   defaultOptions(),
		logger: logger,
	}
	return m
}

// newManagerWithOptions builds a manager with the given repo and an empty
// WikiDir (for Cycle 8's empty-WikiDir no-op test).
func newManagerWithOptions(repo *MockRepository, wikiDir string) *manager {
	logger, _ := newTestLogger()
	m := &manager{
		repo:   repo,
		opts:   defaultOptions(),
		logger: logger,
	}
	m.opts.WikiDir = wikiDir
	return m
}

// newManagerWithWikiDir builds a manager with a WikiDir, WikiIndexPrompt,
// and observer logger.
func newManagerWithWikiDir(repo *MockRepository, wikiDir, prompt string) (*manager, *observer.ObservedLogs) {
	logger, obs := newTestLogger()
	m := &manager{
		repo:   repo,
		opts:   defaultOptions(),
		logger: logger,
	}
	m.opts.WikiDir = wikiDir
	m.opts.WikiIndexPrompt = prompt
	return m, obs
}
