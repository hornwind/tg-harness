package tasktool

import (
	"context"
	"fmt"
	"path/filepath"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// captureTaskToolLogs swaps the logging singleton's zap core for an
// observer. The singleton core is restored on cleanup so later tests in
// the package keep their logs.
func captureTaskToolLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, obs := observer.New(zapcore.DebugLevel)
	g := logging.GetLogger()
	orig := g.SugaredLogger
	g.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() { g.SugaredLogger = orig })
	return obs
}

// newLoggingStore opens an isolated temp-bbolt store for observer tests.
func newLoggingStore(t *testing.T) *Store {
	t.Helper()
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "test.db"), "test")
	require.NoError(t, err)
	t.Cleanup(repo.Close)
	return NewStore(repo)
}

func TestLogging_CreateInfoFields(t *testing.T) {
	logs := captureTaskToolLogs(t)
	s := newLoggingStore(t)

	_, err := s.Create(testChatID, "leaf-a", "Subject", "Description", nil)
	require.NoError(t, err)

	entries := logs.FilterMessage("task created").All()
	require.Len(t, entries, 1)
	assert.Equal(t, zapcore.InfoLevel, entries[0].Level)
	fields := entries[0].ContextMap()
	assert.Equal(t, "tasktool", fields["component"])
	assert.Equal(t, testChatID, fields["chat_id"])
	assert.Equal(t, "leaf-a", fields["actor"])
	assert.Equal(t, "1", fields["task_id"])
	assert.Equal(t, "Subject", fields["subject"])
}

func TestLogging_UpdateChangedTrail(t *testing.T) {
	logs := captureTaskToolLogs(t)
	s := newLoggingStore(t)
	_, err := s.Create(testChatID, "main", "Subject", "Description", map[string]string{"a": "1"})
	require.NoError(t, err)

	_, err = s.Update(testChatID, "main", "1", UpdateInput{
		Subject:  new("Renamed"),
		Metadata: map[string]*string{"b": new("2")},
	})
	require.NoError(t, err)

	entries := logs.FilterMessage("task updated").All()
	require.Len(t, entries, 1)
	assert.Equal(t, zapcore.InfoLevel, entries[0].Level)
	fields := entries[0].ContextMap()
	assert.Equal(t, "tasktool", fields["component"])
	assert.Equal(t, testChatID, fields["chat_id"])
	assert.Equal(t, "main", fields["actor"])
	assert.Equal(t, "1", fields["task_id"])
	assert.Equal(t, "subject,metadata", fields["changed"])
	assert.NotContains(t, fields, "status")
	assert.NotContains(t, fields, "owner")

	_, err = s.Update(testChatID, "main", "1", UpdateInput{Status: new(statusInProgress), Owner: new("worker")})
	require.NoError(t, err)

	entries = logs.FilterMessage("task updated").All()
	require.Len(t, entries, 2)
	fields = entries[1].ContextMap()
	assert.Equal(t, "owner,status", fields["changed"])
	assert.Equal(t, statusInProgress, fields["status"])
	assert.Equal(t, "worker", fields["owner"])
}

func TestLogging_DeleteInfo(t *testing.T) {
	logs := captureTaskToolLogs(t)
	s := newLoggingStore(t)
	_, err := s.Create(testChatID, "main", "Subject", "Description", nil)
	require.NoError(t, err)

	_, err = s.Update(testChatID, "main", "1", UpdateInput{Status: new(statusDeleted)})
	require.NoError(t, err)

	entries := logs.FilterMessage("task deleted").All()
	require.Len(t, entries, 1)
	assert.Equal(t, zapcore.InfoLevel, entries[0].Level)
	fields := entries[0].ContextMap()
	assert.Equal(t, "tasktool", fields["component"])
	assert.Equal(t, testChatID, fields["chat_id"])
	assert.Equal(t, "1", fields["task_id"])
}

func TestLogging_ReadsAtDebug(t *testing.T) {
	logs := captureTaskToolLogs(t)
	s := newLoggingStore(t)
	_, err := s.Create(testChatID, "main", "Subject", "Description", nil)
	require.NoError(t, err)

	_, err = s.Get(testChatID, "main", "1")
	require.NoError(t, err)
	_, err = s.List(testChatID, "main")
	require.NoError(t, err)

	fetched := logs.FilterMessage("task fetched").All()
	require.Len(t, fetched, 1)
	assert.Equal(t, zapcore.DebugLevel, fetched[0].Level)
	assert.Equal(t, "1", fetched[0].ContextMap()["task_id"])

	listed := logs.FilterMessage("tasks listed").All()
	require.Len(t, listed, 1)
	assert.Equal(t, zapcore.DebugLevel, listed[0].Level)
	assert.Equal(t, int64(1), listed[0].ContextMap()["count"])

	assert.Empty(t, logs.FilterLevelExact(zapcore.InfoLevel).FilterMessage("task fetched").All())
}

func TestLogging_UnreadableStateError(t *testing.T) {
	logs := captureTaskToolLogs(t)

	// Seed a corrupt envelope directly under the storage key.
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "corrupt.db"), "test")
	require.NoError(t, err)
	t.Cleanup(repo.Close)
	bucket, err := repo.GetCtxBucket(fmt.Sprintf("%d", testChatID))
	require.NoError(t, err)
	require.NoError(t, bucket.Set(ctxbuild.KeyTasks, []byte(`{"v":1,"next_id":`)))

	_, err = NewStore(repo).Get(testChatID, "main", "1")
	require.Error(t, err)

	entries := logs.FilterMessage("task state unreadable").All()
	require.Len(t, entries, 1)
	assert.Equal(t, zapcore.ErrorLevel, entries[0].Level)
	fields := entries[0].ContextMap()
	assert.Equal(t, "tasktool", fields["component"])
	assert.Equal(t, testChatID, fields["chat_id"])
	assert.NotEmpty(t, fields["error"], "WithError must emit zap's error field")
}

func TestLogging_NoChatContextWarn(t *testing.T) {
	logs := captureTaskToolLogs(t)

	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "test.db"), "test")
	require.NoError(t, err)
	t.Cleanup(repo.Close)
	tools := NewTools(repo)

	_, err = callToolByName(tools, t.Context(), "TaskList", `{}`)
	require.Error(t, err)

	warns := logs.FilterLevelExact(zapcore.WarnLevel).All()
	require.Len(t, warns, 1, "a chat-less call must log exactly one Warn")
	assert.Contains(t, warns[0].Message, "chat")
}

// callToolByName invokes a tool by name, returning its result and error.
func callToolByName(tools []langchainTool, ctx context.Context, name, input string) (string, error) {
	for _, tool := range tools {
		if tool.Name() == name {
			return tool.Call(ctx, input)
		}
	}
	return "", fmt.Errorf("tool %s not found", name)
}
