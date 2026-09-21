package commands

import (
	"context"
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCleanupContextCommand_NoOp(t *testing.T) {
	cmd := &CleanupContextCommand{cleanupFn: func(_ context.Context, _ int64) (bool, error) {
		return false, nil
	}}
	got, err := cmd.Execute(t.Context(), Request{ChatID: 42, Username: "alice", Payload: "ignored"})
	require.NoError(t, err)
	assert.Equal(t, "Nothing to compact.", got)
}

func TestCleanupContextCommand_Success(t *testing.T) {
	cmd := &CleanupContextCommand{cleanupFn: func(_ context.Context, chatID int64) (bool, error) {
		assert.Equal(t, int64(42), chatID, "chat ID must flow through to the dependency")
		return true, nil
	}}
	got, err := cmd.Execute(t.Context(), Request{ChatID: 42})
	require.NoError(t, err)
	assert.Equal(t, "Context fully compacted; all messages archived.", got)
}

func TestCleanupContextCommand_ErrorRelayed(t *testing.T) {
	wantErr := errors.New("context compaction failed for chat 42: cause. The context is unchanged; retry the command or continue chatting")
	cmd := &CleanupContextCommand{cleanupFn: func(_ context.Context, _ int64) (bool, error) {
		return false, wantErr
	}}
	got, err := cmd.Execute(t.Context(), Request{ChatID: 42})
	assert.Empty(t, got)
	assert.ErrorIs(t, err, wantErr)
}

func TestCleanupContextCommand_RegisteredInRegistry(t *testing.T) {
	cmd, ok := Lookup("cleanup_context")
	require.True(t, ok)
	_, isCleanup := cmd.(*CleanupContextCommand)
	assert.True(t, isCleanup)
	assert.Equal(t, "cleanup_context", cmd.Name())
	assert.Equal(t, "Summarize the whole chat context into a fresh summary (archives all history)", cmd.Description())
}
