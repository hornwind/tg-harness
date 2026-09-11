package commands

import (
	"context"
	"errors"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCompactCommand_NoOp(t *testing.T) {
	cmd := &CompactCommand{compactFn: func(_ context.Context, _ int64) (bool, error) {
		return false, nil
	}}
	got, err := cmd.Execute(t.Context(), Request{ChatID: 42, Username: "alice", Payload: "ignored"})
	require.NoError(t, err)
	assert.Equal(t, "Nothing to compact.", got)
}

func TestCompactCommand_Success(t *testing.T) {
	cmd := &CompactCommand{compactFn: func(_ context.Context, chatID int64) (bool, error) {
		assert.Equal(t, int64(42), chatID, "chat ID must flow through to the dependency")
		return true, nil
	}}
	got, err := cmd.Execute(t.Context(), Request{ChatID: 42})
	require.NoError(t, err)
	assert.Equal(t, "Context compacted; older messages archived.", got)
}

func TestCompactCommand_ErrorRelayed(t *testing.T) {
	wantErr := errors.New("context compaction failed for chat 42: cause. The context is unchanged; retry the command or continue chatting")
	cmd := &CompactCommand{compactFn: func(_ context.Context, _ int64) (bool, error) {
		return false, wantErr
	}}
	got, err := cmd.Execute(t.Context(), Request{ChatID: 42})
	assert.Empty(t, got)
	assert.ErrorIs(t, err, wantErr)
}

func TestCompactCommand_RegisteredInRegistry(t *testing.T) {
	cmd, ok := Lookup("compact")
	require.True(t, ok)
	_, isCompact := cmd.(*CompactCommand)
	assert.True(t, isCompact)
	assert.Equal(t, "Compress the chat context now (archives history)", cmd.Description())
}
