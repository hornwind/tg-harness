package mcpintegration

import (
	"context"
	"errors"
	"github.com/hornwind/tg-harness/tests/unit/mocks"
	"github.com/stretchr/testify/require"
	"io"
	"testing"
	"time"
)

func TestRequestTimeoutPreservesConnection(t *testing.T) {
	c, hanging := newDeadlineTestClient(t, 20*time.Millisecond)
	_, err := c.CallTool(t.Context(), "stuck", nil)
	require.ErrorIs(t, err, context.DeadlineExceeded)
	calls, _, closes := hanging.Snapshot()
	require.Equal(t, 1, calls)
	require.Zero(t, closes)
	require.True(t, c.Connected.Load())
}

func TestLostTransportRecoversOnNextRequest(t *testing.T) {
	dead := &mocks.FakeClientConn{CallToolErr: io.EOF}
	healthy := &mocks.FakeClientConn{}
	c, err := NewMCPClient("recovery", &MCPServerConfig{Command: "fake"})
	require.NoError(t, err)
	c.factory = newFakeConnFactory(dead, healthy)
	_, err = c.CallTool(t.Context(), "write", nil)
	require.Error(t, err)
	require.False(t, c.Connected.Load())
	calls, _, closes := dead.Snapshot()
	require.Equal(t, 1, calls)
	require.Zero(t, closes)
	_, err = c.CallTool(t.Context(), "status", nil)
	require.NoError(t, err)
	require.True(t, c.Connected.Load())
	oldGen := c.generation.Load() - 1
	c.invalidateConnection(oldGen, io.EOF)
	require.True(t, c.Connected.Load())
	c.mu.Lock()
	c.shutdown.Store(true)
	require.NoError(t, c.disconnectLocked())
	c.mu.Unlock()
	_, err = c.CallTool(t.Context(), "status", nil)
	require.Error(t, err)
}

func TestToolApplicationErrorPreservesConnection(t *testing.T) {
	conn := &mocks.FakeClientConn{CallToolErr: errors.New("broken pipe in shell command")}
	c, err := NewMCPClient("shell", &MCPServerConfig{Command: "fake"})
	require.NoError(t, err)
	c.factory = newFakeConnFactory(conn)
	_, err = c.CallTool(t.Context(), "shell", nil)
	require.Error(t, err)
	require.True(t, c.Connected.Load())
	_, err = c.CallTool(t.Context(), "shell", nil)
	require.Error(t, err)
	calls, _, closes := conn.Snapshot()
	require.Equal(t, 2, calls)
	require.Zero(t, closes)
}
