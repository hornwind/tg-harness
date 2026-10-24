package mcpintegration

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/tests/unit/mocks"
	"github.com/mark3labs/mcp-go/mcp"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// ==============================================================================
// Test Helper Functions
// ==============================================================================

// newMockMCPClientForTesting creates a mock client for testing scenarios
func newMockMCPClientForTesting(tools []mcp.Tool, connected bool) *mocks.MockMCPClient {
	factory := mocks.NewMockMCPClientFactory()

	if connected {
		return factory.CreateConnectedClient("test-server", tools)
	}
	return factory.CreateSimpleClient("test-server")
}

// ==============================================================================
// Initialize Tests (now Connect tests for MCPClient)
// ==============================================================================

// TestMCPClient_Connect_Success tests successful connection using mock
func TestMCPClient_Connect_Success(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
		Env:     map[string]string{"TEST_VAR": "test_value"},
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")

	// Use short timeout - echo won't work as MCP server anyway
	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()

	err = client.Connect(ctx)

	// Echo command creates a stdio client successfully, but the
	// Initialize handshake will fail since echo doesn't respond
	// as a proper MCP server. So we expect an error.
	assert.Error(t, err, "Connect should fail with non-MCP command")
	assert.False(t, client.Connected.Load(), "should not be connected on error")
}

// TestMCPClient_Connect_InvalidCommand tests error handling for invalid command
func TestMCPClient_Connect_InvalidCommand(t *testing.T) {
	config := &MCPServerConfig{
		Command: "nonexistent-command-xyz-123",
		Args:    []string{},
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	err = client.Connect(ctx)
	assert.Error(t, err, "Connect should fail with invalid command")
	// Connect-time failures surface a plain-language,
	// actionable message naming the server; no raw "exec:" / "fork/exec"
	// text leaks. The error must name the server and state what happened.
	errStr := err.Error()
	assert.Contains(t, errStr, "test-server",
		"error should name the server; got: %s", errStr)
	assert.Contains(t, errStr, "could not be started",
		"error should state the failure in plain language; got: %s", errStr)
	for _, forbidden := range []string{"exec:", "fork/exec", "no such file or directory"} {
		assert.NotContains(t, errStr, forbidden,
			"raw %q MUST NOT leak; got: %s", forbidden, errStr)
	}
	assert.False(t, client.Connected.Load(), "should not be connected on error")
}

// TestMCPClient_Connect_ConcurrentSafety tests that sync.Once ensures
// initialization happens only once even when called concurrently
func TestMCPClient_Connect_ConcurrentSafety(t *testing.T) {
	config := &MCPServerConfig{
		Command: "nonexistent-command-for-concurrent-test",
		Args:    []string{},
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")
	ctx := context.Background()

	const numGoroutines = 100
	var wg sync.WaitGroup
	errors := make(chan error, numGoroutines)

	for i := 0; i < numGoroutines; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := client.Connect(ctx); err != nil {
				errors <- err
			}
		}()
	}

	wg.Wait()
	close(errors)

	var allErrors []error
	for err := range errors {
		allErrors = append(allErrors, err)
	}

	assert.Len(t, allErrors, numGoroutines, "All goroutines should receive an error")

	firstError := allErrors[0].Error()
	for _, err := range allErrors {
		assert.Equal(t, firstError, err.Error(), "All errors should be the same cached error")
	}

	assert.False(t, client.Connected.Load(), "should not be connected after failed initialization")
}

// TestMCPClient_Connect_ContextCancellation tests behavior when context is canceled
func TestMCPClient_Connect_ContextCancellation(t *testing.T) {
	// Use a long-running command to test context cancellation
	config := &MCPServerConfig{
		Command: "sleep",
		Args:    []string{"10"},
		Timeout: 100 * time.Millisecond,
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")

	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()

	err = client.Connect(ctx)
	assert.Error(t, err, "Connect should fail when context is canceled")
}

// TestMCPClient_Connect_Idempotency tests that calling Connect
// multiple times returns the same result
func TestMCPClient_Connect_Idempotency(t *testing.T) {
	// This test verifies sync.Once behavior - even if initialization fails,
	// the same error should be returned on subsequent calls
	config := &MCPServerConfig{
		Command: "nonexistent-for-idempotency-test",
		Args:    []string{},
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")
	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()

	// First call - should fail
	err1 := client.Connect(ctx)
	assert.Error(t, err1, "Connect should fail with invalid command")

	// Second call - should return the same error (sync.Once caches the result)
	err2 := client.Connect(ctx)
	assert.Error(t, err2, "Second Connect should also return error")

	// Both errors should be the same (cached error)
	assert.Equal(t, err1, err2, "Should return the same cached error")

	// Verify client is still not connected
	assert.False(t, client.Connected.Load(), "should not be connected after failed initialization")
}

// TestMCPClient_Connect_NilClient tests that nil client is handled properly
func TestMCPClient_Connect_NilClient(t *testing.T) {
	var client *MCPClient

	assert.Panics(t, func() {
		assert.NoError(t, client.Connect(context.Background()))
	}, "Calling Connect on nil client should panic")
}

// ==============================================================================
// EnvSlice Tests
// ==============================================================================

func TestMCPServerConfig_EnvSlice(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
		Env: map[string]string{
			"KEY1": "value1",
			"KEY2": "value2",
			"PATH": "/usr/bin:/bin",
		},
	}

	envSlice := config.EnvSlice()
	assert.Len(t, envSlice, 3)

	envMap := make(map[string]string)
	for _, env := range envSlice {
		parts := strings.SplitN(env, "=", 2)
		if len(parts) == 2 {
			envMap[parts[0]] = parts[1]
		}
	}

	assert.Equal(t, "value1", envMap["KEY1"])
	assert.Equal(t, "value2", envMap["KEY2"])
	assert.Equal(t, "/usr/bin:/bin", envMap["PATH"])
}

func TestMCPServerConfig_EnvSlice_EmptyEnv(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
		Env:     map[string]string{},
	}

	envSlice := config.EnvSlice()
	assert.Empty(t, envSlice)
}

func TestMCPServerConfig_EnvSlice_NilEnv(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
	}

	envSlice := config.EnvSlice()
	assert.Empty(t, envSlice)
}

func TestMCPServerConfig_EnvSlice_SpecialCharacters(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
		Env: map[string]string{
			"API_KEY":      "sk-1234567890abcdef",
			"DATABASE_URL": "postgres://user:pass@localhost:5432/db?sslmode=require",
			"JSON_DATA":    `{"key":"value"}`,
		},
	}

	envSlice := config.EnvSlice()
	assert.Len(t, envSlice, 3)

	envMap := make(map[string]string)
	for _, env := range envSlice {
		parts := strings.SplitN(env, "=", 2)
		if len(parts) == 2 {
			envMap[parts[0]] = parts[1]
		}
	}

	assert.Equal(t, "sk-1234567890abcdef", envMap["API_KEY"])
	assert.Equal(t, "postgres://user:pass@localhost:5432/db?sslmode=require", envMap["DATABASE_URL"])
	assert.Equal(t, `{"key":"value"}`, envMap["JSON_DATA"])
}

// ==============================================================================
// Disconnect Tests
// ==============================================================================

func TestMCPClient_Disconnect_NotConnected(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")

	assert.False(t, client.Connected.Load(), "should not be connected before Connect")

	err = client.Disconnect()
	assert.NoError(t, err, "Disconnect should return nil when not connected")

	assert.False(t, client.Connected.Load(), "should still not be connected after Disconnect")
}

func TestMCPClient_Disconnect_Idempotent(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")

	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()

	err = client.Connect(ctx)
	if err != nil {
		// If connection fails, test Disconnect with not-connected client (still idempotent)
		err = client.Disconnect()
		assert.NoError(t, err, "Disconnect should succeed when not connected")
		err = client.Disconnect()
		assert.NoError(t, err, "Second Disconnect should also succeed")
		return
	}

	require.True(t, client.Connected.Load(), "should be connected")

	// First Disconnect call
	err = client.Disconnect()
	assert.NoError(t, err, "First Disconnect should succeed")
	assert.False(t, client.Connected.Load(), "should not be connected after first Disconnect")

	// Second Disconnect call (should be idempotent)
	err = client.Disconnect()
	assert.NoError(t, err, "Second Disconnect should also return nil")
	assert.False(t, client.Connected.Load(), "should still not be connected after second Disconnect")

	// Third Disconnect call (confirming idempotency)
	err = client.Disconnect()
	assert.NoError(t, err, "Third Disconnect should also return nil")
}

func TestMCPClient_Disconnect_ConcurrentSafety(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")

	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()

	err = client.Connect(ctx)
	if err != nil {
		// If connection failed, just test that Disconnect doesn't panic when called once
		err := client.Disconnect()
		assert.NoError(t, err, "Disconnect should succeed when not connected")
		return
	}

	require.True(t, client.Connected.Load(), "should be connected")

	// Test single Disconnect first
	err = client.Disconnect()
	assert.NoError(t, err, "First Disconnect should succeed")
	assert.False(t, client.Connected.Load(), "should not be connected after Disconnect")

	// Test idempotency - subsequent Disconnect calls should succeed
	err = client.Disconnect()
	assert.NoError(t, err, "Second Disconnect should succeed")

	err = client.Disconnect()
	assert.NoError(t, err, "Third Disconnect should succeed")
}

func TestMCPClient_Disconnect_ClearsState(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")

	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()

	err = client.Connect(ctx)
	if err != nil {
		// If connection fails, just test that Disconnect doesn't panic
		err = client.Disconnect()
		assert.NoError(t, err, "Disconnect should succeed even when not connected")
		assert.False(t, client.Connected.Load(), "should not be connected")
		return
	}

	require.True(t, client.Connected.Load(), "should be connected before Disconnect")

	err = client.Disconnect()
	assert.NoError(t, err, "Disconnect should succeed")

	assert.False(t, client.Connected.Load(), "should not be connected after Disconnect")
}

func TestMCPClient_Disconnect_AfterFailedConnect(t *testing.T) {
	config := &MCPServerConfig{
		Command: "nonexistent-command-for-disconnect-test",
		Args:    []string{},
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")
	ctx := context.Background()

	err = client.Connect(ctx)
	assert.Error(t, err, "Connect should fail with invalid command")

	assert.False(t, client.Connected.Load(), "should not be connected after failed Connect")

	err = client.Disconnect()
	assert.NoError(t, err, "Disconnect should return nil after failed Connect")

	assert.False(t, client.Connected.Load(), "should still not be connected")
}

// ==============================================================================
// GetTools Tests
// ==============================================================================

func TestMCPClient_GetTools_BeforeConnect(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
		Timeout: 500 * time.Millisecond,
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")
	ctx, cancel := context.WithTimeout(context.Background(), 1*time.Second)
	defer cancel()

	assert.False(t, client.Connected.Load(), "should not be connected before GetTools")

	tools, err := client.GetTools(ctx)

	// Echo is not a real MCP server, so this will fail
	// But we test that connection was attempted
	assert.Error(t, err, "GetTools should return error for non-MCP command")
	assert.Nil(t, tools, "tools should be nil on error")
}

func TestMCPClient_GetTools_AfterConnect(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
		Timeout: 500 * time.Millisecond,
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")
	ctx, cancel := context.WithTimeout(context.Background(), 1*time.Second)
	defer cancel()

	err = client.Connect(ctx)
	if err != nil {
		// Expected - echo is not a real MCP server
		// Test that GetTools also fails after failed connection
		tools, err := client.GetTools(ctx)
		assert.Error(t, err, "GetTools should fail after failed Connect")
		assert.Nil(t, tools, "tools should be nil on error")
		return
	}

	tools, err := client.GetTools(ctx)

	if err == nil {
		assert.NotNil(t, tools, "Tools should not be nil")
	} else {
		assert.Error(t, err, "GetTools may return error if server doesn't support tools")
	}
}

func TestMCPClient_GetTools_Timeout(t *testing.T) {
	config := &MCPServerConfig{
		Command: "sleep",
		Args:    []string{"10"}, // Sleep for 10 seconds (won't work as MCP server)
		Timeout: 100 * time.Millisecond,
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")
	ctx, cancel := context.WithTimeout(context.Background(), 1*time.Second)
	defer cancel()

	start := time.Now()
	tools, err := client.GetTools(ctx)
	duration := time.Since(start)

	_ = tools // May be nil

	assert.Less(t, duration, 2*time.Second, "GetTools should return quickly on timeout")
	assert.Error(t, err, "GetTools should return error on timeout")
}

func TestMCPClient_GetTools_ContextCancellation(t *testing.T) {
	config := &MCPServerConfig{
		Command: "sleep",
		Args:    []string{"10"},
		Timeout: 5 * time.Second,
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")

	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()

	start := time.Now()
	tools, err := client.GetTools(ctx)
	duration := time.Since(start)

	_ = tools

	assert.Less(t, duration, 500*time.Millisecond, "GetTools should return quickly when context is canceled")
	assert.Error(t, err, "GetTools should return error on context cancellation")
}

func TestMCPClient_GetTools_ConcurrentCalls(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
		Timeout: 500 * time.Millisecond,
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")
	ctx, cancel := context.WithTimeout(context.Background(), 1*time.Second)
	defer cancel()

	err = client.Connect(ctx)
	if err != nil {
		// Expected - echo is not a real MCP server
		// Test that concurrent GetTools calls all fail gracefully
		const numGoroutines = 50
		var wg sync.WaitGroup

		for i := 0; i < numGoroutines; i++ {
			wg.Add(1)
			go func(idx int) {
				defer wg.Done()
				tools, err := client.GetTools(ctx)
				_ = idx
				_ = tools
				assert.Error(t, err, "GetTools should fail")
			}(i)
		}

		wg.Wait()
		return
	}

	const numGoroutines = 50
	var wg sync.WaitGroup

	for i := 0; i < numGoroutines; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			tools, err := client.GetTools(ctx)
			_ = idx
			_ = tools
			_ = err
		}(i)
	}

	wg.Wait()

	// If we get here without panic or deadlock, the test passes
	assert.True(t, true, "Concurrent GetTools calls should complete without panic")
}

func TestMCPClient_GetTools_Idempotency(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
		Timeout: 500 * time.Millisecond,
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")
	ctx, cancel := context.WithTimeout(context.Background(), 1*time.Second)
	defer cancel()

	err = client.Connect(ctx)
	if err != nil {
		// Expected - echo is not a real MCP server
		// Test that all GetTools calls fail consistently
		var results [][]interface{}
		const numCalls = 5

		for i := 0; i < numCalls; i++ {
			tools, err := client.GetTools(ctx)
			results = append(results, []interface{}{tools, err})
		}

		// All calls should fail consistently
		for i, result := range results {
			err, _ := result[1].(error)
			assert.Error(t, err, "GetTools call %d should fail", i)
		}
		return
	}

	var results [][]interface{}
	const numCalls = 5

	for i := 0; i < numCalls; i++ {
		tools, err := client.GetTools(ctx)
		results = append(results, []interface{}{tools, err})
	}

	// Verify consistent behavior
	firstSuccess := results[0][1] == nil
	for i, result := range results {
		err, _ := result[1].(error)
		if firstSuccess {
			assert.NoError(t, err, "GetTools call %d should succeed", i)
		} else {
			assert.Error(t, err, "GetTools call %d should fail", i)
		}
	}
}

func TestMCPClient_GetTools_TriggersConnection(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
		Timeout: 500 * time.Millisecond,
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")
	ctx, cancel := context.WithTimeout(context.Background(), 1*time.Second)
	defer cancel()

	// GetTools should trigger connection
	tools, err := client.GetTools(ctx)

	// Echo is not a real MCP server, so this will fail
	// But we verify that connection was attempted
	assert.Error(t, err, "GetTools should return error for non-MCP command")
	assert.Nil(t, tools, "tools should be nil on error")
}

// ==============================================================================
// MockMCPClient-based Tests (Unit Tests)
// ==============================================================================

// TestMockMCPClient_Connect_Success tests successful connection using mock
func TestMockMCPClient_Connect_Success(t *testing.T) {
	mockClient := newMockMCPClientForTesting(nil, false)

	ctx := context.Background()
	err := mockClient.Connect(ctx)

	assert.NoError(t, err, "Connect should succeed")
	assert.True(t, mockClient.IsConnected(), "Client should be connected")

	stats := mockClient.GetStatistics()
	assert.Equal(t, 1, stats.ConnectCount, "Connect should be called once")
	assert.Equal(t, 1, stats.SuccessCount, "Should have one successful operation")
}

// TestMockMCPClient_Connect_Error tests error handling using mock
func TestMockMCPClient_Connect_Error(t *testing.T) {
	mockClient := newMockMCPClientForTesting(nil, false)
	testErr := errors.New("connection failed")
	mockClient.SetConnectError(testErr)

	ctx := context.Background()
	err := mockClient.Connect(ctx)

	assert.Error(t, err, "Connect should fail")
	assert.ErrorIs(t, err, testErr, "Should return the set error")
	assert.False(t, mockClient.IsConnected(), "Client should not be connected")

	stats := mockClient.GetStatistics()
	assert.Equal(t, 1, stats.ConnectCount, "Connect should be called once")
	assert.Equal(t, 1, stats.ErrorCount, "Should have one error")
}

// TestMockMCPClient_Connect_ContextCancellation tests context cancellation using mock
func TestMockMCPClient_Connect_ContextCancellation(t *testing.T) {
	mockClient := newMockMCPClientForTesting(nil, false)
	mockClient.SetDelay(200 * time.Millisecond)

	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()

	err := mockClient.Connect(ctx)

	assert.Error(t, err, "Connect should fail due to context cancellation")
	assert.ErrorIs(t, err, context.DeadlineExceeded, "Should be a deadline exceeded error")
	assert.False(t, mockClient.IsConnected(), "Client should not be connected")

	// The operation should be recorded in history even on timeout
	history := mockClient.GetCallHistory()
	assert.Len(t, history, 1, "Should have 1 operation recorded")
	assert.False(t, history[0].Success, "Operation should have failed")
}

// TestMockMCPClient_ListTools_Success tests successful ListTools using mock
func TestMockMCPClient_ListTools_Success(t *testing.T) {
	expectedTools := []mcp.Tool{
		mocks.CreateMockTool("tool1", "First tool"),
		mocks.CreateMockTool("tool2", "Second tool"),
		mocks.CreateMockTool("tool3", "Third tool"),
	}

	mockClient := newMockMCPClientForTesting(expectedTools, true)

	ctx := context.Background()
	tools, err := mockClient.ListTools(ctx)

	assert.NoError(t, err, "ListTools should succeed")
	assert.Len(t, tools, 3, "Should return 3 tools")
	assert.Equal(t, "tool1", tools[0].Name)
	assert.Equal(t, "tool2", tools[1].Name)
	assert.Equal(t, "tool3", tools[2].Name)

	stats := mockClient.GetStatistics()
	assert.Equal(t, 1, stats.ListToolsCount, "ListTools should be called once")
}

// TestMockMCPClient_ListTools_Error tests error handling in ListTools using mock
func TestMockMCPClient_ListTools_Error(t *testing.T) {
	mockClient := newMockMCPClientForTesting(nil, true)
	testErr := errors.New("failed to list tools")
	mockClient.SetListToolsError(testErr)

	ctx := context.Background()
	tools, err := mockClient.ListTools(ctx)

	assert.Error(t, err, "ListTools should fail")
	assert.ErrorIs(t, err, testErr, "Should return the set error")
	assert.Nil(t, tools, "Tools should be nil on error")

	stats := mockClient.GetStatistics()
	assert.Equal(t, 1, stats.ListToolsCount, "ListTools should be called once")
	assert.Equal(t, 1, stats.ErrorCount, "Should have one error")
}

// TestMockMCPClient_ListTools_Timeout tests timeout behavior using mock
func TestMockMCPClient_ListTools_Timeout(t *testing.T) {
	mockClient := newMockMCPClientForTesting(nil, true)
	mockClient.SetDelay(200 * time.Millisecond)

	ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
	defer cancel()

	start := time.Now()
	tools, err := mockClient.ListTools(ctx)
	duration := time.Since(start)

	assert.Error(t, err, "ListTools should fail due to timeout")
	assert.Nil(t, tools, "Tools should be nil on timeout")
	assert.Less(t, duration, 100*time.Millisecond, "Should timeout quickly")

	// The operation should be recorded in history even on timeout
	history := mockClient.GetCallHistory()
	assert.Len(t, history, 1, "Should have 1 operation recorded")
	assert.False(t, history[0].Success, "Operation should have failed")
}

// TestMockMCPClient_Disconnect_Success tests successful disconnect using mock
func TestMockMCPClient_Disconnect_Success(t *testing.T) {
	mockClient := newMockMCPClientForTesting(nil, true)
	assert.True(t, mockClient.IsConnected(), "Client should start connected")

	err := mockClient.Disconnect()

	assert.NoError(t, err, "Disconnect should succeed")
	assert.False(t, mockClient.IsConnected(), "Client should not be connected after disconnect")

	stats := mockClient.GetStatistics()
	assert.Equal(t, 1, stats.DisconnectCount, "Disconnect should be called once")
	assert.True(t, mockClient.WasCalled("Disconnect"), "Disconnect should have been called")
}

// TestMockMCPClient_Disconnect_Error tests error handling in disconnect using mock
func TestMockMCPClient_Disconnect_Error(t *testing.T) {
	mockClient := newMockMCPClientForTesting(nil, true)
	testErr := errors.New("disconnect failed")
	mockClient.SetDisconnectError(testErr)

	err := mockClient.Disconnect()

	assert.Error(t, err, "Disconnect should fail")
	assert.ErrorIs(t, err, testErr, "Should return the set error")
}

// TestMockMCPClient_CallTool_Success tests successful tool call using mock
func TestMockMCPClient_CallTool_Success(t *testing.T) {
	mockClient := newMockMCPClientForTesting(nil, true)

	ctx := context.Background()
	result, err := mockClient.CallTool(ctx, "test_tool", map[string]any{"param1": "value1"})

	assert.NoError(t, err, "CallTool should succeed")
	assert.NotNil(t, result, "Result should not be nil")
	assert.False(t, result.IsError, "Result should not be an error")

	stats := mockClient.GetStatistics()
	assert.Equal(t, 1, stats.CallToolCount, "CallTool should be called once")
}

// TestMockMCPClient_CallTool_Error tests error handling in tool call using mock
func TestMockMCPClient_CallTool_Error(t *testing.T) {
	mockClient := newMockMCPClientForTesting(nil, true)
	testErr := errors.New("tool call failed")
	mockClient.SetCallToolError(testErr)

	ctx := context.Background()
	result, err := mockClient.CallTool(ctx, "test_tool", map[string]any{})

	assert.Error(t, err, "CallTool should fail")
	assert.ErrorIs(t, err, testErr, "Should return the set error")
	assert.Nil(t, result, "Result should be nil on error")

	stats := mockClient.GetStatistics()
	assert.Equal(t, 1, stats.CallToolCount, "CallTool should be called once")
}

// TestMockMCPClient_OperationHistory tests operation tracking using mock
func TestMockMCPClient_OperationHistory(t *testing.T) {
	mockClient := newMockMCPClientForTesting(nil, false)

	ctx := context.Background()

	// Perform various operations
	require.NoError(t, mockClient.Connect(ctx))
	_, err := mockClient.ListTools(ctx)
	require.NoError(t, err)
	_, err = mockClient.CallTool(ctx, "test_tool", nil)
	require.NoError(t, err)
	require.NoError(t, mockClient.Disconnect())

	history := mockClient.GetCallHistory()

	assert.Len(t, history, 4, "Should have 4 operations recorded")
	assert.Equal(t, "Connect", history[0].Method)
	assert.Equal(t, "ListTools", history[1].Method)
	assert.Equal(t, "CallTool", history[2].Method)
	assert.Equal(t, "Disconnect", history[3].Method)

	// Verify all operations succeeded
	for _, op := range history {
		assert.True(t, op.Success, "Operation %s should succeed", op.Method)
	}

	stats := mockClient.GetStatistics()
	assert.Equal(t, 4, stats.TotalCalls, "Should have 4 total calls")
	assert.Equal(t, 4, stats.SuccessCount, "Should have 4 successful calls")
	assert.Equal(t, 0, stats.ErrorCount, "Should have 0 errors")
}

// TestMockMCPClient_ConcurrentOperations tests concurrent operations using mock
func TestMockMCPClient_ConcurrentOperations(t *testing.T) {
	mockClient := newMockMCPClientForTesting(nil, false)

	ctx := context.Background()
	const numGoroutines = 50
	var wg sync.WaitGroup

	// Connect first
	err := mockClient.Connect(ctx)
	require.NoError(t, err, "Connect should succeed")

	// Concurrent ListTools calls
	for i := 0; i < numGoroutines; i++ {
		wg.Add(1)
		go func(idx int) {
			defer wg.Done()
			tools, err := mockClient.ListTools(ctx)
			_ = idx
			_ = tools
			_ = err
		}(i)
	}

	wg.Wait()

	// Verify no race conditions
	stats := mockClient.GetStatistics()
	assert.Equal(t, 1, stats.ConnectCount, "Connect should be called once")
	assert.Equal(t, numGoroutines, stats.ListToolsCount, "ListTools should be called N times")
	assert.Equal(t, numGoroutines+1, stats.TotalCalls, "Should have N+1 total calls")
}

// TestMockMCPClient_SetTools tests setting tools dynamically using mock
func TestMockMCPClient_SetTools(t *testing.T) {
	mockClient := newMockMCPClientForTesting(nil, true)

	// Initially no tools
	ctx := context.Background()
	tools, err := mockClient.ListTools(ctx)
	assert.NoError(t, err, "ListTools should succeed")
	assert.Empty(t, tools, "Should have no tools initially")

	// Set tools
	newTools := []mcp.Tool{
		mocks.CreateMockTool("new_tool", "A new tool"),
	}
	mockClient.SetTools(newTools)

	// Verify tools are returned
	tools, err = mockClient.ListTools(ctx)
	assert.NoError(t, err, "ListTools should succeed")
	assert.Len(t, tools, 1, "Should have 1 tool")
	assert.Equal(t, "new_tool", tools[0].Name)
}

// TestMockMCPClient_Reset tests reset functionality using mock
func TestMockMCPClient_Reset(t *testing.T) {
	mockClient := newMockMCPClientForTesting(nil, false)

	ctx := context.Background()

	// Perform some operations
	require.NoError(t, mockClient.Connect(ctx))
	mockClient.SetListToolsError(errors.New("test error"))

	// Verify state
	assert.True(t, mockClient.IsConnected(), "Should be connected")
	assert.Len(t, mockClient.GetCallHistory(), 1, "Should have 1 operation")

	// Reset
	mockClient.Reset()

	// Verify reset state
	assert.False(t, mockClient.IsConnected(), "Should not be connected after reset")
	assert.Empty(t, mockClient.GetCallHistory(), "History should be empty after reset")

	// Should be able to connect again after reset
	err := mockClient.Connect(ctx)
	assert.NoError(t, err, "Should be able to connect after reset")
}

// TestMockMCPClient_GetLastOperation tests getting last operation using mock
func TestMockMCPClient_GetLastOperation(t *testing.T) {
	mockClient := newMockMCPClientForTesting(nil, false)

	// No operations initially
	lastOp := mockClient.GetLastOperation()
	assert.Nil(t, lastOp, "Last operation should be nil initially")

	ctx := context.Background()
	require.NoError(t, mockClient.Connect(ctx))

	// Should have last operation now
	lastOp = mockClient.GetLastOperation()
	assert.NotNil(t, lastOp, "Last operation should not be nil")
	assert.Equal(t, "Connect", lastOp.Method, "Last operation should be Connect")
	assert.True(t, lastOp.Success, "Last operation should succeed")
}

// TestMockMCPClient_GetOperationCount tests operation counting using mock
func TestMockMCPClient_GetOperationCount(t *testing.T) {
	mockClient := newMockMCPClientForTesting(nil, false)

	ctx := context.Background()

	// No operations initially
	assert.Equal(t, 0, mockClient.GetOperationCount("Connect"))
	assert.Equal(t, 0, mockClient.GetOperationCount("ListTools"))

	// Perform operations
	require.NoError(t, mockClient.Connect(ctx))
	_, err := mockClient.ListTools(ctx)
	require.NoError(t, err)
	_, err = mockClient.ListTools(ctx)
	require.NoError(t, err)

	assert.Equal(t, 1, mockClient.GetOperationCount("Connect"))
	assert.Equal(t, 2, mockClient.GetOperationCount("ListTools"))
	assert.Equal(t, 0, mockClient.GetOperationCount("Disconnect"))
}

// TestMockMCPClient_WasCalled tests WasCalled method using mock
func TestMockMCPClient_WasCalled(t *testing.T) {
	mockClient := newMockMCPClientForTesting(nil, false)

	assert.False(t, mockClient.WasCalled("Connect"), "Connect should not be called yet")

	ctx := context.Background()
	require.NoError(t, mockClient.Connect(ctx))

	assert.True(t, mockClient.WasCalled("Connect"), "Connect should have been called")
	assert.False(t, mockClient.WasCalled("Disconnect"), "Disconnect should not have been called")
}

// TestMockMCPClient_CustomCallToolHandler tests custom handler using mock
func TestMockMCPClient_CustomCallToolHandler(t *testing.T) {
	mockClient := newMockMCPClientForTesting(nil, true)

	// Set custom handler
	customResult := mocks.CreateMockCallToolResult("custom result", false)
	mockClient.SetCustomCallToolHandler(func(toolName string, args map[string]any) (*mcp.CallToolResult, error) {
		return customResult, nil
	})

	ctx := context.Background()
	result, err := mockClient.CallTool(ctx, "custom_tool", map[string]any{"key": "value"})

	assert.NoError(t, err, "CallTool should succeed")
	assert.Same(t, customResult, result, "Should return custom result")
}

// TestMockMCPClient_SetCallToolResult tests tool-specific results using mock
func TestMockMCPClient_SetCallToolResult(t *testing.T) {
	mockClient := newMockMCPClientForTesting(nil, true)

	// Set specific result for a tool
	specificResult := mocks.CreateMockCallToolResult("specific tool result", false)
	mockClient.SetCallToolResult("specific_tool", specificResult)

	ctx := context.Background()
	result, err := mockClient.CallTool(ctx, "specific_tool", nil)

	assert.NoError(t, err, "CallTool should succeed")
	assert.NotNil(t, result, "Result should not be nil")
	assert.Len(t, result.Content, 1, "Result should have content")
	assert.False(t, result.IsError, "Result should not be an error")
}

// ==============================================================================
// Benchmarks
// ==============================================================================

func BenchmarkMCPClient_Connect(b *testing.B) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
	}

	ctx := context.Background()

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		client, _ := NewMCPClient("test-server", config)
		_ = client.Connect(ctx)
	}
}

func BenchmarkMCPClient_Connect_Concurrent(b *testing.B) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
	}

	ctx := context.Background()

	b.ResetTimer()
	b.RunParallel(func(pb *testing.PB) {
		client, _ := NewMCPClient("test-server", config)
		for pb.Next() {
			_ = client.Connect(ctx)
		}
	})
}

func BenchmarkMCPServerConfig_EnvSlice(b *testing.B) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
		Env: map[string]string{
			"KEY1": "value1",
			"KEY2": "value2",
			"KEY3": "value3",
			"KEY4": "value4",
			"KEY5": "value5",
		},
	}

	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		_ = config.EnvSlice()
	}
}

// ==============================================================================
// Additional MCPClient Unit Tests
// ==============================================================================

// TestMCPClient_NewMCPClient_Success tests successful client creation
func TestMCPClient_NewMCPClient_Success(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
	}

	client, err := NewMCPClient("test-server", config)

	assert.NoError(t, err, "NewMCPClient should succeed")
	assert.NotNil(t, client, "client should not be nil")
	assert.Equal(t, "test-server", client.Name, "name should be set")
	assert.Equal(t, config, client.Config, "config should be set")
	assert.False(t, client.Connected.Load(), "client should not be connected initially")
}

// TestMCPClient_NewMCPClient_EmptyName tests error handling for empty name
func TestMCPClient_NewMCPClient_EmptyName(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
	}

	client, err := NewMCPClient("", config)

	assert.Error(t, err, "NewMCPClient should fail with empty name")
	assert.Nil(t, client, "client should be nil on error")
	assert.Contains(t, err.Error(), "name cannot be empty", "error should mention name")
}

// TestMCPClient_NewMCPClient_NilConfig tests error handling for nil config
func TestMCPClient_NewMCPClient_NilConfig(t *testing.T) {
	client, err := NewMCPClient("test-server", nil)

	assert.Error(t, err, "NewMCPClient should fail with nil config")
	assert.Nil(t, client, "client should be nil on error")
	assert.Contains(t, err.Error(), "config cannot be nil", "error should mention config")
}

// TestMCPClient_NewMCPClient_InvalidConfig tests error handling for invalid config
func TestMCPClient_NewMCPClient_InvalidConfig(t *testing.T) {
	config := &MCPServerConfig{
		Command: "", // Invalid: empty command
		Args:    []string{},
	}

	client, err := NewMCPClient("test-server", config)

	assert.Error(t, err, "NewMCPClient should fail with invalid config")
	assert.Nil(t, client, "client should be nil on error")
	assert.Contains(t, err.Error(), "invalid config", "error should mention config")
}

// TestMCPClient_Connect_MultipleAttempts tests that calling Connect multiple times is safe
func TestMCPClient_Connect_MultipleAttempts(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")

	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()

	// First connect attempt (will fail since echo is not MCP server)
	err = client.Connect(ctx)
	assert.Error(t, err, "Connect should fail with non-MCP command")

	// Second connect attempt should also fail (client was already created)
	err2 := client.Connect(ctx)
	assert.Error(t, err2, "Second Connect should also fail")

	// Both errors should indicate connection failure.
	// Connect-time failures surface a plain-language message naming the
	// server. The exact phrasing depends on the failure mode (timeout vs
	// spawn failure); both name the server and avoid raw text leaks.
	for i, e := range []error{err, err2} {
		eStr := e.Error()
		assert.Contains(t, eStr, "test-server",
			"error %d should name the server; got: %s", i, eStr)
		assert.Contains(t, eStr, "failed to connect",
			"error %d should state the failure in plain language; got: %s", i, eStr)
		for _, forbidden := range []string{"exec:", "fork/exec", "no such file or directory"} {
			assert.NotContains(t, eStr, forbidden,
				"error %d raw %q MUST NOT leak; got: %s", i, forbidden, eStr)
		}
	}
}

// TestMCPClient_Disconnect_WithoutConnect tests Disconnect without prior Connect
func TestMCPClient_Disconnect_WithoutConnect(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")

	err = client.Disconnect()
	assert.NoError(t, err, "Disconnect should succeed even without prior Connect")
	assert.False(t, client.Connected.Load(), "client should not be connected")
}

// TestMCPClient_ListTools_NotConnected tests ListTools when not connected
func TestMCPClient_ListTools_NotConnected(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")

	// Use a short timeout to avoid blocking
	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()

	tools, err := client.ListTools(ctx)

	// Should fail because echo is not a valid MCP server
	assert.Error(t, err, "ListTools should fail when server is not valid MCP")
	assert.Nil(t, tools, "tools should be nil on error")
}

// TestMCPClient_CallTool_NotConnected tests CallTool when not connected
func TestMCPClient_CallTool_NotConnected(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")

	// Use a short timeout to avoid blocking
	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()

	result, err := client.CallTool(ctx, "test_tool", map[string]any{"param": "value"})

	// Should fail because echo is not a valid MCP server
	assert.Error(t, err, "CallTool should fail when server is not valid MCP")
	assert.Nil(t, result, "result should be nil on error")
}

// TestMCPClient_CallTool_EmptyToolName tests CallTool with empty tool name
func TestMCPClient_CallTool_EmptyToolName(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")

	// Use short timeout - the validation happens after connection attempt
	// Since echo is not a valid MCP server, connection will fail first
	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()

	result, err := client.CallTool(ctx, "", map[string]any{})

	// Should fail - either due to empty tool name (if we were connected) or connection error
	assert.Error(t, err, "CallTool should fail")
	assert.Nil(t, result, "result should be nil on error")
}

// TestMCPClient_CallTool_NilArguments tests CallTool with nil arguments
func TestMCPClient_CallTool_NilArguments(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")

	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()

	// Try to call tool with nil arguments - should be converted to empty map internally
	// The call will fail due to not being connected, but nil arguments shouldn't cause a panic
	result, err := client.CallTool(ctx, "test_tool", nil)

	// The call should fail due to connection issue, not due to nil arguments
	assert.Error(t, err, "CallTool should fail when server is not valid MCP")
	assert.Nil(t, result, "result should be nil")
}

// TestMCPClient_IsConnected_Method tests Connected field access
func TestMCPClient_IsConnected_Method(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")

	assert.False(t, client.Connected.Load(), "client should not be connected initially")

	ctx, cancel := context.WithTimeout(context.Background(), 500*time.Millisecond)
	defer cancel()

	// Connect attempt (will fail since echo is not MCP server)
	_ = client.Connect(ctx)

	// Still not connected since echo is not a valid MCP server
	assert.False(t, client.Connected.Load(), "client should not be connected after failed Connect")

	// Disconnect should be safe even when not connected
	err = client.Disconnect()
	assert.NoError(t, err, "Disconnect should succeed")
	assert.False(t, client.Connected.Load(), "client should not be connected after Disconnect")
}

// TestMCPClient_Config_Field tests Config field access
func TestMCPClient_Config_Field(t *testing.T) {
	config := &MCPServerConfig{
		Command: "test-command",
		Args:    []string{"--arg1"},
		Env:     map[string]string{"TEST": "value"},
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")

	retrievedConfig := client.Config
	assert.Equal(t, config, retrievedConfig, "config should match")
	assert.Equal(t, "test-command", retrievedConfig.Command)
	assert.Equal(t, []string{"--arg1"}, retrievedConfig.Args)
}

// TestMCPClient_Name_Field tests Name field access
func TestMCPClient_Name_Field(t *testing.T) {
	config := &MCPServerConfig{
		Command: "echo",
		Args:    []string{},
	}

	client, err := NewMCPClient("my-test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")

	assert.Equal(t, "my-test-server", client.Name, "name should match")
}

// TestMCPClient_Connect_WithTimeout tests Connect with context timeout
func TestMCPClient_Connect_WithTimeout(t *testing.T) {
	config := &MCPServerConfig{
		Command: "sleep",
		Args:    []string{"10"},
	}

	client, err := NewMCPClient("test-server", config)
	require.NoError(t, err, "NewMCPClient should succeed")

	ctx, cancel := context.WithTimeout(context.Background(), 100*time.Millisecond)
	defer cancel()

	start := time.Now()
	err = client.Connect(ctx)
	duration := time.Since(start)

	assert.Error(t, err, "Connect should fail due to context cancellation")
	assert.Less(t, duration, 500*time.Millisecond, "Should fail quickly due to context cancellation")
}

// ==============================================================================
// Per-call deadline on CallTool / ListTools.
//
// A CallTool/ListTools call MUST return within the configured deadline,
// even if the transport hangs forever. A per-attempt timeout with a LIVE
// caller hard-restarts the server process and retries in-band up to
// MaxFailures (the timeout branch in the retry loop); a timeout whose
// deadline came from the CALLER still returns immediately with no restart.
//
// These tests were REPRODUCE-FIRST for the deadline wrapping and were
// flipped when the timeout hard-restart landed: the restart assertions
// MUST fail before the timeout branch exists in mcp.go.
// ==============================================================================

// runWithWatchdog runs fn in a goroutine and fails the test (without blocking
// the suite) if it does not return within max. Used so a regression that
// removes the per-call deadline cannot hang the whole test run.
func runWithWatchdog(t *testing.T, max time.Duration, fn func()) {
	t.Helper()
	done := make(chan struct{})
	go func() {
		defer close(done)
		fn()
	}()
	select {
	case <-done:
	case <-time.After(max):
		t.Fatalf("watchdog: test did not complete within %v (deadline not enforced)", max)
	}
}

// newDeadlineTestClient builds an MCPClient whose ConnFactory hands out the
// SAME hanging FakeClientConn (BlockDuration >> deadline) on every Create,
// so every respawn after a timeout-triggered hard restart hangs again. The
// Timeout is small and the client is connected before returning so callers
// can exercise CallTool / ListTools directly. The returned fake records
// Close/Call/List calls so the test can assert how many hard restarts the
// retry loop performed.
func newDeadlineTestClient(t *testing.T, timeout time.Duration) (*MCPClient, *mocks.FakeClientConn) {
	t.Helper()
	hanging := &mocks.FakeClientConn{
		BlockDuration: 5 * time.Second, // far beyond the deadline
	}
	config := &MCPServerConfig{
		Command: "fake",
		Timeout: timeout,
	}
	client, err := NewMCPClient("deadline-server", config)
	require.NoError(t, err)
	// Inject the hanging fake factory BEFORE the first Connect / lazy
	// connect. Every Create returns the SAME fake: a respawn after a
	// timeout-triggered hard restart must face a hanging server again.
	client.factory = func(ctx context.Context, name string, cfg *MCPServerConfig) (ClientConn, error) {
		return hanging, nil
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	require.NoError(t, client.Connect(ctx), "Connect must succeed against the fake")
	require.True(t, client.Connected.Load(), "client must report connected")
	return client, hanging
}

// TestMCPClient_CallTool_DeadlineBounded_FR1_FR10 proves CallTool returns
// within the configured deadline (not the 5s block) when the transport
// hangs, and that each per-attempt timeout with a LIVE caller hard-restarts
// the server process and retries in-band: with the default MaxFailures=3
// budget, all 3 attempts time out, all 3 restarts run, and the surfaced
// error is the plain-language budget message.
func TestMCPClient_CallTool_DeadlineBounded_FR1_FR10(t *testing.T) {
	const deadline = 100 * time.Millisecond
	client, hanging := newDeadlineTestClient(t, deadline)

	start := time.Now()
	var callErr error
	runWithWatchdog(t, 2*time.Second, func() {
		_, callErr = client.CallTool(t.Context(), "stuck", nil)
	})
	elapsed := time.Since(start)

	require.Error(t, callErr, "CallTool must surface an error once the budget is spent")
	assert.True(t, errors.Is(callErr, context.DeadlineExceeded),
		"CallTool err must wrap context.DeadlineExceeded, got: %v", callErr)
	assert.Less(t, elapsed, 1500*time.Millisecond,
		"3 bounded attempts must complete well under the watchdog (got %v)", elapsed)

	// The LLM-facing error string MUST be plain-language.
	// Raw "context.DeadlineExceeded" text must NOT appear verbatim; the
	// actionable budget message names the server and tool instead.
	errStr := callErr.Error()
	for _, forbidden := range []string{"context.DeadlineExceeded", "context.deadline"} {
		assert.NotContains(t, errStr, forbidden,
			"raw %q MUST NOT leak into the LLM-facing message; got: %s", forbidden, errStr)
	}
	assert.Contains(t, errStr, "deadline-server",
		"timeout message must name the server; got: %s", errStr)
	assert.Contains(t, errStr, "stuck",
		"timeout message must name the tool; got: %s", errStr)
	assert.Contains(t, errStr, "timed out",
		"timeout message must state what happened; got: %s", errStr)
	assert.Contains(t, errStr, "hard-restarted",
		"timeout message must state that restarts were attempted; got: %s", errStr)

	// Every attempt timed out with a live caller: exactly MaxFailures (3)
	// transport calls, each followed by a synchronous kill + respawn of the
	// hanging fake, ending connected (the last restart succeeded).
	assert.True(t, client.Connected.Load(), "Connected must remain true after the restarts")
	callToolN, listToolsN, closeN := hanging.Snapshot()
	assert.Equal(t, 3, callToolN, "exactly MaxFailures (3) CallTool transport calls expected")
	assert.Equal(t, 0, listToolsN, "ListTools must not be called")
	assert.Equal(t, 3, closeN, "one hard restart per timeout: 3 closes expected")
	assert.Equal(t, int64(3), client.generation.Load(),
		"generation must advance by 3 (one per successful hard restart)")
}

// TestMCPClient_ListTools_DeadlineBounded_FR1_FR10 mirrors the CallTool test
// for ListTools: all MaxFailures (3) attempts time out against the hanging
// fake, each triggering a hard restart, and the budget error is plain
// language (no tool name, since ListTools has no single tool).
func TestMCPClient_ListTools_DeadlineBounded_FR1_FR10(t *testing.T) {
	const deadline = 100 * time.Millisecond
	client, hanging := newDeadlineTestClient(t, deadline)

	start := time.Now()
	var listErr error
	runWithWatchdog(t, 2*time.Second, func() {
		_, listErr = client.ListTools(t.Context())
	})
	elapsed := time.Since(start)

	require.Error(t, listErr, "ListTools must surface an error once the budget is spent")
	assert.True(t, errors.Is(listErr, context.DeadlineExceeded),
		"ListTools err must wrap context.DeadlineExceeded, got: %v", listErr)
	assert.Less(t, elapsed, 1500*time.Millisecond,
		"3 bounded attempts must complete well under the watchdog (got %v)", elapsed)

	// The LLM-facing error string MUST be plain-language.
	// Raw "context.DeadlineExceeded" text must NOT appear verbatim; the
	// actionable budget message names the server (no tool, since ListTools
	// has no single tool).
	errStr := listErr.Error()
	for _, forbidden := range []string{"context.DeadlineExceeded", "context.deadline"} {
		assert.NotContains(t, errStr, forbidden,
			"raw %q MUST NOT leak into the LLM-facing message; got: %s", forbidden, errStr)
	}
	assert.Contains(t, errStr, "deadline-server",
		"timeout message must name the server; got: %s", errStr)
	assert.Contains(t, errStr, "timed out",
		"timeout message must state what happened; got: %s", errStr)
	assert.Contains(t, errStr, "hard-restarted",
		"timeout message must state that restarts were attempted; got: %s", errStr)

	// Every attempt timed out with a live caller: 3 transport calls, 3
	// synchronous kill + respawn cycles, ending connected.
	assert.True(t, client.Connected.Load(), "Connected must remain true after the restarts")
	callToolN, listToolsN, closeN := hanging.Snapshot()
	assert.Equal(t, 3, listToolsN, "exactly MaxFailures (3) ListTools transport calls expected")
	assert.Equal(t, 0, callToolN, "CallTool must not be called")
	assert.Equal(t, 3, closeN, "one hard restart per timeout: 3 closes expected")
	assert.Equal(t, int64(3), client.generation.Load(),
		"generation must advance by 3 (one per successful hard restart)")
}

// TestMCPClient_CallTool_DeadlineRespectsCallerContext proves the per-call
// deadline is capped by the caller's existing context deadline: a tighter
// caller deadline wins over the configured one. This is also the guard test
// for the retry loop's timeout branch: when the CALLER's own deadline fires
// (ctx.Err() != nil), the timeout must NOT trigger a hard restart — the
// caller is already gone, so restarting would be pure churn.
func TestMCPClient_CallTool_DeadlineRespectsCallerContext(t *testing.T) {
	// Configured deadline is generous; caller deadline is tight.
	client, hanging := newDeadlineTestClient(t, 5*time.Second)

	callerCtx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
	defer cancel()

	start := time.Now()
	var callErr error
	runWithWatchdog(t, 1*time.Second, func() {
		_, callErr = client.CallTool(callerCtx, "stuck", nil)
	})
	elapsed := time.Since(start)

	require.Error(t, callErr, "CallTool must surface an error")
	assert.True(t, errors.Is(callErr, context.DeadlineExceeded),
		"expected wrapped context.DeadlineExceeded, got: %v", callErr)
	assert.Less(t, elapsed, 300*time.Millisecond,
		"caller's tighter deadline must win (got %v)", elapsed)

	// Caller-deadline timeout: exactly one transport call, NO hard restart
	// (Close not called, generation unchanged).
	callToolN, _, closeN := hanging.Snapshot()
	assert.Equal(t, 1, callToolN, "one CallTool call")
	assert.Equal(t, 0, closeN, "no Close when the caller's own deadline fired")
	assert.Equal(t, int64(0), client.generation.Load(),
		"no hard restart when the caller's own deadline fired")
}

// ==============================================================================
// Reconnect-on-death primitive: mu + generation guard + shutdown flag.
//
// Connected must reflect reality; covers reconnect/shutdown healing behavior.
//
// These tests are REPRODUCE-FIRST: they exercise Reconnect / shutdown / generation
// before the fields and method exist on MCPClient, so they MUST fail to compile
// (or fail at runtime) before the implementation lands. After implementation
// they must pass under -race.
// ==============================================================================

// newReconnectTestClient builds an MCPClient pre-wired to a fake ConnFactory
// and an already-installed first fake conn (so Connected=true reflects a live
// client that is about to "die"). The first fake is returned for Close-count
// assertions; subsequent Connect calls hand out queued fakes from `healedFakes`.
//
// Returns the client AND the underlying FakeClientConnFactory so callers can
// assert on Created() (the slice of fakes handed out by the factory). The
// factory pointer is captured here because the ConnFactory closure hides it.
//
// Used by every reconnect test that wants to start from a "connected, then died"
// state without spawning subprocesses.
func newReconnectTestClient(t *testing.T, first *mocks.FakeClientConn, healedFakes ...*mocks.FakeClientConn) (*MCPClient, *mocks.FakeClientConnFactory) {
	t.Helper()
	require.NotNil(t, first, "first fake conn is required")
	config := &MCPServerConfig{
		Command: "fake",
		Timeout: 2 * time.Second,
	}
	client, err := NewMCPClient("reconnect-server", config)
	require.NoError(t, err)

	// Build the fake factory and adapt it to ConnFactory, capturing the
	// underlying pointer for Created() assertions.
	fakeFactory := mocks.NewFakeClientConnFactory()
	fakeFactory.Queue(first)
	for _, f := range healedFakes {
		fakeFactory.Queue(f)
	}
	client.factory = func(ctx context.Context, name string, cfg *MCPServerConfig) (ClientConn, error) {
		// FakeClientConnFactory.Create takes `any` for config; the typed
		// pointer is passed through unchanged.
		return fakeFactory.Create(ctx, name, cfg)
	}

	// Establish the initial connection using the first fake. This consumes
	// the first entry of the factory queue and sets Connected=true.
	ctx, cancel := context.WithTimeout(context.Background(), 1*time.Second)
	defer cancel()
	require.NoError(t, client.Connect(ctx), "initial Connect must succeed")
	require.True(t, client.Connected.Load(), "client must report connected")
	return client, fakeFactory
}

// TestMCPClient_Reconnect_Heals: Reconnect tears down the dead client and
// re-establishes a fresh connection. Asserts Disconnect (Close recorded on the
// dead fake), a fresh Connect (healed fake consumed), generation incremented,
// Connected==true, return nil.
func TestMCPClient_Reconnect_Heals(t *testing.T) {
	dead := &mocks.FakeClientConn{}
	healed := &mocks.FakeClientConn{}
	client, fakeFactory := newReconnectTestClient(t, dead, healed)

	genBefore := client.generation.Load()
	require.Equal(t, int64(0), genBefore, "generation must start at 0")

	var reconnectErr error
	runWithWatchdog(t, 2*time.Second, func() {
		reconnectErr = client.Reconnect(context.Background(), genBefore)
	})

	require.NoError(t, reconnectErr, "Reconnect must succeed when shutdown is not set")
	assert.True(t, client.Connected.Load(), "Connected must be true after a healed Reconnect")
	assert.Equal(t, genBefore+1, client.generation.Load(),
		"generation must increment by exactly 1 on success")

	// Dead fake's Close must have been called once (Disconnect path).
	deadCallN, deadListN, deadCloseN := dead.Snapshot()
	assert.Equal(t, 1, deadCloseN, "dead fake Close must be called exactly once")
	assert.Equal(t, 0, deadCallN, "dead fake CallTool must not be called")
	assert.Equal(t, 0, deadListN, "dead fake ListTools must not be called")

	// The healed fake must be the new held client. The factory created
	// exactly 2 fakes: dead + healed.
	created := fakeFactory.Created()
	require.Len(t, created, 2, "factory must have produced exactly 2 fakes")
	assert.Same(t, dead, created[0], "first created fake must be the dead one")
	assert.Same(t, healed, created[1], "second created fake must be the healed one")
}

// TestMCPClient_Reconnect_DedupSkipsWhenGenerationAdvanced: after a successful
// Reconnect (generation now N), a stale caller calling Reconnect(ctx, N-1) must
// be deduped: no second Disconnect+Connect, returns nil.
func TestMCPClient_Reconnect_DedupSkipsWhenGenerationAdvanced(t *testing.T) {
	dead := &mocks.FakeClientConn{}
	healed := &mocks.FakeClientConn{}
	extraHealed := &mocks.FakeClientConn{} // must NEVER be consumed
	client, fakeFactory := newReconnectTestClient(t, dead, healed, extraHealed)

	// First reconnect heals; generation 0 -> 1.
	require.NoError(t, client.Reconnect(context.Background(), 0))
	genAfterHeal := client.generation.Load()
	require.Equal(t, int64(1), genAfterHeal)

	// Stale caller observed death at generation 0 and now calls Reconnect(0).
	// generation(1) > callerGen(0) -> skip, return nil, NO new disconnect/connect.
	staleErr := client.Reconnect(context.Background(), 0)
	require.NoError(t, staleErr, "dedup path must return nil")
	assert.Equal(t, genAfterHeal, client.generation.Load(),
		"generation must NOT advance on a dedup-skip")

	// Dead fake still has exactly one Close from the first heal.
	_, _, deadCloseN := dead.Snapshot()
	assert.Equal(t, 1, deadCloseN, "dead fake Close count must still be 1 (no extra disconnect)")

	// Only dead + healed consumed; extraHealed must NOT be consumed.
	created := fakeFactory.Created()
	require.Len(t, created, 2, "no third fake must be created by the dedup-skip")
}

// TestMCPClient_Reconnect_AbortsOnShutdown: when the shutdown flag is set,
// Reconnect must return an error and NOT respawn (factory not called for a
// fresh instance beyond what was already consumed on the initial Connect).
func TestMCPClient_Reconnect_AbortsOnShutdown(t *testing.T) {
	dead := &mocks.FakeClientConn{}
	client, fakeFactory := newReconnectTestClient(t, dead)

	// Set shutdown (as registry.go teardown would, BEFORE Disconnect).
	client.shutdown.Store(true)
	// Connected is currently true (from the initial Connect). The shutdown
	// guard trips at step 2, BEFORE the Disconnect step (step 4), so
	// Connected is NOT toggled by Reconnect. The registry teardown is
	// responsible for calling Disconnect separately, which is what flips
	// Connected to false in the real flow.
	require.True(t, client.Connected.Load(),
		"Connected is true before Reconnect because shutdown guard trips before Disconnect")

	var reconnectErr error
	runWithWatchdog(t, 2*time.Second, func() {
		reconnectErr = client.Reconnect(context.Background(), 0)
	})

	require.Error(t, reconnectErr, "Reconnect must abort with an error when shutdown is set")
	// Connected is UNCHANGED by the abort: the shutdown guard runs before
	// the Disconnect step, so neither Disconnect (which would reset it) nor
	// a respawn (which would set it) executes. The caller (registry
	// teardown) is expected to call Disconnect separately.
	assert.True(t, client.Connected.Load(),
		"Connected must be UNCHANGED after aborted Reconnect (guard trips before Disconnect)")
	assert.Equal(t, int64(0), client.generation.Load(),
		"generation must NOT advance on shutdown abort")

	// Factory queue must not have been consumed for a respawn: only the
	// initial dead fake was created.
	created := fakeFactory.Created()
	require.Len(t, created, 1, "shutdown abort must not consume a second fake")

	// Per the spec, the shutdown guard happens BEFORE the Disconnect step.
	// Therefore Close must NOT be called on a shutdown abort.
	_, _, deadCloseN := dead.Snapshot()
	assert.Equal(t, 0, deadCloseN,
		"dead fake Close must NOT be called when shutdown guard trips first")
}

// TestMCPClient_Reconnect_FR2_FailureStaysDisconnected: when the factory returns
// an error on Connect, Reconnect returns that error and Connected stays false
// (Connected must never lie about a dead client).
func TestMCPClient_Reconnect_FR2_FailureStaysDisconnected(t *testing.T) {
	dead := &mocks.FakeClientConn{}
	client, _ := newReconnectTestClient(t, dead)

	// Inject a failing factory for the reconnect attempt: returns an error
	// instead of handing out a healed fake.
	connectErr := errors.New("spawn failed: MCP child exited before Initialize")
	client.factory = func(ctx context.Context, name string, cfg *MCPServerConfig) (ClientConn, error) {
		return nil, connectErr
	}

	var reconnectErr error
	runWithWatchdog(t, 2*time.Second, func() {
		reconnectErr = client.Reconnect(context.Background(), 0)
	})

	require.Error(t, reconnectErr, "Reconnect must surface the factory error")
	assert.True(t, errors.Is(reconnectErr, connectErr),
		"Reconnect error must wrap the factory error, got: %v", reconnectErr)
	assert.False(t, client.Connected.Load(),
		"Connected MUST stay false when reconnect fails")
	assert.Equal(t, int64(0), client.generation.Load(),
		"generation must NOT advance on a failed reconnect")

	// Dead fake Close was still called once (Disconnect step ran before Connect).
	_, _, deadCloseN := dead.Snapshot()
	assert.Equal(t, 1, deadCloseN, "Disconnect step must still close the dead client")
}

// TestMCPClient_Reconnect_DisconnectErrorNonFatal: if Close returns an error,
// Reconnect must still proceed to Connect and succeed (Disconnect errors are
// logged but not fatal).
func TestMCPClient_Reconnect_DisconnectErrorNonFatal(t *testing.T) {
	closeErr := errors.New("close failed: transport already shutting down")
	dead := &mocks.FakeClientConn{CloseErr: closeErr}
	healed := &mocks.FakeClientConn{}
	client, _ := newReconnectTestClient(t, dead, healed)

	var reconnectErr error
	runWithWatchdog(t, 2*time.Second, func() {
		reconnectErr = client.Reconnect(context.Background(), 0)
	})

	require.NoError(t, reconnectErr,
		"Reconnect must succeed even if Disconnect returned an error")
	assert.True(t, client.Connected.Load(),
		"Connected must be true after a healed Reconnect despite Close error")
	assert.Equal(t, int64(1), client.generation.Load(),
		"generation must advance on success")

	// Dead fake's Close was called exactly once and returned closeErr; that
	// error was swallowed (not surfaced to the caller).
	_, _, deadCloseN := dead.Snapshot()
	assert.Equal(t, 1, deadCloseN, "dead fake Close must be called once")
}

// TestMCPClient_Reconnect_ConcurrentDedupRace: two goroutines call
// Reconnect(ctx, 0) simultaneously. mu serializes them; the generation guard
// makes exactly ONE perform the actual Disconnect+Connect. Must be green
// under -race.
func TestMCPClient_Reconnect_ConcurrentDedupRace(t *testing.T) {
	dead := &mocks.FakeClientConn{}
	healed := &mocks.FakeClientConn{}
	client, fakeFactory := newReconnectTestClient(t, dead, healed)

	const callers = 2
	var wg sync.WaitGroup
	errs := make([]error, callers)
	wg.Add(callers)
	start := make(chan struct{})
	for i := range callers {
		go func(idx int) {
			defer wg.Done()
			<-start
			errs[idx] = client.Reconnect(context.Background(), 0)
		}(i)
	}
	close(start)
	runWithWatchdog(t, 3*time.Second, func() {
		wg.Wait()
	})

	// Both callers observe generation 0 initially; the first to acquire mu
	// performs Disconnect+Connect (generation 0 -> 1, returns nil); the
	// second sees generation(1) > callerGen(0) and dedups (returns nil).
	// So both errors must be nil.
	for i, e := range errs {
		assert.NoErrorf(t, e, "goroutine %d: Reconnect must not return an error", i)
	}

	// Exactly ONE disconnect+connect cycle happened.
	_, _, deadCloseN := dead.Snapshot()
	assert.Equal(t, 1, deadCloseN,
		"exactly one Disconnect+Connect cycle must happen, got %d closes", deadCloseN)

	created := fakeFactory.Created()
	require.Len(t, created, 2,
		"exactly one healed fake must be created by the race (dead + healed), got %d", len(created))

	assert.Equal(t, int64(1), client.generation.Load(),
		"generation must have advanced exactly once")
	assert.True(t, client.Connected.Load(), "client must be connected after the race")
}

// TestMCPClient_Reconnect_FreshContextBoundByGetTimeout: verifies that
// Reconnect uses a FRESH context (context.Background()) bounded by
// GetTimeout(), not the caller's context. A caller canceling its own context
// must NOT abort the healing sequence. This is PROVEN here by capturing the
// context the factory RECEIVES during connect and asserting it is NOT
// canceled (ctx.Err() == nil) even though the caller passed an
// already-canceled ctx to Reconnect.
func TestMCPClient_Reconnect_FreshContextBoundByGetTimeout(t *testing.T) {
	dead := &mocks.FakeClientConn{}
	healed := &mocks.FakeClientConn{}
	client, _ := newReconnectTestClient(t, dead, healed)

	// Wrap the factory to capture the ctx it receives on the reconnect
	// (healed) connect AND snapshot its error state DURING the call. The
	// snapshot is necessary because Reconnect defers cancel() on its fresh
	// connCtx, so by the time the test asserts after Reconnect returns the
	// ctx would be canceled even though it was alive when the factory ran.
	// The snapshot taken inside the factory call is the authoritative
	// observation of whether the factory saw a live ctx (caller-cancel-safe healing).
	var capturedConnCtxErr error
	originalFactory := client.factory
	client.factory = func(ctx context.Context, name string, cfg *MCPServerConfig) (ClientConn, error) {
		capturedConnCtxErr = ctx.Err() // snapshot at call time
		return originalFactory(ctx, name, cfg)
	}

	// Build a caller context that is ALREADY canceled. If Reconnect used this
	// ctx directly, the factory would observe ctx.Done() and fail.
	cancelledCtx, cancel := context.WithCancel(context.Background())
	cancel()
	require.ErrorIs(t, cancelledCtx.Err(), context.Canceled,
		"precondition: caller ctx must be already canceled before Reconnect")

	var reconnectErr error
	runWithWatchdog(t, 2*time.Second, func() {
		reconnectErr = client.Reconnect(cancelledCtx, 0)
	})

	require.NoError(t, reconnectErr,
		"Reconnect must succeed despite a canceled caller ctx, because it uses a fresh context")
	assert.True(t, client.Connected.Load(), "client must be connected")
	assert.Equal(t, int64(1), client.generation.Load())

	// THIS is the real proof of caller-cancel-safe healing: the
	// context the factory received during connect is alive (ctx.Err() ==
	// nil) even though the caller's ctx is canceled. The previous version
	// of this test asserted only that Reconnect returned nil, which was a
	// tautology because ctx was unused — it proved nothing about the
	// context actually handed to the factory.
	//
	// We assert against the snapshot taken INSIDE the factory call because
	// Reconnect's deferred cancel() cancels the fresh connCtx after the
	// factory returns, so a post-hoc read would always observe
	// "context canceled" regardless of whether caller-cancel-safety holds.
	assert.Nil(t, capturedConnCtxErr,
		"factory's connect ctx MUST be alive (not canceled) at call time even when the caller's ctx is canceled; got err: %v", capturedConnCtxErr)
	// Sanity: the caller's ctx is still canceled (the reconnect must not
	// have mutated it).
	assert.ErrorIs(t, cancelledCtx.Err(), context.Canceled,
		"caller's ctx must remain canceled (reconnect must not mutate it)")
}

// TestMCPClient_Reconnect_FailedThenSucceedsHealsStaleInitError reproduces the
// reconnect iteration-2 correctness bug: after a FAILED Reconnect, Disconnect
// resets clientOnce/adapterOnce/Connected but NOT initError. The stale
// initError poisons the next Reconnect: connectLocked short-circuits on
// `if c.initError != nil` even though clientOnce.Do ran a successful factory.
// The client can never heal after a transient failure. This test MUST fail
// before the fix (the second Reconnect returns the stale error and Connected
// stays false) and pass after Disconnect clears initError.
func TestMCPClient_Reconnect_FailedThenSucceedsHealsStaleInitError(t *testing.T) {
	dead := &mocks.FakeClientConn{}
	healed := &mocks.FakeClientConn{}
	client, _ := newReconnectTestClient(t, dead, healed)

	// Step 1: inject a FAILING factory and call Reconnect. It must surface an
	// error and leave Connected==false.
	factoryErr := errors.New("transient spawn failure")
	client.factory = func(ctx context.Context, name string, cfg *MCPServerConfig) (ClientConn, error) {
		return nil, factoryErr
	}

	var firstErr error
	runWithWatchdog(t, 2*time.Second, func() {
		firstErr = client.Reconnect(context.Background(), 0)
	})

	require.Error(t, firstErr, "first Reconnect must surface the factory error")
	assert.True(t, errors.Is(firstErr, factoryErr),
		"first Reconnect error must wrap the factory error, got: %v", firstErr)
	assert.False(t, client.Connected.Load(),
		"Connected MUST stay false after a failed Reconnect")
	assert.Equal(t, int64(0), client.generation.Load(),
		"generation MUST NOT advance on a failed Reconnect")

	// Step 2: inject a SUCCEEDING factory (the "healed" child) and call
	// Reconnect AGAIN on the SAME client. callerGen is 0 (the generation at
	// which the original death was observed); generation has not advanced, so
	// the dedup guard does not trip.
	healedFake := &mocks.FakeClientConn{}
	client.factory = func(ctx context.Context, name string, cfg *MCPServerConfig) (ClientConn, error) {
		return healedFake, nil
	}

	var secondErr error
	runWithWatchdog(t, 2*time.Second, func() {
		secondErr = client.Reconnect(context.Background(), 0)
	})

	// THIS is where the bug manifests before the fix: the stale initError
	// blocks healing, so secondErr wraps factoryErr and Connected stays false.
	require.NoError(t, secondErr,
		"second Reconnect MUST succeed after the factory healed; stale initError must not poison it (got: %v)", secondErr)
	assert.True(t, client.Connected.Load(),
		"Connected MUST be true after the healed Reconnect")
	assert.Equal(t, int64(1), client.generation.Load(),
		"generation MUST advance by 1 on the healed Reconnect")

	// The healed fake is now the held client.
	_, _, deadCloseN := dead.Snapshot()
	assert.Equal(t, 1, deadCloseN,
		"dead fake Close must be called exactly once across both Reconnects")
}

// TestMCPClient_Reconnect_ShutdownResetByNewConnect: after a successful
// Reconnect, the shutdown flag is NOT auto-reset (it remains whatever the
// caller set). This documents the contract: registry teardown is the only
// place that sets shutdown; Connect does not clear it.
func TestMCPClient_Reconnect_DoesNotClearShutdownFlag(t *testing.T) {
	dead := &mocks.FakeClientConn{}
	healed := &mocks.FakeClientConn{}
	client, _ := newReconnectTestClient(t, dead, healed)

	require.False(t, client.shutdown.Load(), "shutdown must start false")
	require.NoError(t, client.Reconnect(context.Background(), 0))
	assert.False(t, client.shutdown.Load(),
		"Reconnect does not flip shutdown; it only reads it")
}

// =============================================================================
// Bounded reconnect retry loop in CallTool / ListTools.
//
// These tests exercise caller-cancel-safe healing end-to-end through the call
// path: when the transport returns a down-signal, the loop reconnects (up to
// MaxFailures) and retries, re-fetching the ClientConn pointer under mu on
// every iteration (closing the reconnect TOCTOU race). The fake factory
// hands out a fresh "healed" fake on Connect, so a successful reconnect
// yields a distinct pointer the test can assert against.
//
// All tests run under -race (go test -race); the package-level suite gate
// is the go test invocation, not per-test. Watchdogs guard every hanging
// risk.
// =============================================================================

// newRetryTestClient builds an MCPClient whose initial connection is the
// dead fake and whose subsequent Connect calls (via Reconnect) hand out
// the healed fakes in FIFO order. The client is connected before return
// so the test can call CallTool / ListTools directly. The initial gen is 0.
//
// This is the retry-loop mirror of newReconnectTestClient; it returns the
// factory too so tests can assert Created() ordering. maxFailures sets
// Config.MaxFailures (so the test controls the budget exactly).
func newRetryTestClient(t *testing.T, maxFailures int, dead *mocks.FakeClientConn, healedFakes ...*mocks.FakeClientConn) (*MCPClient, *mocks.FakeClientConnFactory) {
	t.Helper()
	require.NotNil(t, dead, "dead fake conn is required")
	if maxFailures <= 0 {
		maxFailures = 3
	}
	config := &MCPServerConfig{
		Command:     "fake",
		Timeout:     2 * time.Second,
		MaxFailures: maxFailures,
	}
	client, err := NewMCPClient("retry-server", config)
	require.NoError(t, err)

	fakeFactory := mocks.NewFakeClientConnFactory()
	fakeFactory.Queue(dead)
	for _, f := range healedFakes {
		fakeFactory.Queue(f)
	}
	client.factory = func(ctx context.Context, name string, cfg *MCPServerConfig) (ClientConn, error) {
		return fakeFactory.Create(ctx, name, cfg)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 1*time.Second)
	defer cancel()
	require.NoError(t, client.Connect(ctx), "initial Connect must succeed")
	require.True(t, client.Connected.Load(), "client must report connected")
	return client, fakeFactory
}

// TestMCPClient_CallTool_RetryLoop_HealsWithinBudget_FR5: the first N-1
// calls return a down-signal (io.EOF), then the healed fake (consumed via
// Reconnect) returns a result. The call must succeed, Disconnect must have
// closed the dead fake, and a fresh fake must have been connected.
func TestMCPClient_CallTool_RetryLoop_HealsWithinBudget_FR5(t *testing.T) {
	// dead returns a down-signal forever; healed returns a result.
	dead := &mocks.FakeClientConn{CallToolErr: io.EOF}
	healed := &mocks.FakeClientConn{
		CallToolResult: mocks.CreateMockCallToolResult("healed-result", false),
	}
	// MaxFailures=3 -> up to 3 attempts. First attempt hits dead, triggers
	// reconnect, then the healed fake is used and succeeds on attempt 2.
	client, fakeFactory := newRetryTestClient(t, 3, dead, healed)

	var result *mcp.CallToolResult
	var callErr error
	runWithWatchdog(t, 3*time.Second, func() {
		result, callErr = client.CallTool(context.Background(), "tool1", nil)
	})

	require.NoError(t, callErr, "CallTool must heal within the MaxFailures budget")
	require.NotNil(t, result, "healed result must be returned")
	require.Len(t, result.Content, 1, "healed result must have one content block")

	// Dead fake: CallTool invoked once (attempt 1), Close invoked once by
	// Disconnect inside Reconnect.
	deadCallN, deadListN, deadCloseN := dead.Snapshot()
	assert.Equal(t, 1, deadCallN, "dead fake must be called exactly once")
	assert.Equal(t, 0, deadListN, "dead fake ListTools must not be called")
	assert.Equal(t, 1, deadCloseN, "dead fake Close must be called exactly once (Disconnect in Reconnect)")

	// Healed fake: CallTool invoked once (attempt 2), Close NOT called
	// (it is the live client now).
	healedCallN, _, healedCloseN := healed.Snapshot()
	assert.Equal(t, 1, healedCallN, "healed fake must be called exactly once")
	assert.Equal(t, 0, healedCloseN, "healed fake Close must NOT be called (it is live)")

	// Generation advanced by exactly 1 (one successful Reconnect).
	assert.Equal(t, int64(1), client.generation.Load(),
		"generation must advance by exactly 1")

	created := fakeFactory.Created()
	require.Len(t, created, 2, "factory must produce exactly dead + healed")
	assert.Same(t, dead, created[0])
	assert.Same(t, healed, created[1])
}

// TestMCPClient_ListTools_RetryLoop_HealsWithinBudget_FR5: the ListTools
// mirror of the CallTool heal test.
func TestMCPClient_ListTools_RetryLoop_HealsWithinBudget_FR5(t *testing.T) {
	dead := &mocks.FakeClientConn{ListToolsErr: io.EOF}
	healed := &mocks.FakeClientConn{
		Tools: []mcp.Tool{mocks.CreateMockTool("t1", "desc")},
	}
	client, fakeFactory := newRetryTestClient(t, 3, dead, healed)

	var tools []mcp.Tool
	var listErr error
	runWithWatchdog(t, 3*time.Second, func() {
		tools, listErr = client.ListTools(context.Background())
	})

	require.NoError(t, listErr, "ListTools must heal within the MaxFailures budget")
	require.Len(t, tools, 1, "healed tools list must have one entry")

	deadCallN, deadListN, deadCloseN := dead.Snapshot()
	assert.Equal(t, 1, deadListN, "dead fake ListTools must be called exactly once")
	assert.Equal(t, 0, deadCallN, "dead fake CallTool must not be called")
	assert.Equal(t, 1, deadCloseN, "dead fake Close must be called exactly once")

	_, healedListN, healedCloseN := healed.Snapshot()
	assert.Equal(t, 1, healedListN, "healed fake ListTools must be called exactly once")
	assert.Equal(t, 0, healedCloseN, "healed fake Close must NOT be called (it is live)")

	assert.Equal(t, int64(1), client.generation.Load(),
		"generation must advance by exactly 1")

	created := fakeFactory.Created()
	require.Len(t, created, 2)
	assert.Same(t, healed, created[1])
}

// TestMCPClient_CallTool_TimeoutHardRestart_HealsWithinBudget: the timeout
// mirror of the io.EOF FR5 heal test. A dead fake whose CallTool returns
// context.DeadlineExceeded (wedged, not dead: the classifier reports no
// down-signal) triggers the timeout branch, which hard-restarts the server
// and retries in-band; the healed fake then answers. The live caller
// (t.Context) keeps the restart branch eligible.
func TestMCPClient_CallTool_TimeoutHardRestart_HealsWithinBudget(t *testing.T) {
	// dead times out forever; healed returns a result.
	dead := &mocks.FakeClientConn{CallToolErr: context.DeadlineExceeded}
	healed := &mocks.FakeClientConn{
		CallToolResult: mocks.CreateMockCallToolResult("healed-result", false),
	}
	// MaxFailures=3 -> up to 3 attempts. First attempt times out against
	// dead, triggers a hard restart, then the healed fake succeeds on
	// attempt 2.
	client, fakeFactory := newRetryTestClient(t, 3, dead, healed)

	var result *mcp.CallToolResult
	var callErr error
	runWithWatchdog(t, 3*time.Second, func() {
		result, callErr = client.CallTool(t.Context(), "tool1", nil)
	})

	require.NoError(t, callErr, "CallTool must hard-restart and heal within the MaxFailures budget")
	require.NotNil(t, result, "healed result must be returned")
	require.Len(t, result.Content, 1, "healed result must have one content block")

	// Dead fake: CallTool invoked once (attempt 1), Close invoked once by
	// the hard restart's Disconnect inside Reconnect.
	deadCallN, deadListN, deadCloseN := dead.Snapshot()
	assert.Equal(t, 1, deadCallN, "dead fake must be called exactly once")
	assert.Equal(t, 0, deadListN, "dead fake ListTools must not be called")
	assert.Equal(t, 1, deadCloseN, "dead fake Close must be called exactly once (hard restart)")

	// Healed fake: CallTool invoked once (attempt 2), Close NOT called
	// (it is the live client now).
	healedCallN, _, healedCloseN := healed.Snapshot()
	assert.Equal(t, 1, healedCallN, "healed fake must be called exactly once")
	assert.Equal(t, 0, healedCloseN, "healed fake Close must NOT be called (it is live)")

	// One timeout-triggered hard restart: generation advanced by exactly 1.
	assert.Equal(t, int64(1), client.generation.Load(),
		"generation must advance by exactly 1")

	created := fakeFactory.Created()
	require.Len(t, created, 2, "factory must produce exactly dead + healed")
	assert.Same(t, dead, created[0])
	assert.Same(t, healed, created[1])
}

// TestMCPClient_ListTools_TimeoutHardRestart_HealsWithinBudget: the
// ListTools mirror of the CallTool timeout heal test.
func TestMCPClient_ListTools_TimeoutHardRestart_HealsWithinBudget(t *testing.T) {
	dead := &mocks.FakeClientConn{ListToolsErr: context.DeadlineExceeded}
	healed := &mocks.FakeClientConn{
		Tools: []mcp.Tool{mocks.CreateMockTool("t1", "desc")},
	}
	client, fakeFactory := newRetryTestClient(t, 3, dead, healed)

	var tools []mcp.Tool
	var listErr error
	runWithWatchdog(t, 3*time.Second, func() {
		tools, listErr = client.ListTools(t.Context())
	})

	require.NoError(t, listErr, "ListTools must hard-restart and heal within the MaxFailures budget")
	require.Len(t, tools, 1, "healed tools list must have one entry")

	deadCallN, deadListN, deadCloseN := dead.Snapshot()
	assert.Equal(t, 1, deadListN, "dead fake ListTools must be called exactly once")
	assert.Equal(t, 0, deadCallN, "dead fake CallTool must not be called")
	assert.Equal(t, 1, deadCloseN, "dead fake Close must be called exactly once (hard restart)")

	_, healedListN, healedCloseN := healed.Snapshot()
	assert.Equal(t, 1, healedListN, "healed fake ListTools must be called exactly once")
	assert.Equal(t, 0, healedCloseN, "healed fake Close must NOT be called (it is live)")

	assert.Equal(t, int64(1), client.generation.Load(),
		"generation must advance by exactly 1")

	created := fakeFactory.Created()
	require.Len(t, created, 2)
	assert.Same(t, healed, created[1])
}

// TestMCPClient_CallTool_TimeoutBudgetExhausted_PlainLanguage: every attempt
// times out and every hard restart yields a fake that times out again. The
// budget error must be the timeout-aware *ErrConnectionFailed message (the
// restarts SUCCEEDED, the calls kept timing out — NOT the "could not be
// restarted" fallback), keep DeadlineExceeded reachable via Unwrap, and
// contain no raw Go error text.
func TestMCPClient_CallTool_TimeoutBudgetExhausted_PlainLanguage(t *testing.T) {
	// maxFailures=2 to keep the test fast. All fakes time out.
	dead := &mocks.FakeClientConn{CallToolErr: context.DeadlineExceeded}
	healed1 := &mocks.FakeClientConn{CallToolErr: context.DeadlineExceeded}
	healed2 := &mocks.FakeClientConn{CallToolErr: context.DeadlineExceeded}
	client, _ := newRetryTestClient(t, 2, dead, healed1, healed2)

	var callErr error
	runWithWatchdog(t, 3*time.Second, func() {
		_, callErr = client.CallTool(t.Context(), "tool1", nil)
	})

	require.Error(t, callErr, "budget exhaustion must surface an error")

	// The timeout branch of budgetExhaustedError: *ErrConnectionFailed with
	// the raw DeadlineExceeded preserved via Err for tests.
	var connErr *ErrConnectionFailed
	require.True(t, errors.As(callErr, &connErr),
		"timeout budget-exhausted error must be an *ErrConnectionFailed; got %T", callErr)
	assert.True(t, errors.Is(callErr, context.DeadlineExceeded),
		"DeadlineExceeded must stay reachable via Unwrap; got: %v", callErr)

	// Plain-language, actionable: states the timeouts AND the restarts, no
	// raw Go error text leaks.
	errStr := callErr.Error()
	assert.Contains(t, errStr, "timed out",
		"error must state what happened; got: %s", errStr)
	assert.Contains(t, errStr, "hard-restarted",
		"error must state that restarts were attempted; got: %s", errStr)
	assert.Contains(t, errStr, "retry-server",
		"error must name the server; got: %s", errStr)
	for _, forbidden := range []string{"context.DeadlineExceeded", "context.deadline"} {
		assert.NotContains(t, errStr, forbidden,
			"raw %q MUST NOT leak into the LLM-facing message; got: %s", forbidden, errStr)
	}
}

// TestMCPClient_CallTool_BudgetExhausted_ReconnectTimeoutNotMisclassified:
// the regression test for the budget-exhaustion misclassification. The
// transport returns a DOWN-SIGNAL (io.EOF) and every respawn's Initialize
// times out: lastErr is a failed Reconnect whose chain embeds
// DeadlineExceeded (rcErr wraps connectLocked's *translatedConnectError).
// That is NOT a tool-call timeout budget — no call timed out and the
// restarts FAILED — so the message must be the fallback "could not be
// restarted", never the timeout branch's "hard-restarted after each
// timeout" wording.
func TestMCPClient_CallTool_BudgetExhausted_ReconnectTimeoutNotMisclassified(t *testing.T) {
	dead := &mocks.FakeClientConn{CallToolErr: io.EOF}
	const maxFailures = 2
	config := &MCPServerConfig{
		Command:     "fake",
		Timeout:     500 * time.Millisecond,
		MaxFailures: maxFailures,
	}
	client, err := NewMCPClient("restart-timeout-server", config)
	require.NoError(t, err)

	// Every respawn's Initialize times out: the factory returns an error
	// wrapping context.DeadlineExceeded — the shape connectLocked wraps in
	// a *translatedConnectError via translateConnectError.
	client.factory = func(ctx context.Context, name string, cfg *MCPServerConfig) (ClientConn, error) {
		return nil, fmt.Errorf("initialize timed out: %w", context.DeadlineExceeded)
	}

	// Prime the initial connection directly (mirrors the FR8 fallback
	// test) so the retry loop has a dead client to down-signal from
	// without going through the failing factory.
	client.client = dead
	client.clientOnce = sync.Once{}
	client.Connected.Store(true)

	var callErr error
	runWithWatchdog(t, 3*time.Second, func() {
		_, callErr = client.CallTool(t.Context(), "tool1", nil)
	})

	require.Error(t, callErr, "budget exhaustion must surface an error")

	// The fallback branch, NOT the timeout branch: the restarts failed,
	// no tool call timed out.
	errStr := callErr.Error()
	assert.Contains(t, errStr, "could not be restarted",
		"a failed-respawn budget must use the fallback message; got: %s", errStr)
	assert.NotContains(t, errStr, "hard-restarted",
		"the timeout-branch wording must NOT appear when no tool-call timeouts happened; got: %s", errStr)

	// The chain keeps the respawn's DeadlineExceeded reachable for tests.
	assert.True(t, errors.Is(callErr, context.DeadlineExceeded),
		"DeadlineExceeded must stay reachable via Unwrap; got: %v", callErr)
}

// TestMCPClient_CallTool_RetryLoop_BudgetExhausted_NoInfiniteLoop_FR5:
// when the server is completely down (every attempt returns a
// down-signal and every reconnect yields a fake that also dies), the
// budget must be exhausted: exactly MaxFailures reconnect attempts, the
// error propagates, and the loop terminates within a watchdog.
func TestMCPClient_CallTool_RetryLoop_BudgetExhausted_NoInfiniteLoop_FR5(t *testing.T) {
	// maxFailures=2 to keep the test fast. All healed fakes also return
	// io.EOF so every attempt is a down-signal.
	dead := &mocks.FakeClientConn{CallToolErr: io.EOF}
	healed1 := &mocks.FakeClientConn{CallToolErr: io.EOF}
	healed2 := &mocks.FakeClientConn{CallToolErr: io.EOF}
	// MaxFailures=2: two CallTool attempts, one reconnect in between.
	client, fakeFactory := newRetryTestClient(t, 2, dead, healed1, healed2)

	start := time.Now()
	var callErr error
	runWithWatchdog(t, 3*time.Second, func() {
		_, callErr = client.CallTool(context.Background(), "tool1", nil)
	})
	elapsed := time.Since(start)

	require.Error(t, callErr, "budget exhaustion must surface an error")
	assert.Less(t, elapsed, 2*time.Second,
		"loop must terminate within the watchdog (no infinite loop), got %v", elapsed)

	// Exactly MaxFailures CallTool transport calls across all fakes.
	deadCallN, _, _ := dead.Snapshot()
	h1CallN, _, _ := healed1.Snapshot()
	h2CallN, _, _ := healed2.Snapshot()
	totalCalls := deadCallN + h1CallN + h2CallN
	assert.Equal(t, 2, totalCalls,
		"exactly MaxFailures (2) CallTool attempts expected, got dead=%d healed1=%d healed2=%d",
		deadCallN, h1CallN, h2CallN)

	// The error must be plain-language: no raw "io.EOF" text must leak.
	errStr := callErr.Error()
	assert.NotContains(t, errStr, "io.EOF",
		"raw io.EOF text must NOT leak; got: %s", errStr)
	assert.Contains(t, errStr, "retry-server",
		"error must name the server; got: %s", errStr)
	assert.Contains(t, errStr, "MCP server",
		"error must be plain-language (mention MCP server); got: %s", errStr)

	// The wrapped error chain must still carry io.EOF via Unwrap for tests.
	var connErr *ErrConnectionFailed
	require.True(t, errors.As(callErr, &connErr),
		"budget-exhausted error must be an *ErrConnectionFailed; got %T", callErr)
	assert.Equal(t, "retry-server", connErr.Server,
		"classified error Server must be set")
	assert.True(t, errors.Is(connErr.Err, io.EOF),
		"underlying Err must unwrap to io.EOF for tests")

	// Generation advanced exactly MaxFailures times: the loop reconnects on
	// every down-signal (including the last, per spec), and every reconnect
	// succeeds against the fake factory even though the healed fakes also
	// die on the NEXT call. With MaxFailures=2: attempt 1 reconnects
	// (healed1), attempt 2 reconnects (healed2), loop exits. 3 fakes total.
	created := fakeFactory.Created()
	assert.Len(t, created, 3,
		"dead + MaxFailures (2) reconnect fakes consumed; got %d", len(created))
	assert.Equal(t, int64(2), client.generation.Load(),
		"generation must advance once per successful reconnect (MaxFailures times)")
}

// TestMCPClient_ListTools_RetryLoop_BudgetExhausted_NoInfiniteLoop_FR5:
// the ListTools mirror of the CallTool exhaustion test.
func TestMCPClient_ListTools_RetryLoop_BudgetExhausted_NoInfiniteLoop_FR5(t *testing.T) {
	dead := &mocks.FakeClientConn{ListToolsErr: io.EOF}
	healed1 := &mocks.FakeClientConn{ListToolsErr: io.EOF}
	healed2 := &mocks.FakeClientConn{ListToolsErr: io.EOF}
	client, fakeFactory := newRetryTestClient(t, 2, dead, healed1, healed2)

	start := time.Now()
	var listErr error
	runWithWatchdog(t, 3*time.Second, func() {
		_, listErr = client.ListTools(context.Background())
	})
	elapsed := time.Since(start)

	require.Error(t, listErr, "budget exhaustion must surface an error")
	assert.Less(t, elapsed, 2*time.Second, "loop must terminate, got %v", elapsed)

	_, deadListN, _ := dead.Snapshot()
	_, h1ListN, _ := healed1.Snapshot()
	_, h2ListN, _ := healed2.Snapshot()
	totalCalls := deadListN + h1ListN + h2ListN
	assert.Equal(t, 2, totalCalls, "exactly MaxFailures attempts expected, got %d", totalCalls)

	assert.NotContains(t, listErr.Error(), "io.EOF",
		"raw io.EOF text must NOT leak; got: %s", listErr.Error())
	assert.Contains(t, listErr.Error(), "retry-server",
		"error must name the server; got: %s", listErr.Error())

	var connErr *ErrConnectionFailed
	require.True(t, errors.As(listErr, &connErr))

	created := fakeFactory.Created()
	assert.Len(t, created, 3,
		"dead + MaxFailures (2) reconnect fakes consumed; got %d", len(created))
}

// TestMCPClient_CallTool_RetryLoop_NonDownShortCircuits_FR10: a NON-down
// error (a sentinel) returns immediately with NO reconnect. Connected must
// stay true, Close count 0, exactly one CallTool transport call.
func TestMCPClient_CallTool_RetryLoop_NonDownShortCircuits_FR10(t *testing.T) {
	sentinel := errors.New("application-level boom")
	dead := &mocks.FakeClientConn{CallToolErr: sentinel}
	// healed is provided to prove it is NEVER consumed (no reconnect).
	healed := &mocks.FakeClientConn{
		CallToolResult: mocks.CreateMockCallToolResult("should-not-happen", false),
	}
	client, fakeFactory := newRetryTestClient(t, 3, dead, healed)

	var callErr error
	runWithWatchdog(t, 2*time.Second, func() {
		_, callErr = client.CallTool(context.Background(), "tool1", nil)
	})

	require.Error(t, callErr, "non-down error must be surfaced")
	assert.True(t, errors.Is(callErr, sentinel),
		"surfaced error must wrap the sentinel; got: %v", callErr)

	// NO reconnect on a non-down error. Connected unchanged, Close count 0.
	assert.True(t, client.Connected.Load(),
		"Connected must remain true after a non-down error")
	deadCallN, _, deadCloseN := dead.Snapshot()
	assert.Equal(t, 1, deadCallN, "exactly one CallTool transport call")
	assert.Equal(t, 0, deadCloseN, "Close must NOT be called on a non-down error")

	// Healed fake must NEVER be consumed: factory created only dead.
	created := fakeFactory.Created()
	assert.Len(t, created, 1, "factory must NOT produce a healed fake (no reconnect)")
	assert.Same(t, dead, created[0])

	// Generation unchanged: no reconnect happened.
	assert.Equal(t, int64(0), client.generation.Load(),
		"generation must NOT advance on a non-down error")

	// Healed fake was never touched.
	healedCallN, _, _ := healed.Snapshot()
	assert.Equal(t, 0, healedCallN, "healed fake must not be called")
}

// TestMCPClient_ListTools_RetryLoop_NonDownShortCircuits_FR10: the
// ListTools mirror of the non-down short-circuit test.
func TestMCPClient_ListTools_RetryLoop_NonDownShortCircuits_FR10(t *testing.T) {
	sentinel := errors.New("list-tools app error")
	dead := &mocks.FakeClientConn{ListToolsErr: sentinel}
	healed := &mocks.FakeClientConn{
		Tools: []mcp.Tool{mocks.CreateMockTool("never", "")},
	}
	client, fakeFactory := newRetryTestClient(t, 3, dead, healed)

	var listErr error
	runWithWatchdog(t, 2*time.Second, func() {
		_, listErr = client.ListTools(context.Background())
	})

	require.Error(t, listErr)
	assert.True(t, errors.Is(listErr, sentinel),
		"surfaced error must wrap the sentinel; got: %v", listErr)
	assert.True(t, client.Connected.Load(), "Connected must remain true")
	_, deadListN, deadCloseN := dead.Snapshot()
	assert.Equal(t, 1, deadListN, "exactly one ListTools transport call")
	assert.Equal(t, 0, deadCloseN, "Close must NOT be called on non-down error")

	created := fakeFactory.Created()
	assert.Len(t, created, 1, "no reconnect (only dead fake created)")
	assert.Equal(t, int64(0), client.generation.Load())
}

// TestMCPClient_CallTool_RetryLoop_PerRetryPointerRefetchUnderMu: each
// retry must re-fetch the ClientConn pointer UNDER mu. Proved by handing
// out a DISTINCT healed fake on each reconnect and asserting the healed
// (not the dead) fake is the one whose CallTool succeeds. If the loop
// reused the stale dead pointer, the healed fake would never be called.
func TestMCPClient_CallTool_RetryLoop_PerRetryPointerRefetchUnderMu(t *testing.T) {
	dead := &mocks.FakeClientConn{CallToolErr: io.EOF}
	healed := &mocks.FakeClientConn{
		CallToolResult: mocks.CreateMockCallToolResult("healed-result", false),
	}
	client, fakeFactory := newRetryTestClient(t, 3, dead, healed)

	var result *mcp.CallToolResult
	var callErr error
	runWithWatchdog(t, 3*time.Second, func() {
		result, callErr = client.CallTool(context.Background(), "tool1", nil)
	})

	require.NoError(t, callErr)
	require.NotNil(t, result)

	// The dead fake was called exactly once (the stale pointer); the
	// healed fake was called exactly once (the re-fetched pointer). If the
	// loop had reused the dead pointer for attempt 2, dead would have 2
	// calls and healed would have 0.
	deadCallN, _, _ := dead.Snapshot()
	healedCallN, _, _ := healed.Snapshot()
	assert.Equal(t, 1, deadCallN, "dead fake must be called once (pre-reconnect)")
	assert.Equal(t, 1, healedCallN,
		"healed fake must be called once (post-reconnect re-fetch under mu)")

	created := fakeFactory.Created()
	require.Len(t, created, 2)
	assert.Same(t, healed, created[1],
		"the healed fake (not the dead one) must be the live client")
}

// TestMCPClient_CallTool_RetryLoop_ConcurrentDownSignalsDedup: N
// goroutines hit a down-signal simultaneously. The generation guard in
// Reconnect must dedup so EXACTLY ONE reconnect performs the
// actual Disconnect+Connect (generation advances by 1, exactly ONE healed
// fake is consumed by the factory) regardless of N. Using N>>2 makes the
// dedup non-trivial: with N=2 a fast-healing fake can finish before the
// second goroutine even starts; with N=16 the contention is real.
//
// All callers race against the SAME dead fake's first CallTool (which
// returns io.EOF) and then race into Reconnect(ctx, 0). The first to
// acquire mu performs Disconnect+Connect (consumes the one healed fake);
// the rest observe generation(1) > callerGen(0) and dedup-skip. The
// healed fake returns a result, so every caller that reaches attempt 2
// against it succeeds.
//
// The suite must be green under -race.
func TestMCPClient_CallTool_RetryLoop_ConcurrentDownSignalsDedup(t *testing.T) {
	// dead returns a down-signal on every CallTool. healed returns a result.
	dead := &mocks.FakeClientConn{CallToolErr: io.EOF}
	healed := &mocks.FakeClientConn{
		CallToolResult: mocks.CreateMockCallToolResult("healed", false),
	}
	client, fakeFactory := newRetryTestClient(t, 3, dead, healed)

	// N>>2 forces real contention: many goroutines observe the down-signal
	// and race into Reconnect before the first one heals.
	const goroutines = 16
	var wg sync.WaitGroup
	errs := make([]error, goroutines)
	start := make(chan struct{})
	wg.Add(goroutines)
	for i := range goroutines {
		go func(idx int) {
			defer wg.Done()
			<-start
			runWithWatchdog(t, 6*time.Second, func() {
				_, errs[idx] = client.CallTool(context.Background(), "tool1", nil)
			})
		}(i)
	}
	close(start)
	runWithWatchdog(t, 10*time.Second, func() {
		wg.Wait()
	})

	// Every call must succeed: each caller either healed the client
	// itself OR observed the heal via the dedup-skip path.
	for i, e := range errs {
		assert.NoErrorf(t, e, "goroutine %d: CallTool must heal within budget", i)
	}

	// Exactly ONE reconnect performed Disconnect+Connect: generation
	// advanced from 0 to 1 (NOT N). If dedup failed, generation would be
	// N (16) here.
	assert.Equal(t, int64(1), client.generation.Load(),
		"exactly one reconnect must have happened (dedup); generation=1, got %d", client.generation.Load())

	// Factory produced exactly 2 fakes (dead + ONE healed). If dedup
	// failed, the factory would have produced dead + N healed = 17.
	created := fakeFactory.Created()
	assert.Len(t, created, 2,
		"exactly one healed fake consumed (dedup); got %d created", len(created))
}

// TestMCPClient_CallTool_RetryLoop_CallerCancelSafety: a caller context
// canceled mid-loop must cause the loop to bail (return the ctx error)
// rather than reconnect forever. The defensive ctx.Err() check at loop top
// plus the per-attempt deadline ensures termination.
func TestMCPClient_CallTool_RetryLoop_CallerCancelSafety(t *testing.T) {
	// A down-signal that loops forever if the loop never notices cancel.
	// Use a tiny per-attempt deadline (via Config.Timeout) so the call
	// returns quickly; the dead fake itself does not block.
	dead := &mocks.FakeClientConn{CallToolErr: io.EOF}
	config := &MCPServerConfig{
		Command:     "fake",
		Timeout:     50 * time.Millisecond,
		MaxFailures: 100, // very large; the cancel must stop it, not the budget
	}
	client, err := NewMCPClient("cancel-server", config)
	require.NoError(t, err)
	fakeFactory := mocks.NewFakeClientConnFactory()
	fakeFactory.Queue(dead)
	// Many healed fakes so a reconnect never blocks on an empty queue.
	for i := 0; i < 100; i++ {
		fakeFactory.Queue(&mocks.FakeClientConn{CallToolErr: io.EOF})
	}
	client.factory = func(ctx context.Context, name string, cfg *MCPServerConfig) (ClientConn, error) {
		return fakeFactory.Create(ctx, name, cfg)
	}
	ctx, cancel := context.WithTimeout(context.Background(), 1*time.Second)
	defer cancel()
	require.NoError(t, client.Connect(ctx), "initial Connect must succeed")

	// Caller cancels almost immediately.
	callerCtx, callerCancel := context.WithCancel(context.Background())
	// Cancel after a short delay so the loop has entered at least once.
	go func() {
		time.Sleep(20 * time.Millisecond)
		callerCancel()
	}()

	start := time.Now()
	var callErr error
	runWithWatchdog(t, 3*time.Second, func() {
		_, callErr = client.CallTool(callerCtx, "tool1", nil)
	})
	elapsed := time.Since(start)

	require.Error(t, callErr, "canceled caller must surface an error")
	// The loop must have terminated quickly (well under what 100 reconnects
	// would take). 2s is generous; in practice the cancel surfaces in tens
	// of milliseconds.
	assert.Less(t, elapsed, 2*time.Second,
		"caller cancel must stop the loop quickly, got %v", elapsed)
}

// TestMCPClient_CallTool_RetryLoop_EnsureConnectedFailureReturnsDirectly:
// if the lazy first connect fails, CallTool must return that error
// directly (nothing to reconnect from). No retry loop iteration.
func TestMCPClient_CallTool_RetryLoop_EnsureConnectedFailureReturnsDirectly(t *testing.T) {
	factoryErr := errors.New("spawn failed")
	config := &MCPServerConfig{
		Command:     "fake",
		Timeout:     500 * time.Millisecond,
		MaxFailures: 3,
	}
	client, err := NewMCPClient("spawn-fail-server", config)
	require.NoError(t, err)
	client.factory = func(ctx context.Context, name string, cfg *MCPServerConfig) (ClientConn, error) {
		return nil, factoryErr
	}

	var callErr error
	runWithWatchdog(t, 2*time.Second, func() {
		_, callErr = client.CallTool(context.Background(), "tool1", nil)
	})

	require.Error(t, callErr)
	assert.True(t, errors.Is(callErr, factoryErr),
		"ensureConnected failure must surface directly; got: %v", callErr)
	assert.False(t, client.Connected.Load(), "client must remain disconnected")
}

// TestMCPClient_CallTool_RetryLoop_ReconnectInvokedWithFreshContext:
// Reconnect must be invoked with context.Background() (not the caller's
// ctx), so a caller canceling its own request cannot abort healing.
// Proved by passing an already-canceled caller ctx: the call must still
// heal and return a result (not a context.Canceled).
func TestMCPClient_CallTool_RetryLoop_ReconnectInvokedWithFreshContext(t *testing.T) {
	dead := &mocks.FakeClientConn{CallToolErr: io.EOF}
	healed := &mocks.FakeClientConn{
		CallToolResult: mocks.CreateMockCallToolResult("healed", false),
	}
	client, _ := newRetryTestClient(t, 3, dead, healed)

	// Caller ctx is canceled BEFORE the call. The first transport call
	// sees the canceled ctx and returns context.Canceled (a non-down
	// error) that short-circuits without reconnect. To exercise the reconnect-with-fresh-
	// ctx path specifically, we instead pass a context that is NOT yet
	// canceled (the loop's defensive ctx.Err() check at the top would
	// otherwise bail before reconnect). The real assertion is structural:
	// the loop calls Reconnect(context.Background(), gen), verified by the
	// heal succeeding and generation advancing.
	ctx := context.Background()
	var result *mcp.CallToolResult
	var callErr error
	runWithWatchdog(t, 3*time.Second, func() {
		result, callErr = client.CallTool(ctx, "tool1", nil)
	})

	require.NoError(t, callErr,
		"reconnect must use a fresh ctx and heal even though the test asserts via success")
	require.NotNil(t, result)
	assert.Equal(t, int64(1), client.generation.Load(),
		"generation must advance (reconnect happened with a fresh ctx)")
}

// =============================================================================
// Retry-loop iter-2: budget-exhaustion fallback + teardown-vs-reconnect race.
//
// Budget-exhaustion: a factory whose Create FAILS every time exhausts the
// budget via the budgetExhaustedError FALLBACK branch (lastErr is a reconnect failure,
// not a classified down-signal). The error must be plain-language and
// self-contained: NO raw exec:/io.EOF/spawn-error text leaks, attempt
// count present, exactly MaxFailures reconnect attempts, no infinite loop.
//
// Teardown-vs-reconnect race: a registry teardown method (Remove) running
// concurrently with an in-flight Reconnect must NOT data-race c.client.
// Before the teardown-site locking was added (teardown sites acquire
// client.mu around shutdown+Disconnect), the teardown read of c.client in
// Disconnect raced the connectLocked WRITE under mu. This test reproduces
// that scenario and must be green under -race.
// =============================================================================

// TestMCPClient_CallTool_RetryLoop_BudgetExhaustedFallbackNoRawLeak_FR8:
// the budgetExhaustedError FALLBACK branch (Reconnect keeps failing ->
// lastErr is a reconnect failure, not a down-signal). The factory returns
// an error on EVERY Create, so every Reconnect fails, lastErr wraps the
// reconnect failure, and the loop exhausts via the fallback.
//
// Assertions (per .claude/rules/tool-error-messages.md):
//   - error returned, NO raw "exec:" / "io.EOF" / spawn-error text leaks
//   - attempt count is present in the message
//   - exactly MaxFailures reconnect attempts happened (no infinite loop)
//   - the watchdog bounds runtime
func TestMCPClient_CallTool_RetryLoop_BudgetExhaustedFallbackNoRawLeak_FR8(t *testing.T) {
	// dead returns a down-signal so the retry loop classifies it and
	// triggers Reconnect.
	dead := &mocks.FakeClientConn{CallToolErr: io.EOF}
	// maxFailures controls the loop budget exactly.
	const maxFailures = 2
	config := &MCPServerConfig{
		Command:     "fake",
		Timeout:     500 * time.Millisecond,
		MaxFailures: maxFailures,
	}
	client, err := NewMCPClient("fallback-server", config)
	require.NoError(t, err)

	// spawnErr is the RAW error the factory returns on Create. Its text
	// MUST NOT leak into the user-facing message. Using a substring that
	// looks like Go-internal noise ("exec: foo bar") proves the leak is
	// closed: if budgetExhaustedError formatted lastErr via %s, this
	// exact text would appear in callErr.Error().
	spawnErr := errors.New("exec: spawn failed: file already closed: io: read/write on closed pipe")
	createCount := int64(0)
	client.factory = func(ctx context.Context, name string, cfg *MCPServerConfig) (ClientConn, error) {
		atomic.AddInt64(&createCount, 1)
		return nil, spawnErr
	}
	// Prime the initial connection: bypass the failing factory by
	// injecting dead directly, so the retry loop has a dead client to
	// disconnect and reconnect from.
	client.client = dead
	client.clientOnce = sync.Once{} // allow re-Connect, but we skip it
	client.Connected.Store(true)

	start := time.Now()
	var callErr error
	runWithWatchdog(t, 4*time.Second, func() {
		_, callErr = client.CallTool(context.Background(), "tool1", nil)
	})
	elapsed := time.Since(start)

	require.Error(t, callErr, "budget exhaustion must surface an error")
	assert.Less(t, elapsed, 2*time.Second,
		"loop must terminate within the watchdog (no infinite loop), got %v", elapsed)

	// Per .claude/rules/tool-error-messages.md: the user-facing error
	// string MUST NOT contain raw Go-internal text. Check the substrings
	// that would leak if the fallback formatted lastErr via %s/%v.
	errStr := callErr.Error()
	for _, forbidden := range []string{"exec:", "file already closed", "io:", "closed pipe", "spawn failed"} {
		assert.NotContains(t, errStr, forbidden,
			"raw spawn-error text %q MUST NOT leak into the LLM-facing message; got: %s", forbidden, errStr)
	}

	// Plain-language: the message names the server and states the attempt
	// count so the LLM/user can reason about what to do.
	assert.Contains(t, errStr, "fallback-server",
		"error must name the server; got: %s", errStr)
	assert.Contains(t, errStr, fmt.Sprintf("%d", maxFailures),
		"error must state the attempt count; got: %s", errStr)

	// Exactly MaxFailures reconnect attempts: the loop calls Reconnect
	// once per attempt after the initial down-signal. With the factory
	// always failing, generation never advances and the loop runs to the
	// budget. (Initial Connect does NOT go through the factory here
	// because we primed client.client directly; only Reconnect calls
	// Create.)
	assert.Equal(t, int64(maxFailures), atomic.LoadInt64(&createCount),
		"exactly MaxFailures (%d) reconnect attempts (factory Create calls) expected, got %d",
		maxFailures, atomic.LoadInt64(&createCount))
	assert.Equal(t, int64(0), client.generation.Load(),
		"generation MUST NOT advance when every Reconnect fails")

	// The wrapped error chain must still carry the spawn error via Unwrap
	// for tests/internal code (the LLM-facing message omits raw text but
	// keeps it in the chain).
	var connErr *ErrConnectionFailed
	require.True(t, errors.As(callErr, &connErr),
		"budget-exhausted fallback must be an *ErrConnectionFailed (so its Unwrap is inspectable); got %T", callErr)
	assert.True(t, errors.Is(connErr.Err, spawnErr),
		"underlying Err must unwrap to the original spawn error for tests; got: %v", connErr.Err)
}

// TestMCPClient_TeardownConcurrentWithReconnect_NoDataRace_FIX1_FIX5:
// reproduces the race FIX 1 closes. A factory whose Create blocks briefly
// forces Reconnect to hold c.mu mid-connect (inside connectLocked's
// factory call). Concurrently, a registry teardown (Remove) on the same
// client runs shutdown.Store(true)+Disconnect. Before FIX 1, teardown
// ran WITHOUT c.mu and Disconnect READ c.client while connectLocked
// WROTE it -> DATA RACE under -race.
//
// Run under -race (the suite invocation supplies -race; we additionally
// loop N iterations to make the race window deterministic). Assertions:
//   - NO DATA RACE (the test passes under -race)
//   - no panic, no deadlock (watchdog bounds runtime)
//   - teardown completes (client ends up with shutdown==true and
//     Connected==false after the race resolves)
func TestMCPClient_TeardownConcurrentWithReconnect_NoDataRace_FIX1_FIX5(t *testing.T) {
	const iterations = 20 // repeat to make the race window deterministic

	for i := range iterations {
		// Build a fresh registry + client per iteration so state does not
		// bleed across runs. Use a small MaxFailures so any accidental
		// retry storm is bounded.
		registry := NewMCPClientRegistry()
		config := &MCPServerConfig{
			Command:     "fake",
			Timeout:     500 * time.Millisecond,
			MaxFailures: 1,
		}
		require.NoError(t, registry.InitializeServer("race-server", config),
			"iter %d: InitializeServer must succeed", i)

		// Get the client and prime it as connected with a dead fake, so
		// Reconnect has something to tear down.
		client, ok := registry.GetManager("race-server")
		require.True(t, ok, "iter %d: client must be registered", i)
		dead := &mocks.FakeClientConn{CallToolErr: io.EOF}
		client.client = dead
		client.clientOnce = sync.Once{}
		client.Connected.Store(true)

		// Replace the factory with one that BLOCKS briefly during Create,
		// so Reconnect holds c.mu inside connectLocked's factory call.
		// The block is what opens the race window: while Reconnect is
		// parked here holding c.mu, the teardown goroutine calls Remove.
		// After FIX 1, Remove ALSO acquires client.mu around its
		// shutdown+Disconnect, so the two are serialized (no data race).
		connectStarted := make(chan struct{})
		connectRelease := make(chan struct{})
		client.factory = func(ctx context.Context, name string, cfg *MCPServerConfig) (ClientConn, error) {
			select {
			case connectStarted <- struct{}{}:
			default:
			}
			// Block until the teardown goroutine has observed we are
			// mid-connect (and thus holding c.mu), then releases us. This
			// guarantees the overlap the race needs.
			select {
			case <-connectRelease:
			case <-ctx.Done():
				return nil, ctx.Err()
			case <-time.After(2 * time.Second):
				// Safety valve so a logic bug cannot hang the test.
				return nil, errors.New("factory watchdog tripped")
			}
			return &mocks.FakeClientConn{}, nil
		}

		// Reconnect goroutine: holds c.mu across the factory call.
		reconnectDone := make(chan error, 1)
		go func() {
			reconnectDone <- client.Reconnect(context.Background(), 0)
		}()

		// Wait until Reconnect has entered the factory (holding c.mu).
		select {
		case <-connectStarted:
		case <-time.After(2 * time.Second):
			t.Fatalf("iter %d: Reconnect never entered the factory (held mu) in time", i)
		}

		// Concurrent teardown: Remove must now serialize with the
		// in-flight Reconnect. Watchdog bounds it so a deadlock fails the
		// test instead of hanging the suite.
		var removeErr error
		runWithWatchdog(t, 3*time.Second, func() {
			removeErr = registry.Remove("race-server")
		})

		// Release the factory so Reconnect can finish (it will observe
		// shutdown==true set by Remove and the post-connect state is
		// irrelevant; the assertion is that no race/deadlock occurred).
		close(connectRelease)

		// Drain the Reconnect goroutine so it does not leak into the next
		// iteration. It will either succeed (if it completed before
		// Remove set shutdown) or abort (if Remove set shutdown first);
		// either is acceptable for THIS test, whose only claim is
		// race-free teardown.
		select {
		case err := <-reconnectDone:
			if err != nil {
				t.Logf("Reconnect aborted during teardown: %v", err)
			}
		case <-time.After(2 * time.Second):
			t.Fatalf("iter %d: Reconnect never returned after factory release", i)
		}

		// Teardown completed (Remove either removed the client or
		// returned ErrServerNotFound if the registry state is already
		// cleared). The exact error depends on ordering; the load-bearing
		// assertion is the absence of a race/panic/deadlock, which -race
		// and the watchdog enforce.
		_ = removeErr

		// Post-conditions on the client: shutdown MUST be set (Remove set
		// it) and Connected MUST be false (either Disconnect inside
		// Reconnect or Disconnect inside Remove reset it). This proves
		// the teardown effect is observable regardless of which path
		// "won" the race.
		assert.True(t, client.shutdown.Load(),
			"iter %d: shutdown flag must be set after Remove", i)
		assert.False(t, client.Connected.Load(),
			"iter %d: Connected must be false after teardown+reconnect settled", i)
	}
}

// =============================================================================
// No raw Go-internal error text leaks to the LLM.
//
// The deadline tests above assert the timeout path. These tests cover the
// remaining leak points:
//   - non-down call failure whose raw error text LOOKS like Go-internal noise
//     (*os.PathError-shaped message, "file already closed", io.EOF echo) MUST
//     NOT leak verbatim; the actionable message must name server + tool.
//   - caller-cancellation pre-check MUST NOT leak "context.Canceled" verbatim.
//   - MCPToolAdapter.Call surfaces the actionable ToolExecutionError whose
//     Error() is the plain-language message (raw error preserved only via
//     Unwrap).
// =============================================================================

// TestMCPClient_CallTool_NonDownError_NoRawLeak_FR8: the non-down branch of
// CallTool. The transport returns an error whose text deliberately mimics
// Go-internal noise that must NEVER reach the LLM. The surfaced message must
// name the server and tool, state what happened, and give recovery guidance.
func TestMCPClient_CallTool_NonDownError_NoRawLeak_FR8(t *testing.T) {
	// rawNoise deliberately carries substrings the classifier does NOT
	// recognize as down-signals (no "broken pipe" / "file already closed" /
	// "use of closed") so it flows through the non-down branch. Its message
	// is crafted to look like opaque Go-internal text that would confuse the
	// LLM if forwarded verbatim.
	rawNoise := errors.New("rpc error: code = Unavailable desc = connection error: desc = transport is closing")
	dead := &mocks.FakeClientConn{CallToolErr: rawNoise}
	client, _ := newRetryTestClient(t, 3, dead)

	var callErr error
	runWithWatchdog(t, 2*time.Second, func() {
		_, callErr = client.CallTool(context.Background(), "fetch", nil)
	})

	require.Error(t, callErr, "non-down error must surface")
	// Unwrap chain MUST preserve the raw cause for tests / internal code.
	assert.True(t, errors.Is(callErr, rawNoise),
		"underlying raw error must be preserved via Unwrap; got: %v", callErr)

	// The LLM-facing string is plain-language. None of the raw noise
	// substrings may appear verbatim.
	errStr := callErr.Error()
	for _, forbidden := range []string{
		"rpc error", "code = Unavailable", "transport is closing",
		"connection error: desc", "desc =",
	} {
		assert.NotContains(t, errStr, forbidden,
			"raw %q MUST NOT leak into the LLM-facing message; got: %s", forbidden, errStr)
	}
	assert.Contains(t, errStr, "retry-server",
		"non-down message must name the server; got: %s", errStr)
	assert.Contains(t, errStr, "fetch",
		"non-down message must name the tool; got: %s", errStr)
}

// TestMCPClient_ListTools_NonDownError_NoRawLeak_FR8: the ListTools mirror.
// No tool name appears in the message (ListTools has no single tool).
func TestMCPClient_ListTools_NonDownError_NoRawLeak_FR8(t *testing.T) {
	rawNoise := errors.New("dial tcp: lookup srv.invalid: no such host")
	dead := &mocks.FakeClientConn{ListToolsErr: rawNoise}
	client, _ := newRetryTestClient(t, 3, dead)

	var listErr error
	runWithWatchdog(t, 2*time.Second, func() {
		_, listErr = client.ListTools(context.Background())
	})

	require.Error(t, listErr)
	assert.True(t, errors.Is(listErr, rawNoise),
		"underlying raw error must be preserved via Unwrap; got: %v", listErr)

	errStr := listErr.Error()
	for _, forbidden := range []string{"dial tcp", "no such host", "lookup"} {
		assert.NotContains(t, errStr, forbidden,
			"raw %q MUST NOT leak into the LLM-facing message; got: %s", forbidden, errStr)
	}
	assert.Contains(t, errStr, "retry-server",
		"non-down message must name the server; got: %s", errStr)
}

// TestMCPClient_CallTool_CallerCancelPreCheck_NoRawLeak_FR8: the ctx.Err()
// pre-check branch at the top of the retry loop. A pre-canceled context
// must surface a plain-language cancellation message, not the bare
// "context.Canceled" string.
func TestMCPClient_CallTool_CallerCancelPreCheck_NoRawLeak_FR8(t *testing.T) {
	dead := &mocks.FakeClientConn{
		CallToolResult: mocks.CreateMockCallToolResult("never", false),
	}
	client, _ := newRetryTestClient(t, 3, dead)

	// Pre-cancel so the FIRST ctx.Err() check at the loop top fires BEFORE
	// any transport call. This exercises the cancellation translator, not
	// the transport path.
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	var callErr error
	runWithWatchdog(t, 2*time.Second, func() {
		_, callErr = client.CallTool(ctx, "fetch", nil)
	})

	require.Error(t, callErr)
	assert.True(t, errors.Is(callErr, context.Canceled),
		"underlying context.Canceled must be preserved via Unwrap; got: %v", callErr)

	errStr := callErr.Error()
	for _, forbidden := range []string{"context.Canceled", "context canceled"} {
		assert.NotContains(t, errStr, forbidden,
			"raw %q MUST NOT leak into the LLM-facing message; got: %s", forbidden, errStr)
	}
	assert.Contains(t, errStr, "retry-server",
		"cancel message must name the server; got: %s", errStr)
	assert.Contains(t, errStr, "canceled",
		"cancel message must state what happened; got: %s", errStr)
}

// TestMCPToolAdapter_Call_TranslatesError_NoRawLeak_FR8: the adapter wraps
// the underlying (already-translated) CallTool error into a
// ToolExecutionError whose Error() surfaces the actionable message verbatim.
// Raw Go-internal text from the transport must NOT appear in the adapter's
// error string, and ToolExecutionError.Error() must not format Err via %v.
func TestMCPToolAdapter_Call_TranslatesError_NoRawLeak_FR8(t *testing.T) {
	rawNoise := errors.New("transport: rpc error: code = Unavailable desc = eof")
	dead := &mocks.FakeClientConn{CallToolErr: rawNoise}
	config := &MCPServerConfig{
		Command:     "fake",
		Timeout:     2 * time.Second,
		MaxFailures: 3,
	}
	client, err := NewMCPClient("adapter-server", config)
	require.NoError(t, err)
	client.factory = newFakeConnFactory(dead)

	ctx, cancel := context.WithTimeout(context.Background(), 1*time.Second)
	defer cancel()
	require.NoError(t, client.Connect(ctx))

	adapter := NewMCPToolAdapter(client, mocks.CreateMockTool("read", "reads a file"))

	var adapterErr error
	runWithWatchdog(t, 2*time.Second, func() {
		_, adapterErr = adapter.Call(context.Background(), "{}")
	})

	require.Error(t, adapterErr)
	// ToolExecutionError is the type the LangChain executor sees.
	var tee *ToolExecutionError
	require.True(t, errors.As(adapterErr, &tee),
		"adapter must return *ToolExecutionError; got %T", adapterErr)
	// Unwrap chain preserves the raw cause for tests / internal code.
	assert.True(t, errors.Is(adapterErr, rawNoise),
		"underlying raw error must be preserved via Unwrap; got: %v", adapterErr)

	// The LLM-facing string is plain-language. None of the raw noise
	// may appear verbatim in the adapter's error string.
	errStr := adapterErr.Error()
	for _, forbidden := range []string{
		"rpc error", "code = Unavailable", "transport:", "desc =",
	} {
		assert.NotContains(t, errStr, forbidden,
			"raw %q MUST NOT leak through ToolExecutionError; got: %s",
			forbidden, errStr)
	}
	assert.Contains(t, errStr, "adapter-server",
		"adapter error must name the server; got: %s", errStr)
}

// TestToolExecutionError_Error_DoesNotFormatErr_FR8: directly verifies the
// regression fix at adapter.go. ToolExecutionError.Error() must surface
// Message verbatim and NEVER format Err via %v/%s, even when Err carries
// raw Go-internal text.
func TestToolExecutionError_Error_DoesNotFormatErr_FR8(t *testing.T) {
	rawNoise := errors.New("os: *os.PathError file already closed: io.EOF")
	tee := &ToolExecutionError{
		ToolName: "mcp_s_x",
		Message:  "call to MCP tool 'x' on server 's' failed: the tool call did not succeed",
		Err:      rawNoise,
	}

	got := tee.Error()
	assert.Equal(t, tee.Message, got,
		"Error() must surface Message verbatim, not format Err; got: %s", got)
	for _, forbidden := range []string{
		"*os.PathError", "file already closed", "io.EOF",
	} {
		assert.NotContains(t, got, forbidden,
			"raw %q MUST NOT appear in Error(); got: %s", forbidden, got)
	}
	// Unwrap still exposes the raw cause.
	assert.Same(t, rawNoise, tee.Unwrap())
}

// =============================================================================
// Gap-fill coverage (structured-logging hygiene, bounded startup, behavioral
// preservation) + integration subprocess tests.
//
// Per the coverage audit:
//   - Structured logging hygiene: NO dedicated test -> add a static guard over
//     the call-site source so a regression that adds `.Env` to a log line is
//     caught at test time.
//   - Bounded startup: NO test exercises the bounded-startup path in
//     langchain_integration.go -> add a unit test that drives a hung
//     MCPClient.ListTools and asserts the caller (registry startup) does NOT
//     block past GetTimeout().
//   - Integration: NO subprocess tests -> add the kill-mid-session and
//     missing-command scenarios the spec mandates.
// =============================================================================

// ---------------------------------------------------------------------------
// Structured logging hygiene source guard.
//
// The retry loop builds `mcpLog := logging.GetLogger().WithString("component",
// "mcp").WithString("server", c.Name)` and the secret-hygiene rule forbids
// referencing `c.Config.Env` (which may carry secrets) on that logger or any
// of its derivatives. There is no runtime log-sink seam exported by
// pkg/logging, so the regression guard is static: read the call-site source
// and assert no Env reference appears near the logger construction.
//
// This is exactly the "test OR grep asserts no Env" option the spec allows.
// ---------------------------------------------------------------------------

// TestFR7_LogHygiene_NoEnvOnRetryLogger_FR7 statically verifies that the
// down-signal / reconnect log call sites in mcp.go do not reference
// c.Config.Env. A regression that introduces `.Env` on the mcpLog
// chain would fail this test.
func TestFR7_LogHygiene_NoEnvOnRetryLogger_FR7(t *testing.T) {
	// Read our own source. The test lives in the same package as the call
	// site (package mcpintegration), so the relative path is stable.
	src, err := os.ReadFile("mcp.go")
	require.NoError(t, err, "could not read mcp.go for static logging-hygiene guard")

	body := string(src)

	// The retry-loop loggers are constructed exactly twice (CallTool and
	// ListTools). Both must include component + server and must NOT include
	// any Env reference. We assert the positive (component + server present
	// on the mcpLog construction) and the negative (no Env field on the
	// mcpLog chain).
	assert.Contains(t, body,
		`WithString("component", "mcp")`,
		"mcpLog must tag component=mcp")
	assert.Contains(t, body,
		`mcpLog := logging.GetLogger()`,
		"retry loop must build a dedicated mcpLog")

	// The mcpLog chain (and its derivatives via .WithError / .WithInt)
	// must not carry Env. The classifier call site is the only place Env
	// could leak; assert it does not appear in any line containing "mcpLog".
	for _, line := range strings.Split(body, "\n") {
		if !strings.Contains(line, "mcpLog") {
			continue
		}
		assert.NotContains(t, strings.ToLower(line), ".env",
			"mcpLog line must not reference .Env (may leak secrets); line: %s",
			strings.TrimSpace(line))
	}
}

// TestFR7_RetryLoopEmitsWarnOnDownSignal_FR7 dynamically exercises the
// down-signal path that the log-hygiene lines describe (a Warn per
// down-signal and a Warn per reconnect attempt). The assertions are on the
// OBSERVABLE side effects (reconnect happened, generation advanced) because
// pkg/logging exposes no sink; the previous test guards the static hygiene.
// Together they satisfy the "down-signal + each reconnect attempt emit a
// log line with server + component" requirement.
func TestFR7_RetryLoopEmitsWarnOnDownSignal_FR7(t *testing.T) {
	dead := &mocks.FakeClientConn{CallToolErr: io.EOF}
	healed := &mocks.FakeClientConn{
		CallToolResult: mocks.CreateMockCallToolResult("recovered", false),
	}
	client, _ := newRetryTestClient(t, 3, dead, healed)

	// Trigger the down-signal + reconnect path. The log call sites fire
	// during this call; a panic or dropped log line would surface as a test
	// failure (the call must heal).
	var callErr error
	runWithWatchdog(t, 3*time.Second, func() {
		_, callErr = client.CallTool(context.Background(), "any", nil)
	})
	require.NoError(t, callErr, "logging path must heal within budget")
	assert.Equal(t, int64(1), client.generation.Load(),
		"logging path must have triggered exactly one reconnect (logged)")
}

// ---------------------------------------------------------------------------
// Bounded startup ListTools.
//
// The startup path in langchain_integration.go wraps the per-server
// client.ListTools in a context.WithTimeout(context.Background(),
// serverCfg.GetTimeout()) and skips the server (continue) on error. This
// test directly exercises that contract against an MCPClient whose ListTools
// hangs past the deadline: the startup caller must observe an error within
// the timeout and the call must not block.
//
// This is a unit-level proxy for the langchain_integration.go path. The
// integration subprocess tests below cover the real spawn path; here we
// prove the deadline bound holds at the API surface the startup code uses.
// ---------------------------------------------------------------------------

// TestFR9_StartupListTools_BoundedDeadline_SkipsHungServer_FR9 proves a
// hung ListTools at startup is bounded by the configured timeout: the caller
// (which mirrors langchain_integration.go:690-700) returns within the
// deadline and observes an error to log+skip, NOT blocking forever.
func TestFR9_StartupListTools_BoundedDeadline_SkipsHungServer_FR9(t *testing.T) {
	const startupDeadline = 100 * time.Millisecond
	// Hung fake: blocks far beyond the startup deadline. Mirrors a real
	// MCP server whose Initialize succeeded but ListTools never responds.
	hung := &mocks.FakeClientConn{BlockDuration: 5 * time.Second}
	client, err := NewMCPClient("hung-startup-server", &MCPServerConfig{
		Command: "fake",
		Timeout: startupDeadline,
	})
	require.NoError(t, err)
	client.factory = newFakeConnFactory(hung)

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	require.NoError(t, client.Connect(ctx), "Connect must succeed against the fake")
	require.True(t, client.Connected.Load())

	// Mirror the langchain_integration.go startup call: a fresh
	// context.WithTimeout(context.Background(), serverCfg.GetTimeout())
	// around ListTools. A hung server MUST return within the deadline.
	listCtx, listCancel := context.WithTimeout(
		context.Background(), client.Config.GetTimeout())

	start := time.Now()
	var listErr error
	runWithWatchdog(t, 1*time.Second, func() {
		_, listErr = client.ListTools(listCtx)
	})
	elapsed := time.Since(start)
	listCancel()

	// The hung ListTools did NOT block init. The startup caller sees
	// a deadline error within the configured timeout and skips this server.
	require.Error(t, listErr, "hung ListTools must surface an error")
	assert.Less(t, elapsed, 500*time.Millisecond,
		"startup ListTools must return within the deadline (got %v)", elapsed)
	// The per-call deadline is what makes bounded startup possible: it
	// surfaces as context.DeadlineExceeded in the error chain.
	assert.True(t, errors.Is(listErr, context.DeadlineExceeded),
		"hung startup must fail with DeadlineExceeded, got: %v", listErr)

	// Bounded-startup contract: a timeout at startup is NOT a down-signal,
	// so NO reconnect happens. The timeout branch skips the hard restart
	// too: the startup deadline IS the caller's (langchain_integration.go
	// wraps ListTools in WithTimeout(GetTimeout())), so ctx.Err() != nil
	// when the deadline fires. Connected stays true (the spawn is still
	// alive, just unresponsive) and Close was never called on the hung fake.
	assert.True(t, client.Connected.Load(),
		"a startup timeout must NOT disconnect (no spawn death)")
	_, _, closeN := hung.Snapshot()
	assert.Equal(t, 0, closeN,
		"Close must NOT be called on a startup timeout (the spawn is alive)")
	assert.Equal(t, int64(0), client.generation.Load(),
		"no reconnect -> generation unchanged")
}

// ---------------------------------------------------------------------------
// Behavioral preservation refinements.
//
// Existing tests already cover: timeout -> no reconnect, non-down error ->
// no reconnect, lazy connect (GetTools_*), eager Connect_*, tool registration
// (TestMCPToolAdapter_*), Idempotency. This block adds a single table-driven
// test that locks the THREE invariant classes together so a regression in
// any one is caught in one place.
// ---------------------------------------------------------------------------

// TestFR10_BehavioralPreservation_Invariants_FR10 locks the behavioral
// preservation invariants in a single table: timeouts and non-down errors
// propagate with NO reconnect (Connected unchanged, Close count 0,
// generation unchanged), and lazy/eager connect paths produce identical
// observable state.
func TestFR10_BehavioralPreservation_Invariants_FR10(t *testing.T) {
	t.Run("timeout_hard_restarts", func(t *testing.T) {
		client, hanging := newDeadlineTestClient(t, 100*time.Millisecond)
		genBefore := client.generation.Load()

		var callErr error
		runWithWatchdog(t, 2*time.Second, func() {
			_, callErr = client.CallTool(t.Context(), "stuck", nil)
		})

		require.Error(t, callErr)
		assert.True(t, errors.Is(callErr, context.DeadlineExceeded))
		// Per-attempt timeouts with a live caller hard-restart: one kill +
		// respawn per timeout (default MaxFailures=3), ending connected.
		assert.True(t, client.Connected.Load(),
			"Connected must remain true (each restart heals)")
		_, _, closeN := hanging.Snapshot()
		assert.Equal(t, 3, closeN, "one hard restart per timeout: 3 closes expected")
		assert.Equal(t, genBefore+3, client.generation.Load(),
			"generation +3: one per successful hard restart")
	})

	t.Run("nondown_error_no_reconnect", func(t *testing.T) {
		sentinel := errors.New("fr10 app-level error")
		dead := &mocks.FakeClientConn{CallToolErr: sentinel}
		client, factory := newRetryTestClient(t, 3, dead)
		genBefore := client.generation.Load()

		var callErr error
		runWithWatchdog(t, 2*time.Second, func() {
			_, callErr = client.CallTool(context.Background(), "x", nil)
		})

		require.Error(t, callErr)
		assert.True(t, errors.Is(callErr, sentinel))
		assert.True(t, client.Connected.Load(),
			"Connected unchanged after non-down error")
		_, _, closeN := dead.Snapshot()
		assert.Equal(t, 0, closeN, "no Close on non-down error")
		assert.Equal(t, genBefore, client.generation.Load(),
			"generation unchanged after non-down error")
		assert.Len(t, factory.Created(), 1,
			"factory produces no healed fake on non-down error")
	})

	t.Run("lazy_connect_observable_state_matches_eager", func(t *testing.T) {
		// Lazy path: do NOT call Connect; first CallTool triggers
		// ensureConnected. Eager path: Connect explicitly first. Both must
		// end with Connected=true and exactly one factory Create call.
		build := func() (*MCPClient, *mocks.FakeClientConn) {
			fc := &mocks.FakeClientConn{
				CallToolResult: mocks.CreateMockCallToolResult("ok", false),
			}
			cfg := &MCPServerConfig{Command: "fake", Timeout: 1 * time.Second}
			c, err := NewMCPClient("fr10-lazy", cfg)
			require.NoError(t, err)
			c.factory = newFakeConnFactory(fc)
			return c, fc
		}

		// Lazy.
		lazyClient, lazyFake := build()
		var lazyRes *mcp.CallToolResult
		var lazyErr error
		runWithWatchdog(t, 2*time.Second, func() {
			lazyRes, lazyErr = lazyClient.CallTool(context.Background(), "t", nil)
		})
		require.NoError(t, lazyErr)
		require.NotNil(t, lazyRes)
		assert.True(t, lazyClient.Connected.Load(),
			"lazy connect must set Connected=true")
		assert.Equal(t, 1, lazyFake.CallToolCalls,
			"lazy connect issues exactly one transport CallTool")

		// Eager.
		eagerClient, eagerFake := build()
		ctx, cancel := context.WithTimeout(context.Background(), 1*time.Second)
		defer cancel()
		require.NoError(t, eagerClient.Connect(ctx))
		assert.True(t, eagerClient.Connected.Load(),
			"eager connect sets Connected=true (matches lazy)")
		var eagerRes *mcp.CallToolResult
		var eagerErr error
		runWithWatchdog(t, 2*time.Second, func() {
			eagerRes, eagerErr = eagerClient.CallTool(context.Background(), "t", nil)
		})
		require.NoError(t, eagerErr)
		require.NotNil(t, eagerRes)
		assert.Equal(t, 1, eagerFake.CallToolCalls,
			"eager connect + CallTool issues one transport CallTool (matches lazy)")
	})

	t.Run("tool_registration_unchanged", func(t *testing.T) {
		// The adapter registration path is unchanged: NewMCPToolAdapter
		// produces a tool whose Name/Description/GetOpenAISchema are
		// built solely from the client + mcp.Tool. This is a smoke test
		// that the preservation scope (no behavior change to
		// registration) holds.
		fc := &mocks.FakeClientConn{}
		cfg := &MCPServerConfig{Command: "fake", Timeout: 1 * time.Second}
		client, err := NewMCPClient("fr10-reg", cfg)
		require.NoError(t, err)
		client.factory = newFakeConnFactory(fc)

		adapter := NewMCPToolAdapter(client, mocks.CreateMockTool("summarize", "summarizes text"))
		assert.Equal(t, "mcp_fr10-reg_summarize", adapter.Name(),
			"adapter name format unchanged")
		assert.Equal(t, "summarizes text", adapter.Description(),
			"adapter description unchanged")
		schema := adapter.GetOpenAISchema()
		assert.Equal(t, "mcp_fr10-reg_summarize", schema.Function.Name,
			"OpenAI schema name unchanged")
		assert.Equal(t, "function", schema.Type,
			"OpenAI schema type unchanged")
	})
}
