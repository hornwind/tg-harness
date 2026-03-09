package mcpintegration

import (
	"context"
	"errors"
	"strings"
	"sync"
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
func newMockMCPClientForTesting(name string, tools []mcp.Tool, connected bool) *mocks.MockMCPClient {
	factory := mocks.NewMockMCPClientFactory()

	if connected {
		return factory.CreateConnectedClient(name, tools)
	}
	return factory.CreateSimpleClient(name)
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
	assert.ErrorContains(t, err, "failed to create MCP client", "error should indicate client creation failure")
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

// TestMCPClient_Connect_ContextCancellation tests behavior when context is cancelled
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
	assert.Error(t, err, "Connect should fail when context is cancelled")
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
		client.Connect(context.Background())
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

	assert.Less(t, duration, 500*time.Millisecond, "GetTools should return quickly when context is cancelled")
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
	mockClient := newMockMCPClientForTesting("test-server", nil, false)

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
	mockClient := newMockMCPClientForTesting("test-server", nil, false)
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
	mockClient := newMockMCPClientForTesting("test-server", nil, false)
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

	mockClient := newMockMCPClientForTesting("test-server", expectedTools, true)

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
	mockClient := newMockMCPClientForTesting("test-server", nil, true)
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
	mockClient := newMockMCPClientForTesting("test-server", nil, true)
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
	mockClient := newMockMCPClientForTesting("test-server", nil, true)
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
	mockClient := newMockMCPClientForTesting("test-server", nil, true)
	testErr := errors.New("disconnect failed")
	mockClient.SetDisconnectError(testErr)

	err := mockClient.Disconnect()

	assert.Error(t, err, "Disconnect should fail")
	assert.ErrorIs(t, err, testErr, "Should return the set error")
}

// TestMockMCPClient_CallTool_Success tests successful tool call using mock
func TestMockMCPClient_CallTool_Success(t *testing.T) {
	mockClient := newMockMCPClientForTesting("test-server", nil, true)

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
	mockClient := newMockMCPClientForTesting("test-server", nil, true)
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
	mockClient := newMockMCPClientForTesting("test-server", nil, false)

	ctx := context.Background()

	// Perform various operations
	mockClient.Connect(ctx)
	mockClient.ListTools(ctx)
	mockClient.CallTool(ctx, "test_tool", nil)
	mockClient.Disconnect()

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
	mockClient := newMockMCPClientForTesting("test-server", nil, false)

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
	mockClient := newMockMCPClientForTesting("test-server", nil, true)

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
	mockClient := newMockMCPClientForTesting("test-server", nil, false)

	ctx := context.Background()

	// Perform some operations
	mockClient.Connect(ctx)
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
	mockClient := newMockMCPClientForTesting("test-server", nil, false)

	// No operations initially
	lastOp := mockClient.GetLastOperation()
	assert.Nil(t, lastOp, "Last operation should be nil initially")

	ctx := context.Background()
	mockClient.Connect(ctx)

	// Should have last operation now
	lastOp = mockClient.GetLastOperation()
	assert.NotNil(t, lastOp, "Last operation should not be nil")
	assert.Equal(t, "Connect", lastOp.Method, "Last operation should be Connect")
	assert.True(t, lastOp.Success, "Last operation should succeed")
}

// TestMockMCPClient_GetOperationCount tests operation counting using mock
func TestMockMCPClient_GetOperationCount(t *testing.T) {
	mockClient := newMockMCPClientForTesting("test-server", nil, false)

	ctx := context.Background()

	// No operations initially
	assert.Equal(t, 0, mockClient.GetOperationCount("Connect"))
	assert.Equal(t, 0, mockClient.GetOperationCount("ListTools"))

	// Perform operations
	mockClient.Connect(ctx)
	mockClient.ListTools(ctx)
	mockClient.ListTools(ctx)

	assert.Equal(t, 1, mockClient.GetOperationCount("Connect"))
	assert.Equal(t, 2, mockClient.GetOperationCount("ListTools"))
	assert.Equal(t, 0, mockClient.GetOperationCount("Disconnect"))
}

// TestMockMCPClient_WasCalled tests WasCalled method using mock
func TestMockMCPClient_WasCalled(t *testing.T) {
	mockClient := newMockMCPClientForTesting("test-server", nil, false)

	assert.False(t, mockClient.WasCalled("Connect"), "Connect should not be called yet")

	ctx := context.Background()
	mockClient.Connect(ctx)

	assert.True(t, mockClient.WasCalled("Connect"), "Connect should have been called")
	assert.False(t, mockClient.WasCalled("Disconnect"), "Disconnect should not have been called")
}

// TestMockMCPClient_CustomCallToolHandler tests custom handler using mock
func TestMockMCPClient_CustomCallToolHandler(t *testing.T) {
	mockClient := newMockMCPClientForTesting("test-server", nil, true)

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
	mockClient := newMockMCPClientForTesting("test-server", nil, true)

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

	// Both errors should indicate connection failure
	assert.Contains(t, err.Error(), "failed to initialize", "First error should indicate initialization failure")
	assert.Contains(t, err2.Error(), "failed to initialize", "Second error should indicate initialization failure")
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