package mocks

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/mark3labs/mcp-go/mcp"
)

// MockMCPError represents a mock error for testing
type MockMCPError struct {
	Message string
	Op      string
}

func (e *MockMCPError) Error() string {
	if e.Op != "" {
		return fmt.Sprintf("mcp mock error: %s: %s", e.Op, e.Message)
	}
	return fmt.Sprintf("mcp mock error: %s", e.Message)
}

// NewMockMCPError creates a new MockMCPError
func NewMockMCPError(message string) *MockMCPError {
	return &MockMCPError{Message: message}
}

// MockMCPOperation represents a single recorded operation
type MockMCPOperation struct {
	Method    string
	Timestamp time.Time
	Duration  time.Duration
	Success   bool
	Error     error
	Args      map[string]interface{}
}

// MockMCPClientStats tracks operation statistics
type MockMCPClientStats struct {
	ConnectCount    int
	DisconnectCount int
	ListToolsCount  int
	CallToolCount   int
	TotalCalls      int
	SuccessCount    int
	ErrorCount      int
}

// MockMCPClient is a mock implementation of MCPClient for testing
type MockMCPClient struct {
	mu sync.RWMutex

	// Client configuration (exported fields matching MCPClient)
	Name   string
	Config interface{} // MCPServerConfig from mcpintegration

	// connected tracks internal connection state (unexported, used by methods)
	connected bool

	// Configurable behavior
	generalError           error
	connectError           error
	disconnectError        error
	listToolsError         error
	callToolError          error
	delay                  time.Duration
	tools                  []mcp.Tool
	callToolResults        map[string]*mcp.CallToolResult
	defaultCallToolResult  *mcp.CallToolResult

	// Operation tracking
	callHistory []MockMCPOperation
	stats       MockMCPClientStats

	// Result management
	customCallToolHandler func(toolName string, args map[string]any) (*mcp.CallToolResult, error)
}

// MockMCPClientFactory provides factory methods for creating mock clients
type MockMCPClientFactory struct{}

// NewMockMCPClientFactory creates a new factory instance
func NewMockMCPClientFactory() *MockMCPClientFactory {
	return &MockMCPClientFactory{}
}

// CreateSimpleClient creates a basic disconnected mock client
func (f *MockMCPClientFactory) CreateSimpleClient(name string) *MockMCPClient {
	return &MockMCPClient{
		Name:            name,
		connected:       false,
		tools:           make([]mcp.Tool, 0),
		callToolResults: make(map[string]*mcp.CallToolResult),
		callHistory:     make([]MockMCPOperation, 0),
	}
}

// CreateConnectedClient creates a mock client that is connected with tools
func (f *MockMCPClientFactory) CreateConnectedClient(name string, tools []mcp.Tool) *MockMCPClient {
	return &MockMCPClient{
		Name:            name,
		connected:       true,
		tools:           tools,
		callToolResults: make(map[string]*mcp.CallToolResult),
		callHistory:     make([]MockMCPOperation, 0),
	}
}

// CreateErrorClient creates a mock client that returns errors
func (f *MockMCPClientFactory) CreateErrorClient(name string, err error) *MockMCPClient {
	return &MockMCPClient{
		Name:            name,
		connected:       false,
		generalError:    err,
		tools:           make([]mcp.Tool, 0),
		callToolResults: make(map[string]*mcp.CallToolResult),
		callHistory:     make([]MockMCPOperation, 0),
	}
}

// Connect establishes connection to the MCP server
func (m *MockMCPClient) Connect(ctx context.Context) error {
	start := time.Now()
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.delay > 0 {
		m.mu.Unlock()
		select {
		case <-ctx.Done():
			m.mu.Lock()
			m.recordOperation("Connect", time.Since(start), false, ctx.Err(), nil)
			return ctx.Err()
		case <-time.After(m.delay):
			m.mu.Lock()
		}
	}

	m.stats.ConnectCount++
	m.stats.TotalCalls++

	var err error
	if m.generalError != nil {
		err = m.generalError
	} else if m.connectError != nil {
		err = m.connectError
	} else {
		m.connected = true
	}

	success := err == nil
	if success {
		m.stats.SuccessCount++
	} else {
		m.stats.ErrorCount++
	}

	m.recordOperation("Connect", time.Since(start), success, err, nil)
	return err
}

// Disconnect closes the connection to the MCP server
func (m *MockMCPClient) Disconnect() error {
	start := time.Now()
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.delay > 0 {
		m.mu.Unlock()
		time.Sleep(m.delay)
		m.mu.Lock()
	}

	m.stats.DisconnectCount++
	m.stats.TotalCalls++

	var err error
	if m.generalError != nil {
		err = m.generalError
	} else if m.disconnectError != nil {
		err = m.disconnectError
	} else {
		m.connected = false
	}

	success := err == nil
	if success {
		m.stats.SuccessCount++
	} else {
		m.stats.ErrorCount++
	}

	m.recordOperation("Disconnect", time.Since(start), success, err, nil)
	return err
}

// ListTools retrieves available tools from the MCP server
func (m *MockMCPClient) ListTools(ctx context.Context) ([]mcp.Tool, error) {
	start := time.Now()
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.delay > 0 {
		m.mu.Unlock()
		select {
		case <-ctx.Done():
			m.mu.Lock()
			m.recordOperation("ListTools", time.Since(start), false, ctx.Err(), nil)
			return nil, ctx.Err()
		case <-time.After(m.delay):
			m.mu.Lock()
		}
	}

	m.stats.ListToolsCount++
	m.stats.TotalCalls++

	var err error
	var tools []mcp.Tool
	if m.generalError != nil {
		err = m.generalError
	} else if m.listToolsError != nil {
		err = m.listToolsError
	} else {
		tools = m.tools
		if tools == nil {
			tools = make([]mcp.Tool, 0)
		}
	}

	success := err == nil
	if success {
		m.stats.SuccessCount++
	} else {
		m.stats.ErrorCount++
	}

	m.recordOperation("ListTools", time.Since(start), success, err, map[string]interface{}{
		"tool_count": len(tools),
	})
	return tools, err
}

// CallTool executes a tool with the given arguments
func (m *MockMCPClient) CallTool(ctx context.Context, toolName string, arguments map[string]any) (*mcp.CallToolResult, error) {
	start := time.Now()
	m.mu.Lock()
	defer m.mu.Unlock()

	if m.delay > 0 {
		m.mu.Unlock()
		select {
		case <-ctx.Done():
			m.mu.Lock()
			m.recordOperation("CallTool", time.Since(start), false, ctx.Err(), map[string]interface{}{
				"tool_name": toolName,
				"arguments": arguments,
			})
			return nil, ctx.Err()
		case <-time.After(m.delay):
			m.mu.Lock()
		}
	}

	m.stats.CallToolCount++
	m.stats.TotalCalls++

	var err error
	var result *mcp.CallToolResult

	// Check for custom handler first
	if m.customCallToolHandler != nil {
		result, err = m.customCallToolHandler(toolName, arguments)
	} else if m.generalError != nil {
		err = m.generalError
	} else if m.callToolError != nil {
		err = m.callToolError
	} else {
		// Check for tool-specific result
		if m.callToolResults != nil {
			if customResult, exists := m.callToolResults[toolName]; exists {
				result = customResult
			} else if m.defaultCallToolResult != nil {
				result = m.defaultCallToolResult
			}
		}

		// If no result set, create a default success result
		if result == nil {
			result = &mcp.CallToolResult{
				Content: []mcp.Content{
					mcp.NewTextContent(fmt.Sprintf("Mock result for tool: %s", toolName)),
				},
				IsError: false,
			}
		}
	}

	success := err == nil
	if success {
		m.stats.SuccessCount++
	} else {
		m.stats.ErrorCount++
	}

	m.recordOperation("CallTool", time.Since(start), success, err, map[string]interface{}{
		"tool_name": toolName,
		"arguments": arguments,
	})
	return result, err
}

// IsConnected returns the current connection state
func (m *MockMCPClient) IsConnected() bool {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.connected
}

// SetError sets a general error for all operations
func (m *MockMCPClient) SetError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.generalError = err
}

// SetConnectError sets an error for Connect operations
func (m *MockMCPClient) SetConnectError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.connectError = err
}

// SetDisconnectError sets an error for Disconnect operations
func (m *MockMCPClient) SetDisconnectError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.disconnectError = err
}

// SetListToolsError sets an error for ListTools operations
func (m *MockMCPClient) SetListToolsError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.listToolsError = err
}

// SetCallToolError sets an error for CallTool operations
func (m *MockMCPClient) SetCallToolError(err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.callToolError = err
}

// SetDelay sets a delay for all operations
func (m *MockMCPClient) SetDelay(delay time.Duration) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.delay = delay
}

// SetTools sets the tools to be returned by ListTools
func (m *MockMCPClient) SetTools(tools []mcp.Tool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.tools = tools
}

// SetConnected sets the connection state
func (m *MockMCPClient) SetConnected(connected bool) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.connected = connected
}

// SetCallToolResult sets a custom result for a specific tool
func (m *MockMCPClient) SetCallToolResult(toolName string, result *mcp.CallToolResult) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.callToolResults == nil {
		m.callToolResults = make(map[string]*mcp.CallToolResult)
	}
	m.callToolResults[toolName] = result
}

// SetDefaultCallToolResult sets the default result for CallTool when no specific result is set
func (m *MockMCPClient) SetDefaultCallToolResult(result *mcp.CallToolResult) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.defaultCallToolResult = result
}

// SetCustomCallToolHandler sets a custom handler for CallTool operations
func (m *MockMCPClient) SetCustomCallToolHandler(handler func(toolName string, args map[string]any) (*mcp.CallToolResult, error)) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.customCallToolHandler = handler
}

// GetCallHistory returns the operation call history
func (m *MockMCPClient) GetCallHistory() []MockMCPOperation {
	m.mu.RLock()
	defer m.mu.RUnlock()

	history := make([]MockMCPOperation, len(m.callHistory))
	copy(history, m.callHistory)
	return history
}

// GetStatistics returns the operation statistics
func (m *MockMCPClient) GetStatistics() MockMCPClientStats {
	m.mu.RLock()
	defer m.mu.RUnlock()
	return m.stats
}

// ClearHistory clears the operation call history
func (m *MockMCPClient) ClearHistory() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.callHistory = make([]MockMCPOperation, 0)
}

// Reset clears all history, statistics, and resets to default state
func (m *MockMCPClient) Reset() {
	m.mu.Lock()
	defer m.mu.Unlock()

	m.connected = false
	m.generalError = nil
	m.connectError = nil
	m.disconnectError = nil
	m.listToolsError = nil
	m.callToolError = nil
	m.delay = 0
	m.tools = make([]mcp.Tool, 0)
	m.callToolResults = make(map[string]*mcp.CallToolResult)
	m.defaultCallToolResult = nil
	m.customCallToolHandler = nil
	m.callHistory = make([]MockMCPOperation, 0)
	m.stats = MockMCPClientStats{}
}

// GetLastOperation returns the most recent operation
func (m *MockMCPClient) GetLastOperation() *MockMCPOperation {
	m.mu.RLock()
	defer m.mu.RUnlock()

	if len(m.callHistory) == 0 {
		return nil
	}
	return &m.callHistory[len(m.callHistory)-1]
}

// GetOperationCount returns the count of operations for a specific method
func (m *MockMCPClient) GetOperationCount(method string) int {
	m.mu.RLock()
	defer m.mu.RUnlock()

	count := 0
	for _, op := range m.callHistory {
		if op.Method == method {
			count++
		}
	}
	return count
}

// WasCalled returns true if the specified method was called
func (m *MockMCPClient) WasCalled(method string) bool {
	return m.GetOperationCount(method) > 0
}

// recordOperation records an operation in the history
func (m *MockMCPClient) recordOperation(method string, duration time.Duration, success bool, err error, args map[string]interface{}) {
	op := MockMCPOperation{
		Method:    method,
		Timestamp: time.Now(),
		Duration:  duration,
		Success:   success,
		Error:     err,
		Args:      args,
	}
	m.callHistory = append(m.callHistory, op)
}

// Helper function to create a mock tool for testing
func CreateMockTool(name, description string) mcp.Tool {
	return mcp.Tool{
		Name:        name,
		Description: description,
		InputSchema: mcp.ToolInputSchema{
			Type:       "object",
			Properties: make(map[string]interface{}),
		},
	}
}

// Helper function to create a mock CallToolResult
func CreateMockCallToolResult(content string, isError bool) *mcp.CallToolResult {
	return &mcp.CallToolResult{
		Content: []mcp.Content{
			mcp.NewTextContent(content),
		},
		IsError: isError,
	}
}

// ---------------------------------------------------------------------------
// Fake ClientConn + fake ConnFactory (test seam).
//
// These implement the mcpintegration.ClientConn interface and a programmable
// factory so downstream tests can exercise reconnect, deadline, and
// down-signal behavior with no subprocess.
//
// They are deliberately distinct from MockMCPClient above, which is NOT
// interface-compatible with ClientConn.
// ---------------------------------------------------------------------------

// FakeClientConn is a thread-safe fake mcpintegration.ClientConn.
//
// Program the per-method behavior via the CallToolErr / ListToolsErr /
// CloseErr fields and the CallToolResult / Tools fields. Use BlockDuration
// to simulate a hang past a deadline (methods select on ctx.Done() while
// waiting). Recorded counters let reconnect tests assert that Close and
// individual RPCs were invoked the expected number of times.
type FakeClientConn struct {
	mu sync.Mutex

	// Programmed return values.
	CallToolResult *mcp.CallToolResult
	Tools          []mcp.Tool

	// Programmed errors. Set to io.EOF / io.ErrClosedPipe / etc. to
	// simulate down-signals, or any non-down error / context timeout.
	CallToolErr error
	ListToolsErr error
	CloseErr    error

	// BlockDuration, when > 0, makes CallTool/ListTools block for that
	// duration (or until ctx is cancelled, whichever is first) before
	// returning. Use this to exercise deadline handling.
	BlockDuration time.Duration

	// Recorded counters (safe under -race via mu).
	CallToolCalls int
	ListToolsCalls int
	CloseCalls    int
}

// Compile-time assertion that FakeClientConn satisfies ClientConn.
// (Kept here next to the type; the interface lives in mcpintegration
// and is referenced via the same method set.)

// CallTool records the call, optionally blocks, then returns the
// programmed result/error.
func (f *FakeClientConn) CallTool(ctx context.Context, toolName string, arguments map[string]any) (*mcp.CallToolResult, error) {
	f.mu.Lock()
	f.CallToolCalls++
	block := f.BlockDuration
	result := f.CallToolResult
	err := f.CallToolErr
	f.mu.Unlock()

	if block > 0 {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(block):
		}
	}
	return result, err
}

// ListTools records the call, optionally blocks, then returns the
// programmed tools/error.
func (f *FakeClientConn) ListTools(ctx context.Context) ([]mcp.Tool, error) {
	f.mu.Lock()
	f.ListToolsCalls++
	block := f.BlockDuration
	tools := f.Tools
	err := f.ListToolsErr
	f.mu.Unlock()

	if block > 0 {
		select {
		case <-ctx.Done():
			return nil, ctx.Err()
		case <-time.After(block):
		}
	}
	return tools, err
}

// Close records the call and returns the programmed error. Context is
// unused (matches the real adapter's current behavior).
func (f *FakeClientConn) Close(_ context.Context) error {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.CloseCalls++
	return f.CloseErr
}

// Snapshot returns a thread-safe copy of the recorded call counters.
func (f *FakeClientConn) Snapshot() (callTool, listTools, closeN int) {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.CallToolCalls, f.ListToolsCalls, f.CloseCalls
}

// FakeClientConnFactory is a ConnFactory whose Create call returns the
// next queued FakeClientConn instance. It lets reconnect tests hand
// out a fresh "healed" fake on each Connect.
//
// All accessors are safe under -race.
type FakeClientConnFactory struct {
	mu      sync.Mutex
	queue   []*FakeClientConn
	created []*FakeClientConn
}

// NewFakeClientConnFactory returns an empty fake factory. Callers
// pre-program the instances to hand out via Queue.
func NewFakeClientConnFactory() *FakeClientConnFactory {
	return &FakeClientConnFactory{}
}

// Queue appends a fake instance to be returned by the next Create
// calls, in FIFO order. The pointer is stored as-is; no value copy is
// made (FakeClientConn embeds sync.Mutex and must not be copied).
func (f *FakeClientConnFactory) Queue(c *FakeClientConn) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.queue = append(f.queue, c)
}

// Create pops the next queued FakeClientConn and returns the pointer
// directly (so callers can read recorded counters after the fact). If
// the queue is empty, a fresh zero-value FakeClientConn is returned.
// The ctx/name/config args are accepted to satisfy the ConnFactory
// shape used by downstream tasks; the fake ignores them. The config
// parameter is typed as any (rather than *mcpintegration.MCPServerConfig)
// to avoid an import cycle: mcpintegration's internal tests
// (mcp_test.go) import this mocks package, so mocks cannot import
// mcpintegration without forming a cycle. The AsConnFactory helper in
// conn_mocks_test.go performs the typed adaptation.
func (f *FakeClientConnFactory) Create(_ context.Context, _ string, _ any) (*FakeClientConn, error) {
	f.mu.Lock()
	defer f.mu.Unlock()

	if len(f.queue) == 0 {
		fresh := &FakeClientConn{}
		f.created = append(f.created, fresh)
		return fresh, nil
	}
	next := f.queue[0]
	f.queue = f.queue[1:]
	f.created = append(f.created, next)
	return next, nil
}

// Created returns the slice of fake instances handed out by Create, in
// creation order. Useful for asserting that a reconnect produced a
// fresh instance.
func (f *FakeClientConnFactory) Created() []*FakeClientConn {
	f.mu.Lock()
	defer f.mu.Unlock()
	out := make([]*FakeClientConn, len(f.created))
	copy(out, f.created)
	return out
}