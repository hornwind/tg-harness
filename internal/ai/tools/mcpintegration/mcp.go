package mcpintegration

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/tools"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/mark3labs/mcp-go/mcp"
)

// Package logger
var log = logging.GetLogger()

// MCPClient wraps a ClientConn produced by a ConnFactory with lazy
// initialization. This struct provides a simplified interface for connecting
// to MCP servers, listing available tools, and calling tools with proper
// error handling.
//
// The client uses sync.Once for lazy initialization, ensuring that the
// underlying connection is only created when first needed. The ConnFactory
// (defaulted to NewStdioConnFactory in the constructor) owns the transport
// lifecycle (spawn + Start + Initialize); tests inject a fake factory.
type MCPClient struct {
	// Connected indicates whether the client is currently connected (thread-safe)
	// Use .Load() to read, .Store() to write.
	//
	// Invariant: Connected is true ONLY when a live ClientConn is held.
	// Disconnect resets it to false; Connect sets it to true on success. It
	// never stays true after a reconnect-attempted death.
	Connected atomic.Bool

	// Config is the server configuration for this MCP client
	Config *MCPServerConfig

	// factory produces a ready-to-use ClientConn (spawn + Initialize).
	// Defaults to NewStdioConnFactory in NewMCPClient.
	factory ConnFactory

	// client is the live MCP connection (lazy initialized via factory).
	// Typed as the ClientConn interface; the real factory returns a
	// *stdioConn wrapping the mark3labs client.
	client ClientConn

	// clientOnce ensures the connection is initialized only once per
	// Connect cycle (reset by Disconnect to allow reconnection).
	clientOnce sync.Once

	// Name is the unique identifier for this MCP server
	Name string

	// initError caches creation failure within the current connection cycle.
	initError error

	// mu serializes connection lifecycle changes.
	mu sync.Mutex

	// generation identifies the connection observed by a failing request.
	generation atomic.Int64

	// shutdown gates respawn after teardown. When true, Reconnect aborts
	// without respawning, so a teardown cannot observe a leaked child.
	// Set by registry.Shutdown/CloseAll/Remove BEFORE calling Disconnect.
	shutdown atomic.Bool
}

// NewMCPClient creates a new MCP client with the given name and configuration.
// The client is not connected until Connect() is called or the first
// operation that requires a connection is performed. The real
// NewStdioConnFactory is used by default so production behavior is
// unchanged; tests inject a fake factory by setting the field directly.
func NewMCPClient(name string, config *MCPServerConfig) (*MCPClient, error) {
	if name == "" {
		return nil, fmt.Errorf("name cannot be empty")
	}
	if config == nil {
		return nil, fmt.Errorf("config cannot be nil")
	}

	if err := config.Validate(); err != nil {
		return nil, fmt.Errorf("invalid config: %w", err)
	}

	factory := NewStdioConnFactory()
	if config.URL != "" {
		factory = newHTTPConn
	}
	return &MCPClient{
		Name:    name,
		Config:  config,
		factory: factory,
		// Connected is zero-value (false) by default for atomic.Bool
	}, nil
}

func (c *MCPClient) Connect(ctx context.Context) error { return c.ensureConnected(ctx) }

func (c *MCPClient) connectLocked(ctx context.Context) error {
	c.clientOnce.Do(func() {
		log.WithString("server", c.Name).
			WithString("command", c.Config.Command).
			Info("initializing MCP client via conn factory")

		conn, err := c.factory(ctx, c.Name, c.Config)
		if err != nil {
			c.initError = err
			return
		}
		c.client = conn
	})

	if c.initError != nil {
		return c.translateConnectError(c.initError)
	}

	if c.Connected.Load() {
		log.WithString("server", c.Name).Debug("already connected to MCP server")
		return nil
	}

	c.Connected.Store(true)
	log.WithString("server", c.Name).Info("connected to MCP server successfully")

	return nil
}

func (c *MCPClient) Disconnect() error {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.disconnectLocked()
}

func (c *MCPClient) disconnectLocked() error {
	if c.client != nil {
		log.WithString("server", c.Name).Info("disconnecting from MCP server")

		// Close the ClientConn. The context is unused by the stdio transport
		// today; context.TODO() matches the pre-refactor signature which took
		// no context.
		if c.client != nil {
			if err := c.client.Close(context.TODO()); err != nil {
				log.WithError(err).WithString("server", c.Name).Warn("failed to close MCP client")
			}
		}

		c.Connected.Store(false)
		c.client = nil
		log.WithString("server", c.Name).Info("disconnected from MCP server")
	} else {
		log.WithString("server", c.Name).Debug("not connected to MCP server, skipping transport close")
	}

	// Unconditional cycle reset. This is what enables reconnection after
	// Disconnect, including after a failed Reconnect (where Connected is
	// already false but the Once was consumed and initError is set).
	c.clientOnce = sync.Once{} // Reset for potential reconnection
	c.initError = nil          // Clear so a failed cycle does not poison the next Reconnect

	return nil
}

// Reconnect explicitly replaces the observed connection unless another caller
// already replaced it or shutdown has begun. Requests never call this method.
func (c *MCPClient) Reconnect(ctx context.Context, callerGen int64) error {
	// ctx is intentionally not used for connect; connect uses a fresh
	// context.Background() bounded by GetTimeout() so a caller canceling
	// its own request cannot abort healing. The ctx parameter is
	// accepted for API symmetry with Connect and for future use (e.g. a
	// caller-bound heal deadline if the design ever changes).
	// Step 1: acquire mu for the whole Disconnect+Connect sequence.
	c.mu.Lock()
	defer c.mu.Unlock()

	// Step 2: shutdown guard. If teardown set the flag, do NOT respawn —
	// return an error so the caller surfaces the abort. No child leak.
	if c.shutdown.Load() {
		return fmt.Errorf(
			"reconnect aborted for MCP server %q: client is shutting down; no respawn performed",
			c.Name,
		)
	}

	// Step 3: dedup guard. If another caller already healed the client
	// past callerGen, skip the respawn entirely.
	if c.generation.Load() > callerGen {
		return nil
	}

	// Step 4: Disconnect. Errors are non-fatal: a Close failure must not
	// orphan a child or leak file descriptors. Today Disconnect swallows
	// Close errors internally; the explicit ignore documents intent and
	// keeps the contract stable if Disconnect ever starts propagating them
	// (any Close failure is already surfaced at Warn level inside Disconnect).
	if err := c.disconnectLocked(); err != nil {
		// Surfaced at Warn level inside Disconnect; nothing more to do here.
		_ = err
	}

	// Step 5: Connect via the factory with a FRESH GetTimeout()-bounded
	// context. Using context.Background() (not the caller's ctx) ensures a
	// caller canceling its own request does not abort healing of the
	// shared connection.
	connCtx, cancel := context.WithTimeout(context.Background(), c.Config.GetTimeout())
	defer cancel()

	if err := c.connectLocked(connCtx); err != nil {
		// Step 7: failure. Connected stays false (Disconnect already reset
		// it); do NOT advance generation. Surface the error so the retry
		// explicit caller can decide what to do.
		return fmt.Errorf("reconnect failed for MCP server %q: %w", c.Name, err)
	}

	// Step 6: success. Connected is now true (set by connectLocked). Bump
	// generation so any in-flight or stale callers dedup against this heal.
	c.generation.Add(1)
	return nil
}

// clientConnSnapshot returns a connection and its identity under the lifecycle lock.
func (c *MCPClient) clientConnSnapshot() (ClientConn, int64) {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.client, c.generation.Load()
}

// translateConnectError hides factory details while preserving the original cause.
func (c *MCPClient) translateConnectError(cause error) error {
	var msg string
	switch {
	case isTimeoutError(cause):
		msg = fmt.Sprintf(
			"failed to connect to MCP server '%s': the connection attempt timed out. "+
				"Check that the server command exists and responds, then retry the request.",
			c.Name,
		)
	case isCancelError(cause):
		msg = fmt.Sprintf(
			"failed to connect to MCP server '%s': the connection attempt was canceled. "+
				"Retry the request if still needed.",
			c.Name,
		)
	default:
		msg = fmt.Sprintf(
			"failed to connect to MCP server '%s': the server process could not be started. "+
				"Check that the command exists and is executable, then retry the request.",
			c.Name,
		)
	}
	if c.Config.URL != "" {
		switch {
		case isTimeoutError(cause):
			msg = fmt.Sprintf("failed to connect to remote MCP server '%s': the connection attempt timed out. Check endpoint reachability and server response time", c.Name)
		case isCancelError(cause):
			msg = fmt.Sprintf("failed to connect to remote MCP server '%s': the connection attempt was canceled", c.Name)
		default:
			msg = fmt.Sprintf("failed to connect to remote MCP server '%s'; check the endpoint, protocol 2026-07-28 support and supplied token", c.Name)
		}
	}
	log.WithString("server", c.Name).
		WithError(cause).
		Warn("MCP server connection failed")
	return &translatedConnectError{message: msg, cause: cause}
}

// ListTools lists tools once under the configured request deadline.
func (c *MCPClient) ListTools(ctx context.Context) ([]mcp.Tool, error) {
	if err := c.ensureConnected(ctx); err != nil {
		return nil, err
	}
	conn, gen := c.clientConnSnapshot()
	if conn == nil {
		return nil, fmt.Errorf("MCP connection is unavailable")
	}
	callCtx, cancel := c.withCallDeadline(ctx)
	defer cancel()
	result, err := conn.ListTools(callCtx)
	if err != nil {
		c.invalidateConnection(gen, err)
		return nil, translateTransportError(c.Name, "", false, err)
	}
	return result, nil
}

// CallTool sends one request. A lost response leaves the execution outcome unknown.
func (c *MCPClient) CallTool(ctx context.Context, toolName string, arguments map[string]any) (*mcp.CallToolResult, error) {
	if toolName == "" {
		return nil, fmt.Errorf("tool name cannot be empty")
	}
	if err := ctx.Err(); err != nil {
		return nil, translateTransportError(c.Name, toolName, true, err)
	}
	if err := c.ensureConnected(ctx); err != nil {
		return nil, err
	}
	if arguments == nil {
		arguments = make(map[string]any)
	}
	conn, gen := c.clientConnSnapshot()
	if conn == nil {
		return nil, fmt.Errorf("MCP connection is unavailable")
	}
	callCtx, cancel := c.withCallDeadline(ctx)
	defer cancel()
	result, err := conn.CallTool(callCtx, toolName, arguments)
	if err != nil {
		c.invalidateConnection(gen, err)
		reason := "failed"
		if c.Config.URL != "" {
			reason = safeHTTPError(err).Error()
		}
		if isTimeoutError(err) {
			reason = "timed out"
		}
		return nil, &translatedTransportError{message: fmt.Sprintf("call to MCP tool '%s' on server '%s' %s; execution outcome is unknown. Check the operation's status before repeating it", toolName, c.Name, reason), cause: err}
	}
	return result, nil
}

func (c *MCPClient) invalidateConnection(gen int64, err error) {
	if c.Config.URL != "" {
		return
	}
	if _, down := classifyDownSignal(err); !down {
		return
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.generation.Load() == gen {
		c.Connected.Store(false)
	}
}

func (c *MCPClient) ensureConnected(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return c.translateConnectError(err)
	}
	c.mu.Lock()
	defer c.mu.Unlock()
	if err := ctx.Err(); err != nil {
		return c.translateConnectError(err)
	}
	if c.shutdown.Load() {
		return fmt.Errorf("MCP client is shutting down")
	}
	if c.Connected.Load() {
		return nil
	}
	if c.client != nil {
		_ = c.disconnectLocked()
	}
	c.clientOnce = sync.Once{}
	c.initError = nil
	err := c.connectLocked(ctx)
	if err == nil {
		c.generation.Add(1)
	}
	return err
}

func (c *MCPClient) withCallDeadline(ctx context.Context) (context.Context, context.CancelFunc) {
	cfgTimeout := c.Config.GetTimeout()
	if cfgTimeout <= 0 {
		return context.WithCancel(ctx)
	}

	// If the caller already has a tighter deadline, keep it (do not extend).
	if parentDL, ok := ctx.Deadline(); ok {
		remaining := time.Until(parentDL)
		if remaining <= cfgTimeout {
			return context.WithCancel(ctx)
		}
	}

	return context.WithTimeout(ctx, cfgTimeout)
}

// GetTools wraps the discovered MCP tools in LangChain adapters.
func (c *MCPClient) GetTools(ctx context.Context) ([]tools.Tool, error) {
	// Step 1: Ensure client is connected first.
	if err := c.ensureConnected(ctx); err != nil {
		return nil, fmt.Errorf("failed to connect to MCP server: %w", err)
	}

	// Step 2: Verify client is not nil after connection. Read the pointer
	// via the snapshot accessor (under mu) so a concurrent Reconnect's
	// connectLocked WRITE of c.client cannot race this read.
	conn, _ := c.clientConnSnapshot()
	if conn == nil {
		return nil, fmt.Errorf("MCP client for server %q is nil after connection", c.Name)
	}

	// Step 3: List tools the same way production startup does.
	mcpTools, err := c.ListTools(ctx)
	if err != nil {
		return nil, fmt.Errorf("failed to list tools from MCP server %q: %w", c.Name, err)
	}

	// Step 4: Wrap each MCP tool in the local adapter.
	toolList := make([]tools.Tool, 0, len(mcpTools))
	for _, mcpTool := range mcpTools {
		toolList = append(toolList, NewMCPToolAdapter(c, mcpTool))
	}

	log.WithString("server", c.Name).
		WithInt("tool_count", len(toolList)).
		Debug("retrieved tools from MCP server")

	return toolList, nil
}
