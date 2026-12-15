package mcpintegration

import (
	"context"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"

	"github.com/mark3labs/mcp-go/client"
	"github.com/mark3labs/mcp-go/client/transport"
	"github.com/mark3labs/mcp-go/mcp"
)

// ClientConn is the RPC surface the call path needs from a live MCP
// connection. Lifecycle (spawn / Start / Initialize) is owned by the
// ConnFactory; callers receive a ready-to-use ClientConn.
//
// Signatures mirror MCPClient.CallTool / ListTools (mcp.go) and the
// current Disconnect/close path. This is a test seam; no behavior changes
// here.
type ClientConn interface {
	// CallTool invokes a tool on the connected MCP server.
	CallTool(ctx context.Context, toolName string, arguments map[string]any) (*mcp.CallToolResult, error)

	// ListTools returns the tools advertised by the connected MCP server.
	ListTools(ctx context.Context) ([]mcp.Tool, error)

	// Close releases the connection. Context is accepted for symmetry
	// with the rest of the interface and for future deadline support;
	// the underlying mcp-go transport Close() is not context-aware.
	Close(ctx context.Context) error
}

// stdioConn adapts the mark3labs/mcp-go stdio client to ClientConn.
// It is a faithful pass-through: every method delegates verbatim to the
// underlying client with no added retries, deadlines, or logic.
type stdioConn struct {
	client *client.Client
}

// Compile-time assertion that stdioConn satisfies ClientConn.
var _ ClientConn = (*stdioConn)(nil)

// CallTool delegates verbatim to the underlying mcp-go client. This is
// a thin pass-through: no validation, no retries, no error translation.
// Validation lives in MCPClient.CallTool (mcp.go).
func (s *stdioConn) CallTool(ctx context.Context, toolName string, arguments map[string]any) (*mcp.CallToolResult, error) {
	callRequest := mcp.CallToolRequest{
		Params: mcp.CallToolParams{
			Name:      toolName,
			Arguments: arguments,
		},
	}
	return s.client.CallTool(ctx, callRequest)
}

// ListTools delegates to the underlying mcp-go client.
func (s *stdioConn) ListTools(ctx context.Context) ([]mcp.Tool, error) {
	toolsResponse, err := s.client.ListTools(ctx, mcp.ListToolsRequest{})
	if err != nil {
		return nil, fmt.Errorf("failed to list tools: %w", err)
	}
	return toolsResponse.Tools, nil
}

// Close delegates to the underlying mcp-go client Close. The context
// is currently unused by the transport but accepted for interface
// symmetry and future deadline support.
func (s *stdioConn) Close(_ context.Context) error {
	if err := s.client.Close(); err != nil {
		return fmt.Errorf("failed to close MCP client: %w", err)
	}
	return nil
}

// ConnFactory produces a fresh, ready-to-use ClientConn.
//
// The real implementation performs the full connect sequence that
// MCPClient.Connect performs today:
//  1. NewStdioMCPClient (spawn subprocess + Start transport).
//  2. Initialize (protocol handshake).
//
// It returns a connection that is ready for CallTool/ListTools. Tests
// inject a fake factory (see tests/unit/mocks/mcp_mock.go).
type ConnFactory func(ctx context.Context, name string, config *MCPServerConfig) (ClientConn, error)

// NewStdioConnFactory returns the real ConnFactory backed by the
// mark3labs/mcp-go stdio client. Behavior is identical to the current
// direct usage in MCPClient.Connect.
func NewStdioConnFactory() ConnFactory {
	return func(ctx context.Context, name string, config *MCPServerConfig) (ClientConn, error) {
		if name == "" {
			return nil, fmt.Errorf("name cannot be empty")
		}
		if config == nil {
			return nil, fmt.Errorf("config cannot be nil")
		}
		if err := config.Validate(); err != nil {
			return nil, fmt.Errorf("invalid config: %w", err)
		}

		env := config.EnvSlice()

		// Env and Args are never logged (may contain secrets); only server + command.
		log.WithString("server", name).
			WithString("command", config.Command).
			Debug("MCP conn factory invocation details")

		// NewStdioMCPClient spawns the subprocess and starts the
		// transport (see mark3labs/mcp-go/client/stdio.go).
		c, err := client.NewStdioMCPClient(config.Command, env, config.Args...)
		if err != nil {
			return nil, fmt.Errorf("failed to create MCP client: %w", err)
		}

		initRequest := mcp.InitializeRequest{
			Params: mcp.InitializeParams{
				ProtocolVersion: "2024-11-05",
				Capabilities:    mcp.ClientCapabilities{},
				ClientInfo: mcp.Implementation{
					Name:    "tg-harness",
					Version: "1.0.0",
				},
			},
		}

		timeoutCtx, cancel := context.WithTimeout(ctx, config.GetTimeout())
		defer cancel()

		if _, err := c.Initialize(timeoutCtx, initRequest); err != nil {
			_ = c.Close()
			return nil, fmt.Errorf("failed to initialize MCP connection: %w", err)
		}

		log.WithString("server", name).Info("connected to MCP server via conn factory")
		return &stdioConn{client: c}, nil
	}
}

// downSignalSubstrings maps lowercased message substrings that indicate the
// stdio child is dead to a plain-language cause. When one of these substrings
// appears in err.Error(), the classifier surfaces the mapped cause instead of
// the raw Go-internal text. The substrings cover shapes produced by Go's
// os/exec pipe layer when the peer has exited (confirmed against
// mark3labs/mcp-go@v0.57.0 client/transport/stdio.go):
//   - stdin.Write on a closed pipe surfaces as *os.PathError "write |1: broken pipe"
//   - double-close surfaces as "file already closed"
//
// Since v0.57.0 the stdio transport no longer writes to the dead child's
// pipe: it returns the transport.ErrTransportClosed sentinel instead, which
// is matched structurally in classifyDownSignal and never reaches this map.
//
// Centralized here so adding a signature is a one-line change: add the
// substring and its plain-language translation.
var downSignalSubstrings = map[string]string{
	"broken pipe":              "broken pipe to MCP server process",
	"file already closed":      "MCP server process pipe was already closed",
	"use of closed file":       "MCP server process file handle was closed",
	"use of closed connection": "MCP server process connection was closed",
}

// classifyDownSignal reports whether err indicates the stdio child process
// backing an MCP connection is dead. It returns a non-nil
// *ErrConnectionFailed with a plain-language Cause when true, or (nil, false)
// otherwise. The returned ErrConnectionFailed has Server left empty; the
// caller sets it.
//
// Down-signals are, after unwrapping:
//   - io.EOF
//   - io.ErrClosedPipe
//   - transport.ErrTransportClosed (mcp-go stdio sentinel for a dead child)
//   - errors wrapping *os.PathError
//   - errors whose message contains one of downSignalSubstrings
//
// context.DeadlineExceeded, context.Canceled, and every other error are NOT
// down-signals: they may indicate a slow or canceled call, not a dead child.
//
// This function is pure: it performs no I/O, allocates only the result value
// on a positive match, and never logs. It is safe to call concurrently.
func classifyDownSignal(err error) (*ErrConnectionFailed, bool) {
	if err == nil {
		return nil, false
	}

	// Structural checks first: these are exact, not heuristic.
	if errors.Is(err, io.EOF) {
		return &ErrConnectionFailed{
			Cause: "stdio child process exited (EOF on stdout)",
			Err:   err,
		}, true
	}
	if errors.Is(err, io.ErrClosedPipe) {
		return &ErrConnectionFailed{
			Cause: "stdio pipe closed",
			Err:   err,
		}, true
	}
	// Since mcp-go v0.57.0 the stdio transport stops writing to the dead
	// child's pipe: once the done channel closes, SendRequest returns this
	// sentinel instead of a pipe-write error, so it must be matched
	// structurally, not by message.
	if errors.Is(err, transport.ErrTransportClosed) {
		return &ErrConnectionFailed{
			Cause: "stdio transport closed (MCP server process exited)",
			Err:   err,
		}, true
	}

	// *os.PathError: surfaces from os/exec pipe I/O after child exit
	// (e.g. "write |1: broken pipe"). Use errors.AsType so wrapped errors
	// still match.
	if pathErr, ok := errors.AsType[*os.PathError](err); ok {
		return &ErrConnectionFailed{
			Cause: fmt.Sprintf("stdio pipe I/O failed (%s)", pathErr.Op),
			Err:   err,
		}, true
	}

	// Only transport errors may use string signatures. Tool errors can contain
	// the same words while the connection remains healthy.
	if _, ok := errors.AsType[*transport.Error](err); !ok {
		return nil, false
	}

	// Substring heuristic for messages we cannot match structurally
	// (e.g. wrapped text from layers that do not preserve the typed error).
	// Lowercase once; downSignalSubstrings keys are already lowercase.
	// Surface the mapped plain-language cause, never the raw substring.
	lower := strings.ToLower(err.Error())
	for sub, cause := range downSignalSubstrings {
		if strings.Contains(lower, sub) {
			return &ErrConnectionFailed{
				Cause: cause,
				Err:   err,
			}, true
		}
	}

	return nil, false
}
