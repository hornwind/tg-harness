package mcpintegration

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"

	"github.com/hornwind/tg-harness/pkg/logging"
	langchaingomcpadapter "github.com/i2y/langchaingo-mcp-adapter"
	"github.com/mark3labs/mcp-go/client"
	"github.com/mark3labs/mcp-go/mcp"
	"github.com/tmc/langchaingo/tools"
)

// Package logger
var log = logging.GetLogger()

// MCPClient wraps the mark3labs/mcp-go client with lazy initialization.
// This struct provides a simplified interface for connecting to MCP servers,
// listing available tools, and calling tools with proper error handling.
//
// The client uses sync.Once for lazy initialization, ensuring that the
// underlying stdio client is only created when first needed.
type MCPClient struct {
	// Connected indicates whether the client is currently connected (thread-safe)
	// Use .Load() to read, .Store() to write.
	Connected atomic.Bool

	// Config is the server configuration for this MCP client
	Config *MCPServerConfig

	// client is the underlying MCP stdio client (lazy initialized)
	client *client.Client

	// adapter is the LangChain-compatible MCP adapter (lazy initialized)
	// Created on-demand when GetTools() is called
	adapter *langchaingomcpadapter.MCPAdapter

	// clientOnce ensures the client is initialized only once
	clientOnce sync.Once

	// adapterOnce ensures the adapter is initialized only once
	adapterOnce sync.Once

	// Name is the unique identifier for this MCP server
	Name string

	// initError stores any error that occurred during initialization
	initError error
}

// NewMCPClient creates a new MCP client with the given name and configuration.
// The client is not connected until Connect() is called or the first
// operation that requires a connection is performed.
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

	return &MCPClient{
		Name:   name,
		Config: config,
		// Connected is zero-value (false) by default for atomic.Bool
	}, nil
}

// initClient initializes the underlying MCP stdio client.
// This method uses sync.Once to ensure initialization happens only once.
func (c *MCPClient) initClient() error {
	c.clientOnce.Do(func() {
		log.WithString("server", c.Name).
			WithString("command", c.Config.Command).
			Info("initializing MCP client")

		// Convert Env map to []string format required by NewStdioMCPClient
		env := c.Config.EnvSlice()

		// Build complete args using centralized config method
		// fullArgs := c.Config.BuildCommandArgs()

		log.WithString("server", c.Name).
			WithString("command", c.Config.Command).
			WithString("args", fmt.Sprintf("%v", c.Config.Args)).
			WithString("env", fmt.Sprintf("%v", env)).
			Debug("MCP client invocation details")

		// Create stdio MCP client with command, env, and args
		var err error
		c.client, err = client.NewStdioMCPClient(
			c.Config.Command,
			env,
			c.Config.Args..., // Now includes allowed directories
		)
		if err != nil {
			c.initError = fmt.Errorf("failed to create MCP client: %w", err)
			return
		}

		log.WithString("server", c.Name).Debug("MCP client created")
	})

	return c.initError
}

// Connect establishes a connection to the MCP server.
// This method initializes the underlying client and sends the initialize request.
// The connection is established lazily on first use if Connect() is not called explicitly.
func (c *MCPClient) Connect(ctx context.Context) error {
	if err := c.initClient(); err != nil {
		return fmt.Errorf("failed to initialize client: %w", err)
	}

	if c.Connected.Load() {
		log.WithString("server", c.Name).Debug("already connected to MCP server")
		return nil
	}

	log.WithString("server", c.Name).Info("connecting to MCP server")

	// Create initialize request with client capabilities
	initRequest := mcp.InitializeRequest{
		Params: mcp.InitializeParams{
			ProtocolVersion: "2024-11-05",
			Capabilities:    mcp.ClientCapabilities{
				// Empty capabilities - we don't declare any specific features
			},
			ClientInfo: mcp.Implementation{
				Name:    "tg-harness",
				Version: "1.0.0",
			},
		},
	}

	// Create timeout context for initialization
	timeoutCtx, cancel := context.WithTimeout(ctx, c.Config.GetTimeout())
	defer cancel()

	// Send initialize request with timeout context
	_, err := c.client.Initialize(timeoutCtx, initRequest)
	if err != nil {
		c.initError = fmt.Errorf("failed to initialize MCP connection: %w", err)
		return c.initError
	}

	c.Connected.Store(true)
	log.WithString("server", c.Name).Info("connected to MCP server successfully")

	return nil
}

// Disconnect closes the connection to the MCP server.
// This method closes the underlying client connection.
func (c *MCPClient) Disconnect() error {
	if !c.Connected.Load() {
		log.WithString("server", c.Name).Debug("not connected to MCP server, skipping disconnect")
		return nil
	}

	log.WithString("server", c.Name).Info("disconnecting from MCP server")

	// Close the client connection
	if c.client != nil {
		if err := c.client.Close(); err != nil {
			log.WithError(err).WithString("server", c.Name).Warn("failed to close MCP client")
		}
	}

	c.Connected.Store(false)
	c.adapter = nil
	c.adapterOnce = sync.Once{} // Reset for potential reconnection
	c.clientOnce = sync.Once{}  // Reset for potential reconnection
	log.WithString("server", c.Name).Info("disconnected from MCP server")

	return nil
}

// ListTools retrieves the list of available tools from the MCP server.
// This method ensures the client is connected before listing tools.
func (c *MCPClient) ListTools(ctx context.Context) ([]mcp.Tool, error) {
	if err := c.ensureConnected(ctx); err != nil {
		return nil, err
	}

	log.WithString("server", c.Name).Debug("listing tools from MCP server")

	// List tools from server
	toolsResponse, err := c.client.ListTools(ctx, mcp.ListToolsRequest{})
	if err != nil {
		return nil, fmt.Errorf("failed to list tools: %w", err)
	}

	log.WithString("server", c.Name).
		WithInt("tool_count", len(toolsResponse.Tools)).
		Info("retrieved tools from MCP server")

	return toolsResponse.Tools, nil
}

// CallTool invokes a tool on the MCP server with the given arguments.
// This method ensures the client is connected before calling the tool.
//
// The arguments map should contain the tool parameters as specified by the
// tool's input schema. The response contains the tool's output.
func (c *MCPClient) CallTool(ctx context.Context, toolName string, arguments map[string]any) (*mcp.CallToolResult, error) {
	if err := c.ensureConnected(ctx); err != nil {
		return nil, err
	}

	if toolName == "" {
		return nil, fmt.Errorf("tool name cannot be empty")
	}

	log.WithString("server", c.Name).
		WithString("tool", toolName).
		Debug("calling tool on MCP server")

	// Basic validation: ensure arguments is not nil
	if arguments == nil {
		arguments = make(map[string]any)
	}

	// Call tool on server with params nested properly
	callRequest := mcp.CallToolRequest{
		Params: mcp.CallToolParams{
			Name:      toolName,
			Arguments: arguments,
		},
	}

	result, err := c.client.CallTool(ctx, callRequest)
	if err != nil {
		return nil, fmt.Errorf("failed to call tool '%s': %w", toolName, err)
	}

	log.WithString("server", c.Name).
		WithString("tool", toolName).
		Debug("tool call completed successfully")

	return result, nil
}

// ensureConnected ensures the client is connected before performing operations.
// This method uses lazy initialization to connect on first use.
func (c *MCPClient) ensureConnected(ctx context.Context) error {
	if c.Connected.Load() {
		return nil
	}

	// Lazy initialization - connect on first use
	return c.Connect(ctx)
}

// GetTools returns the list of available tools from the MCP server with timeout.
// This method lazily initializes the LangChain-compatible adapter on first call
// and caches it for subsequent calls.
//
// The adapter is created on-demand when GetTools() is called and is transparent
// to callers. Each call to GetTools() uses a fresh timeout based on the provided
// context and the configured server timeout.
func (c *MCPClient) GetTools(ctx context.Context) ([]tools.Tool, error) {
	// Step 1: Ensure client is connected first
	if err := c.ensureConnected(ctx); err != nil {
		return nil, fmt.Errorf("failed to connect to MCP server: %w", err)
	}

	// Step 2: Verify client is not nil after connection
	if c.client == nil {
		return nil, fmt.Errorf("MCP client is nil after connection")
	}

	// Step 3: Lazy-initialize the adapter using sync.Once
	var adapterError error
	c.adapterOnce.Do(func() {
		log.WithString("server", c.Name).Debug("creating MCP LangChain adapter")
		c.adapter, adapterError = langchaingomcpadapter.New(c.client)
		if adapterError != nil {
			log.WithError(adapterError).WithString("server", c.Name).Error("failed to create MCP adapter")
			adapterError = fmt.Errorf("failed to create MCP adapter: %w", adapterError)
		}
	})

	if adapterError != nil {
		return nil, adapterError
	}

	if c.adapter == nil {
		return nil, fmt.Errorf("MCP adapter is nil after initialization")
	}

	// Step 3: Call adapter.Tools() directly
	toolList, err := c.adapter.Tools()
	if err != nil {
		return nil, fmt.Errorf("failed to retrieve tools from MCP adapter: %w", err)
	}

	log.WithString("server", c.Name).
		WithInt("tool_count", len(toolList)).
		Debug("retrieved tools from MCP server")

	return toolList, nil
}
