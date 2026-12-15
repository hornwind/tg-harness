// package mcpintegration provides MCP (Model Context Protocol) server integration for AI tools.
// This package implements MCP client functionality to connect to external MCP servers
// and expose their tools as LangChain-compatible tools.
//
// # Architecture Overview
//
// The package provides a complete MCP integration system that bridges external MCP servers
// with the existing LangChain tool interface, enabling AI agents to use tools from
// various MCP server implementations.
//
// # Core Components
//
//   - MCPServerConfig: Configuration for individual MCP servers
//   - MCPConfig: Top-level configuration for all MCP servers
//   - MCPClientRegistry: Singleton registry for managing MCP clients
//   - MCPClient: Wrapper around mark3labs/mcp-go client
//   - MCPToolAdapter: Adapter converting MCP tools to LangChain tools
//
// # Configuration Patterns
//
//   - YAML-based configuration following pkg/config/ patterns
//   - Environment variable support for sensitive data (API keys)
//   - Validation of server configuration before connection
//
// # Error Handling
//
// The package defines specific error types for MCP operations:
//
//   - ErrServerNotFound: MCP server is not registered
//   - ErrInvalidConfig: MCP server configuration is invalid
//   - ErrConnectionFailed: Failed to connect to MCP server
package mcpintegration

import (
	"net/url"
	"strings"
	"time"
)

// MCPServerConfig defines the configuration for a single MCP server.
// This struct follows the MCP server configuration specification and
// can be unmarshaled from YAML configuration files.
type MCPServerConfig struct {
	URL   string `yaml:"url" mapstructure:"url" json:"url"`
	Token string `yaml:"token" mapstructure:"token" json:"-"`

	// Command is the executable to run for the MCP server
	// This can be an absolute path or a command in PATH
	// Example: "npx", "python", "/path/to/server"
	Command string `yaml:"command" mapstructure:"command" json:"command"`

	// Args are the command-line arguments to pass to the MCP server
	// Each argument is a separate string in the slice
	// Example: []string{"-y", "task-master-ai"}
	Args []string `yaml:"args" mapstructure:"args" json:"args"`

	// Env contains environment variables to pass to the MCP server process
	// Keys are environment variable names, values are their values
	// Use this for passing sensitive data like API keys
	Env map[string]string `yaml:"env" mapstructure:"env" json:"env"`

	// Timeout specifies the maximum duration to wait for server responses
	// If zero or unspecified, defaults to 30 seconds
	Timeout time.Duration `yaml:"timeout" mapstructure:"timeout" json:"timeout"`

	// MaxFailures caps reconnect attempts within a single CallTool/ListTools
	// when a down-signal is detected. Defaults to 3 when unset.
	MaxFailures int `yaml:"max_failures" mapstructure:"max_failures" json:"max_failures"`
}

// MCPConfig defines the top-level configuration for all MCP servers.
// This struct can be unmarshaled from a YAML configuration file and
// is used to initialize the MCP client registry.
type MCPConfig struct {
	// Enabled determines whether MCP integration is active
	// When false, no MCP servers will be initialized or connected
	Enabled bool `yaml:"enabled" mapstructure:"enabled" json:"enabled"`

	// Servers is a map of server names to their configurations
	// The server name is used as a unique identifier for logging and management
	// Example: map[string]*MCPServerConfig{"task-master": {...}}
	Servers map[string]*MCPServerConfig `yaml:"servers" mapstructure:"servers" json:"servers"`
}

// GetTimeout returns the timeout duration, defaulting to 30 seconds if not set.
func (m *MCPServerConfig) GetTimeout() time.Duration {
	if m.Timeout == 0 {
		return 30 * time.Second
	}
	return m.Timeout
}

// GetMaxFailures returns the max reconnect attempts per CallTool/ListTools,
// defaulting to 3 when unset or non-positive.
func (m *MCPServerConfig) GetMaxFailures() int {
	if m.MaxFailures <= 0 {
		return 3
	}
	return m.MaxFailures
}

// DefaultMCPConfig returns the default MCP configuration.
func DefaultMCPConfig() MCPConfig {
	return MCPConfig{
		Enabled: false,
		Servers: make(map[string]*MCPServerConfig),
	}
}

// Validate checks if the MCP server configuration is valid.
// This performs basic validation before attempting to connect to the server.
func (c *MCPServerConfig) Validate() error {
	if c.URL == "" {
		if c.Command == "" {
			return newInvalidConfigError("server command cannot be empty")
		}
		if c.Token != "" {
			return newInvalidConfigError("token requires a remote URL")
		}
	} else {
		if c.Command != "" || len(c.Args) != 0 || len(c.Env) != 0 {
			return newInvalidConfigError("remote URL cannot be combined with command, args or env")
		}
		u, err := url.Parse(c.URL)
		if err != nil || u.Hostname() == "" || (u.Scheme != "http" && u.Scheme != "https") || u.User != nil || u.Fragment != "" || u.Query().Has("access_token") {
			return newInvalidConfigError("remote URL must be an absolute HTTP(S) endpoint without credentials, access_token query or fragment")
		}
		if c.Token != "" && u.Scheme != "https" {
			return newInvalidConfigError("bearer token requires HTTPS")
		}
		if strings.ContainsAny(c.Token, "\r\n\t ") || (c.Token != "" && strings.TrimRight(c.Token, "=") == "") {
			return newInvalidConfigError("invalid bearer token")
		}
		for _, ch := range strings.TrimRight(c.Token, "=") {
			if !((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || strings.ContainsRune("-._~+/", ch)) {
				return newInvalidConfigError("invalid bearer token")
			}
		}
	}
	if c.MaxFailures < 0 {
		return newInvalidConfigError(
			"max_failures must not be negative (got %d); use a positive value or omit it to use the default of 3",
			c.MaxFailures,
		)
	}
	return nil
}

// EnvSlice returns the environment variables as a slice of "KEY=value" strings.
// This format is required by os/exec.Cmd.Env and MCP client libraries.
// If env is nil or empty, returns an empty slice.
func (c *MCPServerConfig) EnvSlice() []string {
	if c.Env == nil {
		return []string{}
	}
	envSlice := make([]string, 0, len(c.Env))
	for k, v := range c.Env {
		envSlice = append(envSlice, k+"="+v)
	}
	return envSlice
}

// BuildCommandArgs constructs the complete command argument list for MCP server.
// This combines the base Args with AllowedDirectories in the correct order.
// Result is suitable for passing to exec.Cmd or subprocess creation.
func (c *MCPServerConfig) BuildCommandArgs() []string {
	// Start with configured args (nil-safe)
	args := []string{}
	if c.Args != nil {
		args = append(args, c.Args...)
	}

	// Append allowed directories if any
	// if len(c.AllowedDirectories) > 0 {
	// 	args = append(args, c.AllowedDirectories...)
	// }

	return args
}
