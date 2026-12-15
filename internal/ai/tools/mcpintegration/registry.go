package mcpintegration

import (
	"fmt"
	"sync"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
)

var (
	// Global MCP client registry instance
	globalRegistry *MCPClientRegistry

	// once ensures the global registry is initialized only once
	once sync.Once
)

// MCPClientRegistry manages MCP client instances with thread-safe operations.
// This follows the singleton registry pattern used in internal/ai/core/registry.go
//
// The registry provides lazy initialization of MCP clients, meaning that clients
// are only created when first requested via Get(). This defers the overhead of
// establishing connections until the tools are actually needed.
type MCPClientRegistry struct {
	// clients stores the registered MCP clients by server name
	clients map[string]*MCPClient

	// configs stores the server configurations for deferred client creation
	configs map[string]*MCPServerConfig

	// mu protects concurrent access to the clients and configs maps
	// Using sync.RWMutex for efficient read-heavy access patterns
	mu sync.RWMutex
}

// NewMCPClientRegistry creates a new MCP client registry instance.
func NewMCPClientRegistry() *MCPClientRegistry {
	return &MCPClientRegistry{
		clients: make(map[string]*MCPClient),
		configs: make(map[string]*MCPServerConfig),
	}
}

// GetMCPClientRegistry returns the global MCP client registry singleton instance.
// This method uses sync.Once to ensure the registry is initialized only once,
// even when called from multiple goroutines concurrently.
func GetMCPClientRegistry() *MCPClientRegistry {
	once.Do(func() {
		globalRegistry = NewMCPClientRegistry()
		logging.GetLogger().Info("global MCP client registry created")
	})
	return globalRegistry
}

// Register registers a new MCP server configuration with the registry.
// The client is not created immediately - it will be created lazily when first
// requested via Get(). This allows the registry to be configured without
// establishing connections until needed.
//
// If a server with the same name already exists, it will be overwritten with
// a warning log entry.
func (r *MCPClientRegistry) Register(name string, config *MCPServerConfig) error {
	if name == "" {
		return fmt.Errorf("server name cannot be empty")
	}
	if config == nil {
		return fmt.Errorf("cannot register nil config")
	}

	// Validate configuration
	if err := config.Validate(); err != nil {
		return fmt.Errorf("invalid MCP server config: %w", err)
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	// Check if client already exists
	if existingClient, clientExists := r.clients[name]; clientExists {
		logging.GetLogger().Warnf("MCP client %s already exists, shutting down and replacing", name)
		// Set shutdown + Disconnect atomically w.r.t. any in-flight Reconnect
		// on the same client. Reconnect holds c.mu across its
		// shutdown-guard check AND its connectLocked WRITE of c.client; if
		// this teardown runs without c.mu, an in-flight Reconnect that
		// passed the guard BEFORE the flag was set proceeds to WRITE
		// c.client (connectLocked, mcp.go) while Disconnect reads it ->
		// DATA RACE. Wrap both steps in client.mu so they are atomic
		// w.r.t. the mu-protected reconnect window. Disconnect itself does
		// NOT acquire mu (Reconnect calls it under mu), so this cannot
		// self-deadlock.
		existingClient.mu.Lock()
		existingClient.shutdown.Store(true)
		err := existingClient.disconnectLocked()
		existingClient.mu.Unlock()
		if err != nil {
			logging.GetLogger().WithError(err).WithString("server", name).Warn("failed to shutdown existing MCP client")
		}
	}

	// Check if config already exists
	if _, configExists := r.configs[name]; configExists {
		logging.GetLogger().Warnf("MCP server config %s already exists, overwriting", name)
	}

	// Store config for lazy initialization
	r.configs[name] = config

	logging.GetLogger().Infof("MCP server config %s registered successfully", name)
	return nil
}

// Get retrieves an MCP client by name, creating it lazily if needed.
// This method implements the double-checked locking pattern for efficient
// concurrent access. First attempts to retrieve from cache with a read lock.
// If not found, checks for a registered config to create the client on-demand.
func (r *MCPClientRegistry) Get(name string) (*MCPClient, error) {
	if name == "" {
		return nil, fmt.Errorf("server name cannot be empty")
	}

	// First check: read lock for cache lookup
	r.mu.RLock()
	client, exists := r.clients[name]
	if exists {
		r.mu.RUnlock()
		logging.GetLogger().Debugf("MCP client %s retrieved successfully", name)
		return client, nil
	}

	// Client not in cache, check for config
	config, hasConfig := r.configs[name]

	if !hasConfig {
		r.mu.RUnlock()
		logging.GetLogger().Debugf("MCP server config %s not found", name)
		return nil, fmt.Errorf("%w: %s", ErrServerNotFound, name)
	}

	r.mu.RUnlock()

	// Acquire write lock for client creation and caching
	r.mu.Lock()
	defer r.mu.Unlock()

	// Double-check: another goroutine might have created it while we waited
	if client, exists := r.clients[name]; exists {
		logging.GetLogger().Debugf("MCP client '%s' found in cache after lock acquisition", name)
		return client, nil
	}

	// Create client via config
	logging.GetLogger().Infof("Creating MCP client '%s' via config", name)
	createdClient, err := NewMCPClient(name, config)

	if err != nil {
		logging.GetLogger().WithError(err).WithString("server", name).Error("Failed to create MCP client from config")
		return nil, fmt.Errorf("failed to create MCP client for '%s': %w", name, err)
	}

	if createdClient == nil {
		return nil, fmt.Errorf("MCP client creation returned nil for '%s'", name)
	}

	// Cache the created client
	r.clients[name] = createdClient
	logging.GetLogger().Debugf("MCP client '%s' created and cached successfully", name)

	return createdClient, nil
}

// ListServers returns all registered MCP server names.
// This returns both initialized clients and pending configs.
func (r *MCPClientRegistry) ListServers() []string {
	r.mu.RLock()
	defer r.mu.RUnlock()

	serverNames := make([]string, 0, len(r.configs))
	for name := range r.configs {
		serverNames = append(serverNames, name)
	}

	logging.GetLogger().Debugf("listed %d MCP servers: %v", len(serverNames), serverNames)
	return serverNames
}

// Shutdown disconnects all MCP clients and clears the registry.
// This should be called during application shutdown to ensure clean
// disconnection from all MCP servers.
//
// Each client's shutdown flag is set BEFORE Disconnect so an in-flight
// Reconnect's shutdown guard trips before respawning (closing the
// teardown-vs-inflight-reconnect race).
func (r *MCPClientRegistry) Shutdown() error {
	r.mu.Lock()
	defer r.mu.Unlock()

	var firstErr error
	shutdownCount := 0

	for name, client := range r.clients {
		// Set shutdown + Disconnect atomically w.r.t. any in-flight
		// Reconnect on the same client. Reconnect holds c.mu across its
		// shutdown-guard check AND its connectLocked WRITE of c.client; an
		// unwrapped teardown here races an in-flight Reconnect that passed
		// the guard BEFORE the flag was set (it proceeds to WRITE c.client
		// in connectLocked while Disconnect READS it). Wrap both steps in
		// client.mu. Disconnect itself does NOT acquire mu, so no deadlock.
		client.mu.Lock()
		client.shutdown.Store(true)
		err := client.disconnectLocked()
		client.mu.Unlock()
		if err != nil {
			if firstErr == nil {
				firstErr = err
			}
			logging.GetLogger().WithError(err).WithString("server", name).Warn("failed to shutdown MCP client")
		} else {
			shutdownCount++
		}
	}

	// Clear all maps
	r.clients = make(map[string]*MCPClient)
	r.configs = make(map[string]*MCPServerConfig)

	logging.GetLogger().Infof("MCP client registry shutdown complete, disconnected %d clients", shutdownCount)
	return firstErr
}

// Remove removes an MCP client from the registry.
// The client is disconnected before being removed.
//
// The shutdown flag is set BEFORE Disconnect so an in-flight Reconnect
// aborts its respawn instead of leaking a child after removal.
func (r *MCPClientRegistry) Remove(name string) error {
	if name == "" {
		return fmt.Errorf("server name cannot be empty")
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	client, exists := r.clients[name]
	if exists {
		// Set shutdown + Disconnect atomically w.r.t. any in-flight
		// Reconnect (see Shutdown comment for the race). Disconnect does
		// NOT acquire mu, so wrapping cannot self-deadlock.
		client.mu.Lock()
		client.shutdown.Store(true)
		err := client.disconnectLocked()
		client.mu.Unlock()
		if err != nil {
			logging.GetLogger().WithError(err).WithString("server", name).Warn("failed to disconnect MCP client during removal")
		}
		delete(r.clients, name)
	}

	_, configExists := r.configs[name]
	if configExists {
		delete(r.configs, name)
	}

	if !exists && !configExists {
		logging.GetLogger().Debugf("MCP server %s not found for removal", name)
		return fmt.Errorf("%w: %s", ErrServerNotFound, name)
	}

	logging.GetLogger().Infof("MCP server %s removed successfully", name)
	return nil
}

// InitializeServer creates and registers a new MCP client manager.
// This method validates the configuration, creates a new MCP client,
// and stores it in the registry for later access.
//
// Unlike Register() which defers client creation, this method creates
// the client immediately, making it suitable for use cases where the
// client needs to be available right away.
//
// If a client with the same name already exists, a warning is logged
// and the existing client is replaced with the new one.
//
// Parameters:
//   - name: Unique identifier for this MCP server
//   - config: Server configuration containing command, args, and environment
//
// Returns an error if:
//   - The name is empty
//   - The config is nil
//   - The config validation fails
//   - Client creation fails
func (r *MCPClientRegistry) InitializeServer(name string, config *MCPServerConfig) error {
	if name == "" {
		logging.GetLogger().Error("server name cannot be empty")
		return fmt.Errorf("server name cannot be empty")
	}

	if config == nil {
		logging.GetLogger().WithString("server", name).Error("config cannot be nil")
		return fmt.Errorf("config cannot be nil")
	}

	// Validate configuration before acquiring write lock
	if err := config.Validate(); err != nil {
		return fmt.Errorf("invalid MCP server config: %w", err)
	}

	r.mu.Lock()
	defer r.mu.Unlock()

	// Check if client already exists
	if existingClient, exists := r.clients[name]; exists {
		logging.GetLogger().WithString("server", name).Warn("MCP client already exists, replacing")
		// Set shutdown + Disconnect atomically w.r.t. any in-flight
		// Reconnect on the same client (see Shutdown comment for the race).
		// Disconnect does NOT acquire mu, so wrapping cannot self-deadlock.
		existingClient.mu.Lock()
		existingClient.shutdown.Store(true)
		err := existingClient.disconnectLocked()
		existingClient.mu.Unlock()
		if err != nil {
			logging.GetLogger().WithError(err).WithString("server", name).Warn("failed to disconnect existing MCP client")
		}
	}

	// Create new MCP client immediately
	client, err := NewMCPClient(name, config)
	if err != nil {
		logging.GetLogger().WithError(err).WithString("server", name).Error("failed to create MCP client")
		return fmt.Errorf("failed to create MCP client: %w", err)
	}

	r.clients[name] = client
	r.configs[name] = config // Store config for reference

	logging.GetLogger().WithString("server", name).Info("MCP client initialized and registered successfully")

	return nil
}

// GetManager returns a registered manager by name.
// This method provides thread-safe read access to the registry.
// It is an alias for Get() for compatibility with external callers.
//
// Parameters:
//   - name: The server name to look up
//
// Returns:
//   - *MCPClient: The registered client (if found)
//   - bool: True if the client exists, false otherwise
func (r *MCPClientRegistry) GetManager(name string) (*MCPClient, bool) {
	r.mu.RLock()
	defer r.mu.RUnlock()

	manager, exists := r.clients[name]
	if !exists {
		logging.GetLogger().WithString("server", name).Debug("MCP client not found in registry")
	}

	return manager, exists
}

// CloseAll closes all registered managers.
// This method iterates through all registered clients, disconnects them,
// and clears the registry. This is typically called during application shutdown.
//
// The first error encountered is returned, but all clients are attempted
// to be closed regardless of errors. Errors are logged as they occur.
//
// This is an alias for Shutdown() for compatibility with external callers.
//
// Each client's shutdown flag is set BEFORE Disconnect so an in-flight
// Reconnect aborts its respawn instead of leaking a child.
//
// Returns the first error encountered, or nil if all clients closed successfully.
func (r *MCPClientRegistry) CloseAll() error {
	r.mu.Lock()
	defer r.mu.Unlock()

	var firstErr error
	serverCount := len(r.clients)

	if serverCount == 0 {
		logging.GetLogger().Info("no MCP servers to close")
		return nil
	}

	logging.GetLogger().WithInt("server_count", serverCount).Info("closing all MCP servers")

	for name, client := range r.clients {
		// Set shutdown + Disconnect atomically w.r.t. any in-flight
		// Reconnect (see Shutdown comment for the race). Disconnect does
		// NOT acquire mu, so wrapping cannot self-deadlock.
		client.mu.Lock()
		client.shutdown.Store(true)
		err := client.disconnectLocked()
		client.mu.Unlock()
		if err != nil {
			if firstErr == nil {
				firstErr = err
			}
			logging.GetLogger().WithError(err).WithString("server", name).Error("failed to close MCP manager")
		} else {
			logging.GetLogger().WithString("server", name).Debug("MCP server closed successfully")
		}
	}

	// Clear all maps
	r.clients = make(map[string]*MCPClient)
	r.configs = make(map[string]*MCPServerConfig)

	if firstErr != nil {
		logging.GetLogger().WithError(firstErr).Warn("completed closing MCP servers with errors")
	} else {
		logging.GetLogger().WithInt("closed_count", serverCount).Info("all MCP servers closed successfully")
	}

	return firstErr
}

// InitializeFromConfig initializes all MCP servers from the config package's MCPConfig.
// This function handles the conversion from config.MCPServerConfig to mcpintegration.MCPServerConfig
// and returns the list of successfully initialized server names for tool registration.
//
// This bridge function breaks the import cycle between tools and mcpintegration packages by
// having the mcpintegration package import config (which is at the bottom of the dependency tree)
// rather than having tools import mcpintegration directly.
//
// Parameters:
//   - cfg: The config.MCPConfig containing server configurations
//
// Returns:
//   - []string: List of successfully initialized server names
//   - error: First error encountered (non-fatal, individual server failures are logged)
func InitializeFromConfig(cfg config.MCPConfig) ([]string, error) {
	if !cfg.Enabled {
		logging.GetLogger().Info("MCP is disabled, skipping server initialization")
		return nil, nil
	}

	registry := GetMCPClientRegistry()
	initialized := make([]string, 0, len(cfg.Servers))
	var firstErr error

	for serverName, serverConfig := range cfg.Servers {
		// Convert config.MCPServerConfig to mcpintegration.MCPServerConfig
		// Args and AllowedDirectories are stored separately.
		// They are combined via BuildCommandArgs() when executing the command.
		mcpConfig := &MCPServerConfig{
			Command: serverConfig.Command,
			URL:     serverConfig.URL,
			Token:   serverConfig.Token,
			Args:    serverConfig.Args,
			Env:     serverConfig.Env,
			Timeout: serverConfig.Timeout,
		}

		if err := registry.InitializeServer(serverName, mcpConfig); err != nil {
			if firstErr == nil {
				firstErr = err
			}
			logging.GetLogger().WithError(err).WithString("server", serverName).Warn("Failed to initialize MCP server")
			continue
		}

		logging.GetLogger().Infof("MCP server '%s' initialized successfully", serverName)
		initialized = append(initialized, serverName)
	}

	return initialized, firstErr
}
