package agentpool

import (
	"sync"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// ManagerConfig holds configuration for the singleton pool.
type ManagerConfig struct {
	// Options are pool configuration options (workers, queue size, etc.)
	Options []Option
}

// Manager wraps AgentPool with singleton lifecycle management.
// It provides global access to a shared AgentPool instance.
type Manager struct {
	pool   *AgentPool
	config ManagerConfig
}

var (
	defaultManager *Manager
	managerOnce    sync.Once
)

// Initialize creates the singleton Manager with custom configuration.
// Must be called before GetManager() for custom configuration to take effect.
// If GetManager() is called first, defaults are used and this call becomes a no-op.
//
// Thread-safe via sync.Once - subsequent calls are no-ops.
//
// Example:
//
//	cfg := agentpool.ManagerConfig{
//	    Options: []agentpool.Option{
//	        agentpool.WithMaxWorkers(20),
//	        agentpool.WithQueueSize(200),
//	    },
//	}
//	agentpool.Initialize(cfg)
func Initialize(cfg ManagerConfig) {
	managerOnce.Do(func() {
		defaultManager = &Manager{
			pool:   New(cfg.Options...),
			config: cfg,
		}
		logging.GetLogger().Info("global agent pool singleton created")
	})
}

// GetManager returns the singleton Manager instance.
//
// On first call it builds the pool from configuration when config has been
// loaded (the normal runtime case), and otherwise falls back to defaults.
// Initialize() may be called before the first GetManager() to supply custom
// options explicitly; whichever runs first wins (sync.Once).
//
// Example:
//
//	pool := agentpool.GetManager().Pool()
//	pool.Submit(task)
func GetManager() *Manager {
	managerOnce.Do(func() {
		defaultManager = newManager()
	})
	return defaultManager
}

// Pool returns the underlying AgentPool for task submission.
//
// Example:
//
//	pool := agentpool.GetManager().Pool()
//	err := pool.Submit(&agentpool.AgentTask{...})
func (m *Manager) Pool() *AgentPool {
	return m.pool
}

// Shutdown gracefully stops the pool, waiting for in-flight tasks.
// This is the recommended shutdown method.
//
// After Shutdown():
//   - No new tasks are accepted (Submit returns ErrPoolStopped)
//   - All in-flight tasks complete
//   - All callbacks are called
func (m *Manager) Shutdown() {
	m.pool.StopAndWait()
	logging.GetLogger().Info("global agent pool shutdown complete")
}

// ShutdownWithTimeout stops the pool with a deadline.
// Returns true if shutdown completed before timeout, false otherwise.
//
// Even if timeout is reached, the pool is stopped and no new tasks are accepted.
//
// Example:
//
//	if !agentpool.GetManager().ShutdownWithTimeout(5 * time.Second) {
//	    log.Warn("some tasks did not complete within timeout")
//	}
func (m *Manager) ShutdownWithTimeout(timeout time.Duration) bool {
	completed := m.pool.StopAndWaitTimeout(timeout)
	if completed {
		logging.GetLogger().Info("global agent pool shutdown complete")
	} else {
		logging.GetLogger().Warn("global agent pool shutdown timed out")
	}
	return completed
}

// newManager builds the singleton Manager, preferring config-derived options
// when configuration has been loaded and otherwise falling back to defaults.
//
// It must run inside managerOnce.Do. It deliberately does not call Initialize()
// (which also locks managerOnce) to avoid a re-entrant deadlock.
//
// Config is loaded during cobra OnInitialize (internal/cmd/cmd.go), which runs
// after package init, so GetManager() picks up config on its first call from
// any runtime handler (all current callers run post-startup).
func newManager() *Manager {
	var (
		opts   []Option
		source string
	)
	if config.IsInitialized() {
		opts = configToOptions(config.GetConfig().GetAgentPoolConfig())
		source = "config"
	} else {
		source = "defaults"
	}
	pool := New(opts...)
	// Log the resolved per-task timeout so a misconfigured deadline (the class
	// of bug where config is silently ignored) is immediately visible.
	logging.GetLogger().
		WithString("source", source).
		WithString("taskTimeout", pool.options.TaskTimeout.String()).
		Info("global agent pool singleton created")
	return &Manager{pool: pool, config: ManagerConfig{Options: opts}}
}

// configToOptions translates agent pool config into functional options.
// Pure (no singleton state) so it can be unit-tested directly. Returns nil for
// a nil config so New() applies defaultOptions().
func configToOptions(cfg *config.AgentPoolConfig) []Option {
	if cfg == nil {
		return nil
	}
	taskTimeout, err := cfg.GetTaskTimeout()
	if err != nil {
		logging.GetLogger().WithError(err).WithString("default", "60m").
			Warn("failed to parse agentPool.taskTimeout, using default")
		taskTimeout = 60 * time.Minute
	}
	return []Option{
		WithMaxWorkers(cfg.MaxWorkers),
		WithQueueSize(cfg.QueueSize),
		WithNonBlocking(cfg.NonBlocking),
		WithTaskTimeout(taskTimeout),
		WithLogger(logging.GetLogger()),
	}
}
