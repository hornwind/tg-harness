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
// Initializes with defaults on first call if Initialize() wasn't called.
//
// Example:
//
//	pool := agentpool.GetManager().Pool()
//	pool.Submit(task)
func GetManager() *Manager {
	managerOnce.Do(func() {
		defaultManager = &Manager{
			pool:   New(), // defaults from options.go
			config: ManagerConfig{},
		}
		logging.GetLogger().Info("global agent pool singleton created with defaults")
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

func init() {
	// Auto-initialize from config if already loaded.
	// If config is not initialized yet, GetManager() will use defaults
	// on first call. This allows flexible import order.
	if config.IsInitialized() {
		initializeFromConfig()
	}
}

// initializeFromConfig creates the manager from config values.
func initializeFromConfig() {
	cfg := config.GetConfig().GetAgentPoolConfig()

	taskTimeout, err := cfg.GetTaskTimeout()
	if err != nil {
		logging.GetLogger().WithError(err).WithString("default", "30m").
			Warn("failed to parse agentPool.taskTimeout, using default")
		taskTimeout = 30 * time.Minute
	}

	managerCfg := ManagerConfig{
		Options: []Option{
			WithMaxWorkers(cfg.MaxWorkers),
			WithQueueSize(cfg.QueueSize),
			WithNonBlocking(cfg.NonBlocking),
			WithTaskTimeout(taskTimeout),
			WithLogger(logging.GetLogger()),
		},
	}

	Initialize(managerCfg)
}
