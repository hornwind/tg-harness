package config

import "time"

// AgentPoolConfig holds configuration for the global agent pool.
// The pool manages concurrent execution of lightweight AI agents.
type AgentPoolConfig struct {
	// MaxWorkers is the maximum number of concurrent workers.
	// Default: 32
	MaxWorkers int `yaml:"max_workers" mapstructure:"max_workers"`

	// QueueSize is the task queue size.
	// Default: 32
	QueueSize int `yaml:"queue_size" mapstructure:"queue_size"`

	// NonBlocking enables non-blocking submission mode.
	// Default: true (returns ErrPoolFull when queue is full)
	NonBlocking bool `yaml:"non_blocking" mapstructure:"non_blocking"`

	// TaskTimeout is the per-task execution timeout.
	// Format: "30m", "1h", etc.
	// Default: 60 minutes
	TaskTimeout string `yaml:"task_timeout" mapstructure:"task_timeout"`
}

// GetTaskTimeout returns the parsed task timeout duration.
func (a *AgentPoolConfig) GetTaskTimeout() (time.Duration, error) {
	if a.TaskTimeout == "" {
		return 60 * time.Minute, nil
	}
	return time.ParseDuration(a.TaskTimeout)
}

// DefaultAgentPoolConfig returns the default agent pool configuration.
func DefaultAgentPoolConfig() AgentPoolConfig {
	return AgentPoolConfig{
		MaxWorkers:  32,
		QueueSize:   32,
		NonBlocking: true,
		TaskTimeout: "60m",
	}
}

// GetAgentPoolConfig returns the AgentPool configuration from the main config.
func (c *Config) GetAgentPoolConfig() *AgentPoolConfig {
	return &c.AgentPool
}
