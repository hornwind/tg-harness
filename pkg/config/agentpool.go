package config

import "time"

// AgentPoolConfig holds configuration for the global agent pool.
// The pool manages concurrent execution of lightweight AI agents.
type AgentPoolConfig struct {
	// MaxWorkers is the maximum number of concurrent workers.
	// Default: 20
	MaxWorkers int `yaml:"maxWorkers" mapstructure:"maxWorkers"`

	// QueueSize is the task queue size.
	// Default: 5 (small queue with backpressure)
	QueueSize int `yaml:"queueSize" mapstructure:"queueSize"`

	// NonBlocking enables non-blocking submission mode.
	// Default: true (returns ErrPoolFull when queue is full)
	NonBlocking bool `yaml:"nonBlocking" mapstructure:"nonBlocking"`

	// TaskTimeout is the per-task execution timeout.
	// Format: "30m", "1h", etc.
	// Default: 30 minutes
	TaskTimeout string `yaml:"taskTimeout" mapstructure:"taskTimeout"`
}

// GetTaskTimeout returns the parsed task timeout duration.
func (a *AgentPoolConfig) GetTaskTimeout() (time.Duration, error) {
	if a.TaskTimeout == "" {
		return 30 * time.Minute, nil
	}
	return time.ParseDuration(a.TaskTimeout)
}

// DefaultAgentPoolConfig returns the default agent pool configuration.
func DefaultAgentPoolConfig() AgentPoolConfig {
	return AgentPoolConfig{
		MaxWorkers:  20,
		QueueSize:   5,
		NonBlocking: true,
		TaskTimeout: "30m",
	}
}

// GetAgentPoolConfig returns the AgentPool configuration from the main config.
func (c *Config) GetAgentPoolConfig() *AgentPoolConfig {
	return &c.AgentPool
}