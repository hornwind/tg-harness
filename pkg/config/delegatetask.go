package config

import (
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/pkg/logging"
)

const (
	// delegateTaskDefaultTimeout is used when no timeout is configured and
	// when a configured value falls below the floor.
	delegateTaskDefaultTimeout = 70 * time.Minute

	// delegateTaskTimeoutFloor is the minimum accepted timeout. Values below
	// it fall back to the default with a warning: shorter caps were found to
	// kill legitimate subagent workloads.
	delegateTaskTimeoutFloor = 60 * time.Minute
)

// DelegateTaskConfig holds configuration for the delegate_task tool.
type DelegateTaskConfig struct {
	MaxDepth int `yaml:"max_depth" mapstructure:"max_depth"`
	// Timeout is the per-task execution timeout as a duration string
	// ("70m", "90s", etc). Empty selects the default; values below a 60m
	// floor fall back to the default with a warning.
	Timeout string `yaml:"timeout" mapstructure:"timeout"`
}

// GetTimeout returns the parsed delegate_task timeout. An empty string
// selects the 70m default. A parse failure returns the error for the caller
// to handle. A parsed value below the 60m floor falls back to the 70m
// default with a warning log, so every consumer gets the floor for free.
func (d *DelegateTaskConfig) GetTimeout() (time.Duration, error) {
	if d.Timeout == "" {
		return delegateTaskDefaultTimeout, nil
	}
	parsed, err := time.ParseDuration(d.Timeout)
	if err != nil {
		return 0, fmt.Errorf("invalid delegate_task timeout %q: %w", d.Timeout, err)
	}
	if parsed < delegateTaskTimeoutFloor {
		logging.GetLogger().
			WithString("component", "config").
			WithString("configured", d.Timeout).
			WithString("floor", delegateTaskTimeoutFloor.String()).
			WithString("fallback", delegateTaskDefaultTimeout.String()).
			Warn("delegate_task timeout is below the 60m floor; falling back to the default")
		return delegateTaskDefaultTimeout, nil
	}
	return parsed, nil
}

// DefaultDelegateTaskConfig returns the default delegate_task configuration.
func DefaultDelegateTaskConfig() DelegateTaskConfig {
	return DelegateTaskConfig{
		MaxDepth: 1, Timeout: "70m",
	}
}

// GetDelegateTaskConfig returns the delegate_task configuration from the
// main config. Read it at use time, never at package initialization.
func (c *Config) GetDelegateTaskConfig() *DelegateTaskConfig {
	return &c.DelegateTask
}
