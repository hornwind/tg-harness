package agentpool

import (
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
)

// resolveOpts applies a slice of functional options onto defaultOptions(),
// returning the resolved value for assertions.
func resolveOpts(opts []Option) Options {
	o := defaultOptions()
	for _, opt := range opts {
		opt(&o)
	}
	return o
}

// TestConfigToOptions guards the config->options translation that an
// init-timing bug previously bypassed: the pool always used the 5m default
// instead of the configured agent_pool.task_timeout, which prematurely killed
// long wiki compilations. See manager.go newManager()/configToOptions().
func TestConfigToOptions(t *testing.T) {
	t.Run("nil config yields no options so New applies defaults", func(t *testing.T) {
		assert.Nil(t, configToOptions(nil))
	})

	t.Run("configured taskTimeout is honored", func(t *testing.T) {
		cfg := &config.AgentPoolConfig{
			MaxWorkers:  7,
			QueueSize:   42,
			NonBlocking: true,
			TaskTimeout: "15m",
		}
		o := resolveOpts(configToOptions(cfg))
		assert.Equal(t, 15*time.Minute, o.TaskTimeout, "configured taskTimeout must win over the default")
		assert.Equal(t, 7, o.MaxWorkers)
		assert.Equal(t, 42, o.QueueSize)
		assert.True(t, o.NonBlocking)
	})

	t.Run("empty taskTimeout falls back to 60m", func(t *testing.T) {
		o := resolveOpts(configToOptions(&config.AgentPoolConfig{TaskTimeout: ""}))
		assert.Equal(t, 60*time.Minute, o.TaskTimeout)
	})

	t.Run("invalid taskTimeout falls back to 60m", func(t *testing.T) {
		o := resolveOpts(configToOptions(&config.AgentPoolConfig{TaskTimeout: "not-a-duration"}))
		assert.Equal(t, 60*time.Minute, o.TaskTimeout)
	})
}

// TestDefaultTaskTimeoutIs60m prevents the 5m default from regressing.
func TestDefaultTaskTimeoutIs60m(t *testing.T) {
	assert.Equal(t, 60*time.Minute, defaultOptions().TaskTimeout)
}

// TestDefaultOptionsCapacity pins the library capacity defaults: 32 workers
// as headroom for wide fan-out, queue depth unchanged, blocking by default.
func TestDefaultOptionsCapacity(t *testing.T) {
	o := defaultOptions()
	assert.Equal(t, 32, o.MaxWorkers)
	assert.Equal(t, 100, o.QueueSize)
	assert.False(t, o.NonBlocking)
}
