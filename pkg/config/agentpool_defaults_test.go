package config

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

// TestDefaultAgentPoolConfig pins the capacity defaults: 32 workers and a
// 32-slot queue as headroom for wide fan-out, non-blocking overflow, and the
// unchanged 30m task timeout.
func TestDefaultAgentPoolConfig(t *testing.T) {
	cfg := DefaultAgentPoolConfig()
	assert.Equal(t, 32, cfg.MaxWorkers)
	assert.Equal(t, 32, cfg.QueueSize)
	assert.True(t, cfg.NonBlocking)
	assert.Equal(t, "30m", cfg.TaskTimeout)
}
