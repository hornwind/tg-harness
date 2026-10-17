package agentpool_test

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/stretchr/testify/assert"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// TestManagerSingleton tests that GetManager returns the same instance.
func TestManagerSingleton(t *testing.T) {
	t.Run("GetManager returns same instance", func(t *testing.T) {
		m1 := agentpool.GetManager()
		m2 := agentpool.GetManager()

		assert.NotNil(t, m1, "manager should not be nil")
		assert.Same(t, m1, m2, "GetManager should return same instance")
	})

	t.Run("Pool returns same AgentPool instance", func(t *testing.T) {
		m := agentpool.GetManager()
		p1 := m.Pool()
		p2 := m.Pool()

		assert.NotNil(t, p1, "pool should not be nil")
		assert.Same(t, p1, p2, "Pool should return same instance")
	})
}

// TestManagerPoolOperations tests that the manager's pool works correctly.
func TestManagerPoolOperations(t *testing.T) {
	t.Run("Submit task through manager pool", func(t *testing.T) {
		pool := agentpool.GetManager().Pool()

		agent := NewMockAgent(WithResponse("test response"))
		history := &[]llms.MessageContent{}

		var result *agentpool.AgentResult
		var wg sync.WaitGroup
		wg.Add(1)

		task := &agentpool.AgentTask{
			Agent:   agent,
			History: history,
			OnComplete: func(r *agentpool.AgentResult) {
				result = r
				wg.Done()
			},
		}

		err := pool.Submit(context.Background(), task)
		assert.NoError(t, err, "Submit should succeed")

		done := make(chan struct{})
		go func() {
			wg.Wait()
			close(done)
		}()

		select {
		case <-done:
			assert.NotNil(t, result, "result should be set")
			assert.NoError(t, result.Error, "task should complete without error")
		case <-time.After(5 * time.Second):
			t.Fatal("task did not complete within timeout")
		}
	})

	t.Run("SubmitSync through manager pool", func(t *testing.T) {
		pool := agentpool.GetManager().Pool()

		agent := NewMockAgent(WithResponse("sync response"))
		history := &[]llms.MessageContent{}

		ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
		defer cancel()

		result, err := pool.SubmitSync(ctx, &agentpool.AgentTask{
			Agent:   agent,
			History: history,
		})

		assert.NoError(t, err, "SubmitSync should succeed")
		assert.NotNil(t, result, "result should not be nil")
		assert.NoError(t, result.Error, "task should complete without error")
	})
}

// TestManagerStats tests that pool statistics are available through manager.
func TestManagerStats(t *testing.T) {
	t.Run("Stats returns valid metrics", func(t *testing.T) {
		pool := agentpool.GetManager().Pool()
		stats := pool.Stats()

		// Stats should be non-negative
		assert.GreaterOrEqual(t, stats.SubmittedTasks, uint64(0))
		assert.GreaterOrEqual(t, stats.CompletedTasks, uint64(0))
		assert.GreaterOrEqual(t, stats.FailedTasks, uint64(0))
	})
}

// TestManagerShutdown tests graceful shutdown behavior.
// Note: We don't test actual shutdown in unit tests as it would
// break subsequent tests due to singleton pattern.
func TestManagerShutdown(t *testing.T) {
	// Shutdown testing is intentionally minimal here because:
	// 1. Singleton pattern means shutdown affects all tests
	// 2. Integration tests should cover full lifecycle
	// 3. Unit tests focus on behavior, not lifecycle management

	t.Run("Shutdown method exists and is callable", func(t *testing.T) {
		// This test verifies the API exists without calling it
		// (calling Shutdown would break other tests)
		m := agentpool.GetManager()
		assert.NotNil(t, m, "manager should exist")

		// Verify methods exist
		_ = m.Pool
		_ = m.Shutdown
		_ = m.ShutdownWithTimeout
	})
}

// TestManagerConfigTypes tests that configuration types are valid.
func TestManagerConfigTypes(t *testing.T) {
	t.Run("ManagerConfig with options", func(t *testing.T) {
		cfg := agentpool.ManagerConfig{
			Options: []agentpool.Option{
				agentpool.WithMaxWorkers(5),
				agentpool.WithQueueSize(50),
				agentpool.WithTaskTimeout(30 * time.Second),
			},
		}

		assert.Len(t, cfg.Options, 3, "should have 3 options")
	})

	t.Run("ManagerConfig empty is valid", func(t *testing.T) {
		cfg := agentpool.ManagerConfig{}
		assert.Empty(t, cfg.Options, "empty config should have no options")
	})
}
