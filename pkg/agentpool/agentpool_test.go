package agentpool_test

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// =============================================================================
// T018: Test New constructor
// =============================================================================

func TestNew(t *testing.T) {
	t.Run("default options", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		assert.NotNil(t, pool)
		stats := pool.Stats()
		assert.Equal(t, uint64(0), stats.SubmittedTasks)
	})

	t.Run("with custom max workers", func(t *testing.T) {
		pool := agentpool.New(agentpool.WithMaxWorkers(20))
		defer pool.StopAndWait()

		assert.NotNil(t, pool)
	})

	t.Run("with custom queue size", func(t *testing.T) {
		pool := agentpool.New(agentpool.WithQueueSize(500))
		defer pool.StopAndWait()

		assert.NotNil(t, pool)
	})

	t.Run("with non-blocking mode", func(t *testing.T) {
		pool := agentpool.New(agentpool.WithNonBlocking(true))
		defer pool.StopAndWait()

		assert.NotNil(t, pool)
	})

	t.Run("with custom task timeout", func(t *testing.T) {
		pool := agentpool.New(agentpool.WithTaskTimeout(2 * time.Minute))
		defer pool.StopAndWait()

		assert.NotNil(t, pool)
	})

	t.Run("with multiple options", func(t *testing.T) {
		pool := agentpool.New(
			agentpool.WithMaxWorkers(15),
			agentpool.WithQueueSize(200),
			agentpool.WithTaskTimeout(3*time.Minute),
			agentpool.WithNonBlocking(false),
		)
		defer pool.StopAndWait()

		assert.NotNil(t, pool)
	})

	t.Run("zero max workers uses default", func(t *testing.T) {
		pool := agentpool.New(agentpool.WithMaxWorkers(0))
		defer pool.StopAndWait()

		assert.NotNil(t, pool)
	})

	t.Run("negative max workers uses default", func(t *testing.T) {
		pool := agentpool.New(agentpool.WithMaxWorkers(-5))
		defer pool.StopAndWait()

		assert.NotNil(t, pool)
	})

	t.Run("zero task timeout uses default", func(t *testing.T) {
		pool := agentpool.New(agentpool.WithTaskTimeout(0))
		defer pool.StopAndWait()

		assert.NotNil(t, pool)
	})
}

// =============================================================================
// T019: Test Submit method
// =============================================================================

func TestSubmit(t *testing.T) {
	t.Run("successful submission", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		agent := NewMockAgent()
		history := []llms.MessageContent{}

		var callbackCalled int64
		task := &agentpool.AgentTask{
			Agent:   agent,
			History: &history,
			OnComplete: func(result *agentpool.AgentResult) {
				atomic.AddInt64(&callbackCalled, 1)
				assert.NoError(t, result.Error)
				assert.NotNil(t, result.Response)
			},
		}

		err := pool.Submit(context.Background(), task)
		assert.NoError(t, err)

		// Wait for callback
		assert.Eventually(t, func() bool {
			return atomic.LoadInt64(&callbackCalled) == 1
		}, 2*time.Second, 10*time.Millisecond)

		agent.AssertCalled(t, 1)
	})

	t.Run("nil agent returns error", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		history := []llms.MessageContent{}
		task := &agentpool.AgentTask{
			Agent:   nil,
			History: &history,
		}

		err := pool.Submit(context.Background(), task)
		assert.ErrorIs(t, err, agentpool.ErrInvalidTask)
	})

	t.Run("nil history returns error", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		agent := NewMockAgent()
		task := &agentpool.AgentTask{
			Agent:   agent,
			History: nil,
		}

		err := pool.Submit(context.Background(), task)
		assert.ErrorIs(t, err, agentpool.ErrInvalidTask)
	})

	t.Run("auto-generated task ID", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		agent := NewMockAgent()
		history := []llms.MessageContent{}

		taskIDChan := make(chan string, 1)
		task := &agentpool.AgentTask{
			Agent:   agent,
			History: &history,
			OnComplete: func(result *agentpool.AgentResult) {
				select {
				case taskIDChan <- result.TaskID:
				default:
				}
			},
		}

		err := pool.Submit(context.Background(), task)
		assert.NoError(t, err)

		// Wait for callback
		var taskID string
		select {
		case taskID = <-taskIDChan:
		case <-time.After(2 * time.Second):
			t.Fatal("timeout waiting for callback")
		}

		assert.NotEmpty(t, taskID)
		assert.Equal(t, task.ID, taskID) // Task ID should be set
	})

	t.Run("preserves custom task ID", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		agent := NewMockAgent()
		history := []llms.MessageContent{}

		taskIDChan := make(chan string, 1)
		task := &agentpool.AgentTask{
			ID:      "custom-task-123",
			Agent:   agent,
			History: &history,
			OnComplete: func(result *agentpool.AgentResult) {
				select {
				case taskIDChan <- result.TaskID:
				default:
				}
			},
		}

		err := pool.Submit(context.Background(), task)
		assert.NoError(t, err)

		// Wait for callback
		var taskID string
		select {
		case taskID = <-taskIDChan:
		case <-time.After(2 * time.Second):
			t.Fatal("timeout waiting for callback")
		}

		assert.Equal(t, "custom-task-123", taskID)
	})

	t.Run("submission to stopped pool returns error", func(t *testing.T) {
		pool := agentpool.New()
		pool.StopAndWait()

		agent := NewMockAgent()
		history := []llms.MessageContent{}
		task := &agentpool.AgentTask{
			Agent:   agent,
			History: &history,
		}

		err := pool.Submit(context.Background(), task)
		assert.ErrorIs(t, err, agentpool.ErrPoolStopped)
	})

	t.Run("error in agent execution", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		expectedErr := errors.New("agent error")
		agent := NewMockAgent(WithError(expectedErr))
		history := []llms.MessageContent{}

		errChan := make(chan error, 1)
		task := &agentpool.AgentTask{
			Agent:   agent,
			History: &history,
			OnComplete: func(result *agentpool.AgentResult) {
				select {
				case errChan <- result.Error:
				default:
				}
			},
		}

		err := pool.Submit(context.Background(), task)
		assert.NoError(t, err)

		// Wait for callback
		var resultErr error
		select {
		case resultErr = <-errChan:
		case <-time.After(2 * time.Second):
			t.Fatal("timeout waiting for callback")
		}

		assert.ErrorIs(t, resultErr, expectedErr)
	})

	t.Run("updates stats on completion", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		agent := NewMockAgent()
		history := []llms.MessageContent{}

		var wg sync.WaitGroup
		wg.Add(1)

		task := &agentpool.AgentTask{
			Agent:   agent,
			History: &history,
			OnComplete: func(result *agentpool.AgentResult) {
				wg.Done()
			},
		}

		err := pool.Submit(context.Background(), task)
		assert.NoError(t, err)

		wg.Wait()

		stats := pool.Stats()
		assert.Equal(t, uint64(1), stats.SubmittedTasks)
		assert.Equal(t, uint64(1), stats.CompletedTasks)
		assert.Equal(t, uint64(0), stats.FailedTasks)
	})

	t.Run("updates failed count on error", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		agent := NewMockAgent(WithError(errors.New("fail")))
		history := []llms.MessageContent{}

		var wg sync.WaitGroup
		wg.Add(1)

		task := &agentpool.AgentTask{
			Agent:   agent,
			History: &history,
			OnComplete: func(result *agentpool.AgentResult) {
				wg.Done()
			},
		}

		err := pool.Submit(context.Background(), task)
		assert.NoError(t, err)

		wg.Wait()

		stats := pool.Stats()
		assert.Equal(t, uint64(1), stats.SubmittedTasks)
		assert.Equal(t, uint64(1), stats.CompletedTasks)
		assert.Equal(t, uint64(1), stats.FailedTasks)
	})

	t.Run("with LLM options", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		agent := NewMockAgent()
		history := []llms.MessageContent{}

		var wg sync.WaitGroup
		wg.Add(1)

		task := &agentpool.AgentTask{
			Agent:   agent,
			History: &history,
			LLMOptions: []llms.CallOption{
				llms.WithTemperature(0.7),
			},
			OnComplete: func(result *agentpool.AgentResult) {
				wg.Done()
			},
		}

		err := pool.Submit(context.Background(), task)
		assert.NoError(t, err)

		wg.Wait()

		// Verify options were passed
		assert.Len(t, agent.CallHistory, 1)
	})
}

// =============================================================================
// T020: Test SubmitSync method
// =============================================================================

func TestSubmitSync(t *testing.T) {
	t.Run("successful synchronous submission", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		agent := NewMockAgent()
		history := []llms.MessageContent{}

		task := &agentpool.AgentTask{
			Agent:   agent,
			History: &history,
		}

		ctx := context.Background()
		result, err := pool.SubmitSync(ctx, task)

		assert.NoError(t, err)
		assert.NotNil(t, result)
		assert.NoError(t, result.Error)
		assert.NotNil(t, result.Response)
	})

	t.Run("nil agent returns error", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		history := []llms.MessageContent{}
		task := &agentpool.AgentTask{
			Agent:   nil,
			History: &history,
		}

		ctx := context.Background()
		result, err := pool.SubmitSync(ctx, task)

		assert.ErrorIs(t, err, agentpool.ErrInvalidTask)
		assert.Nil(t, result)
	})

	t.Run("nil history returns error", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		agent := NewMockAgent()
		task := &agentpool.AgentTask{
			Agent:   agent,
			History: nil,
		}

		ctx := context.Background()
		result, err := pool.SubmitSync(ctx, task)

		assert.ErrorIs(t, err, agentpool.ErrInvalidTask)
		assert.Nil(t, result)
	})

	t.Run("returns agent error", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		expectedErr := errors.New("agent error")
		agent := NewMockAgent(WithError(expectedErr))
		history := []llms.MessageContent{}

		task := &agentpool.AgentTask{
			Agent:   agent,
			History: &history,
		}

		ctx := context.Background()
		result, err := pool.SubmitSync(ctx, task)

		// SubmitSync returns result.Error as second return value
		assert.Error(t, err)
		assert.NotNil(t, result)
		assert.ErrorIs(t, result.Error, expectedErr)
	})

	t.Run("context cancellation", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		agent := NewMockAgent(WithDelay(5 * time.Second))
		history := []llms.MessageContent{}

		task := &agentpool.AgentTask{
			Agent:   agent,
			History: &history,
		}

		ctx, cancel := context.WithTimeout(context.Background(), 50*time.Millisecond)
		defer cancel()

		result, err := pool.SubmitSync(ctx, task)

		assert.ErrorIs(t, err, context.DeadlineExceeded)
		assert.Nil(t, result)
	})

	t.Run("submission to stopped pool returns error", func(t *testing.T) {
		pool := agentpool.New()
		pool.StopAndWait()

		agent := NewMockAgent()
		history := []llms.MessageContent{}
		task := &agentpool.AgentTask{
			Agent:   agent,
			History: &history,
		}

		ctx := context.Background()
		result, err := pool.SubmitSync(ctx, task)

		assert.ErrorIs(t, err, agentpool.ErrPoolStopped)
		assert.Nil(t, result)
	})

	t.Run("calls OnComplete callback", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		agent := NewMockAgent()
		history := []llms.MessageContent{}

		var callbackCalled int64
		task := &agentpool.AgentTask{
			Agent:   agent,
			History: &history,
			OnComplete: func(result *agentpool.AgentResult) {
				atomic.AddInt64(&callbackCalled, 1)
			},
		}

		ctx := context.Background()
		result, err := pool.SubmitSync(ctx, task)

		assert.NoError(t, err)
		assert.NotNil(t, result)
		assert.Equal(t, int64(1), atomic.LoadInt64(&callbackCalled))
	})

	t.Run("auto-generates task ID", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		agent := NewMockAgent()
		history := []llms.MessageContent{}

		task := &agentpool.AgentTask{
			Agent:   agent,
			History: &history,
		}

		ctx := context.Background()
		result, err := pool.SubmitSync(ctx, task)

		assert.NoError(t, err)
		assert.NotNil(t, result)
		assert.NotEmpty(t, result.TaskID)
	})
}

// =============================================================================
// T021: Test SubmitGroup method
// =============================================================================

func TestSubmitGroup(t *testing.T) {
	t.Run("successful group submission", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		agent1 := NewMockAgent()
		agent2 := NewMockAgent()
		agent3 := NewMockAgent()

		history1 := []llms.MessageContent{}
		history2 := []llms.MessageContent{}
		history3 := []llms.MessageContent{}

		var completedCount int64

		tasks := []*agentpool.AgentTask{
			{ID: "task-1", Agent: agent1, History: &history1, OnComplete: func(r *agentpool.AgentResult) { atomic.AddInt64(&completedCount, 1) }},
			{ID: "task-2", Agent: agent2, History: &history2, OnComplete: func(r *agentpool.AgentResult) { atomic.AddInt64(&completedCount, 1) }},
			{ID: "task-3", Agent: agent3, History: &history3, OnComplete: func(r *agentpool.AgentResult) { atomic.AddInt64(&completedCount, 1) }},
		}

		err := pool.SubmitGroup(context.Background(), tasks)
		assert.NoError(t, err)

		// Wait for all tasks to complete
		assert.Eventually(t, func() bool {
			return atomic.LoadInt64(&completedCount) == 3
		}, 2*time.Second, 10*time.Millisecond)

		agent1.AssertCalled(t, 1)
		agent2.AssertCalled(t, 1)
		agent3.AssertCalled(t, 1)

		stats := pool.Stats()
		assert.Equal(t, uint64(3), stats.SubmittedTasks)
		assert.Equal(t, uint64(3), stats.CompletedTasks)
	})

	t.Run("empty slice returns nil", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		err := pool.SubmitGroup(context.Background(), []*agentpool.AgentTask{})
		assert.NoError(t, err)
	})

	t.Run("nil agent returns error", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		history := []llms.MessageContent{}
		tasks := []*agentpool.AgentTask{
			{ID: "task-1", Agent: nil, History: &history},
		}

		err := pool.SubmitGroup(context.Background(), tasks)
		assert.ErrorIs(t, err, agentpool.ErrInvalidTask)
	})

	t.Run("nil history returns error", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		agent := NewMockAgent()
		tasks := []*agentpool.AgentTask{
			{ID: "task-1", Agent: agent, History: nil},
		}

		err := pool.SubmitGroup(context.Background(), tasks)
		assert.ErrorIs(t, err, agentpool.ErrInvalidTask)
	})

	t.Run("submission to stopped pool returns error", func(t *testing.T) {
		pool := agentpool.New()
		pool.StopAndWait()

		agent := NewMockAgent()
		history := []llms.MessageContent{}
		tasks := []*agentpool.AgentTask{
			{ID: "task-1", Agent: agent, History: &history},
		}

		err := pool.SubmitGroup(context.Background(), tasks)
		assert.ErrorIs(t, err, agentpool.ErrPoolStopped)
	})

	t.Run("returns first error encountered", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.Stop() // Use Stop() instead of StopAndWait() to avoid deadlock

		expectedErr := errors.New("agent error")
		agent1 := NewMockAgent()
		agent2 := NewMockAgent(WithError(expectedErr))
		agent3 := NewMockAgent()

		history1 := []llms.MessageContent{}
		history2 := []llms.MessageContent{}
		history3 := []llms.MessageContent{}

		tasks := []*agentpool.AgentTask{
			{ID: "task-1", Agent: agent1, History: &history1},
			{ID: "task-2", Agent: agent2, History: &history2},
			{ID: "task-3", Agent: agent3, History: &history3},
		}

		err := pool.SubmitGroup(context.Background(), tasks)
		assert.Error(t, err)
	})

	t.Run("auto-generates task IDs", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.Stop() // Use Stop() instead of StopAndWait() to avoid deadlock

		agent := NewMockAgent()
		history := []llms.MessageContent{}

		tasks := []*agentpool.AgentTask{
			{Agent: agent, History: &history},
			{Agent: agent, History: &history},
		}

		err := pool.SubmitGroup(context.Background(), tasks)
		assert.NoError(t, err)

		// Task IDs should be auto-generated
		assert.NotEmpty(t, tasks[0].ID)
		assert.NotEmpty(t, tasks[1].ID)
		assert.NotEqual(t, tasks[0].ID, tasks[1].ID)
	})
}

// =============================================================================
// T022: Test Stats method
// =============================================================================

func TestStats(t *testing.T) {
	t.Run("initial stats are zero", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		stats := pool.Stats()
		assert.Equal(t, uint64(0), stats.SubmittedTasks)
		assert.Equal(t, uint64(0), stats.CompletedTasks)
		assert.Equal(t, uint64(0), stats.FailedTasks)
	})

	t.Run("submitted count increments", func(t *testing.T) {
		pool := agentpool.New(agentpool.WithMaxWorkers(1))
		defer pool.StopAndWait()

		agent := NewMockAgent(WithDelay(100 * time.Millisecond))
		history := []llms.MessageContent{}

		var wg sync.WaitGroup
		for i := 0; i < 5; i++ {
			wg.Add(1)
			err := pool.Submit(context.Background(), &agentpool.AgentTask{
				Agent:   agent,
				History: &history,
				OnComplete: func(r *agentpool.AgentResult) {
					wg.Done()
				},
			})
			require.NoError(t, err)
		}

		// Check submitted count before completion
		stats := pool.Stats()
		assert.Equal(t, uint64(5), stats.SubmittedTasks)

		wg.Wait()

		// Check completed count after
		stats = pool.Stats()
		assert.Equal(t, uint64(5), stats.CompletedTasks)
	})

	t.Run("failed count increments on error", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		agent := NewMockAgent(WithError(errors.New("fail")))
		history := []llms.MessageContent{}

		var wg sync.WaitGroup
		wg.Add(1)

		err := pool.Submit(context.Background(), &agentpool.AgentTask{
			Agent:   agent,
			History: &history,
			OnComplete: func(r *agentpool.AgentResult) {
				wg.Done()
			},
		})
		require.NoError(t, err)

		wg.Wait()

		stats := pool.Stats()
		assert.Equal(t, uint64(1), stats.SubmittedTasks)
		assert.Equal(t, uint64(1), stats.CompletedTasks)
		assert.Equal(t, uint64(1), stats.FailedTasks)
	})

	t.Run("stats are thread-safe", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		agent := NewMockAgent()
		history := []llms.MessageContent{}

		var wg sync.WaitGroup

		// Submit tasks concurrently
		for i := 0; i < 10; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				_ = pool.Submit(context.Background(), &agentpool.AgentTask{
					Agent:      agent,
					History:    &history,
					OnComplete: func(r *agentpool.AgentResult) {},
				})
			}()
		}

		// Read stats concurrently
		for i := 0; i < 10; i++ {
			wg.Add(1)
			go func() {
				defer wg.Done()
				_ = pool.Stats()
			}()
		}

		wg.Wait()

		// If we get here without race condition, test passes
	})
}

// =============================================================================
// T024: Test graceful shutdown
// =============================================================================

func TestGracefulShutdown(t *testing.T) {
	t.Run("Stop is idempotent", func(t *testing.T) {
		pool := agentpool.New()

		pool.Stop()
		pool.Stop() // Second call should not panic
		pool.Stop() // Third call should not panic
	})

	t.Run("StopAndWait is idempotent", func(t *testing.T) {
		pool := agentpool.New()

		pool.StopAndWait()
		pool.StopAndWait() // Second call should not panic
	})

	t.Run("StopAndWait waits for running tasks", func(t *testing.T) {
		// Use enough workers so all tasks can run concurrently
		pool := agentpool.New(agentpool.WithMaxWorkers(5))
		defer pool.StopAndWait()

		agent := NewMockAgent(WithDelay(50 * time.Millisecond))
		history := []llms.MessageContent{}

		var completedCount int64

		for i := 0; i < 5; i++ {
			err := pool.Submit(context.Background(), &agentpool.AgentTask{
				Agent:   agent,
				History: &history,
				OnComplete: func(r *agentpool.AgentResult) {
					atomic.AddInt64(&completedCount, 1)
				},
			})
			require.NoError(t, err)
		}

		pool.StopAndWait()

		// All tasks should have completed since we have enough workers
		assert.Equal(t, int64(5), atomic.LoadInt64(&completedCount))
	})

	t.Run("StopAndWaitTimeout returns true on completion", func(t *testing.T) {
		pool := agentpool.New()
		defer pool.StopAndWait()

		agent := NewMockAgent()
		history := []llms.MessageContent{}

		err := pool.Submit(context.Background(), &agentpool.AgentTask{
			Agent:   agent,
			History: &history,
		})
		require.NoError(t, err)

		completed := pool.StopAndWaitTimeout(5 * time.Second)
		assert.True(t, completed)
	})

	t.Run("StopAndWaitTimeout returns true when tasks complete quickly", func(t *testing.T) {
		// When Stop() is called, the context is canceled which causes
		// well-behaved tasks to exit immediately. This test verifies that
		// StopAndWaitTimeout returns true in this case.
		pool := agentpool.New(agentpool.WithMaxWorkers(1))

		agent := NewMockAgent(WithDelay(100 * time.Millisecond))
		history := []llms.MessageContent{}

		err := pool.Submit(context.Background(), &agentpool.AgentTask{
			Agent:   agent,
			History: &history,
		})
		require.NoError(t, err)

		// Give the task a moment to start
		time.Sleep(10 * time.Millisecond)

		// Stop with a short timeout - task will be canceled but completes quickly
		completed := pool.StopAndWaitTimeout(1 * time.Second)
		assert.True(t, completed)
	})

	t.Run("submit after stop returns error", func(t *testing.T) {
		pool := agentpool.New()
		pool.Stop()

		agent := NewMockAgent()
		history := []llms.MessageContent{}

		err := pool.Submit(context.Background(), &agentpool.AgentTask{
			Agent:   agent,
			History: &history,
		})
		assert.ErrorIs(t, err, agentpool.ErrPoolStopped)
	})

	t.Run("SubmitSync after stop returns error", func(t *testing.T) {
		pool := agentpool.New()
		pool.Stop()

		agent := NewMockAgent()
		history := []llms.MessageContent{}

		ctx := context.Background()
		result, err := pool.SubmitSync(ctx, &agentpool.AgentTask{
			Agent:   agent,
			History: &history,
		})
		assert.ErrorIs(t, err, agentpool.ErrPoolStopped)
		assert.Nil(t, result)
	})

	t.Run("SubmitGroup after stop returns error", func(t *testing.T) {
		pool := agentpool.New()
		pool.Stop()

		agent := NewMockAgent()
		history := []llms.MessageContent{}

		err := pool.SubmitGroup(context.Background(), []*agentpool.AgentTask{
			{Agent: agent, History: &history},
		})
		assert.ErrorIs(t, err, agentpool.ErrPoolStopped)
	})

	t.Run("callback panic is recovered", func(t *testing.T) {
		observedCore, logs := observer.New(zapcore.DebugLevel)
		logger := &logging.Logger{SugaredLogger: zap.New(observedCore).Sugar()}
		pool := agentpool.New(agentpool.WithLogger(logger))
		defer pool.StopAndWait()

		agent := NewMockAgent()
		history := []llms.MessageContent{}

		const panicCanary = "CALLBACK-PANIC-VALUE-CANARY"
		err := pool.Submit(context.Background(), &agentpool.AgentTask{
			Agent:   agent,
			History: &history,
			OnComplete: func(result *agentpool.AgentResult) {
				panic(panicCanary)
			},
		})
		require.NoError(t, err)

		// StopAndWait waits for worker completion, including callback recovery.
		pool.StopAndWait()

		entries := logs.FilterMessage("callback panic recovered").All()
		require.Len(t, entries, 1)
		assert.Equal(t, "string", entries[0].ContextMap()["panic_type"])
		for _, entry := range logs.All() {
			assert.NotContains(t, entry.Message, panicCanary)
			for field, value := range entry.ContextMap() {
				assert.NotContains(t, fmt.Sprint(value), panicCanary, "field %q must not contain raw panic value", field)
			}
		}

		// Task should still be counted as completed
		stats := pool.Stats()
		assert.Equal(t, uint64(1), stats.CompletedTasks)
	})
}
