package agentpool_test

import (
	"context"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// blockingAgent returns a MockAgent whose Execute blocks until the task
// context is done, then returns the context error. This is the shape of a
// runaway agent that only a deadline can stop.
func blockingAgent() *MockAgent {
	agt := NewMockAgent()
	agt.ExecuteFunc = func(ctx context.Context, history *[]llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error) {
		<-ctx.Done()
		return nil, ctx.Err()
	}
	return agt
}

// TestAgentTaskTimeout_PerTaskOverride_SyncSubmit: a per-task Timeout binds
// below a minutes-long pool TaskTimeout on the Submit path.
func TestAgentTaskTimeout_PerTaskOverride_SyncSubmit(t *testing.T) {
	pool := agentpool.New(agentpool.WithTaskTimeout(5 * time.Minute))
	defer pool.StopAndWait()

	history := []llms.MessageContent{}
	task := &agentpool.AgentTask{
		Agent:   blockingAgent(),
		History: &history,
		Timeout: 50 * time.Millisecond,
	}

	start := time.Now()
	result, err := pool.SubmitSync(t.Context(), task)
	elapsed := time.Since(start)

	// SubmitSync surfaces the task's deadline error on its error return
	// (and on the result) once the task finishes.
	require.ErrorIs(t, err, context.DeadlineExceeded)
	require.NotNil(t, result)
	assert.ErrorIs(t, result.Error, context.DeadlineExceeded)
	assert.Less(t, elapsed, 5*time.Second, "per-task timeout must bind well below the pool default")
}

// TestAgentTaskTimeout_PerTaskOverride_SubmitGroup: the group submission
// path honors the per-task Timeout the same way as Submit.
func TestAgentTaskTimeout_PerTaskOverride_SubmitGroup(t *testing.T) {
	pool := agentpool.New(agentpool.WithTaskTimeout(5 * time.Minute))
	defer pool.StopAndWait()

	done := make(chan *agentpool.AgentResult, 1)
	history := []llms.MessageContent{}
	task := &agentpool.AgentTask{
		Agent:   blockingAgent(),
		History: &history,
		Timeout: 50 * time.Millisecond,
		OnComplete: func(r *agentpool.AgentResult) {
			done <- r
		},
	}

	start := time.Now()
	// SubmitGroup returns the first task error via group.Wait().
	err := pool.SubmitGroup(t.Context(), []*agentpool.AgentTask{task})
	assert.ErrorIs(t, err, context.DeadlineExceeded)

	select {
	case r := <-done:
		assert.ErrorIs(t, r.Error, context.DeadlineExceeded)
	case <-time.After(5 * time.Second):
		t.Fatal("group task did not finish; per-task timeout not honored on the group path")
	}
	assert.Less(t, time.Since(start), 5*time.Second)
}

// TestAgentTaskTimeout_ZeroUsesPoolDefault: without the per-task field the
// pool-wide TaskTimeout applies - existing-caller parity.
func TestAgentTaskTimeout_ZeroUsesPoolDefault(t *testing.T) {
	pool := agentpool.New(agentpool.WithTaskTimeout(50 * time.Millisecond))
	defer pool.StopAndWait()

	history := []llms.MessageContent{}
	task := &agentpool.AgentTask{
		Agent:   blockingAgent(),
		History: &history,
	}

	start := time.Now()
	result, err := pool.SubmitSync(t.Context(), task)
	elapsed := time.Since(start)

	require.ErrorIs(t, err, context.DeadlineExceeded)
	require.NotNil(t, result)
	assert.ErrorIs(t, result.Error, context.DeadlineExceeded)
	assert.Less(t, elapsed, 5*time.Second, "pool TaskTimeout must still bind for zero per-task Timeout")
}

// TestAgentTaskTimeout_CallerCancelStillPropagates: caller cancellation
// aborts a running task even when a long per-task Timeout is set - the task
// context stays a child of the caller context.
func TestAgentTaskTimeout_CallerCancelStillPropagates(t *testing.T) {
	pool := agentpool.New(agentpool.WithTaskTimeout(5 * time.Minute))
	defer pool.StopAndWait()

	ctx, cancel := context.WithCancel(t.Context())
	time.AfterFunc(50*time.Millisecond, cancel)

	history := []llms.MessageContent{}
	task := &agentpool.AgentTask{
		Agent:   blockingAgent(),
		History: &history,
		Timeout: 5 * time.Minute,
	}

	start := time.Now()
	result, err := pool.SubmitSync(ctx, task)
	elapsed := time.Since(start)

	// On caller cancellation SubmitSync returns nil result and the caller's
	// context error; the running task aborts on the same cancellation.
	require.ErrorIs(t, err, context.Canceled)
	assert.Nil(t, result)
	assert.Less(t, elapsed, 5*time.Second, "caller cancellation must abort the task despite the long per-task timeout")
}
