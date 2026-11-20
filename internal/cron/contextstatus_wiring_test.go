package cron

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"

	"github.com/hornwind/tg-harness/pkg/contextstatus"
)

// The widened backend interface: the test fakes must satisfy it for the
// package to compile at all.
var _ LLMBackend = (*mockLLMBackend)(nil)

func TestCronControllerFakeCompiles(t *testing.T) {
	backend := &mockLLMBackend{llm: &mockLLM{}, contextLength: 300000}
	assert.Equal(t, 300000, backend.ContextLength())
	assert.NotNil(t, backend.GetLLM())
	assert.Equal(t, llms.ThinkingModeLow, backend.GetThinkingMode())
}

// capacityExecutor records the execution-bound tracker's capacity at every
// tool execution, then delegates nothing (results are canned).
type capacityExecutor struct {
	mu         sync.Mutex
	capacities []int64
}

func (e *capacityExecutor) GetToolSchemas() []llms.Tool { return nil }

func (e *capacityExecutor) GetFilteredToolSchemas(excludeTools ...string) []llms.Tool { return nil }

func (e *capacityExecutor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	if tr, ok := contextstatus.FromContext(ctx); ok {
		e.mu.Lock()
		e.capacities = append(e.capacities, tr.Snapshot().Capacity)
		e.mu.Unlock()
	}
	return "ok", nil
}

func (e *capacityExecutor) observed() []int64 {
	e.mu.Lock()
	defer e.mu.Unlock()
	return append([]int64(nil), e.capacities...)
}

// TestCronAgentOwnCapacity drives a cron subagent run through the real
// controller construction path: the cron-built agent receives the run's own
// resolved backend capacity, which its executions observe on the shared
// loop seam.
func TestCronAgentOwnCapacity(t *testing.T) {
	setupTestConfig(t)
	seedSkills(t, map[string]string{})

	cfg := DefaultControllerConfig()
	cfg.ControllerInterval = 10 * time.Second

	repo := newMockControllerRepo()
	runBucket, _ := repo.GetRunBucket("chat-456")
	bucket := runBucket.(*mockControllerRunBucket)

	run := &Run{
		ID:            "run-capacity-1",
		ChatID:        456,
		JobName:       "subagent-job",
		Status:        StatusPending,
		Prompt:        "Check your own context usage",
		RunAsSubagent: true,
		ScheduledFor:  time.Now().Add(-1 * time.Hour),
		CreatedAt:     time.Now().Add(-1 * time.Hour),
	}
	bucket.addRun(run)

	scripted := &mockLLM{responses: []*llms.ContentResponse{
		{
			Choices: []*llms.ContentChoice{{
				ToolCalls: []llms.ToolCall{{
					ID:           "call-cap-1",
					FunctionCall: &llms.FunctionCall{Name: "probe", Arguments: "{}"},
				}},
			}},
		},
		{
			Choices: []*llms.ContentChoice{{Content: "done"}},
		},
	}}
	backend := &mockLLMBackend{llm: scripted, contextLength: 300000}
	executor := &capacityExecutor{}
	agentExecutor := newMockAgentExecutor()

	ctrl, err := NewController(
		cfg,
		repo,
		make(chan struct{}, 1),
		&mockBackendRegistry{backend: backend},
		executor,
		newMockResponseSender(),
		newMockPromptSubmitter(),
		agentExecutor,
		newMockAgentResolver(),
	)
	require.NoError(t, err)

	require.NoError(t, ctrl.Start(context.Background()))
	defer ctrl.Stop()

	ctrl.reconcile()
	time.Sleep(100 * time.Millisecond)

	tasks := agentExecutor.getSubmittedTasks()
	require.Len(t, tasks, 1)

	// Run the cron-built agent the way the agent pool would.
	_, err = tasks[0].Agent.Execute(context.Background(), tasks[0].History, tasks[0].LLMOptions...)
	require.NoError(t, err)

	capacities := executor.observed()
	require.NotEmpty(t, capacities, "the tool round must have executed")
	for _, c := range capacities {
		assert.Equal(t, int64(300000), c, "the cron-built agent carries the run's backend capacity")
	}
}
