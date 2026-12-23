package cron

import (
	"context"
	"fmt"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
)

// scopeCapturingExecutor implements AgentExecutor and records the context
// each submitted task carries.
type scopeCapturingExecutor struct {
	mu  sync.Mutex
	ctx context.Context
}

func (e *scopeCapturingExecutor) Submit(ctx context.Context, task *AgentTask) error {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.ctx = ctx
	return nil
}

func (e *scopeCapturingExecutor) Pool() *agentpool.AgentPool { return nil }

func (e *scopeCapturingExecutor) captured() context.Context {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.ctx
}

// TestCronRunBindsCronScope pins the run wiring: the run-scoped context
// handed to the agent executor carries the cron scope on both history
// branches.
func TestCronRunBindsCronScope(t *testing.T) {
	for _, fork := range []bool{false, true} {
		t.Run(fmt.Sprintf("fork=%v", fork), func(t *testing.T) {
			setupTestConfig(t)
			seedSkills(t, map[string]string{})

			repo := newMockControllerRepo()
			runBucket, _ := repo.GetRunBucket("chat-777")
			bucket := runBucket.(*mockControllerRunBucket)
			run := &models.Run{
				ID:            "run-scope-1",
				ChatID:        777,
				JobName:       "scope-job",
				Status:        models.StatusPending,
				Prompt:        "run the probe",
				RunAsSubagent: true,
				ForkContext:   fork,
			}
			bucket.addRun(run)

			executor := &scopeCapturingExecutor{}
			ctrl, err := NewController(
				DefaultControllerConfig(),
				repo,
				make(chan struct{}, 1),
				&mockBackendRegistry{backend: &mockLLMBackend{llm: &mockLLM{}}},
				&mockToolExecutor{},
				newMockResponseSender(),
				newMockPromptSubmitter(),
				executor,
				newMockAgentResolver(),
			)
			require.NoError(t, err)
			ctrl.ctx, ctrl.cancel = context.WithCancel(t.Context())
			defer ctrl.cancel()

			ctrl.processSubagentFlow(run, runBucket)

			ctx := executor.captured()
			require.NotNil(t, ctx, "the run must have submitted an agent task")
			scope, ok := requeststate.ToolScopeFromContext(ctx)
			assert.True(t, ok)
			assert.Equal(t, requeststate.ScopeCron, scope)
		})
	}
}
