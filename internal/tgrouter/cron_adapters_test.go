package tgrouter

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/tools/tasktool"
	"github.com/hornwind/tg-harness/internal/cron"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestCronAgentResolverAdapter_GetAgent(t *testing.T) {
	dir := t.TempDir()
	agentBody := `---
name: skill-agent
description: agent with skills
model: coding
skills:
  - skill-one
  - skill-two
---

Agent body content.
`
	if err := os.WriteFile(filepath.Join(dir, "skill-agent.md"), []byte(agentBody), 0644); err != nil {
		t.Fatalf("write agent: %v", err)
	}

	loader := agents.NewAgentLoader(dir)
	if err := loader.Scan(); err != nil {
		t.Fatalf("agent scan: %v", err)
	}

	adapter := newCronAgentResolverAdapter(loader)

	definition, err := adapter.GetAgent("skill-agent")
	require.NoError(t, err)
	assert.Equal(t, []string{"skill-one", "skill-two"}, definition.Skills)
	assert.Equal(t, models.ModelPurpose("coding"), definition.Model)
	assert.Equal(t, "Agent body content.", definition.Content)

	_, err = adapter.GetAgent("no-such-agent")
	assert.Error(t, err)
}

func TestCronBackendRegistryAdapter_SelectsScheduledBackend(t *testing.T) {
	registry := &core.BackendRegistry{}
	require.NoError(t, registry.RegisterBackend("default", config.ModelConfig{ContextLength: 16000}, true, models.ModelPurposeChat, nil))
	require.NoError(t, registry.RegisterBackend("worker", config.ModelConfig{ContextLength: 32000}, true, "coding", nil))
	adapter := newCronBackendRegistryAdapter(registry)

	for _, tc := range []struct {
		purpose  models.ModelPurpose
		name     string
		capacity int
	}{
		{purpose: " CODING ", name: "worker", capacity: 32000},
		{purpose: "missing", name: "default", capacity: 16000},
		{name: "default", capacity: 16000},
	} {
		backend, err := adapter.ResolveAgentBackend(core.AgentBackendOptions{FilePurpose: tc.purpose})
		require.NoError(t, err)
		assert.Equal(t, tc.name, backend.GetName())
		assert.Equal(t, tc.capacity, backend.ContextLength())
		assert.Nil(t, backend.GetLLM())
	}
}

// TestCronAdapter_ExcludesTaskTools pins the cron schema filter: cron agent
// prompts must not see the shared chat task list, so all four task tool
// names are in the adapter's exclusion input.
func TestCronAdapter_ExcludesTaskTools(t *testing.T) {
	for _, name := range tasktool.ToolNames {
		assert.Contains(t, cronSchemaExcludedTools, name)
	}
	assert.ElementsMatch(t, cronSchemaExcludedTools, tasktool.ToolNames)
}

type cronAdapterTestAgent struct{}

func (a *cronAdapterTestAgent) Execute(
	_ context.Context,
	_ *[]llms.MessageContent,
	_ ...llms.CallOption,
) (*llms.ContentResponse, error) {
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{Content: "adapter-answer"}},
	}, nil
}

func TestCronAgentExecutorAdapter_CompletesOnce(t *testing.T) {
	pool := agentpool.New(
		agentpool.WithMaxWorkers(1),
		agentpool.WithTaskTimeout(5*time.Second),
	)
	t.Cleanup(pool.StopAndWait)
	adapter := &cronAgentExecutorAdapter{pool: pool}
	assert.Same(t, pool, adapter.Pool())

	done := make(chan *cron.AgentResult, 1)
	var callbacks atomic.Int64
	history := []llms.MessageContent{}

	err := adapter.Submit(t.Context(), &cron.AgentTask{
		ID:      "cron-adapter-task",
		Agent:   &cronAdapterTestAgent{},
		History: &history,
		OnComplete: func(result *cron.AgentResult) {
			callbacks.Add(1)
			done <- result
		},
	})
	require.NoError(t, err)
	select {
	case result := <-done:
		require.NotNil(t, result)
		assert.Equal(t, "cron-adapter-task", result.TaskID)
		assert.NoError(t, result.Error)
		require.NotNil(t, result.Response)
		assert.Equal(t, "adapter-answer", result.Response.Choices[0].Content)
	case <-time.After(5 * time.Second):
		t.Fatal("timed out waiting for cron adapter completion")
	}
	pool.StopAndWait()
	assert.Equal(t, int64(1), callbacks.Load(), "completion callback must run once")
}

func TestCronAgentExecutorAdapter_MapsPoolErrors(t *testing.T) {
	tests := []struct {
		name string
		in   error
		want error
	}{
		{name: "nil", in: nil, want: nil},
		{name: "pool full", in: agentpool.ErrPoolFull, want: cron.ErrAgentPoolFull},
		{name: "wrapped pool full", in: fmt.Errorf("admission: %w", agentpool.ErrPoolFull), want: cron.ErrAgentPoolFull},
		{name: "pool stopped", in: agentpool.ErrPoolStopped, want: cron.ErrAgentPoolStopped},
		{name: "invalid task", in: agentpool.ErrInvalidTask, want: cron.ErrInvalidAgentTask},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := mapCronPoolError(tt.in)
			if tt.want == nil {
				assert.NoError(t, got)
				return
			}
			require.Error(t, got)
			assert.ErrorIs(t, got, tt.want)
		})
	}

	unrelated := errors.New("unrelated pool failure")
	assert.ErrorIs(t, mapCronPoolError(unrelated), unrelated)

	pool := agentpool.New(agentpool.WithMaxWorkers(1))
	pool.StopAndWait()
	adapter := &cronAgentExecutorAdapter{pool: pool}
	history := []llms.MessageContent{}
	err := adapter.Submit(t.Context(), &cron.AgentTask{
		Agent:   &cronAdapterTestAgent{},
		History: &history,
	})
	assert.ErrorIs(t, err, cron.ErrAgentPoolStopped)

	err = adapter.Submit(t.Context(), &cron.AgentTask{
		Agent:   &cronAdapterTestAgent{},
		History: nil,
	})
	assert.ErrorIs(t, err, cron.ErrInvalidAgentTask)
}

type holdingCronAgent struct{ entered, release chan struct{} }

func (a holdingCronAgent) Execute(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
	close(a.entered)
	select {
	case <-a.release:
		return &llms.ContentResponse{}, nil
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func TestCronAdapterRejectsWithoutCallbackAndAllowsRetry(t *testing.T) {
	pool := agentpool.New(agentpool.WithMaxWorkers(1), agentpool.WithQueueSize(1), agentpool.WithNonBlocking(true))
	t.Cleanup(pool.StopAndWait)
	adapter := cronAgentExecutorAdapter{pool: pool}
	ctx, cancel := context.WithTimeout(t.Context(), 5*time.Second)
	defer cancel()
	hold := holdingCronAgent{make(chan struct{}), make(chan struct{})}
	h := []llms.MessageContent{}
	require.NoError(t, adapter.Submit(ctx, &cron.AgentTask{ID: "held", Agent: hold, History: &h}))
	select {
	case <-hold.entered:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	queued := make(chan struct{})
	require.NoError(t, adapter.Submit(ctx, &cron.AgentTask{ID: "queued", Agent: &cronAdapterTestAgent{}, History: &h, OnComplete: func(*cron.AgentResult) { close(queued) }}))
	var callbacks atomic.Int32
	retry := &cron.AgentTask{ID: "retry", Agent: &cronAdapterTestAgent{}, History: &h, OnComplete: func(*cron.AgentResult) { callbacks.Add(1) }}
	require.ErrorIs(t, adapter.Submit(ctx, retry), cron.ErrAgentPoolFull)
	close(hold.release)
	select {
	case <-queued:
	case <-ctx.Done():
		t.Fatal(ctx.Err())
	}
	require.Zero(t, callbacks.Load())
	require.NoError(t, adapter.Submit(ctx, retry))
	pool.StopAndWait()
	require.EqualValues(t, 1, callbacks.Load())
}
