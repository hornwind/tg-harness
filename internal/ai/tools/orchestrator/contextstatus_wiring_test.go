package orchestrator

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
)

// capacityBridge records the execution-bound tracker's capacity at every
// tool execution forwarded through the session bridge.
type capacityBridge struct {
	*mockBridge
	mu         sync.Mutex
	capacities []int64
}

func (b *capacityBridge) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	if tr, ok := contextstatus.FromContext(ctx); ok {
		b.mu.Lock()
		b.capacities = append(b.capacities, tr.Snapshot().Capacity)
		b.mu.Unlock()
	}
	return b.mockBridge.ProcessToolCall(ctx, tc)
}

func (b *capacityBridge) observed() []int64 {
	b.mu.Lock()
	defer b.mu.Unlock()
	return append([]int64(nil), b.capacities...)
}

// TestOrchestratorSessionCapacity pins the session wiring: the session's
// resolved agent backend capacity reaches the session's own executions, so
// the session reports its own utilization on the shared loop seam. The
// session runs outside the agent pool; its executor observes the tracker
// that the session agent's Execute bound.
func TestOrchestratorSessionCapacity(t *testing.T) {
	const chatID int64 = 402
	llm := &runLLM{responses: []*llms.ContentResponse{
		delegateRound(
			llms.ToolCall{ID: "d1", FunctionCall: &llms.FunctionCall{Name: "delegate_task", Arguments: `{"prompt": "a"}`}},
		),
		finalAnswer("SESSION-DONE"),
	}}

	bridge := &capacityBridge{mockBridge: &mockBridge{results: map[string]any{
		"delegate_task": "leaf-result",
	}}}

	cfg := config.DefaultOrchestratorConfig()
	cfg.Compaction.Enabled = false
	cfg.MaxIterations = 10
	prev := config.GetConfig()
	config.SetConfig(&config.Config{Orchestrator: cfg})
	t.Cleanup(func() { config.SetConfig(prev) })

	tool := NewTool(bridge)
	rec := &envelopeRecorder{}
	tool.offerCarriage = rec.offer
	tool.resolveBackend = func(core.AgentBackendOptions) (sessionBackend, error) {
		return runBackend{llm: llm, ctxLen: 200000, name: "session-backend"}, nil
	}
	tool.deliveryBackoff = time.Millisecond
	t.Cleanup(tool.Stop)

	ack, err := tool.Call(controlCtx(t, chatID), `{"prompt": "orchestrate"}`)
	require.NoError(t, err)
	assert.Contains(t, ack, "orch_")

	waitEnvelopes(t, rec)

	capacities := bridge.observed()
	require.NotEmpty(t, capacities, "the delegate round must have executed")
	for _, c := range capacities {
		assert.Equal(t, int64(200000), c, "the session execution saw the session backend's capacity")
	}
}
