package agentpool_test

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"

	cstool "github.com/hornwind/tg-harness/internal/ai/tools/contextstatus"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

// propagationLLM scripts one tool-calling response followed by a terminal
// answer, with a 72% token usage on the first response.
type propagationLLM struct{ calls int }

func (m *propagationLLM) GenerateContent(ctx context.Context, msgs []llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error) {
	m.calls++
	if m.calls == 1 {
		return &llms.ContentResponse{
			Choices: []*llms.ContentChoice{{
				GenerationInfo: map[string]any{"TotalTokens": int64(72000)},
				ToolCalls: []llms.ToolCall{{
					ID:           "w1",
					Type:         "function",
					FunctionCall: &llms.FunctionCall{Name: "get_weather", Arguments: "{}"},
				}},
			}},
		}, nil
	}
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{Content: "done"}},
	}, nil
}

func (m *propagationLLM) Call(ctx context.Context, prompt string, opts ...llms.CallOption) (string, error) {
	return "done", nil
}

// propagationExecutor records the execution-bound tracker each call sees and
// resolves context_status through the real adapter.
type propagationExecutor struct {
	statusTracker *contextstatus.Tracker
	statusUtil    float64
	bound         bool
	ran           bool
}

func (e *propagationExecutor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	e.ran = true
	if tc.FunctionCall.Name == contextstatus.ToolName {
		tr, ok := contextstatus.FromContext(ctx)
		e.bound = ok
		e.statusTracker = tr
		e.statusUtil = tr.Snapshot().Utilization
		return cstool.New().Call(ctx, tc.FunctionCall.Arguments)
	}
	return "ok", nil
}

// TestPoolChildBindingShadowsParent pins context-status binding across the
// pool seam: the pool derives each task context from the caller's context,
// so a pooled child would inherit the caller's tracker binding; the child
// agent's own Execute entry must shadow it with a fresh tracker.
func TestPoolChildBindingShadowsParent(t *testing.T) {
	// The caller's tracker holds a 0.99 watermark: an inherited binding
	// could never inject at 72%.
	parent := contextstatus.New(100000, contextstatus.InjectOff)
	parent.Acknowledge(contextstatus.Snapshot{Utilization: 0.99, UtilizationValid: true})
	callerCtx := contextstatus.Bind(t.Context(), parent)

	llm := &propagationLLM{}
	exec := &propagationExecutor{}
	child := lightweight.New(llm, exec, lightweight.WithContextCapacity(100000))

	pool := agentpool.New()
	defer pool.StopAndWait()

	history := lightweight.BuildHistory("sys", "pooled task", nil)
	result, err := pool.SubmitSync(callerCtx, &agentpool.AgentTask{
		Agent:   child,
		History: &history,
	})
	require.NoError(t, err)
	require.NoError(t, result.Error)

	// The child injected and executed one synthetic status call against its
	// own fresh tracker: a 0.72 utilization visible at call time proves the
	// shadow binding won over the parent's.
	require.True(t, exec.ran)
	require.True(t, exec.bound, "the pooled child must see a tracker binding in its execution context")
	require.NotNil(t, exec.statusTracker)
	assert.NotSame(t, parent, exec.statusTracker)
	assert.Equal(t, 0.72, exec.statusUtil)

	// The parent tracker is untouched by the pooled run.
	parentSnap := parent.Snapshot()
	assert.Equal(t, uint64(0), parentSnap.Seq)
	assert.True(t, parentSnap.WatermarkSet)
	assert.Equal(t, 0.99, parentSnap.Watermark)
}
