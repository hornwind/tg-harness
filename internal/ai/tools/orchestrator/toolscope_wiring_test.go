package orchestrator

import (
	"context"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/config"
)

// scopeBridge records the execution scope of every tool call forwarded
// through the session bridge.
type scopeBridge struct {
	*mockBridge
	mu     sync.Mutex
	scopes []requeststate.ToolScope
}

func (b *scopeBridge) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	if scope, ok := requeststate.ToolScopeFromContext(ctx); ok {
		b.mu.Lock()
		b.scopes = append(b.scopes, scope)
		b.mu.Unlock()
	}
	return b.mockBridge.ProcessToolCall(ctx, tc)
}

func (b *scopeBridge) observed() []requeststate.ToolScope {
	b.mu.Lock()
	defer b.mu.Unlock()
	return append([]requeststate.ToolScope(nil), b.scopes...)
}

// TestOrchestratorSessionBindsScope pins the session wiring: the context the
// session agent executes tools on carries the orchestrator scope, so both
// direct tool calls and intercepted delegate_task dispatches observe it.
func TestOrchestratorSessionBindsScope(t *testing.T) {
	const chatID int64 = 403
	llm := &runLLM{responses: []*llms.ContentResponse{
		delegateRound(
			llms.ToolCall{ID: "d1", FunctionCall: &llms.FunctionCall{Name: "delegate_task", Arguments: `{"prompt": "a"}`}},
		),
		finalAnswer("SESSION-DONE"),
	}}

	bridge := &scopeBridge{mockBridge: &mockBridge{results: map[string]any{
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
	tool.resolveBackend = func() (sessionBackend, error) {
		return runBackend{llm: llm, ctxLen: 200000, name: "session-backend"}, nil
	}
	tool.deliveryBackoff = time.Millisecond
	t.Cleanup(tool.Stop)

	ack, err := tool.Call(controlCtx(t, chatID), `{"prompt": "orchestrate"}`)
	require.NoError(t, err)
	assert.Contains(t, ack, "orch_")

	waitEnvelopes(t, rec)

	scopes := bridge.observed()
	require.NotEmpty(t, scopes, "the delegate round must have executed")
	for _, s := range scopes {
		assert.Equal(t, requeststate.ScopeOrchestrator, s)
	}
}
