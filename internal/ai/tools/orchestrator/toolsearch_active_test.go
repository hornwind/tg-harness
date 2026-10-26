package orchestrator

import (
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The active-feature fixture: one small mcp_* candidate the real Finalize
// admits, published through SetActive so every guard scenario below runs
// while deferred-tool search is genuinely active.
const (
	activeFixtureName        = "mcp_bridge_fixture"
	activeFixtureDescription = "Active-feature deferred fixture for the native delegate guard."
)

// activeFixtureView is the minimal registry view the fixture needs.
type activeFixtureView struct{}

func (activeFixtureView) ListTools() []string { return []string{activeFixtureName} }

func (activeFixtureView) GetOpenAISchemas() []llms.Tool {
	return []llms.Tool{activeFixtureDeclaration()}
}

func (activeFixtureView) GetToolView(name string) (toolsearch.ToolView, error) {
	if name != activeFixtureName {
		return nil, fmt.Errorf("tool not found: %s", name)
	}
	return activeFixtureTool{}, nil
}

// activeFixtureTool is the disclosure view of the fixture candidate.
type activeFixtureTool struct{}

func (activeFixtureTool) Description() string { return activeFixtureDescription }

func (activeFixtureTool) GetOpenAISchema() llms.Tool { return activeFixtureDeclaration() }

func activeFixtureDeclaration() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        activeFixtureName,
			Description: activeFixtureDescription,
			Parameters:  map[string]any{"type": "object"},
		},
	}
}

// activateToolSearch publishes a real finalized deferred set for the
// process and restores the disabled state on cleanup. It asserts the
// active state itself: a nonempty FINAL set and the same set published
// through ActiveSet, so no scenario below can silently run disabled.
func activateToolSearch(t *testing.T) {
	t.Helper()
	cfg := config.ToolSearchConfig{Enabled: true}
	set := toolsearch.Finalize(
		cfg,
		toolsearch.DeriveCandidates(activeFixtureView{}, cfg),
		toolsearch.ResolvedSummaries{},
		orchestratorExcludedTools,
	)
	require.NotNil(t, set, "the fixture candidate must survive finalization")
	require.True(t, set.IsDeferred(activeFixtureName))
	require.NotEmpty(t, set.Eligible(requeststate.ScopeOrchestrator))

	toolsearch.SetActive(set)
	t.Cleanup(func() { toolsearch.SetActive(nil) })

	active := toolsearch.ActiveSet()
	require.NotNil(t, active)
	require.Same(t, set, active)
}

// TestToolSearchActiveNativeDelegateForkRejected: with tool search active,
// a fork delegate_task call is still refused before any bridge call or
// dispatch record exists.
func TestToolSearchActiveNativeDelegateForkRejected(t *testing.T) {
	activateToolSearch(t)
	bridge := &mockBridge{}
	exec := newExecutorWith(t, bridge, 16)

	_, err := exec.ProcessToolCall(t.Context(), delegateCall("f1", `{"prompt": "p", "fork_context": true}`))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "fork_context is disabled during orchestration; resubmit without it")
	assert.Equal(t, 0, bridge.forwarded(), "the registry executor must not be invoked")
	assert.Empty(t, exec.snapshot().Entries, "no dispatch record may exist")
}

// TestToolSearchActiveNativeDelegateCap: accepted dispatches consume the
// total cap while tool search is active; the next call is rejected without
// forwarding.
func TestToolSearchActiveNativeDelegateCap(t *testing.T) {
	activateToolSearch(t)
	bridge := &mockBridge{results: map[string]any{"delegate_task": "ok"}}
	exec := newExecutorWith(t, bridge, 2)

	for i := range 2 {
		_, err := exec.ProcessToolCall(t.Context(), delegateCall(fmt.Sprintf("c%d", i), `{"prompt": "p"}`))
		require.NoError(t, err, "dispatch %d is under the cap", i)
	}
	_, err := exec.ProcessToolCall(t.Context(), delegateCall("c2", `{"prompt": "p"}`))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "at most 2 delegate_task dispatches")
	assert.Equal(t, 2, bridge.forwarded(), "the capped call must not be forwarded")
}

// TestToolSearchActiveNativeDelegateStatus: the dispatch records keep their
// native semantics while tool search is active - pending while blocked,
// done on a successful return regardless of the answer text, failed with
// the exact error on an error return.
func TestToolSearchActiveNativeDelegateStatus(t *testing.T) {
	t.Run("pending while the forward is blocked", func(t *testing.T) {
		activateToolSearch(t)
		bridge := &mockBridge{
			results: map[string]any{"delegate_task": "ok"},
			block:   make(chan struct{}),
		}
		exec := newExecutorWith(t, bridge, 16)

		done := make(chan struct{})
		go func() {
			defer close(done)
			_, err := exec.ProcessToolCall(t.Context(), delegateCall("p1", `{"prompt": "p"}`))
			assert.NoError(t, err)
		}()
		require.Eventually(t, func() bool { return exec.snapshot().Pending == 1 },
			2*time.Second, 5*time.Millisecond, "a blocked forward stays pending")

		close(bridge.block)
		select {
		case <-done:
		case <-time.After(2 * time.Second):
			t.Fatal("blocked forward did not finish")
		}
		assert.Equal(t, 1, exec.snapshot().Done)
	})

	t.Run("done on success regardless of answer text", func(t *testing.T) {
		activateToolSearch(t)
		bridge := &mockBridge{results: map[string]any{"delegate_task": "the leaf FAILED everything"}}
		exec := newExecutorWith(t, bridge, 16)

		_, err := exec.ProcessToolCall(t.Context(), delegateCall("d1", `{"prompt": "p"}`))
		require.NoError(t, err)
		snap := exec.snapshot()
		require.Len(t, snap.Entries, 1)
		assert.Equal(t, statusDone, snap.Entries[0].Status)
	})

	t.Run("failed with the exact error on error return", func(t *testing.T) {
		activateToolSearch(t)
		bridge := &mockBridge{errs: map[string]error{"delegate_task": errors.New("leaf pool submission rejected")}}
		exec := newExecutorWith(t, bridge, 16)

		_, err := exec.ProcessToolCall(t.Context(), delegateCall("e1", `{"prompt": "p"}`))
		require.Error(t, err)
		snap := exec.snapshot()
		require.Len(t, snap.Entries, 1)
		assert.Equal(t, statusFailed, snap.Entries[0].Status)
		assert.Equal(t, "leaf pool submission rejected", snap.Entries[0].ErrorText)
	})
}

// TestToolSearchActiveNativeDelegateSessionContext: a native delegate_task
// call forwards the session's synthetic request ID, chat and actor values,
// the orchestrator scope, cancellation, and no added deadline.
func TestToolSearchActiveNativeDelegateSessionContext(t *testing.T) {
	activateToolSearch(t)
	bridge := &mockBridge{results: map[string]any{"delegate_task": "ok"}}
	exec := newExecutorWith(t, bridge, 16)

	sessionCtx, cancel := newSessionContext(7)
	defer cancel()
	wantID, ok := requeststate.GetRequestIDFromContext(sessionCtx)
	require.True(t, ok)

	// Production applies the orchestrator scope right after the session
	// context is built; the native route must forward all of it unchanged.
	ctx := requeststate.WithToolScope(sessionCtx, requeststate.ScopeOrchestrator)
	ctx = requeststate.WithActor(ctx, "orchestrator_session")

	_, err := exec.ProcessToolCall(ctx, delegateCall("s1", `{"prompt": "p"}`))
	require.NoError(t, err)
	require.Equal(t, 1, bridge.forwarded())

	bridge.mu.Lock()
	got := bridge.ctxs[0]
	bridge.mu.Unlock()

	gotID, ok := requeststate.GetRequestIDFromContext(got)
	require.True(t, ok)
	assert.Equal(t, wantID, gotID, "the synthetic session request ID survives the forward")
	assert.True(t, strings.HasPrefix(gotID, "req_7_"), "the request ID still encodes the chat")

	chatID, ok := requeststate.GetChatIDFromContext(got)
	require.True(t, ok)
	assert.Equal(t, int64(7), chatID)
	assert.Equal(t, "orchestrator_session", requeststate.ActorFromContext(got))

	scope, ok := requeststate.ToolScopeFromContext(got)
	require.True(t, ok)
	assert.Equal(t, requeststate.ScopeOrchestrator, scope)

	gotDeadline, _ := got.Deadline()
	assert.True(t, gotDeadline.IsZero(), "the session executor adds no deadline")
	assert.Equal(t, sessionCtx.Done(), got.Done(), "cancellation wiring is unchanged")
	cancel()
	select {
	case <-got.Done():
	case <-time.After(2 * time.Second):
		t.Fatal("session cancellation must reach the forwarded context")
	}
}
