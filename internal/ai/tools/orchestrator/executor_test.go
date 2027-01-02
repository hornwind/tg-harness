package orchestrator

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	"github.com/hornwind/tg-harness/internal/models"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

// mockBridge is a scripted registry executor: it records every forwarded
// call (including the ctx marker), returns per-name results/errors, and can
// block to simulate an in-flight leaf.
type mockBridge struct {
	mu      sync.Mutex
	calls   []llms.ToolCall
	ctxs    []context.Context
	results map[string]interface{}
	errs    map[string]error
	block   chan struct{} // non-nil: every delegate_task forward blocks until closed
}

func (m *mockBridge) GetFilteredToolSchemas(excludeTools ...string) []llms.Tool {
	var schemas []llms.Tool
	for name := range m.results {
		if !slices.Contains(excludeTools, name) {
			schemas = append(schemas, llms.Tool{Type: "function", Function: &llms.FunctionDefinition{Name: name}})
		}
	}
	return schemas
}

func (m *mockBridge) GetRepository() models.Repository { return nil }

func (m *mockBridge) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (interface{}, error) {
	m.mu.Lock()
	m.calls = append(m.calls, tc)
	m.ctxs = append(m.ctxs, ctx)
	name := tc.FunctionCall.Name
	result := m.results[name]
	err := m.errs[name]
	block := m.block
	m.mu.Unlock()

	if block != nil {
		<-block
	}
	return result, err
}

func (m *mockBridge) forwarded() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.calls)
}

// delegateCall builds a delegate_task tool call with the given arguments.
func delegateCall(id, args string) llms.ToolCall {
	return llms.ToolCall{
		ID:           id,
		Type:         "function",
		FunctionCall: &llms.FunctionCall{Name: "delegate_task", Arguments: args},
	}
}

// mockSessionExecutor lets accounting tests control the outcome of an admitted call.
type mockSessionExecutor struct {
	*sessionExecutor
	bridge *mockBridge
}

func (e *mockSessionExecutor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (string, error) {
	var args delegatetask.DelegateTaskInput
	if err := json.Unmarshal([]byte(tc.FunctionCall.Arguments), &args); err != nil {
		return "", err
	}
	return e.interceptDelegateTask(tc.ID, args, func() (string, error) {
		result, err := e.bridge.ProcessToolCall(ctx, tc)
		text, _ := result.(string)
		return text, err
	})
}

func (e *mockSessionExecutor) boundExecutor() lightweight.ToolExecutor {
	schemas := append(e.bridge.GetFilteredToolSchemas("delegate_task"), delegatetask.NewDelegateTaskTool(e.bridge).GetOpenAISchema())
	return delegatetask.NewExecutionExecutor(delegatetask.Parent{Tools: schemas, Intercept: e.interceptDelegateTask}, e.bridge)
}

func (e *mockSessionExecutor) snapshot() DispatchSnapshot {
	return e.session.dispatches.snapshot(e.session.Key, e.session.StartedAt)
}

// newExecutorWith builds a session + registry + executor around a bridge.
func newExecutorWith(t *testing.T, bridge *mockBridge, maxDispatches int) *mockSessionExecutor {
	t.Helper()
	_, cancel := context.WithCancel(t.Context())
	t.Cleanup(cancel)
	s := &Session{
		Key:        newSessionKey(7),
		ChatID:     7,
		cancel:     cancel,
		StartedAt:  time.Now(),
		dispatches: newDispatchRegistry(maxDispatches),
	}
	return &mockSessionExecutor{sessionExecutor: newSessionExecutor(s), bridge: bridge}
}

// TestExecutor_NonDelegateForwardsUnchanged: any other tool call reaches
// the bridge with the same call and context, and the result returns
// verbatim.
func TestExecutor_NonDelegateForwardsUnchanged(t *testing.T) {
	type marker struct{}
	bridge := &mockBridge{results: map[string]interface{}{"websearch": "FOUND"}}
	exec := newExecutorWith(t, bridge, 16)

	ctx := context.WithValue(t.Context(), marker{}, "present")
	tc := llms.ToolCall{ID: "w1", FunctionCall: &llms.FunctionCall{Name: "websearch", Arguments: "{}"}}

	res, err := exec.boundExecutor().ProcessToolCall(ctx, tc)
	require.NoError(t, err)
	assert.Equal(t, "FOUND", res)

	require.Equal(t, 1, bridge.forwarded())
	bridge.mu.Lock()
	assert.Equal(t, "w1", bridge.calls[0].ID)
	assert.Equal(t, "websearch", bridge.calls[0].FunctionCall.Name)
	assert.Equal(t, "present", bridge.ctxs[0].Value(marker{}), "the context must forward untouched")
	bridge.mu.Unlock()

	// Nothing was recorded in the dispatch registry.
	snap := exec.snapshot()
	assert.Empty(t, snap.Entries)
}

// TestExecutor_ForkGuardRejected: fork_context true yields the pinned
// refusal, the bridge is never invoked, and nothing is recorded.
func TestExecutor_ForkGuardRejected(t *testing.T) {
	bridge := &mockBridge{}
	exec := newExecutorWith(t, bridge, 16)

	_, err := exec.boundExecutor().ProcessToolCall(t.Context(), delegateCall("f1", `{"prompt": "p", "fork_context": true}`))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "fork_context is disabled during orchestration; resubmit without it")
	assert.Equal(t, 0, bridge.forwarded(), "the registry executor must not be invoked")
	assert.Empty(t, exec.snapshot().Entries)
}

// TestExecutor_MalformedArgsRejected: unparseable arguments get an
// actionable error; no forward, no record.
func TestExecutor_MalformedArgsRejected(t *testing.T) {
	bridge := &mockBridge{}
	exec := newExecutorWith(t, bridge, 16)

	_, err := exec.boundExecutor().ProcessToolCall(t.Context(), delegateCall("m1", "this is not json"))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "invalid JSON input")
	assert.Contains(t, err.Error(), "delegate_task")
	assert.Contains(t, err.Error(), "non-empty prompt")
	assert.Equal(t, 0, bridge.forwarded())
	assert.Empty(t, exec.snapshot().Entries)
}

// TestExecutor_CapBoundary: with cap 16, sixteen dispatches succeed and
// the seventeenth is rejected with an error naming the cap.
func TestExecutor_CapBoundary(t *testing.T) {
	bridge := &mockBridge{results: map[string]interface{}{"delegate_task": "ok"}}
	exec := newExecutorWith(t, bridge, 16)

	for i := range 16 {
		res, err := exec.ProcessToolCall(t.Context(), delegateCall(fmt.Sprintf("c%d", i), `{"prompt": "p"}`))
		require.NoError(t, err, "dispatch %d must be under the cap", i)
		assert.Equal(t, "ok", res)
	}

	_, err := exec.ProcessToolCall(t.Context(), delegateCall("c16", `{"prompt": "p"}`))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "at most 16 delegate_task dispatches")
	assert.Equal(t, 16, bridge.forwarded(), "the capped call must not reach the bridge")
}

// TestExecutor_StatusFromErrorOnly: a successful forward whose ANSWER TEXT
// says "failed" records done; an error return records failed with the error
// text.
func TestExecutor_StatusFromErrorOnly(t *testing.T) {
	t.Run("answer text is never consulted", func(t *testing.T) {
		bridge := &mockBridge{results: map[string]interface{}{"delegate_task": "the subagent FAILED everything"}}
		exec := newExecutorWith(t, bridge, 16)

		_, err := exec.ProcessToolCall(t.Context(), delegateCall("s1", `{"prompt": "p"}`))
		require.NoError(t, err)

		snap := exec.snapshot()
		require.Len(t, snap.Entries, 1)
		assert.Equal(t, statusDone, snap.Entries[0].Status)
		assert.Equal(t, 1, snap.Done)
	})

	t.Run("error return records failed with the error text", func(t *testing.T) {
		bridge := &mockBridge{errs: map[string]error{"delegate_task": errors.New("agent pool is full, retry later")}}
		exec := newExecutorWith(t, bridge, 16)

		_, err := exec.ProcessToolCall(t.Context(), delegateCall("s2", `{"prompt": "p"}`))
		require.Error(t, err)

		snap := exec.snapshot()
		require.Len(t, snap.Entries, 1)
		assert.Equal(t, statusFailed, snap.Entries[0].Status)
		assert.Equal(t, "agent pool is full, retry later", snap.Entries[0].ErrorText)
		assert.Equal(t, 1, snap.Failed)
	})
}

// TestExecutor_VerbatimResults: a multi-megabyte leaf result passes through
// unmodified.
func TestExecutor_VerbatimResults(t *testing.T) {
	huge := strings.Repeat("x", 3*1024*1024)
	bridge := &mockBridge{results: map[string]interface{}{"delegate_task": huge}}
	exec := newExecutorWith(t, bridge, 16)

	res, err := exec.ProcessToolCall(t.Context(), delegateCall("v1", `{"prompt": "p"}`))
	require.NoError(t, err)
	assert.Len(t, res, 3*1024*1024)
	assert.Equal(t, huge, res)
}

// TestExecutor_PendingVisibleWhileInFlight: a blocked forward keeps its
// entry pending, and a concurrent snapshot reader sees it.
func TestExecutor_PendingVisibleWhileInFlight(t *testing.T) {
	bridge := &mockBridge{
		results: map[string]interface{}{"delegate_task": "ok"},
		block:   make(chan struct{}),
	}
	exec := newExecutorWith(t, bridge, 16)

	done := make(chan struct{})
	go func() {
		defer close(done)
		_, err := exec.ProcessToolCall(t.Context(), delegateCall("p1", `{"prompt": "do it slowly", "subagent_type": "researcher"}`))
		assert.NoError(t, err)
	}()

	// Wait until the entry exists, then read the snapshot while in flight.
	require.Eventually(t, func() bool {
		return exec.snapshot().Pending == 1
	}, 2*time.Second, 5*time.Millisecond, "in-flight dispatch must appear as pending")

	close(bridge.block)
	select {
	case <-done:
	case <-time.After(2 * time.Second):
		t.Fatal("blocked forward did not finish")
	}

	snap := exec.snapshot()
	assert.Equal(t, 0, snap.Pending)
	assert.Equal(t, 1, snap.Done)
}

func TestExecutor_ReusedProviderCallID(t *testing.T) {
	for _, order := range []struct {
		name  string
		first int
	}{
		{name: "success first", first: 0},
		{name: "failure first", first: 1},
	} {
		t.Run(order.name, func(t *testing.T) {
			leafErr := errors.New("child dispatch failed")
			prompts := []string{"parent work", "child work"}
			bridges := []*mockBridge{
				{block: make(chan struct{})},
				{block: make(chan struct{}), errs: map[string]error{"delegate_task": leafErr}},
			}
			exec := newExecutorWith(t, &mockBridge{}, 2)
			var release [2]func()
			var finished [2]chan error
			for i, bridge := range bridges {
				release[i] = sync.OnceFunc(func() { close(bridge.block) })
				t.Cleanup(release[i])
				finished[i] = make(chan error, 1)
				leafExecutor := &mockSessionExecutor{sessionExecutor: newSessionExecutor(exec.session), bridge: bridge}
				call := delegateCall("call_1", fmt.Sprintf(`{"prompt": %q}`, prompts[i]))
				go func() {
					_, err := leafExecutor.ProcessToolCall(t.Context(), call)
					finished[i] <- err
				}()
				require.Eventually(t, func() bool { return bridge.forwarded() == 1 }, 2*time.Second, 5*time.Millisecond)
			}

			pending := exec.snapshot()
			assert.Equal(t, 2, pending.Pending)
			require.Len(t, pending.Entries, 2)
			for i, entry := range pending.Entries {
				assert.Equal(t, "call_1", entry.ToolCallID)
				assert.Equal(t, prompts[i], entry.PromptSummary)
			}
			_, err := exec.ProcessToolCall(t.Context(), delegateCall("call_2", `{"prompt": "third work"}`))
			require.ErrorContains(t, err, "at most 2 delegate_task dispatches")

			for _, i := range []int{order.first, 1 - order.first} {
				release[i]()
				select {
				case err := <-finished[i]:
					if i == 0 {
						assert.NoError(t, err)
					} else {
						assert.ErrorIs(t, err, leafErr)
					}
				case <-time.After(2 * time.Second):
					t.Fatal("released dispatch did not finish")
				}
			}

			completed := exec.snapshot()
			assert.Equal(t, 0, completed.Pending)
			assert.Equal(t, 1, completed.Done)
			assert.Equal(t, 1, completed.Failed)
			require.Len(t, completed.Entries, 2)
			assert.Equal(t, statusDone, completed.Entries[0].Status)
			assert.Empty(t, completed.Entries[0].ErrorText)
			assert.Equal(t, statusFailed, completed.Entries[1].Status)
			assert.Equal(t, leafErr.Error(), completed.Entries[1].ErrorText)
		})
	}
}

// TestExecutor_RaceSafety: the B9 topology - 16 parallel writer goroutines
// plus concurrent snapshot readers - under the race detector.
func TestExecutor_RaceSafety(t *testing.T) {
	bridge := &mockBridge{results: map[string]interface{}{"delegate_task": "ok"}}
	exec := newExecutorWith(t, bridge, 16)

	var wg sync.WaitGroup
	for i := range 16 {
		wg.Go(func() {
			_, err := exec.ProcessToolCall(t.Context(), delegateCall(fmt.Sprintf("r%d", i), `{"prompt": "p"}`))
			assert.NoError(t, err)
		})
	}
	for range 4 {
		wg.Go(func() {
			for range 25 {
				_ = exec.snapshot()
			}
		})
	}
	wg.Wait()

	snap := exec.snapshot()
	assert.Equal(t, 16, snap.Done)
	assert.Len(t, snap.Entries, 16)
}

// TestExecutor_CapCheckThenActUnderConcurrency: with cap 4 and 16
// concurrent dispatch attempts, exactly 4 are recorded and 12 are rejected
// - the single locked check-then-act section prevents overshoot.
func TestExecutor_CapCheckThenActUnderConcurrency(t *testing.T) {
	bridge := &mockBridge{results: map[string]interface{}{"delegate_task": "ok"}}
	exec := newExecutorWith(t, bridge, 4)

	var rejected atomic.Int64
	var wg sync.WaitGroup
	for i := range 16 {
		wg.Go(func() {
			_, err := exec.ProcessToolCall(t.Context(), delegateCall(fmt.Sprintf("k%d", i), `{"prompt": "p"}`))
			if err != nil {
				rejected.Add(1)
			}
		})
	}
	wg.Wait()

	assert.Equal(t, int64(12), rejected.Load())
	assert.Equal(t, 4, bridge.forwarded())
	snap := exec.snapshot()
	assert.Len(t, snap.Entries, 4)
	assert.Equal(t, 4, snap.Done)
}

// TestSnapshot_Contents: the snapshot carries the session key, counts, and
// per-dispatch fields including the bounded prompt summary.
func TestSnapshot_Contents(t *testing.T) {
	bridge := &mockBridge{results: map[string]interface{}{"delegate_task": "ok"}}
	exec := newExecutorWith(t, bridge, 16)

	longPrompt := strings.Repeat("a", 1000)
	_, err := exec.ProcessToolCall(t.Context(), delegateCall("n1",
		fmt.Sprintf(`{"prompt": %q, "subagent_type": "go-expert"}`, longPrompt)))
	require.NoError(t, err)

	snap := exec.snapshot()
	assert.Equal(t, exec.session.Key, snap.SessionKey)
	assert.False(t, snap.SessionStartAt.IsZero())
	assert.Equal(t, 1, snap.Done)

	require.Len(t, snap.Entries, 1)
	e := snap.Entries[0]
	assert.Equal(t, "n1", e.ToolCallID)
	assert.Equal(t, "go-expert", e.SubagentType)
	assert.Equal(t, statusDone, e.Status)
	assert.Len(t, e.PromptSummary, promptSummaryLimit, "the summary is bounded even for a huge prompt")
	assert.Equal(t, longPrompt[:promptSummaryLimit], e.PromptSummary)
	assert.False(t, e.StartedAt.IsZero())
}
