package orchestrator

import (
	"context"
	"fmt"
	"reflect"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
)

// controlCtx builds a context carrying a synthetic request ID for chatID,
// the same production shape the control tools resolve their chat from.
func controlCtx(t *testing.T, chatID int64) context.Context {
	t.Helper()
	requestID := requeststate.GenerateRequestID(chatID)
	return requeststate.SetRequestIDInContext(t.Context(), requestID)
}

// seedSession registers a session for the chat with a seeded dispatch
// registry built from the given recipe.
type dispatchSpec struct {
	id, subagent, prompt string
	status               string // "" -> pending, "done", "failed"
}

func seedSession(t *testing.T, tool *Tool, chatID int64, specs []dispatchSpec) *Session {
	t.Helper()
	reg := newDispatchRegistry(16)
	for _, spec := range specs {
		index, err := reg.recordStarted(spec.id, spec.subagent, spec.prompt)
		require.NoError(t, err)
		switch spec.status {
		case statusDone:
			reg.recordDone(index)
		case statusFailed:
			reg.recordFailed(index, "leaf error text")
		}
	}
	_, cancel := newSessionContext(chatID)
	s := &Session{
		Key:        newSessionKey(chatID),
		ChatID:     chatID,
		cancel:     cancel,
		StartedAt:  time.Now().Add(-90 * time.Second),
		dispatches: reg,
	}
	tool.put(s)
	t.Cleanup(func() { tool.remove(chatID) })
	return s
}

func TestStatus_NoSession(t *testing.T) {
	tool := NewTool(nil)
	defer tool.Stop()

	out, err := NewStatusTool(tool).Call(controlCtx(t, 11), "{}")
	require.NoError(t, err, "no session is a non-error outcome")
	assert.Equal(t, noSessionText, out)
}

func TestStop_NoSession(t *testing.T) {
	tool := NewTool(nil)
	defer tool.Stop()

	out, err := NewStopTool(tool).Call(controlCtx(t, 12), "{}")
	require.NoError(t, err, "no session is a non-error outcome")
	assert.Equal(t, noSessionText, out)
}

func TestControl_MissingChatIDIsActionableError(t *testing.T) {
	tool := NewTool(nil)
	defer tool.Stop()

	for name, call := range map[string]func(context.Context, string) (string, error){
		"status": NewStatusTool(tool).Call,
		"stop":   NewStopTool(tool).Call,
	} {
		t.Run(name, func(t *testing.T) {
			out, err := call(t.Context(), "{}")
			require.Error(t, err)
			assert.Empty(t, out)
			assert.Contains(t, err.Error(), "no chat ID in the request state")
			assert.Contains(t, err.Error(), name, "the error must name the tool")
		})
	}
}

func TestStatus_PhasesAndContents(t *testing.T) {
	tool := NewTool(nil)
	defer tool.Stop()

	tests := []struct {
		name       string
		specs      []dispatchSpec
		wantPhase  string
		wantFailed bool
	}{
		{
			name:      "no dispatches yet",
			specs:     nil,
			wantPhase: "no dispatches yet",
		},
		{
			name: "in flight",
			specs: []dispatchSpec{
				{id: "a", subagent: "researcher", prompt: "collect the quarterly numbers", status: statusDone},
				{id: "b", subagent: "writer", prompt: "draft the summary section", status: ""},
				{id: "c", subagent: "fact-checker", prompt: "verify the claims", status: ""},
			},
			wantPhase: "2 in flight, 1 done",
		},
		{
			name: "all collected",
			specs: []dispatchSpec{
				{id: "a", subagent: "researcher", prompt: "collect the quarterly numbers", status: statusDone},
				{id: "b", subagent: "writer", prompt: "draft the summary section", status: statusDone},
			},
			wantPhase: "all collected - synthesizing",
		},
		{
			name: "failures appear when non-zero",
			specs: []dispatchSpec{
				{id: "a", subagent: "researcher", prompt: "collect the numbers", status: statusFailed},
				{id: "b", subagent: "writer", prompt: "draft the summary", status: statusDone},
			},
			wantPhase:  "all collected - synthesizing",
			wantFailed: true,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			const chatID int64 = 77
			s := seedSession(t, tool, chatID, tc.specs)

			out, err := NewStatusTool(tool).Call(controlCtx(t, chatID), "{}")
			require.NoError(t, err)

			assert.Contains(t, out, s.Key, "session key must be present")
			assert.Contains(t, out, fmt.Sprintf("phase: %s", tc.wantPhase))
			assert.Contains(t, out, "1m30s", "elapsed time must be present")

			if tc.wantFailed {
				assert.Contains(t, out, "failed=1")
			} else {
				assert.NotContains(t, out, "failed=")
			}

			// In-flight prompt summaries appear, done ones do not.
			for _, spec := range tc.specs {
				if spec.status == "" {
					assert.Contains(t, out, spec.prompt)
					assert.Contains(t, out, spec.subagent)
				}
			}
		})
	}
}

func TestStatus_SecondsElapsedRendered(t *testing.T) {
	tool := NewTool(nil)
	defer tool.Stop()

	s := seedSession(t, tool, 78, []dispatchSpec{
		{id: "a", subagent: "r", prompt: "p", status: statusDone},
	})
	s.StartedAt = time.Now().Add(-5 * time.Second)

	out, err := NewStatusTool(tool).Call(controlCtx(t, 78), "{}")
	require.NoError(t, err)
	assert.Contains(t, out, "5s")
}

func TestStop_CancelsOnceAndAcks(t *testing.T) {
	tool := NewTool(nil)
	defer tool.Stop()

	const chatID int64 = 90
	// Wrap cancel with a counter to prove exactly-one invocation.
	var calls atomic.Int64
	s := seedSession(t, tool, chatID, []dispatchSpec{
		{id: "a", subagent: "r", prompt: "p", status: ""},
	})
	orig := s.cancel
	s.cancel = func() {
		calls.Add(1)
		orig()
	}

	out, err := NewStopTool(tool).Call(controlCtx(t, chatID), "{}")
	require.NoError(t, err)
	assert.Equal(t, int64(1), calls.Load(), "cancel must be invoked exactly once")
	assert.Contains(t, out, "stop requested")
	assert.Contains(t, out, s.Key, "the ack names the session being stopped")
}

// TestStop_CancelTreeReachesSessionContext: the stop tool's cancel
// propagates to the real session context derived per the session
// constructor - a goroutine blocked on the session ctx observes the
// cancellation.
func TestStop_CancelTreeReachesSessionContext(t *testing.T) {
	tool := NewTool(nil)
	defer tool.Stop()

	const chatID int64 = 91
	sessionCtx, cancel := newSessionContext(chatID)
	tool.put(&Session{
		Key:        newSessionKey(chatID),
		ChatID:     chatID,
		cancel:     cancel,
		StartedAt:  time.Now(),
		dispatches: newDispatchRegistry(16),
	})
	t.Cleanup(func() { tool.remove(chatID) })

	observed := make(chan struct{})
	go func() {
		<-sessionCtx.Done()
		close(observed)
	}()

	_, err := NewStopTool(tool).Call(controlCtx(t, chatID), "{}")
	require.NoError(t, err)

	select {
	case <-observed:
	case <-time.After(2 * time.Second):
		t.Fatal("stop must cancel the session context tree")
	}
}

// TestControl_ToolsHoldNoBackend: the control tools are structurally
// incapable of LLM calls - their only field is the shared orchestrator
// state.
func TestControl_ToolsHoldNoBackend(t *testing.T) {
	for _, typ := range []reflect.Type{
		reflect.TypeFor[statusTool](),
		reflect.TypeFor[stopTool](),
	} {
		for i := range typ.NumField() {
			assert.Equal(t, reflect.TypeFor[*Tool](), typ.Field(i).Type,
				"%s field %s must be the shared tool state, nothing else", typ.Name(), typ.Field(i).Name)
		}
	}
}

// TestControlToolNames: exact-match registry lookup requires these exact
// strings.
func TestControlToolNames(t *testing.T) {
	assert.Equal(t, "orchestrator_status", NewStatusTool(nil).Name())
	assert.Equal(t, "orchestrator_stop", NewStopTool(nil).Name())

	st := NewStatusTool(nil)
	sp := NewStopTool(nil)
	assert.Equal(t, "function", st.GetOpenAISchema().Type)
	assert.Equal(t, "orchestrator_status", st.GetOpenAISchema().Function.Name)
	assert.Equal(t, "orchestrator_stop", sp.GetOpenAISchema().Function.Name)
	assert.NoError(t, st.ValidateParameters(map[string]any{"anything": 1}))
	assert.NoError(t, sp.ValidateParameters(nil))
	assert.False(t, st.HasRequestScopedState())
	assert.False(t, sp.HasRequestScopedState())
	assert.NotEmpty(t, strings.TrimSpace(st.Description()))
	assert.NotEmpty(t, strings.TrimSpace(sp.Description()))
}

// TestControlTools_MetricIncrements drives every exit of both control Calls
// and asserts each invocation increments metrics.ToolCallsTotal exactly once
// with the exact expected label tuple. Every subtest uses before/after
// deltas because all subtests share the process-global registry; the
// per-tool whole-vector sum guards against double counting. The chat-less
// subtests double as the package's chat_id="unknown" sentinel: no-chat is
// these tools' only error exit.
func TestControlTools_MetricIncrements(t *testing.T) {
	t.Run("status on active session reports running", func(t *testing.T) {
		tool := NewTool(nil)
		defer tool.Stop()

		const chatID int64 = 121
		s := seedSession(t, tool, chatID, []dispatchSpec{
			{id: "a", subagent: "r", prompt: "p", status: ""},
		})

		beforeTuple := tupleValue("121", "orchestrator_status", "running")
		beforeAll := sumToolCalls(t, "orchestrator_status")

		out, err := NewStatusTool(tool).Call(controlCtx(t, chatID), "{}")

		require.NoError(t, err)
		assert.Contains(t, out, s.Key)
		assert.Equal(t, beforeTuple+1, tupleValue("121", "orchestrator_status", "running"))
		assert.Equal(t, beforeAll+1, sumToolCalls(t, "orchestrator_status"), "exactly one increment per invocation")
	})

	t.Run("status on idle chat reports no_session", func(t *testing.T) {
		tool := NewTool(nil)
		defer tool.Stop()

		beforeTuple := tupleValue("122", "orchestrator_status", "no_session")
		beforeAll := sumToolCalls(t, "orchestrator_status")

		out, err := NewStatusTool(tool).Call(controlCtx(t, 122), "{}")

		require.NoError(t, err)
		assert.Equal(t, noSessionText, out)
		assert.Equal(t, beforeTuple+1, tupleValue("122", "orchestrator_status", "no_session"))
		assert.Equal(t, beforeAll+1, sumToolCalls(t, "orchestrator_status"), "exactly one increment per invocation")
	})

	t.Run("sentinel: chat-less status", func(t *testing.T) {
		tool := NewTool(nil)
		defer tool.Stop()

		beforeTuple := tupleValue("unknown", "orchestrator_status", "error")
		beforeAll := sumToolCalls(t, "orchestrator_status")

		_, err := NewStatusTool(tool).Call(t.Context(), "{}")

		require.Error(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("unknown", "orchestrator_status", "error"))
		assert.Equal(t, beforeAll+1, sumToolCalls(t, "orchestrator_status"), "exactly one increment per invocation")
	})

	t.Run("stop on active session requests", func(t *testing.T) {
		tool := NewTool(nil)
		defer tool.Stop()

		const chatID int64 = 123
		s := seedSession(t, tool, chatID, []dispatchSpec{
			{id: "a", subagent: "r", prompt: "p", status: ""},
		})

		beforeTuple := tupleValue("123", "orchestrator_stop", "requested")
		beforeAll := sumToolCalls(t, "orchestrator_stop")

		out, err := NewStopTool(tool).Call(controlCtx(t, chatID), "{}")

		require.NoError(t, err)
		assert.Contains(t, out, "stop requested")
		assert.Contains(t, out, s.Key)
		assert.Equal(t, beforeTuple+1, tupleValue("123", "orchestrator_stop", "requested"))
		assert.Equal(t, beforeAll+1, sumToolCalls(t, "orchestrator_stop"), "exactly one increment per invocation")
	})

	t.Run("stop on idle chat reports no_session", func(t *testing.T) {
		tool := NewTool(nil)
		defer tool.Stop()

		beforeTuple := tupleValue("124", "orchestrator_stop", "no_session")
		beforeAll := sumToolCalls(t, "orchestrator_stop")

		out, err := NewStopTool(tool).Call(controlCtx(t, 124), "{}")

		require.NoError(t, err)
		assert.Equal(t, noSessionText, out)
		assert.Equal(t, beforeTuple+1, tupleValue("124", "orchestrator_stop", "no_session"))
		assert.Equal(t, beforeAll+1, sumToolCalls(t, "orchestrator_stop"), "exactly one increment per invocation")
	})

	t.Run("sentinel: chat-less stop", func(t *testing.T) {
		tool := NewTool(nil)
		defer tool.Stop()

		beforeTuple := tupleValue("unknown", "orchestrator_stop", "error")
		beforeAll := sumToolCalls(t, "orchestrator_stop")

		_, err := NewStopTool(tool).Call(t.Context(), "{}")

		require.Error(t, err)
		assert.Equal(t, beforeTuple+1, tupleValue("unknown", "orchestrator_stop", "error"))
		assert.Equal(t, beforeAll+1, sumToolCalls(t, "orchestrator_stop"), "exactly one increment per invocation")
	})
}
