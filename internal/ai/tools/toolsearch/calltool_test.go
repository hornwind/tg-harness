package toolsearch

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"strings"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// staticResolver is the fixed registry-resolution seam: exactly the listed
// names resolve.
type staticResolver map[string]bool

func (r staticResolver) Resolve(name string) bool { return r[name] }

// recordingExecutor is the fake dispatch seam: it records the tool call
// and context it received, then returns the scripted result or error.
type recordingExecutor struct {
	mu      sync.Mutex
	calls   int
	last    llms.ToolCall
	lastCtx context.Context
	result  any
	err     error
}

func (e *recordingExecutor) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (interface{}, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.calls++
	e.last = tc
	e.lastCtx = ctx
	return e.result, e.err
}

func (e *recordingExecutor) count() int {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.calls
}

func (e *recordingExecutor) lastCall() (llms.ToolCall, context.Context) {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.last, e.lastCtx
}

// writeThenFail simulates an ambiguous timeout: the write side effect
// completes, then the call returns the deadline error anyway.
type writeThenFail struct {
	mu    sync.Mutex
	wrote bool
	err   error
}

func (e *writeThenFail) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (interface{}, error) {
	e.mu.Lock()
	defer e.mu.Unlock()
	e.wrote = true
	return nil, e.err
}

func (e *writeThenFail) completedWrite() bool {
	e.mu.Lock()
	defer e.mu.Unlock()
	return e.wrote
}

// requestStateBuiltin simulates a builtin tool whose implementation reads
// request state from the context: it answers with the actor and chat it
// observed, or fails when the required state is missing.
type requestStateBuiltin struct {
	mu   sync.Mutex
	seen context.Context
}

func (b *requestStateBuiltin) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (interface{}, error) {
	b.mu.Lock()
	b.seen = ctx
	b.mu.Unlock()
	actor := requeststate.ActorFromContext(ctx)
	chatID, ok := requeststate.GetChatIDFromContext(ctx)
	if actor == "" || !ok {
		return nil, fmt.Errorf(
			"builtin %q needs request state to run; observed actor=%q, chat_resolved=%t",
			tc.FunctionCall.Name, actor, ok)
	}
	return map[string]any{"actor": actor, "chat_id": chatID}, nil
}

func (b *requestStateBuiltin) observed() context.Context {
	b.mu.Lock()
	defer b.mu.Unlock()
	return b.seen
}

// finalizedSetWith builds a real FINAL set from the given mcp_* names, so
// every boundary check runs against the production membership logic.
func finalizedSetWith(t *testing.T, names ...string) *DeferredSet {
	t.Helper()
	tools := make([]fakeTool, 0, len(names))
	for _, name := range names {
		tools = append(tools, ftool(name, "Deferred bridge fixture.", simpleSchema))
	}
	set := finalizeSearchSet(t, tools...)
	require.NotEmpty(t, set.Eligible(requeststate.ScopeMain), "the fixture FINAL set must be nonempty")
	return set
}

// callInput serializes one tool input object; json.Marshal handles every
// escaping edge the arguments strings below carry.
func callInput(t *testing.T, name, argumentsJSON string) string {
	t.Helper()
	payload, err := json.Marshal(map[string]string{"name": name, "arguments_json": argumentsJSON})
	require.NoError(t, err)
	return string(payload)
}

type decodedCallErr struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

type decodedCall struct {
	OK     bool            `json:"ok"`
	Tool   string          `json:"tool"`
	Result json.RawMessage `json:"result"`
	Error  *decodedCallErr `json:"error"`
}

func decodeCallOut(t *testing.T, out string) decodedCall {
	t.Helper()
	var payload decodedCall
	require.NoError(t, json.Unmarshal([]byte(out), &payload))
	return payload
}

func TestCallTool_UnknownFieldAndMalformedOuterRejected(t *testing.T) {
	set := finalizedSetWith(t, "mcp_a_b")
	exec := &recordingExecutor{}
	tool := NewCallTool(set, exec, staticResolver{"mcp_a_b": true})

	for _, tc := range []struct{ name, input string }{
		{"unknown field", `{"name":"mcp_a_b","arguments_json":"{}","extra":1}`},
		{"missing name", `{"arguments_json":"{}"}`},
		{"missing arguments_json", `{"name":"mcp_a_b"}`},
		{"non-string name", `{"name":123,"arguments_json":"{}"}`},
		{"non-string arguments_json", `{"name":"mcp_a_b","arguments_json":{}}`},
		{"null name", `{"name":null,"arguments_json":"{}"}`},
		{"null arguments_json", `{"name":"mcp_a_b","arguments_json":null}`},
		{"empty name", `{"name":"","arguments_json":"{}"}`},
		{"malformed json", `{"name":"mcp_a_b"`},
		{"trailing json", `{"name":"mcp_a_b","arguments_json":"{}"} {}`},
		{"scalar input", `"call"`},
		{"array input", `[]`},
		{"null input", `null`},
		{"empty input", ``},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out, err := tool.Call(t.Context(), tc.input)
			require.NoError(t, err, "documented failures are recoverable envelopes")
			payload := decodeCallOut(t, out)
			require.False(t, payload.OK)
			require.NotNil(t, payload.Error)
			assert.Equal(t, "INVALID_CALL_ARGUMENTS", payload.Error.Code)
			assert.NotEmpty(t, payload.Error.Message)
		})
	}
	assert.Equal(t, 0, exec.count(), "no rejected input may reach the executor")
}

func TestCallTool_UnknownNameToolNotFound(t *testing.T) {
	set := finalizedSetWith(t, "mcp_a_b")
	exec := &recordingExecutor{}
	tool := NewCallTool(set, exec, staticResolver{"mcp_a_b": true})

	out, err := tool.Call(t.Context(), callInput(t, "mcp_unknown_tool", `{}`))
	require.NoError(t, err)
	payload := decodeCallOut(t, out)
	require.False(t, payload.OK)
	require.NotNil(t, payload.Error)
	assert.Equal(t, "TOOL_NOT_FOUND", payload.Error.Code)
	assert.Equal(t, "mcp_unknown_tool", payload.Tool, "the envelope echoes the exact requested name")
	assert.Contains(t, payload.Error.Message, "search_tools", "the message points at finding a valid eligible name")
	assert.Equal(t, 0, exec.count())
}

func TestCallTool_ExcludedBeforeDeferredPrecedence(t *testing.T) {
	// image_generation is registered (eager) and fork-excluded. The
	// exclusion check runs before the FINAL check, so the caller sees
	// EXCLUDED_ON_SURFACE even though the name is also not deferred.
	set := finalizedSetWith(t, "mcp_a_b")
	exec := &recordingExecutor{}
	tool := NewCallTool(set, exec, staticResolver{"image_generation": true, "mcp_a_b": true})
	ctx := requeststate.WithToolScope(t.Context(), requeststate.ScopeSubagentLeaf)

	out, err := tool.Call(ctx, callInput(t, "image_generation", `{}`))
	require.NoError(t, err)
	payload := decodeCallOut(t, out)
	require.False(t, payload.OK)
	require.NotNil(t, payload.Error)
	assert.Equal(t, "EXCLUDED_ON_SURFACE", payload.Error.Code)
	assert.Equal(t, "image_generation", payload.Tool)
	assert.Contains(t, payload.Error.Message, "do not retry")
	assert.Equal(t, 0, exec.count(), "the recording executor must not be invoked")
}

func TestCallTool_DelegateTaskToolNotDeferred(t *testing.T) {
	set := finalizedSetWith(t, "mcp_a_b")
	exec := &recordingExecutor{}
	tool := NewCallTool(set, exec, staticResolver{"delegate_task": true, "mcp_a_b": true})

	for _, s := range []struct {
		name string
		ctx  context.Context
	}{
		{"main scope", requeststate.WithToolScope(t.Context(), requeststate.ScopeMain)},
		{"missing marker falls back to main", t.Context()},
		{"orchestrator scope", requeststate.WithToolScope(t.Context(), requeststate.ScopeOrchestrator)},
	} {
		t.Run(s.name, func(t *testing.T) {
			out, err := tool.Call(s.ctx, callInput(t, "delegate_task", `{}`))
			require.NoError(t, err)
			payload := decodeCallOut(t, out)
			require.False(t, payload.OK)
			require.NotNil(t, payload.Error)
			assert.Equal(t, "TOOL_NOT_DEFERRED", payload.Error.Code)
			assert.Contains(t, payload.Error.Message, "native declaration")
			assert.Equal(t, "delegate_task", payload.Tool)
			assert.Equal(t, 0, exec.count(), "bridge must reject before any delegate side effect")
		})
	}
}

func TestCallTool_SelfAndPairRejectedNoExecutor(t *testing.T) {
	set := finalizedSetWith(t, "mcp_a_b")
	exec := &recordingExecutor{}
	tool := NewCallTool(set, exec, staticResolver{"search_tools": true, "call_tool": true, "mcp_a_b": true})

	for _, name := range []string{"search_tools", "call_tool"} {
		t.Run(name, func(t *testing.T) {
			out, err := tool.Call(t.Context(), callInput(t, name, `{}`))
			require.NoError(t, err)
			payload := decodeCallOut(t, out)
			require.False(t, payload.OK)
			require.NotNil(t, payload.Error)
			assert.Equal(t, "TOOL_NOT_DEFERRED", payload.Error.Code, "bridge nesting is rejected before dispatch")
			assert.Equal(t, name, payload.Tool)
		})
	}
	assert.Equal(t, 0, exec.count())
}

func TestCallTool_ArgumentsJSONValidation(t *testing.T) {
	set := finalizedSetWith(t, "mcp_a_b")
	resolver := staticResolver{"mcp_a_b": true}

	for _, tc := range []struct {
		name          string
		argumentsJSON string
		valid         bool
		reasonHas     string
	}{
		{"empty object", `{}`, true, ""},
		{"whitespace wrapped object", " \n\t {\"a\":1} \n\t ", true, ""},
		{"quoted braces and newline values", "{\"expr\":\"f(x}\\ny)\"}", true, ""},
		{"null value", `null`, false, "null"},
		{"array value", `[]`, false, "array"},
		{"scalar string value", `"s"`, false, "string"},
		{"two objects", `{"a":1}{"b":2}`, false, ""},
		{"trailing garbage", `{"a":1} tail`, false, ""},
		{"truncated object", `{"a":`, false, ""},
		{"empty arguments", ``, false, "one JSON object"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			exec := &recordingExecutor{}
			tool := NewCallTool(set, exec, resolver)

			out, err := tool.Call(t.Context(), callInput(t, "mcp_a_b", tc.argumentsJSON))
			require.NoError(t, err)
			payload := decodeCallOut(t, out)

			if tc.valid {
				require.True(t, payload.OK)
				require.Nil(t, payload.Error)
				assert.Equal(t, 1, exec.count())
				got, _ := exec.lastCall()
				assert.Equal(t, tc.argumentsJSON, got.FunctionCall.Arguments, "the valid argument string is forwarded verbatim")
				return
			}
			require.False(t, payload.OK)
			require.NotNil(t, payload.Error)
			assert.Equal(t, "INVALID_ARGUMENTS_JSON", payload.Error.Code)
			assert.NotEmpty(t, payload.Error.Message)
			if tc.reasonHas != "" {
				assert.Contains(t, payload.Error.Message, tc.reasonHas)
			}
			assert.Equal(t, 0, exec.count())
		})
	}

	t.Run("outer null input", func(t *testing.T) {
		exec := &recordingExecutor{}
		tool := NewCallTool(set, exec, resolver)
		out, err := tool.Call(t.Context(), `null`)
		require.NoError(t, err)
		payload := decodeCallOut(t, out)
		require.False(t, payload.OK)
		require.NotNil(t, payload.Error)
		assert.Equal(t, "INVALID_CALL_ARGUMENTS", payload.Error.Code)
		assert.Equal(t, 0, exec.count())
	})
}

func TestCallTool_SuccessEnvelopeMCPShape(t *testing.T) {
	set := finalizedSetWith(t, "mcp_example_tool")
	exec := &recordingExecutor{result: map[string]any{
		"content": []any{map[string]any{"type": "text", "text": "boom"}},
		"isError": true,
	}}
	tool := NewCallTool(set, exec, staticResolver{"mcp_example_tool": true})

	out, err := tool.Call(t.Context(), callInput(t, "mcp_example_tool", `{}`))
	require.NoError(t, err)

	prefix := `{"ok":true,"tool":"mcp_example_tool","result":`
	assert.True(t, strings.HasPrefix(out, prefix), "unexpected envelope: %s", out)

	payload := decodeCallOut(t, out)
	require.True(t, payload.OK)
	assert.Nil(t, payload.Error)

	// The nested MCP result is preserved verbatim: outer ok stays true
	// while the nested isError marks the operation itself as failed.
	var nested map[string]any
	require.NoError(t, json.Unmarshal(payload.Result, &nested))
	assert.Equal(t, true, nested["isError"])
	content, ok := nested["content"].([]any)
	require.True(t, ok)
	require.Len(t, content, 1)
	assert.Equal(t, "boom", content[0].(map[string]any)["text"])
	assert.Contains(t, out, `"isError":true`)
	assert.Equal(t, 1, exec.count())
}

func TestCallTool_NonJSONOutputBecomesString(t *testing.T) {
	set := finalizedSetWith(t, "mcp_plain_text")
	exec := &recordingExecutor{result: "plain text, not JSON"}
	tool := NewCallTool(set, exec, staticResolver{"mcp_plain_text": true})

	out, err := tool.Call(t.Context(), callInput(t, "mcp_plain_text", `{}`))
	require.NoError(t, err)
	assert.Contains(t, out, `"result":"plain text, not JSON"`, "plain output stays a JSON string value: %s", out)
	payload := decodeCallOut(t, out)
	require.True(t, payload.OK)
	var asString string
	require.NoError(t, json.Unmarshal(payload.Result, &asString))
	assert.Equal(t, "plain text, not JSON", asString)
}

func TestCallTool_ExecutionFailedEnvelope(t *testing.T) {
	set := finalizedSetWith(t, "mcp_a_b")
	underlying := errors.New("database is locked by another process")
	exec := &recordingExecutor{err: underlying}
	tool := NewCallTool(set, exec, staticResolver{"mcp_a_b": true})

	out, err := tool.Call(t.Context(), callInput(t, "mcp_a_b", `{}`))
	require.NoError(t, err, "execution failure is a recoverable envelope")
	payload := decodeCallOut(t, out)
	require.False(t, payload.OK)
	require.NotNil(t, payload.Error)
	assert.Equal(t, "EXECUTION_FAILED", payload.Error.Code)
	assert.Equal(t, underlying.Error(), payload.Error.Message, "the underlying error text is carried verbatim")
	assert.Equal(t, "mcp_a_b", payload.Tool)
}

func TestCallTool_InternalErrorIsRecoverableEnvelope(t *testing.T) {
	set := finalizedSetWith(t, "mcp_broken_nan")
	exec := &recordingExecutor{result: map[string]any{"content": math.NaN()}}
	tool := NewCallTool(set, exec, staticResolver{"mcp_broken_nan": true})

	out, err := tool.Call(t.Context(), callInput(t, "mcp_broken_nan", `{}`))
	require.NoError(t, err, "an unmarshalable result is a recoverable envelope, not a Go error")
	payload := decodeCallOut(t, out)
	require.False(t, payload.OK)
	require.NotNil(t, payload.Error)
	assert.Equal(t, "INTERNAL_ERROR", payload.Error.Code)
	assert.NotEmpty(t, payload.Error.Message)
	assert.Equal(t, "mcp_broken_nan", payload.Tool)
}

func TestCallTool_CancellationMidDispatchNoRetryGuidance(t *testing.T) {
	set := finalizedSetWith(t, "mcp_a_b")
	canceled := fmt.Errorf("dispatch aborted mid-call: %w", context.Canceled)
	exec := &recordingExecutor{err: canceled}
	tool := NewCallTool(set, exec, staticResolver{"mcp_a_b": true})

	out, err := tool.Call(t.Context(), callInput(t, "mcp_a_b", `{}`))
	require.NoError(t, err)
	payload := decodeCallOut(t, out)
	require.False(t, payload.OK)
	require.NotNil(t, payload.Error)
	assert.Equal(t, "EXECUTION_FAILED", payload.Error.Code)
	assert.Equal(t, canceled.Error(), payload.Error.Message, "the wrapped cancellation text is carried verbatim")
	assert.NotContains(t, out, "retry", "the envelope injects no retry instruction")
}

func TestCallTool_AmbiguousTimeoutReportsErrorAsIs(t *testing.T) {
	set := finalizedSetWith(t, "mcp_a_b")
	exec := &writeThenFail{err: fmt.Errorf("write completed, then: %w", context.DeadlineExceeded)}
	tool := NewCallTool(set, exec, staticResolver{"mcp_a_b": true})

	out, err := tool.Call(t.Context(), callInput(t, "mcp_a_b", `{}`))
	require.NoError(t, err)
	require.True(t, exec.completedWrite(), "the simulated write must have completed")
	payload := decodeCallOut(t, out)
	require.False(t, payload.OK)
	require.NotNil(t, payload.Error)
	assert.Equal(t, "EXECUTION_FAILED", payload.Error.Code)
	assert.Equal(t, exec.err.Error(), payload.Error.Message, "the deadline error is reported exactly as observed")
	assert.NotContains(t, out, "blindly repeat", "the envelope adds no blind-repeat guidance")
	assert.NotContains(t, out, "retry")
}

func TestCallTool_PassesCallerContextUnchanged(t *testing.T) {
	set := finalizedSetWith(t, "mcp_a_b")
	exec := &recordingExecutor{}
	tool := NewCallTool(set, exec, staticResolver{"mcp_a_b": true})

	base := t.Context()
	callerCtx := requeststate.SetRequestIDInContext(base, requeststate.GenerateRequestID(42))
	callerCtx = requeststate.WithToolScope(callerCtx, requeststate.ScopeOrchestrator)
	callerCtx = requeststate.WithActor(callerCtx, "orchestrator_session")
	wantID, ok := requeststate.GetRequestIDFromContext(callerCtx)
	require.True(t, ok)

	out, err := tool.Call(callerCtx, callInput(t, "mcp_a_b", `{}`))
	require.NoError(t, err)
	require.True(t, decodeCallOut(t, out).OK)

	_, gotCtx := exec.lastCall()
	gotID, ok := requeststate.GetRequestIDFromContext(gotCtx)
	require.True(t, ok)
	assert.Equal(t, wantID, gotID, "the request ID travels unchanged")
	chatID, ok := requeststate.GetChatIDFromContext(gotCtx)
	require.True(t, ok)
	assert.Equal(t, int64(42), chatID)
	assert.Equal(t, "orchestrator_session", requeststate.ActorFromContext(gotCtx))
	scope, ok := requeststate.ToolScopeFromContext(gotCtx)
	require.True(t, ok)
	assert.Equal(t, requeststate.ScopeOrchestrator, scope)
	wantDeadline, _ := base.Deadline()
	gotDeadline, _ := gotCtx.Deadline()
	assert.Equal(t, wantDeadline, gotDeadline, "the bridge adds no deadline of its own")
}

func TestCallTool_DispatchesExactlyOnceWithValidArguments(t *testing.T) {
	set := finalizedSetWith(t, "mcp_a_b")
	exec := &recordingExecutor{result: "done"}
	tool := NewCallTool(set, exec, staticResolver{"mcp_a_b": true})

	argumentsJSON := " {\n  \"odd\" : \" spacing \"\n} "
	out, err := tool.Call(t.Context(), callInput(t, "mcp_a_b", argumentsJSON))
	require.NoError(t, err)
	require.True(t, decodeCallOut(t, out).OK)

	assert.Equal(t, 1, exec.count(), "the executor is invoked exactly once")
	tc, _ := exec.lastCall()
	require.NotNil(t, tc.FunctionCall)
	assert.Equal(t, "mcp_a_b", tc.FunctionCall.Name)
	assert.Equal(t, argumentsJSON, tc.FunctionCall.Arguments, "arguments_json is forwarded byte-identical")
}

func TestCallTool_BuiltinContextAndErrorPropagation(t *testing.T) {
	set := finalizedSetWith(t, "mcp_state_builtin")
	builtin := &requestStateBuiltin{}
	tool := NewCallTool(set, builtin, staticResolver{"mcp_state_builtin": true})

	t.Run("request state reaches the builtin through the bridge", func(t *testing.T) {
		callerCtx := requeststate.WithActor(
			requeststate.SetRequestIDInContext(t.Context(), requeststate.GenerateRequestID(9)),
			"general_purpose",
		)
		out, err := tool.Call(callerCtx, callInput(t, "mcp_state_builtin", `{}`))
		require.NoError(t, err)
		payload := decodeCallOut(t, out)
		require.True(t, payload.OK)

		var decoded map[string]any
		require.NoError(t, json.Unmarshal(payload.Result, &decoded))
		assert.Equal(t, "general_purpose", decoded["actor"])
		assert.Equal(t, float64(9), decoded["chat_id"])
		require.NotNil(t, builtin.observed(), "the builtin saw the caller context")
	})

	t.Run("builtin error surfaces as EXECUTION_FAILED", func(t *testing.T) {
		out, err := tool.Call(t.Context(), callInput(t, "mcp_state_builtin", `{}`))
		require.NoError(t, err)
		payload := decodeCallOut(t, out)
		require.False(t, payload.OK)
		require.NotNil(t, payload.Error)
		assert.Equal(t, "EXECUTION_FAILED", payload.Error.Code)
		assert.Contains(t, payload.Error.Message, "needs request state")
	})
}

// TestCallToolScopeMissLogsDebugFallback mirrors the search-side pin: a
// marker-less deferred-target call emits exactly one Debug entry and answers
// identically to a Main-bound call; a bound marker emits none. No
// t.Parallel: the observer swaps the logging singleton.
func TestCallToolScopeMissLogsDebugFallback(t *testing.T) {
	logs := captureToolSearchLogs(t)
	set := finalizedSetWith(t, "mcp_a_b")
	exec := &recordingExecutor{result: map[string]any{"status": "done"}}
	tool := NewCallTool(set, exec, staticResolver{"mcp_a_b": true})

	outMiss, err := tool.Call(t.Context(), callInput(t, "mcp_a_b", `{}`))
	require.NoError(t, err)
	require.Equal(t, 1, exec.count(), "a valid deferred target must reach the executor")

	entries := scopeMissDebugEntries(logs)
	require.Len(t, entries, 1, "a marker-less call must emit exactly one scope-miss Debug entry")
	fields := entries[0].ContextMap()
	assert.Equal(t, "toolsearch", fields["component"])
	assert.Equal(t, "call_tool", fields["tool"])
	assert.Equal(t, "main", fields["scope"])

	outBound, err := tool.Call(requeststate.WithToolScope(t.Context(), requeststate.ScopeMain), callInput(t, "mcp_a_b", `{}`))
	require.NoError(t, err)
	assert.Equal(t, outMiss, outBound, "the permissive fallback must not change the response")
	assert.Equal(t, 2, exec.count())

	assert.Len(t, scopeMissDebugEntries(logs), 1, "a bound marker must emit no further scope-miss Debug entries")
}
