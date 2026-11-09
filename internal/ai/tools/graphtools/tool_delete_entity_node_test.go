package graphtools

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
)

// scriptedNodeDeleterCall is one node-deletion-seam invocation as the tool
// issued it.
type scriptedNodeDeleterCall struct {
	ChatID   int64
	NodeUUID string
}

// scriptedNodeDeleterStep is one scripted seam outcome.
type scriptedNodeDeleterStep struct {
	deleted int
	err     error
}

// scriptedNodeDeleter scripts the NodeDeleter seam call by call and records
// every observed chat ID and node UUID.
type scriptedNodeDeleter struct {
	mu    sync.Mutex
	calls []scriptedNodeDeleterCall
	steps []scriptedNodeDeleterStep
}

func (f *scriptedNodeDeleter) DeleteEntityNode(_ context.Context, chatID int64, nodeUUID string) (int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, scriptedNodeDeleterCall{ChatID: chatID, NodeUUID: nodeUUID})
	if len(f.steps) == 0 {
		return 0, nil
	}
	step := f.steps[0]
	f.steps = f.steps[1:]
	return step.deleted, step.err
}

func (f *scriptedNodeDeleter) callCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.calls)
}

func (f *scriptedNodeDeleter) recordedCalls() []scriptedNodeDeleterCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]scriptedNodeDeleterCall(nil), f.calls...)
}

func newDeleteEntityNodeTool(deleter NodeDeleter) *DeleteEntityNodeTool {
	return NewDeleteEntityNodeTool(deleter, testLimits())
}

func nodeDeleteInput(u string) string { return fmt.Sprintf(`{"node_uuid":%q}`, u) }

// assertionNoNodeContent proves a log field set carries no node payload:
// only identifiers, the group, the outcome, and the tool name are allowed.
func assertNoNodeContentFields(t *testing.T, fields map[string]any) {
	t.Helper()
	for _, key := range []string{"name", "summary", "content", "node_name", "episode_text"} {
		assert.NotContains(t, fields, key, "no log field may carry node or episode content")
	}
}

// TestDeleteEntityNodeToolGuardRejectsNonMainScope pins the guard-before-
// seam order: every non-main or identity-less context is rejected without
// touching the deletion seam.
func TestDeleteEntityNodeToolGuardRejectsNonMainScope(t *testing.T) {
	deleter := &scriptedNodeDeleter{}
	tool := newDeleteEntityNodeTool(deleter)
	noScope := requeststate.SetRequestIDInContext(t.Context(), requeststate.GenerateRequestID(5))
	cases := []struct {
		name string
		ctx  context.Context
	}{
		{name: "absent scope marker", ctx: noScope},
		{name: "subagent leaf", ctx: requeststate.WithToolScope(mainScopeCtx(t, 5), requeststate.ScopeSubagentLeaf)},
		{name: "orchestrator", ctx: requeststate.WithToolScope(mainScopeCtx(t, 5), requeststate.ScopeOrchestrator)},
		{name: "cron", ctx: requeststate.WithToolScope(mainScopeCtx(t, 5), requeststate.ScopeCron)},
		{name: "wiki", ctx: requeststate.WithToolScope(mainScopeCtx(t, 5), requeststate.ScopeWiki)},
		{name: "main scope without chat id", ctx: requeststate.WithToolScope(t.Context(), requeststate.ScopeMain)},
		{name: "zero chat id", ctx: mainScopeCtx(t, 0)},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := tool.Call(tc.ctx, nodeDeleteInput(canonicalUUID))
			require.Error(t, err)
			assert.Contains(t, err.Error(), "delete_entity_node rejected")
			assert.Zero(t, deleter.callCount(), "no rejection may reach the deletion seam")
		})
	}
}

// TestDeleteEntityNodeToolValidatesNodeUUID rejects malformed arguments at
// the tool layer with an actionable message that points at the node-search
// output and bounds the echoed input.
func TestDeleteEntityNodeToolValidatesNodeUUID(t *testing.T) {
	deleter := &scriptedNodeDeleter{}
	tool := newDeleteEntityNodeTool(deleter)
	cases := []struct {
		name  string
		input string
		want  string
	}{
		{name: "blank", input: `{"node_uuid":""}`, want: "is not a UUID"},
		{name: "whitespace only", input: `{"node_uuid":"   "}`, want: "is not a UUID"},
		{name: "plain text", input: `{"node_uuid":"not-a-uuid"}`, want: "is not a UUID"},
		{name: "truncated uuid", input: `{"node_uuid":"123e4567-e89b-12d3-a456"}`, want: "is not a UUID"},
		{name: "unknown argument", input: fmt.Sprintf(`{"edge_uuid":%q}`, canonicalUUID), want: `unknown argument "edge_uuid"; the only allowed argument is node_uuid`},
		{name: "json null", input: `{"node_uuid":null}`, want: "node_uuid must be a string, not null"},
		{name: "non-string", input: `{"node_uuid":42}`, want: "node_uuid must be a string"},
		{name: "absent", input: `{}`, want: "node_uuid is required"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := tool.Call(mainScopeCtx(t, 5), tc.input)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "delete_entity_node failed argument validation")
			assert.Contains(t, err.Error(), tc.want)
			assert.Zero(t, deleter.callCount(), "argument validation must precede any service access")
		})
	}

	t.Run("echoed uuid is bounded", func(t *testing.T) {
		_, err := tool.Call(mainScopeCtx(t, 5), nodeDeleteInput(strings.Repeat("x", 200)))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "is not a UUID")
		assert.NotContains(t, err.Error(), strings.Repeat("x", 65),
			"the echoed input must be bounded to 64 UTF-8 bytes")
		assert.NotContains(t, err.Error(), strings.Repeat("x", 200),
			"the rejection must never echo the whole oversized argument")
		assert.Zero(t, deleter.callCount())
	})
}

// TestDeleteEntityNodeToolCanonicalizesUUID proves case and hyphen variants
// of one UUID reach the seam as the canonical lowercase hyphenated form, so
// retries behave identically.
func TestDeleteEntityNodeToolCanonicalizesUUID(t *testing.T) {
	deleter := &scriptedNodeDeleter{steps: []scriptedNodeDeleterStep{
		{deleted: 1}, {deleted: 1},
	}}
	tool := newDeleteEntityNodeTool(deleter)
	hyphenless := strings.ReplaceAll(canonicalUUID, "-", "")
	require.Len(t, hyphenless, 32, "the fixture must exercise the 32-hex form")

	for _, variant := range []string{strings.ToUpper(canonicalUUID), hyphenless} {
		out, err := tool.Call(mainScopeCtx(t, 5), nodeDeleteInput(variant))
		require.NoError(t, err)
		assert.Equal(t, `{"deleted":1}`, out)
	}

	calls := deleter.recordedCalls()
	require.Len(t, calls, 2)
	for _, call := range calls {
		assert.Equal(t, int64(5), call.ChatID)
		assert.Equal(t, canonicalUUID, call.NodeUUID, "the seam must receive the canonical form")
	}
}

// TestDeleteEntityNodeToolCountEnvelope pins the envelope bytes: a count
// only, for both definite outcomes.
func TestDeleteEntityNodeToolCountEnvelope(t *testing.T) {
	t.Run("deleted one", func(t *testing.T) {
		deleter := &scriptedNodeDeleter{steps: []scriptedNodeDeleterStep{{deleted: 1}}}
		out, err := newDeleteEntityNodeTool(deleter).Call(mainScopeCtx(t, 5), nodeDeleteInput(canonicalUUID))
		require.NoError(t, err)
		assert.Equal(t, `{"deleted":1}`, out)
	})
	t.Run("miss is a success", func(t *testing.T) {
		deleter := &scriptedNodeDeleter{steps: []scriptedNodeDeleterStep{{deleted: 0}}}
		out, err := newDeleteEntityNodeTool(deleter).Call(mainScopeCtx(t, 5), nodeDeleteInput(canonicalUUID))
		require.NoError(t, err, "a miss is a success, not an error")
		assert.Equal(t, `{"deleted":0}`, out)
	})
}

// TestDeleteEntityNodeToolUnknownOutcome proves the sentinel maps to an
// error that carries no count for this call while still advising the
// idempotent retry.
func TestDeleteEntityNodeToolUnknownOutcome(t *testing.T) {
	cause := "graphmemory: delete-entity-node failed: scripted transport failure after dispatch"
	deleter := &scriptedNodeDeleter{steps: []scriptedNodeDeleterStep{{
		err: fmt.Errorf("%w: %s", memory.ErrNodeDeleteUnknownOutcome, cause),
	}}}
	tool := newDeleteEntityNodeTool(deleter)

	out, err := tool.Call(mainScopeCtx(t, 5), nodeDeleteInput(canonicalUUID))
	require.Error(t, err)
	assert.Empty(t, out, "the unknown outcome must never return a JSON envelope")
	msg := err.Error()
	assert.Contains(t, msg, "delete_entity_node")
	assert.Contains(t, msg, "unknown outcome")
	assert.Contains(t, msg, "may or may not have been applied")
	assert.Contains(t, msg, "retrying the same UUID is safe")
	assert.Contains(t, msg, canonicalUUID)
	assert.Contains(t, msg, cause)
	assert.NotContains(t, msg, `"deleted":`, "no count may ride along an unknown outcome")
	assert.NotContains(t, msg, "deleted 1", "the unknown outcome must not claim the node was deleted")
	assert.NotContains(t, msg, "the node was deleted")
}

// TestDeleteEntityNodeToolRefusalPassthrough proves definite refusals return
// prefixed with the operation name and the node UUID, state that the node
// stands, and preserve the cause for errors.Is matching.
func TestDeleteEntityNodeToolRefusalPassthrough(t *testing.T) {
	cases := []struct {
		name   string
		seamEr error
		has    []string
	}{
		{
			name: "episode attribution refusal",
			seamEr: errors.New(
				"node deletion for chat 42 was refused: episode 123e4567-e89b-12d3-a456-426614174099 still mentions the node; delete the mentioning episodes first"),
			has: []string{"still mentions the node", "delete the mentioning episodes first"},
		},
		{
			name: "fact support refusal",
			seamEr: errors.New(
				"node deletion for chat 42 was refused: fact edge 123e4567-e89b-12d3-a456-426614174098 still connects the node; delete those facts first"),
			has: []string{"still connects the node", "delete those facts first"},
		},
		{
			name: "blocked chat",
			seamEr: errors.New(
				"mutation gate: chat 42 is blocked by a needs-reconciliation or corrupt journal row; mutations and new submissions are refused until an operator reconciles the journal"),
			has: []string{"blocked by a needs-reconciliation or corrupt journal row", "operator"},
		},
		{
			name:   "shutting down",
			seamEr: errors.New("memory service is shutting down; this call is refused, retry after the service restarts"),
			has:    []string{"memory service is shutting down"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			deleter := &scriptedNodeDeleter{steps: []scriptedNodeDeleterStep{{err: tc.seamEr}}}
			out, err := newDeleteEntityNodeTool(deleter).Call(mainScopeCtx(t, 42), nodeDeleteInput(canonicalUUID))
			require.Error(t, err)
			assert.Empty(t, out)
			msg := err.Error()
			assert.Contains(t, msg, "delete_entity_node")
			assert.Contains(t, msg, canonicalUUID)
			assert.Contains(t, msg, "the node was not removed")
			assert.Contains(t, msg, tc.seamEr.Error(), "the cause text must survive")
			for _, want := range tc.has {
				assert.Contains(t, msg, want)
			}
			assert.NotContains(t, msg, `"deleted":`, "a refusal must never carry a count")
			assert.NotContains(t, msg, "before any deletion was attempted",
				"a confirmed no-mutation refusal may follow a guarded-query dispatch")
			assert.NotErrorIs(t, err, memory.ErrNodeDeleteUnknownOutcome,
				"a definite refusal must never claim an unknown outcome")
		})
	}

	t.Run("cause stays matchable through the wrap", func(t *testing.T) {
		deleter := &scriptedNodeDeleter{steps: []scriptedNodeDeleterStep{{
			err: fmt.Errorf("mutation gate: gave up waiting for chat 42 to become free: %w", context.DeadlineExceeded),
		}}}
		_, err := newDeleteEntityNodeTool(deleter).Call(mainScopeCtx(t, 42), nodeDeleteInput(canonicalUUID))
		require.Error(t, err)
		assert.ErrorIs(t, err, context.DeadlineExceeded, "the tool wrap must preserve the cause chain")
		assert.NotErrorIs(t, err, memory.ErrNodeDeleteUnknownOutcome)
	})
}

// TestDeleteEntityNodeToolMetricsAndLogs pins the metric label per exit and
// the log event shape, including the absence of any node content.
func TestDeleteEntityNodeToolMetricsAndLogs(t *testing.T) {
	const chat = int64(777)
	chatLabel := fmt.Sprintf("%d", chat)
	toolName := ToolNameDeleteEntityNode

	t.Run("success records the deleted label and one info event", func(t *testing.T) {
		logs := captureGraphToolLogs(t)
		beforeDeleted := tupleValue(chatLabel, toolName, "deleted")
		beforeZero := tupleValue(chatLabel, toolName, "deleted_zero")
		beforeErr := tupleValue(chatLabel, toolName, "error")
		deleter := &scriptedNodeDeleter{steps: []scriptedNodeDeleterStep{{deleted: 1}}}

		out, err := newDeleteEntityNodeTool(deleter).Call(mainScopeCtx(t, chat), nodeDeleteInput(canonicalUUID))
		require.NoError(t, err)
		require.Equal(t, `{"deleted":1}`, out)

		assert.Equal(t, 1.0, tupleValue(chatLabel, toolName, "deleted")-beforeDeleted)
		assert.Equal(t, 0.0, tupleValue(chatLabel, toolName, "deleted_zero")-beforeZero)
		assert.Equal(t, 0.0, tupleValue(chatLabel, toolName, "error")-beforeErr)

		entries := logs.FilterMessage("node deletion outcome").All()
		require.Len(t, entries, 1)
		assert.Equal(t, zapcore.InfoLevel, entries[0].Level)
		fields := entries[0].ContextMap()
		assert.Equal(t, "graphtools", fields["component"])
		assert.Equal(t, toolName, fields["tool"])
		assert.Equal(t, chat, fields["chat_id"])
		assert.Equal(t, chatLabel, fields["group"])
		assert.Equal(t, canonicalUUID, fields["uuid"])
		assert.Equal(t, "deleted_one", fields["outcome"])
		assertNoNodeContentFields(t, fields)
		assert.Empty(t, logs.FilterMessage("graph tool call failed").All())
	})

	t.Run("miss records the deleted_zero label", func(t *testing.T) {
		logs := captureGraphToolLogs(t)
		beforeDeleted := tupleValue(chatLabel, toolName, "deleted")
		beforeZero := tupleValue(chatLabel, toolName, "deleted_zero")
		beforeErr := tupleValue(chatLabel, toolName, "error")
		deleter := &scriptedNodeDeleter{steps: []scriptedNodeDeleterStep{{deleted: 0}}}

		out, err := newDeleteEntityNodeTool(deleter).Call(mainScopeCtx(t, chat), nodeDeleteInput(canonicalUUID))
		require.NoError(t, err)
		require.Equal(t, `{"deleted":0}`, out)

		assert.Equal(t, 0.0, tupleValue(chatLabel, toolName, "deleted")-beforeDeleted)
		assert.Equal(t, 1.0, tupleValue(chatLabel, toolName, "deleted_zero")-beforeZero)
		assert.Equal(t, 0.0, tupleValue(chatLabel, toolName, "error")-beforeErr)

		entries := logs.FilterMessage("node deletion outcome").All()
		require.Len(t, entries, 1)
		assert.Equal(t, zapcore.InfoLevel, entries[0].Level)
		fields := entries[0].ContextMap()
		assert.Equal(t, "deleted_zero", fields["outcome"])
		assertNoNodeContentFields(t, fields)
	})

	t.Run("unknown outcome records error and bounded failure event", func(t *testing.T) {
		logs := captureGraphToolLogs(t)
		beforeDeleted := tupleValue(chatLabel, toolName, "deleted")
		beforeZero := tupleValue(chatLabel, toolName, "deleted_zero")
		beforeErr := tupleValue(chatLabel, toolName, "error")
		deleter := &scriptedNodeDeleter{steps: []scriptedNodeDeleterStep{{
			err: fmt.Errorf("%w: %s", memory.ErrNodeDeleteUnknownOutcome, strings.Repeat("u", 600)),
		}}}

		_, err := newDeleteEntityNodeTool(deleter).Call(mainScopeCtx(t, chat), nodeDeleteInput(canonicalUUID))
		require.Error(t, err)

		assert.Equal(t, 0.0, tupleValue(chatLabel, toolName, "deleted")-beforeDeleted)
		assert.Equal(t, 0.0, tupleValue(chatLabel, toolName, "deleted_zero")-beforeZero)
		assert.Equal(t, 1.0, tupleValue(chatLabel, toolName, "error")-beforeErr)

		outcomes := logs.FilterMessage("node deletion outcome").All()
		require.Len(t, outcomes, 1)
		assert.Equal(t, zapcore.WarnLevel, outcomes[0].Level)
		fields := outcomes[0].ContextMap()
		assert.Equal(t, "unknown_outcome", fields["outcome"])
		assert.Equal(t, canonicalUUID, fields["uuid"])
		assert.Equal(t, chatLabel, fields["group"])
		assertNoNodeContentFields(t, fields)

		failures := logs.FilterMessage("graph tool call failed").All()
		require.Len(t, failures, 1)
		failureFields := failures[0].ContextMap()
		assert.Equal(t, toolName, failureFields["tool"])
		assertNoNodeContentFields(t, failureFields)
		logged, ok := failureFields["error"].(string)
		require.True(t, ok, "WithError must emit zap's error field as text")
		assert.LessOrEqual(t, len(logged), memory.MaxLoggedErrorBytes,
			"the failure event must carry a bounded error")
	})

	t.Run("refusal records error and bounded failure event", func(t *testing.T) {
		logs := captureGraphToolLogs(t)
		beforeDeleted := tupleValue(chatLabel, toolName, "deleted")
		beforeZero := tupleValue(chatLabel, toolName, "deleted_zero")
		beforeErr := tupleValue(chatLabel, toolName, "error")
		deleter := &scriptedNodeDeleter{steps: []scriptedNodeDeleterStep{{
			err: fmt.Errorf("node deletion for chat 777 was refused: %s", strings.Repeat("f", 600)),
		}}}

		_, err := newDeleteEntityNodeTool(deleter).Call(mainScopeCtx(t, chat), nodeDeleteInput(canonicalUUID))
		require.Error(t, err)

		assert.Equal(t, 0.0, tupleValue(chatLabel, toolName, "deleted")-beforeDeleted)
		assert.Equal(t, 0.0, tupleValue(chatLabel, toolName, "deleted_zero")-beforeZero)
		assert.Equal(t, 1.0, tupleValue(chatLabel, toolName, "error")-beforeErr)

		outcomes := logs.FilterMessage("node deletion outcome").All()
		require.Len(t, outcomes, 1)
		assert.Equal(t, zapcore.WarnLevel, outcomes[0].Level)
		fields := outcomes[0].ContextMap()
		assert.Equal(t, "refused", fields["outcome"])
		assert.Equal(t, canonicalUUID, fields["uuid"])
		assertNoNodeContentFields(t, fields)

		failures := logs.FilterMessage("graph tool call failed").All()
		require.Len(t, failures, 1)
		failureFields := failures[0].ContextMap()
		assertNoNodeContentFields(t, failureFields)
		logged, ok := failureFields["error"].(string)
		require.True(t, ok, "WithError must emit zap's error field as text")
		assert.LessOrEqual(t, len(logged), memory.MaxLoggedErrorBytes,
			"the failure event must carry a bounded error")
	})
}

// TestDeleteEntityNodeToolDescription pins the destructive-surface contract
// phrases and the absence of any erasure promise or second-person prose.
func TestDeleteEntityNodeToolDescription(t *testing.T) {
	desc := newDeleteEntityNodeTool(&scriptedNodeDeleter{}).Description()
	for _, want := range []string{
		"destructive",
		"main-scope only",
		"refused",
		"membership edges",
		"deleted count",
		"0 or 1",
	} {
		assert.Contains(t, desc, want)
	}
	lower := strings.ToLower(desc)
	assert.NotContains(t, lower, "you", "descriptions are impersonal")
	assert.NotContains(t, lower, "your", "descriptions are impersonal")
	for _, banned := range []string{"guaranteed to erase", "completely purged", "forgets"} {
		assert.NotContains(t, desc, banned)
	}
}
