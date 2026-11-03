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

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
)

// scriptedDeleterCall is one deletion-seam invocation as the tool issued it.
type scriptedDeleterCall struct {
	ChatID   int64
	EdgeUUID string
}

// scriptedDeleterStep is one scripted seam outcome.
type scriptedDeleterStep struct {
	deleted int
	err     error
}

// scriptedDeleter scripts the EdgeDeleter seam call by call and records
// every observed chat ID and edge UUID.
type scriptedDeleter struct {
	mu    sync.Mutex
	calls []scriptedDeleterCall
	steps []scriptedDeleterStep
}

func (f *scriptedDeleter) DeleteEntityEdge(_ context.Context, chatID int64, edgeUUID string) (int, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, scriptedDeleterCall{ChatID: chatID, EdgeUUID: edgeUUID})
	if len(f.steps) == 0 {
		return 0, nil
	}
	step := f.steps[0]
	f.steps = f.steps[1:]
	return step.deleted, step.err
}

func (f *scriptedDeleter) callCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.calls)
}

func newDeleteTool(deleter EdgeDeleter) *DeleteEntityEdgeTool {
	return NewDeleteEntityEdgeTool(deleter, testLimits())
}

func deleteInput(uuid string) string { return fmt.Sprintf(`{"edge_uuid":%q}`, uuid) }

// oversizedEcho runs one call whose edge_uuid far exceeds the echo bound
// and returns the rejection text.
func oversizedEcho(t *testing.T, tool *DeleteEntityEdgeTool) string {
	t.Helper()
	_, err := tool.Call(mainScopeCtx(t, 5), fmt.Sprintf(`{"edge_uuid":%q}`, strings.Repeat("x", 200)))
	require.Error(t, err)
	return err.Error()
}

// TestDeleteEntityEdgeToolGuardRejectsNonMainScope pins the guard-before-
// seam order: every non-main or identity-less context is rejected without
// touching the deletion seam.
func TestDeleteEntityEdgeToolGuardRejectsNonMainScope(t *testing.T) {
	deleter := &scriptedDeleter{}
	tool := newDeleteTool(deleter)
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
			_, err := tool.Call(tc.ctx, deleteInput(canonicalUUID))
			require.Error(t, err)
			assert.Contains(t, err.Error(), "delete_entity_edge rejected")
			assert.Zero(t, deleter.callCount(), "no rejection may reach the deletion seam")
		})
	}
}

// TestDeleteEntityEdgeToolValidatesUUIDBeforeService rejects malformed
// UUIDs at the tool layer with an actionable message that points at the
// fact-search output and bounds the echoed input.
func TestDeleteEntityEdgeToolValidatesUUIDBeforeService(t *testing.T) {
	deleter := &scriptedDeleter{}
	tool := newDeleteTool(deleter)
	cases := []struct {
		name  string
		input string
	}{
		{name: "blank", input: `{"edge_uuid":""}`},
		{name: "whitespace only", input: `{"edge_uuid":"   "}`},
		{name: "plain text", input: `{"edge_uuid":"not-a-uuid"}`},
		{name: "truncated uuid", input: `{"edge_uuid":"123e4567-e89b-12d3-a456"}`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := tool.Call(mainScopeCtx(t, 5), tc.input)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "delete_entity_edge failed argument validation")
			assert.Contains(t, err.Error(), "is not a UUID")
			assert.Contains(t, err.Error(), "search_memory_facts")
			assert.Zero(t, deleter.callCount(), "uuid validation must precede any service access")
		})
	}
	assert.NotContains(t, oversizedEcho(t, tool), strings.Repeat("x", 65),
		"the echoed input must be bounded to 64 UTF-8 bytes")
	assert.Zero(t, deleter.callCount())
}

// TestDeleteEntityEdgeToolCanonicalizesUUID proves a case-variant UUID
// input reaches the seam as the canonical lowercase form, so retries
// behave identically.
func TestDeleteEntityEdgeToolCanonicalizesUUID(t *testing.T) {
	deleter := &scriptedDeleter{}
	tool := newDeleteTool(deleter)

	out, err := tool.Call(mainScopeCtx(t, 5), deleteInput(strings.ToUpper(canonicalUUID)))
	require.NoError(t, err)
	assert.Equal(t, `{"deleted":0}`, out)
	require.Equal(t, 1, deleter.callCount())

	deleter.mu.Lock()
	got := deleter.calls[0]
	deleter.mu.Unlock()
	assert.Equal(t, int64(5), got.ChatID)
	assert.Equal(t, canonicalUUID, got.EdgeUUID, "the seam must receive the canonical form")
}

// TestDeleteEntityEdgeToolResultMapping pins the envelope bytes for both
// definite outcomes.
func TestDeleteEntityEdgeToolResultMapping(t *testing.T) {
	t.Run("deleted one", func(t *testing.T) {
		deleter := &scriptedDeleter{steps: []scriptedDeleterStep{{deleted: 1}}}
		out, err := newDeleteTool(deleter).Call(mainScopeCtx(t, 5), deleteInput(canonicalUUID))
		require.NoError(t, err)
		assert.Equal(t, `{"deleted":1}`, out)
	})
	t.Run("miss", func(t *testing.T) {
		deleter := &scriptedDeleter{steps: []scriptedDeleterStep{{deleted: 0}}}
		out, err := newDeleteTool(deleter).Call(mainScopeCtx(t, 5), deleteInput(canonicalUUID))
		require.NoError(t, err)
		assert.Equal(t, `{"deleted":0}`, out)
	})
}

// TestDeleteEntityEdgeToolNoOracleByteIdentity proves absent,
// already-deleted, and cross-scope UUIDs produce byte-identical output:
// the envelope is never an existence oracle.
func TestDeleteEntityEdgeToolNoOracleByteIdentity(t *testing.T) {
	deleter := &scriptedDeleter{steps: []scriptedDeleterStep{
		{deleted: 0}, {deleted: 0}, {deleted: 0},
	}}
	tool := newDeleteTool(deleter)
	uuids := []string{
		"00000000-0000-0000-0000-000000000001", // absent
		"00000000-0000-0000-0000-000000000002", // already deleted
		"00000000-0000-0000-0000-000000000003", // owned by another chat
	}
	outputs := make([]string, len(uuids))
	for i, uuid := range uuids {
		out, err := tool.Call(mainScopeCtx(t, 5), deleteInput(uuid))
		require.NoError(t, err)
		outputs[i] = out
	}
	for i := 1; i < len(outputs); i++ {
		assert.Equal(t, outputs[0], outputs[i], "the three miss causes must be indistinguishable")
	}
	assert.Equal(t, `{"deleted":0}`, outputs[0])
}

// TestDeleteEntityEdgeToolIdempotentRetry proves retrying the same UUID
// after a success returns the miss envelope and reaches the seam exactly
// once more.
func TestDeleteEntityEdgeToolIdempotentRetry(t *testing.T) {
	deleter := &scriptedDeleter{steps: []scriptedDeleterStep{
		{deleted: 1}, {deleted: 0},
	}}
	tool := newDeleteTool(deleter)

	first, err := tool.Call(mainScopeCtx(t, 5), deleteInput(canonicalUUID))
	require.NoError(t, err)
	second, err := tool.Call(mainScopeCtx(t, 5), deleteInput(canonicalUUID))
	require.NoError(t, err)

	assert.Equal(t, `{"deleted":1}`, first)
	assert.Equal(t, `{"deleted":0}`, second)
	assert.Equal(t, 2, deleter.callCount(), "each retry reaches the seam exactly once")
}

// TestDeleteEntityEdgeToolUnknownOutcomeNoCount proves the sentinel maps to
// an error that carries no count for this call while still advising the
// idempotent retry.
func TestDeleteEntityEdgeToolUnknownOutcomeNoCount(t *testing.T) {
	cause := "graphmemory: delete-entity-edge failed: scripted transport failure after dispatch"
	deleter := &scriptedDeleter{steps: []scriptedDeleterStep{{
		err: fmt.Errorf("%w: %s", memory.ErrDeleteUnknownOutcome, cause),
	}}}
	tool := newDeleteTool(deleter)

	out, err := tool.Call(mainScopeCtx(t, 5), deleteInput(canonicalUUID))
	require.Error(t, err)
	assert.Empty(t, out, "the unknown outcome must never return a JSON envelope")
	msg := err.Error()
	assert.Contains(t, msg, "may or may not have been applied to the graph")
	assert.Contains(t, msg, "retrying the same UUID is safe")
	assert.Contains(t, msg, canonicalUUID)
	assert.Contains(t, msg, cause)
	assert.NotContains(t, msg, `"deleted":`, "no count may ride along an unknown outcome")
	assert.NotContains(t, msg, "deleted 1", "the unknown outcome must not claim the edge was deleted")
}

// TestDeleteEntityEdgeToolRefusalPassthrough proves definite refusals
// return prefixed with the operation name, state that no deletion was
// attempted, and preserve the cause for errors.Is matching.
func TestDeleteEntityEdgeToolRefusalPassthrough(t *testing.T) {
	cases := []struct {
		name   string
		seamEr error
		has    []string
	}{
		{
			name: "blocked chat",
			seamEr: errors.New(
				"mutation gate: chat 42 is blocked by a needs-reconciliation or corrupt journal row; mutations and new submissions are refused until an operator reconciles the journal"),
			has: []string{"blocked by a needs-reconciliation or corrupt journal row", "operator"},
		},
		{
			name: "shutting down",
			seamEr: errors.New(
				"edge deletion for chat 42 was refused before any deletion was attempted: memory service is shutting down; this call is refused, retry after the service restarts"),
			has: []string{"memory service is shutting down"},
		},
		{
			name: "caller gave up waiting for the gate",
			seamEr: fmt.Errorf(
				"edge deletion for chat 42 was refused before any deletion was attempted: mutation gate: gave up waiting for chat 42 to become free: %w",
				context.DeadlineExceeded),
			has: []string{"gave up waiting for chat 42"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			deleter := &scriptedDeleter{steps: []scriptedDeleterStep{{err: tc.seamEr}}}
			out, err := newDeleteTool(deleter).Call(mainScopeCtx(t, 42), deleteInput(canonicalUUID))
			require.Error(t, err)
			assert.Empty(t, out)
			assert.Contains(t, err.Error(), "delete_entity_edge refused or failed before any deletion was attempted")
			for _, want := range tc.has {
				assert.Contains(t, err.Error(), want)
			}
			assert.NotErrorIs(t, err, memory.ErrDeleteUnknownOutcome, "a definite refusal must never claim an unknown outcome")
		})
	}

	t.Run("cause stays matchable through the wrap", func(t *testing.T) {
		deleter := &scriptedDeleter{steps: []scriptedDeleterStep{{
			err: fmt.Errorf("mutation gate: gave up waiting for chat 42 to become free: %w", context.DeadlineExceeded),
		}}}
		_, err := newDeleteTool(deleter).Call(mainScopeCtx(t, 42), deleteInput(canonicalUUID))
		require.Error(t, err)
		assert.ErrorIs(t, err, context.DeadlineExceeded, "the tool wrap must preserve the cause chain")
	})
}

// TestDeleteEntityEdgeToolDescriptionStatesEdgeOnlyBoundary pins the
// honest description: edge-only caveats, miss indistinguishability,
// idempotent retry, and the unknown-outcome behavior, with no second-person
// recall or write instructions.
func TestDeleteEntityEdgeToolDescriptionStatesEdgeOnlyBoundary(t *testing.T) {
	desc := newDeleteTool(&scriptedDeleter{}).Description()
	for _, want := range []string{
		"node summaries",
		"episode text",
		"queued write",
		"reveals no existence information",
		"idempotent",
		"unknown-outcome error",
	} {
		assert.Contains(t, desc, want)
	}
	lower := strings.ToLower(desc)
	assert.NotContains(t, lower, "you", "descriptions are impersonal")
	assert.NotContains(t, lower, "recall", "descriptions never instruct when to recall")
}
