package graphtools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/graphmemory"
)

// scriptedEpisodeCall is one deletion-seam invocation as the tool issued it.
type scriptedEpisodeCall struct {
	ChatID      int64
	EpisodeUUID string
}

// scriptedEpisodeStep is one scripted seam outcome.
type scriptedEpisodeStep struct {
	res graphmemory.ScopedEpisodeRemovalResult
	err error
}

// scriptedEpisodeDeleter scripts the EpisodeDeleter seam call by call and
// records every observed chat ID and episode UUID.
type scriptedEpisodeDeleter struct {
	mu    sync.Mutex
	calls []scriptedEpisodeCall
	steps []scriptedEpisodeStep
}

func (f *scriptedEpisodeDeleter) DeleteEpisode(_ context.Context, chatID int64, episodeUUID string) (graphmemory.ScopedEpisodeRemovalResult, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, scriptedEpisodeCall{ChatID: chatID, EpisodeUUID: episodeUUID})
	if len(f.steps) == 0 {
		return graphmemory.ScopedEpisodeRemovalResult{SummaryRefresh: graphmemory.SummaryRefreshComplete}, nil
	}
	step := f.steps[0]
	f.steps = f.steps[1:]
	return step.res, step.err
}

func (f *scriptedEpisodeDeleter) callCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.calls)
}

func (f *scriptedEpisodeDeleter) lastCall(t *testing.T) scriptedEpisodeCall {
	t.Helper()
	f.mu.Lock()
	defer f.mu.Unlock()
	require.NotEmpty(t, f.calls, "the seam must have been called")
	return f.calls[len(f.calls)-1]
}

func newDeleteEpisodeTool(deleter EpisodeDeleter) *DeleteEpisodeTool {
	return NewDeleteEpisodeTool(deleter, testLimits(), testResultCaps())
}

func episodeInput(uuid string) string { return fmt.Sprintf(`{"uuid":%q}`, uuid) }

// missEnvelope is the byte-exact resolved-miss output for one episode UUID.
func missEnvelope(uuid string) string {
	return fmt.Sprintf(`{"outcome":"completed","uuid":%q,"deleted":0,"affected":{"facts_deleted":0,"facts_updated":0,"entities_deleted":0},"summary_refresh":"complete","warnings":[],"truncated":false}`, uuid)
}

// TestDeleteEpisodeToolGuardRejectsNonMainScope pins the guard-before-seam
// order: every non-main or identity-less context is rejected without
// touching the deletion seam.
func TestDeleteEpisodeToolGuardRejectsNonMainScope(t *testing.T) {
	deleter := &scriptedEpisodeDeleter{}
	tool := newDeleteEpisodeTool(deleter)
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
			_, err := tool.Call(tc.ctx, episodeInput(canonicalUUID))
			require.Error(t, err)
			assert.Contains(t, err.Error(), "delete_episode rejected")
			assert.Zero(t, deleter.callCount(), "no rejection may reach the deletion seam")
		})
	}
}

// TestDeleteEpisodeToolValidatesUUIDBeforeService rejects malformed UUIDs
// at the tool layer with an actionable message that points at the
// get_episodes output, rejects the sibling tool's argument name, and
// bounds the echoed input.
func TestDeleteEpisodeToolValidatesUUIDBeforeService(t *testing.T) {
	deleter := &scriptedEpisodeDeleter{}
	tool := newDeleteEpisodeTool(deleter)
	cases := []struct {
		name  string
		input string
	}{
		{name: "missing uuid", input: `{}`},
		{name: "explicit null", input: `{"uuid":null}`},
		{name: "non-string", input: `{"uuid":42}`},
		{name: "blank", input: `{"uuid":""}`},
		{name: "whitespace only", input: `{"uuid":"   "}`},
		{name: "plain text", input: `{"uuid":"not-a-uuid"}`},
		{name: "truncated uuid", input: `{"uuid":"123e4567-e89b-12d3-a456"}`},
		{name: "sibling tool key edge_uuid", input: `{"edge_uuid":"123e4567-e89b-12d3-a456-426614174000"}`},
		{name: "array not object", input: `[{"uuid":"123e4567-e89b-12d3-a456-426614174000"}]`},
		{name: "trailing garbage", input: `{"uuid":"123e4567-e89b-12d3-a456-426614174000"} extra`},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			_, err := tool.Call(mainScopeCtx(t, 5), tc.input)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "delete_episode failed argument validation")
			assert.Zero(t, deleter.callCount(), "uuid validation must precede any service access")
		})
	}
	t.Run("sibling key named as unknown argument", func(t *testing.T) {
		_, err := tool.Call(mainScopeCtx(t, 5), `{"edge_uuid":"123e4567-e89b-12d3-a456-426614174000"}`)
		require.Error(t, err)
		assert.Contains(t, err.Error(), `unknown argument "edge_uuid"`)
		assert.Contains(t, err.Error(), "the only allowed argument is uuid")
	})
	t.Run("not-a-uuid wording points at get_episodes", func(t *testing.T) {
		_, err := tool.Call(mainScopeCtx(t, 5), `{"uuid":"nope"}`)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "is not a UUID")
		assert.Contains(t, err.Error(), "get_episodes")
	})
	_, err := tool.Call(mainScopeCtx(t, 5), fmt.Sprintf(`{"uuid":%q}`, strings.Repeat("x", 200)))
	require.Error(t, err)
	assert.NotContains(t, err.Error(), strings.Repeat("x", 65), "the echoed input must be bounded to 64 UTF-8 bytes")
	assert.Zero(t, deleter.callCount())
}

// TestDeleteEpisodeToolCanonicalizesUUID proves a case-variant UUID input
// reaches the seam as the canonical lowercase form with the trusted chat
// ID, so retries behave identically.
func TestDeleteEpisodeToolCanonicalizesUUID(t *testing.T) {
	for _, chatID := range []int64{5, -1001234567890} {
		deleter := &scriptedEpisodeDeleter{}
		tool := newDeleteEpisodeTool(deleter)

		out, err := tool.Call(mainScopeCtx(t, chatID), episodeInput(strings.ToUpper(canonicalUUID)))
		require.NoError(t, err)
		assert.Equal(t, missEnvelope(canonicalUUID), out, "the default zero-result step reports a miss envelope")

		got := deleter.lastCall(t)
		assert.Equal(t, chatID, got.ChatID)
		assert.Equal(t, canonicalUUID, got.EpisodeUUID, "the seam must receive the canonical form")
	}
}

// TestDeleteEpisodeToolCompletedEnvelope pins the acknowledged-cleanup
// envelope bytes exactly: field order, zero-valued counts, empty warnings
// array, and no truncation.
func TestDeleteEpisodeToolCompletedEnvelope(t *testing.T) {
	deleter := &scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{{
		res: graphmemory.ScopedEpisodeRemovalResult{
			EpisodeDeleted:  1,
			FactsDeleted:    1,
			FactsUpdated:    1,
			EntitiesDeleted: 0,
			SummaryRefresh:  graphmemory.SummaryRefreshComplete,
		},
	}}}
	out, err := newDeleteEpisodeTool(deleter).Call(mainScopeCtx(t, 5), episodeInput(canonicalUUID))
	require.NoError(t, err)
	assert.Equal(t, `{"outcome":"completed","uuid":"123e4567-e89b-12d3-a456-426614174000","deleted":1,"affected":{"facts_deleted":1,"facts_updated":1,"entities_deleted":0},"summary_refresh":"complete","warnings":[],"truncated":false}`, out)
}

// TestDeleteEpisodeToolMissEnvelopeByteIdentity proves absent,
// already-deleted, and cross-chat UUIDs produce the identical miss shape:
// no error, no warnings, and no cause distinction beyond each call's own
// canonical UUID.
func TestDeleteEpisodeToolMissEnvelopeByteIdentity(t *testing.T) {
	deleter := &scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{
		{res: graphmemory.ScopedEpisodeRemovalResult{SummaryRefresh: graphmemory.SummaryRefreshComplete}},
		{res: graphmemory.ScopedEpisodeRemovalResult{SummaryRefresh: graphmemory.SummaryRefreshComplete}},
		{res: graphmemory.ScopedEpisodeRemovalResult{SummaryRefresh: graphmemory.SummaryRefreshComplete}},
	}}
	tool := newDeleteEpisodeTool(deleter)
	uuids := []string{
		"00000000-0000-0000-0000-000000000001", // absent
		"00000000-0000-0000-0000-000000000002", // already deleted
		"00000000-0000-0000-0000-000000000003", // owned by another chat
	}
	outputs := make([]string, len(uuids))
	for i, uuid := range uuids {
		out, err := tool.Call(mainScopeCtx(t, 5), episodeInput(uuid))
		require.NoError(t, err)
		assert.Equal(t, missEnvelope(uuid), out)
		outputs[i] = out
	}
	// Byte-identical modulo the per-call UUID: no miss cause may leak.
	for i := 1; i < len(outputs); i++ {
		assert.Equal(t,
			strings.ReplaceAll(outputs[0], uuids[0], "X"),
			strings.ReplaceAll(outputs[i], uuids[i], "X"),
			"the three miss causes must be indistinguishable")
	}
}

// TestDeleteEpisodeToolWarningEnvelope pins the confirmed-cleanup warning
// shape: acknowledged counts unchanged, the stable warning code present,
// and no truncation under the production-sized budget.
func TestDeleteEpisodeToolWarningEnvelope(t *testing.T) {
	deleter := &scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{{
		res: graphmemory.ScopedEpisodeRemovalResult{
			EpisodeDeleted:  1,
			FactsDeleted:    2,
			FactsUpdated:    1,
			EntitiesDeleted: 3,
			SummaryRefresh:  graphmemory.SummaryRefreshIncompleteOrUnknown,
		},
	}}}
	out, err := newDeleteEpisodeTool(deleter).Call(mainScopeCtx(t, 5), episodeInput(canonicalUUID))
	require.NoError(t, err)
	assert.Equal(t, `{"outcome":"completed-with-warning","uuid":"123e4567-e89b-12d3-a456-426614174000","deleted":1,"affected":{"facts_deleted":2,"facts_updated":1,"entities_deleted":3},"summary_refresh":"incomplete-or-unknown","warnings":[{"code":"summary-refresh-incomplete-or-unknown"}],"truncated":false}`, out)
}

// TestDeleteEpisodeToolUnknownSummaryRefreshIsConservative proves only the
// exact complete acknowledgment maps to the completed/complete shape: an
// empty and an arbitrary unrecognized state both take the warning shape,
// so a zero-value or future state never claims a certainly fresh summary.
func TestDeleteEpisodeToolUnknownSummaryRefreshIsConservative(t *testing.T) {
	warningShape := `{"outcome":"completed-with-warning","uuid":"%s","deleted":0,"affected":{"facts_deleted":0,"facts_updated":0,"entities_deleted":0},"summary_refresh":"incomplete-or-unknown","warnings":[{"code":"summary-refresh-incomplete-or-unknown"}],"truncated":false}`
	for _, tc := range []struct {
		name  string
		state graphmemory.SummaryRefreshState
	}{
		{name: "empty state", state: ""},
		{name: "unrecognized state", state: "partially-refreshed"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			deleter := &scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{{
				res: graphmemory.ScopedEpisodeRemovalResult{SummaryRefresh: tc.state},
			}}}
			out, err := newDeleteEpisodeTool(deleter).Call(mainScopeCtx(t, 5), episodeInput(canonicalUUID))
			require.NoError(t, err)
			assert.Equal(t, fmt.Sprintf(warningShape, canonicalUUID), out)
		})
	}
	t.Run("only the exact complete state reports complete", func(t *testing.T) {
		deleter := &scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{{
			res: graphmemory.ScopedEpisodeRemovalResult{SummaryRefresh: graphmemory.SummaryRefreshComplete},
		}}}
		out, err := newDeleteEpisodeTool(deleter).Call(mainScopeCtx(t, 5), episodeInput(canonicalUUID))
		require.NoError(t, err)
		assert.Equal(t, missEnvelope(canonicalUUID), out)
		assert.NotContains(t, out, `"summary_refresh":""`)
	})
}

// TestDeleteEpisodeToolPartialOrUnknownNoCounts proves the sentinel maps
// to an error that carries no envelope and no counts, names the episode,
// carries the cause, and demands inspection without advising an automatic
// rerun.
func TestDeleteEpisodeToolPartialOrUnknownNoCounts(t *testing.T) {
	cause := "graphmemory: remove-episode-scoped was dispatched but failed: scripted transport failure after dispatch"
	deleter := &scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{{
		err: fmt.Errorf("%w: %s", memory.ErrDeleteEpisodeUnknownOutcome, cause),
	}}}
	tool := newDeleteEpisodeTool(deleter)

	out, err := tool.Call(mainScopeCtx(t, 5), episodeInput(canonicalUUID))
	require.Error(t, err)
	assert.Empty(t, out, "the unknown outcome must never return a JSON envelope")
	msg := err.Error()
	assert.Contains(t, msg, "delete_episode")
	assert.Contains(t, msg, canonicalUUID)
	assert.Contains(t, msg, cause)
	assert.Contains(t, msg, "Do not retry automatically")
	assert.Contains(t, msg, "inspect")
	assert.NotContains(t, msg, `"deleted":`, "no count may ride along an unknown outcome")
	assert.NotContains(t, msg, "retrying the same UUID is safe", "episode deletion has no edge-tool idempotent-retry guarantee")
	assert.NotContains(t, msg, "idempotent", "episode deletion has no edge-tool idempotent-retry guarantee")
}

// TestDeleteEpisodeToolRefusalPredispatch proves definite refusals state
// that no graph change was dispatched, preserve the cause chain for
// errors.Is matching, and never claim the unknown-outcome sentinel.
func TestDeleteEpisodeToolRefusalPredispatch(t *testing.T) {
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
				"episode deletion for chat 42 was refused before any deletion was attempted: memory service is shutting down; this call is refused, retry after the service restarts"),
			has: []string{"memory service is shutting down"},
		},
		{
			name: "caller gave up waiting for the gate",
			seamEr: fmt.Errorf(
				"episode deletion for chat 42 was refused before any deletion was attempted: mutation gate: gave up waiting for chat 42 to become free: %w",
				context.DeadlineExceeded),
			has: []string{"gave up waiting for chat 42"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			deleter := &scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{{err: tc.seamEr}}}
			out, err := newDeleteEpisodeTool(deleter).Call(mainScopeCtx(t, 42), episodeInput(canonicalUUID))
			require.Error(t, err)
			assert.Empty(t, out)
			assert.Contains(t, err.Error(), "delete_episode refused or failed before any graph change was dispatched")
			for _, want := range tc.has {
				assert.Contains(t, err.Error(), want)
			}
			assert.NotErrorIs(t, err, memory.ErrDeleteEpisodeUnknownOutcome, "a definite refusal must never claim an unknown outcome")
		})
	}

	t.Run("cause stays matchable through the wrap", func(t *testing.T) {
		deleter := &scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{{
			err: fmt.Errorf("mutation gate: gave up waiting for chat 42 to become free: %w", context.DeadlineExceeded),
		}}}
		_, err := newDeleteEpisodeTool(deleter).Call(mainScopeCtx(t, 42), episodeInput(canonicalUUID))
		require.Error(t, err)
		assert.ErrorIs(t, err, context.DeadlineExceeded, "the tool wrap must preserve the cause chain")
	})
}

// TestDeleteEpisodeToolSchemaAndDescription pins the schema and
// description byte-exactly: single uuid argument with no property
// description, honest synchronous-operation caveats, and impersonal
// wording.
func TestDeleteEpisodeToolSchemaAndDescription(t *testing.T) {
	specDescription := `Delete one episode from this chat's graph memory, remove its support from associated facts, and remove facts/entities that become unsupported under the retention rules. Shared facts and entities with remaining references are retained. Summary refresh may be incomplete. A retained summary may be stale and may reference the deleted episode. This synchronous operation is not journaled; partial or unknown results require inspection before retry. It does not guarantee complete erasure or repair saga/community state.`
	wantParams := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"uuid": map[string]any{
				"type":   "string",
				"format": "uuid",
			},
		},
		"required":             []string{"uuid"},
		"additionalProperties": false,
	}

	tool := NewDeleteEpisodeTool(&scriptedEpisodeDeleter{}, testLimits(), testResultCaps())
	assert.Equal(t, ToolNameDeleteEpisode, tool.Name())
	assert.Equal(t, specDescription, tool.Description())

	got := tool.GetOpenAISchema()
	require.NotNil(t, got.Function)
	assert.Equal(t, "function", got.Type)
	assert.Equal(t, ToolNameDeleteEpisode, got.Function.Name)
	assert.Equal(t, specDescription, got.Function.Description)
	assert.Equal(t, wantParams, got.Function.Parameters)

	paramsJSON, err := json.Marshal(got.Function.Parameters)
	require.NoError(t, err)
	assert.JSONEq(t, `{"type":"object","properties":{"uuid":{"type":"string","format":"uuid"}},"required":["uuid"],"additionalProperties":false}`, string(paramsJSON))
	uuidProp, ok := got.Function.Parameters.(map[string]any)["properties"].(map[string]any)["uuid"].(map[string]any)
	require.True(t, ok)
	assert.Len(t, uuidProp, 2, "the uuid property carries type and format only, no description")

	lower := strings.ToLower(specDescription)
	assert.NotContains(t, lower, "you", "descriptions are impersonal")
	assert.NotContains(t, lower, "recall", "descriptions never instruct when to recall")
}

// TestDeleteEpisodeToolEnvelopeFitsBudget pins the budget behavior through
// the shared codec: the production-sized budget never clips, and a budget
// sized to the mandatory core still returns the full core as valid JSON
// with the warning entry clipped and truncated set, never an error.
func TestDeleteEpisodeToolEnvelopeFitsBudget(t *testing.T) {
	warningResult := graphmemory.ScopedEpisodeRemovalResult{
		EpisodeDeleted:  1,
		FactsDeleted:    2,
		FactsUpdated:    1,
		EntitiesDeleted: 3,
		SummaryRefresh:  graphmemory.SummaryRefreshIncompleteOrUnknown,
	}

	t.Run("production budget returns the warning envelope unclipped", func(t *testing.T) {
		deleter := &scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{{res: warningResult}}}
		out, err := newDeleteEpisodeTool(deleter).Call(mainScopeCtx(t, 5), episodeInput(canonicalUUID))
		require.NoError(t, err)
		assert.Contains(t, out, `"code":"summary-refresh-incomplete-or-unknown"`)
		assert.Contains(t, out, `"truncated":false`)
	})

	t.Run("core-sized budget clips the warning and keeps the core", func(t *testing.T) {
		// The core is the same envelope with an empty warnings array; its
		// encoded length is computed here, never hardcoded.
		coreEnv := envelope.EpisodeDeletionEnvelope{
			Outcome:        string(graphmemory.OutcomeCompletedWithWarning),
			UUID:           canonicalUUID,
			Deleted:        warningResult.EpisodeDeleted,
			Affected:       envelope.DeletionAffected{FactsDeleted: 2, FactsUpdated: 1, EntitiesDeleted: 3},
			SummaryRefresh: string(graphmemory.SummaryRefreshIncompleteOrUnknown),
			Warnings:       []envelope.Warning{},
		}
		core, err := json.Marshal(coreEnv)
		require.NoError(t, err)
		trimmedEnv := coreEnv
		trimmedEnv.Truncated = true
		wantTrimmed, err := json.Marshal(trimmedEnv)
		require.NoError(t, err)

		deleter := &scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{{res: warningResult}}}
		tool := NewDeleteEpisodeTool(deleter, testLimits(), ResultCaps{ResultBudgetBytes: len(core)})
		out, err := tool.Call(mainScopeCtx(t, 5), episodeInput(canonicalUUID))
		require.NoError(t, err, "a confirmed cleanup is never reported failed for size")
		assert.Equal(t, string(wantTrimmed), out)
		assert.Contains(t, out, `"warnings":[]`)
		assert.Contains(t, out, `"truncated":true`)
		assert.Contains(t, out, `"outcome":"completed-with-warning"`)
	})
}

// TestDeleteEpisodeToolSummaryStateMapping pins the state-to-envelope mapping
// through the live Call path. ClassifyScopedRemoval is not used: it has no
// production caller, so this test is the load-bearing check for the
// completed-with-warning mapping.
func TestDeleteEpisodeToolSummaryStateMapping(t *testing.T) {
	cases := []struct {
		name        string
		state       graphmemory.SummaryRefreshState
		wantOutcome string
		wantRefresh string
		wantCode    string
	}{
		{"complete stays completed", graphmemory.SummaryRefreshComplete, "completed", "complete", ""},
		{"stale-kept warns", graphmemory.SummaryRefreshStaleKept, "completed-with-warning", "stale-kept", warningSummaryRefreshStaleKept},
		{"incomplete warns", graphmemory.SummaryRefreshIncompleteOrUnknown, "completed-with-warning", "incomplete-or-unknown", warningSummaryRefreshIncompleteOrUnknown},
		{"stale and incomplete warns with the combined code", graphmemory.SummaryRefreshStaleAndIncomplete, "completed-with-warning", "stale-and-incomplete", warningSummaryRefreshStaleAndIncomplete},
		{"unrecognized state degrades", graphmemory.SummaryRefreshState("partially-refreshed"), "completed-with-warning", "incomplete-or-unknown", warningSummaryRefreshIncompleteOrUnknown},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			deleter := &scriptedEpisodeDeleter{steps: []scriptedEpisodeStep{{
				res: graphmemory.ScopedEpisodeRemovalResult{EpisodeDeleted: 1, SummaryRefresh: tc.state},
			}}}
			out, err := newDeleteEpisodeTool(deleter).Call(mainScopeCtx(t, 5), episodeInput(canonicalUUID))
			require.NoError(t, err)

			var doc envelope.EpisodeDeletionEnvelope
			require.NoError(t, json.Unmarshal([]byte(out), &doc))
			assert.Equal(t, tc.wantOutcome, doc.Outcome)
			assert.Equal(t, tc.wantRefresh, doc.SummaryRefresh)
			if tc.wantCode == "" {
				assert.Empty(t, doc.Warnings)
				assert.NotContains(t, out, "completed-with-warning")
				return
			}
			require.Len(t, doc.Warnings, 1, "at most one warning code per deletion")
			assert.Equal(t, tc.wantCode, doc.Warnings[0].Code)
			assert.NotContains(t, out, `"summary_refresh":"complete"`, "a non-complete refresh must never report complete")
		})
	}
}
