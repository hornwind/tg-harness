package graphtools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// fakeTripletAdder scripts the TripletAdder seam and records every request
// verbatim together with the chat ID it was issued for.
type fakeTripletAdder struct {
	mu      sync.Mutex
	calls   []memory.TripletRequest
	chatIDs []int64
	result  graphmemory.ScopedTripletResult
	err     error
}

func (f *fakeTripletAdder) AddTriplet(_ context.Context, chatID int64, req memory.TripletRequest) (graphmemory.ScopedTripletResult, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.calls = append(f.calls, req)
	f.chatIDs = append(f.chatIDs, chatID)
	return f.result, f.err
}

func (f *fakeTripletAdder) callCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.calls)
}

func (f *fakeTripletAdder) lastRequest(t *testing.T) (memory.TripletRequest, int64) {
	t.Helper()
	f.mu.Lock()
	defer f.mu.Unlock()
	require.NotEmpty(t, f.calls, "the seam must have been called")
	return f.calls[len(f.calls)-1], f.chatIDs[len(f.chatIDs)-1]
}

func newAddTripletTool(adder TripletAdder, caps ResultCaps) *AddTripletTool {
	return NewAddTripletTool(adder, testLimits(), caps)
}

// testResultCaps mirrors the registration wiring so cap-boundary rows pin
// the shipped values.
func testResultCaps() ResultCaps {
	return ResultCaps{NodeCap: 10, FactsCap: 20, ResultBudgetBytes: 16 * 1024}
}

// validTripletInput is the minimal well-formed add_triplet input.
func validTripletInput() string {
	return `{"source_node_name":"Alice","edge_name":"KNOWS","fact":"Alice knows Bob.","target_node_name":"Bob"}`
}

// ptrTime lifts a time value so optional engine temporal bounds can be
// scripted.
func ptrTime(t time.Time) *time.Time { return new(t) }

// scriptedTripletResult is the base confirmed-completion result: a
// retained edge between the two endpoints over stored nodes. Tests extend
// the nodes, edges, and counts for their own shapes.
func scriptedTripletResult(retainedEdgeUUID, sourceUUID, targetUUID string) graphmemory.ScopedTripletResult {
	return graphmemory.ScopedTripletResult{
		Outcome:        graphmemory.OutcomeCompleted,
		EdgeUUID:       retainedEdgeUUID,
		SourceNodeUUID: sourceUUID,
		TargetNodeUUID: targetUUID,
		NodesSaved:     2,
		EdgesSaved:     1,
		Nodes: []models.EntityNode{
			{UUID: sourceUUID, Name: "Alicia", Summary: "stored summary", Labels: []string{"Entity"}},
			{UUID: targetUUID, Name: "Bob", Labels: []string{"Entity"}},
		},
		Edges: []models.EntityEdge{{
			UUID: retainedEdgeUUID, Name: "KNOWS", Fact: "Alicia knows Bob.",
			SourceNodeUUID: sourceUUID, TargetNodeUUID: targetUUID,
			Episodes: []string{"11111111-1111-1111-1111-111111111111"},
			ValidAt:  ptrTime(time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)),
		}},
	}
}

// TestAddTripletSchemaPinned pins the schema and description byte-exactly
// against the pinned tool-surface definition, including the required-field
// order and the two-key UUID property shapes.
func TestAddTripletSchemaPinned(t *testing.T) {
	specDescription := `Add a fact between two named entities in this chat's graph memory without creating an episode. Optional node UUIDs refer to existing entities in this chat; their stored names are retained. Entity resolution, embeddings, fact deduplication, date inference, and contradiction invalidation may use inference and can update existing facts. The returned IDs are the actual resolved records. This synchronous operation is not journaled; a partial or unknown result must be inspected before retry.`
	wantParams := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"source_node_name": map[string]any{"type": "string"},
			"edge_name":        map[string]any{"type": "string"},
			"fact":             map[string]any{"type": "string"},
			"target_node_name": map[string]any{"type": "string"},
			"source_node_uuid": map[string]any{"type": "string", "format": "uuid"},
			"target_node_uuid": map[string]any{"type": "string", "format": "uuid"},
		},
		"required":             []string{"source_node_name", "edge_name", "fact", "target_node_name"},
		"additionalProperties": false,
	}

	tool := NewAddTripletTool(&fakeTripletAdder{}, testLimits(), testResultCaps())
	assert.Equal(t, ToolNameAddTriplet, tool.Name())
	assert.Equal(t, specDescription, tool.Description())

	got := tool.GetOpenAISchema()
	require.NotNil(t, got.Function)
	assert.Equal(t, "function", got.Type)
	assert.Equal(t, ToolNameAddTriplet, got.Function.Name)
	assert.Equal(t, specDescription, got.Function.Description)
	assert.Equal(t, wantParams, got.Function.Parameters)

	paramsJSON, err := json.Marshal(got.Function.Parameters)
	require.NoError(t, err)
	assert.JSONEq(t, `{"type":"object","properties":{"source_node_name":{"type":"string"},"edge_name":{"type":"string"},"fact":{"type":"string"},"target_node_name":{"type":"string"},"source_node_uuid":{"type":"string","format":"uuid"},"target_node_uuid":{"type":"string","format":"uuid"}},"required":["source_node_name","edge_name","fact","target_node_name"],"additionalProperties":false}`, string(paramsJSON))
	// Array order is semantic in JSON and in the pinned schema: the four
	// required names appear in the declared order.
	assert.Equal(t, wantParams["required"], got.Function.Parameters.(map[string]any)["required"])
}

// TestAddTripletValidationRejectsBeforeSeam drives every malformed-input
// shape through Call and proves each rejection happens at the tool layer
// with zero seam calls.
func TestAddTripletValidationRejectsBeforeSeam(t *testing.T) {
	base := validTripletInput()
	longName := strings.Repeat("a", 257)
	tests := []struct {
		name     string
		input    string
		mentions []string
	}{
		{name: "malformed json", input: `{`},
		{name: "array json", input: `[]`},
		{name: "scalar json", input: `5`},
		{name: "trailing json", input: fmt.Sprintf("%s {}", base)},
		{
			name:     "oversized raw input",
			input:    fmt.Sprintf(`{"fact":%q}`, strings.Repeat("f", 64*1024+1)),
			mentions: []string{"raw JSON limit"},
		},
		{name: "unknown key source", input: `{"source":1}`, mentions: []string{`unknown argument "source"`}},
		{name: "unknown key edge", input: `{"edge":1}`, mentions: []string{`unknown argument "edge"`}},
		{name: "unknown key fact text", input: `{"fact_text":"x"}`, mentions: []string{`unknown argument "fact_text"`}},
		{name: "unknown key target", input: `{"target":1}`, mentions: []string{`unknown argument "target"`}},
		{name: "unknown key source uuid", input: `{"source_uuid":1}`, mentions: []string{`unknown argument "source_uuid"`}},
		{name: "unknown key target uuid", input: `{"target_uuid":1}`, mentions: []string{`unknown argument "target_uuid"`}},
		{
			name:     "unknown key alongside the full valid set",
			input:    fmt.Sprintf(`%s,"extra":1}`, strings.TrimSuffix(base, "}")),
			mentions: []string{`unknown argument "extra"`},
		},
		{
			name:     "missing source_node_name",
			input:    `{"edge_name":"KNOWS","fact":"f","target_node_name":"Bob"}`,
			mentions: []string{"source_node_name is required"},
		},
		{
			name:     "missing edge_name",
			input:    `{"source_node_name":"Alice","fact":"f","target_node_name":"Bob"}`,
			mentions: []string{"edge_name is required"},
		},
		{
			name:     "missing fact",
			input:    `{"source_node_name":"Alice","edge_name":"KNOWS","target_node_name":"Bob"}`,
			mentions: []string{"fact is required"},
		},
		{
			name:     "missing target_node_name",
			input:    `{"source_node_name":"Alice","edge_name":"KNOWS","fact":"f"}`,
			mentions: []string{"target_node_name is required"},
		},
		{
			name:     "null source_node_name",
			input:    `{"source_node_name":null,"edge_name":"KNOWS","fact":"f","target_node_name":"Bob"}`,
			mentions: []string{"source_node_name must be a string, not null"},
		},
		{
			name:     "null edge_name",
			input:    `{"source_node_name":"Alice","edge_name":null,"fact":"f","target_node_name":"Bob"}`,
			mentions: []string{"edge_name must be a string, not null"},
		},
		{
			name:     "null fact",
			input:    `{"source_node_name":"Alice","edge_name":"KNOWS","fact":null,"target_node_name":"Bob"}`,
			mentions: []string{"fact must be a string, not null"},
		},
		{
			name:     "null target_node_name",
			input:    `{"source_node_name":"Alice","edge_name":"KNOWS","fact":"f","target_node_name":null}`,
			mentions: []string{"target_node_name must be a string, not null"},
		},
		{
			name:     "null source_node_uuid",
			input:    fmt.Sprintf(`%s,"source_node_uuid":null}`, strings.TrimSuffix(base, "}")),
			mentions: []string{"source_node_uuid must be a string, not null"},
		},
		{
			name:     "null target_node_uuid",
			input:    fmt.Sprintf(`%s,"target_node_uuid":null}`, strings.TrimSuffix(base, "}")),
			mentions: []string{"target_node_uuid must be a string, not null"},
		},
		{
			name:     "blank source_node_name",
			input:    `{"source_node_name":"","edge_name":"KNOWS","fact":"f","target_node_name":"Bob"}`,
			mentions: []string{"source_node_name must not be blank"},
		},
		{
			name:     "whitespace edge_name",
			input:    `{"source_node_name":"Alice","edge_name":"   ","fact":"f","target_node_name":"Bob"}`,
			mentions: []string{"edge_name must not be blank"},
		},
		{
			name:     "blank fact",
			input:    `{"source_node_name":"Alice","edge_name":"KNOWS","fact":"","target_node_name":"Bob"}`,
			mentions: []string{"fact must not be blank"},
		},
		{
			name:     "whitespace target_node_name",
			input:    `{"source_node_name":"Alice","edge_name":"KNOWS","fact":"f","target_node_name":"  "}`,
			mentions: []string{"target_node_name must not be blank"},
		},
		{
			name:     "source_node_name over cap",
			input:    fmt.Sprintf(`{"source_node_name":%q,"edge_name":"KNOWS","fact":"f","target_node_name":"Bob"}`, longName),
			mentions: []string{"source_node_name exceeds the 256-byte limit (got 257 bytes)"},
		},
		{
			name:     "edge_name over cap",
			input:    fmt.Sprintf(`{"source_node_name":"Alice","edge_name":%q,"fact":"f","target_node_name":"Bob"}`, longName),
			mentions: []string{"edge_name exceeds the 256-byte limit (got 257 bytes)"},
		},
		{
			name:     "target_node_name over cap",
			input:    fmt.Sprintf(`{"source_node_name":"Alice","edge_name":"KNOWS","fact":"f","target_node_name":%q}`, longName),
			mentions: []string{"target_node_name exceeds the 256-byte limit (got 257 bytes)"},
		},
		{
			name:     "fact over cap",
			input:    fmt.Sprintf(`{"source_node_name":"Alice","edge_name":"KNOWS","fact":%q,"target_node_name":"Bob"}`, strings.Repeat("f", 32*1024+1)),
			mentions: []string{"fact exceeds the 32768-byte limit"},
		},
		{
			name:     "source_node_uuid as number",
			input:    fmt.Sprintf(`%s,"source_node_uuid":123}`, strings.TrimSuffix(base, "}")),
			mentions: []string{"source_node_uuid must be a string"},
		},
		{
			name:     "source_node_uuid blank",
			input:    fmt.Sprintf(`%s,"source_node_uuid":""}`, strings.TrimSuffix(base, "}")),
			mentions: []string{"source_node_uuid", "is not a UUID"},
		},
		{
			name:     "source_node_uuid non-uuid string",
			input:    fmt.Sprintf(`%s,"source_node_uuid":"not-a-uuid-at-all"}`, strings.TrimSuffix(base, "}")),
			mentions: []string{`source_node_uuid "not-a-uuid-at-all" is not a UUID`, "search_nodes"},
		},
		{
			name:     "target_node_uuid as number",
			input:    fmt.Sprintf(`%s,"target_node_uuid":7}`, strings.TrimSuffix(base, "}")),
			mentions: []string{"target_node_uuid must be a string"},
		},
		{
			name:     "target_node_uuid non-uuid string",
			input:    fmt.Sprintf(`%s,"target_node_uuid":"nope"}`, strings.TrimSuffix(base, "}")),
			mentions: []string{`target_node_uuid "nope" is not a UUID`},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			adder := &fakeTripletAdder{}
			tool := newAddTripletTool(adder, testResultCaps())
			out, err := tool.Call(mainScopeCtx(t, 5), tt.input)
			require.Error(t, err)
			assert.Empty(t, out)
			assert.Contains(t, err.Error(), "add_triplet")
			for _, want := range tt.mentions {
				assert.Contains(t, err.Error(), want)
			}
			assert.Zero(t, adder.callCount(), "no rejection may reach the triplet seam")
		})
	}

	t.Run("rejection echo is bounded", func(t *testing.T) {
		adder := &fakeTripletAdder{}
		tool := newAddTripletTool(adder, testResultCaps())
		input := fmt.Sprintf(`%s,"source_node_uuid":%q}`, strings.TrimSuffix(base, "}"), strings.Repeat("x", 200))
		_, err := tool.Call(mainScopeCtx(t, 5), input)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "is not a UUID")
		assert.NotContains(t, err.Error(), strings.Repeat("x", 65), "the echoed input must be bounded to 64 UTF-8 bytes")
		assert.Zero(t, adder.callCount())
	})
}

// TestAddTripletCanonicalizesAndPassesUUIDs proves UUID spellings
// canonicalize before the seam, absence stays absent, equal supplied UUIDs
// stay equal, and the trusted chat ID plus submitted strings cross intact.
func TestAddTripletCanonicalizesAndPassesUUIDs(t *testing.T) {
	uppercase := strings.ToUpper(canonicalUUID)
	urnForm := fmt.Sprintf("urn:uuid:%s", uppercase)
	bracedForm := fmt.Sprintf("{%s}", uppercase)
	for _, spelling := range []string{uppercase, urnForm, bracedForm} {
		t.Run(spelling, func(t *testing.T) {
			adder := &fakeTripletAdder{result: scriptedTripletResult("e-1", "n-a", "n-b")}
			tool := newAddTripletTool(adder, testResultCaps())
			input := fmt.Sprintf(
				`{"source_node_name":"Alice","edge_name":"KNOWS","fact":"Alice knows Bob.","target_node_name":"Bob","source_node_uuid":%q,"target_node_uuid":%q}`,
				spelling, spelling)
			out, err := tool.Call(mainScopeCtx(t, 7), input)
			require.NoError(t, err)
			assert.NotEmpty(t, out)
			req, chatID := adder.lastRequest(t)
			assert.Equal(t, int64(7), chatID)
			assert.Equal(t, canonicalUUID, req.SourceNodeUUID, "the seam must receive the canonical spelling")
			assert.Equal(t, canonicalUUID, req.TargetNodeUUID, "equal supplied UUIDs stay equal: a self-loop is valid input")
			assert.Equal(t, memory.TripletRequest{
				SourceNodeName: "Alice",
				EdgeName:       "KNOWS",
				Fact:           "Alice knows Bob.",
				TargetNodeName: "Bob",
				SourceNodeUUID: canonicalUUID,
				TargetNodeUUID: canonicalUUID,
			}, req)
		})
	}

	t.Run("one endpoint uuid supplied leaves the other absent", func(t *testing.T) {
		adder := &fakeTripletAdder{result: scriptedTripletResult("e-1", "n-a", "n-b")}
		tool := newAddTripletTool(adder, testResultCaps())
		input := fmt.Sprintf(`%s,"target_node_uuid":%q}`, strings.TrimSuffix(validTripletInput(), "}"), canonicalUUID)
		_, err := tool.Call(mainScopeCtx(t, 7), input)
		require.NoError(t, err)
		req, _ := adder.lastRequest(t)
		assert.Empty(t, req.SourceNodeUUID, "an absent endpoint uuid stays empty at the seam")
		assert.Equal(t, canonicalUUID, req.TargetNodeUUID)
	})
}

// TestAddTripletGuardRejectsNonMainScope pins the guard-before-seam order:
// every non-main or identity-less context is rejected without touching the
// triplet seam.
func TestAddTripletGuardRejectsNonMainScope(t *testing.T) {
	adder := &fakeTripletAdder{}
	tool := newAddTripletTool(adder, testResultCaps())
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
			_, err := tool.Call(tc.ctx, validTripletInput())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "add_triplet rejected")
			assert.Zero(t, adder.callCount(), "no rejection may reach the triplet seam")
		})
	}
}

// TestAddTripletSuccessEnvelope pins the exact decoded completion document:
// key order follows the envelope declaration, principals come from the
// retained edge, nodes are deduplicated and sorted, the resolved fact
// leads the edge list, and a duplicate or unsorted input cannot leak
// through.
func TestAddTripletSuccessEnvelope(t *testing.T) {
	res := graphmemory.ScopedTripletResult{
		Outcome:        graphmemory.OutcomeCompleted,
		EdgeUUID:       "e-1",
		SourceNodeUUID: "n-a",
		TargetNodeUUID: "n-b",
		NodesSaved:     2,
		EdgesSaved:     3,
		Nodes: []models.EntityNode{
			{UUID: "n-b", Name: "Bob", Labels: []string{"Entity"}},
			{UUID: "n-a", Name: "Alicia", Summary: "stored summary", Labels: []string{"Entity"}},
			{UUID: "n-a", Name: "duplicate dropped", Labels: []string{"Entity"}},
		},
		Edges: []models.EntityEdge{
			{
				UUID: "e-1", Name: "KNOWS", Fact: "Alicia knows Bob.",
				SourceNodeUUID: "n-a", TargetNodeUUID: "n-b",
				Episodes: []string{"11111111-1111-1111-1111-111111111111"},
				ValidAt:  ptrTime(time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)),
			},
			{
				UUID: "e-c", Name: "WORKED_WITH", Fact: "Alicia worked with Bob.",
				SourceNodeUUID: "n-a", TargetNodeUUID: "n-b",
				InvalidAt: ptrTime(time.Date(2026, 2, 3, 4, 5, 6, 0, time.UTC)),
			},
			{UUID: "e-b", Fact: "Bob met Carol.", SourceNodeUUID: "n-b", TargetNodeUUID: "n-c"},
			{UUID: "e-c", Fact: "duplicate dropped"},
		},
	}
	adder := &fakeTripletAdder{result: res}
	tool := newAddTripletTool(adder, testResultCaps())

	out, err := tool.Call(mainScopeCtx(t, 5), validTripletInput())
	require.NoError(t, err)

	expected := `{"outcome":"completed","source_node_uuid":"n-a","target_node_uuid":"n-b","edge_uuid":"e-1","affected":{"nodes_saved":2,"edges_saved":3},"nodes":[{"uuid":"n-a","name":"Alicia","type":"Entity","summary":"stored summary"},{"uuid":"n-b","name":"Bob","type":"Entity","summary":""}],"edges":[{"uuid":"e-1","name":"KNOWS","text":"Alicia knows Bob.","source":{"uuid":"n-a","name":"Alicia"},"target":{"uuid":"n-b","name":"Bob"},"episodes":["11111111-1111-1111-1111-111111111111"],"valid_at":"2026-01-02T03:04:05Z"},{"uuid":"e-b","text":"Bob met Carol.","source":{"uuid":"n-b","name":"Bob"},"target":{"uuid":"n-c","name_missing":true}},{"uuid":"e-c","name":"WORKED_WITH","text":"Alicia worked with Bob.","source":{"uuid":"n-a","name":"Alicia"},"target":{"uuid":"n-b","name":"Bob"},"invalid_at":"2026-02-03T04:05:06Z"}],"warnings":[],"truncated":false}`
	assert.Equal(t, expected, out, "the envelope must encode in declaration key order with sorted deduplicated records")
}

// TestAddTripletReverseOrientationReportsRetainedEdge proves a
// reverse-orientation dedup is reported through the retained edge's own
// endpoints: the principals and the first fact descriptor describe the
// stored orientation, never the submitted one.
func TestAddTripletReverseOrientationReportsRetainedEdge(t *testing.T) {
	submittedSource := "00000000-0000-0000-0000-0000000000aa"
	submittedTarget := "00000000-0000-0000-0000-0000000000bb"
	res := scriptedTripletResult("e-ret", submittedTarget, submittedSource)
	adder := &fakeTripletAdder{result: res}
	tool := newAddTripletTool(adder, testResultCaps())
	input := fmt.Sprintf(
		`{"source_node_name":"Alice","edge_name":"KNOWS","fact":"Alice knows Bob.","target_node_name":"Bob","source_node_uuid":%q,"target_node_uuid":%q}`,
		submittedSource, submittedTarget)

	out, err := tool.Call(mainScopeCtx(t, 5), input)
	require.NoError(t, err)

	var env envelope.TripletEnvelope
	require.NoError(t, json.Unmarshal([]byte(out), &env))
	assert.Equal(t, submittedTarget, env.SourceNodeUUID, "the principal source is the retained edge's stored source")
	assert.Equal(t, submittedSource, env.TargetNodeUUID, "the principal target is the retained edge's stored target")
	require.NotEmpty(t, env.Edges)
	assert.Equal(t, "e-ret", env.EdgeUUID)
	assert.Equal(t, "e-ret", env.Edges[0].UUID)
	assert.Equal(t, submittedTarget, env.Edges[0].Source.UUID)
	assert.Equal(t, submittedSource, env.Edges[0].Target.UUID)
}

// TestAddTripletStoredNameWins proves the descriptor shows the stored
// entity name, never the submitted spelling.
func TestAddTripletStoredNameWins(t *testing.T) {
	adder := &fakeTripletAdder{result: scriptedTripletResult("e-1", "n-a", "n-b")}
	tool := newAddTripletTool(adder, testResultCaps())
	input := fmt.Sprintf(`%s,"source_node_uuid":%q}`, strings.TrimSuffix(validTripletInput(), "}"), canonicalUUID)

	out, err := tool.Call(mainScopeCtx(t, 5), input)
	require.NoError(t, err)

	assert.Contains(t, out, `"name":"Alicia"`)
	assert.NotContains(t, out, "Alice", "a supplied name may never leak into the reported descriptors")
	req, _ := adder.lastRequest(t)
	assert.Equal(t, "Alice", req.SourceNodeName, "the submitted spelling crosses to the service, which retains the stored name")
}

// clippedTripletResult builds a wide confirmed result: twelve unique nodes
// and a retained fact plus twenty-four other changed edges. Node records
// are deliberately larger than the byte-budget test's slack so a tight
// budget provably clips every optional record, not all but one.
func clippedTripletResult() graphmemory.ScopedTripletResult {
	nodes := make([]models.EntityNode, 0, 12)
	for i := 1; i <= 12; i++ {
		nodes = append(nodes, models.EntityNode{
			UUID: fmt.Sprintf("n-%02d", i), Name: fmt.Sprintf("Node %02d", i),
			Summary: strings.Repeat("s", 80), Labels: []string{"Entity"},
		})
	}
	edges := make([]models.EntityEdge, 0, 25)
	edges = append(edges, models.EntityEdge{
		UUID: "r-1", Name: "KNOWS", Fact: "Node 01 relates to Node 12.",
		SourceNodeUUID: "n-01", TargetNodeUUID: "n-12",
	})
	for i := 1; i <= 24; i++ {
		edges = append(edges, models.EntityEdge{
			UUID: fmt.Sprintf("o-%02d", i), Fact: fmt.Sprintf("changed fact %02d", i),
			SourceNodeUUID: "n-01", TargetNodeUUID: "n-02",
		})
	}
	return graphmemory.ScopedTripletResult{
		Outcome:        graphmemory.OutcomeCompleted,
		EdgeUUID:       "r-1",
		SourceNodeUUID: "n-01",
		TargetNodeUUID: "n-12",
		NodesSaved:     12,
		EdgesSaved:     25,
		Nodes:          nodes,
		Edges:          edges,
	}
}

// TestAddTripletClipping proves the caps drop trailing whole records by
// UUID order without touching counts, the byte budget clips every optional
// array down to the mandatory core while the call still succeeds, and a
// budget below the mandatory core surfaces the codec error instead of a
// fabricated success.
func TestAddTripletClipping(t *testing.T) {
	t.Run("caps drop trailing records by uuid order", func(t *testing.T) {
		adder := &fakeTripletAdder{result: clippedTripletResult()}
		tool := newAddTripletTool(adder, ResultCaps{NodeCap: 10, FactsCap: 20, ResultBudgetBytes: 16 * 1024})
		out, err := tool.Call(mainScopeCtx(t, 5), validTripletInput())
		require.NoError(t, err)

		var env envelope.TripletEnvelope
		require.NoError(t, json.Unmarshal([]byte(out), &env))
		assert.True(t, env.Truncated)
		assert.Equal(t, 12, env.Affected.NodesSaved, "counts report persisted updates, not the cap")
		assert.Equal(t, 25, env.Affected.EdgesSaved)
		require.Len(t, env.Nodes, 10)
		assert.Equal(t, "n-01", env.Nodes[0].UUID)
		assert.Equal(t, "n-10", env.Nodes[9].UUID)
		require.Len(t, env.Edges, 20)
		assert.Equal(t, "r-1", env.Edges[0].UUID, "the retained fact always leads")
		assert.Equal(t, "o-01", env.Edges[1].UUID)
		assert.Equal(t, "o-19", env.Edges[19].UUID)
		assert.True(t, env.Edges[0].Target.NameMissing, "an endpoint whose node record the cap dropped reports name_missing")
		assert.Equal(t, "n-12", env.Edges[0].Target.UUID)
	})

	t.Run("budget clips to the mandatory core and still succeeds", func(t *testing.T) {
		core := envelope.TripletEnvelope{
			Outcome:        string(graphmemory.OutcomeCompleted),
			SourceNodeUUID: "n-01",
			TargetNodeUUID: "n-12",
			EdgeUUID:       "r-1",
			Affected:       envelope.TripletAffected{NodesSaved: 12, EdgesSaved: 25},
			Nodes:          []envelope.NodeResult{},
			Edges:          []envelope.FactResult{},
			Warnings:       []envelope.Warning{},
			Truncated:      true,
		}
		coreJSON, err := json.Marshal(&core)
		require.NoError(t, err)

		adder := &fakeTripletAdder{result: clippedTripletResult()}
		tool := newAddTripletTool(adder, ResultCaps{NodeCap: 50, FactsCap: 50, ResultBudgetBytes: len(coreJSON) + 64})
		out, err := tool.Call(mainScopeCtx(t, 5), validTripletInput())
		require.NoError(t, err, "a confirmed write is never reported failed for size")

		assert.LessOrEqual(t, len(out), len(coreJSON)+64)
		assert.JSONEq(t, string(coreJSON), out)
		assert.Contains(t, out, `"nodes":[]`)
		assert.Contains(t, out, `"edges":[]`)
		assert.Contains(t, out, `"warnings":[]`)
		assert.Contains(t, out, `"truncated":true`)
		assert.Contains(t, out, `"edge_uuid":"r-1"`)
	})

	t.Run("budget below the mandatory core surfaces the codec error", func(t *testing.T) {
		core := envelope.TripletEnvelope{
			Outcome:        string(graphmemory.OutcomeCompleted),
			SourceNodeUUID: "n-01",
			TargetNodeUUID: "n-12",
			EdgeUUID:       "r-1",
			Affected:       envelope.TripletAffected{NodesSaved: 12, EdgesSaved: 25},
			Nodes:          []envelope.NodeResult{},
			Edges:          []envelope.FactResult{},
			Warnings:       []envelope.Warning{},
			Truncated:      true,
		}
		coreJSON, err := json.Marshal(&core)
		require.NoError(t, err)

		adder := &fakeTripletAdder{result: clippedTripletResult()}
		tool := newAddTripletTool(adder, ResultCaps{NodeCap: 50, FactsCap: 50, ResultBudgetBytes: len(coreJSON) - 1})
		out, err := tool.Call(mainScopeCtx(t, 5), validTripletInput())
		require.Error(t, err)
		assert.Empty(t, out)
		assert.Contains(t, err.Error(), "add_triplet cannot encode its result envelope")
		assert.Contains(t, err.Error(), "cannot hold even the minimal mandatory result envelope")
		assert.Contains(t, err.Error(), "raise graph_memory.search.result_budget_bytes")
	})
}

// TestAddTripletErrorMapping pins the three error surfaces: the
// unknown-outcome sentinel becomes a no-counts inspect-first error, the
// service's identical preflight refusal texts cross verbatim, and every
// other error is a predispatch refusal naming the operation. Engine
// contract violations never fabricate an envelope.
func TestAddTripletErrorMapping(t *testing.T) {
	t.Run("unknown outcome carries no counts and no safe-retry claim", func(t *testing.T) {
		cause := "graphmemory: scripted transport failure after the entity save batch"
		adder := &fakeTripletAdder{err: fmt.Errorf("%w: %s", memory.ErrAddTripletUnknownOutcome, cause)}
		tool := newAddTripletTool(adder, testResultCaps())

		out, err := tool.Call(mainScopeCtx(t, 5), validTripletInput())
		require.Error(t, err)
		assert.Empty(t, out)
		msg := err.Error()
		assert.Contains(t, msg, "unknown outcome")
		assert.Contains(t, msg, "may be fully or partially stored")
		assert.Contains(t, msg, "search_memory_facts", "the error must tell the model to inspect before retrying")
		assert.Contains(t, msg, cause)
		assert.NotContains(t, msg, "nodes_saved")
		assert.NotContains(t, msg, "edges_saved")
		assert.NotContains(t, msg, "safe to retry")
		assert.NotContains(t, msg, "idempotent", "a triplet retry is not idempotent and the wording must never imply it")
	})

	t.Run("missing and cross-chat preflight refusals cross verbatim", func(t *testing.T) {
		missing := errors.New(
			"add_triplet was refused before any graph write: node UUID 00000000-0000-0000-0000-000000000001 does not identify an entity in this chat's graph memory; use a UUID returned by search_nodes in this chat, or omit the endpoint UUID to create or resolve the entity by name")
		crossChat := missing // the service preflight emits one text for both causes
		outputs := make([]string, 0, 2)
		for _, seamErr := range []error{missing, crossChat} {
			adder := &fakeTripletAdder{err: seamErr}
			_, err := newAddTripletTool(adder, testResultCaps()).Call(mainScopeCtx(t, 42), validTripletInput())
			require.Error(t, err)
			assert.Contains(t, err.Error(), "refused before any graph write")
			assert.Contains(t, err.Error(), seamErr.Error(), "this layer must not reword the service refusal")
			assert.NotContains(t, err.Error(), "nodes_saved", "no counts on refusal")
			outputs = append(outputs, err.Error())
		}
		assert.Equal(t, outputs[0], outputs[1], "the identical-failure contract is inherited, not reworded")
	})

	t.Run("plain engine error is a predispatch refusal naming the operation", func(t *testing.T) {
		adder := &fakeTripletAdder{err: errors.New("falkordb: connection reset by peer")}
		out, err := newAddTripletTool(adder, testResultCaps()).Call(mainScopeCtx(t, 42), validTripletInput())
		require.Error(t, err)
		assert.Empty(t, out)
		assert.Contains(t, err.Error(), "add_triplet was refused before any graph write was attempted")
		assert.Contains(t, err.Error(), "connection reset by peer")
	})

	t.Run("predispatch wrap preserves the cause chain", func(t *testing.T) {
		adder := &fakeTripletAdder{err: fmt.Errorf(
			"mutation gate: gave up waiting for chat 42 to become free: %w", context.DeadlineExceeded)}
		_, err := newAddTripletTool(adder, testResultCaps()).Call(mainScopeCtx(t, 42), validTripletInput())
		require.Error(t, err)
		assert.ErrorIs(t, err, context.DeadlineExceeded)
	})

	t.Run("nil-error non-completed outcome is an engine contract violation", func(t *testing.T) {
		res := scriptedTripletResult("e-1", "n-a", "n-b")
		res.Outcome = graphmemory.OutcomePartialOrUnknown
		adder := &fakeTripletAdder{result: res}
		out, err := newAddTripletTool(adder, testResultCaps()).Call(mainScopeCtx(t, 5), validTripletInput())
		require.Error(t, err)
		assert.Empty(t, out)
		assert.Contains(t, err.Error(), "add_triplet cannot report a result")
		assert.Contains(t, err.Error(), "partial-or-unknown")
		assert.Contains(t, err.Error(), "search_memory_facts")
	})

	t.Run("confirmed completion without a retained edge is an engine contract violation", func(t *testing.T) {
		res := scriptedTripletResult("e-1", "n-a", "n-b")
		res.Edges = nil
		adder := &fakeTripletAdder{result: res}
		out, err := newAddTripletTool(adder, testResultCaps()).Call(mainScopeCtx(t, 5), validTripletInput())
		require.Error(t, err)
		assert.Empty(t, out)
		assert.Contains(t, err.Error(), "add_triplet cannot report a result")
		assert.Contains(t, err.Error(), "no retained edge")
	})
}

// TestAddTripletDepsValidation proves construction fails loudly on a nil
// triplet seam or a non-positive output cap, registering nothing.
func TestAddTripletDepsValidation(t *testing.T) {
	tests := []struct {
		name   string
		mutate func(*Deps)
		wantIn string
	}{
		{name: "nil triplet adder", mutate: func(d *Deps) { d.TripletAdder = nil }, wantIn: "TripletAdder is nil"},
		{name: "zero node cap", mutate: func(d *Deps) { d.ResultCaps.NodeCap = 0 }, wantIn: "ResultCaps.NodeCap must be positive"},
		{name: "zero facts cap", mutate: func(d *Deps) { d.ResultCaps.FactsCap = 0 }, wantIn: "ResultCaps.FactsCap must be positive"},
		{name: "zero result budget", mutate: func(d *Deps) { d.ResultCaps.ResultBudgetBytes = 0 }, wantIn: "ResultCaps.ResultBudgetBytes must be positive"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			deps := testDeps(t)
			tt.mutate(&deps)
			var registered []string
			err := RegisterTools(func(tool Tool) error {
				registered = append(registered, tool.Name())
				return nil
			}, deps)
			require.Error(t, err)
			assert.Contains(t, err.Error(), tt.wantIn)
			assert.Empty(t, registered, "a rejected construction must register nothing")
		})
	}
}

// TestAddTripletNodeTypeDescriptor pins the shared node type descriptor on
// the triplet site: label-less stored entities type as Entity, custom
// labels join in input order. Records sort ascending by UUID, so the
// fixture UUIDs fix the asserted order.
func TestAddTripletNodeTypeDescriptor(t *testing.T) {
	res := scriptedTripletResult("e-1", "n-a", "n-b")
	res.Nodes = []models.EntityNode{
		{UUID: "n-a", Name: "Alicia"},
		{UUID: "n-b", Name: "Bob", Labels: []string{}},
		{UUID: "n-c", Name: "Cleo", Labels: []string{"Person", "Engineer"}},
	}
	adder := &fakeTripletAdder{result: res}
	tool := newAddTripletTool(adder, testResultCaps())

	out, err := tool.Call(mainScopeCtx(t, 5), validTripletInput())
	require.NoError(t, err)

	var env envelope.TripletEnvelope
	require.NoError(t, json.Unmarshal([]byte(out), &env))
	require.Len(t, env.Nodes, 3)
	wantUUIDs := []string{"n-a", "n-b", "n-c"}
	for i, uuid := range wantUUIDs {
		require.Equal(t, uuid, env.Nodes[i].UUID, "node %d must sort as %s", i, uuid)
	}
	assert.Equal(t, "Entity", env.Nodes[0].Type, "nil labels fall back to the entity type")
	assert.Equal(t, "Entity", env.Nodes[1].Type, "an empty label slice falls back to the entity type")
	assert.Equal(t, "Person,Engineer", env.Nodes[2].Type, "custom labels join in input order")
}
