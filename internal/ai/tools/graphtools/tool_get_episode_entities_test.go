package graphtools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/metrics"
)

// fakeEpisodeEntityReader scripts the read seam and records the chat ID and
// UUID batch it was issued, cloned defensively so later mutation cannot
// rewrite what crossed.
type fakeEpisodeEntityReader struct {
	chatID int64
	uuids  []string
	calls  int
	result graphmemory.EpisodeContents
	err    error
}

func (f *fakeEpisodeEntityReader) GetEpisodeEntities(_ context.Context, chatID int64, episodeUUIDs []string) (graphmemory.EpisodeContents, error) {
	f.calls++
	f.chatID, f.uuids = chatID, slices.Clone(episodeUUIDs)
	return f.result, f.err
}

func newGetEpisodeEntitiesTool(reader EpisodeEntityReader, caps ResultCaps) *GetEpisodeEntitiesTool {
	return NewGetEpisodeEntitiesTool(reader, testLimits(), caps)
}

// validEpisodeEntitiesInput is the minimal well-formed batch input.
func validEpisodeEntitiesInput() string {
	return episodeUUIDArray(canonicalUUID)
}

// episodeUUIDArray renders one raw batch input over the given spellings.
func episodeUUIDArray(spellings ...string) string {
	quoted := make([]string, 0, len(spellings))
	for _, spelling := range spellings {
		quoted = append(quoted, fmt.Sprintf("%q", spelling))
	}
	return fmt.Sprintf(`{"episode_uuids":[%s]}`, strings.Join(quoted, ","))
}

// paddedEpisodeUUIDs returns count distinct canonical UUIDs in ascending
// order; the zero-padded tail keeps lexicographic and numeric order equal.
func paddedEpisodeUUIDs(count int) []string {
	uuids := make([]string, 0, count)
	for i := 1; i <= count; i++ {
		uuids = append(uuids, fmt.Sprintf("00000000-0000-0000-0000-%012d", i))
	}
	return uuids
}

// repeatedSpelling returns count copies of one spelling.
func repeatedSpelling(spelling string, count int) []string {
	spellings := make([]string, count)
	for i := range spellings {
		spellings[i] = spelling
	}
	return spellings
}

// episodeEntitiesContents builds a result with nodeCount nodes and edgeCount
// edges in DESCENDING UUID order, so every consumer-side sort provably
// reorders. Summaries are wide enough that one record always overflows a
// tight byte budget's slack.
func episodeEntitiesContents(nodeCount, edgeCount int) graphmemory.EpisodeContents {
	nodes := make([]models.EntityNode, 0, nodeCount)
	for i := nodeCount; i >= 1; i-- {
		nodes = append(nodes, models.EntityNode{
			UUID: fmt.Sprintf("n-%02d", i), Name: fmt.Sprintf("Node %02d", i),
			Summary: strings.Repeat("s", 80), Labels: []string{"Entity"},
		})
	}
	edges := make([]models.EntityEdge, 0, edgeCount)
	for i := edgeCount; i >= 1; i-- {
		edges = append(edges, models.EntityEdge{
			UUID: fmt.Sprintf("e-%02d", i), Fact: fmt.Sprintf("fact %02d", i),
			SourceNodeUUID: "n-01", TargetNodeUUID: "n-02",
		})
	}
	return graphmemory.EpisodeContents{Nodes: nodes, Edges: edges}
}

// TestGetEpisodeEntitiesSchemaPinned pins the description and schema
// byte-exactly against the pinned tool-surface definition, including the
// batch bound inside the schema and the property's exact key set.
func TestGetEpisodeEntitiesSchemaPinned(t *testing.T) {
	specDescription := `Return entities mentioned by, and facts associated with, episode UUIDs in this chat's graph memory. Shared records can appear; association does not mean an episode created them exclusively. Missing episodes are omitted. Results are bounded and may be truncated.`
	wantParams := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"episode_uuids": map[string]any{
				"type":     "array",
				"minItems": 1,
				"maxItems": 50,
				"items":    map[string]any{"type": "string", "format": "uuid"},
			},
		},
		"required":             []string{"episode_uuids"},
		"additionalProperties": false,
	}

	tool := NewGetEpisodeEntitiesTool(&fakeEpisodeEntityReader{}, testLimits(), testResultCaps())
	assert.Equal(t, ToolNameGetEpisodeEntities, tool.Name())
	assert.Equal(t, specDescription, tool.Description())

	got := tool.GetOpenAISchema()
	require.NotNil(t, got.Function)
	assert.Equal(t, "function", got.Type)
	assert.Equal(t, ToolNameGetEpisodeEntities, got.Function.Name)
	assert.Equal(t, specDescription, got.Function.Description)
	assert.Equal(t, wantParams, got.Function.Parameters)

	paramsJSON, err := json.Marshal(got.Function.Parameters)
	require.NoError(t, err)
	assert.JSONEq(t, `{"type":"object","properties":{"episode_uuids":{"type":"array","minItems":1,"maxItems":50,"items":{"type":"string","format":"uuid"}}},"required":["episode_uuids"],"additionalProperties":false}`, string(paramsJSON))
}

// TestParseEpisodeEntitiesArgs drives every malformed batch shape and the
// canonicalize/dedupe/sort pipeline, asserting the exact canonical output
// or the rejection fragment for each.
func TestParseEpisodeEntitiesArgs(t *testing.T) {
	u1 := "11111111-1111-1111-1111-111111111111"
	u2 := "22222222-2222-2222-2222-222222222222"
	oversized := fmt.Sprintf(`{"episode_uuids":[%q,"%s"]}`, canonicalUUID, strings.Repeat("u", 64*1024))
	tests := []struct {
		name      string
		input     string
		wantOK    bool
		wantUUIDs []string
		reasonIn  string
	}{
		{
			name:      "valid single canonical uuid",
			input:     validEpisodeEntitiesInput(),
			wantOK:    true,
			wantUUIDs: []string{canonicalUUID},
		},
		{
			name:      "unsorted mixed-case duplicate collapses and sorts ascending",
			input:     episodeUUIDArray(strings.ToUpper(u2), u1, u2),
			wantOK:    true,
			wantUUIDs: []string{u1, u2},
		},
		{
			name:      "urn form canonicalizes",
			input:     episodeUUIDArray(fmt.Sprintf("urn:uuid:%s", strings.ToUpper(canonicalUUID))),
			wantOK:    true,
			wantUUIDs: []string{canonicalUUID},
		},
		{
			name:      "braced form canonicalizes",
			input:     episodeUUIDArray(fmt.Sprintf("{%s}", canonicalUUID)),
			wantOK:    true,
			wantUUIDs: []string{canonicalUUID},
		},
		{
			name:      "fifty distinct raw elements accepted",
			input:     episodeUUIDArray(paddedEpisodeUUIDs(50)...),
			wantOK:    true,
			wantUUIDs: paddedEpisodeUUIDs(50),
		},
		{
			name:      "fifty raw duplicates collapse to one",
			input:     episodeUUIDArray(repeatedSpelling(canonicalUUID, 50)...),
			wantOK:    true,
			wantUUIDs: []string{canonicalUUID},
		},
		{
			name:      "fifty-one raw elements rejected",
			input:     episodeUUIDArray(paddedEpisodeUUIDs(51)...),
			reasonIn:  "above the fixed limit of 50",
			wantUUIDs: nil,
		},
		{
			name:      "empty array rejected",
			input:     `{"episode_uuids":[]}`,
			reasonIn:  "must contain at least one episode UUID",
			wantUUIDs: nil,
		},
		{
			name:      "missing episode_uuids rejected",
			input:     `{}`,
			reasonIn:  "episode_uuids is required",
			wantUUIDs: nil,
		},
		{
			name:      "top-level json null lands on the required-field rejection",
			input:     `null`,
			reasonIn:  "episode_uuids is required",
			wantUUIDs: nil,
		},
		{
			name:      "null array rejected",
			input:     `{"episode_uuids":null}`,
			reasonIn:  "must be an array of UUID strings, not null",
			wantUUIDs: nil,
		},
		{
			name:      "non-array value rejected",
			input:     fmt.Sprintf(`{"episode_uuids":%q}`, canonicalUUID),
			reasonIn:  "must be an array of UUID strings; pass 1 to 50",
			wantUUIDs: nil,
		},
		{
			name:      "null element rejected with its index",
			input:     `{"episode_uuids":["11111111-1111-1111-1111-111111111111",null]}`,
			reasonIn:  "episode_uuids[1] must be a UUID string, not null",
			wantUUIDs: nil,
		},
		{
			name:      "number element rejected with its index",
			input:     `{"episode_uuids":[5]}`,
			reasonIn:  "episode_uuids[0] must be a UUID string",
			wantUUIDs: nil,
		},
		{
			name:      "blank element rejected",
			input:     `{"episode_uuids":[""]}`,
			reasonIn:  `episode_uuids[0] "" is not a UUID`,
			wantUUIDs: nil,
		},
		{
			name:      "whitespace element rejected",
			input:     `{"episode_uuids":["   "]}`,
			reasonIn:  `episode_uuids[0] "   " is not a UUID`,
			wantUUIDs: nil,
		},
		{
			name:      "malformed uuid rejected with its index",
			input:     episodeUUIDArray(u1, u2, "not-a-uuid"),
			reasonIn:  `episode_uuids[2] "not-a-uuid" is not a UUID`,
			wantUUIDs: nil,
		},
		{
			name:      "unknown key rejected",
			input:     fmt.Sprintf(`{"episode_uuids":[%q],"limit":1}`, canonicalUUID),
			reasonIn:  `unknown argument "limit"`,
			wantUUIDs: nil,
		},
		{
			name:      "oversized raw input rejected",
			input:     oversized,
			reasonIn:  "raw JSON limit",
			wantUUIDs: nil,
		},
		{
			name:      "trailing json rejected",
			input:     fmt.Sprintf(`%s {}`, validEpisodeEntitiesInput()),
			reasonIn:  "exactly one valid JSON object",
			wantUUIDs: nil,
		},
		{
			name:      "array json rejected",
			input:     `[]`,
			reasonIn:  "exactly one valid JSON object",
			wantUUIDs: nil,
		},
		{
			name:      "scalar json rejected",
			input:     `5`,
			reasonIn:  "exactly one valid JSON object",
			wantUUIDs: nil,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			args, reason := parseEpisodeEntitiesArgs(tt.input, testLimits())
			if tt.wantOK {
				assert.Empty(t, reason)
				assert.Equal(t, tt.wantUUIDs, args.episodeUUIDs)
				return
			}
			assert.NotEmpty(t, reason)
			assert.Nil(t, args.episodeUUIDs)
			assert.Contains(t, reason, tt.reasonIn)
		})
	}
}

// TestGetEpisodeEntitiesToolCall pins the handler flow: guard first,
// validation second, exactly one seam call with the trusted chat ID and the
// canonical batch, sanitized seam errors, and a decodable envelope on
// success.
func TestGetEpisodeEntitiesToolCall(t *testing.T) {
	u1 := "11111111-1111-1111-1111-111111111111"
	u2 := "22222222-2222-2222-2222-222222222222"

	t.Run("derives the trusted chat id for positive and negative chats", func(t *testing.T) {
		for _, chatID := range []int64{123456789, -1001234567890} {
			reader := &fakeEpisodeEntityReader{}
			tool := newGetEpisodeEntitiesTool(reader, testResultCaps())

			out, err := tool.Call(mainScopeCtx(t, chatID), validEpisodeEntitiesInput())
			require.NoError(t, err)
			assert.NotEmpty(t, out)
			assert.Equal(t, 1, reader.calls)
			assert.Equal(t, chatID, reader.chatID, "the chat ID, never a group string, crosses the seam")
			assert.Equal(t, []string{canonicalUUID}, reader.uuids)
		}
	})

	t.Run("canonical deduped sorted uuids cross the seam", func(t *testing.T) {
		reader := &fakeEpisodeEntityReader{}
		tool := newGetEpisodeEntitiesTool(reader, testResultCaps())

		_, err := tool.Call(mainScopeCtx(t, 7), episodeUUIDArray(strings.ToUpper(u2), u1, u2))
		require.NoError(t, err)
		assert.Equal(t, []string{u1, u2}, reader.uuids, "the seam sees one canonical ascending shape")
	})

	t.Run("guard rejections leave the seam untouched", func(t *testing.T) {
		reader := &fakeEpisodeEntityReader{}
		tool := newGetEpisodeEntitiesTool(reader, testResultCaps())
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
				_, err := tool.Call(tc.ctx, validEpisodeEntitiesInput())
				require.Error(t, err)
				assert.Contains(t, err.Error(), "get_episode_entities rejected")
				assert.Zero(t, reader.calls, "no rejection may reach the read seam")
			})
		}
	})

	t.Run("invalid arguments leave the seam untouched", func(t *testing.T) {
		for _, input := range []string{
			`{"episode_uuids":[]}`,
			`{"episode_uuids":["nope"]}`,
			episodeUUIDArray(paddedEpisodeUUIDs(51)...),
			`{"other":1}`,
		} {
			reader := &fakeEpisodeEntityReader{}
			tool := newGetEpisodeEntitiesTool(reader, testResultCaps())

			_, err := tool.Call(mainScopeCtx(t, 5), input)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "get_episode_entities failed argument validation")
			assert.Zero(t, reader.calls, "no rejection may reach the read seam")
		}
	})

	t.Run("seam error surfaces sanitized with retry guidance", func(t *testing.T) {
		reader := &fakeEpisodeEntityReader{err: errors.New("falkordb: connection reset by peer")}
		tool := newGetEpisodeEntitiesTool(reader, testResultCaps())

		out, err := tool.Call(mainScopeCtx(t, 42), validEpisodeEntitiesInput())
		require.Error(t, err)
		assert.Empty(t, out)
		assert.Contains(t, err.Error(), "get_episode_entities failed")
		assert.Contains(t, err.Error(), "connection reset by peer")
		assert.Contains(t, err.Error(), "If the message names a transient condition, retry shortly; otherwise report it to the user")
		assert.Equal(t, 1, reader.calls)
	})

	t.Run("success returns a decodable envelope", func(t *testing.T) {
		reader := &fakeEpisodeEntityReader{result: episodeEntitiesContents(1, 1)}
		tool := newGetEpisodeEntitiesTool(reader, testResultCaps())

		out, err := tool.Call(mainScopeCtx(t, 5), validEpisodeEntitiesInput())
		require.NoError(t, err)
		var env envelope.EpisodeEntitiesEnvelope
		require.NoError(t, json.Unmarshal([]byte(out), &env))
		assert.Equal(t, 1, env.RequestedEpisodes)
	})
}

// TestGetEpisodeEntitiesEnvelope pins the population contract over scripted
// engine results: honest input count, ascending sorts, caps, endpoint
// hydration over the full node set, verbatim support arrays, historical
// edges, empty-array encoding, and byte-budget clipping.
func TestGetEpisodeEntitiesEnvelope(t *testing.T) {
	u1 := "11111111-1111-1111-1111-111111111111"
	synthetic := "99999999-9999-9999-9999-999999999999"

	t.Run("requested episodes counts inputs not matches", func(t *testing.T) {
		reader := &fakeEpisodeEntityReader{result: episodeEntitiesContents(1, 1)}
		tool := newGetEpisodeEntitiesTool(reader, testResultCaps())

		out, err := tool.Call(mainScopeCtx(t, 5), episodeUUIDArray(u1, canonicalUUID, "33333333-3333-3333-3333-333333333333"))
		require.NoError(t, err)
		var env envelope.EpisodeEntitiesEnvelope
		require.NoError(t, json.Unmarshal([]byte(out), &env))
		assert.Equal(t, 3, env.RequestedEpisodes, "two unmatched inputs never reduce the requested count")
	})

	t.Run("sorts ascending then caps at ten nodes and twenty edges", func(t *testing.T) {
		reader := &fakeEpisodeEntityReader{result: episodeEntitiesContents(12, 21)}
		tool := newGetEpisodeEntitiesTool(reader, testResultCaps())

		out, err := tool.Call(mainScopeCtx(t, 5), validEpisodeEntitiesInput())
		require.NoError(t, err)
		var env envelope.EpisodeEntitiesEnvelope
		require.NoError(t, json.Unmarshal([]byte(out), &env))
		assert.True(t, env.Truncated)
		require.Len(t, env.Nodes, 10)
		assert.Equal(t, "n-01", env.Nodes[0].UUID)
		assert.Equal(t, "n-10", env.Nodes[9].UUID)
		require.Len(t, env.Edges, 20)
		assert.Equal(t, "e-01", env.Edges[0].UUID)
		assert.Equal(t, "e-20", env.Edges[19].UUID)
	})

	t.Run("exactly at cap sets no truncation", func(t *testing.T) {
		reader := &fakeEpisodeEntityReader{result: episodeEntitiesContents(10, 20)}
		tool := newGetEpisodeEntitiesTool(reader, testResultCaps())

		out, err := tool.Call(mainScopeCtx(t, 5), validEpisodeEntitiesInput())
		require.NoError(t, err)
		var env envelope.EpisodeEntitiesEnvelope
		require.NoError(t, json.Unmarshal([]byte(out), &env))
		assert.False(t, env.Truncated)
		assert.Len(t, env.Nodes, 10)
		assert.Len(t, env.Edges, 20)
	})

	t.Run("historical invalidated edge is returned with its timestamps", func(t *testing.T) {
		reader := &fakeEpisodeEntityReader{result: graphmemory.EpisodeContents{
			Edges: []models.EntityEdge{{
				UUID: "e-old", Name: "WORKED_WITH", Fact: "Alicia worked with Bob.",
				SourceNodeUUID: "n-a", TargetNodeUUID: "n-b",
				ValidAt:   ptrTime(time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)),
				InvalidAt: ptrTime(time.Date(2026, 2, 3, 4, 5, 6, 0, time.UTC)),
			}},
		}}
		tool := newGetEpisodeEntitiesTool(reader, testResultCaps())

		out, err := tool.Call(mainScopeCtx(t, 5), validEpisodeEntitiesInput())
		require.NoError(t, err)
		var env envelope.EpisodeEntitiesEnvelope
		require.NoError(t, json.Unmarshal([]byte(out), &env))
		require.Len(t, env.Edges, 1)
		assert.Equal(t, "e-old", env.Edges[0].UUID)
		assert.Equal(t, "2026-01-02T03:04:05Z", env.Edges[0].ValidAt)
		assert.Equal(t, "2026-02-03T04:05:06Z", env.Edges[0].InvalidAt, "an association lookup applies no current-fact filter")
	})

	t.Run("support array is verbatim including a synthetic uuid", func(t *testing.T) {
		reader := &fakeEpisodeEntityReader{result: graphmemory.EpisodeContents{
			Edges: []models.EntityEdge{{
				UUID: "e-1", Fact: "Alicia knows Bob.",
				SourceNodeUUID: "n-a", TargetNodeUUID: "n-b",
				Episodes: []string{u1, synthetic},
			}},
		}}
		tool := newGetEpisodeEntitiesTool(reader, testResultCaps())

		out, err := tool.Call(mainScopeCtx(t, 5), validEpisodeEntitiesInput())
		require.NoError(t, err)
		var env envelope.EpisodeEntitiesEnvelope
		require.NoError(t, json.Unmarshal([]byte(out), &env))
		require.Len(t, env.Edges, 1)
		assert.Equal(t, []string{u1, synthetic}, env.Edges[0].Episodes, "support order and synthetic spellings cross without repair")
	})

	t.Run("endpoint names hydrate from the full node set even past the cap", func(t *testing.T) {
		contents := episodeEntitiesContents(12, 1)
		contents.Edges = []models.EntityEdge{
			{UUID: "e-1", Fact: "fact 01", SourceNodeUUID: "n-01", TargetNodeUUID: "n-12"},
			{UUID: "e-2", Fact: "dangling", SourceNodeUUID: "n-01", TargetNodeUUID: "n-absent"},
		}
		reader := &fakeEpisodeEntityReader{result: contents}
		tool := newGetEpisodeEntitiesTool(reader, testResultCaps())

		out, err := tool.Call(mainScopeCtx(t, 5), validEpisodeEntitiesInput())
		require.NoError(t, err)
		var env envelope.EpisodeEntitiesEnvelope
		require.NoError(t, json.Unmarshal([]byte(out), &env))
		require.Len(t, env.Nodes, 10, "the node cap drops n-11 and n-12 records")
		require.Len(t, env.Edges, 2)
		// e-1's target node record was dropped by the cap, but the engine
		// returned it: the stored name must still hydrate.
		assert.Equal(t, "n-12", env.Edges[0].Target.UUID)
		assert.Equal(t, "Node 12", env.Edges[0].Target.Name)
		assert.False(t, env.Edges[0].Target.NameMissing)
		// An endpoint the engine never returned keeps its UUID with the
		// missing-name indicator; no second lookup may run for either case.
		assert.Equal(t, "n-absent", env.Edges[1].Target.UUID)
		assert.True(t, env.Edges[1].Target.NameMissing)
		assert.Equal(t, 1, reader.calls)
	})

	t.Run("nil engine slices encode as empty arrays never null", func(t *testing.T) {
		reader := &fakeEpisodeEntityReader{}
		tool := newGetEpisodeEntitiesTool(reader, testResultCaps())

		out, err := tool.Call(mainScopeCtx(t, 5), validEpisodeEntitiesInput())
		require.NoError(t, err)
		assert.Contains(t, out, `"nodes":[]`)
		assert.Contains(t, out, `"edges":[]`)
		assert.Contains(t, out, `"truncated":false`)
		var env envelope.EpisodeEntitiesEnvelope
		require.NoError(t, json.Unmarshal([]byte(out), &env))
		assert.False(t, env.Truncated)
	})

	t.Run("tiny budget clips arrays to empty and keeps the requested count", func(t *testing.T) {
		core := envelope.EpisodeEntitiesEnvelope{
			RequestedEpisodes: 3,
			Nodes:             []envelope.NodeResult{},
			Edges:             []envelope.FactResult{},
			Truncated:         true,
		}
		coreJSON, err := json.Marshal(&core)
		require.NoError(t, err)

		reader := &fakeEpisodeEntityReader{result: episodeEntitiesContents(12, 21)}
		tool := newGetEpisodeEntitiesTool(reader, ResultCaps{NodeCap: 50, FactsCap: 50, ResultBudgetBytes: len(coreJSON) + 64})

		out, err := tool.Call(mainScopeCtx(t, 5), episodeUUIDArray(u1, canonicalUUID, "33333333-3333-3333-3333-333333333333"))
		require.NoError(t, err, "an empty bounded result is never reported failed for size")
		assert.LessOrEqual(t, len(out), len(coreJSON)+64)
		assert.JSONEq(t, string(coreJSON), out)
		assert.Contains(t, out, `"requested_episodes":3`)
		assert.Contains(t, out, `"nodes":[]`)
		assert.Contains(t, out, `"edges":[]`)
		assert.Contains(t, out, `"truncated":true`)
	})

	t.Run("budget below the mandatory core surfaces the codec error", func(t *testing.T) {
		core := envelope.EpisodeEntitiesEnvelope{
			RequestedEpisodes: 3,
			Nodes:             []envelope.NodeResult{},
			Edges:             []envelope.FactResult{},
			Truncated:         true,
		}
		coreJSON, err := json.Marshal(&core)
		require.NoError(t, err)

		reader := &fakeEpisodeEntityReader{result: episodeEntitiesContents(12, 21)}
		tool := newGetEpisodeEntitiesTool(reader, ResultCaps{NodeCap: 50, FactsCap: 50, ResultBudgetBytes: len(coreJSON) - 1})

		out, err := tool.Call(mainScopeCtx(t, 5), episodeUUIDArray(u1, canonicalUUID, "33333333-3333-3333-3333-333333333333"))
		require.Error(t, err)
		assert.Empty(t, out)
		assert.Contains(t, err.Error(), "get_episode_entities cannot encode its result envelope")
		assert.Contains(t, err.Error(), "cannot hold even the minimal mandatory result envelope")
		assert.Contains(t, err.Error(), "raise graph_memory.search.result_budget_bytes")
	})

	t.Run("exact decoded document for a representative fixture", func(t *testing.T) {
		reader := &fakeEpisodeEntityReader{result: graphmemory.EpisodeContents{
			Nodes: []models.EntityNode{
				{UUID: "n-b", Name: "Bob", Labels: []string{"Entity"}},
				{UUID: "n-a", Name: "Alicia", Summary: "stored summary", Labels: []string{"Entity"}},
			},
			Edges: []models.EntityEdge{
				{UUID: "e-b", Fact: "Bob met Carol.", SourceNodeUUID: "n-b", TargetNodeUUID: "n-c"},
				{
					UUID: "e-a", Name: "KNOWS", Fact: "Alicia knows Bob.",
					SourceNodeUUID: "n-a", TargetNodeUUID: "n-b",
					Episodes: []string{u1},
					ValidAt:  ptrTime(time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)),
				},
			},
		}}
		tool := newGetEpisodeEntitiesTool(reader, testResultCaps())

		out, err := tool.Call(mainScopeCtx(t, 5), episodeUUIDArray(u1, canonicalUUID))
		require.NoError(t, err)

		expected := `{"requested_episodes":2,"nodes":[{"uuid":"n-a","name":"Alicia","type":"Entity","summary":"stored summary"},{"uuid":"n-b","name":"Bob","type":"Entity","summary":""}],"edges":[{"uuid":"e-a","name":"KNOWS","text":"Alicia knows Bob.","source":{"uuid":"n-a","name":"Alicia"},"target":{"uuid":"n-b","name":"Bob"},"episodes":["11111111-1111-1111-1111-111111111111"],"valid_at":"2026-01-02T03:04:05Z"},{"uuid":"e-b","text":"Bob met Carol.","source":{"uuid":"n-b","name":"Bob"},"target":{"uuid":"n-c","name_missing":true}}],"truncated":false}`
		assert.Equal(t, expected, out, "the envelope must encode in declaration key order with sorted records")
	})

	t.Run("node type falls back to Entity and joins custom labels", func(t *testing.T) {
		reader := &fakeEpisodeEntityReader{result: graphmemory.EpisodeContents{
			Nodes: []models.EntityNode{
				{UUID: "n-1", Name: "bare"},
				{UUID: "n-2", Name: "empty", Labels: []string{}},
				{UUID: "n-3", Name: "typed", Labels: []string{"Person", "Engineer"}},
			},
		}}
		tool := newGetEpisodeEntitiesTool(reader, testResultCaps())

		out, err := tool.Call(mainScopeCtx(t, 5), validEpisodeEntitiesInput())
		require.NoError(t, err)

		var env envelope.EpisodeEntitiesEnvelope
		require.NoError(t, json.Unmarshal([]byte(out), &env))
		require.Len(t, env.Nodes, 3)
		wantUUIDs := []string{"n-1", "n-2", "n-3"}
		for i, uuid := range wantUUIDs {
			require.Equal(t, uuid, env.Nodes[i].UUID, "node %d must sort as %s", i, uuid)
		}
		assert.Equal(t, "Entity", env.Nodes[0].Type, "nil labels fall back to the entity type")
		assert.Equal(t, "Entity", env.Nodes[1].Type, "an empty label slice falls back to the entity type")
		assert.Equal(t, "Person,Engineer", env.Nodes[2].Type, "custom labels join in input order")
	})

	t.Run("seam error never produces an envelope", func(t *testing.T) {
		reader := &fakeEpisodeEntityReader{err: errors.New("the graph backend is unreachable")}
		tool := newGetEpisodeEntitiesTool(reader, testResultCaps())

		out, err := tool.Call(mainScopeCtx(t, 5), validEpisodeEntitiesInput())
		require.Error(t, err)
		assert.Empty(t, out)
		assert.NotContains(t, out, "requested_episodes")
	})
}

func TestClassifyEpisodeEntitiesResult(t *testing.T) {
	tests := []struct {
		name string
		out  string
		want metrics.ToolResult
	}{
		{
			name: "nodes present is results",
			out:  `{"requested_episodes":1,"nodes":[{"uuid":"n-a"}],"edges":[],"truncated":false}`,
			want: resultResults,
		},
		{
			name: "edges alone are results",
			out:  `{"requested_episodes":1,"nodes":[],"edges":[{"uuid":"e-a"}],"truncated":false}`,
			want: resultResults,
		},
		{
			name: "both arrays empty is no_results",
			out:  `{"requested_episodes":1,"nodes":[],"edges":[],"truncated":false}`,
			want: resultNoResults,
		},
		{
			name: "undecodable output keeps the error value",
			out:  `not json at all`,
			want: metrics.ToolResultError,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.want, classifyEpisodeEntitiesResult(tt.out))
		})
	}
}
