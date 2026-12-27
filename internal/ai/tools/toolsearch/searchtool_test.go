package toolsearch

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

// ampleResultBudget mirrors the configured default: large enough that
// limits, not bytes, do the truncating in the tests below.
const ampleResultBudget = 32768

// alphaSuffixes feeds alphaCorpus: equal-length suffixes keep the tools
// structurally identical so equal scores fall back to name byte order.
var alphaSuffixes = []string{"aa", "bb", "cc", "dd", "ee", "ff", "gg", "hh", "ii", "jj", "kk", "ll"}

func alphaCorpus(count int) []fakeTool {
	tools := make([]fakeTool, 0, count)
	for i := range count {
		name := fmt.Sprintf("mcp_alpha_%s", alphaSuffixes[i])
		tools = append(tools, ftool(name, "Alpha disclosure fixture.", simpleSchema))
	}
	return tools
}

// finalizeSearchSet builds a valid FINAL set from fake tools under an ample
// budget, with deterministic (fallback) summaries.
func finalizeSearchSet(t *testing.T, tools ...fakeTool) *DeferredSet {
	t.Helper()
	cfg := enabledCfg()
	cfg.SearchResultBudgetBytes = ampleResultBudget
	set := Finalize(cfg, DeriveCandidates(newFakeRegistryView(tools...), cfg), ResolvedSummaries{}, nil)
	require.NotNil(t, set)
	return set
}

// rankedNames derives the engine's full ranking for a query over the set's
// Main-scope eligible corpus, mirroring the corpus construction inside Call.
func rankedNames(set *DeferredSet, query string) []string {
	eligible := set.Eligible(requeststate.ScopeMain)
	docs := make([]ToolDoc, 0, len(eligible))
	for _, name := range eligible {
		meta, _ := set.SnapshotDoc(name)
		docs = append(docs, NewToolDoc(name, meta.Description, meta.Parameters))
	}
	return NewLexicalSearcher().Search(query, docs, len(docs))
}

func summaryEntryFor(set *DeferredSet, name string) summaryEntry {
	meta, _ := set.SnapshotDoc(name)
	return summaryEntry{Name: name, Description: set.Summary(name), Required: topLevelRequired(meta.Parameters)}
}

func detailEntryFor(set *DeferredSet, name string) detailEntry {
	meta, _ := set.SnapshotDoc(name)
	return detailEntry{Name: name, Description: meta.Description, Parameters: meta.Parameters}
}

func mustSearchEnvelope(t *testing.T, tools []any, total int64) []byte {
	t.Helper()
	data, err := marshalSearchEnvelope(tools, total)
	require.NoError(t, err)
	return data
}

type decodedSearchErr struct {
	Code    string `json:"code"`
	Message string `json:"message"`
}

type decodedSearch struct {
	OK           bool              `json:"ok"`
	Tools        []map[string]any  `json:"tools"`
	HasMore      bool              `json:"has_more"`
	OmittedCount int64             `json:"omitted_count"`
	Message      string            `json:"message"`
	Error        *decodedSearchErr `json:"error"`
}

func decodeSearchOut(t *testing.T, out string) decodedSearch {
	t.Helper()
	var payload decodedSearch
	require.NoError(t, json.Unmarshal([]byte(out), &payload))
	return payload
}

func toolNames(payload decodedSearch) []string {
	names := make([]string, 0, len(payload.Tools))
	for _, entry := range payload.Tools {
		names = append(names, entry["name"].(string))
	}
	return names
}

func sortedKeys(entry map[string]any) []string {
	keys := make([]string, 0, len(entry))
	for key := range entry {
		keys = append(keys, key)
	}
	slices.Sort(keys)
	return keys
}

func jsonRoundTrip(t *testing.T, value any) any {
	t.Helper()
	data, err := json.Marshal(value)
	require.NoError(t, err)
	var decoded any
	require.NoError(t, json.Unmarshal(data, &decoded))
	return decoded
}

// TestSearchEnvelopeGoldenBytes pins the exact emitted bytes of the success
// envelope for representative fixtures. The expected literals were captured
// from the reference implementation before the packing loop was
// restructured to single-marshal accumulation; the framing authority and
// these pins must keep producing byte-identical output, so any single-byte
// difference is a failure. The budget rows include both boundary directions
// around the two-entry envelope size (where a complete match can be smaller
// than a shorter prefix carrying the omission hint) and the exact
// complete-match size.
func TestSearchEnvelopeGoldenBytes(t *testing.T) {
	set3 := finalizeSearchSet(t, alphaCorpus(3)...)
	set5 := finalizeSearchSet(t, alphaCorpus(5)...)
	unicodeDesc := "查询 🌤️ 天气数据与日历排程，内容含 <escaped> 与 \"引号\" 以及 🎉 多字节字符。"
	setU := finalizeSearchSet(t,
		ftool("mcp_查询_日历", unicodeDesc, simpleSchema),
		ftool("mcp_查询_天气", unicodeDesc, simpleSchema),
	)

	cases := []struct {
		name   string
		set    *DeferredSet
		input  string
		budget int
		want   string
	}{
		{
			name:   "summary complete match",
			set:    set3,
			input:  `{"query":"alpha"}`,
			budget: ampleResultBudget,
			want:   "{\"ok\":true,\"tools\":[{\"name\":\"mcp_alpha_aa\",\"description\":\"Alpha disclosure fixture.\",\"required\":[]},{\"name\":\"mcp_alpha_bb\",\"description\":\"Alpha disclosure fixture.\",\"required\":[]},{\"name\":\"mcp_alpha_cc\",\"description\":\"Alpha disclosure fixture.\",\"required\":[]}],\"has_more\":false,\"omitted_count\":0,\"message\":\"\"}",
		},
		{
			// Two entries with the omission hint measure 336 bytes, but the
			// complete three-entry match drops the hint and fits in 309, so
			// this budget admits the complete match.
			name:   "summary budget equals two-entry hinted size",
			set:    set3,
			input:  `{"query":"alpha"}`,
			budget: 336,
			want:   "{\"ok\":true,\"tools\":[{\"name\":\"mcp_alpha_aa\",\"description\":\"Alpha disclosure fixture.\",\"required\":[]},{\"name\":\"mcp_alpha_bb\",\"description\":\"Alpha disclosure fixture.\",\"required\":[]},{\"name\":\"mcp_alpha_cc\",\"description\":\"Alpha disclosure fixture.\",\"required\":[]}],\"has_more\":false,\"omitted_count\":0,\"message\":\"\"}",
		},
		{
			name:   "summary interior stop one byte below hinted size",
			set:    set3,
			input:  `{"query":"alpha"}`,
			budget: 335,
			want:   "{\"ok\":true,\"tools\":[{\"name\":\"mcp_alpha_aa\",\"description\":\"Alpha disclosure fixture.\",\"required\":[]}],\"has_more\":true,\"omitted_count\":2,\"message\":\"Additional matching tools were omitted. Query an exact omitted tool name with detail=\\\"schema\\\" and limit=1.\"}",
		},
		{
			// The exact complete-match size still stops at one entry: the
			// two-entry prefix is over budget and an over-budget entry is
			// never skipped past.
			name:   "summary budget equals complete-match size",
			set:    set3,
			input:  `{"query":"alpha"}`,
			budget: 309,
			want:   "{\"ok\":true,\"tools\":[{\"name\":\"mcp_alpha_aa\",\"description\":\"Alpha disclosure fixture.\",\"required\":[]}],\"has_more\":true,\"omitted_count\":2,\"message\":\"Additional matching tools were omitted. Query an exact omitted tool name with detail=\\\"schema\\\" and limit=1.\"}",
		},
		{
			name:   "schema complete match under two-entry hinted size",
			set:    set3,
			input:  `{"query":"alpha","detail":"schema"}`,
			budget: 370,
			want:   "{\"ok\":true,\"tools\":[{\"name\":\"mcp_alpha_aa\",\"description\":\"Alpha disclosure fixture.\",\"parameters\":{\"type\":\"object\"}},{\"name\":\"mcp_alpha_bb\",\"description\":\"Alpha disclosure fixture.\",\"parameters\":{\"type\":\"object\"}},{\"name\":\"mcp_alpha_cc\",\"description\":\"Alpha disclosure fixture.\",\"parameters\":{\"type\":\"object\"}}],\"has_more\":false,\"omitted_count\":0,\"message\":\"\"}",
		},
		{
			name:   "schema interior stop one byte below hinted size",
			set:    set3,
			input:  `{"query":"alpha","detail":"schema"}`,
			budget: 369,
			want:   "{\"ok\":true,\"tools\":[{\"name\":\"mcp_alpha_aa\",\"description\":\"Alpha disclosure fixture.\",\"parameters\":{\"type\":\"object\"}}],\"has_more\":true,\"omitted_count\":2,\"message\":\"Additional matching tools were omitted. Query an exact omitted tool name with detail=\\\"schema\\\" and limit=1.\"}",
		},
		{
			name:   "limit omission with ample budget",
			set:    set5,
			input:  `{"query":"alpha","limit":2}`,
			budget: ampleResultBudget,
			want:   "{\"ok\":true,\"tools\":[{\"name\":\"mcp_alpha_aa\",\"description\":\"Alpha disclosure fixture.\",\"required\":[]},{\"name\":\"mcp_alpha_bb\",\"description\":\"Alpha disclosure fixture.\",\"required\":[]}],\"has_more\":true,\"omitted_count\":3,\"message\":\"Additional matching tools were omitted. Query an exact omitted tool name with detail=\\\"schema\\\" and limit=1.\"}",
		},
		{
			name:   "unicode complete match with html escaping",
			set:    setU,
			input:  `{"query":"查询"}`,
			budget: ampleResultBudget,
			want:   "{\"ok\":true,\"tools\":[{\"name\":\"mcp_查询_天气\",\"description\":\"查询 🌤️ 天气数据与日历排程，内容含 \\u003cescaped\\u003e 与 \\\"引号\\\" 以及 🎉 多字节字符。\",\"required\":[]},{\"name\":\"mcp_查询_日历\",\"description\":\"查询 🌤️ 天气数据与日历排程，内容含 \\u003cescaped\\u003e 与 \\\"引号\\\" 以及 🎉 多字节字符。\",\"required\":[]}],\"has_more\":false,\"omitted_count\":0,\"message\":\"\"}",
		},
		{
			name:   "no match fixed message",
			set:    set3,
			input:  `{"query":"zzzz_no_such_token"}`,
			budget: ampleResultBudget,
			want:   "{\"ok\":true,\"tools\":[],\"has_more\":false,\"omitted_count\":0,\"message\":\"No matching deferred tools found. Use different tool-name or action keywords; do not repeat the same query.\"}",
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			tool := NewSearchTool(tc.set, NewLexicalSearcher(), enabledCfg(), tc.budget)
			out, err := tool.Call(t.Context(), tc.input)
			require.NoError(t, err)
			assert.Equal(t, tc.want, out)
		})
	}
}

// bruteForcePacking is the reference stop decision of the final-envelope
// contract: grow the result one entry at a time, re-marshaling the whole
// prefix per candidate, and never skip past an over-budget entry. It lives
// only in this test file as the equivalence oracle for the production
// packing loop. The bool return reports the kept=0 internal error.
func bruteForcePacking(t *testing.T, entries []any, total int64, budget int) (int, string, bool) {
	t.Helper()
	var result []byte
	kept := 0
	for kept < len(entries) {
		trial, err := marshalSearchEnvelope(entries[:kept+1], total)
		require.NoError(t, err)
		if len(trial) > budget {
			break
		}
		result = trial
		kept++
	}
	if result == nil {
		if total > 0 {
			// Matches exist but none were kept: every entry alone exceeded
			// the budget - always the internal error, whatever the empty
			// envelope's own size.
			return 0, "", true
		}
		var err error
		result, err = marshalSearchEnvelope(entries[:kept], total)
		require.NoError(t, err)
	}
	return kept, string(result), false
}

// TestSearchEnvelopePackingMatchesFullMarshal is the equivalence oracle for
// the packing loop: across both detail modes, boundary budgets one byte
// below, exactly at, and one byte above every prefix envelope size, and the
// omission variants (limit omission, budget omission, no omission, no
// match, single- and double-digit omitted counts), the tool's emitted bytes
// must equal the brute-force full-marshal decision byte for byte. Any
// disagreement is a contract bug in the packing loop.
func TestSearchEnvelopePackingMatchesFullMarshal(t *testing.T) {
	unicodeDesc := "查询 🌤️ 天气数据与日历排程，内容含 <escaped> 与 \"引号\" 以及 🎉 多字节字符。"
	fixtures := []struct {
		name  string
		tools []fakeTool
		query string
		limit int // 0 omits the limit argument
	}{
		{name: "homogeneous three", tools: alphaCorpus(3), query: "alpha"},
		{
			name: "heterogeneous three",
			tools: []fakeTool{
				ftool("mcp_alpha_big", strings.TrimSpace(strings.Repeat("alpha ", 60)), simpleSchema),
				ftool("mcp_alpha_mid", "alpha alpha", simpleSchema),
				ftool("mcp_alpha_small", "alpha", simpleSchema),
			},
			query: "alpha",
		},
		{
			name: "unicode two",
			tools: []fakeTool{
				ftool("mcp_查询_日历", unicodeDesc, simpleSchema),
				ftool("mcp_查询_天气", unicodeDesc, simpleSchema),
			},
			query: "查询",
		},
		{name: "nine matches single digit omitted counts", tools: alphaCorpus(9), query: "alpha", limit: 1},
		{name: "eleven matches two digit omitted counts", tools: alphaCorpus(11), query: "alpha", limit: 1},
		{name: "no match", tools: alphaCorpus(3), query: "zzzz_no_such_token"},
	}

	for _, fx := range fixtures {
		for _, detail := range []string{"summary", "schema"} {
			t.Run(fmt.Sprintf("%s/%s", fx.name, detail), func(t *testing.T) {
				cfg := enabledCfg()
				cfg.SearchResultBudgetBytes = ampleResultBudget
				set := Finalize(cfg, DeriveCandidates(newFakeRegistryView(fx.tools...), cfg), ResolvedSummaries{}, nil)
				require.NotNil(t, set)
				tool := NewSearchTool(set, NewLexicalSearcher(), cfg, ampleResultBudget)

				// Mirror Call's corpus construction to derive the ranked
				// order, the total, the limit-capped prefix, and the entries.
				docs := make([]ToolDoc, 0, len(fx.tools))
				for _, name := range set.Eligible(requeststate.ScopeMain) {
					meta, ok := set.SnapshotDoc(name)
					require.True(t, ok)
					docs = append(docs, NewToolDoc(name, meta.Description, meta.Parameters))
				}
				matched := NewLexicalSearcher().Search(fx.query, docs, len(docs))
				total := int64(len(matched))
				prefix := matched
				if fx.limit > 0 && len(prefix) > fx.limit {
					prefix = prefix[:fx.limit]
				}
				entries := make([]any, 0, len(prefix))
				for _, name := range prefix {
					entry, err := tool.buildEntry(name, detail)
					require.NoError(t, err)
					entries = append(entries, entry)
				}

				input := fmt.Sprintf(`{"query":%q`, fx.query)
				if fx.limit > 0 {
					input = fmt.Sprintf("%s,\"limit\":%d", input, fx.limit)
				}
				if detail == "schema" {
					input = fmt.Sprintf("%s,\"detail\":\"schema\"", input)
				}
				input = fmt.Sprintf("%s}", input)

				// Every prefix size, each probed one byte below, exactly at,
				// and one byte above.
				budgets := map[int]bool{}
				for k := range len(entries) + 1 {
					env := mustSearchEnvelope(t, entries[:k], total)
					for _, delta := range []int{-1, 0, 1} {
						budgets[len(env)+delta] = true
					}
				}

				for budget := range budgets {
					probe := NewSearchTool(set, NewLexicalSearcher(), cfg, budget)
					out, err := probe.Call(t.Context(), input)
					require.NoError(t, err)

					wantKept, wantOut, wantInternal := bruteForcePacking(t, entries, total, budget)
					if wantInternal {
						payload := decodeSearchOut(t, out)
						assert.False(t, payload.OK,
							"budget %d: expected the kept=0 internal error", budget)
						require.NotNil(t, payload.Error)
						assert.Equal(t, "INTERNAL_ERROR", payload.Error.Code)
						return
					}
					assert.Equal(t, wantOut, out,
						"budget %d: emitted bytes diverge from the full-marshal reference (want kept=%d)", budget, wantKept)
				}
			})
		}
	}
}

func TestSearchTools_LimitCappedToTen(t *testing.T) {
	set := finalizeSearchSet(t, alphaCorpus(12)...)
	tool := NewSearchTool(set, NewLexicalSearcher(), enabledCfg(), ampleResultBudget)
	expected := []string{
		"mcp_alpha_aa", "mcp_alpha_bb", "mcp_alpha_cc", "mcp_alpha_dd", "mcp_alpha_ee",
		"mcp_alpha_ff", "mcp_alpha_gg", "mcp_alpha_hh", "mcp_alpha_ii", "mcp_alpha_jj",
	}
	for _, input := range []string{
		`{"query":"alpha","limit":11}`,
		`{"query":"alpha","limit":100}`,
	} {
		out, err := tool.Call(t.Context(), input)
		require.NoError(t, err)
		payload := decodeSearchOut(t, out)
		require.True(t, payload.OK)
		require.Len(t, payload.Tools, 10)
		assert.Equal(t, expected, toolNames(payload))
		assert.True(t, payload.HasMore)
		assert.Equal(t, int64(2), payload.OmittedCount)
	}
}

func TestSearchTools_DefaultLimitFromConfig(t *testing.T) {
	set := finalizeSearchSet(t, alphaCorpus(5)...)
	cfg := enabledCfg()
	cfg.SearchLimit = 3
	tool := NewSearchTool(set, NewLexicalSearcher(), cfg, cfg.GetSearchResultBudgetBytes())

	// Omitted limit and omitted detail: three summary-mode entries.
	out, err := tool.Call(t.Context(), `{"query":"alpha"}`)
	require.NoError(t, err)
	payload := decodeSearchOut(t, out)
	require.True(t, payload.OK)
	require.Len(t, payload.Tools, 3)
	assert.Equal(t, []string{"mcp_alpha_aa", "mcp_alpha_bb", "mcp_alpha_cc"}, toolNames(payload))
	assert.True(t, payload.HasMore)
	assert.Equal(t, int64(2), payload.OmittedCount)

	first := payload.Tools[0]
	assert.Equal(t, []string{"description", "name", "required"}, sortedKeys(first))
	assert.Equal(t, set.Summary("mcp_alpha_aa"), first["description"])
	assert.Equal(t, []any{}, first["required"])
}

func TestSearchTools_InvalidArgumentsTable(t *testing.T) {
	set := finalizeSearchSet(t, alphaCorpus(1)...)
	tool := NewSearchTool(set, NewLexicalSearcher(), enabledCfg(), ampleResultBudget)
	// wantMsg pins the exact rejection text for the limit rows, where the
	// message itself is the case: it must state both the positive-integer
	// requirement and the above-10 capping. Empty rows keep the nonempty-only
	// check.
	for _, tc := range []struct {
		name    string
		input   string
		wantMsg string
	}{
		{name: "blank query", input: `{"query":"   "}`},
		{name: "missing query", input: `{}`},
		{name: "non-string query", input: `{"query":123}`},
		{name: "null query", input: `{"query":null}`},
		{name: "noninteger limit", input: `{"query":"x","limit":1.5}`, wantMsg: "limit must be a positive integer; values above 10 are capped at 10"},
		{name: "string limit", input: `{"query":"x","limit":"3"}`, wantMsg: "limit must be a positive integer; values above 10 are capped at 10"},
		{name: "zero limit", input: `{"query":"x","limit":0}`, wantMsg: "limit must be a positive integer; values above 10 are capped at 10"},
		{name: "negative limit", input: `{"query":"x","limit":-2}`, wantMsg: "limit must be a positive integer; values above 10 are capped at 10"},
		{name: "null limit", input: `{"query":"x","limit":null}`, wantMsg: "limit must be a positive integer, not null; values above 10 are capped at 10"},
		{name: "unknown detail", input: `{"query":"x","detail":"full"}`},
		{name: "non-string detail", input: `{"query":"x","detail":5}`},
		{name: "null detail", input: `{"query":"x","detail":null}`},
		{name: "unknown outer field", input: `{"query":"x","extra":1}`},
		{name: "malformed json", input: `{"query":`},
		{name: "trailing json", input: `{"query":"x"} {}`},
		{name: "scalar input", input: `"query"`},
		{name: "empty input", input: ``},
	} {
		t.Run(tc.name, func(t *testing.T) {
			out, err := tool.Call(t.Context(), tc.input)
			require.NoError(t, err)
			payload := decodeSearchOut(t, out)
			require.False(t, payload.OK)
			require.NotNil(t, payload.Error)
			assert.Equal(t, "INVALID_SEARCH_ARGUMENTS", payload.Error.Code)
			if tc.wantMsg != "" {
				assert.Equal(t, tc.wantMsg, payload.Error.Message)
			} else {
				assert.NotEmpty(t, payload.Error.Message)
			}
			assert.Nil(t, payload.Tools)
		})
	}
}

func TestSearchTools_ExactNameReturnsSingleEntry(t *testing.T) {
	set := finalizeSearchSet(t, alphaCorpus(3)...)
	tool := NewSearchTool(set, NewLexicalSearcher(), enabledCfg(), ampleResultBudget)

	// Both detail modes disclose exactly the named entry, whatever the
	// limit: no neighbors, no omission hint.
	for _, detail := range []string{"summary", "schema"} {
		input := fmt.Sprintf(`{"query":"mcp_alpha_bb","detail":%q,"limit":5}`, detail)
		out, err := tool.Call(t.Context(), input)
		require.NoError(t, err)
		payload := decodeSearchOut(t, out)
		require.True(t, payload.OK)
		require.Len(t, payload.Tools, 1)
		assert.Equal(t, "mcp_alpha_bb", payload.Tools[0]["name"])
		assert.False(t, payload.HasMore)
		assert.Equal(t, int64(0), payload.OmittedCount)
		assert.Empty(t, payload.Message)
		if detail == "schema" {
			assert.Contains(t, payload.Tools[0], "parameters")
		} else {
			assert.Contains(t, payload.Tools[0], "required")
		}
	}

	// Case sensitivity: a different-case spelling is not an exact-name hit,
	// so lexical search runs and the neighbors are not excluded.
	out, err := tool.Call(t.Context(), `{"query":"MCP_ALPHA_BB"}`)
	require.NoError(t, err)
	payload := decodeSearchOut(t, out)
	require.True(t, payload.OK)
	assert.Len(t, payload.Tools, 3)
}

func TestSearchTools_ExactNameRecoversOmittedDefinition(t *testing.T) {
	params := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"path": map[string]any{"type": "string"},
		},
		"required": []any{"path"},
	}
	tools := []fakeTool{
		ftool("mcp_alpha_aa", "Alpha disclosure fixture.", params),
		ftool("mcp_alpha_bb", "Alpha disclosure fixture.", params),
		ftool("mcp_alpha_cc", "Alpha disclosure fixture.", params),
	}
	set := finalizeSearchSet(t, tools...)
	ranked := rankedNames(set, "alpha")
	require.Len(t, ranked, 3)

	// A budget that keeps only the top entry of the broad query.
	two := mustSearchEnvelope(t, []any{summaryEntryFor(set, ranked[0]), summaryEntryFor(set, ranked[1])}, 3)
	cfg := enabledCfg()
	cfg.SearchResultBudgetBytes = len(two) - 1
	tool := NewSearchTool(set, NewLexicalSearcher(), cfg, cfg.GetSearchResultBudgetBytes())

	out, err := tool.Call(t.Context(), `{"query":"alpha"}`)
	require.NoError(t, err)
	payload := decodeSearchOut(t, out)
	require.True(t, payload.OK)
	require.Len(t, payload.Tools, 1)
	require.True(t, payload.HasMore)

	omitted := ranked[1]
	recovery := fmt.Sprintf(`{"query":"%s","detail":"schema","limit":1}`, omitted)
	out, err = tool.Call(t.Context(), recovery)
	require.NoError(t, err)
	payload = decodeSearchOut(t, out)
	require.True(t, payload.OK)
	require.Len(t, payload.Tools, 1)
	assert.Equal(t, omitted, payload.Tools[0]["name"])
	assert.Equal(t, "Alpha disclosure fixture.", payload.Tools[0]["description"])
	assert.Equal(t, jsonRoundTrip(t, params), payload.Tools[0]["parameters"])
	assert.False(t, payload.HasMore)
	assert.Empty(t, payload.Message)
}

func TestSearchTools_SummaryEntryFieldOrderAndRequiredSorted(t *testing.T) {
	schema := map[string]any{
		"type":     "object",
		"required": []string{"zulu", "alpha_param", "mike"},
	}
	set := finalizeSearchSet(t, ftool("mcp_alpha_order", "Ordered required fixture.", schema))
	tool := NewSearchTool(set, NewLexicalSearcher(), enabledCfg(), ampleResultBudget)

	out, err := tool.Call(t.Context(), `{"query":"mcp_alpha_order"}`)
	require.NoError(t, err)

	prefix := `{"ok":true,"tools":[{"name":"mcp_alpha_order","description":`
	assert.True(t, strings.HasPrefix(out, prefix), "summary entry must open with name then description, got %s", out)
	assert.Contains(t, out, `,"required":["alpha_param","mike","zulu"]}`)
}

func TestSearchTools_DetailedEntryCompleteOriginal(t *testing.T) {
	longRequired := fmt.Sprintf("customer_account_reference_%s", strings.Repeat("x", 100))
	originalDescription := "Reads <files> & \"archives\".\nLong multi-sentence original description survives disclosure whole."
	originalParams := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"target": map[string]any{"type": "string"},
		},
		"required": []any{longRequired},
	}
	set := finalizeSearchSet(t, ftool("mcp_alpha_detail", originalDescription, originalParams))
	tool := NewSearchTool(set, NewLexicalSearcher(), enabledCfg(), ampleResultBudget)

	out, err := tool.Call(t.Context(), `{"query":"mcp_alpha_detail","detail":"schema"}`)
	require.NoError(t, err)
	payload := decodeSearchOut(t, out)
	require.True(t, payload.OK)
	require.Len(t, payload.Tools, 1)
	entry := payload.Tools[0]
	assert.Equal(t, []string{"description", "name", "parameters"}, sortedKeys(entry))
	assert.Equal(t, originalDescription, entry["description"])
	assert.Equal(t, jsonRoundTrip(t, originalParams), entry["parameters"])
}

func TestSearchTools_NoMatchFixedMessage(t *testing.T) {
	set := finalizeSearchSet(t, alphaCorpus(2)...)
	tool := NewSearchTool(set, NewLexicalSearcher(), enabledCfg(), ampleResultBudget)

	out, err := tool.Call(t.Context(), `{"query":"zzzz_no_such_token"}`)
	require.NoError(t, err)
	payload := decodeSearchOut(t, out)
	require.True(t, payload.OK)
	assert.Empty(t, payload.Tools)
	assert.False(t, payload.HasMore)
	assert.Equal(t, int64(0), payload.OmittedCount)
	assert.Equal(t, searchMsgNoMatch, payload.Message)
	assert.Contains(t, out, `"tools":[]`)
}

func TestSearchTools_OmittedHintExactText(t *testing.T) {
	set := finalizeSearchSet(t, alphaCorpus(5)...)
	tool := NewSearchTool(set, NewLexicalSearcher(), enabledCfg(), ampleResultBudget)

	// Omission by limit.
	out, err := tool.Call(t.Context(), `{"query":"alpha","limit":2}`)
	require.NoError(t, err)
	payload := decodeSearchOut(t, out)
	require.True(t, payload.OK)
	require.Len(t, payload.Tools, 2)
	assert.Equal(t, searchMsgOmitted, payload.Message)
	assert.True(t, payload.HasMore)
	assert.Equal(t, int64(3), payload.OmittedCount)

	// Omission by aggregate budget carries the same fixed hint.
	ranked := rankedNames(set, "alpha")
	two := mustSearchEnvelope(t, []any{summaryEntryFor(set, ranked[0]), summaryEntryFor(set, ranked[1])}, int64(len(ranked)))
	cfg := enabledCfg()
	cfg.SearchResultBudgetBytes = len(two) - 1
	tool = NewSearchTool(set, NewLexicalSearcher(), cfg, cfg.GetSearchResultBudgetBytes())
	out, err = tool.Call(t.Context(), `{"query":"alpha"}`)
	require.NoError(t, err)
	payload = decodeSearchOut(t, out)
	require.True(t, payload.OK)
	require.Len(t, payload.Tools, 1)
	assert.Equal(t, searchMsgOmitted, payload.Message)
	assert.Equal(t, int64(4), payload.OmittedCount)
}

func TestSearchTools_LimitOmitsTail(t *testing.T) {
	set := finalizeSearchSet(t, alphaCorpus(5)...)
	tool := NewSearchTool(set, NewLexicalSearcher(), enabledCfg(), ampleResultBudget)

	out, err := tool.Call(t.Context(), `{"query":"alpha","limit":2}`)
	require.NoError(t, err)
	payload := decodeSearchOut(t, out)
	require.True(t, payload.OK)
	ranked := rankedNames(set, "alpha")
	require.Len(t, ranked, 5)
	assert.Equal(t, ranked[:2], toolNames(payload))
	assert.True(t, payload.HasMore)
	assert.Equal(t, int64(3), payload.OmittedCount)
}

func TestSearchTools_BudgetStopsBeforeOverflow(t *testing.T) {
	big := ftool("mcp_alpha_big", strings.TrimSpace(strings.Repeat("alpha ", 60)), simpleSchema)
	mid := ftool("mcp_alpha_mid", "alpha alpha", simpleSchema)
	small := ftool("mcp_alpha_small", "alpha", simpleSchema)
	set := finalizeSearchSet(t, big, mid, small)
	ranked := rankedNames(set, "alpha")
	require.Len(t, ranked, 3)
	// Term repetition drives the big-entry tool to the top of the ranking.
	require.Equal(t, "mcp_alpha_big", ranked[0])

	// A budget that fits the top detailed entry alone but not the next one.
	one := mustSearchEnvelope(t, []any{detailEntryFor(set, ranked[0])}, 3)
	two := mustSearchEnvelope(t, []any{detailEntryFor(set, ranked[0]), detailEntryFor(set, ranked[1])}, 3)
	cfg := enabledCfg()
	cfg.SearchResultBudgetBytes = len(two) - 1
	require.LessOrEqual(t, len(one), len(two)-1)
	tool := NewSearchTool(set, NewLexicalSearcher(), cfg, cfg.GetSearchResultBudgetBytes())

	out, err := tool.Call(t.Context(), `{"query":"alpha","detail":"schema"}`)
	require.NoError(t, err)
	payload := decodeSearchOut(t, out)
	require.True(t, payload.OK)
	assert.Equal(t, []string{ranked[0]}, toolNames(payload))
	assert.True(t, payload.HasMore)
	assert.Equal(t, int64(2), payload.OmittedCount)
	assert.LessOrEqual(t, len(out), len(two)-1)

	// No skip: the smaller lower-ranked entry alone fits the budget, yet it
	// is not packed in place of the over-budget top entry.
	later := mustSearchEnvelope(t, []any{detailEntryFor(set, ranked[1])}, 3)
	require.LessOrEqual(t, len(later), len(two)-1)
	assert.NotContains(t, out, ranked[1])
	assert.NotContains(t, out, ranked[2])
}

func TestSearchTools_ByteBoundaryExact(t *testing.T) {
	// Entries large enough that a shorter prefix with the omission hint
	// never exceeds the complete-match envelope.
	desc := strings.TrimSpace(strings.Repeat("alpha ", 12))
	tools := make([]fakeTool, 0, 4)
	for i := range 4 {
		name := fmt.Sprintf("mcp_alpha_%s", alphaSuffixes[i])
		tools = append(tools, ftool(name, desc, simpleSchema))
	}
	set := finalizeSearchSet(t, tools...)
	ranked := rankedNames(set, "alpha")
	require.Len(t, ranked, 4)
	tool := NewSearchTool(set, NewLexicalSearcher(), enabledCfg(), ampleResultBudget)

	// A complete match whose serialized length equals the budget fits.
	outAll, err := tool.Call(t.Context(), `{"query":"alpha"}`)
	require.NoError(t, err)
	payload := decodeSearchOut(t, outAll)
	require.True(t, payload.OK)
	require.Len(t, payload.Tools, 4)
	assert.False(t, payload.HasMore)

	exactCfg := enabledCfg()
	exactCfg.SearchResultBudgetBytes = len(outAll)
	exact := NewSearchTool(set, NewLexicalSearcher(), exactCfg, exactCfg.GetSearchResultBudgetBytes())
	outExact, err := exact.Call(t.Context(), `{"query":"alpha"}`)
	require.NoError(t, err)
	assert.Equal(t, outAll, outExact)

	// An interior stop lands exactly on the budget too: two entries with
	// the omission hint, serialized by the real envelope builder.
	envTwo := mustSearchEnvelope(t, []any{summaryEntryFor(set, ranked[0]), summaryEntryFor(set, ranked[1])}, 4)
	interiorCfg := enabledCfg()
	interiorCfg.SearchResultBudgetBytes = len(envTwo)
	interior := NewSearchTool(set, NewLexicalSearcher(), interiorCfg, interiorCfg.GetSearchResultBudgetBytes())
	outInterior, err := interior.Call(t.Context(), `{"query":"alpha"}`)
	require.NoError(t, err)
	assert.Equal(t, string(envTwo), outInterior)

	// One byte below the interior boundary keeps one entry fewer.
	underCfg := enabledCfg()
	underCfg.SearchResultBudgetBytes = len(envTwo) - 1
	under := NewSearchTool(set, NewLexicalSearcher(), underCfg, underCfg.GetSearchResultBudgetBytes())
	outUnder, err := under.Call(t.Context(), `{"query":"alpha"}`)
	require.NoError(t, err)
	payload = decodeSearchOut(t, outUnder)
	require.True(t, payload.OK)
	assert.Len(t, payload.Tools, 1)
	assert.True(t, payload.HasMore)
	assert.Equal(t, int64(3), payload.OmittedCount)
}

func TestSearchTools_UnicodeMultibyteBudget(t *testing.T) {
	description := "查询 🌤️ 天气数据与日历排程，内容含 <escaped> 与 \"引号\" 以及 🎉 多字节字符。"
	tools := []fakeTool{
		ftool("mcp_查询_日历", description, simpleSchema),
		ftool("mcp_查询_天气", description, simpleSchema),
	}
	set := finalizeSearchSet(t, tools...)
	ranked := rankedNames(set, "查询")
	require.Len(t, ranked, 2)
	tool := NewSearchTool(set, NewLexicalSearcher(), enabledCfg(), ampleResultBudget)

	outAll, err := tool.Call(t.Context(), `{"query":"查询"}`)
	require.NoError(t, err)
	payload := decodeSearchOut(t, outAll)
	require.True(t, payload.OK)
	require.Len(t, payload.Tools, 2)
	assert.Equal(t, ranked, toolNames(payload))
	// The serializer's HTML escaping is part of the measured byte count.
	assert.Contains(t, outAll, "\\u003cescaped\\u003e")

	// The serialized length counts UTF-8 bytes of the escaped JSON text.
	exactCfg := enabledCfg()
	exactCfg.SearchResultBudgetBytes = len(outAll)
	exact := NewSearchTool(set, NewLexicalSearcher(), exactCfg, exactCfg.GetSearchResultBudgetBytes())
	outExact, err := exact.Call(t.Context(), `{"query":"查询"}`)
	require.NoError(t, err)
	assert.Equal(t, outAll, outExact)

	underCfg := enabledCfg()
	underCfg.SearchResultBudgetBytes = len(outAll) - 1
	under := NewSearchTool(set, NewLexicalSearcher(), underCfg, underCfg.GetSearchResultBudgetBytes())
	outUnder, err := under.Call(t.Context(), `{"query":"查询"}`)
	require.NoError(t, err)
	payload = decodeSearchOut(t, outUnder)
	require.True(t, payload.OK)
	assert.Len(t, payload.Tools, 1)
	assert.True(t, payload.HasMore)
	assert.Equal(t, int64(1), payload.OmittedCount)
}

func TestSearchTools_HasMoreNeverEmptyTools(t *testing.T) {
	// Three matches keep every stopping point short of the complete match
	// on the omission hint, so envelope sizes grow monotonically with the
	// kept count.
	set := finalizeSearchSet(t, alphaCorpus(3)...)
	ranked := rankedNames(set, "alpha")
	require.Len(t, ranked, 3)

	// A budget that admits the first entry but not the first two.
	one := mustSearchEnvelope(t, []any{summaryEntryFor(set, ranked[0])}, 3)
	two := mustSearchEnvelope(t, []any{summaryEntryFor(set, ranked[0]), summaryEntryFor(set, ranked[1])}, 3)
	require.LessOrEqual(t, len(one), len(two)-1)
	cfg := enabledCfg()
	cfg.SearchResultBudgetBytes = len(two) - 1
	tool := NewSearchTool(set, NewLexicalSearcher(), cfg, cfg.GetSearchResultBudgetBytes())

	out, err := tool.Call(t.Context(), `{"query":"alpha"}`)
	require.NoError(t, err)
	payload := decodeSearchOut(t, out)
	require.True(t, payload.OK)
	// Omissions exist, so the nonempty match set must still carry an entry.
	require.True(t, payload.HasMore)
	assert.NotEmpty(t, payload.Tools)
	assert.Equal(t, int64(2), payload.OmittedCount)
	assert.NotContains(t, out, `"tools":[]`)
}

func TestSearchTools_RepeatQueryDeterministic(t *testing.T) {
	set := finalizeSearchSet(t, alphaCorpus(4)...)
	tool := NewSearchTool(set, NewLexicalSearcher(), enabledCfg(), ampleResultBudget)
	for _, input := range []string{
		`{"query":"alpha","limit":2,"detail":"schema"}`,
		`{"query":"alpha","limit":10}`,
	} {
		first, err := tool.Call(t.Context(), input)
		require.NoError(t, err)
		second, err := tool.Call(t.Context(), input)
		require.NoError(t, err)
		assert.Equal(t, first, second)
	}
}

func TestSearchTools_InternalErrorEnvelope(t *testing.T) {
	// A snapshot value no JSON serializer can emit must surface as a
	// recoverable INTERNAL_ERROR result, not a Go error or a panic.
	set := &DeferredSet{
		final: map[string]struct{}{"mcp_broken_nan": {}},
		snapshot: newSnapshot([]ToolMeta{{
			Name:        "mcp_broken_nan",
			Description: "Carries a value no JSON serializer can emit.",
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"bad": math.NaN(),
				},
			},
		}}),
		summaries:    ResolvedSummaries{},
		resultBudget: ampleResultBudget,
		schemaBudget: 8192,
	}
	tool := NewSearchTool(set, NewLexicalSearcher(), enabledCfg(), ampleResultBudget)

	out, err := tool.Call(t.Context(), `{"query":"mcp_broken_nan","detail":"schema"}`)
	require.NoError(t, err)
	payload := decodeSearchOut(t, out)
	require.False(t, payload.OK)
	require.NotNil(t, payload.Error)
	assert.Equal(t, "INTERNAL_ERROR", payload.Error.Code)
	assert.NotEmpty(t, payload.Error.Message)
}

// TestSearchTools_ConsumesEffectiveBudgetAtConstruction pins that the search
// tool copies the set's effective budget at construction: mutating the value
// BEFORE construction changes the produced envelope, because the tool reads
// the copy, never the raw config or a live set field.
func TestSearchTools_ConsumesEffectiveBudgetAtConstruction(t *testing.T) {
	// A sub-reserve configured budget is restored to the default on the set.
	cfg := enabledCfg()
	cfg.SearchResultBudgetBytes = 16
	set := Finalize(cfg, DeriveCandidates(newFakeRegistryView(alphaCorpus(5)...), cfg), ResolvedSummaries{}, nil)
	require.NotNil(t, set)
	require.Equal(t, ampleResultBudget, set.EffectiveResultBudget(),
		"Finalize must store the restored default as the effective result budget")

	full := NewSearchTool(set, NewLexicalSearcher(), enabledCfg(), set.EffectiveResultBudget())
	outFull, err := full.Call(t.Context(), `{"query":"alpha"}`)
	require.NoError(t, err)
	payload := decodeSearchOut(t, outFull)
	require.True(t, payload.OK)
	require.Len(t, payload.Tools, 5)

	// Distinctive budget 400 must truncate the five-entry envelope; compute
	// the exact fitting prefix with the real serializer so the assertion
	// discriminates the mutated copy from the default by content, not luck.
	ranked := rankedNames(set, "alpha")
	require.Len(t, ranked, 5)
	fit := 0
	for k := 1; k <= len(ranked); k++ {
		entries := make([]any, 0, k)
		for _, name := range ranked[:k] {
			entries = append(entries, summaryEntryFor(set, name))
		}
		env := mustSearchEnvelope(t, entries, int64(len(ranked)))
		if len(env) > 400 {
			break
		}
		fit = k
	}
	require.Positive(t, fit, "the 400-byte budget must admit at least one entry")
	require.Less(t, fit, 5, "the 400-byte budget must truncate the five-entry envelope")

	set.resultBudget = 400
	mutated := NewSearchTool(set, NewLexicalSearcher(), enabledCfg(), set.EffectiveResultBudget())
	outMutated, err := mutated.Call(t.Context(), `{"query":"alpha"}`)
	require.NoError(t, err)
	payload = decodeSearchOut(t, outMutated)
	require.True(t, payload.OK)
	require.Len(t, payload.Tools, fit,
		"the pre-construction mutation must reach the tool's copied budget")
	assert.Equal(t, ranked[:fit], toolNames(payload))
	assert.LessOrEqual(t, len(outMutated), 400)
	assert.NotEqual(t, outFull, outMutated)
}

func TestSearchTools_KeptZeroOverBudgetIsInternalError(t *testing.T) {
	set := finalizeSearchSet(t, alphaCorpus(3)...)
	// A budget so small that even the empty envelope does not fit: every
	// matching entry alone exceeds it, so kept lands at zero with matches
	// present.
	cfg := enabledCfg()
	cfg.SearchResultBudgetBytes = 16
	tool := NewSearchTool(set, NewLexicalSearcher(), cfg, cfg.GetSearchResultBudgetBytes())

	out, err := tool.Call(t.Context(), `{"query":"alpha"}`)
	require.NoError(t, err)
	payload := decodeSearchOut(t, out)
	require.False(t, payload.OK, "kept=0 with matches present must never answer with a success envelope")
	require.NotNil(t, payload.Error)
	assert.Equal(t, "INTERNAL_ERROR", payload.Error.Code)
	assert.NotEmpty(t, payload.Error.Message)

	// Zero matches keep the fixed no-match envelope regardless of budget.
	out, err = tool.Call(t.Context(), `{"query":"zzzz_no_such_token"}`)
	require.NoError(t, err)
	payload = decodeSearchOut(t, out)
	require.True(t, payload.OK)
	assert.Empty(t, payload.Tools)
	assert.False(t, payload.HasMore)
	assert.Equal(t, searchMsgNoMatch, payload.Message)
	assert.Contains(t, out, `"tools":[]`)
}

func TestSearchTools_KeptZeroEmptyEnvelopeFitsIsInternalError(t *testing.T) {
	set := finalizeSearchSet(t, alphaCorpus(3)...)
	cfg := enabledCfg()

	// Measure the zero-entry envelope with the production framing helper on
	// an EMPTY NON-NIL slice: nil marshals "tools":null (4 bytes) instead
	// of "tools":[] (2 bytes) and would overestimate the empty envelope by
	// 2 bytes.
	empty := mustSearchEnvelope(t, []any{}, 3)

	// The budget must admit the empty envelope yet reject every single
	// entry: the slack stays strictly below the smallest entry's marginal
	// bytes (its marshaled JSON; the omitted-count digits do not change
	// between zero and one kept entry at this total), so the packing loop
	// keeps nothing and kept lands on zero with matches present.
	sizes := make([]int, 0, 3)
	for _, name := range rankedNames(set, "alpha") {
		raw, err := json.Marshal(summaryEntryFor(set, name))
		require.NoError(t, err)
		sizes = append(sizes, len(raw))
	}
	require.Len(t, sizes, 3)
	cfg.SearchResultBudgetBytes = len(empty) + slices.Min(sizes) - 1
	tool := NewSearchTool(set, NewLexicalSearcher(), cfg, cfg.GetSearchResultBudgetBytes())

	out, err := tool.Call(t.Context(), `{"query":"alpha"}`)
	require.NoError(t, err)
	payload := decodeSearchOut(t, out)
	require.False(t, payload.OK, "kept=0 with matches present must answer with an internal error even when the empty envelope fits the budget")
	require.NotNil(t, payload.Error)
	assert.Equal(t, "INTERNAL_ERROR", payload.Error.Code)
	assert.NotEmpty(t, payload.Error.Message)
	// No success framing may leak into the failure envelope: a size-gated
	// variant that measures the empty envelope before erroring lets this
	// case fall through to an empty success envelope and fails here.
	assert.Empty(t, payload.Tools)
	assert.False(t, payload.HasMore)
	assert.NotContains(t, out, `"has_more"`)
}

func TestSearchTools_ScopeFiltersCorpus(t *testing.T) {
	view := newFakeRegistryView(
		ftool("mcp_lightpanda_goto", "Browser navigation description.", simpleSchema),
		ftool("mcp_fixture_lookup", "Fixture lookup description.", simpleSchema),
	)
	cfg := enabledCfg()
	cfg.SearchResultBudgetBytes = ampleResultBudget
	set := Finalize(cfg, DeriveCandidates(view, cfg), ResolvedSummaries{}, nil)
	require.NotNil(t, set)
	require.True(t, set.IsDeferred("mcp_lightpanda_goto"))
	require.True(t, set.IsDeferred("mcp_fixture_lookup"))
	tool := NewSearchTool(set, NewLexicalSearcher(), cfg, cfg.GetSearchResultBudgetBytes())

	// Main sees both names: the lightpanda fixture is a current wiki
	// exclusion but is not protected, so it stays deferrable.
	require.True(t, set.IsEligible("mcp_lightpanda_goto", requeststate.ScopeMain))
	out, err := tool.Call(t.Context(), `{"query":"mcp_lightpanda_goto"}`)
	require.NoError(t, err)
	payload := decodeSearchOut(t, out)
	require.True(t, payload.OK)
	assert.Equal(t, []string{"mcp_lightpanda_goto"}, toolNames(payload))

	// Wiki scope excludes the name from eligibility and corpus. The
	// exact-name query is therefore not an exact-name hit; lexical search
	// may still surface a neighbor through a shared name token, but never
	// the excluded name.
	wikiCtx := requeststate.WithToolScope(t.Context(), requeststate.ScopeWiki)
	require.False(t, set.IsEligible("mcp_lightpanda_goto", requeststate.ScopeWiki))
	out, err = tool.Call(wikiCtx, `{"query":"mcp_lightpanda_goto"}`)
	require.NoError(t, err)
	payload = decodeSearchOut(t, out)
	require.True(t, payload.OK)
	assert.NotContains(t, toolNames(payload), "mcp_lightpanda_goto")

	// A browser-only query finds nothing on the wiki corpus.
	out, err = tool.Call(wikiCtx, `{"query":"browser navigation"}`)
	require.NoError(t, err)
	payload = decodeSearchOut(t, out)
	require.True(t, payload.OK)
	assert.Empty(t, payload.Tools)
	assert.Equal(t, searchMsgNoMatch, payload.Message)

	// The eligible neighbor stays searchable on the wiki scope.
	out, err = tool.Call(wikiCtx, `{"query":"fixture"}`)
	require.NoError(t, err)
	payload = decodeSearchOut(t, out)
	require.True(t, payload.OK)
	assert.Equal(t, []string{"mcp_fixture_lookup"}, toolNames(payload))
}

// TestSearchTools_NativeShellDeferralAndScopeExclusion pins the native shell
// discovery contract: the tools stay eager unless explicitly listed in
// extra_deferred, are searchable on Main when deferred, and are absent from
// Wiki and Summarization eligibility and corpus.
func TestSearchTools_NativeShellDeferralAndScopeExclusion(t *testing.T) {
	native := []string{"execute_command", "shell_info"}
	viewTools := []fakeTool{
		ftool("execute_command", "Run a shell command.", simpleSchema),
		ftool("shell_info", "Report shell runtime status.", simpleSchema),
		ftool("mcp_fixture_lookup", "Fixture lookup description.", simpleSchema),
	}

	t.Run("eager by default", func(t *testing.T) {
		cfg := enabledCfg()
		cfg.SearchResultBudgetBytes = ampleResultBudget
		set := Finalize(cfg, DeriveCandidates(newFakeRegistryView(viewTools...), cfg), ResolvedSummaries{}, nil)
		require.NotNil(t, set)
		tool := NewSearchTool(set, NewLexicalSearcher(), cfg, cfg.GetSearchResultBudgetBytes())
		for _, name := range native {
			assert.False(t, set.IsDeferred(name), "%s must stay eager without extra_deferred", name)
			out, err := tool.Call(t.Context(), fmt.Sprintf(`{"query":%q}`, name))
			require.NoError(t, err)
			payload := decodeSearchOut(t, out)
			require.True(t, payload.OK)
			assert.NotContains(t, toolNames(payload), name)
		}
	})

	t.Run("extra_deferred exposes on Main and restricted scopes deny", func(t *testing.T) {
		cfg := enabledCfg()
		cfg.SearchResultBudgetBytes = ampleResultBudget
		cfg.ExtraDeferred = append([]string(nil), native...)
		set := Finalize(cfg, DeriveCandidates(newFakeRegistryView(viewTools...), cfg), ResolvedSummaries{}, nil)
		require.NotNil(t, set)
		tool := NewSearchTool(set, NewLexicalSearcher(), cfg, cfg.GetSearchResultBudgetBytes())
		for _, name := range native {
			require.True(t, set.IsDeferred(name))
			require.True(t, set.IsEligible(name, requeststate.ScopeMain))
		}

		out, err := tool.Call(t.Context(), `{"query":"execute_command"}`)
		require.NoError(t, err)
		payload := decodeSearchOut(t, out)
		require.True(t, payload.OK)
		assert.Equal(t, []string{"execute_command"}, toolNames(payload))

		out, err = tool.Call(t.Context(), `{"query":"shell_info"}`)
		require.NoError(t, err)
		payload = decodeSearchOut(t, out)
		require.True(t, payload.OK)
		assert.Equal(t, []string{"shell_info"}, toolNames(payload))

		for _, tc := range []struct {
			name  string
			scope requeststate.ToolScope
		}{
			{name: "wiki", scope: requeststate.ScopeWiki},
			{name: "summarization", scope: requeststate.ScopeSummarization},
		} {
			t.Run(tc.name, func(t *testing.T) {
				ctx := requeststate.WithToolScope(t.Context(), tc.scope)
				for _, name := range native {
					assert.False(t, set.IsEligible(name, tc.scope))
					out, err := tool.Call(ctx, fmt.Sprintf(`{"query":%q}`, name))
					require.NoError(t, err)
					payload := decodeSearchOut(t, out)
					require.True(t, payload.OK)
					assert.NotContains(t, toolNames(payload), name)
				}
				out, err := tool.Call(ctx, `{"query":"fixture lookup"}`)
				require.NoError(t, err)
				payload := decodeSearchOut(t, out)
				require.True(t, payload.OK)
				assert.Equal(t, []string{"mcp_fixture_lookup"}, toolNames(payload))
			})
		}
	})
}

// nativeBridgeExecSpy records call_tool dispatches; guarded scenarios must
// leave it empty.
type nativeBridgeExecSpy struct {
	calls []string
}

func (s *nativeBridgeExecSpy) ProcessToolCall(_ context.Context, tc llms.ToolCall) (any, error) {
	s.calls = append(s.calls, tc.FunctionCall.Name)
	return "{}", nil
}

// nativeBridgeResolver marks the fixture registry names as resolvable.
type nativeBridgeResolver map[string]bool

func (r nativeBridgeResolver) Resolve(name string) bool { return r[name] }

func nativeCallToolArgs(t *testing.T, name string) string {
	t.Helper()
	data, err := json.Marshal(map[string]string{
		"name":           name,
		"arguments_json": "{}",
	})
	require.NoError(t, err)
	return string(data)
}

// TestCallToolNativeShellDenialPrecedesDispatch pins the call_tool boundary
// for native shell tools: restricted scopes return EXCLUDED_ON_SURFACE
// before dispatch with zero executor invocations, while Main dispatches a
// deferred native tool normally.
func TestCallToolNativeShellDenialPrecedesDispatch(t *testing.T) {
	cfg := enabledCfg()
	cfg.ExtraDeferred = []string{"execute_command", "shell_info"}
	view := newFakeRegistryView(
		ftool("execute_command", "Run a shell command.", simpleSchema),
		ftool("shell_info", "Report shell runtime status.", simpleSchema),
	)
	set := Finalize(cfg, DeriveCandidates(view, cfg), ResolvedSummaries{}, nil)
	require.NotNil(t, set)
	spy := &nativeBridgeExecSpy{}
	bridge := NewCallTool(set, spy, nativeBridgeResolver{
		"execute_command": true,
		"shell_info":      true,
	})

	for _, tc := range []struct {
		name  string
		scope requeststate.ToolScope
	}{
		{name: "wiki", scope: requeststate.ScopeWiki},
		{name: "summarization", scope: requeststate.ScopeSummarization},
	} {
		for _, target := range []string{"execute_command", "shell_info"} {
			t.Run(fmt.Sprintf("%s/%s", tc.name, target), func(t *testing.T) {
				ctx := requeststate.WithToolScope(t.Context(), tc.scope)
				out, err := bridge.Call(ctx, nativeCallToolArgs(t, target))
				require.NoError(t, err)
				var env struct {
					OK    bool   `json:"ok"`
					Tool  string `json:"tool"`
					Error struct {
						Code string `json:"code"`
					} `json:"error"`
				}
				require.NoError(t, json.Unmarshal([]byte(out), &env))
				assert.False(t, env.OK)
				assert.Equal(t, target, env.Tool)
				assert.Equal(t, callErrorCodeExcluded, env.Error.Code)
				require.Empty(t, spy.calls, "the excluded native target must never dispatch")
			})
		}
	}

	out, err := bridge.Call(t.Context(), nativeCallToolArgs(t, "execute_command"))
	require.NoError(t, err)
	var env struct {
		OK bool `json:"ok"`
	}
	require.NoError(t, json.Unmarshal([]byte(out), &env))
	assert.True(t, env.OK, "Main keeps access to a deferred native shell tool")
	require.Equal(t, []string{"execute_command"}, spy.calls)
}

// scopeMissDebugMessage is the exact Debug text both toolsearch
// scope-resolution sites emit when the context carries no tool-scope marker.
const scopeMissDebugMessage = "no tool-scope marker on the context; falling back to the main surface"

// captureToolSearchLogs swaps the logging singleton's sugared logger for an
// observer, restored on cleanup. The tools' Call builds its logger from the
// singleton, so only this swap captures Call-site output; tests using it
// must not run in parallel.
func captureToolSearchLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, logs := observer.New(zapcore.DebugLevel)
	g := logging.GetLogger()
	orig := g.SugaredLogger
	g.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() { g.SugaredLogger = orig })
	return logs
}

// scopeMissDebugEntries collects the scope-miss Debug entries emitted so far.
func scopeMissDebugEntries(logs *observer.ObservedLogs) []observer.LoggedEntry {
	return logs.FilterMessage(scopeMissDebugMessage).FilterLevelExact(zapcore.DebugLevel).All()
}

// TestSearchToolsScopeMissLogsDebugFallback pins the scope-miss
// observability line: a marker-less call emits exactly one Debug entry and
// answers identically to a Main-bound call; a bound marker emits none. No
// t.Parallel: the observer swaps the logging singleton.
func TestSearchToolsScopeMissLogsDebugFallback(t *testing.T) {
	logs := captureToolSearchLogs(t)
	set := finalizeSearchSet(t, alphaCorpus(3)...)
	tool := NewSearchTool(set, NewLexicalSearcher(), enabledCfg(), ampleResultBudget)

	outMiss, err := tool.Call(t.Context(), `{"query":"alpha"}`)
	require.NoError(t, err)

	entries := scopeMissDebugEntries(logs)
	require.Len(t, entries, 1, "a marker-less call must emit exactly one scope-miss Debug entry")
	fields := entries[0].ContextMap()
	assert.Equal(t, "toolsearch", fields["component"])
	assert.Equal(t, "search_tools", fields["tool"])
	assert.Equal(t, "main", fields["scope"])

	outBound, err := tool.Call(requeststate.WithToolScope(t.Context(), requeststate.ScopeMain), `{"query":"alpha"}`)
	require.NoError(t, err)
	assert.Equal(t, outMiss, outBound, "the permissive fallback must not change the response")

	assert.Len(t, scopeMissDebugEntries(logs), 1, "a bound marker must emit no further scope-miss Debug entries")
}
