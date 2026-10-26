package toolsearch

import (
	"math"
	"testing"

	"github.com/stretchr/testify/assert"
	"golang.org/x/text/cases"
)

func TestSearcherExactNameShortCircuit(t *testing.T) {
	docs := []ToolDoc{
		{Name: "mcp_foo", Description: "foo tool"},
		{Name: "mcp_foo_bar", Description: "foo bar tool"},
	}
	searcher := NewLexicalSearcher()

	assert.Equal(t, []string{"mcp_foo"}, searcher.Search("mcp_foo", docs, 5))
	assert.Equal(t, []string{"mcp_foo"}, searcher.Search("  mcp_foo  ", docs, 5))

	// The exact-name shortcut is case-sensitive: "MCP_Foo" falls through
	// to token ranking, which finds both tools instead of only one.
	got := searcher.Search("MCP_Foo", docs, 5)
	assert.Len(t, got, 2)
}

func TestSearcherTokenization(t *testing.T) {
	docs := []ToolDoc{
		{Name: "get_file_content", Description: "retrieve content"},
		{Name: "get-file-content", Description: "retrieve content"},
		{Name: "getFileContent", Description: "retrieve content"},
		{Name: "ParseHTTPResponse", Description: "parse response"},
		{Name: "parse_HTTP_response", Description: "parse response"},
		{Name: "exec.cmd.run", Description: "run command"},
	}
	searcher := NewLexicalSearcher()

	// The same words spelled with underscores, hyphens, or camelCase all
	// produce the same folded tokens.
	assert.ElementsMatch(t,
		[]string{"get_file_content", "get-file-content", "getFileContent"},
		searcher.Search("GetFileContent", docs, 10))

	// Acronym-to-word boundaries split before folding.
	assert.ElementsMatch(t,
		[]string{"ParseHTTPResponse", "parse_HTTP_response"},
		searcher.Search("http response", docs, 10))

	// Punctuation separates tokens just like whitespace.
	assert.Equal(t, []string{"exec.cmd.run"}, searcher.Search("exec cmd run", docs, 10))

	caser := cases.Fold()
	assert.Equal(t, []string{"get", "file", "content"}, tokenize(caser, "get_file_content"))
	assert.Equal(t, []string{"parse", "http", "response"}, tokenize(caser, "ParseHTTPResponse"))
	assert.Equal(t, []string{"xml", "http", "request"}, tokenize(caser, "XMLHttpRequest"))
}

func TestSearcherUnicodeCaseFolding(t *testing.T) {
	docs := []ToolDoc{
		{Name: "найти_файл", Description: "поиск файла"},
		{Name: "CAFÉ_menu", Description: "list café items"},
		{Name: "日本語検索", Description: "日本語のツールを検索する"},
	}
	searcher := NewLexicalSearcher()

	// Cyrillic upper and lower case fold to the same token.
	assert.Equal(t, []string{"найти_файл"}, searcher.Search("НАЙТИ ФАЙЛ", docs, 10))

	// Latin-1 diacritics fold, but accents are not stripped: "cafe" and
	// "café" stay different tokens.
	assert.Equal(t, []string{"CAFÉ_menu"}, searcher.Search("café menu", docs, 10))
	assert.Empty(t, searcher.Search("cafe", docs, 10))

	// Eszett folds to double s, matching STRASSE.
	strasse := []ToolDoc{{Name: "STRASSE_scan", Description: ""}}
	assert.Equal(t, []string{"STRASSE_scan"}, searcher.Search("straße scan", strasse, 10))

	// CJK text passes through unsplit: the whole string is one token, so a
	// leading fragment is a prefix match while a middle fragment matches
	// nothing at all.
	assert.Equal(t, []string{"日本語検索"}, searcher.Search("日本語", docs, 10))
	assert.Empty(t, searcher.Search("本語", docs, 10))
}

func TestSearcherPrefixQualification(t *testing.T) {
	docs := []ToolDoc{
		{Name: "send_message", Description: ""},
		{Name: "alpha_tool", Description: "searching helper"},
		{Name: "other_tool", Description: ""},
	}
	searcher := NewLexicalSearcher()

	assert.Equal(t, []string{"send_message"}, searcher.Search("se", docs, 10))
	assert.Empty(t, searcher.Search("s", docs, 10))
	// A description token is never reached by prefix matching.
	assert.Empty(t, searcher.Search("sear", docs, 10))
	// A query token longer than every name token cannot be a prefix.
	assert.Empty(t, searcher.Search("senders", docs, 10))
}

func TestSearcherPrefixExpansionScores(t *testing.T) {
	// "dire" is an exact token of dire_report and a prefix of the name
	// tokens directories and direquests. The prefix-only candidates carry
	// real scores: within their group they rank by score, not byte order
	// (z before a), and the whole group stays behind the exact match.
	docs := []ToolDoc{
		{Name: "dire_report", Description: ""},
		{Name: "a_directories", Description: "deep tree listing archive"},
		{Name: "z_direquests", Description: ""},
	}
	assert.Equal(t,
		[]string{"dire_report", "z_direquests", "a_directories"},
		NewLexicalSearcher().Search("dire", docs, 10))
}

func TestSearcherExactOverlapOutranksPrefixOnly(t *testing.T) {
	// filetools is shorter and wins on raw BM25, but get_file holds an
	// exact token overlap, which outranks the whole prefix-only group.
	docs := []ToolDoc{
		{Name: "get_file", Description: "archive of many unrelated words making this document long"},
		{Name: "filetools", Description: ""},
	}
	assert.Equal(t,
		[]string{"get_file", "filetools"},
		NewLexicalSearcher().Search("file", docs, 10))
}

func TestSearcherDeterministicTies(t *testing.T) {
	docs := []ToolDoc{
		{Name: "b_tool", Description: "shared"},
		{Name: "a_tool", Description: "shared"},
		{Name: "Tool_A", Description: "same words"},
		{Name: "tool_a", Description: "same words"},
	}
	searcher := NewLexicalSearcher()

	// a_tool and b_tool tie, as do the fold-colliding Tool_A/tool_a pair:
	// ties break by exact registry-name byte order, and distinct names are
	// never deduplicated.
	expected := []string{"a_tool", "b_tool", "Tool_A", "tool_a"}
	assert.Equal(t, expected, searcher.Search("tool", docs, 10))
	assert.Equal(t, expected, searcher.Search("tool", docs, 10))

	// Input order must not leak into the output.
	shuffled := []ToolDoc{docs[3], docs[1], docs[2], docs[0]}
	assert.Equal(t, expected, searcher.Search("tool", shuffled, 10))
}

func TestSearcherNearNeighbors(t *testing.T) {
	docs := []ToolDoc{
		{Name: "mcp_fs_search_files", Description: ""},
		{Name: "mcp_fs_search_dirs", Description: ""},
	}
	// Byte order would put dirs first; matching both query tokens puts
	// files first.
	assert.Equal(t,
		[]string{"mcp_fs_search_files", "mcp_fs_search_dirs"},
		NewLexicalSearcher().Search("search files", docs, 10))
}

func TestSearcherThinDescriptions(t *testing.T) {
	// Tools with empty descriptions stay findable through their name and
	// parameter tokens.
	docs := []ToolDoc{
		{Name: "file_adapter", Description: "", ParamNames: []string{"path", "mode"}},
		{Name: "unrelated_thing", Description: ""},
	}
	searcher := NewLexicalSearcher()

	assert.Equal(t, []string{"file_adapter"}, searcher.Search("path", docs, 10))
	assert.Equal(t, []string{"file_adapter"}, searcher.Search("file", docs, 10))
}

func TestSearcherZeroOverlapReturnsEmpty(t *testing.T) {
	docs := []ToolDoc{
		{Name: "alpha_tool", Description: "first"},
		{Name: "beta_tool", Description: "second"},
		{Name: "gamma_tool", Description: "third"},
	}
	searcher := NewLexicalSearcher()

	assert.Empty(t, searcher.Search("zebra", docs, 10))
	assert.Empty(t, searcher.Search("", docs, 10))
	assert.Empty(t, searcher.Search("   ", docs, 10))
	assert.Empty(t, searcher.Search("tool", nil, 10))
	assert.Empty(t, searcher.Search("tool", docs, 0))
}

func TestSearcherParamAndActionMatches(t *testing.T) {
	docs := []ToolDoc{
		{Name: "exec_sql", Description: "", ParamNames: []string{"statement"}},
		{Name: "cron_helper", Description: "run scheduled actions"},
	}
	searcher := NewLexicalSearcher()

	assert.Equal(t, []string{"exec_sql"}, searcher.Search("statement", docs, 10))
	assert.Equal(t, []string{"cron_helper"}, searcher.Search("scheduled", docs, 10))
}

func TestSearcherLimitTruncates(t *testing.T) {
	docs := []ToolDoc{
		{Name: "read_file", Description: "read a file"},
		{Name: "write_file", Description: "write a file"},
		{Name: "file_utils", Description: "file helpers"},
	}
	searcher := NewLexicalSearcher()

	full := searcher.Search("file", docs, 10)
	assert.Len(t, full, 3)
	assert.Equal(t, full[:2], searcher.Search("file", docs, 2))
}

func TestSearcherBM25ParamsPinned(t *testing.T) {
	// k1 and b are contract constants. The expected score is recomputed
	// here from the formula with literal 1.5 and 0.75, so any drift in
	// bm25K1 or bm25B changes the engine's result and fails this pin.
	const numDocs = 3
	const avgdl = 4.0
	docFreq := map[string]int{"file": 1}
	terms := []string{"file", "absent"}

	expected := func(tf, docLen int) float64 {
		idf := math.Log(1 + (float64(numDocs)-1+0.5)/(1+0.5))
		norm := 1 - 0.75 + 0.75*float64(docLen)/avgdl
		return idf * (float64(tf) * (1.5 + 1)) / (float64(tf) + 1.5*norm)
	}

	// High term frequency in a short document, and a low one in a long
	// document, so k1's saturation and b's length normalization both
	// shape the two scores differently. The absent term stays at tf 0.
	highTF := &docTokens{
		name:   "read_file",
		stream: make([]string, 4),
		tf:     map[string]int{"file": 2},
	}
	assert.InDelta(t, expected(2, 4), bm25(highTF, terms, docFreq, avgdl, numDocs), 1e-12)

	lowTF := &docTokens{
		name:   "file_archive_extra_words",
		stream: make([]string, 10),
		tf:     map[string]int{"file": 1},
	}
	assert.InDelta(t, expected(1, 10), bm25(lowTF, terms, docFreq, avgdl, numDocs), 1e-12)
}

func TestCollectParamNamesOneOfMembers(t *testing.T) {
	parameters := map[string]any{
		"type": "object",
		"oneOf": []any{
			map[string]any{
				"type":       "object",
				"properties": map[string]any{"destination": map[string]any{"type": "string"}},
				"required":   []any{"destination"},
			},
			map[string]any{"type": "null"},
		},
	}

	// The object member's property and required entries are collected; the
	// null member contributes nothing.
	assert.Equal(t,
		[]string{"destination", "destination"},
		NewToolDoc("either_shape", "", parameters).ParamNames)
}

func TestCollectParamNamesDefsContainers(t *testing.T) {
	parameters := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"plain": map[string]any{"type": "string"},
		},
		"$defs": map[string]any{
			"alpha_shape": map[string]any{
				"type":     "object",
				"required": []any{"alpha_field"},
			},
			"zeta_shape": map[string]any{
				"type":       "object",
				"properties": map[string]any{"zeta_field": map[string]any{"type": "string"}},
				"required":   []any{"zeta_field"},
			},
			"broken": "not a schema",
		},
		"definitions": map[string]any{
			"mid_shape": map[string]any{
				"type":       "object",
				"properties": map[string]any{"mid_field": map[string]any{"type": "integer"}},
			},
		},
	}

	// $defs is walked before definitions, each container's keys in sorted
	// order; container keys themselves are never collected, and a value
	// that is not a schema map is skipped.
	assert.Equal(t, []string{
		"plain",
		"alpha_field",
		"zeta_field", "zeta_field",
		"mid_field",
	}, NewToolDoc("shaped_tool", "", parameters).ParamNames)

	// Two independent walks of the same maps must agree: definition keys
	// follow sorted order, never Go map iteration order.
	assert.Equal(t,
		NewToolDoc("shaped_tool", "", parameters).ParamNames,
		NewToolDoc("shaped_tool", "", parameters).ParamNames)
}

func TestCollectParamNamesRequiredStringSlice(t *testing.T) {
	// Structured schemas assembled in Go carry required as []string rather
	// than the []any that JSON decoding produces; both shapes index.
	parameters := map[string]any{
		"type":       "object",
		"properties": map[string]any{"shape": map[string]any{"type": "string"}},
		"required":   []string{"shape", "extra_field"},
	}

	doc := NewToolDoc("structured_tool", "", parameters)
	assert.Equal(t, []string{"shape", "shape", "extra_field"}, doc.ParamNames)

	// An empty []string required stays a no-op.
	assert.Empty(t, NewToolDoc("empty_required", "", map[string]any{
		"type":     "object",
		"required": []string{},
	}).ParamNames)
}

func TestNewToolDocRecursiveCollection(t *testing.T) {
	parameters := map[string]any{
		"type": "object",
		"properties": map[string]any{
			"mode": map[string]any{
				"anyOf": []any{
					map[string]any{
						"type":       "object",
						"properties": map[string]any{"literal": map[string]any{"type": "string"}},
					},
					map[string]any{"type": "number"},
				},
			},
			"options": map[string]any{
				"type": "object",
				"properties": map[string]any{
					"filters": map[string]any{
						"type":       "object",
						"properties": map[string]any{"field": map[string]any{"type": "string"}},
						"required":   []any{"field"},
					},
					"limit": map[string]any{"type": "integer"},
				},
				"required": []any{"limit"},
			},
			"query": map[string]any{"type": "string"},
			"source": map[string]any{
				"oneOf": []any{
					map[string]any{
						"type":       "object",
						"properties": map[string]any{"uri": map[string]any{"type": "string"}},
					},
					map[string]any{"type": "string"},
				},
			},
			"tags": map[string]any{
				"type": "array",
				"items": map[string]any{
					"type":       "object",
					"properties": map[string]any{"name": map[string]any{"type": "string"}},
					"required":   []any{"name"},
				},
			},
		},
		"$defs": map[string]any{
			"shape": map[string]any{
				"type":       "object",
				"properties": map[string]any{"facet": map[string]any{"type": "string"}},
			},
		},
		"required": []string{"query", "options"},
	}

	doc := NewToolDoc("search_things", "search everything", parameters)
	assert.Equal(t, "search_things", doc.Name)
	assert.Equal(t, "search everything", doc.Description)
	// Property keys are visited sorted at each level, depth-first, with a
	// level's required names after its properties, its items after that,
	// its anyOf/allOf/oneOf members after those, and its $defs and
	// definitions subschemas last in sorted key order, so the collection
	// order never depends on map iteration.
	assert.Equal(t, []string{
		"mode", "literal",
		"options", "filters", "field", "field", "limit", "limit",
		"query",
		"source", "uri",
		"tags", "name", "name",
		"query", "options",
		"facet",
	}, doc.ParamNames)

	assert.Empty(t, NewToolDoc("bare", "", nil).ParamNames)
}
