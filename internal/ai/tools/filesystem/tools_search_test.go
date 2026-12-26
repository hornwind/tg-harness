package filesystem

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"path/filepath"
	"strings"
	"testing"

	"github.com/prometheus/client_golang/prometheus"
	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
)

func newSearchToolTestService(t *testing.T) (string, *Service) {
	t.Helper()
	base := t.TempDir()
	service := NewService([]string{base})
	require.Len(t, service.AllowedDirectories(), 1)
	return service.AllowedDirectories()[0], service
}

func searchToolTestByName(t *testing.T, service *Service) map[string]Tool {
	t.Helper()
	tools := NewSearchTools(service)
	byName := make(map[string]Tool, len(tools))
	for _, tool := range tools {
		byName[tool.Name()] = tool
	}
	return byName
}

func searchToolTestJSON(t *testing.T, value any) string {
	t.Helper()
	data, err := json.Marshal(value)
	require.NoError(t, err)
	return string(data)
}

func searchToolTestKeys(values map[string]any) []string {
	keys := make([]string, 0, len(values))
	for key := range values {
		keys = append(keys, key)
	}
	return keys
}

func searchToolTestChatContext(t *testing.T, chatID int64) context.Context {
	t.Helper()
	return requeststate.SetRequestIDInContext(context.Background(), requeststate.GenerateRequestID(chatID))
}

func searchToolTestTupleValue(tool, chatLabel, result string) float64 {
	return testutil.ToFloat64(metrics.ToolCallsTotal.WithLabelValues(chatLabel, tool, result))
}

func searchToolTestSumForTool(t *testing.T, tool string) float64 {
	t.Helper()
	families, err := prometheus.DefaultGatherer.Gather()
	require.NoError(t, err)
	var sum float64
	for _, family := range families {
		if family.GetName() != "tool_calls_total" {
			continue
		}
		for _, metric := range family.GetMetric() {
			for _, label := range metric.GetLabel() {
				if label.GetName() == "tool" && label.GetValue() == tool {
					sum += metric.GetCounter().GetValue()
				}
			}
		}
	}
	return sum
}

func TestNewSearchToolsContract(t *testing.T) {
	_, service := newSearchToolTestService(t)
	tools := NewSearchTools(service)
	require.Len(t, tools, 2)

	byName := make(map[string]Tool, len(tools))
	for _, tool := range tools {
		byName[tool.Name()] = tool
		assert.False(t, tool.HasRequestScopedState(), "%s must be stateless", tool.Name())
		assert.NotEmpty(t, tool.Description())
	}
	require.Len(t, byName, 2)

	searchFiles, ok := byName["search_files"]
	require.True(t, ok)
	searchContent, ok := byName["search_files_content"]
	require.True(t, ok)

	searchFilesDescription := searchFiles.Description()
	assert.Contains(t, searchFilesDescription, "allowed directories")
	assert.Contains(t, searchFilesDescription, "directory")
	assert.Contains(t, searchFilesDescription, "case-insensitively")
	assert.Contains(t, searchFilesDescription, "excludePatterns")
	assert.Contains(t, searchFilesDescription, "min_bytes")
	assert.Contains(t, searchFilesDescription, "max_bytes")
	assert.Contains(t, searchFilesDescription, "No matches found")

	contentDescription := searchContent.Description()
	assert.Contains(t, contentDescription, "directory")
	assert.Contains(t, contentDescription, "allowed directories")
	assert.Contains(t, contentDescription, "is_regex")
	assert.Contains(t, contentDescription, "case-insensitively")
	assert.Contains(t, contentDescription, "BOM")
	assert.Contains(t, contentDescription, "No matches found in the files content.")
	assert.Contains(t, contentDescription, "single-file paths are rejected")

	t.Run("search_files schema", func(t *testing.T) {
		schema := searchFiles.GetOpenAISchema()
		assert.Equal(t, "function", schema.Type)
		require.NotNil(t, schema.Function)
		assert.Equal(t, "search_files", schema.Function.Name)
		assert.Equal(t, searchFiles.Description(), schema.Function.Description)

		params, ok := schema.Function.Parameters.(map[string]any)
		require.True(t, ok)
		assert.Equal(t, "object", params["type"])
		assert.ElementsMatch(t, []string{"path", "pattern"}, params["required"])

		properties, ok := params["properties"].(map[string]any)
		require.True(t, ok)
		assert.ElementsMatch(t, []string{"path", "pattern", "excludePatterns", "min_bytes", "max_bytes"}, searchToolTestKeys(properties))

		assert.Equal(t, "string", properties["path"].(map[string]any)["type"])
		assert.Equal(t, "string", properties["pattern"].(map[string]any)["type"])

		exclude := properties["excludePatterns"].(map[string]any)
		assert.Equal(t, "array", exclude["type"])
		assert.Equal(t, "string", exclude["items"].(map[string]any)["type"])
		assert.Equal(t, []string{}, exclude["default"])

		for _, name := range []string{"min_bytes", "max_bytes"} {
			property := properties[name].(map[string]any)
			assert.Equal(t, "integer", property["type"])
			assert.Equal(t, 0, property["minimum"])
		}
		_, hasRegex := properties["is_regex"]
		assert.False(t, hasRegex)

		_, err := json.Marshal(schema)
		assert.NoError(t, err)
	})

	t.Run("search_files_content schema", func(t *testing.T) {
		schema := searchContent.GetOpenAISchema()
		assert.Equal(t, "function", schema.Type)
		require.NotNil(t, schema.Function)
		assert.Equal(t, "search_files_content", schema.Function.Name)
		assert.Equal(t, searchContent.Description(), schema.Function.Description)

		params, ok := schema.Function.Parameters.(map[string]any)
		require.True(t, ok)
		assert.Equal(t, "object", params["type"])
		assert.ElementsMatch(t, []string{"path", "pattern", "query"}, params["required"])

		properties, ok := params["properties"].(map[string]any)
		require.True(t, ok)
		assert.ElementsMatch(t, []string{
			"path",
			"pattern",
			"query",
			"is_regex",
			"excludePatterns",
			"min_bytes",
			"max_bytes",
		}, searchToolTestKeys(properties))

		for _, name := range []string{"path", "pattern", "query"} {
			assert.Equal(t, "string", properties[name].(map[string]any)["type"])
		}
		isRegex := properties["is_regex"].(map[string]any)
		assert.Equal(t, "boolean", isRegex["type"])
		assert.Equal(t, false, isRegex["default"])

		exclude := properties["excludePatterns"].(map[string]any)
		assert.Equal(t, "array", exclude["type"])
		assert.Equal(t, "string", exclude["items"].(map[string]any)["type"])
		assert.Equal(t, []string{}, exclude["default"])

		for _, name := range []string{"min_bytes", "max_bytes"} {
			property := properties[name].(map[string]any)
			assert.Equal(t, "integer", property["type"])
			assert.Equal(t, 0, property["minimum"])
		}

		_, err := json.Marshal(schema)
		assert.NoError(t, err)
	})
}

func TestSearchToolsValidateParameters(t *testing.T) {
	_, service := newSearchToolTestService(t)
	tools := searchToolTestByName(t, service)
	searchFiles := tools["search_files"]
	searchContent := tools["search_files_content"]
	require.NotNil(t, searchFiles)
	require.NotNil(t, searchContent)

	t.Run("search_files invalid parameters", func(t *testing.T) {
		cases := []struct {
			name   string
			params map[string]any
			want   []string
		}{
			{
				name:   "nil map",
				params: nil,
				want:   []string{"search_files", "parameters cannot be nil"},
			},
			{
				name:   "missing path",
				params: map[string]any{"pattern": "*.txt"},
				want:   []string{`"path"`, "missing required parameter"},
			},
			{
				name:   "missing pattern",
				params: map[string]any{"path": "/tmp"},
				want:   []string{`"pattern"`, "missing required parameter"},
			},
			{
				name:   "path wrong type",
				params: map[string]any{"path": 12, "pattern": "*"},
				want:   []string{`"path"`, "must be a string", "int"},
			},
			{
				name:   "pattern wrong type",
				params: map[string]any{"path": "/tmp", "pattern": true},
				want:   []string{`"pattern"`, "must be a string", "bool"},
			},
			{
				name:   "excludePatterns wrong type",
				params: map[string]any{"path": "/tmp", "pattern": "*", "excludePatterns": "node_modules"},
				want:   []string{`"excludePatterns"`, "array of strings", "string"},
			},
			{
				name:   "excludePatterns non-string element",
				params: map[string]any{"path": "/tmp", "pattern": "*", "excludePatterns": []any{"ok", 2}},
				want:   []string{`"excludePatterns"`, "index 1", "int", "strings"},
			},
			{
				name:   "negative min_bytes",
				params: map[string]any{"path": "/tmp", "pattern": "*", "min_bytes": -1},
				want:   []string{"min_bytes", "non-negative integer", "-1"},
			},
			{
				name:   "fractional min_bytes",
				params: map[string]any{"path": "/tmp", "pattern": "*", "min_bytes": 1.5},
				want:   []string{"min_bytes", "non-negative integer", "1.5", "whole number"},
			},
			{
				name:   "string min_bytes",
				params: map[string]any{"path": "/tmp", "pattern": "*", "min_bytes": "5"},
				want:   []string{"min_bytes", "non-negative integer", "string"},
			},
			{
				name:   "null min_bytes",
				params: map[string]any{"path": "/tmp", "pattern": "*", "min_bytes": nil},
				want:   []string{"min_bytes", "non-negative integer", "<nil>"},
			},
			{
				name:   "negative max_bytes",
				params: map[string]any{"path": "/tmp", "pattern": "*", "max_bytes": -2},
				want:   []string{"max_bytes", "non-negative integer", "-2"},
			},
			{
				name:   "fractional max_bytes",
				params: map[string]any{"path": "/tmp", "pattern": "*", "max_bytes": 2.25},
				want:   []string{"max_bytes", "non-negative integer", "2.25"},
			},
			{
				name:   "invalid include glob",
				params: map[string]any{"path": "/tmp", "pattern": "[bad"},
				want:   []string{`"pattern"`, "[bad", "invalid glob pattern", "fix"},
			},
			{
				name:   "invalid exclude glob",
				params: map[string]any{"path": "/tmp", "pattern": "*", "excludePatterns": []any{"{bad"}},
				want:   []string{"excludePatterns[0]", "{bad", "invalid glob pattern", "fix"},
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				err := searchFiles.ValidateParameters(tc.params)
				require.Error(t, err)
				for _, substr := range tc.want {
					assert.Contains(t, err.Error(), substr)
				}

				_, callErr := searchFiles.Call(context.Background(), searchToolTestJSON(t, tc.params))
				require.Error(t, callErr)
				assert.Contains(t, callErr.Error(), "search_files")
			})
		}
	})

	t.Run("search_files_content invalid parameters", func(t *testing.T) {
		cases := []struct {
			name   string
			params map[string]any
			want   []string
		}{
			{
				name:   "nil map",
				params: nil,
				want:   []string{"search_files_content", "parameters cannot be nil"},
			},
			{
				name:   "missing path",
				params: map[string]any{"pattern": "*", "query": "x"},
				want:   []string{`"path"`, "missing required parameter"},
			},
			{
				name:   "missing pattern",
				params: map[string]any{"path": "/tmp", "query": "x"},
				want:   []string{`"pattern"`, "missing required parameter"},
			},
			{
				name:   "missing query",
				params: map[string]any{"path": "/tmp", "pattern": "*"},
				want:   []string{`"query"`, "missing required parameter"},
			},
			{
				name:   "path wrong type",
				params: map[string]any{"path": 1, "pattern": "*", "query": "x"},
				want:   []string{`"path"`, "must be a string", "int"},
			},
			{
				name:   "pattern wrong type",
				params: map[string]any{"path": "/tmp", "pattern": false, "query": "x"},
				want:   []string{`"pattern"`, "must be a string", "bool"},
			},
			{
				name:   "query wrong type",
				params: map[string]any{"path": "/tmp", "pattern": "*", "query": 5},
				want:   []string{`"query"`, "must be a string", "int"},
			},
			{
				name:   "is_regex wrong type",
				params: map[string]any{"path": "/tmp", "pattern": "*", "query": "x", "is_regex": "yes"},
				want:   []string{"is_regex", "boolean", "string"},
			},
			{
				name:   "excludePatterns wrong type",
				params: map[string]any{"path": "/tmp", "pattern": "*", "query": "x", "excludePatterns": 3},
				want:   []string{`"excludePatterns"`, "array of strings", "int"},
			},
			{
				name:   "excludePatterns non-string element",
				params: map[string]any{"path": "/tmp", "pattern": "*", "query": "x", "excludePatterns": []any{1.0}},
				want:   []string{`"excludePatterns"`, "index 0", "float64", "strings"},
			},
			{
				name:   "negative min_bytes",
				params: map[string]any{"path": "/tmp", "pattern": "*", "query": "x", "min_bytes": -3},
				want:   []string{"min_bytes", "non-negative integer", "-3"},
			},
			{
				name:   "fractional max_bytes",
				params: map[string]any{"path": "/tmp", "pattern": "*", "query": "x", "max_bytes": 4.5},
				want:   []string{"max_bytes", "non-negative integer", "4.5"},
			},
			{
				name:   "invalid include glob",
				params: map[string]any{"path": "/tmp", "pattern": "[bad", "query": "x"},
				want:   []string{`"pattern"`, "[bad", "invalid glob pattern", "fix"},
			},
			{
				name:   "invalid exclude glob",
				params: map[string]any{"path": "/tmp", "pattern": "*", "query": "x", "excludePatterns": []any{"{bad"}},
				want:   []string{"excludePatterns[0]", "{bad", "invalid glob pattern", "fix"},
			},
			{
				name:   "invalid regex",
				params: map[string]any{"path": "/tmp", "pattern": "*", "query": "[", "is_regex": true},
				want:   []string{"query", "is_regex=true", "valid regular expression", "set is_regex to false"},
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				err := searchContent.ValidateParameters(tc.params)
				require.Error(t, err)
				for _, substr := range tc.want {
					assert.Contains(t, err.Error(), substr)
				}

				_, callErr := searchContent.Call(context.Background(), searchToolTestJSON(t, tc.params))
				require.Error(t, callErr)
				assert.Contains(t, callErr.Error(), "search_files_content")
			})
		}
	})

	t.Run("valid parameters accepted", func(t *testing.T) {
		validFiles := []map[string]any{
			{"path": "/tmp", "pattern": "*.txt"},
			{
				"path":            "/tmp",
				"pattern":         "**/*.{java,ts}",
				"excludePatterns": []string{"target/**", "node_modules"},
				"min_bytes":       int(0),
				"max_bytes":       float64(10),
			},
			{
				"path":            "/tmp",
				"pattern":         "*.txt",
				"excludePatterns": []any{"a", "b"},
				"min_bytes":       int64(5),
				"max_bytes":       0,
			},
		}
		for i, params := range validFiles {
			assert.NoError(t, searchFiles.ValidateParameters(params), "search_files valid case %d", i)
		}

		validContent := []map[string]any{
			{"path": "/tmp", "pattern": "*", "query": "needle"},
			{"path": "/tmp", "pattern": "*", "query": `[abc`, "is_regex": false},
			{"path": "/tmp", "pattern": "*", "query": `Watso\d*n`, "is_regex": true},
			{
				"path":            "/tmp",
				"pattern":         "*.txt",
				"query":           "x",
				"is_regex":        false,
				"excludePatterns": []any{"target/**"},
				"min_bytes":       float64(0),
				"max_bytes":       int(100),
			},
		}
		for i, params := range validContent {
			assert.NoError(t, searchContent.ValidateParameters(params), "search_files_content valid case %d", i)
		}
	})
}

func TestSearchToolsCallDelegation(t *testing.T) {
	t.Run("search_files returns matches", func(t *testing.T) {
		root, service := newSearchToolTestService(t)
		matchPath := filepath.Join(root, "test1.txt")
		fsTestWrite(t, matchPath, "content")
		fsTestWrite(t, filepath.Join(root, "test2.doc"), "content")
		tool := searchToolTestByName(t, service)["search_files"]

		input := searchToolTestJSON(t, map[string]any{"path": root, "pattern": "*.txt"})
		out, err := tool.Call(context.Background(), input)
		require.NoError(t, err)
		assert.Equal(t, matchPath, out)
	})

	t.Run("search_files_content returns matches", func(t *testing.T) {
		root, service := newSearchToolTestService(t)
		matchPath := filepath.Join(root, "match.txt")
		fsTestWrite(t, matchPath, "needle\n")
		tool := searchToolTestByName(t, service)["search_files_content"]

		input := searchToolTestJSON(t, map[string]any{
			"path":    root,
			"pattern": "*.txt",
			"query":   "needle",
		})
		out, err := tool.Call(context.Background(), input)
		require.NoError(t, err)
		assert.Equal(t, fmt.Sprintf("%s\n  1:0: needle\n\n", matchPath), out)
	})

	t.Run("no match succeeds with exact strings", func(t *testing.T) {
		root, service := newSearchToolTestService(t)
		fsTestWrite(t, filepath.Join(root, "other.txt"), "content\n")
		tools := searchToolTestByName(t, service)

		filesInput := searchToolTestJSON(t, map[string]any{"path": root, "pattern": "*.missing"})
		out, err := tools["search_files"].Call(context.Background(), filesInput)
		require.NoError(t, err)
		assert.Equal(t, "No matches found", out)

		contentInput := searchToolTestJSON(t, map[string]any{
			"path":    root,
			"pattern": "*.txt",
			"query":   "absent",
		})
		out, err = tools["search_files_content"].Call(context.Background(), contentInput)
		require.NoError(t, err)
		assert.Equal(t, "No matches found in the files content.", out)
	})

	t.Run("malformed JSON and null input", func(t *testing.T) {
		_, service := newSearchToolTestService(t)
		tools := searchToolTestByName(t, service)
		for _, tool := range []Tool{tools["search_files"], tools["search_files_content"]} {
			out, err := tool.Call(context.Background(), "{not json")
			require.Error(t, err)
			assert.Equal(t, "", out)
			assert.Contains(t, err.Error(), tool.Name())
			assert.Contains(t, err.Error(), "parse")
			assert.Contains(t, err.Error(), "JSON")
			assert.Contains(t, err.Error(), "schema")

			out, err = tool.Call(context.Background(), "null")
			require.Error(t, err)
			assert.Equal(t, "", out)
			assert.Contains(t, err.Error(), tool.Name())
			assert.Contains(t, err.Error(), "parameters cannot be nil")
		}
	})

	t.Run("missing and wrong parameters", func(t *testing.T) {
		root, service := newSearchToolTestService(t)
		tools := searchToolTestByName(t, service)

		out, err := tools["search_files"].Call(context.Background(), searchToolTestJSON(t, map[string]any{"path": root}))
		require.Error(t, err)
		assert.Equal(t, "", out)
		assert.Contains(t, err.Error(), `"pattern"`)
		assert.Contains(t, err.Error(), "missing required parameter")

		out, err = tools["search_files_content"].Call(context.Background(), searchToolTestJSON(t, map[string]any{
			"path":    root,
			"pattern": "*",
		}))
		require.Error(t, err)
		assert.Equal(t, "", out)
		assert.Contains(t, err.Error(), `"query"`)
		assert.Contains(t, err.Error(), "missing required parameter")

		out, err = tools["search_files"].Call(context.Background(), searchToolTestJSON(t, map[string]any{
			"path":    root,
			"pattern": 5,
		}))
		require.Error(t, err)
		assert.Equal(t, "", out)
		assert.Contains(t, err.Error(), `"pattern"`)
		assert.Contains(t, err.Error(), "must be a string")

		out, err = tools["search_files"].Call(context.Background(), searchToolTestJSON(t, map[string]any{
			"path":      root,
			"pattern":   "*",
			"min_bytes": -1,
		}))
		require.Error(t, err)
		assert.Equal(t, "", out)
		assert.Contains(t, err.Error(), "min_bytes")
		assert.Contains(t, err.Error(), "non-negative integer")
	})

	t.Run("invalid regex returns actionable error before scanning", func(t *testing.T) {
		root, service := newSearchToolTestService(t)
		fsTestWrite(t, filepath.Join(root, "file.txt"), "needle\n")
		tool := searchToolTestByName(t, service)["search_files_content"]

		input := searchToolTestJSON(t, map[string]any{
			"path":     root,
			"pattern":  "*.txt",
			"query":    "[",
			"is_regex": true,
		})
		out, err := tool.Call(context.Background(), input)
		require.Error(t, err)
		assert.Equal(t, "", out)
		assert.Contains(t, err.Error(), "query")
		assert.Contains(t, err.Error(), "is_regex=true")
		assert.Contains(t, err.Error(), "valid regular expression")
		assert.Contains(t, err.Error(), "set is_regex to false")
	})

	t.Run("literal query with regex metacharacters succeeds", func(t *testing.T) {
		root, service := newSearchToolTestService(t)
		filePath := filepath.Join(root, "file.txt")
		fsTestWrite(t, filePath, "value [1]\n")
		tool := searchToolTestByName(t, service)["search_files_content"]

		input := searchToolTestJSON(t, map[string]any{
			"path":    root,
			"pattern": "file.txt",
			"query":   "[1]",
		})
		out, err := tool.Call(context.Background(), input)
		require.NoError(t, err)
		assert.Equal(t, fmt.Sprintf("%s\n  1:6: value [1]\n\n", filePath), out)
	})

	t.Run("file path returns directory error", func(t *testing.T) {
		root, service := newSearchToolTestService(t)
		filePath := filepath.Join(root, "file.txt")
		fsTestWrite(t, filePath, "needle\n")
		tool := searchToolTestByName(t, service)["search_files_content"]

		input := searchToolTestJSON(t, map[string]any{
			"path":    filePath,
			"pattern": "*",
			"query":   "needle",
		})
		out, err := tool.Call(context.Background(), input)
		require.Error(t, err)
		assert.Equal(t, "", out)
		assert.Contains(t, err.Error(), filePath)
		assert.Contains(t, err.Error(), "directory is required")
	})
}

func TestSearchToolsMetrics(t *testing.T) {
	root, service := newSearchToolTestService(t)
	fsTestWrite(t, filepath.Join(root, "match.txt"), "needle\n")
	tools := searchToolTestByName(t, service)
	filesTool := tools["search_files"]
	contentTool := tools["search_files_content"]
	require.NotNil(t, filesTool)
	require.NotNil(t, contentTool)

	validFiles := searchToolTestJSON(t, map[string]any{"path": root, "pattern": "*.txt"})
	noMatchFiles := searchToolTestJSON(t, map[string]any{"path": root, "pattern": "*.none"})
	validContent := searchToolTestJSON(t, map[string]any{
		"path":    root,
		"pattern": "*.txt",
		"query":   "needle",
	})
	noMatchContent := searchToolTestJSON(t, map[string]any{
		"path":    root,
		"pattern": "*.txt",
		"query":   "absent",
	})
	invalidRegex := searchToolTestJSON(t, map[string]any{
		"path":     root,
		"pattern":  "*.txt",
		"query":    "[",
		"is_regex": true,
	})
	malformed := "{not json"

	labeledContext := searchToolTestChatContext(t, 987654)
	bareContext := context.Background()

	cases := []struct {
		name       string
		tool       Tool
		ctx        context.Context
		input      string
		chatLabel  string
		wantResult string
		wantErr    bool
	}{
		{
			name:       "search_files success",
			tool:       filesTool,
			ctx:        labeledContext,
			input:      validFiles,
			chatLabel:  "987654",
			wantResult: string(resultSuccess),
		},
		{
			name:       "search_files no match success",
			tool:       filesTool,
			ctx:        labeledContext,
			input:      noMatchFiles,
			chatLabel:  "987654",
			wantResult: string(resultSuccess),
		},
		{
			name:       "search_files malformed JSON error",
			tool:       filesTool,
			ctx:        labeledContext,
			input:      malformed,
			chatLabel:  "987654",
			wantResult: string(metrics.ToolResultError),
			wantErr:    true,
		},
		{
			name:       "search_files bare context success",
			tool:       filesTool,
			ctx:        bareContext,
			input:      validFiles,
			chatLabel:  "unknown",
			wantResult: string(resultSuccess),
		},
		{
			name:       "search_files bare context error",
			tool:       filesTool,
			ctx:        bareContext,
			input:      malformed,
			chatLabel:  "unknown",
			wantResult: string(metrics.ToolResultError),
			wantErr:    true,
		},
		{
			name:       "search_files_content success",
			tool:       contentTool,
			ctx:        labeledContext,
			input:      validContent,
			chatLabel:  "987654",
			wantResult: string(resultSuccess),
		},
		{
			name:       "search_files_content no match success",
			tool:       contentTool,
			ctx:        labeledContext,
			input:      noMatchContent,
			chatLabel:  "987654",
			wantResult: string(resultSuccess),
		},
		{
			name:       "search_files_content invalid regex error",
			tool:       contentTool,
			ctx:        labeledContext,
			input:      invalidRegex,
			chatLabel:  "987654",
			wantResult: string(metrics.ToolResultError),
			wantErr:    true,
		},
		{
			name:       "search_files_content bare context success",
			tool:       contentTool,
			ctx:        bareContext,
			input:      validContent,
			chatLabel:  "unknown",
			wantResult: string(resultSuccess),
		},
		{
			name:       "search_files_content bare context error",
			tool:       contentTool,
			ctx:        bareContext,
			input:      malformed,
			chatLabel:  "unknown",
			wantResult: string(metrics.ToolResultError),
			wantErr:    true,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			beforeTuple := searchToolTestTupleValue(tc.tool.Name(), tc.chatLabel, tc.wantResult)
			beforeTotal := searchToolTestSumForTool(t, tc.tool.Name())

			out, err := tc.tool.Call(tc.ctx, tc.input)
			if tc.wantErr {
				require.Error(t, err)
				assert.Equal(t, "", out)
			} else {
				require.NoError(t, err)
				assert.NotEmpty(t, out)
			}

			assert.Equal(t, beforeTuple+1, searchToolTestTupleValue(tc.tool.Name(), tc.chatLabel, tc.wantResult))
			assert.Equal(t, beforeTotal+1, searchToolTestSumForTool(t, tc.tool.Name()), "exactly one increment per invocation")
		})
	}
}

func TestSearchToolsDescriptionsMatchSchema(t *testing.T) {
	_, service := newSearchToolTestService(t)
	for _, tool := range NewSearchTools(service) {
		schema := tool.GetOpenAISchema()
		require.NotNil(t, schema.Function)
		assert.Equal(t, tool.Name(), schema.Function.Name)
		assert.Equal(t, tool.Description(), schema.Function.Description)
		assert.True(t, strings.Contains(schema.Function.Description, "directory"))
	}
}

func TestSearchToolsExactIntegerParsing(t *testing.T) {
	root, service := newSearchToolTestService(t)
	filePath := filepath.Join(root, "size.txt")
	fsTestWrite(t, filePath, "12345")
	tool := searchToolTestByName(t, service)["search_files"]
	require.NotNil(t, tool)
	pathJSON := searchToolTestJSON(t, root)

	t.Run("exact max int64 accepted", func(t *testing.T) {
		minInput := fmt.Sprintf(
			`{"path": %s, "pattern": "*.txt", "min_bytes": %d}`,
			pathJSON, int64(math.MaxInt64),
		)
		out, err := tool.Call(context.Background(), minInput)
		require.NoError(t, err)
		assert.Equal(t, "No matches found", out)

		maxInput := fmt.Sprintf(
			`{"path": %s, "pattern": "*.txt", "min_bytes": 0, "max_bytes": %d}`,
			pathJSON, int64(math.MaxInt64),
		)
		out, err = tool.Call(context.Background(), maxInput)
		require.NoError(t, err)
		assert.Equal(t, filePath, out)
	})

	t.Run("exact integral decimal and exponent accepted", func(t *testing.T) {
		input := fmt.Sprintf(
			`{"path": %s, "pattern": "*.txt", "min_bytes": 5.000, "max_bytes": 5e0}`,
			pathJSON,
		)
		out, err := tool.Call(context.Background(), input)
		require.NoError(t, err)
		assert.Equal(t, filePath, out)
	})

	t.Run("direct map json number validation", func(t *testing.T) {
		base := func(number json.Number) map[string]any {
			return map[string]any{
				"path":      root,
				"pattern":   "*.txt",
				"min_bytes": number,
			}
		}
		assert.NoError(t, tool.ValidateParameters(base(json.Number("9223372036854775807"))))
		assert.NoError(t, tool.ValidateParameters(base(json.Number("100.0"))))
		assert.Error(t, tool.ValidateParameters(base(json.Number("9223372036854775808"))))
		assert.Error(t, tool.ValidateParameters(base(json.Number("1.0000000000000001"))))
	})

	cases := []struct {
		name  string
		param string
		value string
		want  []string
	}{
		{
			name:  "overflow max int64 plus one",
			param: "min_bytes",
			value: "9223372036854775808",
			want:  []string{"min_bytes", "too large", "smaller non-negative integer"},
		},
		{
			name:  "overflow huge exponent",
			param: "max_bytes",
			value: "1e100",
			want:  []string{"max_bytes", "too large", "smaller non-negative integer"},
		},
		{
			name:  "precise fraction",
			param: "min_bytes",
			value: "1.0000000000000001",
			want:  []string{"min_bytes", "non-negative integer", "1.0000000000000001", "whole number without a fraction"},
		},
		{
			name:  "fraction",
			param: "max_bytes",
			value: "1.5",
			want:  []string{"max_bytes", "non-negative integer", "1.5", "whole number without a fraction"},
		},
		{
			name:  "tiny fraction exponent",
			param: "min_bytes",
			value: "1e-100",
			want:  []string{"min_bytes", "non-negative integer", "1e-100", "whole number without a fraction"},
		},
		{
			name:  "negative",
			param: "min_bytes",
			value: "-1",
			want:  []string{"min_bytes", "non-negative integer", "-1", "0 or a positive whole number"},
		},
		{
			name:  "negative overflow",
			param: "max_bytes",
			value: "-9223372036854775809",
			want:  []string{"max_bytes", "non-negative integer", "0 or a positive whole number"},
		},
		{
			name:  "string",
			param: "min_bytes",
			value: `"5"`,
			want:  []string{"min_bytes", "must be a non-negative integer", "got string", "JSON integer"},
		},
		{
			name:  "boolean",
			param: "max_bytes",
			value: "true",
			want:  []string{"max_bytes", "must be a non-negative integer", "got bool", "JSON integer"},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			input := fmt.Sprintf(
				`{"path": %s, "pattern": "*.txt", %q: %s}`,
				pathJSON, tc.param, tc.value,
			)
			out, err := tool.Call(context.Background(), input)
			require.Error(t, err)
			assert.Equal(t, "", out)
			for _, substr := range tc.want {
				assert.Contains(t, err.Error(), substr)
			}
		})
	}
}

func TestSearchToolsStrictJSONDecoding(t *testing.T) {
	root, service := newSearchToolTestService(t)
	fsTestWrite(t, filepath.Join(root, "file.txt"), "needle\n")
	tools := searchToolTestByName(t, service)
	valid := searchToolTestJSON(t, map[string]any{"path": root, "pattern": "*.txt"})

	t.Run("trailing whitespace accepted", func(t *testing.T) {
		out, err := tools["search_files"].Call(context.Background(), fmt.Sprintf("%s \n", valid))
		require.NoError(t, err)
		assert.Equal(t, filepath.Join(root, "file.txt"), out)
	})

	t.Run("trailing values and garbage rejected", func(t *testing.T) {
		inputs := []string{
			fmt.Sprintf(`%s {"extra": true}`, valid),
			fmt.Sprintf("%s trailing", valid),
			fmt.Sprintf("%s null", valid),
		}
		for _, tool := range []Tool{tools["search_files"], tools["search_files_content"]} {
			for _, input := range inputs {
				out, err := tool.Call(context.Background(), input)
				require.Error(t, err)
				assert.Equal(t, "", out)
				assert.Contains(t, err.Error(), tool.Name())
				assert.Contains(t, err.Error(), "parse")
				assert.Contains(t, err.Error(), "JSON")
				assert.Contains(t, err.Error(), "schema")
			}
		}
	})
}

func TestSearchToolsCanceledContextRecordsError(t *testing.T) {
	root, service := newSearchToolTestService(t)
	fsTestWrite(t, filepath.Join(root, "match.txt"), "needle\n")
	tools := searchToolTestByName(t, service)
	labeled := searchToolTestChatContext(t, 246810)
	ctx, cancel := context.WithCancel(labeled)
	cancel()

	cases := []struct {
		name  string
		tool  Tool
		input string
	}{
		{
			name:  "search_files",
			tool:  tools["search_files"],
			input: searchToolTestJSON(t, map[string]any{"path": root, "pattern": "*.txt"}),
		},
		{
			name:  "search_files_content",
			tool:  tools["search_files_content"],
			input: searchToolTestJSON(t, map[string]any{"path": root, "pattern": "*.txt", "query": "needle"}),
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			beforeError := searchToolTestTupleValue(tc.tool.Name(), "246810", string(metrics.ToolResultError))
			beforeSuccess := searchToolTestTupleValue(tc.tool.Name(), "246810", string(resultSuccess))
			beforeTotal := searchToolTestSumForTool(t, tc.tool.Name())

			out, err := tc.tool.Call(ctx, tc.input)
			require.Error(t, err)
			assert.Equal(t, "", out)
			assert.ErrorIs(t, err, context.Canceled)
			assert.Contains(t, err.Error(), tc.tool.Name())
			assert.Contains(t, err.Error(), "canceled")
			assert.Contains(t, err.Error(), "retry")

			assert.Equal(t, beforeError+1, searchToolTestTupleValue(tc.tool.Name(), "246810", string(metrics.ToolResultError)))
			assert.Equal(t, beforeSuccess, searchToolTestTupleValue(tc.tool.Name(), "246810", string(resultSuccess)))
			assert.Equal(t, beforeTotal+1, searchToolTestSumForTool(t, tc.tool.Name()))
		})
	}
}
