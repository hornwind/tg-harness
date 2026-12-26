//go:build unix

package filesystem

import (
	"context"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
)

func fsReadTestJSONInput(t *testing.T, params map[string]any) string {
	t.Helper()
	data, err := json.Marshal(params)
	require.NoError(t, err)
	return string(data)
}

func fsReadTestToolMap(tools []Tool) map[string]Tool {
	byName := make(map[string]Tool, len(tools))
	for _, tool := range tools {
		byName[tool.Name()] = tool
	}
	return byName
}

func fsReadTestChatContext(t *testing.T, chatID int64) context.Context {
	t.Helper()
	requestID := requeststate.GenerateRequestID(chatID)
	return requeststate.SetRequestIDInContext(context.Background(), requestID)
}

func fsReadTestMetricValue(chatIDLabel, tool, result string) float64 {
	return testutil.ToFloat64(metrics.ToolCallsTotal.WithLabelValues(chatIDLabel, tool, result))
}

func fsReadTestSchema(t *testing.T, tool Tool) (map[string]any, map[string]any, []string) {
	t.Helper()
	schema := tool.GetOpenAISchema()
	assert.Equal(t, "function", schema.Type)
	require.NotNil(t, schema.Function)
	assert.Equal(t, tool.Name(), schema.Function.Name)
	assert.Equal(t, tool.Description(), schema.Function.Description)
	params, ok := schema.Function.Parameters.(map[string]any)
	require.True(t, ok, "schema parameters must be a map")
	require.NotNil(t, params)
	assert.Equal(t, "object", params["type"])
	rawProperties, exists := params["properties"]
	require.True(t, exists, "schema must declare properties")
	props, ok := rawProperties.(map[string]any)
	require.True(t, ok)
	var required []string
	if rawRequired, exists := params["required"]; exists {
		required, ok = rawRequired.([]string)
		require.True(t, ok)
	}
	return params, props, required
}

func TestReadToolsNewReadToolsOrderAndSchemas(t *testing.T) {
	_, service := fsReadTestRootService(t)
	tools := NewReadTools(service)
	expectedNames := []string{
		toolListAllowedDirectories,
		toolListDirectory,
		toolListDirectoryWithSizes,
		toolDirectoryTree,
		toolDirectorySize,
		toolGetFileInfo,
		toolReadFile,
		toolReadMultipleFiles,
		toolHeadFile,
		toolTailFile,
		toolReadFileLines,
	}
	require.Len(t, tools, len(expectedNames))

	contentTools := map[string]bool{
		toolReadFile:          true,
		toolReadMultipleFiles: true,
		toolHeadFile:          true,
		toolTailFile:          true,
		toolReadFileLines:     true,
	}
	pathOnlyTools := map[string]bool{
		toolListDirectory:          true,
		toolListDirectoryWithSizes: true,
		toolGetFileInfo:            true,
	}

	for i, tool := range tools {
		assert.Equal(t, expectedNames[i], tool.Name())
		assert.False(t, tool.HasRequestScopedState())
		assert.Contains(t, tool.Description(), "allowed directories")
		assert.Contains(t, tool.Description(), "Read-only")
		if contentTools[tool.Name()] {
			assert.Contains(t, tool.Description(), "regular")
		}

		params, props, required := fsReadTestSchema(t, tool)
		for propName, rawProp := range props {
			prop, ok := rawProp.(map[string]any)
			require.True(t, ok, "%s property %s must be an object", tool.Name(), propName)
			description, ok := prop["description"].(string)
			assert.True(t, ok, "%s property %s must have a description", tool.Name(), propName)
			assert.NotEmpty(t, description)
		}

		switch {
		case tool.Name() == toolListAllowedDirectories:
			assert.Empty(t, props)
			_, hasRequired := params["required"]
			assert.False(t, hasRequired)
		case pathOnlyTools[tool.Name()]:
			assert.Equal(t, []string{"path"}, required)
			require.Len(t, props, 1)
			assert.Equal(t, "string", props["path"].(map[string]any)["type"])
		case tool.Name() == toolDirectoryTree:
			assert.Equal(t, []string{"path"}, required)
			require.Len(t, props, 2)
			assert.Equal(t, "string", props["path"].(map[string]any)["type"])
			maxDepth := props["max_depth"].(map[string]any)
			assert.Equal(t, "integer", maxDepth["type"])
			assert.Equal(t, 0, maxDepth["minimum"])
			assert.NotContains(t, maxDepth, "default")
			assert.Contains(t, tool.Description(), "max_depth")
		case tool.Name() == toolDirectorySize:
			assert.Equal(t, []string{"root_path"}, required)
			require.Len(t, props, 2)
			assert.Equal(t, "string", props["root_path"].(map[string]any)["type"])
			outputFormat := props["output_format"].(map[string]any)
			assert.Equal(t, "string", outputFormat["type"])
			assert.Equal(t, []string{"human-readable", "bytes"}, outputFormat["enum"])
			assert.Equal(t, "human-readable", outputFormat["default"])
			assert.Contains(t, tool.Description(), "output_format")
		case tool.Name() == toolReadFile:
			assert.Equal(t, []string{"path"}, required)
			require.Len(t, props, 2)
			assert.Equal(t, "string", props["path"].(map[string]any)["type"])
			withLineNumbers := props["with_line_numbers"].(map[string]any)
			assert.Equal(t, "boolean", withLineNumbers["type"])
			assert.Equal(t, false, withLineNumbers["default"])
			assert.Contains(t, tool.Description(), "with_line_numbers")
		case tool.Name() == toolReadMultipleFiles:
			assert.Equal(t, []string{"paths"}, required)
			require.Len(t, props, 1)
			paths := props["paths"].(map[string]any)
			assert.Equal(t, "array", paths["type"])
			items := paths["items"].(map[string]any)
			assert.Equal(t, "string", items["type"])
		case tool.Name() == toolHeadFile || tool.Name() == toolTailFile:
			assert.Equal(t, []string{"path", "lines"}, required)
			require.Len(t, props, 2)
			assert.Equal(t, "string", props["path"].(map[string]any)["type"])
			lines := props["lines"].(map[string]any)
			assert.Equal(t, "integer", lines["type"])
			assert.Equal(t, 0, lines["minimum"])
		case tool.Name() == toolReadFileLines:
			assert.Equal(t, []string{"path", "offset"}, required)
			require.Len(t, props, 3)
			assert.Equal(t, "string", props["path"].(map[string]any)["type"])
			offset := props["offset"].(map[string]any)
			assert.Equal(t, "integer", offset["type"])
			assert.Equal(t, 0, offset["minimum"])
			limit := props["limit"].(map[string]any)
			assert.Equal(t, "integer", limit["type"])
			assert.Equal(t, 0, limit["minimum"])
			assert.NotContains(t, limit, "default")
		default:
			t.Fatalf("unexpected tool %q", tool.Name())
		}
	}
}

func TestReadToolsValidateParameters(t *testing.T) {
	_, service := fsReadTestRootService(t)
	tools := NewReadTools(service)
	byName := fsReadTestToolMap(tools)

	t.Run("nil map rejected", func(t *testing.T) {
		for _, tool := range tools {
			err := tool.ValidateParameters(nil)
			require.Error(t, err, tool.Name())
			assert.Contains(t, err.Error(), tool.Name())
			assert.Contains(t, err.Error(), "retry")
		}
	})

	t.Run("valid parameter maps", func(t *testing.T) {
		validCases := []struct {
			name   string
			params map[string]any
		}{
			{name: toolListAllowedDirectories, params: map[string]any{}},
			{name: toolListDirectory, params: map[string]any{"path": "/tmp"}},
			{name: toolListDirectoryWithSizes, params: map[string]any{"path": "/tmp"}},
			{name: toolDirectoryTree, params: map[string]any{"path": "/tmp"}},
			{name: toolDirectoryTree, params: map[string]any{"path": "/tmp", "max_depth": 0}},
			{name: toolDirectoryTree, params: map[string]any{"path": "/tmp", "max_depth": float64(2)}},
			{name: toolDirectorySize, params: map[string]any{"root_path": "/tmp"}},
			{name: toolDirectorySize, params: map[string]any{"root_path": "/tmp", "output_format": "human-readable"}},
			{name: toolDirectorySize, params: map[string]any{"root_path": "/tmp", "output_format": "bytes"}},
			{name: toolGetFileInfo, params: map[string]any{"path": "/tmp/file"}},
			{name: toolReadFile, params: map[string]any{"path": "/tmp/file"}},
			{name: toolReadFile, params: map[string]any{"path": "/tmp/file", "with_line_numbers": true}},
			{name: toolReadFile, params: map[string]any{"path": "/tmp/file", "with_line_numbers": false}},
			{name: toolReadMultipleFiles, params: map[string]any{"paths": []any{"/tmp/a", "/tmp/b"}}},
			{name: toolReadMultipleFiles, params: map[string]any{"paths": []string{"/tmp/a"}}},
			{name: toolHeadFile, params: map[string]any{"path": "/tmp/file", "lines": 0}},
			{name: toolHeadFile, params: map[string]any{"path": "/tmp/file", "lines": float64(3)}},
			{name: toolTailFile, params: map[string]any{"path": "/tmp/file", "lines": 1}},
			{name: toolReadFileLines, params: map[string]any{"path": "/tmp/file", "offset": 0}},
			{name: toolReadFileLines, params: map[string]any{"path": "/tmp/file", "offset": float64(1), "limit": 2}},
		}
		for _, tc := range validCases {
			require.NoError(t, byName[tc.name].ValidateParameters(tc.params), "%s %v", tc.name, tc.params)
		}
	})

	t.Run("invalid parameter maps", func(t *testing.T) {
		invalidCases := []struct {
			name         string
			params       map[string]any
			wantContents []string
		}{
			{name: toolListDirectory, params: map[string]any{}, wantContents: []string{`"path"`, "missing", "retry"}},
			{name: toolListDirectory, params: map[string]any{"path": nil}, wantContents: []string{`"path"`, "string", "retry"}},
			{name: toolListDirectory, params: map[string]any{"path": 123}, wantContents: []string{`"path"`, "string", "retry"}},
			{name: toolListDirectoryWithSizes, params: map[string]any{}, wantContents: []string{`"path"`, "missing", "retry"}},
			{name: toolDirectoryTree, params: map[string]any{"path": "/tmp", "max_depth": -1}, wantContents: []string{`"max_depth"`, "non-negative", "retry"}},
			{name: toolDirectoryTree, params: map[string]any{"path": "/tmp", "max_depth": 1.5}, wantContents: []string{`"max_depth"`, "whole number", "retry"}},
			{name: toolDirectoryTree, params: map[string]any{"path": "/tmp", "max_depth": "2"}, wantContents: []string{`"max_depth"`, "non-negative integer", "retry"}},
			{name: toolDirectoryTree, params: map[string]any{"path": 5}, wantContents: []string{`"path"`, "string", "retry"}},
			{name: toolDirectorySize, params: map[string]any{"root_path": "/tmp", "output_format": "binary"}, wantContents: []string{`"output_format"`, "human-readable", "bytes", "retry"}},
			{name: toolDirectorySize, params: map[string]any{"root_path": "/tmp", "output_format": 5}, wantContents: []string{`"output_format"`, "string", "retry"}},
			{name: toolDirectorySize, params: map[string]any{"output_format": "bytes"}, wantContents: []string{`"root_path"`, "missing", "retry"}},
			{name: toolGetFileInfo, params: map[string]any{"path": true}, wantContents: []string{`"path"`, "string", "retry"}},
			{name: toolGetFileInfo, params: map[string]any{}, wantContents: []string{`"path"`, "missing", "retry"}},
			{name: toolReadFile, params: map[string]any{"path": "/tmp/file", "with_line_numbers": "yes"}, wantContents: []string{`"with_line_numbers"`, "boolean", "retry"}},
			{name: toolReadMultipleFiles, params: map[string]any{}, wantContents: []string{`"paths"`, "missing", "retry"}},
			{name: toolReadMultipleFiles, params: map[string]any{"paths": "/tmp/a"}, wantContents: []string{`"paths"`, "array", "retry"}},
			{name: toolReadMultipleFiles, params: map[string]any{"paths": []any{"/tmp/a", 7}}, wantContents: []string{`"paths"`, "index 1", "string", "retry"}},
			{name: toolHeadFile, params: map[string]any{"path": "/tmp/file"}, wantContents: []string{`"lines"`, "missing", "retry"}},
			{name: toolHeadFile, params: map[string]any{"path": "/tmp/file", "lines": -1}, wantContents: []string{`"lines"`, "non-negative", "retry"}},
			{name: toolHeadFile, params: map[string]any{"path": "/tmp/file", "lines": 2.5}, wantContents: []string{`"lines"`, "whole number", "retry"}},
			{name: toolTailFile, params: map[string]any{"path": "/tmp/file", "lines": "1"}, wantContents: []string{`"lines"`, "non-negative integer", "retry"}},
			{name: toolTailFile, params: map[string]any{"lines": 1}, wantContents: []string{`"path"`, "missing", "retry"}},
			{name: toolReadFileLines, params: map[string]any{"path": "/tmp/file"}, wantContents: []string{`"offset"`, "missing", "retry"}},
			{name: toolReadFileLines, params: map[string]any{"path": "/tmp/file", "offset": -1}, wantContents: []string{`"offset"`, "non-negative", "retry"}},
			{name: toolReadFileLines, params: map[string]any{"path": "/tmp/file", "offset": 0, "limit": -2}, wantContents: []string{`"limit"`, "non-negative", "retry"}},
			{name: toolReadFileLines, params: map[string]any{"path": "/tmp/file", "offset": 0, "limit": 1.25}, wantContents: []string{`"limit"`, "whole number", "retry"}},
			{name: toolReadFileLines, params: map[string]any{"offset": 0}, wantContents: []string{`"path"`, "missing", "retry"}},
		}
		for _, tc := range invalidCases {
			err := byName[tc.name].ValidateParameters(tc.params)
			require.Error(t, err, "%s %v", tc.name, tc.params)
			assert.Contains(t, err.Error(), tc.name)
			for _, want := range tc.wantContents {
				assert.Contains(t, err.Error(), want)
			}
		}
	})
}

func TestReadToolsCallRejectsMalformedAndInvalidJSON(t *testing.T) {
	_, service := fsReadTestRootService(t)
	tools := NewReadTools(service)
	byName := fsReadTestToolMap(tools)
	ctx := fsReadTestChatContext(t, 970003)

	hintParam := map[string]string{
		toolListAllowedDirectories: "no parameters",
		toolListDirectory:          `"path"`,
		toolListDirectoryWithSizes: `"path"`,
		toolDirectoryTree:          `"max_depth"`,
		toolDirectorySize:          `"root_path"`,
		toolGetFileInfo:            `"path"`,
		toolReadFile:               `"with_line_numbers"`,
		toolReadMultipleFiles:      `"paths"`,
		toolHeadFile:               `"lines"`,
		toolTailFile:               `"lines"`,
		toolReadFileLines:          `"offset"`,
	}

	for _, tool := range tools {
		t.Run(tool.Name(), func(t *testing.T) {
			_, err := tool.Call(ctx, "{bad json")
			require.Error(t, err)
			assert.Contains(t, err.Error(), tool.Name())
			assert.Contains(t, err.Error(), "JSON")
			assert.Contains(t, err.Error(), "retry")
			assert.Contains(t, err.Error(), hintParam[tool.Name()])

			_, err = tool.Call(ctx, "null")
			require.Error(t, err)
			assert.Contains(t, err.Error(), tool.Name())
			assert.Contains(t, err.Error(), "nil")
			assert.Contains(t, err.Error(), "retry")
		})
	}

	_, err := byName[toolListDirectory].Call(ctx, `{"path": 42}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), `"path"`)
	assert.Contains(t, err.Error(), "string")
	assert.Contains(t, err.Error(), "retry")

	_, err = byName[toolDirectoryTree].Call(ctx, `{"path": "/tmp", "max_depth": -1}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), `"max_depth"`)
	assert.Contains(t, err.Error(), "non-negative")
	assert.Contains(t, err.Error(), "retry")

	_, err = byName[toolHeadFile].Call(ctx, `{"path": "/tmp/file", "lines": 1.5}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), `"lines"`)
	assert.Contains(t, err.Error(), "whole number")
	assert.Contains(t, err.Error(), "retry")
}

func TestReadToolsCallSuccessAndDefaults(t *testing.T) {
	root, service := fsReadTestRootService(t)
	require.NoError(t, os.MkdirAll(filepath.Join(root, "empty"), 0o755))
	samplePath := filepath.Join(root, "sample.txt")
	innerPath := filepath.Join(root, "sub", "inner.txt")
	fsTestWrite(t, samplePath, "line1\nline2\nline3\n")
	fsTestWrite(t, innerPath, "inner")

	tools := NewReadTools(service)
	byName := fsReadTestToolMap(tools)
	ctx := fsReadTestChatContext(t, 970002)

	callCases := []struct {
		name   string
		tool   string
		params map[string]any
		check  func(t *testing.T, output string)
	}{
		{
			name:   "list allowed directories",
			tool:   toolListAllowedDirectories,
			params: map[string]any{},
			check: func(t *testing.T, output string) {
				assert.Equal(t, fmt.Sprintf("Allowed directories:\n%s", root), output)
			},
		},
		{
			name:   "list directory",
			tool:   toolListDirectory,
			params: map[string]any{"path": root},
			check: func(t *testing.T, output string) {
				assert.Contains(t, output, "[FILE] sample.txt")
				assert.Contains(t, output, "[DIR] sub")
				assert.Contains(t, output, "[DIR] empty")
			},
		},
		{
			name:   "list directory with sizes",
			tool:   toolListDirectoryWithSizes,
			params: map[string]any{"path": root},
			check: func(t *testing.T, output string) {
				assert.Contains(t, output, "[FILE] sample.txt")
				assert.Contains(t, output, "Total: 1 files, 2 directories\nTotal size: 18 bytes\n")
			},
		},
		{
			name:   "directory tree",
			tool:   toolDirectoryTree,
			params: map[string]any{"path": root},
			check: func(t *testing.T, output string) {
				assert.True(t, strings.HasPrefix(output, "["))
				assert.Contains(t, output, `"name": "sample.txt"`)
				assert.Contains(t, output, `"name": "sub"`)
				assert.Contains(t, output, `"children": [`)
				assert.False(t, strings.HasSuffix(output, "\n"))
			},
		},
		{
			name:   "directory size default human readable",
			tool:   toolDirectorySize,
			params: map[string]any{"root_path": root},
			check: func(t *testing.T, output string) {
				assert.Equal(t, "23 bytes", output)
			},
		},
		{
			name:   "directory size bytes",
			tool:   toolDirectorySize,
			params: map[string]any{"root_path": root, "output_format": "bytes"},
			check: func(t *testing.T, output string) {
				assert.Equal(t, "23", output)
			},
		},
		{
			name:   "get file info",
			tool:   toolGetFileInfo,
			params: map[string]any{"path": samplePath},
			check: func(t *testing.T, output string) {
				assert.Contains(t, output, "size: 18\n")
				assert.Contains(t, output, "isDirectory: false\n")
				assert.Contains(t, output, "isFile: true\n")
				assert.Contains(t, output, "permissions: 0")
				assert.True(t, strings.HasSuffix(output, "\n"))
			},
		},
		{
			name:   "read file default raw",
			tool:   toolReadFile,
			params: map[string]any{"path": samplePath},
			check: func(t *testing.T, output string) {
				assert.Equal(t, "line1\nline2\nline3\n", output)
			},
		},
		{
			name:   "read file with line numbers",
			tool:   toolReadFile,
			params: map[string]any{"path": samplePath, "with_line_numbers": true},
			check: func(t *testing.T, output string) {
				assert.Equal(t, "     1 | line1\n     2 | line2\n     3 | line3", output)
			},
		},
		{
			name:   "read multiple files",
			tool:   toolReadMultipleFiles,
			params: map[string]any{"paths": []string{samplePath, innerPath}},
			check: func(t *testing.T, output string) {
				expected := fmt.Sprintf(
					"%s:\nline1\nline2\nline3\n\n\n---\n%s:\ninner\n",
					samplePath, innerPath,
				)
				assert.Equal(t, expected, output)
			},
		},
		{
			name:   "head file",
			tool:   toolHeadFile,
			params: map[string]any{"path": samplePath, "lines": 2},
			check: func(t *testing.T, output string) {
				assert.Equal(t, "line1\nline2\n", output)
			},
		},
		{
			name:   "head file zero lines",
			tool:   toolHeadFile,
			params: map[string]any{"path": samplePath, "lines": 0},
			check: func(t *testing.T, output string) {
				assert.Equal(t, "", output)
			},
		},
		{
			name:   "tail file",
			tool:   toolTailFile,
			params: map[string]any{"path": samplePath, "lines": 1},
			check: func(t *testing.T, output string) {
				assert.Equal(t, "line3\n", output)
			},
		},
		{
			name:   "read file lines offset and limit",
			tool:   toolReadFileLines,
			params: map[string]any{"path": samplePath, "offset": 1, "limit": 1},
			check: func(t *testing.T, output string) {
				assert.Equal(t, "line2\n", output)
			},
		},
		{
			name:   "read file lines without limit",
			tool:   toolReadFileLines,
			params: map[string]any{"path": samplePath, "offset": 1},
			check: func(t *testing.T, output string) {
				assert.Equal(t, "line2\nline3\n", output)
			},
		},
		{
			name:   "read file lines limit zero",
			tool:   toolReadFileLines,
			params: map[string]any{"path": samplePath, "offset": 0, "limit": 0},
			check: func(t *testing.T, output string) {
				assert.Equal(t, "", output)
			},
		},
	}

	for _, tc := range callCases {
		t.Run(tc.name, func(t *testing.T) {
			output, err := byName[tc.tool].Call(ctx, fsReadTestJSONInput(t, tc.params))
			require.NoError(t, err)
			tc.check(t, output)
		})
	}

	t.Run("operation error propagates", func(t *testing.T) {
		_, err := byName[toolReadFile].Call(ctx, fsReadTestJSONInput(t, map[string]any{
			"path": filepath.Join(root, "sub"),
		}))
		require.Error(t, err)
		assert.Contains(t, err.Error(), toolReadFile)
		assert.Contains(t, err.Error(), "for path ")
		assert.Contains(t, err.Error(), "regular file")
		assert.Contains(t, err.Error(), "Allowed directories:")
	})
}

func TestReadToolsMetrics(t *testing.T) {
	root, service := fsReadTestRootService(t)
	samplePath := filepath.Join(root, "sample.txt")
	fsTestWrite(t, samplePath, "line1\nline2\n")
	tools := NewReadTools(service)

	validParams := map[string]map[string]any{
		toolListAllowedDirectories: {},
		toolListDirectory:          {"path": root},
		toolListDirectoryWithSizes: {"path": root},
		toolDirectoryTree:          {"path": root},
		toolDirectorySize:          {"root_path": root},
		toolGetFileInfo:            {"path": samplePath},
		toolReadFile:               {"path": samplePath},
		toolReadMultipleFiles:      {"paths": []string{samplePath}},
		toolHeadFile:               {"path": samplePath, "lines": 1},
		toolTailFile:               {"path": samplePath, "lines": 1},
		toolReadFileLines:          {"path": samplePath, "offset": 0},
	}
	require.Len(t, validParams, len(tools))

	chatID := int64(970004)
	chatLabel := fmt.Sprintf("%d", chatID)
	ctx := fsReadTestChatContext(t, chatID)

	for _, tool := range tools {
		t.Run(fmt.Sprintf("success %s", tool.Name()), func(t *testing.T) {
			beforeSuccess := fsReadTestMetricValue(chatLabel, tool.Name(), string(resultSuccess))
			beforeError := fsReadTestMetricValue(chatLabel, tool.Name(), string(metrics.ToolResultError))

			output, err := tool.Call(ctx, fsReadTestJSONInput(t, validParams[tool.Name()]))
			require.NoError(t, err)
			assert.NotEmpty(t, output)

			assert.Equal(t, beforeSuccess+1, fsReadTestMetricValue(chatLabel, tool.Name(), string(resultSuccess)))
			assert.Equal(t, beforeError, fsReadTestMetricValue(chatLabel, tool.Name(), string(metrics.ToolResultError)))
		})

		t.Run(fmt.Sprintf("error %s", tool.Name()), func(t *testing.T) {
			beforeSuccess := fsReadTestMetricValue(chatLabel, tool.Name(), string(resultSuccess))
			beforeError := fsReadTestMetricValue(chatLabel, tool.Name(), string(metrics.ToolResultError))

			_, err := tool.Call(ctx, "{bad json")
			require.Error(t, err)

			assert.Equal(t, beforeSuccess, fsReadTestMetricValue(chatLabel, tool.Name(), string(resultSuccess)))
			assert.Equal(t, beforeError+1, fsReadTestMetricValue(chatLabel, tool.Name(), string(metrics.ToolResultError)))
		})
	}

	t.Run("context without chat id uses unknown label", func(t *testing.T) {
		tool := fsReadTestToolMap(tools)[toolListAllowedDirectories]
		before := fsReadTestMetricValue("unknown", tool.Name(), string(resultSuccess))
		_, err := tool.Call(context.Background(), `{}`)
		require.NoError(t, err)
		assert.Equal(t, before+1, fsReadTestMetricValue("unknown", tool.Name(), string(resultSuccess)))
	})
}

func TestReadToolsConcurrentCalls(t *testing.T) {
	root, service := fsReadTestRootService(t)
	dataPath := filepath.Join(root, "data.txt")
	fsTestWrite(t, dataPath, "line1\nline2\n")
	tools := fsReadTestToolMap(NewReadTools(service))

	rawCalls := []struct {
		tool   string
		params map[string]any
		want   string
	}{
		{tool: toolListAllowedDirectories, params: map[string]any{}, want: root},
		{tool: toolListDirectory, params: map[string]any{"path": root}, want: "[FILE] data.txt"},
		{tool: toolListDirectoryWithSizes, params: map[string]any{"path": root}, want: "[FILE] data.txt"},
		{tool: toolDirectoryTree, params: map[string]any{"path": root}, want: `"name": "data.txt"`},
		{tool: toolDirectorySize, params: map[string]any{"root_path": root}, want: "12 bytes"},
		{tool: toolGetFileInfo, params: map[string]any{"path": dataPath}, want: "isFile: true"},
		{tool: toolReadFile, params: map[string]any{"path": dataPath}, want: "line1\nline2\n"},
		{tool: toolReadMultipleFiles, params: map[string]any{"paths": []string{dataPath}}, want: "line1\nline2\n"},
		{tool: toolHeadFile, params: map[string]any{"path": dataPath, "lines": 1}, want: "line1\n"},
		{tool: toolTailFile, params: map[string]any{"path": dataPath, "lines": 1}, want: "line2\n"},
		{tool: toolReadFileLines, params: map[string]any{"path": dataPath, "offset": 1, "limit": 1}, want: "line2\n"},
	}
	calls := make([]struct {
		tool  string
		input string
		want  string
	}, 0, len(rawCalls))
	for _, rawCall := range rawCalls {
		calls = append(calls, struct {
			tool  string
			input string
			want  string
		}{
			tool:  rawCall.tool,
			input: fsReadTestJSONInput(t, rawCall.params),
			want:  rawCall.want,
		})
	}

	const workers = 4
	errorsCh := make(chan error, workers*len(calls))
	var wg sync.WaitGroup
	ctx := context.Background()
	for i := 0; i < workers; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for _, call := range calls {
				output, err := tools[call.tool].Call(ctx, call.input)
				if err != nil {
					errorsCh <- fmt.Errorf("%s returned error: %w", call.tool, err)
					continue
				}
				if !strings.Contains(output, call.want) {
					errorsCh <- fmt.Errorf("%s output %q does not contain %q", call.tool, output, call.want)
				}
			}
		}()
	}
	wg.Wait()
	close(errorsCh)
	for err := range errorsCh {
		require.NoError(t, err)
	}
}

func TestReadToolsExactIntegerParsing(t *testing.T) {
	root, service := fsReadTestRootService(t)
	filePath := filepath.Join(root, "data.txt")
	fsTestWrite(t, filePath, "line1\nline2\n")
	byName := fsReadTestToolMap(NewReadTools(service))
	headTool := byName[toolHeadFile]

	validateLines := func(t *testing.T, value any) error {
		t.Helper()
		return headTool.ValidateParameters(map[string]any{"path": "/tmp/file", "lines": value})
	}

	t.Run("direct json.Number values", func(t *testing.T) {
		maxIntErr := validateLines(t, json.Number("9223372036854775807"))
		if strconv.IntSize == 64 {
			require.NoError(t, maxIntErr)
		} else {
			require.Error(t, maxIntErr)
			assert.Contains(t, maxIntErr.Error(), "too large")
			assert.Contains(t, maxIntErr.Error(), "retry")
		}

		err := validateLines(t, json.Number("9223372036854775808"))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "too large")
		assert.Contains(t, err.Error(), "retry")

		err = validateLines(t, json.Number("1.0000000000000001"))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "whole number")
		assert.Contains(t, err.Error(), "retry")

		err = validateLines(t, json.Number("1.5"))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "whole number")
		assert.Contains(t, err.Error(), "retry")

		err = validateLines(t, json.Number("-1"))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "non-negative")
		assert.Contains(t, err.Error(), "positive whole number")
		assert.Contains(t, err.Error(), "retry")

		err = validateLines(t, json.Number("1e-3"))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "whole number")

		require.NoError(t, validateLines(t, json.Number("1e3")))
		require.NoError(t, validateLines(t, json.Number("1.0")))
		require.NoError(t, validateLines(t, json.Number("0")))
		require.NoError(t, validateLines(t, json.Number("0.0")))

		err = validateLines(t, json.Number("not-a-number"))
		require.Error(t, err)
		assert.Contains(t, err.Error(), "non-negative integer")

		err = validateLines(t, "3")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "non-negative integer")

		err = validateLines(t, true)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "non-negative integer")

		require.NoError(t, validateLines(t, 4))
		require.NoError(t, validateLines(t, int64(4)))
		require.NoError(t, validateLines(t, float64(4)))
		for _, invalid := range []any{math.NaN(), math.Inf(1), math.Inf(-1), 1.5, -1.0, float64(1 << 63)} {
			err := validateLines(t, invalid)
			require.Error(t, err, "%T %v", invalid, invalid)
			assert.Contains(t, err.Error(), "retry")
		}
	})

	t.Run("call decodes raw JSON exactly", func(t *testing.T) {
		ctx := fsReadTestChatContext(t, 970006)

		_, err := headTool.Call(ctx, fmt.Sprintf(`{"path": %q, "lines": 1.0000000000000001}`, filePath))
		require.Error(t, err)
		assert.Contains(t, err.Error(), `"lines"`)
		assert.Contains(t, err.Error(), "whole number")
		assert.Contains(t, err.Error(), "retry")

		_, err = headTool.Call(ctx, fmt.Sprintf(`{"path": %q, "lines": 9223372036854775808}`, filePath))
		require.Error(t, err)
		assert.Contains(t, err.Error(), `"lines"`)
		assert.Contains(t, err.Error(), "too large")
		assert.Contains(t, err.Error(), "retry")

		_, err = headTool.Call(ctx, fmt.Sprintf(`{"path": %q, "lines": -1}`, filePath))
		require.Error(t, err)
		assert.Contains(t, err.Error(), `"lines"`)
		assert.Contains(t, err.Error(), "non-negative")
		assert.Contains(t, err.Error(), "retry")

		_, err = headTool.Call(ctx, fmt.Sprintf(`{"path": %q, "lines": "2"}`, filePath))
		require.Error(t, err)
		assert.Contains(t, err.Error(), `"lines"`)
		assert.Contains(t, err.Error(), "non-negative integer")
		assert.Contains(t, err.Error(), "retry")

		_, err = headTool.Call(ctx, fmt.Sprintf(`{"path": %q, "lines": true}`, filePath))
		require.Error(t, err)
		assert.Contains(t, err.Error(), `"lines"`)
		assert.Contains(t, err.Error(), "non-negative integer")
		assert.Contains(t, err.Error(), "retry")

		output, err := headTool.Call(ctx, fmt.Sprintf(`{"path": %q, "lines": 1e3}`, filePath))
		require.NoError(t, err)
		assert.Equal(t, "line1\nline2\n", output)

		output, err = byName[toolReadFileLines].Call(ctx, fmt.Sprintf(`{"path": %q, "offset": 1.0, "limit": 1e0}`, filePath))
		require.NoError(t, err)
		assert.Equal(t, "line2\n", output)

		maxInput := fmt.Sprintf(`{"path": %q, "offset": 0, "limit": 9223372036854775807}`, filePath)
		if strconv.IntSize == 64 {
			output, err = byName[toolReadFileLines].Call(ctx, maxInput)
			require.NoError(t, err)
			assert.Equal(t, "line1\nline2\n", output)
		} else {
			_, err = byName[toolReadFileLines].Call(ctx, maxInput)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "too large")
		}
	})

	t.Run("call rejects trailing JSON values", func(t *testing.T) {
		ctx := fsReadTestChatContext(t, 970007)
		valid := fmt.Sprintf(`{"path": %q, "lines": 1}`, filePath)
		inputs := []string{
			fmt.Sprintf("%s {}", valid),
			fmt.Sprintf("%s 5", valid),
			fmt.Sprintf("%s null", valid),
			fmt.Sprintf("%s garbage", valid),
		}
		for _, input := range inputs {
			_, err := headTool.Call(ctx, input)
			require.Error(t, err, input)
			assert.Contains(t, err.Error(), toolHeadFile)
			assert.Contains(t, err.Error(), "JSON")
			assert.Contains(t, err.Error(), "retry")
		}

		output, err := headTool.Call(ctx, fmt.Sprintf("%s\n  ", valid))
		require.NoError(t, err)
		assert.Equal(t, "line1\n", output)
	})
}

func TestReadToolsPreCanceledContextRecordsErrorMetric(t *testing.T) {
	root, service := fsReadTestRootService(t)
	samplePath := filepath.Join(root, "sample.txt")
	fsTestWrite(t, samplePath, "line1\n")
	tools := NewReadTools(service)
	validParams := map[string]map[string]any{
		toolListAllowedDirectories: {},
		toolListDirectory:          {"path": root},
		toolListDirectoryWithSizes: {"path": root},
		toolDirectoryTree:          {"path": root},
		toolDirectorySize:          {"root_path": root},
		toolGetFileInfo:            {"path": samplePath},
		toolReadFile:               {"path": samplePath},
		toolReadMultipleFiles:      {"paths": []string{samplePath}},
		toolHeadFile:               {"path": samplePath, "lines": 1},
		toolTailFile:               {"path": samplePath, "lines": 1},
		toolReadFileLines:          {"path": samplePath, "offset": 0},
	}
	require.Len(t, validParams, len(tools))

	chatID := int64(970008)
	chatLabel := fmt.Sprintf("%d", chatID)
	baseCtx := fsReadTestChatContext(t, chatID)
	canceledCtx, cancel := context.WithCancel(baseCtx)
	cancel()
	deadlineCtx, cancelDeadline := context.WithDeadline(baseCtx, time.Now().Add(-time.Second))
	defer cancelDeadline()

	for _, tool := range tools {
		t.Run(fmt.Sprintf("canceled %s", tool.Name()), func(t *testing.T) {
			beforeSuccess := fsReadTestMetricValue(chatLabel, tool.Name(), string(resultSuccess))
			beforeError := fsReadTestMetricValue(chatLabel, tool.Name(), string(metrics.ToolResultError))

			output, err := tool.Call(canceledCtx, fsReadTestJSONInput(t, validParams[tool.Name()]))
			require.Error(t, err)
			assert.Equal(t, "", output)
			assert.ErrorIs(t, err, context.Canceled)
			assert.Contains(t, err.Error(), tool.Name())
			assert.Contains(t, err.Error(), "canceled")
			assert.Contains(t, err.Error(), "retry")
			assert.Equal(t, beforeSuccess, fsReadTestMetricValue(chatLabel, tool.Name(), string(resultSuccess)))
			assert.Equal(t, beforeError+1, fsReadTestMetricValue(chatLabel, tool.Name(), string(metrics.ToolResultError)))
		})
	}

	t.Run("deadline records error metric", func(t *testing.T) {
		tool := fsReadTestToolMap(tools)[toolReadFile]
		beforeSuccess := fsReadTestMetricValue(chatLabel, tool.Name(), string(resultSuccess))
		beforeError := fsReadTestMetricValue(chatLabel, tool.Name(), string(metrics.ToolResultError))

		output, err := tool.Call(deadlineCtx, fsReadTestJSONInput(t, validParams[toolReadFile]))
		require.Error(t, err)
		assert.Equal(t, "", output)
		assert.ErrorIs(t, err, context.DeadlineExceeded)
		assert.Contains(t, err.Error(), tool.Name())
		assert.Contains(t, err.Error(), "deadline exceeded")
		assert.Contains(t, err.Error(), "retry")
		assert.Equal(t, beforeSuccess, fsReadTestMetricValue(chatLabel, tool.Name(), string(resultSuccess)))
		assert.Equal(t, beforeError+1, fsReadTestMetricValue(chatLabel, tool.Name(), string(metrics.ToolResultError)))
	})
}
