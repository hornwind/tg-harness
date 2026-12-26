package filesystem

import (
	"context"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/prometheus/client_golang/prometheus/testutil"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
)

func writeToolsByName(t *testing.T, service *Service) map[string]Tool {
	t.Helper()
	tools := NewWriteTools(service)
	byName := make(map[string]Tool, len(tools))
	for _, tool := range tools {
		byName[tool.Name()] = tool
	}
	return byName
}

func TestNewWriteToolsSchemasAndDescriptions(t *testing.T) {
	service, _ := writeTestService(t)
	tools := NewWriteTools(service)
	require.Len(t, tools, 4)

	names := make([]string, 0, len(tools))
	for _, tool := range tools {
		names = append(names, tool.Name())
		assert.False(t, tool.HasRequestScopedState())
		schema := tool.GetOpenAISchema()
		assert.Equal(t, "function", schema.Type)
		require.NotNil(t, schema.Function)
		assert.Equal(t, tool.Name(), schema.Function.Name)
		assert.Equal(t, tool.Description(), schema.Function.Description)
		params, ok := schema.Function.Parameters.(map[string]any)
		require.True(t, ok, "schema parameters must be an object map")
		assert.Equal(t, "object", params["type"])
		properties, ok := params["properties"].(map[string]any)
		require.True(t, ok, "schema properties must be an object map")
		assert.NotEmpty(t, properties)
	}
	assert.Equal(t, []string{"create_directory", "write_file", "move_file", "edit_file"}, names)

	byName := writeToolsByName(t, service)

	createParams := byName["create_directory"].GetOpenAISchema().Function.Parameters.(map[string]any)
	assert.Equal(t, []string{"path"}, createParams["required"])
	assert.Equal(t, "string", createParams["properties"].(map[string]any)["path"].(map[string]any)["type"])
	createDescription := byName["create_directory"].Description()
	assert.Contains(t, createDescription, "missing parent")
	assert.Contains(t, createDescription, "already exists")
	assert.Contains(t, createDescription, "allowed directories")

	writeParams := byName["write_file"].GetOpenAISchema().Function.Parameters.(map[string]any)
	assert.Equal(t, []string{"path", "content"}, writeParams["required"])
	writeDescription := byName["write_file"].Description()
	assert.Contains(t, writeDescription, "overwrite")
	assert.Contains(t, writeDescription, "UTF-8")
	assert.Contains(t, writeDescription, "verbatim")
	assert.Contains(t, writeDescription, "does not create missing parent directories")
	assert.Contains(t, writeDescription, "regular file")
	assert.Contains(t, writeDescription, "allowed directories")

	moveParams := byName["move_file"].GetOpenAISchema().Function.Parameters.(map[string]any)
	assert.Equal(t, []string{"source", "destination"}, moveParams["required"])
	moveDescription := byName["move_file"].Description()
	assert.Contains(t, moveDescription, "overwrite")
	assert.Contains(t, moveDescription, "existing destination directory")
	assert.Contains(t, moveDescription, "Directories can be moved")
	assert.Contains(t, moveDescription, "destination parent directory is not created")
	assert.Contains(t, moveDescription, "allowed root")
	assert.Contains(t, moveDescription, "allowed directories")

	editParams := byName["edit_file"].GetOpenAISchema().Function.Parameters.(map[string]any)
	assert.Equal(t, []string{"path", "edits"}, editParams["required"])
	editProperties := editParams["properties"].(map[string]any)
	editsProperty := editProperties["edits"].(map[string]any)
	assert.Equal(t, "array", editsProperty["type"])
	items := editsProperty["items"].(map[string]any)
	assert.Equal(t, "object", items["type"])
	assert.Equal(t, []string{"oldText", "newText"}, items["required"])
	itemProperties := items["properties"].(map[string]any)
	assert.Equal(t, "string", itemProperties["oldText"].(map[string]any)["type"])
	assert.Equal(t, "string", itemProperties["newText"].(map[string]any)["type"])
	for _, flag := range []string{"dryRun", "replaceAll"} {
		property := editProperties[flag].(map[string]any)
		assert.Equal(t, "boolean", property["type"])
		assert.Equal(t, false, property["default"])
	}
	editDescription := byName["edit_file"].Description()
	assert.Contains(t, editDescription, "sequentially")
	assert.Contains(t, editDescription, "fenced unified diff")
	assert.Contains(t, editDescription, "dry-run and real runs")
	assert.Contains(t, editDescription, "regular UTF-8 file")
	assert.Contains(t, editDescription, "allowed directories")
}

func TestWriteToolsValidateParameters(t *testing.T) {
	service, _ := writeTestService(t)
	byName := writeToolsByName(t, service)

	for _, name := range []string{"create_directory", "write_file", "move_file", "edit_file"} {
		t.Run(fmt.Sprintf("%s rejects nil map", name), func(t *testing.T) {
			err := byName[name].ValidateParameters(nil)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "parameters cannot be nil")
			assert.Contains(t, err.Error(), name)
		})
	}

	validEdits := []any{map[string]any{"oldText": "a", "newText": "b"}}
	tests := []struct {
		name    string
		tool    string
		params  map[string]any
		wantErr []string
	}{
		{
			name:   "create valid",
			tool:   "create_directory",
			params: map[string]any{"path": "/allowed/dir"},
		},
		{
			name:    "create missing path",
			tool:    "create_directory",
			params:  map[string]any{},
			wantErr: []string{"create_directory", "missing required parameter", "path"},
		},
		{
			name:    "create wrong path type",
			tool:    "create_directory",
			params:  map[string]any{"path": 42},
			wantErr: []string{"create_directory", "path", "must be a string"},
		},
		{
			name:   "write valid empty content",
			tool:   "write_file",
			params: map[string]any{"path": "/allowed/file", "content": ""},
		},
		{
			name:   "write valid nul content",
			tool:   "write_file",
			params: map[string]any{"path": "/allowed/file", "content": "a\u0000b"},
		},
		{
			name:    "write missing path",
			tool:    "write_file",
			params:  map[string]any{"content": "x"},
			wantErr: []string{"write_file", "missing required parameter", "path"},
		},
		{
			name:    "write missing content",
			tool:    "write_file",
			params:  map[string]any{"path": "/allowed/file"},
			wantErr: []string{"write_file", "missing required parameter", "content"},
		},
		{
			name:    "write wrong content type",
			tool:    "write_file",
			params:  map[string]any{"path": "/allowed/file", "content": true},
			wantErr: []string{"write_file", "content", "must be a string"},
		},
		{
			name:   "move valid",
			tool:   "move_file",
			params: map[string]any{"source": "/a", "destination": "/b"},
		},
		{
			name:    "move missing source",
			tool:    "move_file",
			params:  map[string]any{"destination": "/b"},
			wantErr: []string{"move_file", "missing required parameter", "source"},
		},
		{
			name:    "move wrong destination type",
			tool:    "move_file",
			params:  map[string]any{"source": "/a", "destination": 7},
			wantErr: []string{"move_file", "destination", "must be a string"},
		},
		{
			name:   "edit valid empty edits",
			tool:   "edit_file",
			params: map[string]any{"path": "/allowed/file", "edits": []any{}},
		},
		{
			name: "edit valid flags and map edits",
			tool: "edit_file",
			params: map[string]any{
				"path":       "/allowed/file",
				"edits":      []map[string]any{{"oldText": "a", "newText": ""}},
				"dryRun":     true,
				"replaceAll": true,
			},
		},
		{
			name:    "edit missing path",
			tool:    "edit_file",
			params:  map[string]any{"edits": validEdits},
			wantErr: []string{"edit_file", "missing required parameter", "path"},
		},
		{
			name:    "edit missing edits",
			tool:    "edit_file",
			params:  map[string]any{"path": "/allowed/file"},
			wantErr: []string{"edit_file", "missing required parameter", "edits"},
		},
		{
			name:    "edit edits not array",
			tool:    "edit_file",
			params:  map[string]any{"path": "/allowed/file", "edits": "not-array"},
			wantErr: []string{"edit_file", "edits", "must be an array"},
		},
		{
			name:    "edit edits null",
			tool:    "edit_file",
			params:  map[string]any{"path": "/allowed/file", "edits": nil},
			wantErr: []string{"edit_file", "edits", "array"},
		},
		{
			name:    "edit item not object",
			tool:    "edit_file",
			params:  map[string]any{"path": "/allowed/file", "edits": []any{"bad"}},
			wantErr: []string{"edit_file", "edits[0]", "object"},
		},
		{
			name:    "edit item missing oldText",
			tool:    "edit_file",
			params:  map[string]any{"path": "/allowed/file", "edits": []any{map[string]any{"newText": "b"}}},
			wantErr: []string{"edit_file", "edits[0].oldText", "missing required parameter"},
		},
		{
			name: "edit item missing newText",
			tool: "edit_file",
			params: map[string]any{
				"path": "/allowed/file",
				"edits": []any{
					map[string]any{"oldText": "a", "newText": "b"},
					map[string]any{"oldText": "c"},
				},
			},
			wantErr: []string{"edit_file", "edits[1].newText", "missing required parameter"},
		},
		{
			name:    "edit oldText wrong type",
			tool:    "edit_file",
			params:  map[string]any{"path": "/allowed/file", "edits": []any{map[string]any{"oldText": true, "newText": "b"}}},
			wantErr: []string{"edit_file", "edits[0].oldText", "must be a string"},
		},
		{
			name:    "edit newText wrong type",
			tool:    "edit_file",
			params:  map[string]any{"path": "/allowed/file", "edits": []any{map[string]any{"oldText": "a", "newText": 3}}},
			wantErr: []string{"edit_file", "edits[0].newText", "must be a string"},
		},
		{
			name:    "edit empty oldText",
			tool:    "edit_file",
			params:  map[string]any{"path": "/allowed/file", "edits": []any{map[string]any{"oldText": "", "newText": "b"}}},
			wantErr: []string{"edit_file", "edits[0].oldText", "must not be empty", "newText"},
		},
		{
			name:    "edit dryRun wrong type",
			tool:    "edit_file",
			params:  map[string]any{"path": "/allowed/file", "edits": validEdits, "dryRun": "true"},
			wantErr: []string{"edit_file", "dryRun", "must be a boolean"},
		},
		{
			name:    "edit replaceAll wrong type",
			tool:    "edit_file",
			params:  map[string]any{"path": "/allowed/file", "edits": validEdits, "replaceAll": 1},
			wantErr: []string{"edit_file", "replaceAll", "must be a boolean"},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			err := byName[tc.tool].ValidateParameters(tc.params)
			if len(tc.wantErr) == 0 {
				require.NoError(t, err)
				return
			}
			require.Error(t, err)
			for _, fragment := range tc.wantErr {
				assert.Contains(t, err.Error(), fragment)
			}
		})
	}
}

func TestWriteToolsCallInvalidInput(t *testing.T) {
	service, root := writeTestService(t)
	byName := writeToolsByName(t, service)
	ctx := context.Background()

	for _, name := range []string{"create_directory", "write_file", "move_file", "edit_file"} {
		t.Run(fmt.Sprintf("%s malformed JSON", name), func(t *testing.T) {
			_, err := byName[name].Call(ctx, "{")
			require.Error(t, err)
			assert.Contains(t, err.Error(), name)
			assert.Contains(t, err.Error(), "JSON")
			assert.Contains(t, err.Error(), "retry")
		})
		t.Run(fmt.Sprintf("%s null parameters", name), func(t *testing.T) {
			_, err := byName[name].Call(ctx, "null")
			require.Error(t, err)
			assert.Contains(t, err.Error(), "parameters cannot be nil")
			assert.Contains(t, err.Error(), name)
		})
		t.Run(fmt.Sprintf("%s non-object JSON", name), func(t *testing.T) {
			_, err := byName[name].Call(ctx, "[]")
			require.Error(t, err)
			assert.Contains(t, err.Error(), "JSON")
			assert.Contains(t, err.Error(), name)
		})
	}

	t.Run("create missing path", func(t *testing.T) {
		_, err := byName["create_directory"].Call(ctx, "{}")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "missing required parameter")
		assert.Contains(t, err.Error(), "path")
	})

	t.Run("write missing content", func(t *testing.T) {
		input := fmt.Sprintf(`{"path": %q}`, filepath.Join(root, "file.txt"))
		_, err := byName["write_file"].Call(ctx, input)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "content")
	})

	t.Run("edit invalid item shape", func(t *testing.T) {
		input := fmt.Sprintf(`{"path": %q, "edits": [{"oldText": "a"}]}`, filepath.Join(root, "file.txt"))
		_, err := byName["edit_file"].Call(ctx, input)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "edits[0].newText")
	})

	t.Run("edit empty oldText", func(t *testing.T) {
		input := fmt.Sprintf(
			`{"path": %q, "edits": [{"oldText": "", "newText": "b"}]}`,
			filepath.Join(root, "file.txt"),
		)
		_, err := byName["edit_file"].Call(ctx, input)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "edits[0].oldText")
		assert.Contains(t, err.Error(), "must not be empty")
	})

	t.Run("edit non-boolean flag", func(t *testing.T) {
		input := fmt.Sprintf(
			`{"path": %q, "edits": [], "dryRun": "yes"}`,
			filepath.Join(root, "file.txt"),
		)
		_, err := byName["edit_file"].Call(ctx, input)
		require.Error(t, err)
		assert.Contains(t, err.Error(), "dryRun")
		assert.Contains(t, err.Error(), "must be a boolean")
	})
}

func TestWriteToolsCallSuccessAndErrors(t *testing.T) {
	service, root := writeTestService(t)
	byName := writeToolsByName(t, service)
	ctx := context.Background()

	dir := filepath.Join(root, "nested", "dir")
	output, err := byName["create_directory"].Call(ctx, fmt.Sprintf(`{"path": %q}`, dir))
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully created directory %s", dir), output)
	info, err := os.Stat(dir)
	require.NoError(t, err)
	assert.True(t, info.IsDir())

	file := filepath.Join(root, "nested", "file.txt")
	content := "héllo\r\nworld"
	output, err = byName["write_file"].Call(
		ctx,
		fmt.Sprintf(`{"path": %q, "content": %q}`, file, content),
	)
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully wrote to %s", file), output)
	data, err := os.ReadFile(file)
	require.NoError(t, err)
	assert.Equal(t, content, string(data))

	emptyFile := filepath.Join(root, "nested", "empty.txt")
	output, err = byName["write_file"].Call(
		ctx,
		fmt.Sprintf(`{"path": %q, "content": ""}`, emptyFile),
	)
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully wrote to %s", emptyFile), output)
	data, err = os.ReadFile(emptyFile)
	require.NoError(t, err)
	assert.Empty(t, data)

	moved := filepath.Join(root, "nested", "moved.txt")
	output, err = byName["move_file"].Call(
		ctx,
		fmt.Sprintf(`{"source": %q, "destination": %q}`, emptyFile, moved),
	)
	require.NoError(t, err)
	assert.Equal(t, fmt.Sprintf("Successfully moved %s to %s", emptyFile, moved), output)
	_, statErr := os.Stat(emptyFile)
	assert.True(t, os.IsNotExist(statErr))
	_, statErr = os.Stat(moved)
	require.NoError(t, statErr)

	editInput := fmt.Sprintf(
		`{"path": %q, "edits": [{"oldText": "world", "newText": "there"}]}`,
		file,
	)
	output, err = byName["edit_file"].Call(ctx, editInput)
	require.NoError(t, err)
	assert.Contains(t, output, "-world\n\\ No newline at end of file\n+there\n\\ No newline at end of file\n")
	data, err = os.ReadFile(file)
	require.NoError(t, err)
	assert.Equal(t, "héllo\r\nthere", string(data))

	dryRunInput := fmt.Sprintf(
		`{"path": %q, "edits": [{"oldText": "there", "newText": "again"}], "dryRun": true}`,
		file,
	)
	output, err = byName["edit_file"].Call(ctx, dryRunInput)
	require.NoError(t, err)
	assert.Contains(t, output, "-there\n\\ No newline at end of file\n+again\n\\ No newline at end of file\n")
	data, err = os.ReadFile(file)
	require.NoError(t, err)
	assert.Equal(t, "héllo\r\nthere", string(data))

	replaceAllFile := filepath.Join(root, "nested", "replace-all.txt")
	fsTestWrite(t, replaceAllFile, "x x x\n")
	replaceAllInput := fmt.Sprintf(
		`{"path": %q, "edits": [{"oldText": "x", "newText": "y"}], "replaceAll": true}`,
		replaceAllFile,
	)
	output, err = byName["edit_file"].Call(ctx, replaceAllInput)
	require.NoError(t, err)
	assert.Contains(t, output, "-x x x\n+y y y\n")
	data, err = os.ReadFile(replaceAllFile)
	require.NoError(t, err)
	assert.Equal(t, "y y y\n", string(data))

	multiInput := fmt.Sprintf(
		`{"path": %q, "edits": [{"oldText": "y", "newText": "z"}]}`,
		replaceAllFile,
	)
	_, err = byName["edit_file"].Call(ctx, multiInput)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "Multiple occurrences of oldText found (3)")
	assert.Contains(t, err.Error(), "replaceAll")

	secretOld := "SECRET_TOOL_SENTINEL_OLD"
	noMatchInput := fmt.Sprintf(
		`{"path": %q, "edits": [{"oldText": %q, "newText": "z"}]}`,
		replaceAllFile, secretOld,
	)
	_, err = byName["edit_file"].Call(ctx, noMatchInput)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "Could not find exact match for edit:")
	assert.NotContains(t, err.Error(), secretOld)
}

func TestWriteToolsRecordMetricsOncePerCall(t *testing.T) {
	const chatID int64 = 424242
	ctx := requeststate.SetRequestIDInContext(
		context.Background(),
		requeststate.GenerateRequestID(chatID),
	)
	chatLabel := fmt.Sprintf("%d", chatID)

	cases := []struct {
		name  string
		setup func(t *testing.T, root string) string
	}{
		{
			name: "create_directory",
			setup: func(t *testing.T, root string) string {
				return fmt.Sprintf(`{"path": %q}`, filepath.Join(root, "metrics-dir"))
			},
		},
		{
			name: "write_file",
			setup: func(t *testing.T, root string) string {
				return fmt.Sprintf(`{"path": %q, "content": "data"}`, filepath.Join(root, "metrics-file.txt"))
			},
		},
		{
			name: "move_file",
			setup: func(t *testing.T, root string) string {
				src := filepath.Join(root, "metrics-src.txt")
				dst := filepath.Join(root, "metrics-dst.txt")
				fsTestWrite(t, src, "data")
				return fmt.Sprintf(`{"source": %q, "destination": %q}`, src, dst)
			},
		},
		{
			name: "edit_file",
			setup: func(t *testing.T, root string) string {
				file := filepath.Join(root, "metrics-edit.txt")
				fsTestWrite(t, file, "a\n")
				return fmt.Sprintf(`{"path": %q, "edits": [{"oldText": "a", "newText": "b"}]}`, file)
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			service, root := writeTestService(t)
			tool := writeToolsByName(t, service)[tc.name]
			successTuple := metrics.ToolCallsTotal.WithLabelValues(chatLabel, tc.name, string(resultSuccess))
			errorTuple := metrics.ToolCallsTotal.WithLabelValues(chatLabel, tc.name, string(metrics.ToolResultError))

			successBefore := testutil.ToFloat64(successTuple)
			errorBefore := testutil.ToFloat64(errorTuple)

			_, err := tool.Call(ctx, tc.setup(t, root))
			require.NoError(t, err)
			assert.Equal(t, successBefore+1, testutil.ToFloat64(successTuple))
			assert.Equal(t, errorBefore, testutil.ToFloat64(errorTuple))

			_, err = tool.Call(ctx, "{")
			require.Error(t, err)
			assert.Equal(t, errorBefore+1, testutil.ToFloat64(errorTuple))
			assert.Equal(t, successBefore+1, testutil.ToFloat64(successTuple))
		})
	}

	t.Run("missing chat id falls back to unknown", func(t *testing.T) {
		service, root := writeTestService(t)
		tool := writeToolsByName(t, service)["create_directory"]
		unknownTuple := metrics.ToolCallsTotal.WithLabelValues(
			"unknown",
			"create_directory",
			string(resultSuccess),
		)
		before := testutil.ToFloat64(unknownTuple)
		_, err := tool.Call(
			context.Background(),
			fmt.Sprintf(`{"path": %q}`, filepath.Join(root, "unknown-chat")),
		)
		require.NoError(t, err)
		assert.Equal(t, before+1, testutil.ToFloat64(unknownTuple))
	})
}

func TestWriteToolsConcurrentCalls(t *testing.T) {
	service, root := writeTestService(t)
	tools := writeToolsByName(t, service)
	ctx := context.Background()

	errs := make(chan error, 4)
	for i := 0; i < 4; i++ {
		go func(index int) {
			file := filepath.Join(root, fmt.Sprintf("concurrent-%d.txt", index))
			_, err := tools["write_file"].Call(
				ctx,
				fmt.Sprintf(`{"path": %q, "content": "value-%d"}`, file, index),
			)
			errs <- err
		}(i)
	}
	for i := 0; i < 4; i++ {
		require.NoError(t, <-errs)
	}
	for i := 0; i < 4; i++ {
		file := filepath.Join(root, fmt.Sprintf("concurrent-%d.txt", i))
		data, err := os.ReadFile(file)
		require.NoError(t, err)
		assert.Equal(t, fmt.Sprintf("value-%d", i), strings.TrimSpace(string(data)))
	}
}

func TestWriteToolsCanceledContextRecordsMetricErrorAndLeavesFilesystemUnchanged(t *testing.T) {
	const chatID int64 = 434343
	chatLabel := fmt.Sprintf("%d", chatID)
	baseCtx := requeststate.SetRequestIDInContext(
		context.Background(),
		requeststate.GenerateRequestID(chatID),
	)
	canceledCtx, cancel := context.WithCancel(baseCtx)
	cancel()

	cases := []struct {
		name   string
		tool   string
		setup  func(t *testing.T, root string) string
		verify func(t *testing.T, root string)
	}{
		{
			name: "create_directory",
			tool: "create_directory",
			setup: func(t *testing.T, root string) string {
				return fmt.Sprintf(`{"path": %q}`, filepath.Join(root, "canceled-dir", "nested"))
			},
			verify: func(t *testing.T, root string) {
				_, statErr := os.Stat(filepath.Join(root, "canceled-dir"))
				assert.True(t, os.IsNotExist(statErr))
			},
		},
		{
			name: "write_file new target",
			tool: "write_file",
			setup: func(t *testing.T, root string) string {
				return fmt.Sprintf(`{"path": %q, "content": "data"}`, filepath.Join(root, "canceled-file.txt"))
			},
			verify: func(t *testing.T, root string) {
				_, statErr := os.Stat(filepath.Join(root, "canceled-file.txt"))
				assert.True(t, os.IsNotExist(statErr))
			},
		},
		{
			name: "write_file existing target",
			tool: "write_file",
			setup: func(t *testing.T, root string) string {
				file := filepath.Join(root, "existing.txt")
				fsTestWrite(t, file, "original")
				return fmt.Sprintf(`{"path": %q, "content": "replacement"}`, file)
			},
			verify: func(t *testing.T, root string) {
				data, readErr := os.ReadFile(filepath.Join(root, "existing.txt"))
				require.NoError(t, readErr)
				assert.Equal(t, "original", string(data))
			},
		},
		{
			name: "move_file",
			tool: "move_file",
			setup: func(t *testing.T, root string) string {
				src := filepath.Join(root, "move-src.txt")
				dst := filepath.Join(root, "move-dst.txt")
				fsTestWrite(t, src, "source")
				return fmt.Sprintf(`{"source": %q, "destination": %q}`, src, dst)
			},
			verify: func(t *testing.T, root string) {
				data, readErr := os.ReadFile(filepath.Join(root, "move-src.txt"))
				require.NoError(t, readErr)
				assert.Equal(t, "source", string(data))
				_, statErr := os.Stat(filepath.Join(root, "move-dst.txt"))
				assert.True(t, os.IsNotExist(statErr))
			},
		},
		{
			name: "edit_file",
			tool: "edit_file",
			setup: func(t *testing.T, root string) string {
				file := filepath.Join(root, "edit-target.txt")
				fsTestWrite(t, file, "original\n")
				return fmt.Sprintf(
					`{"path": %q, "edits": [{"oldText": "original", "newText": "updated"}]}`,
					file,
				)
			},
			verify: func(t *testing.T, root string) {
				data, readErr := os.ReadFile(filepath.Join(root, "edit-target.txt"))
				require.NoError(t, readErr)
				assert.Equal(t, "original\n", string(data))
			},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			service, root := writeTestService(t)
			tool := writeToolsByName(t, service)[tc.tool]
			input := tc.setup(t, root)
			successTuple := metrics.ToolCallsTotal.WithLabelValues(chatLabel, tc.tool, string(resultSuccess))
			errorTuple := metrics.ToolCallsTotal.WithLabelValues(
				chatLabel,
				tc.tool,
				string(metrics.ToolResultError),
			)
			successBefore := testutil.ToFloat64(successTuple)
			errorBefore := testutil.ToFloat64(errorTuple)

			_, err := tool.Call(canceledCtx, input)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "canceled")
			assert.Contains(t, err.Error(), tc.tool)
			tc.verify(t, root)

			assert.Equal(t, errorBefore+1, testutil.ToFloat64(errorTuple))
			assert.Equal(t, successBefore, testutil.ToFloat64(successTuple))
		})
	}
}
