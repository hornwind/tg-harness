package tools

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/orchestrator"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

var filesystemToolNames = []string{
	"directory_size",
	"create_directory",
	"directory_tree",
	"list_allowed_directories",
	"list_directory",
	"list_directory_with_sizes",
	"get_file_info",
	"head_file",
	"tail_file",
	"read_file_lines",
	"read_multiple_files",
	"read_file",
	"edit_file",
	"move_file",
	"write_file",
	"search_files",
	"search_files_content",
}

func setFilesystemTestConfig(t *testing.T, cfg config.FilesystemConfig) {
	t.Helper()
	prev := config.GetConfig()
	config.SetConfig(&config.Config{Filesystem: cfg})
	t.Cleanup(func() { config.SetConfig(prev) })
}

func clearFilesystemRegistrations(t *testing.T) {
	t.Helper()
	registry := GetLangChainToolRegistry()
	for _, name := range filesystemToolNames {
		prior, priorErr := registry.GetTool(name)
		if priorErr == nil {
			require.NoError(t, registry.RemoveTool(name))
		}
		t.Cleanup(func() {
			if priorErr == nil {
				assert.NoError(t, registry.RegisterTool(prior))
				return
			}
			_ = registry.RemoveTool(name)
		})
	}
}

func TestFilesystemExposureDisabled(t *testing.T) {
	clearFilesystemRegistrations(t)
	setFilesystemTestConfig(t, config.FilesystemConfig{Enabled: false})

	executor, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err)
	t.Cleanup(func() { _ = executor.Close() })

	listed := executor.ListTools()
	allSchemaNames := schemaNames(executor.GetToolSchemas())
	filteredSchemaNames := schemaNames(executor.GetFilteredToolSchemas())
	aletheiaNames := make([]string, 0)
	for _, tool := range executor.aletheiaTools() {
		aletheiaNames = append(aletheiaNames, tool.Name())
	}

	for _, name := range filesystemToolNames {
		assert.NotContains(t, listed, name)
		assert.NotContains(t, allSchemaNames, name)
		assert.NotContains(t, filteredSchemaNames, name)
		assert.NotContains(t, aletheiaNames, name)

		_, err := executor.GetTool(name)
		assert.ErrorIs(t, err, ErrToolNotFound)
		_, err = executor.registry.GetTool(name)
		assert.ErrorIs(t, err, ErrToolNotFound)
	}
}

func TestFilesystemExposureEnabled(t *testing.T) {
	clearFilesystemRegistrations(t)
	setFilesystemTestConfig(t, config.FilesystemConfig{
		Enabled:            true,
		AllowedDirectories: []string{t.TempDir()},
	})

	executor, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err)
	t.Cleanup(func() { _ = executor.Close() })

	listed := executor.ListTools()
	schemas := executor.GetToolSchemas()
	allSchemaNames := schemaNames(schemas)
	filteredSchemaNames := schemaNames(executor.GetFilteredToolSchemas())
	schemaByName := make(map[string]llms.Tool, len(schemas))
	for _, schema := range schemas {
		if schema.Function != nil {
			schemaByName[schema.Function.Name] = schema
		}
	}
	aletheiaNames := make([]string, 0)
	for _, tool := range executor.aletheiaTools() {
		aletheiaNames = append(aletheiaNames, tool.Name())
	}

	exclusionLists := map[string][]string{
		"orchestrator.ExcludedTools":        orchestrator.ExcludedTools(),
		"lightweight.SubagentExcludedTools": lightweight.SubagentExcludedTools,
		"aletheiaExcludedToolNames":         aletheiaExcludedToolNames,
		"ScopeCron":                         toolsearch.ScopeExclusions(requeststate.ScopeCron, nil),
		"ScopeWiki":                         toolsearch.ScopeExclusions(requeststate.ScopeWiki, nil),
		"ScopeOrchestrator":                 toolsearch.ScopeExclusions(requeststate.ScopeOrchestrator, orchestrator.ExcludedTools()),
	}

	for _, name := range filesystemToolNames {
		assert.Contains(t, listed, name)
		assert.Contains(t, allSchemaNames, name)
		assert.Contains(t, filteredSchemaNames, name)
		assert.Contains(t, aletheiaNames, name)

		registered, getErr := executor.GetTool(name)
		require.NoError(t, getErr)
		require.NotNil(t, registered)
		assert.Equal(t, name, registered.Name())
		assert.NotEmpty(t, registered.Description())
		assert.False(t, registered.HasRequestScopedState())

		schema, ok := schemaByName[name]
		require.True(t, ok, "schema for %q must be exposed", name)
		require.NotNil(t, schema.Function)
		assert.Equal(t, name, schema.Function.Name)
		assert.NotEmpty(t, schema.Function.Description)
		params, ok := schema.Function.Parameters.(map[string]any)
		require.True(t, ok, "parameters for %q must be an object", name)
		assert.Equal(t, "object", params["type"])
		_, ok = params["properties"].(map[string]any)
		assert.True(t, ok, "properties for %q must be an object", name)

		for label, excluded := range exclusionLists {
			assert.NotContains(t, excluded, name, "exclusion list %s must not contain %q", label, name)
		}
	}

	for _, name := range []string{
		"read_media_file",
		"read_multiple_media_files",
		"find_empty_directories",
		"find_duplicate_files",
		"zip_files",
		"zip_directory",
		"unzip_file",
	} {
		assert.NotContains(t, listed, name, "unrequested reference tool %q must not be registered", name)
	}

	wikiExclusions := toolsearch.ScopeExclusions(requeststate.ScopeWiki, nil)
	assert.Contains(t, wikiExclusions, "mcp_rust-mcp-filesystem_search_files")
	assert.NotContains(t, wikiExclusions, "search_files")
	for _, name := range filesystemToolNames {
		assert.NotContains(t, wikiExclusions, name)
	}
}

func TestFilesystemExposureEnabledWithUnresolvedAllowedDirectories(t *testing.T) {
	for _, tc := range []struct {
		name       string
		allInvalid bool
	}{
		{name: "empty"},
		{name: "all_invalid", allInvalid: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			clearFilesystemRegistrations(t)
			var dirs []string
			if tc.allInvalid {
				dirs = []string{"", "   ", filepath.Join(t.TempDir(), "missing")}
			}
			setFilesystemTestConfig(t, config.FilesystemConfig{
				Enabled:            true,
				AllowedDirectories: dirs,
			})

			executor, err := NewToolExecutor(newMockRepository())
			require.NoError(t, err)
			t.Cleanup(func() { _ = executor.Close() })

			listed := executor.ListTools()
			for _, name := range filesystemToolNames {
				assert.Contains(t, listed, name)
			}
		})
	}
}

func TestFilesystemSchemaValidationAndMalformedJSON(t *testing.T) {
	clearFilesystemRegistrations(t)
	setFilesystemTestConfig(t, config.FilesystemConfig{
		Enabled:            true,
		AllowedDirectories: []string{t.TempDir()},
	})

	executor, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err)
	t.Cleanup(func() { _ = executor.Close() })

	schemaByName := make(map[string]llms.Tool)
	for _, schema := range executor.GetToolSchemas() {
		if schema.Function != nil {
			schemaByName[schema.Function.Name] = schema
		}
	}

	for _, name := range filesystemToolNames {
		schema, ok := schemaByName[name]
		require.True(t, ok, "schema for %q must be exposed", name)
		require.NotNil(t, schema.Function)
		params, ok := schema.Function.Parameters.(map[string]any)
		require.True(t, ok, "parameters for %q must be an object", name)

		registered, getErr := executor.GetTool(name)
		require.NoError(t, getErr)

		required, hasRequired := params["required"].([]string)
		if !hasRequired {
			assert.Equal(t, "list_allowed_directories", name)
			assert.NoError(t, registered.ValidateParameters(map[string]any{}))
		} else {
			require.NotEmpty(t, required)
			validateErr := registered.ValidateParameters(map[string]any{})
			require.Error(t, validateErr)
			namedRequired := false
			for _, param := range required {
				if strings.Contains(validateErr.Error(), param) {
					namedRequired = true
					break
				}
			}
			assert.True(t, namedRequired, "tool %q validation error %q must name a required parameter", name, validateErr.Error())
		}

		_, callErr := executor.ProcessToolCall(t.Context(), llms.ToolCall{
			ID: name,
			FunctionCall: &llms.FunctionCall{
				Name:      name,
				Arguments: "{not-json",
			},
		})
		require.Error(t, callErr)
		assert.Contains(t, callErr.Error(), name)
		assert.Contains(t, callErr.Error(), "JSON")
		assert.Contains(t, callErr.Error(), "retry")
	}
}

func TestFilesystemExecutorSmoke(t *testing.T) {
	clearFilesystemRegistrations(t)
	root := t.TempDir()
	notePath := filepath.Join(root, "note.txt")
	require.NoError(t, os.WriteFile(notePath, []byte("alpha\nbeta\n"), 0o644))
	require.NoError(t, os.WriteFile(filepath.Join(root, "other.md"), []byte("other\n"), 0o644))
	canonicalRoot, err := filepath.EvalSymlinks(root)
	require.NoError(t, err)

	setFilesystemTestConfig(t, config.FilesystemConfig{
		Enabled:            true,
		AllowedDirectories: []string{root},
	})

	executor, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err)
	t.Cleanup(func() { _ = executor.Close() })

	call := func(name string, args map[string]any) string {
		t.Helper()
		rawArgs, marshalErr := json.Marshal(args)
		require.NoError(t, marshalErr)
		result, callErr := executor.ProcessToolCall(t.Context(), llms.ToolCall{
			ID:   name,
			Type: "function",
			FunctionCall: &llms.FunctionCall{
				Name:      name,
				Arguments: string(rawArgs),
			},
		})
		require.NoError(t, callErr, "tool %s failed", name)
		text, ok := result.(string)
		require.True(t, ok, "tool %s returned %T, want string", name, result)
		return text
	}

	allowed := call("list_allowed_directories", map[string]any{})
	assert.Contains(t, allowed, canonicalRoot)

	listed := call("list_directory", map[string]any{"path": root})
	assert.Contains(t, listed, "[FILE] note.txt")
	assert.Contains(t, listed, "[FILE] other.md")

	found := call("search_files", map[string]any{"path": root, "pattern": "*.txt"})
	assert.Contains(t, found, "note.txt")
	assert.NotContains(t, found, "other.md")

	read := call("read_file", map[string]any{"path": notePath})
	assert.Equal(t, "alpha\nbeta\n", read)

	dryRun := call("edit_file", map[string]any{
		"path": notePath,
		"edits": []map[string]string{
			{"oldText": "beta", "newText": "gamma"},
		},
		"dryRun": true,
	})
	assert.Contains(t, dryRun, "Index:")
	assert.Contains(t, dryRun, "-beta")
	assert.Contains(t, dryRun, "+gamma")

	onDisk, readErr := os.ReadFile(notePath)
	require.NoError(t, readErr)
	assert.Equal(t, "alpha\nbeta\n", string(onDisk))

	edited := call("edit_file", map[string]any{
		"path": notePath,
		"edits": []map[string]string{
			{"oldText": "beta", "newText": "gamma"},
		},
	})
	assert.Contains(t, edited, "Index:")
	assert.Contains(t, edited, "-beta")
	assert.Contains(t, edited, "+gamma")

	onDisk, readErr = os.ReadFile(notePath)
	require.NoError(t, readErr)
	assert.Equal(t, "alpha\ngamma\n", string(onDisk))
}
