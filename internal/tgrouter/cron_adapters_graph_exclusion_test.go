package tgrouter

import (
	"context"
	"path/filepath"
	"slices"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/tasktool"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// cronWireFixtureTool is a registry fixture proving the adapter's schema
// paths really filter: the names are visible unfiltered and must still
// never reach the cron wire.
type cronWireFixtureTool struct{ name string }

func (t *cronWireFixtureTool) Name() string        { return t.name }
func (t *cronWireFixtureTool) Description() string { return "cron wire fixture" }
func (t *cronWireFixtureTool) Call(_ context.Context, _ string) (string, error) {
	return "unused", nil
}
func (t *cronWireFixtureTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.name,
			Description: "cron wire fixture",
			Parameters: map[string]any{
				"type":       "object",
				"properties": map[string]any{},
			},
		},
	}
}
func (t *cronWireFixtureTool) ValidateParameters(_ map[string]any) error { return nil }
func (t *cronWireFixtureTool) HasRequestScopedState() bool               { return false }

// cronWireConfig installs the minimal config the tool executor's
// constructor reads, mirroring the tools package's test setup.
func cronWireConfig(t *testing.T) {
	t.Helper()
	if config.IsInitialized() {
		return
	}
	config.SetConfig(&config.Config{
		TgToken:      "test_token",
		DBPath:       "/tmp/test.db",
		Models:       []config.ModelConfig{},
		OpenAIAPIKey: "test_api_key",
		LogLevel:     "error",
		ImageGeneration: config.ImageGenerationConfig{
			Endpoint: "https://127.0.0.1:8080",
			Model:    "qwen-image-3.0",
		},
		ImagesDir: "/tmp/generated_images",
	})
}

// TestCronAdapter_SchemaPathsExcludeGraphAndTaskTools pins the wire-level
// composed exclusion: through BOTH adapter schema paths the cron wire omits
// the task tools and the graph memory names, while a control fixture
// survives and the executor's unfiltered array still carries everything,
// so the filtering is the adapter's doing, not empty fixtures. A verbatim
// forward in GetFilteredToolSchemas would re-expose the task tools here.
func TestCronAdapter_SchemaPathsExcludeGraphAndTaskTools(t *testing.T) {
	cronWireConfig(t)

	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "data.db"), "contexts")
	require.NoError(t, err)
	t.Cleanup(func() { _ = repo.DB.Close() })

	executor, err := tools.NewToolExecutor(repo)
	require.NoError(t, err)

	// The executor construction started the orchestrator sweeper; stop it
	// so the test leaves no goroutine behind.
	if agentTool, lookupErr := tools.GetLangChainToolRegistry().GetTool("agent"); lookupErr == nil {
		if stoppable, ok := agentTool.(interface{ Stop() }); ok {
			t.Cleanup(stoppable.Stop)
		}
	}

	graphNames := []string{
		"add_memory",
		"search_nodes",
		"search_memory_facts",
		"get_episodes",
		"delete_entity_edge",
		"get_episode_entities",
		"delete_episode",
		"add_triplet",
		"delete_entity_node",
	}
	const control = "cron_wire_probe"
	fixtures := append(slices.Clone(graphNames), control)
	registry := tools.GetLangChainToolRegistry()
	for _, name := range fixtures {
		require.NoErrorf(t, registry.RegisterTool(&cronWireFixtureTool{name: name}), "registering fixture %s", name)
		t.Cleanup(func() { _ = registry.RemoveTool(name) })
	}

	adapter := newCronToolExecutorAdapter(executor)

	schemaNames := func(schemas []llms.Tool) []string {
		names := make([]string, 0, len(schemas))
		for _, schema := range schemas {
			if schema.Function != nil {
				names = append(names, schema.Function.Name)
			}
		}
		return names
	}

	// Control: without exclusions every fixture is visible, so the
	// assertions below are the adapter's filtering doing real work.
	unfiltered := schemaNames(executor.GetFilteredToolSchemas())
	for _, name := range fixtures {
		assert.Contains(t, unfiltered, name)
	}
	for _, name := range tasktool.ToolNames {
		assert.Contains(t, unfiltered, name)
	}

	paths := []struct {
		label   string
		schemas []llms.Tool
	}{
		{"GetToolSchemas", adapter.GetToolSchemas()},
		{"GetFilteredToolSchemas with the controller's exclusion input", adapter.GetFilteredToolSchemas(lightweight.SubagentExcludedTools...)},
	}
	for _, path := range paths {
		got := schemaNames(path.schemas)
		for _, name := range graphNames {
			assert.NotContainsf(t, got, name, "%s: graph memory tools must stay off the cron wire", path.label)
		}
		for _, name := range tasktool.ToolNames {
			assert.NotContainsf(t, got, name, "%s: task tools must stay off the cron wire", path.label)
		}
		assert.Containsf(t, got, control, "%s: the control fixture survives", path.label)
	}
}
