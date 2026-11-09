package toolprovider

import (
	"slices"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/tools"
)

// TestToolSearchPairExcluded pins the wiki-surface exclusion of the
// discovery pair: both names sit in DefaultExcludedTools, and with the pair
// actually registered it still never appears in the wiki tool declarations
// the provider serves.
func TestToolSearchPairExcluded(t *testing.T) {
	if !slices.Contains(DefaultExcludedTools, "search_tools") {
		t.Error("DefaultExcludedTools must contain search_tools")
	}
	if !slices.Contains(DefaultExcludedTools, "call_tool") {
		t.Error("DefaultExcludedTools must contain call_tool")
	}

	registry := tools.GetLangChainToolRegistry()
	for _, name := range []string{"search_tools", "call_tool"} {
		if err := registry.RegisterTool(&mockLangChainTool{name: name, description: "registered fixture"}); err != nil {
			t.Fatalf("failed to register %s: %v", name, err)
		}
		defer func(name string) {
			if err := registry.RemoveTool(name); err != nil {
				t.Errorf("failed to remove %s: %v", name, err)
			}
		}(name)
	}

	provider := &RegistryProvider{}
	declarations := provider.GetFilteredToolSchemas(DefaultExcludedTools...)
	names := make([]string, 0, len(declarations))
	for _, schema := range declarations {
		if schema.Function == nil {
			continue
		}
		names = append(names, schema.Function.Name)
	}

	if slices.Contains(names, "search_tools") || slices.Contains(names, "call_tool") {
		t.Errorf("wiki declarations must exclude the discovery pair, got %v", names)
	}

	// Control: without the exclusion list the registered pair would be
	// served, so the exclusion above is doing real work.
	unfiltered := provider.GetFilteredToolSchemas()
	var unfilteredNames []string
	for _, schema := range unfiltered {
		if schema.Function != nil {
			unfilteredNames = append(unfilteredNames, schema.Function.Name)
		}
	}
	if !slices.Contains(unfilteredNames, "search_tools") || !slices.Contains(unfilteredNames, "call_tool") {
		t.Errorf("control failed: the registered pair must be visible without the exclusion list, got %v", unfilteredNames)
	}
}

// TestGraphToolsExcluded pins the graph-memory tool names on the wiki
// provider surface: every name sits in DefaultExcludedTools, and with them
// actually registered the filtered declarations omit every one while the
// unfiltered control path still serves them.
func TestGraphToolsExcluded(t *testing.T) {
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
	for _, name := range graphNames {
		if !slices.Contains(DefaultExcludedTools, name) {
			t.Errorf("DefaultExcludedTools must contain %s", name)
		}
	}

	registry := tools.GetLangChainToolRegistry()
	for _, name := range graphNames {
		if err := registry.RegisterTool(&mockLangChainTool{name: name, description: "registered graph fixture"}); err != nil {
			t.Fatalf("failed to register %s: %v", name, err)
		}
		defer func(name string) {
			if err := registry.RemoveTool(name); err != nil {
				t.Errorf("failed to remove %s: %v", name, err)
			}
		}(name)
	}

	provider := &RegistryProvider{}
	declarations := provider.GetFilteredToolSchemas(DefaultExcludedTools...)
	filtered := make([]string, 0, len(declarations))
	for _, schema := range declarations {
		if schema.Function != nil {
			filtered = append(filtered, schema.Function.Name)
		}
	}
	for _, name := range graphNames {
		if slices.Contains(filtered, name) {
			t.Errorf("wiki declarations must exclude %s, got %v", name, filtered)
		}
	}

	// Control: without the exclusion list the registered fixtures are
	// served, so the exclusion above is doing real work.
	unfiltered := provider.GetFilteredToolSchemas()
	unfilteredNames := make([]string, 0, len(unfiltered))
	for _, schema := range unfiltered {
		if schema.Function != nil {
			unfilteredNames = append(unfilteredNames, schema.Function.Name)
		}
	}
	for _, name := range graphNames {
		if !slices.Contains(unfilteredNames, name) {
			t.Errorf("control failed: %s must be visible without the exclusion list, got %v", name, unfilteredNames)
		}
	}
}
