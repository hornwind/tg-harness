package toolsearch_test

import (
	"fmt"
	"slices"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// This file runs in the external test package because the internal one
// cannot import graphtools (graphtools reaches bboltstor, which imports
// toolsearch); the canonical name source is worth the import.

// fixtureView adapts a bare name to toolsearch.ToolView.
type fixtureView struct{ name string }

func (f fixtureView) Description() string { return "fixture surface" }

func (f fixtureView) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        f.name,
			Description: "fixture surface",
			Parameters:  map[string]any{"type": "object"},
		},
	}
}

// fixedRegistryView serves a fixed name set as the registry view.
type fixedRegistryView struct{ names []string }

func (v fixedRegistryView) ListTools() []string { return slices.Clone(v.names) }

func (v fixedRegistryView) GetOpenAISchemas() []llms.Tool {
	schemas := make([]llms.Tool, 0, len(v.names))
	for _, name := range v.names {
		schemas = append(schemas, fixtureView{name: name}.GetOpenAISchema())
	}
	return schemas
}

func (v fixedRegistryView) GetToolView(name string) (toolsearch.ToolView, error) {
	if slices.Contains(v.names, name) {
		return fixtureView{name: name}, nil
	}
	return nil, fmt.Errorf("tool not found: %s", name)
}

// TestGraphToolsNeverEnterDeferredCatalog pins catalog eagerness for the
// canonical graph-tool set: even when a graph name is explicitly offered
// through extra_deferred, Finalize keeps it eager while an ordinary
// deferred candidate still enters the catalog, so the offer was live and
// the refusal is the guard set's doing.
func TestGraphToolsNeverEnterDeferredCatalog(t *testing.T) {
	for _, name := range graphtools.ToolNames() {
		t.Run(name, func(t *testing.T) {
			view := fixedRegistryView{names: []string{name, "mcp_ok_x"}}
			cfg := config.ToolSearchConfig{
				Enabled:       true,
				ExtraDeferred: []string{name},
			}

			set := toolsearch.Finalize(cfg, toolsearch.DeriveCandidates(view, cfg), toolsearch.ResolvedSummaries{}, nil)
			require.NotNil(t, set)
			assert.False(t, set.IsDeferred(name),
				"a graph memory tool must stay eager even when offered via extra_deferred")
			assert.True(t, set.IsDeferred("mcp_ok_x"),
				"the control candidate must still defer, so the offer was live")
		})
	}
}
