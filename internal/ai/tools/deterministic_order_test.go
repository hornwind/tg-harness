package tools

import (
	"slices"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// The registry stores tools in a map, and Go randomizes map range order on
// every call. Each test below samples its method 50 times and pins the output
// to name-ascending order: with randomized per-call ordering, a handful of
// draws cannot all come out sorted, so the current implementation must fail.

// orderTestTools registers mock tools in deliberately non-alphabetical order
// so that a lucky map draw cannot accidentally match the sorted expectation.
var orderTestTools = []string{
	"zeta_tool", "alpha_tool", "mid_tool",
	"bravo_tool", "yankee_tool", "kilo_tool",
}

func TestGetOpenAITools_DeterministicNameOrder(t *testing.T) {
	registry := createTestRegistry(orderTestTools...)

	want := slices.Clone(orderTestTools)
	slices.Sort(want)

	for range 50 {
		schemas := registry.GetOpenAITools()
		require.Len(t, schemas, len(want))
		got := make([]string, 0, len(schemas))
		for _, s := range schemas {
			got = append(got, s.Function.Name)
		}
		assert.Equal(t, want, got,
			"GetOpenAITools must emit tools in ascending name order on every call")
	}
}

func TestListTools_DeterministicNameOrder(t *testing.T) {
	registry := createTestRegistry(orderTestTools...)

	want := slices.Clone(orderTestTools)
	slices.Sort(want)

	for range 50 {
		assert.Equal(t, want, registry.ListTools(),
			"ListTools must return names in ascending order on every call")
	}
}

func TestGetToolSchemas_Filtered_DeterministicNameOrder(t *testing.T) {
	registry := createTestRegistry(orderTestTools...)
	executor := &ToolExecutor{registry: registry}

	// includeOnly subset, again in non-alphabetical order
	includeWant := []string{"yankee_tool", "bravo_tool", "alpha_tool"}
	slices.Sort(includeWant)

	for range 50 {
		result := executor.GetToolSchemas(WithTools(includeWant...))
		require.Len(t, result, len(includeWant))
		got := make([]string, 0, len(result))
		for _, s := range result {
			got = append(got, s.Function.Name)
		}
		assert.Equal(t, includeWant, got,
			"filtered GetToolSchemas must return the include subset in ascending name order on every call")
	}

	// exclude case: everything except two tools, in name order
	excludeWant := slices.Clone(orderTestTools)
	slices.Sort(excludeWant)
	excludeWant = slices.DeleteFunc(excludeWant, func(n string) bool {
		return n == "zeta_tool" || n == "kilo_tool"
	})

	for range 50 {
		result := executor.GetToolSchemas(WithoutTools("zeta_tool", "kilo_tool"))
		require.Len(t, result, len(excludeWant))
		got := make([]string, 0, len(result))
		for _, s := range result {
			got = append(got, s.Function.Name)
		}
		assert.Equal(t, excludeWant, got,
			"filtered GetToolSchemas must return the exclude remainder in ascending name order on every call")
	}
}
