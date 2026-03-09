package tools

import (
	"context"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tmc/langchaingo/llms"
)

// mockTool is a simple test tool implementation
type mockTool struct {
	name string
}

func (t *mockTool) Name() string                                                { return t.name }
func (t *mockTool) Description() string                                         { return "mock tool" }
func (t *mockTool) Call(ctx context.Context, input string) (string, error)      { return "", nil }
func (t *mockTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.name,
			Description: "mock tool",
		},
	}
}
func (t *mockTool) ValidateParameters(params map[string]any) error { return nil }
func (t *mockTool) HasRequestScopedState() bool                           { return false }

// createTestRegistry creates a registry with mock tools for testing
func createTestRegistry(toolNames ...string) *LangChainToolRegistry {
	registry := NewLangChainToolRegistry()
	for _, name := range toolNames {
		tool := &mockTool{name: name}
		_ = registry.RegisterTool(tool)
	}
	return registry
}

func TestGetToolSchemas_NoOptions_ReturnsAllTools(t *testing.T) {
	// Setup: Create registry with tools "a", "b", "c"
	registry := createTestRegistry("a", "b", "c")
	executor := &ToolExecutor{registry: registry}

	// Call without options
	result := executor.GetToolSchemas()

	// Verify: All tools returned
	assert.Len(t, result, 3, "Should return all 3 tools without filter options")

	// Verify tool names
	toolNames := make(map[string]bool)
	for _, tool := range result {
		toolNames[tool.Function.Name] = true
	}
	assert.True(t, toolNames["a"], "Tool 'a' should be present")
	assert.True(t, toolNames["b"], "Tool 'b' should be present")
	assert.True(t, toolNames["c"], "Tool 'c' should be present")
}

func TestGetToolSchemas_WithTools_FiltersCorrectly(t *testing.T) {
	// Setup: Create registry with tools "a", "b", "c"
	registry := createTestRegistry("a", "b", "c")
	executor := &ToolExecutor{registry: registry}

	// Call with WithTools filter
	result := executor.GetToolSchemas(WithTools("a", "b"))

	// Verify: Only tools "a" and "b" returned
	assert.Len(t, result, 2, "Should return only 2 filtered tools")

	// Verify tool names
	toolNames := make(map[string]bool)
	for _, tool := range result {
		toolNames[tool.Function.Name] = true
	}
	assert.True(t, toolNames["a"], "Tool 'a' should be present")
	assert.True(t, toolNames["b"], "Tool 'b' should be present")
	assert.False(t, toolNames["c"], "Tool 'c' should NOT be present")
}

func TestGetToolSchemas_WithoutTools_ExcludesCorrectly(t *testing.T) {
	// Setup: Create registry with tools "a", "b", "c"
	registry := createTestRegistry("a", "b", "c")
	executor := &ToolExecutor{registry: registry}

	// Call with WithoutTools filter
	result := executor.GetToolSchemas(WithoutTools("c"))

	// Verify: Only tools "a" and "b" returned
	assert.Len(t, result, 2, "Should return 2 tools after exclusion")

	// Verify tool names
	toolNames := make(map[string]bool)
	for _, tool := range result {
		toolNames[tool.Function.Name] = true
	}
	assert.True(t, toolNames["a"], "Tool 'a' should be present")
	assert.True(t, toolNames["b"], "Tool 'b' should be present")
	assert.False(t, toolNames["c"], "Tool 'c' should be excluded")
}

func TestGetToolSchemas_CombinedOptions_AppliesInSequence(t *testing.T) {
	// Setup: Create registry with tools "a", "b", "c", "d"
	registry := createTestRegistry("a", "b", "c", "d")
	executor := &ToolExecutor{registry: registry}

	// Call with both WithTools and WithoutTools
	// includeOnly: a, b, c
	// exclude: b
	// expected: a, c
	result := executor.GetToolSchemas(
		WithTools("a", "b", "c"),
		WithoutTools("b"),
	)

	// Verify: Only tool "a" and "c" returned (includeOnly first, then exclude)
	assert.Len(t, result, 2, "Should return 2 tools after combined filtering")

	// Verify tool names
	toolNames := make(map[string]bool)
	for _, tool := range result {
		toolNames[tool.Function.Name] = true
	}
	assert.True(t, toolNames["a"], "Tool 'a' should be present")
	assert.False(t, toolNames["b"], "Tool 'b' should be excluded")
	assert.True(t, toolNames["c"], "Tool 'c' should be present")
	assert.False(t, toolNames["d"], "Tool 'd' should not be in includeOnly set")
}

func TestGetToolSchemas_NonExistentTools_LogsWarning(t *testing.T) {
	// Setup: Create registry with tools "a", "b"
	registry := createTestRegistry("a", "b")
	executor := &ToolExecutor{registry: registry}

	// Call with non-existent tool name
	// Should not error, just log warning
	result := executor.GetToolSchemas(WithTools("nonexistent"))

	// Verify: Returns empty list (no matches)
	assert.Len(t, result, 0, "Should return empty list for non-existent tools")

	// Call with WithoutTools for non-existent (should also not error)
	result2 := executor.GetToolSchemas(WithoutTools("nonexistent"))

	// Verify: Returns all tools (exclusion has no effect)
	assert.Len(t, result2, 2, "Should return all tools when excluding non-existent tool")
}

func TestGetToolSchemas_EmptyWithTools_ReturnsEmptyList(t *testing.T) {
	// Setup: Create registry with tools "a", "b"
	registry := createTestRegistry("a", "b")
	executor := &ToolExecutor{registry: registry}

	// Call with empty WithTools (valid edge case)
	result := executor.GetToolSchemas(WithTools())

	// Verify: Returns empty list
	assert.Len(t, result, 0, "Empty WithTools should return empty list")
}

func TestGetToolSchemas_EmptyWithoutTools_ReturnsAllTools(t *testing.T) {
	// Setup: Create registry with tools "a", "b"
	registry := createTestRegistry("a", "b")
	executor := &ToolExecutor{registry: registry}

	// Call with empty WithoutTools (should be no-op)
	result := executor.GetToolSchemas(WithoutTools())

	// Verify: Returns all tools
	assert.Len(t, result, 2, "Empty WithoutTools should return all tools")
}

func TestGetToolSchemas_EmptyRegistry_ReturnsEmptyList(t *testing.T) {
	// Setup: Create empty registry
	registry := NewLangChainToolRegistry()
	executor := &ToolExecutor{registry: registry}

	// Call with various options
	result1 := executor.GetToolSchemas()
	result2 := executor.GetToolSchemas(WithTools("a"))
	result3 := executor.GetToolSchemas(WithoutTools("a"))

	// Verify: All return empty list
	assert.Len(t, result1, 0, "Empty registry should return empty list (no options)")
	assert.Len(t, result2, 0, "Empty registry should return empty list (WithTools)")
	assert.Len(t, result3, 0, "Empty registry should return empty list (WithoutTools)")
}

func TestWithTools_MultipleCalls_Cumulative(t *testing.T) {
	// Setup: Create registry with tools "a", "b", "c"
	registry := createTestRegistry("a", "b", "c")
	executor := &ToolExecutor{registry: registry}

	// Multiple WithTools options should be cumulative
	result := executor.GetToolSchemas(
		WithTools("a"),
		WithTools("b"),
	)

	// Verify: Both "a" and "b" are included
	require.Len(t, result, 2, "Multiple WithTools should be cumulative")

	toolNames := make(map[string]bool)
	for _, tool := range result {
		toolNames[tool.Function.Name] = true
	}
	assert.True(t, toolNames["a"], "Tool 'a' should be present")
	assert.True(t, toolNames["b"], "Tool 'b' should be present")
}

func TestWithoutTools_MultipleCalls_Cumulative(t *testing.T) {
	// Setup: Create registry with tools "a", "b", "c", "d"
	registry := createTestRegistry("a", "b", "c", "d")
	executor := &ToolExecutor{registry: registry}

	// Multiple WithoutTools options should be cumulative
	result := executor.GetToolSchemas(
		WithoutTools("a"),
		WithoutTools("b"),
	)

	// Verify: Both "a" and "b" are excluded
	require.Len(t, result, 2, "Multiple WithoutTools should be cumulative")

	toolNames := make(map[string]bool)
	for _, tool := range result {
		toolNames[tool.Function.Name] = true
	}
	assert.False(t, toolNames["a"], "Tool 'a' should be excluded")
	assert.False(t, toolNames["b"], "Tool 'b' should be excluded")
	assert.True(t, toolNames["c"], "Tool 'c' should be present")
	assert.True(t, toolNames["d"], "Tool 'd' should be present")
}
