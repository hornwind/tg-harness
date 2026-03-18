package tools

import (
	"context"
	"slices"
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

// ============================================================================
// Integration Tests with Real Registered Tools
// ============================================================================

// These tests verify filter behavior with actual registered tool names,
// catching issues where users use incorrect names (e.g., "plan" instead of "thinking_plan").

// knownToolNames contains the actual registered tool names in the system.
// These are used for integration tests that verify filtering works with real tools.
var knownToolNames = struct {
	SequentialThinking string
	Plan               string
	Criticize          string
	ImageGeneration    string
	Task               string
	ScheduleReminder   string
	LoadSkill          string
	Aletheia           string
}{
	SequentialThinking: "sequentialthinking",
	Plan:               "thinking_plan",
	Criticize:          "thinking_criticize",
	ImageGeneration:    "image_generation",
	Task:               "Task",
	ScheduleReminder:   "schedule_reminder",
	LoadSkill:          "load_skill",
	Aletheia:           "aletheia_solve",
}

// TestGetToolSchemas_NoFilter_ReturnsAllRegisteredTools verifies that calling
// GetToolSchemas without filter options returns all registered tools.
func TestGetToolSchemas_NoFilter_ReturnsAllRegisteredTools(t *testing.T) {
	setupTestConfig(t)

	// Setup: Create executor with real tools
	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err, "NewToolExecutor should not return an error")
	require.NotNil(t, executor, "executor should not be nil")

	// Get all tool names for reference
	allToolNames := executor.ListTools()
	require.NotEmpty(t, allToolNames, "Registry should have registered tools")

	// Call GetToolSchemas without options
	result := executor.GetToolSchemas()

	// Verify: Number of schemas matches number of tools
	assert.Len(t, result, len(allToolNames),
		"GetToolSchemas without options should return all registered tools")

	// Verify: Each schema corresponds to a registered tool
	resultNames := make(map[string]bool)
	for _, schema := range result {
		resultNames[schema.Function.Name] = true
	}

	for _, name := range allToolNames {
		assert.True(t, resultNames[name],
			"Tool '%s' should be present in GetToolSchemas result", name)
	}

	t.Logf("No filter returned %d tools: %v", len(result), allToolNames)
}

// TestGetToolSchemas_RealToolNames_WithTools verifies that filtering with actual
// registered tool names works correctly.
func TestGetToolSchemas_RealToolNames_WithTools(t *testing.T) {
	setupTestConfig(t)

	// Setup: Create executor with real tools
	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// Get all tool names to check which tools are available
	allToolNames := executor.ListTools()
	availableTools := make(map[string]bool)
	for _, name := range allToolNames {
		availableTools[name] = true
	}

	// Build list of tools to filter that are actually registered
	toolsToFilter := []string{
		knownToolNames.SequentialThinking,
		knownToolNames.Plan,
	}

	// Filter to only include tools that are actually registered
	var availableToFilter []string
	for _, name := range toolsToFilter {
		if availableTools[name] {
			availableToFilter = append(availableToFilter, name)
		}
	}

	if len(availableToFilter) < 2 {
		t.Skipf("Need at least 2 of %v tools registered, got %d", toolsToFilter, len(availableToFilter))
	}

	// Call GetToolSchemas with real tool names
	result := executor.GetToolSchemas(WithTools(availableToFilter...))

	// Verify: Returns exactly the requested tools
	assert.Len(t, result, len(availableToFilter),
		"Should return exactly %d filtered tools", len(availableToFilter))

	// Verify: Correct tool names in result
	resultNames := make(map[string]bool)
	for _, schema := range result {
		resultNames[schema.Function.Name] = true
	}

	for _, name := range availableToFilter {
		assert.True(t, resultNames[name],
			"Tool '%s' should be present in filtered result", name)
	}

	t.Logf("Filtered to %d tools: %v", len(result), availableToFilter)
}

// TestGetToolSchemas_NameMismatch_ReturnsEmpty verifies that using incorrect
// tool names returns empty results (the actual root cause of the bug report).
func TestGetToolSchemas_NameMismatch_ReturnsEmpty(t *testing.T) {
	setupTestConfig(t)

	// Setup: Create executor with real tools
	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// Table-driven test cases for common name mismatches
	testCases := []struct {
		name            string
		inputName       string
		correctName     string
		shouldBePresent bool
	}{
		{
			name:            "plan_vs_thinking_plan",
			inputName:       "plan",
			correctName:     knownToolNames.Plan,
			shouldBePresent: false,
		},
		{
			name:            "criticize_vs_thinking_criticize",
			inputName:       "criticize",
			correctName:     knownToolNames.Criticize,
			shouldBePresent: false,
		},
		{
			name:            "sequential_thinking_vs_sequentialthinking",
			inputName:       "sequential_thinking",
			correctName:     knownToolNames.SequentialThinking,
			shouldBePresent: false,
		},
		{
			name:            "image_generation_correct",
			inputName:       knownToolNames.ImageGeneration,
			correctName:     knownToolNames.ImageGeneration,
			shouldBePresent: true,
		},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			// Call GetToolSchemas with the input name
			result := executor.GetToolSchemas(WithTools(tc.inputName))

			if tc.shouldBePresent {
				// Verify: Correct name should return the tool
				assert.Len(t, result, 1,
					"Correct name '%s' should return exactly 1 tool", tc.inputName)
				if len(result) > 0 {
					assert.Equal(t, tc.correctName, result[0].Function.Name,
						"Returned tool name should match")
				}
			} else {
				// Verify: Incorrect name returns empty (logs warning but no error)
				assert.Len(t, result, 0,
					"Incorrect name '%s' should return empty (should be '%s')",
					tc.inputName, tc.correctName)
			}
		})
	}
}

// TestGetToolSchemas_CaseSensitive verifies that tool name filtering is case-sensitive.
func TestGetToolSchemas_CaseSensitive(t *testing.T) {
	setupTestConfig(t)

	// Setup: Create executor with real tools
	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// Check if Task tool is registered (it has capital T)
	allToolNames := executor.ListTools()
	hasTaskTool := slices.Contains(allToolNames, knownToolNames.Task)

	if !hasTaskTool {
		t.Skipf("Task tool not registered, skipping case sensitivity test")
	}

	// Test: lowercase "task" should NOT match "Task"
	t.Run("lowercase_task", func(t *testing.T) {
		result := executor.GetToolSchemas(WithTools("task"))
		assert.Len(t, result, 0,
			"Lowercase 'task' should NOT match 'Task' (case-sensitive)")
	})

	// Test: correct case "Task" should match
	t.Run("correct_Task", func(t *testing.T) {
		result := executor.GetToolSchemas(WithTools(knownToolNames.Task))
		assert.Len(t, result, 1,
			"Correct case 'Task' should return exactly 1 tool")
		if len(result) > 0 {
			assert.Equal(t, knownToolNames.Task, result[0].Function.Name)
		}
	})
}

// TestGetToolSchemas_AllRegisteredToolsAccessible verifies that each registered
// tool can be retrieved individually via GetToolSchemas.
func TestGetToolSchemas_AllRegisteredToolsAccessible(t *testing.T) {
	setupTestConfig(t)

	// Setup: Create executor with real tools
	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// Get all registered tools
	allToolNames := executor.ListTools()
	require.NotEmpty(t, allToolNames, "Registry should have registered tools")

	// For each registered tool, verify it can be retrieved via filter
	for _, toolName := range allToolNames {
		t.Run(toolName, func(t *testing.T) {
			result := executor.GetToolSchemas(WithTools(toolName))

			assert.Len(t, result, 1,
				"Tool '%s' should be retrievable via GetToolSchemas", toolName)

			if len(result) > 0 {
				assert.Equal(t, toolName, result[0].Function.Name,
					"Returned tool name should match requested name")
			}
		})
	}
}

// TestGetToolSchemas_MixedValidInvalid_ReturnsOnlyValid verifies that mixing
// valid and invalid tool names returns only the valid ones.
func TestGetToolSchemas_MixedValidInvalid_ReturnsOnlyValid(t *testing.T) {
	setupTestConfig(t)

	// Setup: Create executor with real tools
	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// Get available tools
	allToolNames := executor.ListTools()
	availableTools := make(map[string]bool)
	for _, name := range allToolNames {
		availableTools[name] = true
	}

	// Check if sequentialthinking is available
	if !availableTools[knownToolNames.SequentialThinking] {
		t.Skip("sequentialthinking tool not registered")
	}

	// Mix of valid and invalid names
	mixedNames := []string{
		knownToolNames.SequentialThinking, // valid
		"nonexistent_tool_12345",          // invalid
		"plan",                            // invalid (should be thinking_plan)
	}

	// Call GetToolSchemas with mixed names
	result := executor.GetToolSchemas(WithTools(mixedNames...))

	// Verify: Only the valid tool is returned
	assert.Len(t, result, 1,
		"Should return only 1 valid tool from mixed input")

	if len(result) > 0 {
		assert.Equal(t, knownToolNames.SequentialThinking, result[0].Function.Name,
			"Only valid tool should be returned")
	}

	t.Logf("Mixed input %v returned %d tools (invalid names are logged as warnings)",
		mixedNames, len(result))
}

// TestGetToolSchemas_MCPToolNames verifies MCP tool naming pattern if MCP is enabled.
// MCP tools follow the pattern: mcp_<server>_<tool>
func TestGetToolSchemas_MCPToolNames(t *testing.T) {
	setupTestConfig(t)

	// Setup: Create executor with real tools
	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// Find MCP tools (they follow mcp_<server>_<tool> pattern)
	allToolNames := executor.ListTools()
	var mcpTools []string
	for _, name := range allToolNames {
		// MCP tools are prefixed with "mcp_"
		if len(name) > 4 && name[:4] == "mcp_" {
			mcpTools = append(mcpTools, name)
		}
	}

	if len(mcpTools) == 0 {
		t.Skip("No MCP tools registered, skipping MCP tool name test")
	}

	t.Logf("Found %d MCP tools: %v", len(mcpTools), mcpTools)

	// Test: Each MCP tool can be retrieved via filter
	for _, mcpTool := range mcpTools {
		t.Run(mcpTool, func(t *testing.T) {
			result := executor.GetToolSchemas(WithTools(mcpTool))

			assert.Len(t, result, 1,
				"MCP tool '%s' should be retrievable via GetToolSchemas", mcpTool)

			if len(result) > 0 {
				assert.Equal(t, mcpTool, result[0].Function.Name)
			}
		})
	}
}
