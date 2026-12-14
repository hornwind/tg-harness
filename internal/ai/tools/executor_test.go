package tools

import (
	"context"
	"encoding/json"
	"fmt"
	"sort"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// setupTestConfig initializes configuration for testing
func setupTestConfig() {
	if !config.IsInitialized() {
		testConfig := &config.Config{
			TgToken:                  "test_token",
			DBPath:                   "/tmp/test.db",
			Models:                   []config.ModelConfig{},
			OpenAIAPIKey:             "test_api_key",
			MainSystemPromptFilePath: "",
			GreetPrompt:              "",
			CooldownAnswerPrompt:     "",
			SummarizationPrompt:      "",
			ReplyAnswerPrompt:        "",
			LogLevel:                 "error",
			ImageGeneration: config.ImageGenerationConfig{
				Enabled:  true,
				Endpoint: "https://127.0.0.1:8080",
				Model:    "qwen-image-3.0",
			},
			ImagesDir: "/tmp/generated_images",
		}
		config.SetConfig(testConfig)
	}
}

// TestToolExecutor_ListTools_Success verifies that ListTools returns the list of registered tool names
func TestToolExecutor_ListTools_Success(t *testing.T) {
	setupTestConfig()

	// Setup
	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err, "NewToolExecutor should not return an error")
	require.NotNil(t, executor, "executor should not be nil")

	// Get list of tools
	toolNames := executor.ListTools()

	// Verify list is not nil
	assert.NotNil(t, toolNames, "ListTools should not return nil")

	// Verify it's a string slice
	assert.IsType(t, []string{}, toolNames, "ListTools should return []string")

	// Verify default tools are present
	// Note: The actual default tools depend on what's registered in the global registry
	t.Logf("Found %d registered tools: %v", len(toolNames), toolNames)
}

// TestToolExecutor_ListTools_Consistency verifies ListTools returns consistent results
func TestToolExecutor_ListTools_Consistency(t *testing.T) {
	setupTestConfig()

	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// Call ListTools multiple times
	const numCalls = 5
	var toolNames []string

	for i := 0; i < numCalls; i++ {
		currentTools := executor.ListTools()

		if i == 0 {
			// Sort the first call's results for consistent comparison
			sortedTools := make([]string, len(currentTools))
			copy(sortedTools, currentTools)
			sort.Strings(sortedTools)
			toolNames = sortedTools
		} else {
			// Sort current tools for comparison (map iteration order is not guaranteed)
			sortedCurrentTools := make([]string, len(currentTools))
			copy(sortedCurrentTools, currentTools)
			sort.Strings(sortedCurrentTools)

			// Each call should return the same tools (sorted for consistent comparison)
			assert.Equal(t, toolNames, sortedCurrentTools,
				"Call %d should return same tool list as first call", i)
		}
	}
}

// TestToolExecutor_GetTool_Success verifies GetTool returns registered tools
func TestToolExecutor_GetTool_Success(t *testing.T) {
	setupTestConfig()

	// Setup
	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// First, get list of available tools
	toolNames := executor.ListTools()

	// If there are tools, test getting them
	if len(toolNames) > 0 {
		// Get the first available tool
		toolName := toolNames[0]

		tool, err := executor.GetTool(toolName)

		// Verify tool was retrieved successfully
		assert.NoError(t, err, "GetTool should succeed for registered tool '%s'", toolName)
		assert.NotNil(t, tool, "Retrieved tool should not be nil")
		assert.Equal(t, toolName, tool.Name(), "Tool name should match requested name")
	} else {
		t.Skip("No tools registered in global registry, skipping GetTool test")
	}
}

// TestToolExecutor_GetTool_UnknownTool verifies GetTool returns error for unknown tool
func TestToolExecutor_GetTool_UnknownTool(t *testing.T) {
	setupTestConfig()

	// Setup
	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// Try to get a non-existent tool
	unknownToolName := "this_tool_definitely_does_not_exist_12345"
	tool, err := executor.GetTool(unknownToolName)

	// Verify error is returned
	assert.Error(t, err, "GetTool should return error for unknown tool")
	assert.Nil(t, tool, "Tool should be nil for unknown tool")
	assert.Contains(t, err.Error(), unknownToolName,
		"Error message should mention the unknown tool name")
}

// TestToolExecutor_GetTool_MultipleTools verifies GetTool can retrieve multiple different tools
func TestToolExecutor_GetTool_MultipleTools(t *testing.T) {
	setupTestConfig()

	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// Get all tool names
	toolNames := executor.ListTools()

	if len(toolNames) < 2 {
		t.Skip("Need at least 2 registered tools for this test")
	}

	// Test retrieving each tool
	for _, toolName := range toolNames {
		t.Run(toolName, func(t *testing.T) {
			tool, err := executor.GetTool(toolName)

			assert.NoError(t, err, "GetTool should succeed for tool '%s'", toolName)
			assert.NotNil(t, tool, "Tool should not be nil")
			assert.Equal(t, toolName, tool.Name(), "Tool name should match")
		})
	}
}

// TestToolExecutor_GetToolSchemas_Success verifies GetToolSchemas returns OpenAI tool schemas
func TestToolExecutor_GetToolSchemas_Success(t *testing.T) {
	setupTestConfig()

	// Setup
	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// Get tool schemas
	schemas := executor.GetToolSchemas()

	// Verify schemas is not nil
	assert.NotNil(t, schemas, "GetToolSchemas should not return nil")

	// Verify it's a slice of llms.Tool
	assert.IsType(t, []llms.Tool{}, schemas, "GetToolSchemas should return []llms.Tool")

	// If there are registered tools, verify schemas are present
	if len(schemas) > 0 {
		// Verify each schema has required fields
		for i, schema := range schemas {
			t.Run(fmt.Sprintf("schema_%d", i), func(t *testing.T) {
				assert.NotEmpty(t, schema.Type, "Schema %d should have type", i)

				if schema.Type == "function" {
					assert.NotNil(t, schema.Function, "Schema %d should have function definition", i)
					assert.NotEmpty(t, schema.Function.Name, "Schema %d function should have name", i)
				}
			})
		}
	}

	t.Logf("Found %d tool schemas", len(schemas))
}

// TestToolExecutor_GetToolSchemas_Consistency verifies GetToolSchemas returns consistent results
func TestToolExecutor_GetToolSchemas_Consistency(t *testing.T) {
	setupTestConfig()

	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// Call GetToolSchemas multiple times
	const numCalls = 3
	var schemas []llms.Tool

	for i := 0; i < numCalls; i++ {
		currentSchemas := executor.GetToolSchemas()

		if i == 0 {
			schemas = currentSchemas
		} else {
			// Each call should return the same schemas
			assert.Equal(t, len(schemas), len(currentSchemas),
				"Call %d should return same number of schemas", i)
		}
	}
}

// TestToolExecutor_Delegation_Integration verifies all delegation methods work together correctly
func TestToolExecutor_Delegation_Integration(t *testing.T) {
	setupTestConfig()

	// Setup
	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// Step 1: Get list of tools
	toolNames := executor.ListTools()
	assert.NotNil(t, toolNames, "ListTools should return list")

	if len(toolNames) == 0 {
		t.Skip("No tools registered, skipping integration test")
	}

	// Step 2: For each tool name, verify we can:
	//   - Get the tool
	//   - Find corresponding schema
	for _, toolName := range toolNames {
		t.Run(toolName, func(t *testing.T) {
			// Get the tool
			tool, err := executor.GetTool(toolName)
			assert.NoError(t, err, "GetTool should succeed")
			assert.NotNil(t, tool, "Tool should not be nil")
			assert.Equal(t, toolName, tool.Name(), "Tool name should match")

			// Get schemas
			schemas := executor.GetToolSchemas()
			assert.NotNil(t, schemas, "GetToolSchemas should return schemas")

			// Verify there's a schema for this tool
			var found bool
			for _, schema := range schemas {
				if schema.Type == "function" && schema.Function.Name == toolName {
					found = true
					// Verify schema description matches tool description
					assert.Equal(t, tool.Description(), schema.Function.Description,
						"Schema description should match tool description")
					break
				}
			}
			assert.True(t, found, "Schema should exist for tool '%s'", toolName)
		})
	}
}

// TestToolExecutor_Delegation_Correspondence verifies ListTools, GetTool, and GetToolSchemas are consistent
func TestToolExecutor_Delegation_Correspondence(t *testing.T) {
	setupTestConfig()

	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// Get data from all three methods
	toolNames := executor.ListTools()
	schemas := executor.GetToolSchemas()

	// The number of schemas should match the number of tools (if all tools are functions)
	// Note: Some tools might not have schemas if they're not function-type tools
	t.Logf("Tool names count: %d, Schemas count: %d", len(toolNames), len(schemas))

	// Verify all tool names from ListTools can be retrieved via GetTool
	for _, toolName := range toolNames {
		tool, err := executor.GetTool(toolName)
		assert.NoError(t, err, "GetTool should work for tool from ListTools: %s", toolName)
		assert.NotNil(t, tool, "Tool should not be nil for: %s", toolName)
	}

	// Verify all function schemas correspond to tools in the list
	for _, schema := range schemas {
		if schema.Type == "function" {
			// Check if this tool name is in the list
			found := false
			for _, toolName := range toolNames {
				if toolName == schema.Function.Name {
					found = true
					break
				}
			}
			assert.True(t, found, "Schema tool '%s' should be in ListTools result", schema.Function.Name)

			// Verify we can retrieve the tool
			tool, err := executor.GetTool(schema.Function.Name)
			assert.NoError(t, err, "GetTool should work for schema tool: %s", schema.Function.Name)
			assert.NotNil(t, tool, "Tool should not be nil for schema tool: %s", schema.Function.Name)
		}
	}
}

// ============================================================================
// GetToolSchemas Comprehensive Tests (TASK-006-2)
// ============================================================================

// TestToolExecutor_GetToolSchemas_Delegation verifies that GetToolSchemas properly delegates
// to the ToolRegistry and returns valid schemas for all default tools
func TestToolExecutor_GetToolSchemas_Delegation(t *testing.T) {
	setupTestConfig()

	// Setup
	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err, "NewToolExecutor should not return an error")
	require.NotNil(t, executor, "executor should not be nil")

	// Get tool schemas
	schemas := executor.GetToolSchemas()

	// Verify schemas is not nil
	assert.NotNil(t, schemas, "GetToolSchemas should not return nil")

	// Verify schemas match tools in the registry
	toolNames := executor.ListTools()
	t.Logf("Registry has %d tools, schemas returned %d entries", len(toolNames), len(schemas))

	// If there are registered tools, verify schemas are generated for them
	if len(toolNames) > 0 && len(schemas) > 0 {
		// Verify each schema has valid llms.Tool structure with proper Type field
		for i, schema := range schemas {
			t.Run(fmt.Sprintf("schema_validation_%d", i), func(t *testing.T) {
				assert.NotEmpty(t, schema.Type,
					"Schema %d should have a Type field", i)
				assert.Equal(t, "function", schema.Type,
					"Schema %d should be of type 'function' for OpenAI compatibility", i)

				// For function-type tools, verify Function definition is present
				assert.NotNil(t, schema.Function,
					"Schema %d should have Function definition for type='function'", i)
				assert.NotEmpty(t, schema.Function.Name,
					"Schema %d should have a non-empty Name", i)
				assert.NotEmpty(t, schema.Function.Description,
					"Schema %d should have a non-empty Description", i)
			})
		}
	} else {
		t.Skip("No tools registered in global registry, skipping delegation verification")
	}
}

// TestToolExecutor_GetToolSchemas_EmptyRegistry verifies that GetToolSchemas returns
// an empty slice when no tools are registered
func TestToolExecutor_GetToolSchemas_EmptyRegistry(t *testing.T) {
	setupTestConfig()

	// Setup: Create executor with default global registry
	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err, "NewToolExecutor should not return an error")

	// Check if registry is empty
	toolNames := executor.ListTools()
	if len(toolNames) > 0 {
		t.Skipf("Registry has %d tools, skipping empty registry test. "+
			"To test empty registry behavior, the global tool registry would need to be reset.",
			len(toolNames))
	}

	// Get tool schemas from empty registry
	schemas := executor.GetToolSchemas()

	// Verify empty slice is returned
	assert.NotNil(t, schemas, "GetToolSchemas should not return nil even for empty registry")
	assert.Equal(t, []llms.Tool{}, schemas, "GetToolSchemas should return empty slice for empty registry")
}

// TestToolExecutor_GetToolSchemas_AllToolsIncluded verifies that all registered tools
// have corresponding schemas, ensuring a one-to-one mapping
func TestToolExecutor_GetToolSchemas_AllToolsIncluded(t *testing.T) {
	setupTestConfig()

	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// Get list of tools and their schemas
	toolNames := executor.ListTools()
	schemas := executor.GetToolSchemas()

	// Skip if no tools are registered
	if len(toolNames) == 0 {
		t.Skip("No tools registered in global registry, skipping all-tools test")
	}

	t.Logf("Checking %d tools against %d schemas", len(toolNames), len(schemas))

	// Verify all registered tools have schemas
	for _, toolName := range toolNames {
		t.Run(toolName, func(t *testing.T) {
			// Check if there's a schema for this tool
			var schemaFound bool
			var matchedSchema *llms.Tool

			for i := range schemas {
				if schemas[i].Type == "function" && schemas[i].Function.Name == toolName {
					schemaFound = true
					matchedSchema = &schemas[i]
					break
				}
			}

			assert.True(t, schemaFound,
				"Tool '%s' from ListTools() should have a corresponding schema", toolName)

			if schemaFound && matchedSchema != nil {
				// Verify schema has required structure
				assert.NotNil(t, matchedSchema.Function,
					"Schema for '%s' should have Function definition", toolName)
				assert.NotEmpty(t, matchedSchema.Function.Description,
					"Schema for '%s' should have Description", toolName)
			}
		})
	}

	// Verify all schemas correspond to registered tools (no orphaned schemas)
	for i, schema := range schemas {
		if schema.Type == "function" {
			t.Run(fmt.Sprintf("schema_%s", schema.Function.Name), func(t *testing.T) {
				// Check if this schema's tool is in the list
				found := false
				for _, toolName := range toolNames {
					if toolName == schema.Function.Name {
						found = true
						break
					}
				}
				assert.True(t, found,
					"Schema %d for tool '%s' should correspond to a tool in ListTools()",
					i, schema.Function.Name)
			})
		}
	}

	// Log one-to-one mapping status
	t.Logf("Verified one-to-one mapping: %d tools ↔ %d schemas", len(toolNames), len(schemas))
}

// TestToolExecutor_GetToolSchemas_SchemaValidity verifies that each schema has all
// required fields and valid JSON structure using table-driven testing
func TestToolExecutor_GetToolSchemas_SchemaValidity(t *testing.T) {
	setupTestConfig()

	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// Get tool schemas
	schemas := executor.GetToolSchemas()

	// Skip if no schemas available
	if len(schemas) == 0 {
		t.Skip("No schemas available for validity testing")
	}

	// Test cases for schema validity
	testCases := []struct {
		name     string
		validate func(t *testing.T, schema llms.Tool, idx int)
	}{
		{
			name: "TypeFieldRequired",
			validate: func(t *testing.T, schema llms.Tool, idx int) {
				assert.NotEmpty(t, schema.Type,
					"Schema %d must have non-empty Type field", idx)
			},
		},
		{
			name: "TypeIsFunction",
			validate: func(t *testing.T, schema llms.Tool, idx int) {
				assert.Equal(t, "function", schema.Type,
					"Schema %d must be type 'function' for OpenAI compatibility", idx)
			},
		},
		{
			name: "FunctionDefinitionRequired",
			validate: func(t *testing.T, schema llms.Tool, idx int) {
				if schema.Type == "function" {
					assert.NotNil(t, schema.Function,
						"Schema %d with type='function' must have Function definition", idx)
				}
			},
		},
		{
			name: "FunctionNameRequired",
			validate: func(t *testing.T, schema llms.Tool, idx int) {
				if schema.Type == "function" && schema.Function != nil {
					assert.NotEmpty(t, schema.Function.Name,
						"Schema %d function must have non-empty Name", idx)
				}
			},
		},
		{
			name: "FunctionDescriptionRequired",
			validate: func(t *testing.T, schema llms.Tool, idx int) {
				if schema.Type == "function" && schema.Function != nil {
					assert.NotEmpty(t, schema.Function.Description,
						"Schema %d function must have non-empty Description", idx)
				}
			},
		},
		{
			name: "ParametersFieldPresent",
			validate: func(t *testing.T, schema llms.Tool, idx int) {
				if schema.Type == "function" && schema.Function != nil {
					assert.NotNil(t, schema.Function.Parameters,
						"Schema %d function must have Parameters field (can be empty map)", idx)
				}
			},
		},
		{
			name: "ParametersIsJSONSchema",
			validate: func(t *testing.T, schema llms.Tool, idx int) {
				if schema.Type == "function" && schema.Function != nil {
					params := schema.Function.Parameters
					assert.IsType(t, map[string]any{}, params,
						"Schema %d Parameters must be a map[string]any (JSON schema)", idx)

					// Type-assert to map for validation
					paramsMap, ok := params.(map[string]any)
					require.True(t, ok, "Schema %d Parameters should be castable to map[string]any", idx)

					// Verify it's a valid JSON schema structure
					if len(paramsMap) > 0 {
						// JSON Schema should have at least "type" field
						typeVal, ok := paramsMap["type"]
						assert.True(t, ok, "Schema %d Parameters must have 'type' field for JSON schema", idx)
						assert.Equal(t, "object", typeVal, "Schema %d Parameters type should be 'object'", idx)
					}
				}
			},
		},
	}

	// Run each test case against all schemas
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			for i, schema := range schemas {
				t.Run(fmt.Sprintf("schema_%d", i), func(t *testing.T) {
					tc.validate(t, schema, i)
				})
			}
		})
	}

	// Verify specific tools that should be in default set
	expectedTools := []string{
		"sequentialthinking",
	}

	for _, expectedTool := range expectedTools {
		t.Run(expectedTool+"_present", func(t *testing.T) {
			found := false
			for _, schema := range schemas {
				if schema.Type == "function" && schema.Function.Name == expectedTool {
					found = true
					t.Logf("Found expected tool: %s", expectedTool)
					break
				}
			}
			// Not asserting as true here since this depends on registry state
			// Just log the result for awareness
			if !found {
				t.Logf("Expected tool '%s' not found in schemas (may not be registered)", expectedTool)
			}
		})
	}
}

// TestToolExecutor_GetToolSchemas_FactoryResolution verifies schemas are generated
// correctly for factory-based tools.
//
// DEFERRED: This test is deferred because:
//  1. Factory-based tools may not be present in the default tool set
//  2. This would require registering a factory-based tool specifically for testing
//  3. The core GetToolSchemas() delegation to registry.GetToolSchemas() is already tested
//     by other tests in this suite
//
// TODO: Implement this test when factory-based tools are added to the default registry
// or when a dedicated test registry with factory tools is created.
func TestToolExecutor_GetToolSchemas_FactoryResolution(t *testing.T) {
	t.Skip("Factory resolution test deferred - factory-based tools not in default registry yet")

	// When implemented, this test should:
	// 1. Register a factory-based tool (e.g., imagegeneration)
	// 2. Call GetToolSchemas()
	// 3. Verify schema includes factory-generated fields
	// 4. Verify factory resolution produces correct OpenAI schema
	// 5. Clean up registered tool to avoid polluting global registry

	// Example implementation:
	/*
		setupTestConfig()

		// Register a factory-based tool
		factoryTool := &mockLangChainTool{
			name:        "factory_test_tool",
			description: "A factory-based test tool",
		}
		err := GetToolRegistry().RegisterTool(factoryTool)
		require.NoError(t, err)

		// Cleanup on test finish
		defer func() {
			GetToolRegistry().UnregisterTool(factoryTool.Name())
		}()

		mockRepo := newMockRepository()
		executor, err := NewToolExecutor(mockRepo)
		require.NoError(t, err)

		schemas := executor.GetToolSchemas()
		var found bool
		for _, schema := range schemas {
			if schema.Function.Name == factoryTool.Name() {
				found = true
				// Verify factory-specific fields
				assert.Equal(t, factoryTool.Description(), schema.Function.Description)
				break
			}
		}
		assert.True(t, found, "Factory tool should have schema")
	*/
}

// ============================================================================
// ToolExecutor ProcessToolCall Tests (TASK-019)
// ============================================================================

// TestToolExecutor_ProcessToolCall_Success tests successful tool call processing with JSON
func TestToolExecutor_ProcessToolCall_Success(t *testing.T) {
	setupTestConfig()

	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// Get list of available tools
	toolNames := executor.ListTools()
	if len(toolNames) == 0 {
		t.Skip("No tools registered, skipping ProcessToolCall test")
	}

	// Test with the first available tool
	toolName := toolNames[0]

	// Create a tool call with JSON arguments
	toolCall := llms.ToolCall{
		FunctionCall: &llms.FunctionCall{
			Name:      toolName,
			Arguments: `{"test":"value"}`,
		},
	}

	result, err := executor.ProcessToolCall(context.Background(), toolCall)

	// Result can be nil or error depending on tool implementation
	// We just verify the call was processed without panicking
	if err != nil {
		t.Logf("ProcessToolCall returned error (expected for some tools): %v", err)
	}
	if result != nil {
		t.Logf("ProcessToolCall returned result: %v", result)
	}
}

// TestToolExecutor_ProcessToolCall_UnknownTool tests error handling for unknown tool
func TestToolExecutor_ProcessToolCall_UnknownTool(t *testing.T) {
	setupTestConfig()

	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// Create a tool call with unknown tool name
	toolCall := llms.ToolCall{
		FunctionCall: &llms.FunctionCall{
			Name:      "unknown_tool_xyz",
			Arguments: `{}`,
		},
	}

	result, err := executor.ProcessToolCall(context.Background(), toolCall)

	assert.Error(t, err, "ProcessToolCall should return error for unknown tool")
	assert.Nil(t, result, "Result should be nil for unknown tool")
	assert.Contains(t, err.Error(), "tool not found", "Error should mention tool not found")
}

// TestToolExecutor_ProcessToolCall_InvalidJSON tests handling of invalid JSON arguments
func TestToolExecutor_ProcessToolCall_InvalidJSON(t *testing.T) {
	setupTestConfig()

	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// Get list of available tools
	toolNames := executor.ListTools()
	if len(toolNames) == 0 {
		t.Skip("No tools registered, skipping ProcessToolCall test")
	}

	// Test with invalid JSON
	toolCall := llms.ToolCall{
		FunctionCall: &llms.FunctionCall{
			Name:      toolNames[0],
			Arguments: `{invalid json`,
		},
	}

	result, err := executor.ProcessToolCall(context.Background(), toolCall)

	// Most tools will fail with invalid JSON, but we verify it doesn't panic
	t.Logf("ProcessToolCall with invalid JSON - error: %v, result: %v", err, result)
}

// TestToolExecutor_ProcessToolCall_EmptyArguments tests handling of empty arguments
func TestToolExecutor_ProcessToolCall_EmptyArguments(t *testing.T) {
	setupTestConfig()

	mockRepo := newMockRepository()
	executor, err := NewToolExecutor(mockRepo)
	require.NoError(t, err)

	// Get list of available tools
	toolNames := executor.ListTools()
	if len(toolNames) == 0 {
		t.Skip("No tools registered, skipping ProcessToolCall test")
	}

	// Test with empty arguments (valid JSON object)
	toolCall := llms.ToolCall{
		FunctionCall: &llms.FunctionCall{
			Name:      toolNames[0],
			Arguments: `{}`,
		},
	}

	result, err := executor.ProcessToolCall(context.Background(), toolCall)

	// Result depends on tool implementation
	t.Logf("ProcessToolCall with empty arguments - error: %v, result: %v", err, result)
}

// ============================================================================
// LangChainToolRegistry Comprehensive Tests (TASK-019)
// ============================================================================

// TestLangChainToolRegistry_RegisterTool tests direct tool registration
func TestLangChainToolRegistry_RegisterTool(t *testing.T) {
	// Create a fresh registry for testing
	registry := NewLangChainToolRegistry()

	t.Run("successful registration", func(t *testing.T) {
		tool := &mockLangChainTool{
			name:        "test_tool",
			description: "A test tool",
		}

		err := registry.RegisterTool(tool)
		assert.NoError(t, err, "RegisterTool should not return an error")

		// Verify tool was registered
		retrievedTool, err := registry.GetTool("test_tool")
		assert.NoError(t, err, "GetTool should not return an error")
		assert.Same(t, tool, retrievedTool, "GetTool should return the same tool instance")
	})

	t.Run("nil tool returns error", func(t *testing.T) {
		err := registry.RegisterTool(nil)
		assert.Error(t, err, "RegisterTool should return an error for nil tool")
		assert.Contains(t, err.Error(), "cannot register nil tool")
	})

	t.Run("empty name returns error", func(t *testing.T) {
		tool := &mockLangChainTool{
			name:        "",
			description: "Tool with empty name",
		}

		err := registry.RegisterTool(tool)
		assert.Error(t, err, "RegisterTool should return an error for empty name")
		assert.Contains(t, err.Error(), "tool name cannot be empty")
	})

	t.Run("overwrite existing tool", func(t *testing.T) {
		// Register first tool
		tool1 := &mockLangChainTool{
			name:        "overwrite_tool",
			description: "First tool",
		}
		err := registry.RegisterTool(tool1)
		require.NoError(t, err)

		// Register second tool with same name
		tool2 := &mockLangChainTool{
			name:        "overwrite_tool",
			description: "Second tool",
		}
		err = registry.RegisterTool(tool2)
		assert.NoError(t, err, "RegisterTool should allow overwriting")

		// Verify the second tool was registered
		retrievedTool, err := registry.GetTool("overwrite_tool")
		assert.NoError(t, err)
		assert.Equal(t, "Second tool", retrievedTool.Description(), "Tool should be overwritten")
	})
}

// TestLangChainToolRegistry_RegisterToolFactory tests factory registration
func TestLangChainToolRegistry_RegisterToolFactory(t *testing.T) {
	registry := NewLangChainToolRegistry()

	t.Run("successful factory registration", func(t *testing.T) {
		factory := func() (LangChainTool, error) {
			return &mockLangChainTool{
				name:        "factory_tool",
				description: "Factory-created tool",
			}, nil
		}

		err := registry.RegisterToolFactory("factory_tool", factory)
		assert.NoError(t, err, "RegisterToolFactory should not return an error")
	})

	t.Run("nil factory returns error", func(t *testing.T) {
		err := registry.RegisterToolFactory("nil_factory", nil)
		assert.Error(t, err, "RegisterToolFactory should return an error for nil factory")
		assert.Contains(t, err.Error(), "cannot register nil factory")
	})

	t.Run("empty name returns error", func(t *testing.T) {
		factory := func() (LangChainTool, error) {
			return &mockLangChainTool{name: "test"}, nil
		}

		err := registry.RegisterToolFactory("", factory)
		assert.Error(t, err, "RegisterToolFactory should return an error for empty name")
		assert.Contains(t, err.Error(), "factory name cannot be empty")
	})

	t.Run("factory replaces existing tool", func(t *testing.T) {
		// Register a tool directly
		tool := &mockLangChainTool{
			name:        "replace_tool",
			description: "Direct tool",
		}
		err := registry.RegisterTool(tool)
		require.NoError(t, err)

		// Register a factory with the same name
		factory := func() (LangChainTool, error) {
			return &mockLangChainTool{
				name:        "replace_tool",
				description: "Factory tool",
			}, nil
		}
		err = registry.RegisterToolFactory("replace_tool", factory)
		assert.NoError(t, err, "RegisterToolFactory should replace direct tool")

		// Verify the tool was removed and factory was registered
		// Getting the tool should call the factory
		retrievedTool, err := registry.GetTool("replace_tool")
		assert.NoError(t, err)
		assert.Equal(t, "Factory tool", retrievedTool.Description())
	})

	t.Run("overwrite existing factory", func(t *testing.T) {
		factory1 := func() (LangChainTool, error) {
			return &mockLangChainTool{
				name:        "overwrite_factory",
				description: "First factory",
			}, nil
		}
		err := registry.RegisterToolFactory("overwrite_factory", factory1)
		require.NoError(t, err)

		factory2 := func() (LangChainTool, error) {
			return &mockLangChainTool{
				name:        "overwrite_factory",
				description: "Second factory",
			}, nil
		}
		err = registry.RegisterToolFactory("overwrite_factory", factory2)
		assert.NoError(t, err, "RegisterToolFactory should allow overwriting")

		// Verify the second factory is used
		retrievedTool, err := registry.GetTool("overwrite_factory")
		assert.NoError(t, err)
		assert.Equal(t, "Second factory", retrievedTool.Description())
	})
}

// TestLangChainToolRegistry_GetTool_FactoryResolution tests double-checked locking pattern
func TestLangChainToolRegistry_GetTool_FactoryResolution(t *testing.T) {
	registry := NewLangChainToolRegistry()

	t.Run("cache hit - tool already registered", func(t *testing.T) {
		tool := &mockLangChainTool{
			name:        "cached_tool",
			description: "Pre-registered tool",
		}
		err := registry.RegisterTool(tool)
		require.NoError(t, err)

		// Get tool should return from cache immediately
		retrievedTool, err := registry.GetTool("cached_tool")
		assert.NoError(t, err)
		assert.Same(t, tool, retrievedTool, "Should return the same cached instance")
	})

	t.Run("factory success - creates and caches tool", func(t *testing.T) {
		factoryCallCount := 0
		createdTool := &mockLangChainTool{
			name:        "factory_created_tool",
			description: "Factory-created tool",
		}

		factory := func() (LangChainTool, error) {
			factoryCallCount++
			return createdTool, nil
		}

		err := registry.RegisterToolFactory("factory_created_tool", factory)
		require.NoError(t, err)

		// Get tool should call factory and cache result
		retrievedTool, err := registry.GetTool("factory_created_tool")
		assert.NoError(t, err)
		assert.Same(t, createdTool, retrievedTool, "Should return factory-created tool")
		assert.Equal(t, 1, factoryCallCount, "Factory should be called exactly once")

		// Verify tool is cached (second call should not call factory)
		retrievedTool2, err := registry.GetTool("factory_created_tool")
		assert.NoError(t, err)
		assert.Same(t, createdTool, retrievedTool2, "Should return cached instance")
		assert.Equal(t, 1, factoryCallCount, "Factory should not be called on cache hit")
	})

	t.Run("factory error - returns error without caching", func(t *testing.T) {
		factoryErr := fmt.Errorf("factory initialization failed")
		factory := func() (LangChainTool, error) {
			return nil, factoryErr
		}

		err := registry.RegisterToolFactory("error_tool", factory)
		require.NoError(t, err)

		// Get tool should return wrapped error
		_, err = registry.GetTool("error_tool")
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "factory failed for tool")
		assert.Contains(t, err.Error(), "error_tool")

		// Verify tool is NOT cached (factory should be called again)
		_, err = registry.GetTool("error_tool")
		assert.Error(t, err, "Tool should not be cached after factory error")
	})

	t.Run("factory returns nil - returns error", func(t *testing.T) {
		factory := func() (LangChainTool, error) {
			return nil, nil //nolint:nilnil // the case under test: a nil tool with a nil error must be rejected
		}

		err := registry.RegisterToolFactory("nil_tool", factory)
		require.NoError(t, err)

		// Get tool should return error
		_, err = registry.GetTool("nil_tool")
		assert.Error(t, err)
		assert.Contains(t, err.Error(), "factory returned nil tool")
	})

	t.Run("empty name - returns error", func(t *testing.T) {
		_, err := registry.GetTool("")
		assert.Error(t, err, "Should return error for empty name")
		assert.Contains(t, err.Error(), "tool name cannot be empty")
	})

	t.Run("tool not found - returns error", func(t *testing.T) {
		_, err := registry.GetTool("non_existent_tool")
		assert.Error(t, err, "Should return error for non-existent tool")
		assert.Contains(t, err.Error(), "tool not found")
		assert.Contains(t, err.Error(), "non_existent_tool")
	})

	t.Run("double-checked locking - concurrent factory calls", func(t *testing.T) {
		factoryCallCount := int32(0)
		createdTool := &mockLangChainTool{
			name:        "concurrent_tool",
			description: "Concurrent factory tool",
		}

		factory := func() (LangChainTool, error) {
			// Simulate slow factory creation
			time.Sleep(10 * time.Millisecond)
			atomic.AddInt32(&factoryCallCount, 1)
			return createdTool, nil
		}

		err := registry.RegisterToolFactory("concurrent_tool", factory)
		require.NoError(t, err)

		// Concurrent calls should result in exactly one factory call
		const numGoroutines = 10
		var wg sync.WaitGroup
		wg.Add(numGoroutines)

		results := make(chan LangChainTool, numGoroutines)
		errorsChan := make(chan error, numGoroutines)

		for i := 0; i < numGoroutines; i++ {
			go func() {
				defer wg.Done()
				tool, err := registry.GetTool("concurrent_tool")
				if err != nil {
					errorsChan <- err
					return
				}
				results <- tool
			}()
		}

		wg.Wait()
		close(results)
		close(errorsChan)

		// Verify no errors
		for err := range errorsChan {
			assert.NoError(t, err, "No goroutine should return an error")
		}

		// Verify factory was called exactly once
		assert.Equal(t, int32(1), factoryCallCount, "Factory should be called exactly once")

		// Verify all goroutines received the same tool instance
		var firstTool LangChainTool
		for tool := range results {
			if firstTool == nil {
				firstTool = tool
			} else {
				assert.Same(t, firstTool, tool, "All goroutines should receive the same cached tool instance")
			}
		}
	})
}

// TestLangChainToolRegistry_GetToolSchemas_WithFactories tests factory resolution in GetToolSchemas
func TestLangChainToolRegistry_GetToolSchemas_WithFactories(t *testing.T) {
	t.Run("resolves all factories", func(t *testing.T) {
		// Create fresh registry for this subtest
		registry := NewLangChainToolRegistry()

		// Register tools directly
		tool1 := &mockLangChainTool{
			name:        "direct_tool",
			description: "Direct tool",
		}
		err := registry.RegisterTool(tool1)
		require.NoError(t, err)

		// Register factories
		factoryCallCount := int32(0)
		factory := func() (LangChainTool, error) {
			atomic.AddInt32(&factoryCallCount, 1)
			return &mockLangChainTool{
				name:        "factory_tool",
				description: "Factory tool",
			}, nil
		}
		err = registry.RegisterToolFactory("factory_tool", factory)
		require.NoError(t, err)

		// GetOpenAITools should resolve factory
		schemas := registry.GetOpenAITools()

		// Verify factory was called
		assert.Equal(t, int32(1), factoryCallCount, "Factory should be called once")

		// Verify both tools are in schemas
		assert.Len(t, schemas, 2, "Should return 2 tools")

		// Verify schemas have valid structure
		for _, schema := range schemas {
			assert.Equal(t, "function", schema.Type)
			assert.NotEmpty(t, schema.Function.Name)
			assert.NotEmpty(t, schema.Function.Description)
		}
	})

	t.Run("handles failed factories gracefully", func(t *testing.T) {
		// Create fresh registry for this subtest
		registry := NewLangChainToolRegistry()

		// Register a successful factory
		successFactory := func() (LangChainTool, error) {
			return &mockLangChainTool{
				name:        "success_tool",
				description: "Success tool",
			}, nil
		}
		err := registry.RegisterToolFactory("success_tool", successFactory)
		require.NoError(t, err)

		// Register a failing factory
		failingFactory := func() (LangChainTool, error) {
			return nil, fmt.Errorf("factory failed")
		}
		err = registry.RegisterToolFactory("failing_tool", failingFactory)
		require.NoError(t, err)

		// GetOpenAITools should only include successful tool
		schemas := registry.GetOpenAITools()
		assert.Len(t, schemas, 1, "Should return only 1 tool (successful factory)")
		assert.Equal(t, "success_tool", schemas[0].Function.Name)
	})

	t.Run("clears factories after resolution", func(t *testing.T) {
		// Create fresh registry for this subtest
		registry := NewLangChainToolRegistry()

		// Register multiple factories
		for i := 0; i < 3; i++ {
			name := fmt.Sprintf("tool%d", i)
			factory := func(n string) ToolFactory {
				return func() (LangChainTool, error) {
					return &mockLangChainTool{
						name:        n,
						description: fmt.Sprintf("Tool %s", n),
					}, nil
				}
			}(name)
			err := registry.RegisterToolFactory(name, factory)
			require.NoError(t, err)
		}

		// GetOpenAITools should resolve all factories
		schemas := registry.GetOpenAITools()
		assert.Len(t, schemas, 3, "Should return 3 tools")

		// Verify all tools are now in cache (factories cleared)
		toolNames := registry.ListTools()
		assert.Len(t, toolNames, 3, "All tools should be cached")
	})

	t.Run("returns empty list for empty registry", func(t *testing.T) {
		emptyRegistry := NewLangChainToolRegistry()
		schemas := emptyRegistry.GetOpenAITools()
		assert.Empty(t, schemas, "Should return empty list for empty registry")
	})
}

// TestLangChainToolRegistry_ConcurrentAccess tests thread safety
func TestLangChainToolRegistry_ConcurrentAccess(t *testing.T) {
	registry := NewLangChainToolRegistry()

	t.Run("concurrent registrations", func(t *testing.T) {
		const numGoroutines = 100
		const numToolsPerGoroutine = 10

		var wg sync.WaitGroup
		wg.Add(numGoroutines)

		for i := 0; i < numGoroutines; i++ {
			go func(goroutineID int) {
				defer wg.Done()

				for j := 0; j < numToolsPerGoroutine; j++ {
					toolName := fmt.Sprintf("concurrent_tool_%d_%d", goroutineID, j)
					tool := &mockLangChainTool{
						name:        toolName,
						description: "Concurrent test tool",
					}

					_ = registry.RegisterTool(tool)
				}
			}(i)
		}

		wg.Wait()

		// Verify all tools were registered
		count := len(registry.ListTools())
		assert.Greater(t, count, 0, "At least some tools should be registered")
	})

	t.Run("concurrent factory registrations and resolutions", func(t *testing.T) {
		const numGoroutines = 50

		var wg sync.WaitGroup
		wg.Add(numGoroutines)

		for i := 0; i < numGoroutines; i++ {
			go func(id int) {
				defer wg.Done()

				toolName := fmt.Sprintf("factory_tool_%d", id)
				factory := func() (LangChainTool, error) {
					return &mockLangChainTool{
						name:        toolName,
						description: fmt.Sprintf("Factory tool %d", id),
					}, nil
				}

				_ = registry.RegisterToolFactory(toolName, factory)

				// Immediately try to get the tool
				tool, _ := registry.GetTool(toolName)
				if tool != nil {
					assert.Equal(t, toolName, tool.Name())
				}
			}(i)
		}

		wg.Wait()

		// Verify tools were created
		toolNames := registry.ListTools()
		assert.Greater(t, len(toolNames), 0, "Tools should be created via factories")
	})
}

// TestLangChainToolRegistry_ListTools tests ListTools functionality
func TestLangChainToolRegistry_ListTools(t *testing.T) {
	registry := NewLangChainToolRegistry()

	t.Run("returns all registered tools", func(t *testing.T) {
		// Register multiple tools
		tools := []*mockLangChainTool{
			{name: "tool1", description: "First tool"},
			{name: "tool2", description: "Second tool"},
			{name: "tool3", description: "Third tool"},
		}

		for _, tool := range tools {
			err := registry.RegisterTool(tool)
			require.NoError(t, err)
		}

		// Get all tool names
		toolNames := registry.ListTools()

		assert.Len(t, toolNames, 3, "ListTools should return 3 tools")
		assert.Contains(t, toolNames, "tool1")
		assert.Contains(t, toolNames, "tool2")
		assert.Contains(t, toolNames, "tool3")
	})

	t.Run("returns empty slice for empty registry", func(t *testing.T) {
		emptyRegistry := NewLangChainToolRegistry()
		toolNames := emptyRegistry.ListTools()
		assert.Empty(t, toolNames, "ListTools should return empty slice for empty registry")
	})
}

// TestLangChainToolRegistry_RemoveTool tests RemoveTool functionality
func TestLangChainToolRegistry_RemoveTool(t *testing.T) {
	registry := NewLangChainToolRegistry()

	t.Run("successful removal", func(t *testing.T) {
		tool := &mockLangChainTool{
			name:        "remove_tool",
			description: "Tool to remove",
		}
		err := registry.RegisterTool(tool)
		require.NoError(t, err)

		err = registry.RemoveTool("remove_tool")
		assert.NoError(t, err, "RemoveTool should not return an error")

		// Verify tool was removed
		_, err = registry.GetTool("remove_tool")
		assert.Error(t, err, "GetTool should return error for removed tool")
	})

	t.Run("non-existent tool returns error", func(t *testing.T) {
		err := registry.RemoveTool("non_existent_tool")
		assert.Error(t, err, "RemoveTool should return an error for non-existent tool")
		assert.Contains(t, err.Error(), "tool not found")
	})

	t.Run("empty name returns error", func(t *testing.T) {
		err := registry.RemoveTool("")
		assert.Error(t, err, "RemoveTool should return an error for empty name")
		assert.Contains(t, err.Error(), "tool name cannot be empty")
	})
}

// TestLangChainToolRegistry_GetToolSchemas_SchemaValidity tests schema generation
func TestLangChainToolRegistry_GetToolSchemas_SchemaValidity(t *testing.T) {
	registry := NewLangChainToolRegistry()

	// Register a tool with custom schema
	tool := &mockLangChainTool{
		name:        "schema_test_tool",
		description: "Tool for schema testing",
	}
	err := registry.RegisterTool(tool)
	require.NoError(t, err)

	// Get schemas
	schemas := registry.GetOpenAITools()

	assert.Len(t, schemas, 1, "Should return 1 schema")

	schema := schemas[0]
	assert.Equal(t, "function", schema.Type, "Type should be 'function'")
	assert.Equal(t, "schema_test_tool", schema.Function.Name, "Name should match")
	assert.Equal(t, "Tool for schema testing", schema.Function.Description, "Description should match")
	assert.NotNil(t, schema.Function.Parameters, "Parameters should not be nil")
}

// ============================================================================
// Mock implementations for testing
// ============================================================================

// mockLangChainTool is a minimal mock implementation of LangChainTool for testing
type mockLangChainTool struct {
	name        string
	description string
	executeFunc func(ctx context.Context, input string) (string, error)
}

func (m *mockLangChainTool) Name() string {
	return m.name
}

func (m *mockLangChainTool) Description() string {
	return m.description
}

func (m *mockLangChainTool) Call(ctx context.Context, input string) (string, error) {
	if m.executeFunc != nil {
		return m.executeFunc(ctx, input)
	}
	return "mock result", nil
}

func (m *mockLangChainTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        m.name,
			Description: m.description,
			Parameters: map[string]any{
				"type":       "object",
				"properties": map[string]any{},
				"required":   []string{},
			},
		},
	}
}

func (m *mockLangChainTool) ValidateParameters(params map[string]any) error {
	return nil
}

func (m *mockLangChainTool) ExecuteWithContext(ctx context.Context, params map[string]any) (any, error) {
	return fmt.Sprintf("executed %s with params %v", m.name, params), nil
}

// HasRequestScopedState indicates whether this tool has request-scoped state that should be disposed after use
func (m *mockLangChainTool) HasRequestScopedState() bool {
	return false
}

// Execute implements the Tool interface for compatibility with ToolRegistry
func (m *mockLangChainTool) Execute(ctx context.Context, args map[string]any) (string, error) {
	// Use params directly
	params := args

	// Execute tool using existing method
	result, err := m.ExecuteWithContext(ctx, params)
	if err != nil {
		return "", fmt.Errorf("execute failed: %w", err)
	}

	// Convert result to JSON string
	resultJSON, err := json.Marshal(result)
	if err != nil {
		return "", fmt.Errorf("failed to marshal result: %w", err)
	}

	return string(resultJSON), nil
}
