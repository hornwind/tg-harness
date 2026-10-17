package memorygraph

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// TestMemoryGraphTool_Interface verifies MemoryGraphTool implements required interface methods
func TestMemoryGraphTool_Interface(t *testing.T) {
	// Verify the tool has the required methods
	tool := NewMemoryGraphTool(nil)
	assert.Implements(t, (*interface {
		Name() string
		Description() string
		Execute(ctx context.Context, args map[string]any) (string, error)
		GetOpenAISchema() llms.Tool
	})(nil), tool)
}

// TestMemoryGraphTool_Name verifies the tool returns the correct name
func TestMemoryGraphTool_Name(t *testing.T) {
	tool := NewMemoryGraphTool(nil)
	assert.Equal(t, "memory_graph", tool.Name())
}

// TestMemoryGraphTool_Description verifies the tool returns a non-empty description
func TestMemoryGraphTool_Description(t *testing.T) {
	tool := NewMemoryGraphTool(nil)
	description := tool.Description()
	assert.NotEmpty(t, description, "Description should not be empty")
	assert.Contains(t, description, "add", "Description should mention add action")
	assert.Contains(t, description, "get", "Description should mention get action")
	assert.Contains(t, description, "search", "Description should mention search action")
}

// TestMemoryGraphTool_GetOpenAISchema verifies the tool returns a valid OpenAI schema
func TestMemoryGraphTool_GetOpenAISchema(t *testing.T) {
	tool := NewMemoryGraphTool(nil)
	schema := tool.GetOpenAISchema()

	// Verify schema structure
	assert.Equal(t, "function", schema.Type)
	assert.NotNil(t, schema.Function)

	// Verify function definition
	fn := schema.Function
	assert.Equal(t, "memory_graph", fn.Name)
	assert.NotEmpty(t, fn.Description)
	assert.NotNil(t, fn.Parameters)

	// Verify parameters is a map
	params, ok := fn.Parameters.(map[string]interface{})
	require.True(t, ok, "Parameters should be a map[string]interface{}")
	assert.Equal(t, "object", params["type"])

	// Verify properties
	properties, ok := params["properties"].(map[string]interface{})
	require.True(t, ok, "Properties should be a map[string]interface{}")

	// Check required properties exist
	requiredProps := []string{"action", "entity", "relation", "value"}
	for _, prop := range requiredProps {
		assert.Contains(t, properties, prop, "Properties should contain %s", prop)
	}

	// Verify action enum
	actionProp, ok := properties["action"].(map[string]interface{})
	require.True(t, ok)
	actionEnum, ok := actionProp["enum"].([]string)
	require.True(t, ok)
	assert.ElementsMatch(t, []string{"add", "get", "search"}, actionEnum)

	// Verify required fields
	required, ok := params["required"].([]string)
	require.True(t, ok)
	assert.Contains(t, required, "action")
	assert.Contains(t, required, "entity")
}

// TestMemoryGraphTool_Execute_MissingAction verifies Execute fails with missing action
func TestMemoryGraphTool_Execute_MissingAction(t *testing.T) {
	tool := NewMemoryGraphTool(nil)
	ctx := context.Background()

	// Test with nil args
	_, err := tool.Execute(ctx, nil)
	assert.Error(t, err)

	var execErr *toolExecutionError
	assert.ErrorAs(t, err, &execErr)
	assert.Equal(t, "memory_graph", execErr.ToolName)
	assert.Contains(t, execErr.Error(), "arguments cannot be nil")

	// Test with empty args
	_, err = tool.Execute(ctx, map[string]any{})
	assert.Error(t, err)
	assert.ErrorAs(t, err, &execErr)
	assert.Contains(t, execErr.Error(), "missing required parameter: action")
}

// TestMemoryGraphTool_Execute_InvalidAction verifies Execute fails with invalid action
func TestMemoryGraphTool_Execute_InvalidAction(t *testing.T) {
	tool := NewMemoryGraphTool(nil)
	ctx := context.Background()

	_, err := tool.Execute(ctx, map[string]any{
		"action": "invalid_action",
	})

	assert.Error(t, err)
	var execErr *toolExecutionError
	assert.ErrorAs(t, err, &execErr)
	assert.Equal(t, "memory_graph", execErr.ToolName)
	assert.Contains(t, execErr.Error(), "unknown action")
	assert.Contains(t, execErr.Error(), "invalid_action")
}

// TestMemoryGraphTool_Execute_Add_MissingParameters verifies add action requires all parameters
func TestMemoryGraphTool_Execute_Add_MissingParameters(t *testing.T) {
	tool := NewMemoryGraphTool(nil)
	ctx := context.Background()

	tests := []struct {
		name     string
		args     map[string]any
		expected string
	}{
		{
			name:     "missing entity",
			args:     map[string]any{"action": "add", "relation": "works_at", "value": "AI Lab"},
			expected: "missing required parameter: entity",
		},
		{
			name:     "missing relation",
			args:     map[string]any{"action": "add", "entity": "John Doe", "value": "AI Lab"},
			expected: "missing required parameter: relation",
		},
		{
			name:     "missing value",
			args:     map[string]any{"action": "add", "entity": "John Doe", "relation": "works_at"},
			expected: "missing required parameter: value",
		},
		{
			name:     "empty entity",
			args:     map[string]any{"action": "add", "entity": "", "relation": "works_at", "value": "AI Lab"},
			expected: "entity parameter cannot be empty",
		},
		{
			name:     "empty relation",
			args:     map[string]any{"action": "add", "entity": "John Doe", "relation": "", "value": "AI Lab"},
			expected: "relation parameter cannot be empty",
		},
		{
			name:     "empty value",
			args:     map[string]any{"action": "add", "entity": "John Doe", "relation": "works_at", "value": ""},
			expected: "value parameter cannot be empty",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := tool.Execute(ctx, tt.args)
			assert.Error(t, err)
			var execErr *toolExecutionError
			assert.ErrorAs(t, err, &execErr)
			assert.Contains(t, execErr.Error(), tt.expected)
		})
	}
}

// TestMemoryGraphTool_Execute_Add_NoMemoryGraph verifies add action works without memory graph
func TestMemoryGraphTool_Execute_Add_NoMemoryGraph(t *testing.T) {
	tool := NewMemoryGraphTool(nil)
	ctx := context.Background()

	result, err := tool.Execute(ctx, map[string]any{
		"action":   "add",
		"entity":   "John Doe",
		"relation": "works_at",
		"value":    "AI Research Lab",
	})

	require.NoError(t, err)

	// Parse result
	var resultData map[string]interface{}
	err = json.Unmarshal([]byte(result), &resultData)
	require.NoError(t, err)

	assert.Equal(t, "add", resultData["action"])
	assert.False(t, resultData["success"].(bool))
	assert.Contains(t, resultData["message"], "placeholder")
	assert.Equal(t, "John Doe", resultData["entity"])
	assert.Equal(t, "works_at", resultData["relation"])
	assert.Equal(t, "AI Research Lab", resultData["value"])
}

// TestMemoryGraphTool_Execute_Add_WithMemoryGraph verifies add action with memory graph
func TestMemoryGraphTool_Execute_Add_WithMemoryGraph(t *testing.T) {
	mock := &MockMemoryGraph{}
	tool := NewMemoryGraphTool(nil)
	tool.SetMemoryGraph(mock)
	ctx := context.Background()

	result, err := tool.Execute(ctx, map[string]any{
		"action":   "add",
		"entity":   "John Doe",
		"relation": "works_at",
		"value":    "AI Research Lab",
	})

	require.NoError(t, err)

	// Parse result
	var resultData map[string]interface{}
	err = json.Unmarshal([]byte(result), &resultData)
	require.NoError(t, err)

	assert.Equal(t, "add", resultData["action"])
	assert.True(t, resultData["success"].(bool))
	assert.Equal(t, "Observation added successfully", resultData["message"])
	assert.Equal(t, "John Doe", resultData["entity"])
	assert.Equal(t, "works_at", resultData["relation"])
	assert.Equal(t, "AI Research Lab", resultData["value"])
	assert.Equal(t, "works_at AI Research Lab", resultData["observation"])
}

// TestMemoryGraphTool_Execute_Get_MissingEntity verifies get action requires entity parameter
func TestMemoryGraphTool_Execute_Get_MissingEntity(t *testing.T) {
	tool := NewMemoryGraphTool(nil)
	ctx := context.Background()

	_, err := tool.Execute(ctx, map[string]any{
		"action": "get",
	})

	assert.Error(t, err)
	var execErr *toolExecutionError
	assert.ErrorAs(t, err, &execErr)
	assert.Contains(t, execErr.Error(), "missing required parameter: entity")
}

// TestMemoryGraphTool_Execute_Get_EmptyEntity verifies get action fails with empty entity
func TestMemoryGraphTool_Execute_Get_EmptyEntity(t *testing.T) {
	tool := NewMemoryGraphTool(nil)
	ctx := context.Background()

	_, err := tool.Execute(ctx, map[string]any{
		"action": "get",
		"entity": "",
	})

	assert.Error(t, err)
	var execErr *toolExecutionError
	assert.ErrorAs(t, err, &execErr)
	assert.Contains(t, execErr.Error(), "entity parameter cannot be empty")
}

// TestMemoryGraphTool_Execute_Get_NoMemoryGraph verifies get action works without memory graph
func TestMemoryGraphTool_Execute_Get_NoMemoryGraph(t *testing.T) {
	tool := NewMemoryGraphTool(nil)
	ctx := context.Background()

	result, err := tool.Execute(ctx, map[string]any{
		"action": "get",
		"entity": "John Doe",
	})

	require.NoError(t, err)

	// Parse result
	var resultData map[string]interface{}
	err = json.Unmarshal([]byte(result), &resultData)
	require.NoError(t, err)

	assert.Equal(t, "get", resultData["action"])
	assert.False(t, resultData["success"].(bool))
	assert.Contains(t, resultData["message"], "placeholder")
	assert.Equal(t, "John Doe", resultData["entity"])
	assert.False(t, resultData["found"].(bool))
}

// TestMemoryGraphTool_Execute_Get_EntityFound verifies get action returns entity when found
func TestMemoryGraphTool_Execute_Get_EntityFound(t *testing.T) {
	mock := &MockMemoryGraph{}
	tool := NewMemoryGraphTool(nil)
	tool.SetMemoryGraph(mock)
	ctx := context.Background()

	result, err := tool.Execute(ctx, map[string]any{
		"action": "get",
		"entity": "Test Entity Name",
	})

	require.NoError(t, err)

	// Parse result
	var resultData map[string]interface{}
	err = json.Unmarshal([]byte(result), &resultData)
	require.NoError(t, err)

	assert.Equal(t, "get", resultData["action"])
	assert.True(t, resultData["success"].(bool))
	assert.Equal(t, "Entity retrieved successfully", resultData["message"])
	assert.Equal(t, "Test Entity Name", resultData["entity"])
	assert.True(t, resultData["found"].(bool))
	assert.NotNil(t, resultData["data"])
}

// TestMemoryGraphTool_Execute_Get_EntityNotFound verifies get action handles entity not found
func TestMemoryGraphTool_Execute_Get_EntityNotFound(t *testing.T) {
	mock := &MockMemoryGraph{ForceErrors: true}
	tool := NewMemoryGraphTool(nil)
	tool.SetMemoryGraph(mock)
	ctx := context.Background()

	result, err := tool.Execute(ctx, map[string]any{
		"action": "get",
		"entity": "Nonexistent Entity",
	})

	require.NoError(t, err)

	// Parse result
	var resultData map[string]interface{}
	err = json.Unmarshal([]byte(result), &resultData)
	require.NoError(t, err)

	assert.Equal(t, "get", resultData["action"])
	assert.False(t, resultData["success"].(bool))
	assert.Equal(t, "Entity not found", resultData["message"])
	assert.Equal(t, "Nonexistent Entity", resultData["entity"])
	assert.False(t, resultData["found"].(bool))
}

// TestMemoryGraphTool_Execute_Search_MissingEntity verifies search action requires entity parameter
func TestMemoryGraphTool_Execute_Search_MissingEntity(t *testing.T) {
	tool := NewMemoryGraphTool(nil)
	ctx := context.Background()

	_, err := tool.Execute(ctx, map[string]any{
		"action": "search",
	})

	assert.Error(t, err)
	var execErr *toolExecutionError
	assert.ErrorAs(t, err, &execErr)
	assert.Contains(t, execErr.Error(), "missing required parameter: entity")
}

// TestMemoryGraphTool_Execute_Search_EmptyQuery verifies search action fails with empty query
func TestMemoryGraphTool_Execute_Search_EmptyQuery(t *testing.T) {
	tool := NewMemoryGraphTool(nil)
	ctx := context.Background()

	_, err := tool.Execute(ctx, map[string]any{
		"action": "search",
		"entity": "",
	})

	assert.Error(t, err)
	var execErr *toolExecutionError
	assert.ErrorAs(t, err, &execErr)
	assert.Contains(t, execErr.Error(), "entity (query) parameter cannot be empty")
}

// TestMemoryGraphTool_Execute_Search_NoMemoryGraph verifies search action works without memory graph
func TestMemoryGraphTool_Execute_Search_NoMemoryGraph(t *testing.T) {
	tool := NewMemoryGraphTool(nil)
	ctx := context.Background()

	result, err := tool.Execute(ctx, map[string]any{
		"action": "search",
		"entity": "machine learning",
	})

	require.NoError(t, err)

	// Parse result
	var resultData map[string]interface{}
	err = json.Unmarshal([]byte(result), &resultData)
	require.NoError(t, err)

	assert.Equal(t, "search", resultData["action"])
	assert.False(t, resultData["success"].(bool))
	assert.Contains(t, resultData["message"], "placeholder")
	assert.Equal(t, "machine learning", resultData["query"])
	assert.Equal(t, float64(0), resultData["count"])
}

// TestMemoryGraphTool_Execute_Search_WithMemoryGraph verifies search action with memory graph
func TestMemoryGraphTool_Execute_Search_WithMemoryGraph(t *testing.T) {
	mock := &MockMemoryGraph{}
	tool := NewMemoryGraphTool(nil)
	tool.SetMemoryGraph(mock)
	ctx := context.Background()

	result, err := tool.Execute(ctx, map[string]any{
		"action": "search",
		"entity": "machine learning",
	})

	require.NoError(t, err)

	// Parse result
	var resultData map[string]interface{}
	err = json.Unmarshal([]byte(result), &resultData)
	require.NoError(t, err)

	assert.Equal(t, "search", resultData["action"])
	assert.True(t, resultData["success"].(bool))
	assert.Equal(t, "machine learning", resultData["query"])
	assert.GreaterOrEqual(t, int(resultData["count"].(float64)), 0)

	// Verify entities is an array
	entities, ok := resultData["entities"].([]interface{})
	assert.True(t, ok, "entities should be an array")
	assert.GreaterOrEqual(t, len(entities), 0)
}

// TestMemoryGraphTool_Execute_ContextCancellation verifies Execute respects context cancellation
func TestMemoryGraphTool_Execute_ContextCancellation(t *testing.T) {
	mock := &MockMemoryGraph{}
	tool := NewMemoryGraphTool(nil)
	tool.SetMemoryGraph(mock)

	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	_, err := tool.Execute(ctx, map[string]any{
		"action":   "add",
		"entity":   "John Doe",
		"relation": "works_at",
		"value":    "AI Lab",
	})

	assert.Error(t, err)
	var execErr *toolExecutionError
	assert.ErrorAs(t, err, &execErr)
}

// TestMemoryGraphTool_SetMemoryGraph verifies SetMemoryGraph sets the memory graph
func TestMemoryGraphTool_SetMemoryGraph(t *testing.T) {
	mock := &MockMemoryGraph{}
	tool := NewMemoryGraphTool(nil)

	// Initially nil
	assert.Nil(t, tool.memoryGraph)

	// Set memory graph
	tool.SetMemoryGraph(mock)
	assert.NotNil(t, tool.memoryGraph)
	assert.Equal(t, mock, tool.memoryGraph)
}

// TestMemoryGraphTool_NewWithNilProvider verifies NewMemoryGraphTool works with nil provider
func TestMemoryGraphTool_NewWithNilProvider(t *testing.T) {
	tool := NewMemoryGraphTool(nil)

	assert.NotNil(t, tool)
	assert.Nil(t, tool.repoProvider)
	assert.Nil(t, tool.memoryGraph)
	assert.Equal(t, "memory_graph", tool.Name())
	assert.NotEmpty(t, tool.Description())
}

// TestMemoryGraphTool_IntegrationAddGetSearch tests the full workflow: add -> get -> search
func TestMemoryGraphTool_IntegrationAddGetSearch(t *testing.T) {
	mock := &MockMemoryGraph{}
	tool := NewMemoryGraphTool(nil)
	tool.SetMemoryGraph(mock)
	ctx := context.Background()

	t.Run("Add observation", func(t *testing.T) {
		result, err := tool.Execute(ctx, map[string]any{
			"action":   "add",
			"entity":   "Alice Smith",
			"relation": "works_at",
			"value":    "TechCorp",
		})

		require.NoError(t, err)

		var resultData map[string]interface{}
		err = json.Unmarshal([]byte(result), &resultData)
		require.NoError(t, err)

		assert.True(t, resultData["success"].(bool))
	})

	t.Run("Get entity", func(t *testing.T) {
		result, err := tool.Execute(ctx, map[string]any{
			"action": "get",
			"entity": "Test Entity Name",
		})

		require.NoError(t, err)

		var resultData map[string]interface{}
		err = json.Unmarshal([]byte(result), &resultData)
		require.NoError(t, err)

		assert.True(t, resultData["success"].(bool))
		assert.True(t, resultData["found"].(bool))
	})

	t.Run("Search entities", func(t *testing.T) {
		result, err := tool.Execute(ctx, map[string]any{
			"action": "search",
			"entity": "test",
		})

		require.NoError(t, err)

		var resultData map[string]interface{}
		err = json.Unmarshal([]byte(result), &resultData)
		require.NoError(t, err)

		assert.True(t, resultData["success"].(bool))
		assert.GreaterOrEqual(t, int(resultData["count"].(float64)), 0)
	})
}

// TestMemoryGraphTool_ResultMarshaling verifies result marshaling works correctly
func TestMemoryGraphTool_ResultMarshaling(t *testing.T) {
	tool := NewMemoryGraphTool(nil)

	// Test with simple result
	result := map[string]interface{}{
		"action":  "test",
		"success": true,
		"message": "test message",
		"value":   "test value",
	}

	jsonStr, err := tool.marshalResult(result)
	require.NoError(t, err)

	var decoded map[string]interface{}
	err = json.Unmarshal([]byte(jsonStr), &decoded)
	require.NoError(t, err)

	assert.Equal(t, "test", decoded["action"])
	assert.True(t, decoded["success"].(bool))
	assert.Equal(t, "test message", decoded["message"])
	assert.Equal(t, "test value", decoded["value"])
}

// TestMemoryGraphTool_InvalidActionType verifies Execute handles non-string action types
func TestMemoryGraphTool_InvalidActionType(t *testing.T) {
	tool := NewMemoryGraphTool(nil)
	ctx := context.Background()

	_, err := tool.Execute(ctx, map[string]any{
		"action": 123, // Non-string action
	})

	assert.Error(t, err)
	var execErr *toolExecutionError
	assert.ErrorAs(t, err, &execErr)
	assert.Contains(t, execErr.Error(), "action parameter must be a string")
}

// TestMemoryGraphTool_InvalidEntityType verifies Execute handles non-string entity types
func TestMemoryGraphTool_InvalidEntityType(t *testing.T) {
	tool := NewMemoryGraphTool(nil)
	ctx := context.Background()

	_, err := tool.Execute(ctx, map[string]any{
		"action": "get",
		"entity": 123, // Non-string entity
	})

	assert.Error(t, err)
	var execErr *toolExecutionError
	assert.ErrorAs(t, err, &execErr)
	assert.Contains(t, execErr.Error(), "entity parameter must be a string")
}

// TestMemoryGraphTool_AddInvalidParameterTypes verifies add action validates parameter types
func TestMemoryGraphTool_AddInvalidParameterTypes(t *testing.T) {
	tool := NewMemoryGraphTool(nil)
	ctx := context.Background()

	tests := []struct {
		name     string
		args     map[string]any
		expected string
	}{
		{
			name:     "non-string entity",
			args:     map[string]any{"action": "add", "entity": 123, "relation": "works_at", "value": "AI Lab"},
			expected: "entity parameter must be a string",
		},
		{
			name:     "non-string relation",
			args:     map[string]any{"action": "add", "entity": "John Doe", "relation": 123, "value": "AI Lab"},
			expected: "relation parameter must be a string",
		},
		{
			name:     "non-string value",
			args:     map[string]any{"action": "add", "entity": "John Doe", "relation": "works_at", "value": 123},
			expected: "value parameter must be a string",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			_, err := tool.Execute(ctx, tt.args)
			assert.Error(t, err)
			var execErr *toolExecutionError
			assert.ErrorAs(t, err, &execErr)
			assert.Contains(t, execErr.Error(), tt.expected)
		})
	}
}
