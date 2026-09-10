package tasktool

import (
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestValidateParameters(t *testing.T) {
	create := &taskCreateTool{}
	get := &taskGetTool{}
	list := &taskListTool{}
	update := &taskUpdateTool{}

	t.Run("taskcreate valid", func(t *testing.T) {
		assert.NoError(t, create.ValidateParameters(map[string]any{
			"subject":     "s",
			"description": "d",
			"metadata":    map[string]any{"k": "v"},
		}))
		assert.NoError(t, create.ValidateParameters(map[string]any{
			"subject":     "s",
			"description": "d",
		}))
	})

	t.Run("taskcreate missing required", func(t *testing.T) {
		err := create.ValidateParameters(map[string]any{"subject": "s"})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "description is required")

		err = create.ValidateParameters(map[string]any{})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "subject is required")
	})

	t.Run("taskcreate non-string metadata value", func(t *testing.T) {
		err := create.ValidateParameters(map[string]any{
			"subject":     "s",
			"description": "d",
			"metadata":    map[string]any{"k": 42},
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "metadata value for key")
	})

	t.Run("taskget valid and invalid", func(t *testing.T) {
		assert.NoError(t, get.ValidateParameters(map[string]any{"taskId": "1"}))

		err := get.ValidateParameters(map[string]any{})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "taskId is required")

		err = get.ValidateParameters(map[string]any{"taskId": 1})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "taskId must be a string")
	})

	t.Run("tasklist valid and invalid", func(t *testing.T) {
		assert.NoError(t, list.ValidateParameters(map[string]any{}))

		err := list.ValidateParameters(map[string]any{"all": true})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "no parameters")
	})

	t.Run("taskupdate valid", func(t *testing.T) {
		assert.NoError(t, update.ValidateParameters(map[string]any{
			"taskId":       "1",
			"subject":      "",
			"status":       "in_progress",
			"metadata":     map[string]any{"a": "x", "b": nil},
			"addBlocks":    []any{"2"},
			"addBlockedBy": []any{"3"},
		}))
	})

	t.Run("taskupdate missing taskId", func(t *testing.T) {
		err := update.ValidateParameters(map[string]any{"subject": "s"})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "taskId is required")
	})

	t.Run("taskupdate bad status", func(t *testing.T) {
		err := update.ValidateParameters(map[string]any{"taskId": "1", "status": "done"})
		require.Error(t, err)
		assert.Contains(t, err.Error(), `"done" is not valid`)
	})

	t.Run("taskupdate scalar null", func(t *testing.T) {
		err := update.ValidateParameters(map[string]any{"taskId": "1", "owner": nil})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "owner must be a string")
	})

	t.Run("taskupdate unknown field", func(t *testing.T) {
		err := update.ValidateParameters(map[string]any{"taskId": "1", "priority": "high"})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "unknown parameter")
		assert.Contains(t, err.Error(), "priority")
	})

	t.Run("taskupdate non-string array entry", func(t *testing.T) {
		err := update.ValidateParameters(map[string]any{"taskId": "1", "addBlocks": []any{2}})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "entries must be strings")
	})
}

func TestSchemaConstants_Parse(t *testing.T) {
	required := map[string][]string{
		"TaskCreate": {"subject", "description"},
		"TaskGet":    {"taskId"},
		"TaskUpdate": {"taskId"},
	}
	for name, params := range map[string]map[string]any{
		"TaskCreate": taskCreateSchemaParams,
		"TaskGet":    taskGetSchemaParams,
		"TaskList":   taskListSchemaParams,
		"TaskUpdate": taskUpdateSchemaParams,
	} {
		t.Run(name, func(t *testing.T) {
			require.NotNil(t, params)
			assert.Equal(t, "object", params["type"])
			assert.Equal(t, false, params["additionalProperties"])
			if want, ok := required[name]; ok {
				assert.ElementsMatch(t, want, params["required"])
			} else {
				_, hasRequired := params["required"]
				assert.False(t, hasRequired, "TaskList declares no required fields")
			}
		})
	}
}

func TestSchema_NoDollarSchemaKey(t *testing.T) {
	for name, params := range map[string]map[string]any{
		"TaskCreate": taskCreateSchemaParams,
		"TaskGet":    taskGetSchemaParams,
		"TaskList":   taskListSchemaParams,
		"TaskUpdate": taskUpdateSchemaParams,
	} {
		assert.NotContains(t, params, "$schema", "%s must not emit $schema", name)
	}
}

func TestSchema_TaskUpdateContract(t *testing.T) {
	props := taskUpdateSchemaParams["properties"].(map[string]any)

	status := props["status"].(map[string]any)
	assert.Equal(t, "string", status["type"])
	assert.ElementsMatch(t,
		[]string{"pending", "in_progress", "completed", "deleted"},
		status["enum"])

	metadata := props["metadata"].(map[string]any)
	additional := metadata["additionalProperties"].(map[string]any)
	assert.Equal(t, []any{"string", "null"}, additional["type"])

	// the emitted schema must not request strict mode: the metadata union
	// is not representable there
	tool := (&taskUpdateTool{}).GetOpenAISchema()
	require.NotNil(t, tool.Function)
	assert.False(t, tool.Function.Strict)
}

func TestGetOpenAISchema_Shape(t *testing.T) {
	for _, tool := range NewTools(nil) {
		schema := tool.GetOpenAISchema()
		assert.Equal(t, "function", schema.Type, tool.Name())
		require.NotNil(t, schema.Function, tool.Name())
		assert.Equal(t, tool.Name(), schema.Function.Name)
		assert.Equal(t, tool.Description(), schema.Function.Description)
		assert.NotEmpty(t, schema.Function.Parameters)
	}
}
