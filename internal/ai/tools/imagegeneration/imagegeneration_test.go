package imagegeneration

import (
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestNewImageGenerationTool_PanicsOnUnwritableImagesDir pins the fatal
// constructor behavior: a directory that cannot be created stops startup
// instead of degrading the tool executor.
func TestNewImageGenerationTool_PanicsOnUnwritableImagesDir(t *testing.T) {
	blocked := filepath.Join(t.TempDir(), "not-a-directory")
	require.NoError(t, os.WriteFile(blocked, []byte("x"), 0644))

	assert.Panics(t, func() {
		NewImageGenerationTool(testProviderConfig(), blocked)
	})
}

func TestSchemaName(t *testing.T) {
	tool := NewImageGenerationTool(testProviderConfig(), t.TempDir())
	t.Cleanup(tool.Close)

	assert.Equal(t, "image_generation_tool", tool.Name())
	schema := tool.GetOpenAISchema()
	require.NotNil(t, schema.Function)
	assert.Equal(t, "function", schema.Type)
	assert.Equal(t, "image_generation_tool", schema.Function.Name)
}

// schemaProperties returns the parameter properties map for the tool schema.
func schemaProperties(t *testing.T, tool *ImageGenerationTool) map[string]any {
	t.Helper()
	parameters, ok := tool.GetOpenAISchema().Function.Parameters.(map[string]any)
	require.True(t, ok, "schema parameters should be a map")
	properties, ok := parameters["properties"].(map[string]any)
	require.True(t, ok, "schema properties should be a map")
	return properties
}

func schemaParam(t *testing.T, tool *ImageGenerationTool, name string) map[string]any {
	t.Helper()
	param, ok := schemaProperties(t, tool)[name].(map[string]any)
	require.True(t, ok, "parameter %q should be an object", name)
	return param
}

func TestSchemaParameters(t *testing.T) {
	tool := NewImageGenerationTool(testProviderConfig(), t.TempDir())
	t.Cleanup(tool.Close)

	t.Run("snake_case surface", func(t *testing.T) {
		properties := schemaProperties(t, tool)
		for _, name := range []string{"prompt", "negative_prompt", "aspect_ratio", "n"} {
			assert.Contains(t, properties, name)
		}
		assert.NotContains(t, properties, "aspectRatio")
		assert.NotContains(t, properties, "negativePrompt")
	})

	t.Run("prompt required", func(t *testing.T) {
		parameters := tool.GetOpenAISchema().Function.Parameters.(map[string]any)
		assert.Equal(t, []string{"prompt"}, parameters["required"])
		prompt := schemaParam(t, tool, "prompt")
		assert.Equal(t, "string", prompt["type"])
		assert.Equal(t, 1, prompt["minLength"])
	})

	t.Run("aspect ratio default and enum", func(t *testing.T) {
		ratio := schemaParam(t, tool, "aspect_ratio")
		assert.Equal(t, "string", ratio["type"])
		assert.Equal(t, DefaultAspectRatio, ratio["default"])
		assert.Equal(t, AllowedAspectRatios, ratio["enum"])
	})

	t.Run("image count bounds", func(t *testing.T) {
		count := schemaParam(t, tool, "n")
		assert.Equal(t, "integer", count["type"])
		assert.Equal(t, MinImageCount, count["minimum"])
		assert.Equal(t, MaxImageCount, count["maximum"])
		assert.Equal(t, DefaultImageCount, count["default"])
	})
}

func TestSchemaNegativePromptCapability(t *testing.T) {
	tests := []struct {
		model        string
		wantExposure bool
	}{
		{model: "qwen-image-2.1-pro", wantExposure: false},
		{model: "qwen-image-2.1-turbo", wantExposure: false},
		{model: "qwen-image-3.0", wantExposure: true},
		{model: "qwen-image-3.0-pro", wantExposure: true},
		{model: "some-generic-model", wantExposure: true},
	}

	for _, tt := range tests {
		t.Run(tt.model, func(t *testing.T) {
			tool := NewImageGenerationTool(testProviderConfigForModel(tt.model), t.TempDir())
			t.Cleanup(tool.Close)

			properties := schemaProperties(t, tool)
			_, exposed := properties["negative_prompt"]
			assert.Equal(t, tt.wantExposure, exposed)

			description := tool.Description()
			assert.Contains(t, description, "asynchronously")
			assert.Contains(t, description, "aspect_ratio")
			assert.Contains(t, description, "negative_prompt")
			if !tt.wantExposure {
				assert.Contains(t, description, "does not support negative_prompt")
			}
		})
	}
}

func TestDescriptionRewritten(t *testing.T) {
	tool := NewImageGenerationTool(testProviderConfig(), t.TempDir())
	t.Cleanup(tool.Close)

	description := tool.Description()
	require.NotEmpty(t, description)
	assert.NotContains(t, strings.ToLower(description), "z-image")
	assert.NotContains(t, strings.ToLower(description), "flux")
	assert.NotContains(t, strings.ToLower(description), "health")
	assert.NotContains(t, description, "English")
	assert.Contains(t, description, DefaultAspectRatio)
	assert.Contains(t, description, "1")
	assert.Contains(t, description, "4")
	assert.Equal(t, description, tool.GetOpenAISchema().Function.Description)
}
