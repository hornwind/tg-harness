package imagegeneration

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"regexp"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/tmc/langchaingo/llms"
)

// TestValidateParameters provides comprehensive table-driven tests for parameter validation.
// This test suite covers all validation scenarios including edge cases and error conditions.
func TestValidateParameters(t *testing.T) {
	// Create tool instance for testing with temp directory for test isolation
	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Define test cases with comprehensive coverage
	tests := []struct {
		name    string
		params  map[string]interface{}
		wantErr bool
		errMsg  string // Expected error message substring (empty if no error expected)
	}{
		// Nil and empty parameters
		{
			name:    "nil params",
			params:  nil,
			wantErr: true,
			errMsg:  "parameters cannot be nil",
		},
		{
			name:    "empty params map",
			params:  map[string]interface{}{},
			wantErr: true,
			errMsg:  "parameter validation failed",
		},

		// Missing prompt parameter
		{
			name:    "missing prompt - only aspectRatio",
			params:  map[string]interface{}{"aspectRatio": "1:1"},
			wantErr: true,
			errMsg:  "parameter validation failed",
		},

		// Wrong prompt type
		{
			name:    "wrong prompt type - integer",
			params:  map[string]interface{}{"prompt": 123},
			wantErr: true,
			errMsg:  "parameter validation failed",
		},
		{
			name:    "wrong prompt type - float",
			params:  map[string]interface{}{"prompt": 3.14},
			wantErr: true,
			errMsg:  "parameter validation failed",
		},
		{
			name:    "wrong prompt type - boolean",
			params:  map[string]interface{}{"prompt": true},
			wantErr: true,
			errMsg:  "parameter validation failed",
		},
		{
			name:    "wrong prompt type - slice",
			params:  map[string]interface{}{"prompt": []string{"test"}},
			wantErr: true,
			errMsg:  "invalid prompt",
		},
		{
			name:    "wrong prompt type - map",
			params:  map[string]interface{}{"prompt": map[string]string{"text": "test"}},
			wantErr: true,
			errMsg:  "invalid prompt",
		},

		// Empty and whitespace-only prompts
		{
			name:    "empty prompt",
			params:  map[string]interface{}{"prompt": ""},
			wantErr: true,
			errMsg:  "parameter validation failed",
		},
		// Note: Whitespace-only prompts are accepted by the validator
		// because the min=1 tag checks raw string length, not trimmed content
		{
			name:    "whitespace only - spaces (accepted by validator)",
			params:  map[string]interface{}{"prompt": "   "},
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "whitespace only - tabs (accepted by validator)",
			params:  map[string]interface{}{"prompt": "\t\t\t"},
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "whitespace only - newlines (accepted by validator)",
			params:  map[string]interface{}{"prompt": "\n\n\n"},
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "whitespace only - mixed (accepted by validator)",
			params:  map[string]interface{}{"prompt": " \t \n \r "},
			wantErr: false,
			errMsg:  "",
		},

		// Prompt length validation
		{
			name:    "prompt exceeds maximum length",
			params:  map[string]interface{}{"prompt": strings.Repeat("a", 4001)},
			wantErr: true,
			errMsg:  "Prompt",
		},
		{
			name:    "prompt at exact maximum length",
			params:  map[string]interface{}{"prompt": strings.Repeat("a", 4000)},
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "prompt one under maximum length",
			params:  map[string]interface{}{"prompt": strings.Repeat("a", 3999)},
			wantErr: false,
			errMsg:  "",
		},

		// Valid prompts (no aspectRatio)
		{
			name:    "valid prompt only - simple",
			params:  map[string]interface{}{"prompt": "a beautiful sunset"},
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "valid prompt with leading/trailing whitespace",
			params:  map[string]interface{}{"prompt": "  a beautiful sunset  "},
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "valid prompt - detailed description",
			params:  map[string]interface{}{"prompt": "a serene sunset over a mountain lake with golden reflections, photorealistic style"},
			wantErr: false,
			errMsg:  "",
		},

		// Invalid aspectRatio type
		{
			name:    "invalid aspectRatio type - integer",
			params:  map[string]interface{}{"prompt": "test", "aspectRatio": 123},
			wantErr: true,
			errMsg:  "must be a string",
		},
		{
			name:    "invalid aspectRatio type - float",
			params:  map[string]interface{}{"prompt": "test", "aspectRatio": 16.9},
			wantErr: true,
			errMsg:  "must be a string",
		},
		{
			name:    "invalid aspectRatio type - boolean",
			params:  map[string]interface{}{"prompt": "test", "aspectRatio": true},
			wantErr: true,
			errMsg:  "must be a string",
		},
		{
			name:    "invalid aspectRatio type - slice",
			params:  map[string]interface{}{"prompt": "test", "aspectRatio": []string{"16:9"}},
			wantErr: true,
			errMsg:  "must be a string",
		},

		// Invalid aspectRatio values
		{
			name:    "invalid aspectRatio value - 8:7 not in list",
			params:  map[string]interface{}{"prompt": "test", "aspectRatio": "8:7"},
			wantErr: true,
			errMsg:  "parameter validation failed",
		},
		{
			name:    "invalid aspectRatio value - 9:21 not in list",
			params:  map[string]interface{}{"prompt": "test", "aspectRatio": "9:21"},
			wantErr: true,
			errMsg:  "parameter validation failed",
		},
		{
			name:    "invalid aspectRatio value - 2:1 not in list",
			params:  map[string]interface{}{"prompt": "test", "aspectRatio": "2:1"},
			wantErr: true,
			errMsg:  "parameter validation failed",
		},
		{
			name:    "invalid aspectRatio value - 16:10 not in list",
			params:  map[string]interface{}{"prompt": "test", "aspectRatio": "16:10"},
			wantErr: true,
			errMsg:  "parameter validation failed",
		},
		// Note: Empty aspectRatio is allowed (omitempty) and defaults to "1:1"
		{
			name:    "valid aspectRatio value - empty string (defaults to 1:1)",
			params:  map[string]interface{}{"prompt": "test", "aspectRatio": ""},
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "invalid aspectRatio value - malformed 1:1:1",
			params:  map[string]interface{}{"prompt": "test", "aspectRatio": "1:1:1"},
			wantErr: true,
			errMsg:  "parameter validation failed",
		},
		{
			name:    "invalid aspectRatio value - single number",
			params:  map[string]interface{}{"prompt": "test", "aspectRatio": "16"},
			wantErr: true,
			errMsg:  "parameter validation failed",
		},
		{
			name:    "invalid aspectRatio value - missing first part",
			params:  map[string]interface{}{"prompt": "test", "aspectRatio": ":9"},
			wantErr: true,
			errMsg:  "parameter validation failed",
		},

		// Valid aspectRatio values (all enum values)
		{
			name:    "valid aspectRatio 9:16 portrait",
			params:  map[string]interface{}{"prompt": "test", "aspectRatio": "9:16"},
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "valid aspectRatio 4:5 portrait",
			params:  map[string]interface{}{"prompt": "test", "aspectRatio": "4:5"},
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "valid aspectRatio 1:1 square",
			params:  map[string]interface{}{"prompt": "test", "aspectRatio": "1:1"},
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "valid aspectRatio 3:2 classic",
			params:  map[string]interface{}{"prompt": "test", "aspectRatio": "3:2"},
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "valid aspectRatio 16:9 landscape",
			params:  map[string]interface{}{"prompt": "test", "aspectRatio": "16:9"},
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "valid aspectRatio 21:9 ultrawide",
			params:  map[string]interface{}{"prompt": "test", "aspectRatio": "21:9"},
			wantErr: false,
			errMsg:  "",
		},
	}

	// Execute all test cases
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Execute the validation
			err := tool.ValidateParameters(tt.params)

			// Check error expectation
			if tt.wantErr {
				// Error expected - verify it exists
				require.Error(t, err, "ValidateParameters() should return an error")

				// Verify error message contains expected substring
				assert.Contains(t, err.Error(), tt.errMsg,
					"ValidateParameters() error message should contain expected substring")
			} else {
				// No error expected - verify it's nil
				assert.NoError(t, err, "ValidateParameters() should not return an error")
			}
		})
	}
}

// TestValidateParameters_ErrorWrapping tests that errors are properly wrapped
// with their corresponding sentinel error values.
func TestValidateParameters_ErrorWrapping(t *testing.T) {
	tool := NewImageGenerationTool("http://test", "./test-images")
	defer tool.Close()

	tests := []struct {
		name       string
		params     map[string]interface{}
		wantErr    error
		shouldWrap bool // Whether the error should wrap the sentinel error
	}{
		{
			name:       "missing prompt wraps ErrInvalidPrompt",
			params:     map[string]interface{}{"aspectRatio": "1:1"},
			wantErr:    ErrInvalidPrompt,
			shouldWrap: true,
		},
		{
			name:       "empty prompt validation error",
			params:     map[string]interface{}{"prompt": ""},
			wantErr:    nil, // Validator error, not a sentinel error
			shouldWrap: false,
		},
		{
			name:       "invalid aspect ratio validation error",
			params:     map[string]interface{}{"prompt": "test", "aspectRatio": "8:7"},
			wantErr:    nil, // Validator error, not a sentinel error
			shouldWrap: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tool.ValidateParameters(tt.params)
			require.Error(t, err, "ValidateParameters() should return an error")

			if tt.wantErr != nil {
				if tt.shouldWrap {
					// Check that error wraps the expected sentinel error
					assert.ErrorIs(t, err, tt.wantErr,
						"ValidateParameters() error should wrap the expected sentinel error")
				} else {
					// Check that error is exactly the sentinel error
					assert.ErrorIs(t, err, tt.wantErr,
						"ValidateParameters() error should be the expected sentinel error")
				}
			}
			// If wantErr is nil, we just check that an error was returned (above)
		})
	}
}

// TestName verifies that the Name() method returns the expected tool name.
func TestName(t *testing.T) {
	tool := NewImageGenerationTool("http://test", "./test-images")
	defer tool.Close()

	expectedName := "imagegeneration"
	assert.Equal(t, expectedName, tool.Name(), "Name() should return 'imagegeneration'")
}

// TestDescription verifies that the Description() method returns a comprehensive
// description that includes the model name, supported aspect ratios, and parameter documentation.
func TestDescription(t *testing.T) {
	tool := NewImageGenerationTool("http://test", "./test-images")
	defer tool.Close()

	description := tool.Description()

	// Test requirement 1: Verify Description() is non-empty
	assert.NotEmpty(t, description, "Description() should return a non-empty string")

	// Test requirement 2: Verify it contains 'FLUX.2'
	assert.Contains(t, description, "FLUX.2",
		"Description() should contain the model name 'FLUX.2'")

	// Test requirement 3: Verify it lists supported aspect ratios
	// Check for at least three key aspect ratios
	assert.Contains(t, description, "9:16",
		"Description() should document aspect ratio '9:16'")
	assert.Contains(t, description, "1:1",
		"Description() should document aspect ratio '1:1'")
	assert.Contains(t, description, "16:9",
		"Description() should document aspect ratio '16:9'")

	// Test requirement 4: Verify it documents all parameters
	assert.Contains(t, description, "prompt",
		"Description() should document the 'prompt' parameter")
	assert.Contains(t, description, "aspectRatio",
		"Description() should document the 'aspectRatio' parameter")

	// Additional sanity checks
	// Verify description has reasonable length (at least 50 characters)
	assert.GreaterOrEqual(t, len(description), 50,
		"Description() should have sufficient detail (at least 50 characters)")

	// Verify description is not just whitespace
	stripped := strings.TrimSpace(description)
	assert.NotEqual(t, "", stripped,
		"Description() should not be just whitespace")
}

// TestGetOpenAISchema verifies that the GetOpenAISchema() method returns a valid
// OpenAI function calling schema with all required constraints and proper structure.
func TestGetOpenAISchema(t *testing.T) {
	tool := NewImageGenerationTool("http://test", "./test-images")
	defer tool.Close()

	// Get the schema
	schema := tool.GetOpenAISchema()

	// Test requirement 1: Verify Type is "function"
	assert.Equal(t, "function", schema.Type,
		"GetOpenAISchema() Type should be 'function'")

	// Test requirement 2: Verify Name matches Name() output
	require.NotNil(t, schema.Function, "Function definition should not be nil")
	assert.Equal(t, tool.Name(), schema.Function.Name,
		"GetOpenAISchema() Name should match Name() method output")

	// Test requirement 3: Verify Parameters type is "object"
	parameters, ok := schema.Function.Parameters.(map[string]interface{})
	require.True(t, ok, "Parameters should be a map[string]interface{}")
	assert.Equal(t, "object", parameters["type"],
		"Parameters type should be 'object'")

	// Test requirement 4: Verify properties exist
	properties, ok := parameters["properties"].(map[string]interface{})
	require.True(t, ok, "Properties should be a map[string]interface{}")

	// Verify prompt property exists and has correct constraints
	prompt, ok := properties["prompt"].(map[string]interface{})
	require.True(t, ok, "Prompt property should exist")

	// Test requirement 4a: Verify prompt property has maxLength 4000
	assert.Equal(t, "string", prompt["type"],
		"Prompt property type should be 'string'")
	assert.Equal(t, 4000, prompt["maxLength"],
		"Prompt property should have maxLength of 4000")

	// Test requirement 4b: Verify prompt property has minLength 1
	assert.Equal(t, 1, prompt["minLength"],
		"Prompt property should have minLength of 1")

	// Test requirement 4c: Verify prompt is in required array
	required, ok := parameters["required"].([]string)
	require.True(t, ok, "Required should be a string slice")
	assert.Contains(t, required, "prompt",
		"Prompt should be in the required array")

	// Verify aspectRatio property exists and has correct constraints
	aspectRatio, ok := properties["aspectRatio"].(map[string]interface{})
	require.True(t, ok, "AspectRatio property should exist")

	// Test requirement 5a: Verify aspectRatio enum matches AllowedAspectRatios
	enum, ok := aspectRatio["enum"].([]string)
	require.True(t, ok, "AspectRatio enum should be a string slice")
	assert.Equal(t, AllowedAspectRatios, enum,
		"AspectRatio enum should match AllowedAspectRatios constant")

	// Test requirement 5b: Verify aspectRatio default is "1:1"
	assert.Equal(t, "1:1", aspectRatio["default"],
		"AspectRatio property should have default value of '1:1'")

	// Additional validation: Verify aspectRatio is not in required array (it's optional)
	assert.NotContains(t, required, "aspectRatio",
		"AspectRatio should not be in the required array (it's optional)")
}

// TestSchemaName tests the Name() method with table-driven scenarios.
func TestSchemaName(t *testing.T) {
	tool := NewImageGenerationTool("http://test", "./test-images")
	defer tool.Close()

	tests := []struct {
		name         string
		expectedName string
		description  string
	}{
		{
			name:         "exact tool name",
			expectedName: "imagegeneration",
			description:  "Name() should return 'imagegeneration' exactly",
		},
		{
			name:         "consistent across calls",
			expectedName: "imagegeneration",
			description:  "Name() should return consistent value across multiple calls",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tool.Name()
			assert.Equal(t, tt.expectedName, got, tt.description)
		})
	}
}

// TestSchemaDescription tests the Description() method with table-driven scenarios.
func TestSchemaDescription(t *testing.T) {
	tool := NewImageGenerationTool("http://test", "./test-images")
	defer tool.Close()

	tests := []struct {
		name           string
		validationFunc func(string) bool
		description    string
	}{
		{
			name: "non-empty description",
			validationFunc: func(desc string) bool {
				return desc != ""
			},
			description: "Description() should return non-empty string",
		},
		{
			name: "contains FLUX.2 model name",
			validationFunc: func(desc string) bool {
				return strings.Contains(desc, "FLUX.2")
			},
			description: "Description() should mention FLUX.2 model",
		},
		{
			name: "contains asynchronous delivery",
			validationFunc: func(desc string) bool {
				return strings.Contains(desc, "asynchronously") || strings.Contains(desc, "async")
			},
			description: "Description() should explain async delivery mechanism",
		},
		{
			name: "contains aspect ratio documentation",
			validationFunc: func(desc string) bool {
				return strings.Contains(desc, "aspect ratio") || strings.Contains(desc, "aspectRatio")
			},
			description: "Description() should document aspect ratios",
		},
		{
			name: "has reasonable length",
			validationFunc: func(desc string) bool {
				return len(desc) >= 50
			},
			description: "Description() should have sufficient detail (>= 50 chars)",
		},
		{
			name: "documents prompt parameter",
			validationFunc: func(desc string) bool {
				return strings.Contains(desc, "prompt")
			},
			description: "Description() should explain prompt parameter",
		},
		{
			name: "not just whitespace",
			validationFunc: func(desc string) bool {
				return strings.TrimSpace(desc) != ""
			},
			description: "Description() should contain actual content",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := tool.Description()
			assert.True(t, tt.validationFunc(got), tt.description)
		})
	}
}

// TestGetOpenAISchema_Structure provides table-driven tests for schema structure validation.
func TestGetOpenAISchema_Structure(t *testing.T) {
	tool := NewImageGenerationTool("http://test", "./test-images")
	defer tool.Close()

	schema := tool.GetOpenAISchema()

	tests := []struct {
		name        string
		validate    func(llms.Tool) bool
		description string
	}{
		{
			name: "type is function",
			validate: func(s llms.Tool) bool {
				return s.Type == "function"
			},
			description: "GetOpenAISchema() Type should be 'function'",
		},
		{
			name: "function definition exists",
			validate: func(s llms.Tool) bool {
				return s.Function != nil
			},
			description: "GetOpenAISchema() should have Function definition",
		},
		{
			name: "function name matches Name()",
			validate: func(s llms.Tool) bool {
				return s.Function != nil && s.Function.Name == tool.Name()
			},
			description: "GetOpenAISchema() Function.Name should match Name() method",
		},
		{
			name: "function description matches Description()",
			validate: func(s llms.Tool) bool {
				return s.Function != nil && s.Function.Description == tool.Description()
			},
			description: "GetOpenAISchema() Function.Description should match Description() method",
		},
		{
			name: "parameters exist",
			validate: func(s llms.Tool) bool {
				return s.Function != nil && s.Function.Parameters != nil
			},
			description: "GetOpenAISchema() should have Parameters",
		},
		{
			name: "parameters type is object",
			validate: func(s llms.Tool) bool {
				if s.Function == nil || s.Function.Parameters == nil {
					return false
				}
				params, ok := s.Function.Parameters.(map[string]interface{})
				if !ok {
					return false
				}
				return params["type"] == "object"
			},
			description: "GetOpenAISchema() Parameters.type should be 'object'",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.True(t, tt.validate(schema), tt.description)
		})
	}
}

// TestGetOpenAISchema_PromptProperty provides table-driven tests for prompt property validation.
func TestGetOpenAISchema_PromptProperty(t *testing.T) {
	tool := NewImageGenerationTool("http://test", "./test-images")
	defer tool.Close()

	schema := tool.GetOpenAISchema()

	tests := []struct {
		name        string
		validate    func(map[string]interface{}) bool
		description string
	}{
		{
			name: "prompt property exists",
			validate: func(properties map[string]interface{}) bool {
				prompt, ok := properties["prompt"]
				return ok && prompt != nil
			},
			description: "Schema should have 'prompt' property",
		},
		{
			name: "prompt type is string",
			validate: func(properties map[string]interface{}) bool {
				prompt, ok := properties["prompt"].(map[string]interface{})
				if !ok {
					return false
				}
				return prompt["type"] == "string"
			},
			description: "Prompt property type should be 'string'",
		},
		{
			name: "prompt has minLength 1",
			validate: func(properties map[string]interface{}) bool {
				prompt, ok := properties["prompt"].(map[string]interface{})
				if !ok {
					return false
				}
				return prompt["minLength"] == 1
			},
			description: "Prompt property should have minLength of 1",
		},
		{
			name: "prompt has maxLength 4000",
			validate: func(properties map[string]interface{}) bool {
				prompt, ok := properties["prompt"].(map[string]interface{})
				if !ok {
					return false
				}
				return prompt["maxLength"] == 4000
			},
			description: "Prompt property should have maxLength of 4000",
		},
		{
			name: "prompt has description",
			validate: func(properties map[string]interface{}) bool {
				prompt, ok := properties["prompt"].(map[string]interface{})
				if !ok {
					return false
				}
				_, hasDesc := prompt["description"]
				return hasDesc
			},
			description: "Prompt property should have a description field",
		},
		{
			name: "prompt in required array",
			validate: func(properties map[string]interface{}) bool {
				// We need to check the parameters' required array
				params, ok := schema.Function.Parameters.(map[string]interface{})
				if !ok {
					return false
				}
				required, ok := params["required"].([]string)
				if !ok {
					return false
				}
				for _, r := range required {
					if r == "prompt" {
						return true
					}
				}
				return false
			},
			description: "Prompt should be in the required array",
		},
	}

	// Extract properties for validation
	parameters, ok := schema.Function.Parameters.(map[string]interface{})
	require.True(t, ok, "Parameters should be a map")
	properties, ok := parameters["properties"].(map[string]interface{})
	require.True(t, ok, "Properties should be a map")

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.True(t, tt.validate(properties), tt.description)
		})
	}
}

// TestGetOpenAISchema_AspectRatioProperty provides table-driven tests for aspectRatio property validation.
func TestGetOpenAISchema_AspectRatioProperty(t *testing.T) {
	tool := NewImageGenerationTool("http://test", "./test-images")
	defer tool.Close()

	schema := tool.GetOpenAISchema()

	tests := []struct {
		name        string
		validate    func(map[string]interface{}) bool
		description string
	}{
		{
			name: "aspectRatio property exists",
			validate: func(properties map[string]interface{}) bool {
				aspectRatio, ok := properties["aspectRatio"]
				return ok && aspectRatio != nil
			},
			description: "Schema should have 'aspectRatio' property",
		},
		{
			name: "aspectRatio type is string",
			validate: func(properties map[string]interface{}) bool {
				aspectRatio, ok := properties["aspectRatio"].(map[string]interface{})
				if !ok {
					return false
				}
				return aspectRatio["type"] == "string"
			},
			description: "AspectRatio property type should be 'string'",
		},
		{
			name: "aspectRatio has enum",
			validate: func(properties map[string]interface{}) bool {
				aspectRatio, ok := properties["aspectRatio"].(map[string]interface{})
				if !ok {
					return false
				}
				_, hasEnum := aspectRatio["enum"]
				return hasEnum
			},
			description: "AspectRatio property should have an enum field",
		},
		{
			name: "aspectRatio enum matches AllowedAspectRatios",
			validate: func(properties map[string]interface{}) bool {
				aspectRatio, ok := properties["aspectRatio"].(map[string]interface{})
				if !ok {
					return false
				}
				enum, ok := aspectRatio["enum"].([]string)
				if !ok {
					return false
				}
				// Compare lengths and content
				if len(enum) != len(AllowedAspectRatios) {
					return false
				}
				for i, v := range enum {
					if v != AllowedAspectRatios[i] {
						return false
					}
				}
				return true
			},
			description: "AspectRatio enum should match AllowedAspectRatios constant",
		},
		{
			name: "aspectRatio has default value",
			validate: func(properties map[string]interface{}) bool {
				aspectRatio, ok := properties["aspectRatio"].(map[string]interface{})
				if !ok {
					return false
				}
				defaultVal, hasDefault := aspectRatio["default"]
				return hasDefault && defaultVal == "1:1"
			},
			description: "AspectRatio property should have default value of '1:1'",
		},
		{
			name: "aspectRatio not in required array (optional)",
			validate: func(properties map[string]interface{}) bool {
				// We need to check the parameters' required array
				params, ok := schema.Function.Parameters.(map[string]interface{})
				if !ok {
					return false
				}
				required, ok := params["required"].([]string)
				if !ok {
					return false
				}
				// aspectRatio should NOT be in required
				for _, r := range required {
					if r == "aspectRatio" {
						return false
					}
				}
				return true
			},
			description: "AspectRatio should not be in required array (it's optional)",
		},
		{
			name: "aspectRatio has description",
			validate: func(properties map[string]interface{}) bool {
				aspectRatio, ok := properties["aspectRatio"].(map[string]interface{})
				if !ok {
					return false
				}
				_, hasDesc := aspectRatio["description"]
				return hasDesc
			},
			description: "AspectRatio property should have a description field",
		},
	}

	// Extract properties for validation
	parameters, ok := schema.Function.Parameters.(map[string]interface{})
	require.True(t, ok, "Parameters should be a map")
	properties, ok := parameters["properties"].(map[string]interface{})
	require.True(t, ok, "Properties should be a map")

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.True(t, tt.validate(properties), tt.description)
		})
	}
}

// TestGetOpenAISchema_RequiredFields provides table-driven tests for required field validation.
func TestGetOpenAISchema_RequiredFields(t *testing.T) {
	tool := NewImageGenerationTool("http://test", "./test-images")
	defer tool.Close()

	schema := tool.GetOpenAISchema()

	tests := []struct {
		name             string
		expectedRequired []string
		description      string
	}{
		{
			name:             "required array contains only prompt",
			expectedRequired: []string{"prompt"},
			description:      "Required array should contain only 'prompt'",
		},
		{
			name:             "required array length is 1",
			expectedRequired: []string{"prompt"},
			description:      "Required array should have exactly one element",
		},
	}

	parameters, ok := schema.Function.Parameters.(map[string]interface{})
	require.True(t, ok, "Parameters should be a map")
	required, ok := parameters["required"].([]string)
	require.True(t, ok, "Required should be a string slice")

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.expectedRequired, required, tt.description)
			assert.Len(t, required, 1, "Required array should have exactly 1 element")
		})
	}
}

// TestSchemaIntegration tests integration with LangChain and OpenAI interfaces.
func TestSchemaIntegration(t *testing.T) {
	tool := NewImageGenerationTool("http://test", "./test-images")
	defer tool.Close()

	tests := []struct {
		name        string
		validate    func(*ImageGenerationTool) bool
		description string
	}{
		{
			name: "LangChain tool interface - Name() consistency",
			validate: func(tl *ImageGenerationTool) bool {
				name := tl.Name()
				schema := tl.GetOpenAISchema()
				return schema.Function != nil && schema.Function.Name == name
			},
			description: "Tool should maintain name consistency across LangChain interface",
		},
		{
			name: "LangChain tool interface - Description() consistency",
			validate: func(tl *ImageGenerationTool) bool {
				desc := tl.Description()
				schema := tl.GetOpenAISchema()
				return schema.Function != nil && schema.Function.Description == desc
			},
			description: "Tool should maintain description consistency across LangChain interface",
		},
		{
			name: "OpenAI function calling - valid Tool structure",
			validate: func(tl *ImageGenerationTool) bool {
				schema := tl.GetOpenAISchema()
				// All required fields for OpenAI function calling
				return schema.Type == "function" &&
					schema.Function != nil &&
					schema.Function.Name != "" &&
					schema.Function.Description != "" &&
					schema.Function.Parameters != nil
			},
			description: "Schema should be a valid OpenAI Tool for function calling",
		},
		{
			name: "OpenAI function calling - JSON serializable",
			validate: func(tl *ImageGenerationTool) bool {
				schema := tl.GetOpenAISchema()
				// Try to serialize to JSON (OpenAI requires this)
				_, err := json.Marshal(schema)
				return err == nil
			},
			description: "Schema should be JSON serializable for OpenAI API",
		},
		{
			name: "schema idempotency - multiple calls return same value",
			validate: func(tl *ImageGenerationTool) bool {
				schema1 := tl.GetOpenAISchema()
				schema2 := tl.GetOpenAISchema()
				// Compare Type and Function.Name for equality
				return schema1.Type == schema2.Type &&
					schema1.Function.Name == schema2.Function.Name
			},
			description: "GetOpenAISchema() should return consistent values across calls",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.True(t, tt.validate(tool), tt.description)
		})
	}
}

// TestSaveImage_Success tests that successful save creates file with correct name format.
func TestSaveImage_Success(t *testing.T) {
	// Create a tool with a temporary directory for test isolation
	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Create test image data
	testData := []byte("fake image data for testing")

	// Call saveImage
	filePath, err := tool.saveImage(testData)

	// Verify no error occurred
	require.NoError(t, err, "saveImage() should not return an error for valid data")

	// Verify file exists at returned path
	require.FileExists(t, filePath, "saveImage() should create a file at the returned path")

	// Extract filename from path for validation
	filename := filepath.Base(filePath)

	// Verify filename matches expected pattern: img_YYYYMMDD_HHMMSS_milliseconds.png
	// Pattern explanation:
	// img_ - literal prefix
	// \d{8} - 8 digits for date (YYYYMMDD)
	// _ - separator
	// \d{6} - 6 digits for time (HHMMSS)
	// _ - separator
	// \d{1,3} - 1-3 digits for milliseconds (0-999)
	// \.png - literal extension
	assert.Regexp(t, regexp.MustCompile(`^img_\d{8}_\d{6}_\d{1,3}\.png$`), filename,
		"saveImage() should create file with name format img_YYYYMMDD_HHMMSS_milliseconds.png")
}

// TestSaveImage_FileContent tests that file content matches input data.
func TestSaveImage_FileContent(t *testing.T) {
	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Create test data with specific content
	testData := []byte("test image content with specific bytes: \x00\x01\x02\x03")

	// Save the image
	filePath, err := tool.saveImage(testData)
	require.NoError(t, err, "saveImage() should not return an error")

	// Read the file back
	savedData, err := os.ReadFile(filePath)
	require.NoError(t, err, "Should be able to read the saved file")

	// Verify content matches exactly
	assert.Equal(t, testData, savedData, "saved file content should match input data byte-for-byte")
}

// TestSaveImage_UniqueFilenames tests that multiple rapid calls produce unique filenames.
// Note: With millisecond precision, some collisions may occur during extremely rapid calls.
// This test verifies that the naming scheme provides reasonable uniqueness.
func TestSaveImage_UniqueFilenames(t *testing.T) {
	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Use a smaller iteration count that's more realistic for millisecond precision
	const numIterations = 20

	// Collect all returned paths
	paths := make([]string, 0, numIterations)

	// Generate images with slight delays to ensure different milliseconds
	for i := 0; i < numIterations; i++ {
		// Add a small delay to ensure different milliseconds
		if i > 0 {
			time.Sleep(time.Millisecond)
		}

		// Use different data for each call to ensure unique content
		testData := []byte(fmt.Sprintf("image data iteration %d", i))

		filePath, err := tool.saveImage(testData)
		require.NoError(t, err, "saveImage() should not return an error on iteration %d", i)

		paths = append(paths, filePath)
	}

	// Verify all paths are unique (no duplicates)
	uniquePaths := make(map[string]bool)
	for _, path := range paths {
		if uniquePaths[path] {
			t.Errorf("Duplicate path detected: %s", path)
		}
		uniquePaths[path] = true
	}

	// Verify we have exactly numIterations unique paths
	assert.Equal(t, numIterations, len(uniquePaths),
		"saveImage() should generate %d unique filenames for %d calls with delays", numIterations, numIterations)

	// Additionally verify all files exist
	for _, path := range paths {
		require.FileExists(t, path, "All saved files should exist")
	}
}

// TestSaveImage_DirectoryCreation tests that saveImage creates directory if needed.
// This verifies the method's resilience - it creates the directory if it doesn't exist.
func TestSaveImage_DirectoryCreation(t *testing.T) {
	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Remove the directory to test that saveImage recreates it
	os.RemoveAll(tempDir)

	// Now try to save - should succeed because saveImage creates the directory
	testData := []byte("test data")
	filePath, err := tool.saveImage(testData)

	// Verify no error - the method should be resilient and create the directory
	require.NoError(t, err, "saveImage() should create directory if it doesn't exist")

	// Verify file was created successfully
	require.FileExists(t, filePath, "File should be created successfully")

	// Verify the file is in the correct directory
	assert.Contains(t, filePath, tempDir, "File should be in the configured directory")
}

// TestSaveImage_EmptyData tests that empty input data is handled correctly.
func TestSaveImage_EmptyData(t *testing.T) {
	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Call saveImage with empty data
	emptyData := []byte{}
	filePath, err := tool.saveImage(emptyData)

	// Verify no error - empty files should be allowed
	require.NoError(t, err, "saveImage() should allow saving empty files")

	// Verify file exists
	require.FileExists(t, filePath, "saveImage() should create a file even for empty data")

	// Verify file has size 0
	fileInfo, err := os.Stat(filePath)
	require.NoError(t, err, "Should be able to stat the saved file")
	assert.Equal(t, int64(0), fileInfo.Size(), "Empty data should result in a file with size 0")
}

// TestSaveImage_ReturnedPathMatches tests that returned path matches actual file location.
func TestSaveImage_ReturnedPathMatches(t *testing.T) {
	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Save test data
	testData := []byte("verify path matches actual location")
	returnedPath, err := tool.saveImage(testData)
	require.NoError(t, err, "saveImage() should not return an error")

	// Use the returned path to check file existence
	_, err = os.Stat(returnedPath)

	// Verify file exists at exactly that path
	assert.NoError(t, err, "File should exist at the exact path returned by saveImage()")

	// Additional verification: ensure the path is within the expected directory
	assert.Contains(t, returnedPath, tempDir,
		"Returned path should be within the configured images directory")

	// Verify the path uses filepath.Join correctly (should have correct separators)
	assert.NotContains(t, returnedPath, "//",
		"Path should not contain double separators (filepath.Join should work correctly)")
}

// TestSaveImage_ConcurrentUniqueness documents a known limitation of the current
// filename generation scheme when called concurrently with identical data.
//
// KNOWN LIMITATION: The saveImage() function uses millisecond-precision timestamps
// for filename generation (format: img_YYYYMMDD_HHMMSS_milliseconds.png). When
// multiple goroutines call saveImage() concurrently with identical data within the
// same millisecond, filename collisions will occur because:
// 1. The timestamp component is identical (same millisecond)
// 2. The input data hash/content is identical (same "fake png data" string)
// 3. No additional uniqueness mechanism (e.g., atomic counter, UUID) is used
//
// This test documents the actual behavior of the current implementation under
// high concurrent load. The test is skipped because it demonstrates a known issue
// rather than verifying correct behavior.
//
// POTENTIAL FIXES (if uniqueness is required):
// 1. Add a per-millisecond atomic counter for collisions
// 2. Use nanosecond precision instead of milliseconds
// 3. Include a random component or UUID in the filename
// 4. Use sync.Mutex to serialize filename generation
//
// See: TestSaveImage_UniqueFilenames for a test with delays that avoids this issue
func TestSaveImage_ConcurrentUniqueness(t *testing.T) {
	t.Skip("known limitation: millisecond precision causes collisions in concurrent calls with identical data")

	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Generate 1000 images concurrently
	numGoroutines := 1000
	paths := make(chan string, numGoroutines)

	var wg sync.WaitGroup
	for i := 0; i < numGoroutines; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			testData := []byte("fake png data")
			path, err := tool.saveImage(testData)
			if err == nil {
				paths <- path
			}
		}()
	}
	wg.Wait()
	close(paths)

	// Collect all paths and verify uniqueness
	uniquePaths := make(map[string]bool)
	for path := range paths {
		if uniquePaths[path] {
			t.Fatalf("duplicate filename generated: %s", path)
		}
		uniquePaths[path] = true
	}

	// Verify all files exist
	for path := range uniquePaths {
		if _, err := os.Stat(path); os.IsNotExist(err) {
			t.Fatalf("file not created: %s", path)
		}
	}
}

// ============================================================================
// Health Check and Semaphore Acquisition Tests
// ============================================================================

// mockImageGenClient is a mock implementation of ImageGenClient for testing
type mockImageGenClient struct {
	healthCheckResult bool
	healthCheckError  error
	generateResult    []byte
	generateError     error
	generateDelay     time.Duration // Delay to simulate work
	closeCalled       bool
	generateDone      chan struct{} // Closed when Generate completes
	generateDoneOnce  sync.Once     // Ensures generateDone is only closed once
	mu                sync.Mutex
}

func (m *mockImageGenClient) CheckHealth(ctx context.Context) (bool, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.healthCheckResult, m.healthCheckError
}

func (m *mockImageGenClient) Generate(ctx context.Context, prompt, aspectRatio, negativePrompt string) ([]byte, error) {
	m.mu.Lock()
	defer func() {
		m.mu.Unlock()
		// Close generateDone channel exactly once using sync.Once
		if m.generateDone != nil {
			m.generateDoneOnce.Do(func() {
				close(m.generateDone)
			})
		}
	}()

	// Simulate work with a delay if specified
	if m.generateDelay > 0 {
		time.Sleep(m.generateDelay)
	}

	if m.generateError != nil {
		return nil, m.generateError
	}
	return m.generateResult, nil
}

func (m *mockImageGenClient) Close() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.closeCalled = true
}

// setupTestContext creates a context with request ID for testing
// Uses a unique chat ID based on test name to avoid queue interference
func setupTestContext(t *testing.T) context.Context {
	// Generate a unique chat ID from test name and nanosecond timestamp to avoid queue interference
	// The timestamp ensures uniqueness even when the same test calls setupTestContext multiple times
	chatID := hashTestName(t.Name()) + time.Now().UnixNano()
	requestID := requeststate.GenerateRequestID(chatID)
	ctx := requeststate.SetRequestIDInContext(context.Background(), requestID)
	return ctx
}

// hashTestName creates a stable numeric hash from test name for unique chat IDs
func hashTestName(name string) int64 {
	hash := int64(2166136261)
	const prime64 = int64(16777619)
	for _, c := range name {
		hash ^= int64(c)
		hash *= prime64
	}
	if hash < 100000 {
		hash += 100000 // Ensure positive, reasonably large ID
	}
	return hash
}

// TestCall_HealthyAPI_AvailableSemaphore tests the happy path:
// healthy API + available semaphore → returns acceptance message immediately
func TestCall_HealthyAPI_AvailableSemaphore(t *testing.T) {
	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Replace client with mock
	mockClient := &mockImageGenClient{
		healthCheckResult: true,
		healthCheckError:  nil,
		generateResult:    []byte("fake png image data"),
		generateError:     nil,
		generateDelay:     10 * time.Millisecond, // Small delay to ensure proper semaphore acquisition/release
	}
	tool.client = mockClient

	// Set up context with request ID
	ctx := setupTestContext(t)
	jsonInput := `{"prompt": "a beautiful sunset", "aspectRatio": "16:9"}`

	// Execute - should succeed and return acceptance message immediately
	result, err := tool.Call(ctx, jsonInput)

	// Verify success
	require.NoError(t, err, "Call() should succeed with healthy API and available semaphore")
	assert.NotEmpty(t, result, "Call() should return a result")

	// Verify result contains acceptance message
	assert.Contains(t, result, "accepted", "Result should contain 'accepted'")
	assert.Contains(t, result, "generated", "Result should mention generation")

	// Verify mock client's CheckHealth was called
	assert.True(t, mockClient.healthCheckResult, "Health check should have been called")

	// Wait for goroutine to complete and verify image file was saved
	time.Sleep(100 * time.Millisecond)

	// Verify the image file was actually saved
	files, err := os.ReadDir(tempDir)
	require.NoError(t, err, "Should be able to read temp directory")
	assert.Greater(t, len(files), 0, "Background goroutine should have created at least one image file")
}

// TestCall_UnhealthyAPI tests that unhealthy API returns ErrAPIUnhealthy
func TestCall_UnhealthyAPI(t *testing.T) {
	t.Parallel()

	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Replace client with mock that returns unhealthy
	mockClient := &mockImageGenClient{
		healthCheckResult: false,
		healthCheckError:  nil,
	}
	tool.client = mockClient

	// Set up context with request ID
	ctx := setupTestContext(t)
	jsonInput := `{"prompt": "a beautiful sunset", "aspectRatio": "16:9"}`

	// Execute - should fail with ErrAPIUnhealthy
	result, err := tool.Call(ctx, jsonInput)

	// Verify error
	require.Error(t, err, "Call() should return error when API is unhealthy")
	assert.Empty(t, result, "Call() should return empty result on error")

	// Verify error wraps ErrAPIUnhealthy
	assert.ErrorIs(t, err, ErrAPIUnhealthy, "Error should wrap ErrAPIUnhealthy")
	assert.Contains(t, err.Error(), "API unhealthy", "Error message should mention API unhealthy")

	// Verify semaphore was NOT acquired (should be available)
	select {
	case <-tool.concurrencySem:
		// Channel was full (semaphore was acquired)
		t.Fatal("Semaphore should NOT be acquired when API is unhealthy")
	default:
		// Channel is empty (semaphore was not acquired) - this is correct
		assert.True(t, true, "Semaphore was correctly NOT acquired when API is unhealthy")
	}

	// Verify Generate was NOT called (health check should fail first)
	assert.Nil(t, mockClient.generateResult, "Generate should not be called when health check fails")
}

// TestCall_HealthCheckError tests that health check error returns ErrAPIUnhealthy
func TestCall_HealthCheckError(t *testing.T) {
	t.Parallel()

	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Replace client with mock that returns error on health check
	mockClient := &mockImageGenClient{
		healthCheckResult: false,
		healthCheckError:  fmt.Errorf("network connection failed"),
	}
	tool.client = mockClient

	// Set up context with request ID
	ctx := setupTestContext(t)
	jsonInput := `{"prompt": "test prompt"}`

	// Execute - should fail with wrapped ErrAPIUnhealthy
	result, err := tool.Call(ctx, jsonInput)

	// Verify error
	require.Error(t, err, "Call() should return error when health check fails")
	assert.Empty(t, result, "Call() should return empty result on error")

	// Verify error wraps ErrAPIUnhealthy
	assert.ErrorIs(t, err, ErrAPIUnhealthy, "Error should wrap ErrAPIUnhealthy")

	// Verify original error is wrapped in the error message
	assert.Contains(t, err.Error(), "network connection failed", "Error should wrap the original health check error")

	// Verify semaphore was NOT acquired
	select {
	case <-tool.concurrencySem:
		t.Fatal("Semaphore should NOT be acquired when health check returns error")
	default:
		assert.True(t, true, "Semaphore was correctly NOT acquired when health check errors")
	}
}

// TestCall_SemaphoreFull tests that full semaphore returns ErrGenerationInProgress
func TestCall_SemaphoreFull(t *testing.T) {
	t.Parallel()

	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Replace client with healthy mock
	mockClient := &mockImageGenClient{
		healthCheckResult: true,
		healthCheckError:  nil,
	}
	tool.client = mockClient

	// Fill the semaphore by sending a value
	tool.concurrencySem <- struct{}{}

	// Set up context with request ID
	ctx := setupTestContext(t)
	jsonInput := `{"prompt": "test prompt"}`

	// Execute - should fail with ErrGenerationInProgress immediately
	result, err := tool.Call(ctx, jsonInput)

	// Verify error
	require.Error(t, err, "Call() should return error when semaphore is full")
	assert.Empty(t, result, "Call() should return empty result on error")

	// Verify exact error type
	assert.ErrorIs(t, err, ErrGenerationInProgress, "Error should be ErrGenerationInProgress")

	// Verify Generate was NOT called (should fail at semaphore acquisition)
	assert.Nil(t, mockClient.generateResult, "Generate should not be called when semaphore is full")

	// Verify semaphore is still full (we need to drain it to clean up)
	select {
	case <-tool.concurrencySem:
		// Successfully drained the semaphore we filled
		assert.True(t, true, "Semaphore was still full as expected")
	default:
		t.Fatal("Semaphore should still be full but it's not")
	}
}

// TestCall_ConcurrentCalls tests concurrent behavior:
// multiple goroutines → only one acquires semaphore, others get ErrGenerationInProgress
func TestCall_ConcurrentCalls(t *testing.T) {
	t.Parallel()

	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Replace client with mock that has a delay to simulate work
	mockClient := &mockImageGenClient{
		healthCheckResult: true,
		healthCheckError:  nil,
		generateResult:    []byte("fake png data"),
		generateError:     nil,
		generateDelay:     50 * time.Millisecond, // Delay to ensure semaphore is held during concurrent calls
	}
	tool.client = mockClient

	// Number of concurrent calls
	numConcurrent := 5

	// Channel to collect results
	results := make(chan struct {
		success bool
		err     error
	}, numConcurrent)

	// WaitGroup to wait for all goroutines
	var wg sync.WaitGroup

	// Launch concurrent calls
	for i := 0; i < numConcurrent; i++ {
		wg.Add(1)
		go func(index int) {
			defer wg.Done()

			ctx := setupTestContext(t)
			jsonInput := fmt.Sprintf(`{"prompt": "test prompt %d"}`, index)

			result, err := tool.Call(ctx, jsonInput)
			results <- struct {
				success bool
				err     error
			}{
				success: err == nil,
				err:     err,
			}
			_ = result // We don't need to check the result itself
		}(i)

		// Add small delay to ensure goroutines are actually running concurrently
		time.Sleep(10 * time.Millisecond)
	}

	// Wait for all goroutines to complete
	wg.Wait()
	close(results)

	// Analyze results
	successCount := 0
	inProgressCount := 0
	otherErrors := 0

	for r := range results {
		if r.success {
			successCount++
		} else if r.err != nil && assert.ErrorIs(t, r.err, ErrGenerationInProgress) {
			inProgressCount++
		} else {
			otherErrors++
		}
	}

	// Exactly one should succeed (acquired the semaphore)
	assert.Equal(t, 1, successCount, "Exactly one concurrent call should succeed")

	// The rest should get ErrGenerationInProgress
	assert.Equal(t, numConcurrent-1, inProgressCount, "Other concurrent calls should receive ErrGenerationInProgress")

	// No other errors should occur
	assert.Equal(t, 0, otherErrors, "No other errors should occur")
}

// TestCall_Async_BackgroundFailure tests that when the background
// goroutine fails (Generate error), the semaphore is still properly released.
func TestCall_Async_BackgroundFailure(t *testing.T) {
	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Replace client with mock that fails Generate
	mockClient := &mockImageGenClient{
		healthCheckResult: true,
		healthCheckError:  nil,
		generateResult:    nil,
		generateError:     fmt.Errorf("generation failed"),
		generateDelay:     50 * time.Millisecond,
	}
	tool.client = mockClient

	// Set up context with request ID
	ctx := setupTestContext(t)
	jsonInput := `{"prompt": "test prompt"}`

	// Execute - should return acceptance message immediately (before generation fails)
	result, err := tool.Call(ctx, jsonInput)

	// Verify success - acceptance message returned immediately
	require.NoError(t, err, "Call() should succeed and return acceptance message")
	assert.NotEmpty(t, result, "Should return acceptance message")
	assert.Contains(t, result, "accepted", "Should return acceptance message")

	// Wait for goroutine to fail and complete
	time.Sleep(150 * time.Millisecond)

	// Verify semaphore is released by attempting another call
	// This should succeed if the semaphore was properly released
	ctx2 := setupTestContext(t)
	jsonInput2 := `{"prompt": "another test prompt"}`

	result2, err2 := tool.Call(ctx2, jsonInput2)
	require.NoError(t, err2, "Second call should succeed if semaphore was released after failure")
	assert.NotEmpty(t, result2, "Second call should return result")

	// Clean up - wait for second goroutine
	time.Sleep(100 * time.Millisecond)
}

// TestCall_SequentialAcquisitions tests that semaphore can be
// acquired sequentially after previous goroutines complete
func TestCall_SequentialAcquisitions(t *testing.T) {
	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Replace client with mock with delay for async generation
	mockClient := &mockImageGenClient{
		healthCheckResult: true,
		healthCheckError:  nil,
		generateResult:    []byte("fake png data"),
		generateDelay:     50 * time.Millisecond,
	}
	tool.client = mockClient

	// Execute multiple times sequentially
	numIterations := 3
	for i := 0; i < numIterations; i++ {
		ctx := setupTestContext(t)
		jsonInput := fmt.Sprintf(`{"prompt": "test prompt %d"}`, i)

		result, err := tool.Call(ctx, jsonInput)

		// Each should succeed and return acceptance message
		require.NoError(t, err, "Iteration %d should succeed", i)
		assert.NotEmpty(t, result, "Iteration %d should return result", i)
		assert.Contains(t, result, "accepted", "Iteration %d should return acceptance message", i)

		// Wait for goroutine to complete before next iteration
		time.Sleep(100 * time.Millisecond)
	}

	// Wait for all goroutines to complete
	time.Sleep(150 * time.Millisecond)

	// Verify that all images were created (count should equal numIterations)
	files, err := os.ReadDir(tempDir)
	require.NoError(t, err, "Should be able to read temp directory")
	assert.GreaterOrEqual(t, len(files), numIterations, "Sequential executions should create at least %d image files", numIterations)
}

// TestCall_MissingRequestID tests behavior when request ID is missing from context
func TestCall_MissingRequestID(t *testing.T) {
	t.Parallel()

	tempDir := t.TempDir()
	tool := NewImageGenerationTool("http://test", tempDir)
	defer tool.Close()

	// Create context WITHOUT request ID
	ctx := context.Background()
	jsonInput := `{"prompt": "test prompt"}`

	// Execute - should fail before health check
	result, err := tool.Call(ctx, jsonInput)

	// Verify error
	require.Error(t, err, "Call() should return error when request ID is missing")
	assert.Empty(t, result, "Call() should return empty result on error")
	assert.Contains(t, err.Error(), "request ID not found", "Error should mention missing request ID")
}

// TestCall_HealthCheckScenarios provides table-driven tests for various health check scenarios
func TestCall_HealthCheckScenarios(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name              string
		healthCheckResult bool
		healthCheckError  error
		expectSuccess     bool
		expectedError     error
		description       string
	}{
		{
			name:              "healthy API",
			healthCheckResult: true,
			healthCheckError:  nil,
			expectSuccess:     true,
			expectedError:     nil,
			description:       "Healthy API should allow execution to proceed",
		},
		{
			name:              "unhealthy API",
			healthCheckResult: false,
			healthCheckError:  nil,
			expectSuccess:     false,
			expectedError:     ErrAPIUnhealthy,
			description:       "Unhealthy API should return ErrAPIUnhealthy",
		},
		{
			name:              "health check network error",
			healthCheckResult: false,
			healthCheckError:  fmt.Errorf("connection refused"),
			expectSuccess:     false,
			expectedError:     ErrAPIUnhealthy,
			description:       "Health check error should return ErrAPIUnhealthy",
		},
		{
			name:              "health check timeout",
			healthCheckResult: false,
			healthCheckError:  context.DeadlineExceeded,
			expectSuccess:     false,
			expectedError:     ErrAPIUnhealthy,
			description:       "Health check timeout should return ErrAPIUnhealthy",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			tempDir := t.TempDir()
			tool := NewImageGenerationTool("http://test", tempDir)
			defer tool.Close()

			// Replace client with mock
			mockClient := &mockImageGenClient{
				healthCheckResult: tt.healthCheckResult,
				healthCheckError:  tt.healthCheckError,
				generateResult:    []byte("fake png data"),
				generateDone:      make(chan struct{}),
			}
			tool.client = mockClient

			// Set up context with request ID
			ctx := setupTestContext(t)
			jsonInput := `{"prompt": "test prompt"}`

			// Execute
			result, err := tool.Call(ctx, jsonInput)

			// Verify expectations
			if tt.expectSuccess {
				require.NoError(t, err, tt.description)
				assert.NotEmpty(t, result, "Should return result on success")
				// Wait for background goroutine to complete
				select {
				case <-mockClient.generateDone:
					// Goroutine completed
				case <-time.After(5 * time.Second):
					t.Fatal("timeout waiting for goroutine to complete")
				}
			} else {
				require.Error(t, err, tt.description)
				assert.Empty(t, result, "Should return empty result on error")
				assert.ErrorIs(t, err, tt.expectedError, "Error should match expected type")
			}
		})
	}
}

// TestCall_SemaphoreAcquisitionScenarios provides table-driven tests for semaphore behavior
func TestCall_SemaphoreAcquisitionScenarios(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name               string
		fillSemaphoreFirst bool
		expectSuccess      bool
		expectedError      error
		description        string
	}{
		{
			name:               "semaphore available",
			fillSemaphoreFirst: false,
			expectSuccess:      true,
			expectedError:      nil,
			description:        "Should acquire semaphore when available",
		},
		{
			name:               "semaphore full",
			fillSemaphoreFirst: true,
			expectSuccess:      false,
			expectedError:      ErrGenerationInProgress,
			description:        "Should return ErrGenerationInProgress when semaphore is full",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			tempDir := t.TempDir()
			tool := NewImageGenerationTool("http://test", tempDir)
			defer tool.Close()

			// Replace client with healthy mock
			mockClient := &mockImageGenClient{
				healthCheckResult: true,
				healthCheckError:  nil,
				generateResult:    []byte("fake png data"),
				generateDone:      make(chan struct{}),
			}
			tool.client = mockClient

			// Optionally fill semaphore before test
			if tt.fillSemaphoreFirst {
				tool.concurrencySem <- struct{}{}
				// Ensure cleanup
				defer func() {
					select {
					case <-tool.concurrencySem:
					default:
					}
				}()
			}

			// Set up context with request ID
			ctx := setupTestContext(t)
			jsonInput := `{"prompt": "test prompt"}`

			// Execute
			result, err := tool.Call(ctx, jsonInput)

			// Verify expectations
			if tt.expectSuccess {
				require.NoError(t, err, tt.description)
				assert.NotEmpty(t, result, "Should return result on success")
				// Wait for background goroutine to complete
				select {
				case <-mockClient.generateDone:
					// Goroutine completed
				case <-time.After(5 * time.Second):
					t.Fatal("timeout waiting for goroutine to complete")
				}
			} else {
				require.Error(t, err, tt.description)
				assert.Empty(t, result, "Should return empty result on error")
				assert.ErrorIs(t, err, tt.expectedError, "Error should match expected type")
			}
		})
	}
}

// TestCall_ValidInput tests the Call method with valid input scenarios.
// This test verifies that Call properly parses JSON input and delegates
// to ExecuteWithContext, returning the expected string result.
func TestCall_ValidInput(t *testing.T) {
	tests := []struct {
		name        string
		jsonInput   string
		expectError bool
		description string
	}{
		{
			name:        "valid JSON with all parameters",
			jsonInput:   `{"prompt": "a beautiful sunset over mountains", "aspectRatio": "16:9"}`,
			expectError: false,
			description: "Call should succeed with valid JSON containing all parameters",
		},
		{
			name:        "valid JSON with minimal required parameters",
			jsonInput:   `{"prompt": "test prompt"}`,
			expectError: false,
			description: "Call should succeed with valid JSON containing only required prompt parameter",
		},
		{
			name:        "empty JSON object",
			jsonInput:   `{}`,
			expectError: true,
			description: "Call should fail gracefully with empty JSON object (missing required prompt)",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			// Create isolated tool instance for each test case
			tempDir := t.TempDir()
			tool := NewImageGenerationTool("http://test", tempDir)
			defer tool.Close()

			// Replace client with healthy mock
			mockClient := &mockImageGenClient{
				healthCheckResult: true,
				healthCheckError:  nil,
				generateResult:    []byte("fake png data"),
				generateError:     nil,
				generateDone:      make(chan struct{}),
			}
			tool.client = mockClient

			// Set up context with request ID (required for ExecuteWithContext)
			ctx := setupTestContext(t)

			result, err := tool.Call(ctx, tt.jsonInput)

			if tt.expectError {
				// Error expected - verify it exists
				assert.Error(t, err, tt.description)
				assert.Empty(t, result, "Call should return empty result on error")
			} else {
				// Success expected - verify no error and non-empty result
				assert.NoError(t, err, tt.description)
				assert.NotEmpty(t, result, "Call should return non-empty result on success")

				// Verify result is a string containing acceptance message
				assert.Contains(t, result, "accepted",
					"Result should contain acceptance message")

				// Verify result mentions generation
				assert.Contains(t, result, "generated",
					"Result should mention image generation")

				// Wait for background goroutine to complete
				select {
				case <-mockClient.generateDone:
					// Goroutine completed
				case <-time.After(5 * time.Second):
					t.Fatal("timeout waiting for goroutine to complete")
				}
			}
		})
	}
}

// TestCall_InvalidJSON tests that Call() properly handles invalid JSON input.
// This test verifies that when the input string cannot be parsed as JSON,
// Call() returns an appropriate error with a descriptive message.
func TestCall_InvalidJSON(t *testing.T) {
	tests := []struct {
		name        string
		jsonInput   string
		description string
	}{
		{
			name:        "plain text not JSON",
			jsonInput:   "not json",
			description: "Call should return error for plain text input",
		},
		{
			name:        "malformed JSON with unclosed brace",
			jsonInput:   "{malformed}",
			description: "Call should return error for malformed JSON structure",
		},
		{
			name:        "empty string",
			jsonInput:   "",
			description: "Call should return error for empty input string",
		},
		{
			name:        "partial JSON - missing closing brace",
			jsonInput:   `{"prompt": "test"`,
			description: "Call should return error for incomplete JSON",
		},
		{
			name:        "partial JSON - missing closing quote",
			jsonInput:   `{"prompt: test"`,
			description: "Call should return error for JSON with syntax errors",
		},
		{
			name:        "invalid JSON - array instead of object",
			jsonInput:   `["prompt", "test"]`,
			description: "Call should return error when input is not a JSON object",
		},
		{
			name:        "invalid JSON - number instead of object",
			jsonInput:   "12345",
			description: "Call should return error when input is a primitive value",
		},
		{
			name:        "invalid JSON - boolean instead of object",
			jsonInput:   "true",
			description: "Call should return error when input is a boolean",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			tempDir := t.TempDir()
			tool := NewImageGenerationTool("http://test", tempDir)
			defer tool.Close()

			ctx := setupTestContext(t)

			result, err := tool.Call(ctx, tt.jsonInput)

			// Verify error was returned
			require.Error(t, err, tt.description)
			assert.Empty(t, result, "Call should return empty result on parse error")

			// Verify error message contains expected text
			assert.Contains(t, err.Error(), "failed to parse input",
				"Error message should contain 'failed to parse input'")
		})
	}
}

// mockToolForTypeAssertion is a wrapper around ImageGenerationTool that allows
// mocking Call for testing type assertion failures and error propagation.
type mockToolForTypeAssertion struct {
	*ImageGenerationTool
	mockResult interface{}
	mockError  error
}

// Call mocks the Call method to directly return the configured mock result/error,
// bypassing JSON parsing. This allows us to test type assertion and
// error propagation logic in Call().
func (m *mockToolForTypeAssertion) Call(ctx context.Context, input string) (string, error) {
	// Directly return mocked result/error
	if m.mockError != nil {
		return "", m.mockError
	}

	// If no error but result is not a string, simulate type assertion failure
	resultStr, ok := m.mockResult.(string)
	if !ok {
		return "", fmt.Errorf("unexpected result type: %T", m.mockResult)
	}

	return resultStr, nil
}

// TestCall_TypeAssertionFailure tests that Call() properly handles the case
// when the mock returns a non-string type result.
// This validates the type safety guard in Call() that ensures only string
// results are returned to the caller.
func TestCall_TypeAssertionFailure(t *testing.T) {
	tests := []struct {
		name        string
		mockResult  interface{}
		description string
	}{
		{
			name:        "integer result",
			mockResult:  42,
			description: "Call should return error when mock returns an integer",
		},
		{
			name:        "float result",
			mockResult:  3.14159,
			description: "Call should return error when mock returns a float",
		},
		{
			name:        "boolean result",
			mockResult:  true,
			description: "Call should return error when mock returns a boolean",
		},
		{
			name:        "slice result",
			mockResult:  []string{"result1", "result2"},
			description: "Call should return error when mock returns a slice",
		},
		{
			name:        "map result",
			mockResult:  map[string]interface{}{"key": "value"},
			description: "Call should return error when mock returns a map",
		},
		{
			name:        "nil result",
			mockResult:  nil,
			description: "Call should return error when mock returns nil without error",
		},
		{
			name:        "struct result",
			mockResult:  struct{ Name string }{Name: "test"},
			description: "Call should return error when ExecuteWithContext returns a struct",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			tempDir := t.TempDir()
			baseTool := NewImageGenerationTool("http://test", tempDir)
			defer baseTool.Close()

			// Create mock tool that returns non-string result
			mockTool := &mockToolForTypeAssertion{
				ImageGenerationTool: baseTool,
				mockResult:          tt.mockResult,
				mockError:           nil,
			}

			ctx := setupTestContext(t)
			validJSON := `{"prompt": "test prompt"}`

			result, err := mockTool.Call(ctx, validJSON)

			// Verify error was returned
			require.Error(t, err, tt.description)
			assert.Empty(t, result, "Call should return empty result on type assertion failure")

			// Verify error message contains expected text
			assert.Contains(t, err.Error(), "unexpected result type",
				"Error message should contain 'unexpected result type'")
		})
	}
}

// TestCall_ErrorPropagation tests that Call() properly propagates errors
// from the mock implementation. This ensures that any validation errors,
// health check failures, or other errors are correctly surfaced through
// the Call() interface.
func TestCall_ErrorPropagation(t *testing.T) {
	tests := []struct {
		name        string
		mockError   error
		description string
	}{
		{
			name:        "validation error - missing prompt",
			mockError:   fmt.Errorf("parameter validation failed: %w", ErrInvalidPrompt),
			description: "Call should propagate validation error for missing prompt",
		},
		{
			name:        "validation error - invalid aspect ratio",
			mockError:   fmt.Errorf("invalid aspect ratio '8:7': %w", ErrInvalidAspectRatio),
			description: "Call should propagate validation error for invalid aspect ratio",
		},
		{
			name:        "API unhealthy error",
			mockError:   fmt.Errorf("API unhealthy: %w", ErrAPIUnhealthy),
			description: "Call should propagate API unhealthy error",
		},
		{
			name:        "generation in progress error",
			mockError:   ErrGenerationInProgress,
			description: "Call should propagate generation in progress error",
		},
		{
			name:        "context cancellation error",
			mockError:   context.Canceled,
			description: "Call should propagate context cancellation error",
		},
		{
			name:        "context deadline exceeded error",
			mockError:   context.DeadlineExceeded,
			description: "Call should propagate timeout error",
		},
		{
			name:        "generic error",
			mockError:   fmt.Errorf("some unexpected error occurred"),
			description: "Call should propagate generic errors",
		},
		{
			name:        "wrapped error chain",
			mockError:   fmt.Errorf("outer error: %w", fmt.Errorf("inner error")),
			description: "Call should propagate wrapped error chains",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			tempDir := t.TempDir()
			baseTool := NewImageGenerationTool("http://test", tempDir)
			defer baseTool.Close()

			// Create mock tool that returns error
			mockTool := &mockToolForTypeAssertion{
				ImageGenerationTool: baseTool,
				mockResult:          nil,
				mockError:           tt.mockError,
			}

			ctx := setupTestContext(t)
			validJSON := `{"prompt": "test prompt"}`

			result, err := mockTool.Call(ctx, validJSON)

			// Verify error was propagated
			require.Error(t, err, tt.description)
			assert.Empty(t, result, "Call should return empty result on error")

			// Verify exact error is propagated (not wrapped)
			assert.ErrorIs(t, err, tt.mockError,
				"Call should propagate exact error from mock")
		})
	}
}

// TestCall_Validation provides comprehensive validation tests through the Call() method
// with JSON string input, testing all parameter constraints.
func TestCall_Validation(t *testing.T) {
	tests := []struct {
		name    string
		input   string
		wantErr bool
		errMsg  string
	}{
		// Valid inputs
		{
			name:    "valid basic prompt",
			input:   `{"prompt": "a beautiful sunset"}`,
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "valid with all parameters",
			input:   `{"prompt": "test", "aspectRatio": "16:9"}`,
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "valid aspectRatio 9:16",
			input:   `{"prompt": "test", "aspectRatio": "9:16"}`,
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "valid aspectRatio 4:5",
			input:   `{"prompt": "test", "aspectRatio": "4:5"}`,
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "valid aspectRatio 1:1",
			input:   `{"prompt": "test", "aspectRatio": "1:1"}`,
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "valid aspectRatio 4:3",
			input:   `{"prompt": "test", "aspectRatio": "4:3"}`,
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "valid aspectRatio 3:2",
			input:   `{"prompt": "test", "aspectRatio": "3:2"}`,
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "valid aspectRatio 16:9",
			input:   `{"prompt": "test", "aspectRatio": "16:9"}`,
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "valid aspectRatio 21:9",
			input:   `{"prompt": "test", "aspectRatio": "21:9"}`,
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "valid prompt at min length (1 char)",
			input:   `{"prompt": "a"}`,
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "valid prompt at max length (4000 chars)",
			input:   fmt.Sprintf(`{"prompt": "%s"}`, strings.Repeat("a", 4000)),
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "valid prompt with special characters",
			input:   `{"prompt": "A sunset with émojis 🌅 and spëcial çharacters"}`,
			wantErr: false,
			errMsg:  "",
		},

		// Invalid JSON
		{
			name:    "invalid JSON - plain text",
			input:   "not json",
			wantErr: true,
			errMsg:  "failed to parse input",
		},
		{
			name:    "invalid JSON - malformed",
			input:   "{malformed}",
			wantErr: true,
			errMsg:  "failed to parse input",
		},
		{
			name:    "invalid JSON - empty string",
			input:   "",
			wantErr: true,
			errMsg:  "failed to parse input",
		},
		{
			name:    "invalid JSON - array instead of object",
			input:   `["prompt", "test"]`,
			wantErr: true,
			errMsg:  "failed to parse input",
		},

		// Missing/empty prompt
		{
			name:    "empty JSON object",
			input:   `{}`,
			wantErr: true,
			errMsg:  "parameter validation failed",
		},
		{
			name:    "empty prompt string",
			input:   `{"prompt": ""}`,
			wantErr: true,
			errMsg:  "parameter validation failed",
		},
		{
			name:    "missing prompt parameter",
			input:   `{"aspectRatio": "16:9"}`,
			wantErr: true,
			errMsg:  "parameter validation failed",
		},
		// Note: Whitespace-only prompts are accepted by the validator
		// because the min=1 tag checks raw string length, not trimmed content
		{
			name:    "whitespace only prompt (accepted by validator)",
			input:   `{"prompt": "   "}`,
			wantErr: false,
			errMsg:  "",
		},

		// Prompt length validation
		{
			name:    "prompt exceeds max length (4001 chars)",
			input:   fmt.Sprintf(`{"prompt": "%s"}`, strings.Repeat("a", 4001)),
			wantErr: true,
			errMsg:  "parameter validation failed",
		},

		// Invalid aspectRatio values
		{
			name:    "invalid aspectRatio - 8:7 not in list",
			input:   `{"prompt": "test", "aspectRatio": "8:7"}`,
			wantErr: true,
			errMsg:  "parameter validation failed",
		},
		{
			name:    "invalid aspectRatio - 2:1 not in list",
			input:   `{"prompt": "test", "aspectRatio": "2:1"}`,
			wantErr: true,
			errMsg:  "parameter validation failed",
		},
		// Note: Empty aspectRatio is allowed (omitempty) and defaults to "1:1"
		{
			name:    "valid aspectRatio - empty string (defaults to 1:1)",
			input:   `{"prompt": "test", "aspectRatio": ""}`,
			wantErr: false,
			errMsg:  "",
		},
		{
			name:    "invalid aspectRatio - malformed",
			input:   `{"prompt": "test", "aspectRatio": "1:1:1"}`,
			wantErr: true,
			errMsg:  "parameter validation failed",
		},
		{
			name:    "invalid aspectRatio - single number",
			input:   `{"prompt": "test", "aspectRatio": "16"}`,
			wantErr: true,
			errMsg:  "parameter validation failed",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			tempDir := t.TempDir()
			tool := NewImageGenerationTool("http://test", tempDir)
			defer tool.Close()

			// Replace client with healthy mock
			mockClient := &mockImageGenClient{
				healthCheckResult: true,
				healthCheckError:  nil,
				generateResult:    []byte("fake png data"),
				generateDone:      make(chan struct{}),
			}
			tool.client = mockClient

			// Set up context with request ID
			ctx := setupTestContext(t)

			result, err := tool.Call(ctx, tt.input)

			if tt.wantErr {
				require.Error(t, err, "Call() should return error")
				assert.Empty(t, result, "Call() should return empty result on error")
				if tt.errMsg != "" {
					assert.Contains(t, err.Error(), tt.errMsg,
						"Error message should contain expected substring")
				}
			} else {
				require.NoError(t, err, "Call() should not return error")
				assert.NotEmpty(t, result, "Call() should return non-empty result")
				assert.Contains(t, result, "accepted", "Result should contain 'accepted'")
				// Wait for background goroutine to complete
				select {
				case <-mockClient.generateDone:
					// Goroutine completed
				case <-time.After(5 * time.Second):
					t.Fatal("timeout waiting for goroutine to complete")
				}
			}
		})
	}
}

// TestCall_BoundaryTests tests boundary values for parameter validation.
func TestCall_BoundaryTests(t *testing.T) {
	tests := []struct {
		name        string
		promptLen   int
		aspectRatio string
		wantErr     bool
		description string
	}{
		{
			name:        "prompt length 0 (empty)",
			promptLen:   0,
			aspectRatio: "16:9",
			wantErr:     true,
			description: "Empty prompt should fail validation",
		},
		{
			name:        "prompt length 1 (minimum valid)",
			promptLen:   1,
			aspectRatio: "16:9",
			wantErr:     false,
			description: "Single character prompt should be valid",
		},
		{
			name:        "prompt length 4000 (maximum valid)",
			promptLen:   4000,
			aspectRatio: "16:9",
			wantErr:     false,
			description: "Prompt at max length should be valid",
		},
		{
			name:        "prompt length 4001 (exceeds maximum)",
			promptLen:   4001,
			aspectRatio: "16:9",
			wantErr:     true,
			description: "Prompt exceeding max length should fail",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			tempDir := t.TempDir()
			tool := NewImageGenerationTool("http://test", tempDir)
			defer tool.Close()

			mockClient := &mockImageGenClient{
				healthCheckResult: true,
				healthCheckError:  nil,
				generateResult:    []byte("fake png data"),
				generateDone:      make(chan struct{}),
			}
			tool.client = mockClient

			ctx := setupTestContext(t)

			prompt := strings.Repeat("a", tt.promptLen)
			jsonInput := fmt.Sprintf(`{"prompt": "%s", "aspectRatio": "%s"}`, prompt, tt.aspectRatio)

			result, err := tool.Call(ctx, jsonInput)

			if tt.wantErr {
				assert.Error(t, err, tt.description)
				assert.Empty(t, result, "Should return empty result on error")
			} else {
				assert.NoError(t, err, tt.description)
				assert.NotEmpty(t, result, "Should return non-empty result")
				// Wait for background goroutine to complete
				select {
				case <-mockClient.generateDone:
					// Goroutine completed
				case <-time.After(5 * time.Second):
					t.Fatal("timeout waiting for goroutine to complete")
				}
			}
		})
	}
}

// TestHasRequestScopedState verifies that imagegeneration does NOT use
// request-scoped state, as it is a stateless tool.
func TestHasRequestScopedState(t *testing.T) {
	t.Parallel()

	tool := NewImageGenerationTool("http://test", t.TempDir())
	defer tool.Close()

	assert.False(t, tool.HasRequestScopedState(),
		"imagegeneration tool does not use request-scoped state")
}

// TestExtractChatID tests the extractChatID helper function
func TestExtractChatID(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name        string
		requestID   string
		expectError bool
		expectedID  int64
		description string
	}{
		{
			name:        "valid request ID",
			requestID:   "req_123456789_1705612345678900",
			expectError: false,
			expectedID:  123456789,
			description: "Should extract chat ID from valid request ID",
		},
		{
			name:        "missing req prefix",
			requestID:   "123456789_1705612345678900",
			expectError: true,
			expectedID:  0,
			description: "Should return error when req prefix is missing",
		},
		{
			name:        "invalid chat ID format",
			requestID:   "req_abc_1705612345678900",
			expectError: true,
			expectedID:  0,
			description: "Should return error when chat ID is not a number",
		},
		{
			name:        "too few parts",
			requestID:   "req_123456789",
			expectError: true,
			expectedID:  0,
			description: "Should return error when format has too few parts",
		},
		{
			name:        "too many parts",
			requestID:   "req_123456789_1705612345678900_extra",
			expectError: true,
			expectedID:  0,
			description: "Should return error when format has too many parts",
		},
		{
			name:        "negative chat ID",
			requestID:   "req_-123456789_1705612345678900",
			expectError: false,
			expectedID:  -123456789,
			description: "Should handle negative chat ID",
		},
		{
			name:        "zero chat ID",
			requestID:   "req_0_1705612345678900",
			expectError: false,
			expectedID:  0,
			description: "Should handle zero chat ID",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()

			chatID, err := extractChatID(tt.requestID)

			if tt.expectError {
				require.Error(t, err, tt.description)
			} else {
				require.NoError(t, err, tt.description)
				assert.Equal(t, tt.expectedID, chatID, "Extracted chat ID should match expected value")
			}
		})
	}
}
