package imagegeneration

import (
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// newValidationTool builds a tool for the given model with no test files.
func newValidationTool(t *testing.T, model string) *ImageGenerationTool {
	t.Helper()
	tool := NewImageGenerationTool(testProviderConfigForModel(model), t.TempDir())
	t.Cleanup(tool.Close)
	return tool
}

func TestValidateParameters_MissingPrompt(t *testing.T) {
	tool := newValidationTool(t, "qwen-image-3.0")

	tests := []struct {
		name   string
		params map[string]interface{}
	}{
		{name: "nil map", params: nil},
		{name: "empty map", params: map[string]interface{}{}},
		{name: "other fields only", params: map[string]interface{}{"aspect_ratio": "16:9"}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := tool.ValidateParameters(tt.params)
			require.Error(t, err)
			assert.ErrorIs(t, err, ErrInvalidPrompt)
			assert.Contains(t, err.Error(), "prompt")
		})
	}
}

func TestValidateParameters_PromptWrongType(t *testing.T) {
	tool := newValidationTool(t, "qwen-image-3.0")

	for _, value := range []any{12345, true, []any{"a"}, map[string]any{"text": "a"}} {
		t.Run(fmt.Sprintf("%T", value), func(t *testing.T) {
			err := tool.ValidateParameters(map[string]interface{}{"prompt": value})
			require.Error(t, err)
			assert.ErrorIs(t, err, ErrInvalidPrompt)
			assert.Contains(t, err.Error(), "must be a string")
		})
	}
}

func TestValidateParameters_EmptyPrompt(t *testing.T) {
	tool := newValidationTool(t, "qwen-image-3.0")

	err := tool.ValidateParameters(map[string]interface{}{"prompt": ""})
	require.Error(t, err)
	assert.ErrorIs(t, err, ErrInvalidPrompt)
	assert.Contains(t, err.Error(), "must not be empty")
}

func TestValidateParameters_WhitespaceOnlyPromptAccepted(t *testing.T) {
	tool := newValidationTool(t, "qwen-image-3.0")

	err := tool.ValidateParameters(map[string]interface{}{"prompt": "   "})
	assert.NoError(t, err)
}

func TestValidateParameters_CombinedLengthBoundary(t *testing.T) {
	tool := newValidationTool(t, "qwen-image-3.0")

	tests := []struct {
		name    string
		prompt  string
		neg     string
		wantErr bool
	}{
		{
			name:   "prompt at limit",
			prompt: strings.Repeat("a", MaxCombinedPromptLength),
		},
		{
			name:    "prompt above limit",
			prompt:  strings.Repeat("a", MaxCombinedPromptLength+1),
			wantErr: true,
		},
		{
			name:   "combined at limit",
			prompt: strings.Repeat("a", 16000),
			neg:    strings.Repeat("b", 384),
		},
		{
			name:    "combined above limit",
			prompt:  strings.Repeat("a", 16000),
			neg:     strings.Repeat("b", 385),
			wantErr: true,
		},
		{
			name:   "multibyte code points counted, not bytes",
			prompt: strings.Repeat("界", MaxCombinedPromptLength),
		},
		{
			name:    "multibyte code points above limit",
			prompt:  strings.Repeat("界", MaxCombinedPromptLength+1),
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			params := map[string]interface{}{"prompt": tt.prompt}
			if tt.neg != "" {
				params["negative_prompt"] = tt.neg
			}
			err := tool.ValidateParameters(params)
			if tt.wantErr {
				require.Error(t, err)
				assert.Contains(t, err.Error(), fmt.Sprintf("%d-character limit", MaxCombinedPromptLength))
				return
			}
			assert.NoError(t, err)
		})
	}
}

func TestValidateParameters_NegativePrompt(t *testing.T) {
	supported := newValidationTool(t, "qwen-image-3.0")

	t.Run("accepted for supporting model", func(t *testing.T) {
		err := supported.ValidateParameters(map[string]interface{}{
			"prompt":          "a lighthouse",
			"negative_prompt": "blurry, watermark",
		})
		assert.NoError(t, err)
	})

	t.Run("wrong type rejected for supporting model", func(t *testing.T) {
		err := supported.ValidateParameters(map[string]interface{}{
			"prompt":          "a lighthouse",
			"negative_prompt": 42,
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "negative_prompt")
		assert.Contains(t, err.Error(), "must be a string")
	})

	for _, model := range []string{"qwen-image-2.1-pro", "qwen-image-2.1-turbo"} {
		t.Run(fmt.Sprintf("rejected for %s", model), func(t *testing.T) {
			tool := newValidationTool(t, model)

			err := tool.ValidateParameters(map[string]interface{}{
				"prompt":          "a lighthouse",
				"negative_prompt": "blurry",
			})
			require.Error(t, err)
			assert.Contains(t, err.Error(), "negative_prompt")
			assert.Contains(t, err.Error(), model)
			assert.Contains(t, err.Error(), "does not support")
		})
	}
}

func TestValidateParameters_AspectRatio(t *testing.T) {
	tool := newValidationTool(t, "qwen-image-3.0")

	t.Run("absent defaults to auto", func(t *testing.T) {
		parsed, err := tool.parseParameters(map[string]interface{}{"prompt": "x"})
		require.NoError(t, err)
		assert.Equal(t, DefaultAspectRatio, parsed.AspectRatio)
	})

	t.Run("empty treated as auto", func(t *testing.T) {
		parsed, err := tool.parseParameters(map[string]interface{}{"prompt": "x", "aspect_ratio": ""})
		require.NoError(t, err)
		assert.Equal(t, DefaultAspectRatio, parsed.AspectRatio)
	})

	t.Run("all allowed ratios accepted", func(t *testing.T) {
		for _, ratio := range AllowedAspectRatios {
			err := tool.ValidateParameters(map[string]interface{}{"prompt": "x", "aspect_ratio": ratio})
			assert.NoError(t, err, "ratio %q should be accepted", ratio)
		}
	})

	t.Run("invalid ratio rejected", func(t *testing.T) {
		err := tool.ValidateParameters(map[string]interface{}{"prompt": "x", "aspect_ratio": "2:1"})
		require.Error(t, err)
		assert.ErrorIs(t, err, ErrInvalidAspectRatio)
		assert.Contains(t, err.Error(), "2:1")
		assert.Contains(t, err.Error(), "auto")
	})

	t.Run("wrong type rejected", func(t *testing.T) {
		err := tool.ValidateParameters(map[string]interface{}{"prompt": "x", "aspect_ratio": 16})
		require.Error(t, err)
		assert.ErrorIs(t, err, ErrInvalidAspectRatio)
		assert.Contains(t, err.Error(), "must be a string")
	})
}

func TestValidateParameters_ImageCount(t *testing.T) {
	tool := newValidationTool(t, "qwen-image-3.0")

	t.Run("absent defaults to 1", func(t *testing.T) {
		parsed, err := tool.parseParameters(map[string]interface{}{"prompt": "x"})
		require.NoError(t, err)
		assert.Equal(t, DefaultImageCount, parsed.Count)
	})

	t.Run("valid counts accepted", func(t *testing.T) {
		tests := []struct {
			value any
			want  int
		}{
			{value: 1, want: 1},
			{value: int64(2), want: 2},
			{value: float64(3), want: 3},
			{value: float64(4), want: 4},
		}
		for _, tt := range tests {
			parsed, err := tool.parseParameters(map[string]interface{}{"prompt": "x", "n": tt.value})
			require.NoError(t, err, "value %v", tt.value)
			assert.Equal(t, tt.want, parsed.Count)
		}
	})

	t.Run("invalid counts rejected", func(t *testing.T) {
		values := []any{0, 5, -1, int64(0), float64(1.5), float64(4.0001), "2", true, nil}
		for _, value := range values {
			err := tool.ValidateParameters(map[string]interface{}{"prompt": "x", "n": value})
			require.Error(t, err, "value %v should be rejected", value)
			assert.Contains(t, err.Error(), "n must be")
		}
	})
}

func TestValidateParameters_UnknownFieldsIgnored(t *testing.T) {
	tool := newValidationTool(t, "qwen-image-3.0")

	err := tool.ValidateParameters(map[string]interface{}{
		"prompt":    "a lighthouse",
		"seed":      42,
		"watermark": true,
		"extra":     map[string]any{"a": 1},
	})
	assert.NoError(t, err)
}

func TestCall_RejectsMalformedJSON(t *testing.T) {
	tool := newValidationTool(t, "qwen-image-3.0")

	for _, input := range []string{`not-json`, `{"prompt":`, `[1,2]`, `"hello"`} {
		t.Run(input, func(t *testing.T) {
			_, err := tool.Call(context.Background(), input)
			require.Error(t, err)
			assert.Contains(t, err.Error(), "JSON")
			assert.Contains(t, err.Error(), "prompt")
		})
	}
}

func TestCall_NullArgumentsRejected(t *testing.T) {
	tool := newValidationTool(t, "qwen-image-3.0")

	_, err := tool.Call(context.Background(), "null")
	require.Error(t, err)
	assert.ErrorIs(t, err, ErrInvalidPrompt)
}

func TestCall_RejectsMissingRequestContext(t *testing.T) {
	tool := newValidationTool(t, "qwen-image-3.0")
	mock := &mockImageGenClient{}
	tool.client = mock
	tool.queues = newTestQueueSource(8)

	args, err := json.Marshal(map[string]interface{}{"prompt": "a lighthouse"})
	require.NoError(t, err)

	_, err = tool.Call(context.Background(), string(args))
	require.Error(t, err)
	assert.Contains(t, err.Error(), "request context")
	assert.Contains(t, err.Error(), "normal chat turn")
	assert.Equal(t, 0, mock.callCount())
	assert.Equal(t, 0, tool.gateEntryCount())
}

func TestCall_RejectsMalformedRequestContext(t *testing.T) {
	tool := newValidationTool(t, "qwen-image-3.0")
	mock := &mockImageGenClient{}
	tool.client = mock
	tool.queues = newTestQueueSource(8)

	args, err := json.Marshal(map[string]interface{}{"prompt": "a lighthouse"})
	require.NoError(t, err)

	for _, requestID := range []string{"not-a-request-id", "req_abc_123", "req_123"} {
		ctx := requeststateWithRequestID(requestID)
		_, err := tool.Call(ctx, string(args))
		require.Error(t, err, "request ID %q should be rejected", requestID)
		assert.Contains(t, err.Error(), "chat identifier")
		assert.Equal(t, 0, mock.callCount())
	}
	assert.Equal(t, 0, tool.gateEntryCount())
}

func TestParseImageCount_ErrorMessageIsActionable(t *testing.T) {
	_, err := parseImageCount("2")
	require.Error(t, err)
	assert.Contains(t, err.Error(), "omit n")
}
