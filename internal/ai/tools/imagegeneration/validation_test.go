package imagegeneration

import (
	"strings"
	"testing"
)

func TestValidateParameters_NilParams(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	err := tool.ValidateParameters(nil)

	if err == nil {
		t.Error("ValidateParameters(nil) should return an error")
	}

	if err != nil && !strings.Contains(err.Error(), "parameter validation failed") {
		t.Errorf("ValidateParameters(nil) error = %q, want to contain %q", err.Error(), "parameter validation failed")
	}
}

func TestValidateParameters_NonNilParams(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	// Test with empty map - should pass initial nil check
	// (may fail on subsequent validation, but that's tested elsewhere)
	params := map[string]interface{}{}

	err := tool.ValidateParameters(params)

	// Empty params should fail on missing prompt, but not on nil check
	if err == nil {
		t.Error("ValidateParameters with empty map should return error for missing prompt")
	}

	// Verify it's a parameter validation error
	if err != nil && !strings.Contains(err.Error(), "parameter validation failed") {
		t.Errorf("ValidateParameters error should contain 'parameter validation failed', got: %v", err)
	}
}

func TestValidateParameters_MissingPrompt(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	params := map[string]interface{}{
		"aspectRatio": "16:9",
	}

	err := tool.ValidateParameters(params)

	if err == nil {
		t.Error("ValidateParameters with missing prompt should return an error")
	}

	// Check that error contains parameter validation failed
	if err != nil && !strings.Contains(err.Error(), "parameter validation failed") {
		t.Errorf("ValidateParameters error should contain 'parameter validation failed', got: %v", err)
	}

	// Check that error wraps ErrInvalidPrompt
	if err != nil && !strings.Contains(err.Error(), "invalid prompt") {
		t.Errorf("ValidateParameters error should contain 'invalid prompt', got: %v", err)
	}
}

func TestValidateParameters_PromptWrongType(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	params := map[string]interface{}{
		"prompt": 12345, // Wrong type - integer instead of string
	}

	err := tool.ValidateParameters(params)

	if err == nil {
		t.Error("ValidateParameters with non-string prompt should return an error")
	}

	// Check that error contains parameter validation failed
	if err != nil && !strings.Contains(err.Error(), "parameter validation failed") {
		t.Errorf("ValidateParameters error should contain 'parameter validation failed', got: %v", err)
	}

	// Check that error wraps ErrInvalidPrompt
	if err != nil && !strings.Contains(err.Error(), "invalid prompt") {
		t.Errorf("ValidateParameters error should contain 'invalid prompt', got: %v", err)
	}

	// Verify it mentions string type requirement
	if err != nil && !strings.Contains(err.Error(), "must be a string") {
		t.Errorf("ValidateParameters error should mention 'must be a string', got: %v", err)
	}
}

func TestValidateParameters_EmptyPrompt(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	params := map[string]interface{}{
		"prompt": "",
	}

	err := tool.ValidateParameters(params)

	if err == nil {
		t.Error("ValidateParameters with empty prompt should return an error")
	}

	// Check that error contains 'invalid prompt' or validation failed message
	if err != nil && !strings.Contains(err.Error(), "validation failed") && !strings.Contains(err.Error(), "invalid prompt") {
		t.Errorf("ValidateParameters error should mention validation failure, got: %v", err)
	}
}

func TestValidateParameters_WhitespaceOnlyPrompt(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	testCases := []string{
		"     ",
		"\t\t\t",
		"\n\n\n",
		" \t \n \r ",
	}

	for _, prompt := range testCases {
		params := map[string]interface{}{
			"prompt": prompt,
		}

		err := tool.ValidateParameters(params)

		// Note: Whitespace-only prompts are accepted by the validator
		// because the min=1 tag checks raw string length, not trimmed content
		if err != nil {
			t.Errorf("ValidateParameters with whitespace-only prompt %q should be accepted by validator, got error: %v", prompt, err)
		}
	}
}

func TestValidateParameters_PromptExceedsMaxLength(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	// Create a prompt that exceeds 4000 characters (the actual max in implementation)
	longPrompt := strings.Repeat("a", 4001)

	params := map[string]interface{}{
		"prompt": longPrompt,
	}

	err := tool.ValidateParameters(params)

	if err == nil {
		t.Error("ValidateParameters with prompt exceeding 4000 characters should return an error")
	}

	// Check that error contains validation failed or max tag
	if err != nil && !strings.Contains(err.Error(), "validation failed") && !strings.Contains(err.Error(), "'max' tag") {
		t.Errorf("ValidateParameters error should mention validation failure, got: %v", err)
	}
}

func TestValidateParameters_ValidPrompt(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	params := map[string]interface{}{
		"prompt": "a beautiful sunset",
	}

	err := tool.ValidateParameters(params)

	if err != nil {
		t.Errorf("ValidateParameters with valid prompt returned error: %v", err)
	}
}

func TestValidateParameters_ValidPromptWithLeadingTrailingWhitespace(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	params := map[string]interface{}{
		"prompt": "  a beautiful sunset  ",
	}

	err := tool.ValidateParameters(params)

	if err != nil {
		t.Errorf("ValidateParameters with valid prompt (with whitespace) returned error: %v", err)
	}
}

func TestValidateParameters_PromptExactlyMaxLength(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	// Create a prompt that is exactly 4000 characters (the actual max in implementation)
	exactLengthPrompt := strings.Repeat("a", 4000)

	params := map[string]interface{}{
		"prompt": exactLengthPrompt,
	}

	err := tool.ValidateParameters(params)

	if err != nil {
		t.Errorf("ValidateParameters with prompt at exactly 4000 characters should succeed, got error: %v", err)
	}
}

func TestValidateParameters_WithValidPromptAndAspectRatio(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	params := map[string]interface{}{
		"prompt":      "a beautiful sunset",
		"aspectRatio": "16:9",
	}

	err := tool.ValidateParameters(params)

	if err != nil {
		t.Errorf("ValidateParameters with valid prompt and aspect ratio returned error: %v", err)
	}
}

// TestValidateParameters_MissingAspectRatio tests that aspectRatio is optional
func TestValidateParameters_MissingAspectRatio(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	params := map[string]interface{}{
		"prompt": "a beautiful sunset",
		// aspectRatio is intentionally omitted - should be valid
	}

	err := tool.ValidateParameters(params)

	if err != nil {
		t.Errorf("ValidateParameters with missing aspectRatio should succeed (optional parameter), got error: %v", err)
	}
}

// TestValidateParameters_AspectRatioWrongType tests that aspectRatio must be a string
func TestValidateParameters_AspectRatioWrongType(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	testCases := []struct {
		name  string
		value interface{}
	}{
		{"integer", 12345},
		{"float", 16.9},
		{"boolean", true},
		{"slice", []string{"16:9"}},
		{"map", map[string]string{"ratio": "16:9"}},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			params := map[string]interface{}{
				"prompt":      "a beautiful sunset",
				"aspectRatio": tc.value,
			}

			err := tool.ValidateParameters(params)

			if err == nil {
				t.Errorf("ValidateParameters with aspectRatio as %s should return error", tc.name)
			}

			// Verify error message mentions string requirement
			if err != nil && !strings.Contains(err.Error(), "must be a string") {
				t.Errorf("Error should mention 'must be a string', got: %v", err)
			}
		})
	}
}

// TestValidateParameters_InvalidAspectRatio tests that invalid aspect ratio values are rejected
func TestValidateParameters_InvalidAspectRatio(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	invalidRatios := []string{
		"9:21",    // Not in AllowedAspectRatios
		"2:1",     // Not in AllowedAspectRatios
		"16:10",   // Not in AllowedAspectRatios
		"invalid", // Completely invalid
		// Note: Empty string is allowed (omitempty) and defaults to "1:1"
		"1:1:1",   // Too many parts
		"16",      // Missing second part
		":9",      // Missing first part
	}

	for _, ratio := range invalidRatios {
		t.Run(ratio, func(t *testing.T) {
			params := map[string]interface{}{
				"prompt":      "a beautiful sunset",
				"aspectRatio": ratio,
			}

			err := tool.ValidateParameters(params)

			if err == nil {
				t.Errorf("ValidateParameters with invalid aspect ratio '%s' should return error", ratio)
			}

			// Check that error contains validation failed or oneof tag
			if err != nil && !strings.Contains(err.Error(), "validation failed") && !strings.Contains(err.Error(), "'oneof' tag") {
				t.Errorf("Error should mention validation failure, got: %v", err)
			}
		})
	}
}

// TestValidateParameters_AllValidAspectRatios tests that all enum values pass validation
func TestValidateParameters_AllValidAspectRatios(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	// Test each allowed aspect ratio
	for _, ratio := range AllowedAspectRatios {
		t.Run(ratio, func(t *testing.T) {
			params := map[string]interface{}{
				"prompt":      "a beautiful sunset",
				"aspectRatio": ratio,
			}

			err := tool.ValidateParameters(params)

			if err != nil {
				t.Errorf("ValidateParameters with valid aspect ratio '%s' returned error: %v", ratio, err)
			}
		})
	}
}

// TestValidateParameters_ValidNegativePrompt tests that a valid negative prompt is accepted
func TestValidateParameters_ValidNegativePrompt(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	params := map[string]interface{}{
		"prompt":         "a beautiful sunset",
		"negativePrompt": "blurry, low quality, distorted",
	}

	err := tool.ValidateParameters(params)

	if err != nil {
		t.Errorf("ValidateParameters with valid negative prompt returned error: %v", err)
	}
}

// TestValidateParameters_EmptyNegativePrompt tests that empty negative prompt is accepted
func TestValidateParameters_EmptyNegativePrompt(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	params := map[string]interface{}{
		"prompt":         "a beautiful sunset",
		"negativePrompt": "",
	}

	err := tool.ValidateParameters(params)

	if err != nil {
		t.Errorf("ValidateParameters with empty negative prompt returned error: %v", err)
	}
}

// TestValidateParameters_NegativePromptExceedsMaxLength tests that negative prompt exceeding max length fails
func TestValidateParameters_NegativePromptExceedsMaxLength(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	// Create a negative prompt that exceeds 4000 characters
	longNegativePrompt := strings.Repeat("a", 4001)

	params := map[string]interface{}{
		"prompt":         "a beautiful sunset",
		"negativePrompt": longNegativePrompt,
	}

	err := tool.ValidateParameters(params)

	if err == nil {
		t.Error("ValidateParameters with negative prompt exceeding 4000 characters should return an error")
	}

	// Check that error contains validation failed or max tag
	if err != nil && !strings.Contains(err.Error(), "validation failed") && !strings.Contains(err.Error(), "'max' tag") {
		t.Errorf("ValidateParameters error should mention validation failure, got: %v", err)
	}
}

// TestValidateParameters_NegativePromptExactlyMaxLength tests that negative prompt at exactly max length passes
func TestValidateParameters_NegativePromptExactlyMaxLength(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	// Create a negative prompt that is exactly 4000 characters
	exactLengthNegativePrompt := strings.Repeat("a", 4000)

	params := map[string]interface{}{
		"prompt":         "a beautiful sunset",
		"negativePrompt": exactLengthNegativePrompt,
	}

	err := tool.ValidateParameters(params)

	if err != nil {
		t.Errorf("ValidateParameters with negative prompt at exactly 4000 characters should succeed, got error: %v", err)
	}
}

// TestValidateParameters_NegativePromptWrongType tests that negative prompt must be a string
func TestValidateParameters_NegativePromptWrongType(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	testCases := []struct {
		name  string
		value interface{}
	}{
		{"integer", 12345},
		{"float", 1.5},
		{"boolean", true},
		{"slice", []string{"bad", "quality"}},
		{"map", map[string]string{"quality": "bad"}},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			params := map[string]interface{}{
				"prompt":         "a beautiful sunset",
				"negativePrompt": tc.value,
			}

			err := tool.ValidateParameters(params)

			if err == nil {
				t.Errorf("ValidateParameters with negativePrompt as %s should return error", tc.name)
			}

			// Verify error message mentions string requirement
			if err != nil && !strings.Contains(err.Error(), "must be a string") {
				t.Errorf("Error should mention 'must be a string', got: %v", err)
			}
		})
	}
}

// TestValidateParameters_AllParametersWithNegativePrompt tests all parameters together with negative prompt
func TestValidateParameters_AllParametersWithNegativePrompt(t *testing.T) {
	tool := NewImageGenerationTool("http://localhost:5000", "")
	defer tool.Close()

	params := map[string]interface{}{
		"prompt":         "a beautiful sunset over mountains",
		"aspectRatio":    "16:9",
		"negativePrompt": "blurry, low quality, distorted, watermark",
	}

	err := tool.ValidateParameters(params)

	if err != nil {
		t.Errorf("ValidateParameters with all valid parameters including negative prompt returned error: %v", err)
	}
}