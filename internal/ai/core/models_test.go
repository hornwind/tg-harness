package core

import (
	"testing"
)

// TestIsThinkingModel verifies the IsThinkingModel function correctly identifies
// reasoning models based on their model identifier strings.
func TestIsThinkingModel(t *testing.T) {
	tests := []struct {
		name     string
		model    string
		expected bool
	}{
		// DeepSeek reasoning models
		{
			name:     "DeepSeek Reasoner - exact match",
			model:    "deepseek-reasoner",
			expected: true,
		},
		{
			name:     "DeepSeek Reasoner - with suffix",
			model:    "deepseek-reasoner-beta",
			expected: true, // Contains "deepseek-reasoner"
		},
		{
			name:     "DeepSeek Chat - should not match",
			model:    "deepseek-chat",
			expected: false,
		},

		// OpenAI o1 series (requires hyphen)
		{
			name:     "OpenAI o1-preview",
			model:    "o1-preview",
			expected: true,
		},
		{
			name:     "OpenAI o1-mini",
			model:    "o1-mini",
			expected: true,
		},
		{
			name:     "OpenAI o1 without hyphen - should not match",
			model:    "o1",
			expected: false,
		},
		{
			name:     "OpenAI o1 with trailing chars",
			model:    "o1-preview-2024-01-01",
			expected: true,
		},

		// OpenAI o3 series (requires hyphen)
		{
			name:     "OpenAI o3-mini",
			model:    "o3-mini",
			expected: true,
		},
		{
			name:     "OpenAI o3-preview",
			model:    "o3-preview",
			expected: true,
		},
		{
			name:     "OpenAI o3 without hyphen - should not match",
			model:    "o3",
			expected: false,
		},

		// Standard GPT models
		{
			name:     "GPT-4o",
			model:    "gpt-4o",
			expected: false,
		},
		{
			name:     "GPT-4",
			model:    "gpt-4",
			expected: false,
		},
		{
			name:     "GPT-3.5-turbo",
			model:    "gpt-3.5-turbo",
			expected: false,
		},

		// Edge cases
		{
			name:     "Empty string",
			model:    "",
			expected: false,
		},
		{
			name:     "Case sensitive - DeepSeek-Reasoner",
			model:    "DeepSeek-Reasoner",
			expected: false, // Case-sensitive matching
		},
		{
			name:     "Partial match - o1",
			model:    "o1",
			expected: false, // Requires hyphen
		},
		{
			name:     "Partial match - o3",
			model:    "o3",
			expected: false, // Requires hyphen
		},
		{
			name:     "Contains o1 but not prefix",
			model:    "model-o1-test",
			expected: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := IsThinkingModel(tt.model)
			if result != tt.expected {
				t.Errorf("IsThinkingModel(%q) = %v, expected %v",
					tt.model, result, tt.expected)
			}
		})
	}
}
