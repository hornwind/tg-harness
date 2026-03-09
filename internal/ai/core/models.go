// Package core provides core AI backend infrastructure including registry
// management, model detection utilities, and backend lifecycle.
//
// Model Detection
//
// This package provides utilities for detecting AI model types and capabilities,
// including reasoning/thinking models that require special handling for
// reasoning_content fields in API responses.
package core

import "strings"

// IsThinkingModel detects reasoning models that require reasoning_content handling.
//
// This function identifies AI models that support advanced reasoning capabilities
// and return structured reasoning content in their responses. These models
// typically process information more slowly but provide deeper analytical insights.
//
// Supported model patterns:
//   - DeepSeek: "deepseek-reasoner" (e.g., deepseek-reasoner)
//   - OpenAI o1 series: "o1-" prefix (e.g., o1-preview, o1-mini)
//   - OpenAI o3 series: "o3-" prefix (e.g., o3-mini)
//
// Parameters:
//   - model: The model identifier string (e.g., "deepseek-reasoner", "o1-preview")
//
// Returns:
//   - true if the model is a reasoning model
//   - false for standard chat models or empty strings
//
// Examples:
//
//	IsThinkingModel("deepseek-reasoner") // true
//	IsThinkingModel("deepseek-chat")     // false
//	IsThinkingModel("o1-preview")        // true
//	IsThinkingModel("o3-mini")           // true
//	IsThinkingModel("gpt-4o")            // false
//	IsThinkingModel("")                  // false
func IsThinkingModel(model string) bool {
	return strings.Contains(model, "deepseek-reasoner") ||
		strings.HasPrefix(model, "o1-") ||
		strings.HasPrefix(model, "o3-")
}
