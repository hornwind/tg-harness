package tools

// toolFilterConfig holds filter configuration for tool schema retrieval.
// This is an internal configuration struct used by functional options.
type toolFilterConfig struct {
	// includeOnly restricts results to only these tool names.
	// If set, only tools in this map will be returned.
	includeOnly map[string]bool

	// exclude contains tool names to exclude from results.
	// Applied after includeOnly filter.
	exclude map[string]bool
}

// ToolFilterOption is a functional option for tool filtering.
// Options are applied to configure which tools are returned by GetToolSchemas.
type ToolFilterOption func(*toolFilterConfig)

// WithTools restricts results to only the specified tool names.
// If no tool names are provided, returns an empty list (valid edge case).
// Non-existent tool names are logged as warnings and ignored.
//
// Example:
//
//	// Get only thinking tools for summarization
//	tools := executor.GetToolSchemas(
//	    tools.WithTools("sequential_thinking", "plan", "criticize"),
//	)
func WithTools(toolNames ...string) ToolFilterOption {
	return func(cfg *toolFilterConfig) {
		if cfg.includeOnly == nil {
			cfg.includeOnly = make(map[string]bool)
		}
		for _, name := range toolNames {
			cfg.includeOnly[name] = true
		}
	}
}

// WithoutTools excludes the specified tool names from results.
// Applied after WithTools filter (if both are used).
// Non-existent tool names are logged as warnings and ignored.
//
// Example:
//
//	// Get all tools except image generation
//	tools := executor.GetToolSchemas(
//	    tools.WithoutTools("image_generation"),
//	)
func WithoutTools(toolNames ...string) ToolFilterOption {
	return func(cfg *toolFilterConfig) {
		if cfg.exclude == nil {
			cfg.exclude = make(map[string]bool)
		}
		for _, name := range toolNames {
			cfg.exclude[name] = true
		}
	}
}
