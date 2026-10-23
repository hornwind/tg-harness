// Package thinkingtool provides stateless identity function tools for structured reasoning.
// These tools echo input for logging purposes without maintaining any state or side effects.
//
// # Tools
//
//   - thinking_plan: Records plans and strategic approaches
//   - thinking_criticize: Records criticisms and evaluations
//
// # Usage
//
// These tools are designed for AI agents to externalize their reasoning process
// for logging and observability. They implement simple identity functions that
// return their input unchanged, making them pure functions with no side effects.
package thinkingtool

import (
	"context"
	"encoding/json"
	"fmt"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

var log = logging.GetLogger()

// Shared result vocabulary for metrics.ToolCallsTotal. The universal error
// value comes from metrics; both thinking tools use the single success value
// because their Calls are identity functions with one success exit each.
const (
	resultProcessed metrics.ToolResult = "processed"
)

// planTool implements an identity function for planning steps.
// It returns the input plan unchanged for logging purposes.
type planTool struct{}

// NewPlanTool creates a new plan tool instance.
func NewPlanTool() *planTool {
	return &planTool{}
}

// Name returns the tool name for LangChain integration.
func (t *planTool) Name() string {
	return "thinking_plan"
}

// Description returns the tool description for AI understanding.
func (t *planTool) Description() string {
	return "Use this tool to plan your steps and articulate strategy. Use it when complex reasoning or some cache memory is needed."
}

// GetOpenAISchema returns the OpenAI function calling schema for this tool.
func (t *planTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.Name(),
			Description: t.Description(),
			Parameters: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"plan": map[string]interface{}{
						"type":        "string",
						"description": "A plan of next steps or strategic approach",
					},
				},
				"required": []string{"plan"},
			},
		},
	}
}

// ValidateParameters validates the input parameters for the plan tool.
func (t *planTool) ValidateParameters(params map[string]interface{}) error {
	if params == nil {
		return fmt.Errorf("parameters cannot be nil")
	}

	planValue, exists := params["plan"]
	if !exists {
		return fmt.Errorf("missing required parameter: plan")
	}

	plan, ok := planValue.(string)
	if !ok {
		return fmt.Errorf("plan parameter must be a string")
	}

	if plan == "" {
		return fmt.Errorf("plan parameter cannot be empty")
	}

	return nil
}

// Call implements the LangChainTool interface.
// This is an identity tool - just return the input.
// Still parse JSON for consistency with other tools.
func (t *planTool) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	// Parse JSON for consistency
	var params map[string]interface{}
	if err := json.Unmarshal([]byte(input), &params); err != nil {
		return "", err
	}

	log.WithString("Plan text", input)
	// Identity tool - return the input unchanged
	callResult = resultProcessed
	return input, nil
}

// HasRequestScopedState indicates whether this tool maintains request-scoped state.
// Returns false since this tool has no state to clean up.
func (t *planTool) HasRequestScopedState() bool {
	return false
}

// criticizeTool implements an identity function for criticizing decisions.
// It returns the input criticism unchanged for logging purposes.
type criticizeTool struct{}

// NewCriticizeTool creates a new criticize tool instance.
func NewCriticizeTool() *criticizeTool {
	return &criticizeTool{}
}

// Name returns the tool name for LangChain integration.
func (t *criticizeTool) Name() string {
	return "thinking_criticize"
}

// Description returns the tool description for AI understanding.
func (t *criticizeTool) Description() string {
	return "Use this tool to criticize your steps and evaluate previous decisions. Use it when complex reasoning or some cache memory is needed."
}

// GetOpenAISchema returns the OpenAI function calling schema for this tool.
func (t *criticizeTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.Name(),
			Description: t.Description(),
			Parameters: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"criticism": map[string]interface{}{
						"type":        "string",
						"description": "Constructive criticism or evaluation of previous steps",
					},
				},
				"required": []string{"criticism"},
			},
		},
	}
}

// ValidateParameters validates the input parameters for the criticize tool.
func (t *criticizeTool) ValidateParameters(params map[string]interface{}) error {
	if params == nil {
		return fmt.Errorf("parameters cannot be nil")
	}

	criticismValue, exists := params["criticism"]
	if !exists {
		return fmt.Errorf("missing required parameter: criticism")
	}

	criticism, ok := criticismValue.(string)
	if !ok {
		return fmt.Errorf("criticism parameter must be a string")
	}

	if criticism == "" {
		return fmt.Errorf("criticism parameter cannot be empty")
	}

	return nil
}

// Call implements the LangChainTool interface.
// This is an identity tool - just return the input.
// Still parse JSON for consistency with other tools.
func (t *criticizeTool) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	// Parse JSON for consistency
	var params map[string]interface{}
	if err := json.Unmarshal([]byte(input), &params); err != nil {
		return "", err
	}

	log.WithString("Criticise text", input)
	// Identity tool - return the input unchanged
	callResult = resultProcessed
	return input, nil
}

// HasRequestScopedState indicates whether this tool maintains request-scoped state.
// Returns false since this tool has no state to clean up.
func (t *criticizeTool) HasRequestScopedState() bool {
	return false
}
