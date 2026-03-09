// Package tasktool provides a tool for creating and managing subtasks.
// This tool enables AI agents to spawn specialized subtasks for complex operations.
//
// # Architecture
//
// The tasktool integrates with the ToolExecutor to enable recursive tool calling
// patterns where an AI agent can delegate work to specialized subtasks.
//
// # Import Cycle Avoidance
//
// This package defines local interfaces (langchainToolCore, toolSchemaProvider)
// to avoid an import cycle with internal/ai/tools. The tools package imports
// tasktool for registration, so tasktool cannot import tools.
//
// # Usage
//
// The task tool is registered with the LangChainToolRegistry and can be invoked
// by AI agents through the standard tool calling interface.
package tasktool

import (
	"context"
	"encoding/json"
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/tmc/langchaingo/llms"
)

// langchainToolCore defines the core methods for a LangChain tool.
// This local definition avoids an import cycle with internal/ai/tools.
type langchainToolCore interface {
	Name() string
	Description() string
	Call(ctx context.Context, input string) (string, error)
}

// toolSchemaProvider defines the interface for getting filtered tool schemas.
// This local definition avoids an import cycle with internal/ai/tools.
// The ToolExecutor in internal/ai/tools implements this interface.
type toolSchemaProvider interface {
	GetFilteredToolSchemas(excludeTools ...string) []llms.Tool
	lightweight.ToolExecutor // Embed the executor interface for agent compatibility
}

// Compile-time interface verification ensures taskTool implements langchainToolCore.
var _ langchainToolCore = (*taskTool)(nil)

// Package-level configuration variables for the Task tool.
var (
	// DefaultTimeout is the maximum duration for subtask execution.
	// Can be overridden at package initialization.
	defaultTimeout = 20 * time.Minute

	// ExcludedTools is the list of tool names excluded from subtasks
	// to prevent infinite recursion and resource-intensive operations.
	excludedTools = []string{"Task", "aletheia_solve", "image_generation", "context_compaction"}

	// systemPrompt is the system instruction for subtask agents.
	systemPrompt = `You are a specialized autonomous AI sub-agent invoked by a main AI assistant.
Your goal is to execute the specific task described in your prompt using the tools available to you.
You DO NOT have access to the user or the main conversation history; you only know what is in the prompt.
- Focus strictly on completing the requested task.
- Use tools as necessary to gather data or perform actions.
- When finished, return a clear, comprehensive, and concise summary of your findings, actions, and any final data requested.
- Provide all necessary context in your response so the main assistant can use your output effectively.`

	// MaxIterations is the maximum number of tool-calling iterations for subtasks.
	maxIterations = 25
)

// taskTool implements a tool for creating and managing subtasks.
// It holds a reference to a toolSchemaProvider for executing tool calls within subtasks.
type taskTool struct {
	executor toolSchemaProvider
}

// NewTaskTool creates a new task tool instance with the given executor.
// The executor must implement both toolSchemaProvider and lightweight.ToolExecutor.
// The ToolExecutor from internal/ai/tools satisfies these requirements.
func NewTaskTool(executor toolSchemaProvider) *taskTool {
	return &taskTool{
		executor: executor,
	}
}

// Name returns the tool name for LangChain integration.
func (t *taskTool) Name() string {
	return "Task"
}

// Description returns the tool description for AI understanding.
func (t *taskTool) Description() string {
	return `Launch an autonomous sub-agent to handle complex, multi-step, or time-consuming tasks.
The sub-agent is entirely isolated and DOES NOT have access to our conversation history.
CRITICAL RULE: The 'prompt' you provide must be completely self-contained and highly detailed.
You MUST include:
1. All relevant context (file paths, exact strings, previous context, etc).
2. The exact objective and specific steps you want the sub-agent to take.
3. Precisely what information or format it should return to you.
The sub-agent has access to most tools (except Task, aletheia_solve, image_generation, context_compaction). Delegate heavy workloads or extensive tool-calling to it.`
}

// TaskInput defines the parameters for creating a subtask.
// Note: Tools and Timeout are configured via package-level variables.
type TaskInput struct {
	// Prompt describes what the subtask should accomplish.
	Prompt string `json:"prompt"`
}

// GetOpenAISchema returns the OpenAI function calling schema for this tool.
func (t *taskTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.Name(),
			Description: t.Description(),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"prompt": map[string]any{
						"type":        "string",
						"description": "The instruction for the subtask to execute",
					},
				},
				"required": []string{"prompt"},
			},
		},
	}
}

// ValidateParameters validates the input parameters for the task tool.
func (t *taskTool) ValidateParameters(params map[string]any) error {
	prompt, ok := params["prompt"].(string)
	if !ok || prompt == "" {
		return fmt.Errorf("prompt is required and must be a non-empty string")
	}
	return nil
}

// HasRequestScopedState returns false as this tool does not maintain request-scoped state.
func (t *taskTool) HasRequestScopedState() bool {
	return false
}

// Call executes the subagent with the given prompt.
// It launches a lightweight agent via agentpool with filtered tools
// and returns the response or error as plain text.
func (t *taskTool) Call(ctx context.Context, input string) (string, error) {
	log := logging.GetLogger().WithString("tool", "Task")

	// 1. Parse JSON input
	var params map[string]interface{}
	if err := json.Unmarshal([]byte(input), &params); err != nil {
		log.WithError(err).Warn("failed to parse input")
		return "", fmt.Errorf("invalid JSON input: %w", err)
	}

	// 2. Validate parameters
	if err := t.ValidateParameters(params); err != nil {
		log.WithError(err).Warn("invalid parameters")
		return "", err
	}

	prompt := params["prompt"].(string)

	// 3. Get LLM from backend registry
	backend, err := core.GetBackendRegistry().GetBackendByPurpose(models.ModelPurposeAgent)
	if err != nil {
		log.WithError(err).Error("failed to get backend")
		return "", fmt.Errorf("failed to get AI backend: %w", err)
	}
	llm := backend.GetLLM()

	// 4. Get filtered tools (exclude Task, aletheia, image_generation)
	filteredTools := t.executor.GetFilteredToolSchemas(excludedTools...)

	// 5. Create lightweight agent
	agent := lightweight.New(llm, t.executor,
		lightweight.WithMaxIterations(maxIterations),
		lightweight.WithLogger(log),
	)

	// 6. Build history with generic system prompt
	history := lightweight.BuildHistory(systemPrompt, prompt, nil)

	// 7. Build LLM options with filtered tools
	llmOpts := []llms.CallOption{
		llms.WithTools(filteredTools),
		llms.WithThinkingBudget(16384),
		llms.WithReturnThinking(true),
	}

	// 8. Get agent pool from manager
	pool := agentpool.GetManager().Pool()
	if pool == nil {
		log.Error("agent pool not initialized")
		return "", fmt.Errorf("agent pool not initialized")
	}

	// 9. Create task
	task := &agentpool.AgentTask{
		Agent:      agent,
		History:    &history,
		LLMOptions: llmOpts,
	}

	// 10. Submit to pool with configured timeout
	ctx, cancel := context.WithTimeout(ctx, defaultTimeout)
	defer cancel()

	result, err := pool.SubmitSync(ctx, task)
	if err != nil {
		log.WithError(err).Error("pool submission failed")
		return "", fmt.Errorf("subagent submission failed: %w", err)
	}

	// 11. Check for execution error
	if result.Error != nil {
		log.WithError(result.Error).Error("subagent execution failed")
		return "", fmt.Errorf("subagent execution failed: %w", result.Error)
	}

	// 12. Extract response content
	if len(result.Response.Choices) == 0 {
		log.Error("no response choices from subagent")
		return "", fmt.Errorf("no response from subagent")
	}

	response := result.Response.Choices[0].Content
	log.WithInt("response_length", len(response)).
		Info("subagent completed successfully")

	return response, nil
}
