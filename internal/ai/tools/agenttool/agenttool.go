// Package agenttool provides a tool for spawning specialized AI subagents.
// This tool enables AI agents to delegate work to specialized subagents with configurable behaviors.
//
// # Architecture
//
// The agenttool integrates with the ToolExecutor to enable recursive tool calling
// patterns where an AI agent can delegate work to specialized subagents.
//
// # Import Cycle Avoidance
//
// This package defines local interfaces (langchainToolCore, toolSchemaProvider)
// to avoid an import cycle with internal/ai/tools. The tools package imports
// agenttool for registration, so agenttool cannot import tools.
//
// # Usage
//
// The Agent tool is registered with the LangChainToolRegistry and can be invoked
// by AI agents through the standard tool calling interface.
package agenttool

import (
	"cmp"
	"context"
	"encoding/json"
	"fmt"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/ctxwiring"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/skills"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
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
	GetRepository() models.Repository
	lightweight.ToolExecutor // Embed the executor interface for agent compatibility
}

// Compile-time interface verification ensures agentTool implements langchainToolCore.
var _ langchainToolCore = (*agentTool)(nil)

// Package-level configuration variables for the Agent tool.
var (
	// DefaultTimeout is the maximum duration for subagent execution.
	// Can be overridden at package initialization.
	defaultTimeout = 20 * time.Minute

	// ExcludedTools is the list of tool names excluded from subagents
	// to prevent infinite recursion and resource-intensive operations.
	excludedTools = []string{"Agent", "aletheia_solve", "image_generation", "context_compaction"}

	// defaultSystemPrompt is the system instruction for subtask agents.
	// Used when no subagent_type is specified or agent is not found.
	defaultSystemPrompt = `You are a specialized autonomous AI sub-agent invoked by a main AI assistant.
Your goal is to execute the specific task described in your prompt using the tools available to you.
You DO NOT have access to the user or the main conversation history; you only know what is in the prompt.
- Focus strictly on completing the requested task.
- Use tools as necessary to gather data or perform actions.
- When finished, return a clear, comprehensive, and concise summary of your findings, actions, and any final data requested.
- Provide all necessary context in your response so the main assistant can use your output effectively.`

	// MaxIterations is the maximum number of tool-calling iterations for subtasks.
	maxIterations = 25
)

// agentTool implements a tool for creating and managing subagents.
// It holds a reference to a toolSchemaProvider for executing tool calls within subagents.
type agentTool struct {
	executor toolSchemaProvider
}

// NewAgentTool creates a new agent tool instance with the given executor.
// The executor must implement both toolSchemaProvider and lightweight.ToolExecutor.
// The ToolExecutor from internal/ai/tools satisfies these requirements.
func NewAgentTool(executor toolSchemaProvider) *agentTool {
	return &agentTool{
		executor: executor,
	}
}

// Name returns the tool name for LangChain integration.
func (t *agentTool) Name() string {
	return "Agent"
}

// Description returns the tool description for AI understanding.
func (t *agentTool) Description() string {
	return `Launch an autonomous sub-agent to handle complex, multi-step, or time-consuming tasks.
By default, the sub-agent is entirely isolated and DOES NOT have access to our conversation history.
If 'fork_context' is set to true, the sub-agent WILL receive the full conversation history (compacted context, pinned memory, and message history).
CRITICAL RULE: The 'prompt' you provide must be completely self-contained and highly detailed when fork_context is false or not set.
When fork_context is true, you can reference prior conversation context, but still provide clear instructions.
You MUST include:
1. All relevant context (file paths, exact strings, previous context, etc) - especially when fork_context is false.
2. The exact objective and specific steps you want the sub-agent to take.
3. Precisely what information or format it should return to you.
Optionally specify 'subagent_type' to use a specialized agent (e.g., 'agent-critic', 'go-expert-developer').
The sub-agent has access to most tools (except Agent, aletheia_solve, image_generation, context_compaction). Delegate heavy workloads or extensive tool-calling to it.`
}

// AgentInput defines the parameters for creating a subagent.
// Note: Tools and Timeout are configured via package-level variables.
type AgentInput struct {
	// Prompt describes what the subagent should accomplish.
	Prompt string `json:"prompt"`

	// SubagentType specifies which agent definition to use (optional).
	// If empty, uses default hardcoded prompt.
	// If specified but not found, falls back to default with warning.
	SubagentType string `json:"subagent_type"`

	// ForkContext enables the subagent to receive full conversation history.
	// When true, the subagent gets compacted context, pinned memory, and
	// message history from the current chat. When false (default), the
	// subagent is isolated with no conversation context.
	ForkContext bool `json:"fork_context"`
}

// GetOpenAISchema returns the OpenAI function calling schema for this tool.
func (t *agentTool) GetOpenAISchema() llms.Tool {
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
						"description": "The instruction for the subagent to execute",
					},
					"subagent_type": map[string]any{
						"type":        "string",
						"description": "Optional: Type of specialized agent to use (e.g., 'agent-critic', 'go-expert-developer'). If not specified, uses default behavior.",
					},
					"fork_context": map[string]any{
						"type":        "boolean",
						"description": "When true, the sub-agent inherits full conversation history (compacted context, pinned memory, message history). Default: false.",
					},
				},
				"required": []string{"prompt"},
			},
		},
	}
}

// ValidateParameters validates the input parameters for the agent tool.
func (t *agentTool) ValidateParameters(params map[string]any) error {
	prompt, ok := params["prompt"].(string)
	if !ok || prompt == "" {
		return fmt.Errorf("prompt is required and must be a non-empty string")
	}
	return nil
}

// HasRequestScopedState returns false as this tool does not maintain request-scoped state.
func (t *agentTool) HasRequestScopedState() bool {
	return false
}

// Call executes the subagent with the given prompt.
// It launches a lightweight agent via agentpool with filtered tools
// and returns the response or error as plain text.
func (t *agentTool) Call(ctx context.Context, input string) (string, error) {
	log := logging.GetLogger().WithString("tool", "Agent")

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
	subagentType, _ := params["subagent_type"].(string) // Optional, empty string if not provided
	forkContext, _ := params["fork_context"].(bool)      // Optional, false if not provided

	// 3. Determine system prompt and skills to load
	var systemPromptToUse string
	var skillsToLoad []string
	var agentContent string

	if subagentType != "" {
		// Try to load specified agent
		agent, err := agents.GetLoader().GetAgent(subagentType)
		if err != nil {
			// Log warning, fall back to default
			log.WithString("subagent_type", subagentType).
				WithError(err).
				Warn("agent not found, using default prompt")
			systemPromptToUse = defaultSystemPrompt
		} else {
			systemPromptToUse = agent.Content
			agentContent = agent.Content
			skillsToLoad = agent.Skills
			log.WithString("subagent_type", subagentType).
				WithInt("skillsCount", len(skillsToLoad)).
				Debug("loaded agent definition")
		}
	} else {
		// No subagent_type specified, use default
		systemPromptToUse = defaultSystemPrompt
	}

	// 4. Get LLM from backend registry
	backend, err := core.GetBackendRegistry().GetBackendByPurpose(models.ModelPurposeAgent)
	if err != nil {
		log.WithError(err).Error("failed to get backend")
		return "", fmt.Errorf("failed to get AI backend: %w", err)
	}
	llm := backend.GetLLM()

	// 5. Get filtered tools (exclude Agent, aletheia, image_generation)
	filteredTools := t.executor.GetFilteredToolSchemas(excludedTools...)

	// 6. Create lightweight agent
	agentLogger := log.WithString("component", "lightweight-agent")
	agent := lightweight.New(llm, t.executor,
		lightweight.WithMaxIterations(maxIterations),
		lightweight.WithLogger(agentLogger),
	)

	// 7. Build history - use forked context or standard agent history.
	// One Manager per Call, merkle change detection off: the fork Build is
	// read-only and always ready.
	var history []llms.MessageContent
	repo := t.executor.GetRepository()
	ctxManager := ctxwiring.NewManager(repo, false)
	if forkContext {
		history = t.buildForkContext(ctx, ctxManager, agentContent, skillsToLoad, prompt)
		log.WithString("subagent_type", subagentType).
			WithBool("fork_context", forkContext).
			Info("using forked context for subagent")
	} else {
		history = buildIsolatedContext(ctxManager, systemPromptToUse, skillsToLoad, prompt)
	}

	// 8. Build LLM options with filtered tools
	llmOpts := []llms.CallOption{
		llms.WithTools(filteredTools),
		llms.WithThinkingBudget(16384),
		llms.WithReturnThinking(true),
	}

	// 9. Get agent pool from manager
	pool := agentpool.GetManager().Pool()
	if pool == nil {
		log.Error("agent pool not initialized")
		return "", fmt.Errorf("agent pool not initialized")
	}

	// 10. Create task
	task := &agentpool.AgentTask{
		Agent:      agent,
		History:    &history,
		LLMOptions: llmOpts,
	}

	// 11. Submit to pool with configured timeout
	ctx, cancel := context.WithTimeout(ctx, defaultTimeout)
	defer cancel()

	result, err := pool.SubmitSync(ctx, task)
	// Observe subagent wall-clock on every return path from here: both the
	// err early return below and the success tail fire this defer, so a
	// future added early return cannot accidentally skip the observation.
	agentNameLabel := cmp.Or(subagentType, "general_purpose")
	backendName := backend.GetName()
	if backendName == "" {
		backendName = "unknown"
		logging.GetLogger().
			WithString("component", "metrics").
			WithString("metric", "subagent_duration_seconds").
			Warn("backend name is empty; using \"unknown\" for the metric label")
	}
	defer observeSubagentDuration(result, backendName, agentNameLabel)
	if err != nil {
		log.WithError(err).Error("pool submission failed")
		return "", fmt.Errorf("subagent submission failed: %w", err)
	}

	// 12. Check for execution error
	if result.Error != nil {
		log.WithError(result.Error).Error("subagent execution failed")
		return "", fmt.Errorf("subagent execution failed: %w", result.Error)
	}

	// 13. Extract response content
	if len(result.Response.Choices) == 0 {
		log.Error("no response choices from subagent")
		return "", fmt.Errorf("no response from subagent")
	}

	response := result.Response.Choices[0].Content
	log.WithInt("response_length", len(response)).
		WithString("subagent_type", subagentType).
		Info("subagent completed successfully")

	return response, nil
}

// observeSubagentDuration records the subagent run wall-clock on the
// subagent_duration_seconds histogram. It is safe to call with a nil result
// or zero duration (both skip the observation). A panic inside the
// observation is recovered and logged so a metrics fault never breaks the
// tool result; the recover lives in this function, so it cannot mask panics
// from the caller.
//
// cron="false" is structural: the tool path is not the cron controller path.
// job_name="none" is the sentinel for a path that has no job name.
func observeSubagentDuration(result *agentpool.AgentResult, backendName, agentNameLabel string) {
	defer func() {
		if r := recover(); r != nil {
			logging.GetLogger().
				WithString("component", "metrics").
				WithString("metric", "subagent_duration_seconds").
				WithError(fmt.Errorf("%v", r)).
				Warn("observation panicked; swallowed")
		}
	}()
	// Skip nil result (submission error) and zero duration (would skew the
	// histogram toward zero).
	if result == nil || result.Duration <= 0 {
		return
	}
	metrics.SubagentDurationSeconds.
		WithLabelValues(backendName, agentNameLabel, "false", "none").
		Observe(result.Duration.Seconds())
}

// buildForkContext builds a subagent context whose prefix is byte-identical
// to the main conversation context for this chat (provider prompt-cache
// reuse). The prefix comes entirely from ctxbuild.Build on a Manager with
// merkle change detection disabled (read-only, always ready). Everything
// subagent-specific is appended after the prefix and never inserted into it.
//
// Fallback: when the repository is unavailable, when no chat ID is present
// in the request state, or when Build fails, returns the isolated-mode
// construction. Call does not fail because of context-building problems; a
// subagent run on minimal context is always preferable to a failed tool call.
func (t *agentTool) buildForkContext(ctx context.Context, mgr ctxbuild.Manager, agentContent string, skillsToLoad []string, prompt string) []llms.MessageContent {
	log := logging.GetLogger().WithString("component", "agenttool-fork")

	// Every fork fallback reuses the isolated construction: a subagent run on
	// minimal context is always preferable to a failed tool call, and the
	// isolated constructor carries the same folded-skill + reminder layout the
	// main isolated path uses.
	if t.executor.GetRepository() == nil {
		log.Warn("repository not available; subagent runs on isolated minimal context")
		log.Info("subagent run starting on fallback context (isolated minimal)")
		return buildIsolatedContext(mgr, fallbackSystemPrompt(agentContent), skillsToLoad, prompt)
	}

	chatID, ok := requeststate.GetChatIDFromContext(ctx)
	if !ok {
		log.Warn("no chat ID in request state; subagent runs on isolated minimal context")
		log.Info("subagent run starting on fallback context (isolated minimal)")
		return buildIsolatedContext(mgr, fallbackSystemPrompt(agentContent), skillsToLoad, prompt)
	}

	result, err := mgr.Build(ctx, chatID)
	if err != nil || result.Status != ctxbuild.BuildStatusReady {
		log.WithError(err).
			WithInt64("chatID", chatID).
			Warn("failed to build forked context from chat history (bucket missing or unreadable); subagent proceeds on isolated minimal context without conversation history")
		log.Info("subagent run starting on fallback context (isolated minimal)")
		return buildIsolatedContext(mgr, fallbackSystemPrompt(agentContent), skillsToLoad, prompt)
	}

	return appendSubagentSuffix(result.Messages, agentContent, skillsToLoad, prompt)
}

// appendSubagentSuffix appends the subagent-specific messages after the
// shared prefix, in exact order: agent system message (only when an agent
// was resolved), one loaded-skill system message per frontmatter skill
// (skipped with a warning on load failure), and the task prompt as the final
// human message, verbatim.
func appendSubagentSuffix(prefix []llms.MessageContent, agentContent string, skillsToLoad []string, prompt string) []llms.MessageContent {
	log := logging.GetLogger().WithString("component", "agenttool-fork")

	if agentContent != "" {
		prefix = append(prefix, llms.MessageContent{
			Role:  llms.ChatMessageTypeSystem,
			Parts: []llms.ContentPart{llms.TextContent{Text: agentContent}},
		})
	}

	for _, skillName := range skillsToLoad {
		skill, err := skills.GetLoader().GetSkill(skillName)
		if err != nil {
			log.WithString("skill", skillName).
				WithError(err).
				Warn("skill not found for agent, skipping")
			continue
		}
		prefix = append(prefix, llms.MessageContent{
			Role: llms.ChatMessageTypeSystem,
			Parts: []llms.ContentPart{llms.TextContent{
				Text: fmt.Sprintf("<loaded_skill name=\"%s\">\n%s\n</loaded_skill>", skillName, skill.Content),
			}},
		})
	}

	return append(prefix, llms.MessageContent{
		Role:  llms.ChatMessageTypeHuman,
		Parts: []llms.ContentPart{llms.TextContent{Text: prompt}},
	})
}

// buildIsolatedContext builds a standalone subagent context with no repository
// access beyond Manager construction. The system prompt carries the agent (or
// default) prompt with each successfully loaded frontmatter skill body folded
// in, wrapped in the loaded-skill envelope. The skills reminder (skills
// location and available-skills listing) is emitted by BuildMinimal as a
// separate second system message from the Manager's wired reminder option, so
// that text exists in exactly one place.
func buildIsolatedContext(mgr ctxbuild.Manager, systemPrompt string, skillsToLoad []string, prompt string) []llms.MessageContent {
	log := logging.GetLogger().WithString("component", "agenttool-isolated")

	var sb strings.Builder
	sb.WriteString(systemPrompt)
	for _, skillName := range skillsToLoad {
		skill, err := skills.GetLoader().GetSkill(skillName)
		if err != nil {
			log.WithString("skill", skillName).
				WithError(err).
				Warn("skill not found for agent, skipping")
			continue
		}
		sb.WriteString(fmt.Sprintf("\n\n<loaded_skill name=\"%s\">\n%s\n</loaded_skill>", skillName, skill.Content))
	}

	return mgr.BuildMinimal(sb.String(), prompt)
}

// fallbackSystemPrompt picks the system prompt used when fork context building
// falls back to the isolated construction: the resolved agent content when an
// agent was loaded, otherwise the default subagent prompt.
func fallbackSystemPrompt(agentContent string) string {
	if agentContent != "" {
		return agentContent
	}
	return defaultSystemPrompt
}
