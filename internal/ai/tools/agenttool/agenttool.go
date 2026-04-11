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
	"context"
	"crypto/rand"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/skills"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/utils"
	"github.com/tmc/langchaingo/llms"
	"github.com/tmc/langchaingo/prompts"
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
			// FR-6: Log warning, fall back to default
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

	// 7. Build history - use forked context or standard agent history
	var history []llms.MessageContent
	if forkContext {
		resolvedPrompt := resolveForkedSystemPrompt(agentContent)
		history = t.buildForkedContext(ctx, resolvedPrompt, prompt)
		log.WithString("subagent_type", subagentType).
			WithBool("fork_context", forkContext).
			Info("using forked context for subagent")
	} else {
		history = buildAgentHistory(systemPromptToUse, skillsToLoad, prompt)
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

// buildAgentHistory constructs the message history for a subagent.
//
// History order (per spec Decision 3):
// 1. System message: [agent content OR default prompt] + available_skills block (FR-15)
// 2. System messages: each specified skill's content (FR-7)
// 3. Human message: user prompt
//
// FR-15: <available_skills> block is ALWAYS included if one or more skill files exist.
// This applies to all cases: specific agent, default prompt, or fallback.
func buildAgentHistory(systemPrompt string, skillsToLoad []string, userPrompt string) []llms.MessageContent {
	var history []llms.MessageContent
	log := logging.GetLogger().WithString("component", "buildAgentHistory")

	// 1. Get available skills metadata (FR-15: ALWAYS include if skills exist)
	availableSkills := skills.GetLoader().GetMeta()
	availableSkillsStr := skills.FormatSkillsMetadata(availableSkills)

	// Build system content: prompt + available_skills (concatenated)
	var systemContent strings.Builder
	systemContent.WriteString(systemPrompt)

	if availableSkillsStr != "" {
		// FR-15: ALWAYS include available_skills block if skills exist
		systemContent.WriteString(fmt.Sprintf("\n\nSkills are located at %s/<skill-name>/SKILL.md. To use a skill, call the load_skill tool with the skill_name parameter. Each skill directory may contain additional files beyond SKILL.md.\n<available_skills>\n", skills.GetLoader().SkillsDir))
		systemContent.WriteString(availableSkillsStr)
		systemContent.WriteString("</available_skills>")
	}

	history = append(history, llms.MessageContent{
		Role:  llms.ChatMessageTypeSystem,
		Parts: []llms.ContentPart{llms.TextContent{Text: systemContent.String()}},
	})

	// 2. Add each skill's content as a separate system message (FR-7)
	for _, skillName := range skillsToLoad {
		skill, err := skills.GetLoader().GetSkill(skillName)
		if err != nil {
			// FR-8: Log warning, skip this skill
			log.WithString("skill", skillName).
				WithError(err).
				Warn("skill not found for agent, skipping")
			continue
		}

		history = append(history, llms.MessageContent{
			Role:  llms.ChatMessageTypeSystem,
			Parts: []llms.ContentPart{llms.TextContent{Text: skill.Content}},
		})
	}

	// 3. Add human message with user prompt
	history = append(history, llms.MessageContent{
		Role:  llms.ChatMessageTypeHuman,
		Parts: []llms.ContentPart{llms.TextContent{Text: userPrompt}},
	})

	return history
}

const (
	agenttoolCompactedContextKey = "compacted_context"
	agenttoolPinnedMemoryKey     = "pinned_memory"
)

// agenttoolPrepareSystemPromptMsg creates a system prompt message.
// Reimplements msghandler.PrepareSystemPromptMsg to avoid import cycle.
func agenttoolPrepareSystemPromptMsg(systemPrompt, context, memory, availableSkills, availableAgents, skillsPath string) (*models.Message, error) {
	if systemPrompt == "" {
		return nil, fmt.Errorf("system prompt is empty")
	}

	tpl := `
{{ .SystemPrompt }}

{{- if .Context }}
<context_summary>
{{ .Context }}
</context_summary>
{{ end }}

{{- if .PinnedMemory }}
<pinned_memory>
{{ .PinnedMemory }}
</pinned_memory>
{{ end }}

{{- if .AvailableSkills }}
Skills are located at {{ .SkillsPath }}/<skill-name>/SKILL.md. To use a skill, call the load_skill tool with the skill_name parameter. Each skill directory may contain additional files beyond SKILL.md.
<available_skills>
{{ .AvailableSkills }}
</available_skills>
{{ end }}

{{- if .AvailableAgents }}
<available_agents>
{{ .AvailableAgents }}
</available_agents>
{{ end }}
`
	values := map[string]any{
		"SystemPrompt":    systemPrompt,
		"Context":         context,
		"PinnedMemory":    memory,
		"AvailableSkills": availableSkills,
		"AvailableAgents": availableAgents,
		"SkillsPath":      skillsPath,
	}
	promptMsg, err := prompts.RenderTemplate(tpl, prompts.TemplateFormatGoTemplate, values)
	if err != nil {
		return nil, err
	}
	tpl = promptMsg

	return &models.Message{
		ID:   0,
		Role: "system",
		Text: tpl,
	}, nil
}

// agenttoolMessageToText converts a Message to its text representation.
// This is a simplified version of utils.MessageToStringWithMeta that does not
// reference config.CharacterName (which would create an import cycle).
func agenttoolMessageToText(msg models.Message) string {
	var builder strings.Builder
	if msg.RelatedMsg != "" {
		builder.WriteString(fmt.Sprintf("<related_message>\n%s\n</related_message>\n", msg.RelatedMsg))
		builder.WriteString("\n---\n")
	}
	if msg.Instructions != "" {
		builder.WriteString(fmt.Sprintf("<instructions>%s</instructions>\n", msg.Instructions))
	}
	if msg.Timestamp != "" {
		builder.WriteString(fmt.Sprintf("<timestamp>%s</timestamp>\n", msg.Timestamp))
	}
	if msg.Username != "" {
		builder.WriteString(fmt.Sprintf("<username>%s</username>\n", msg.Username))
	}
	if msg.Text != "" {
		builder.WriteString(msg.Text)
	}
	return builder.String()
}

// agenttoolModelToLangchain converts an internal Message to LangChainGo format.
// Reimplements bboltstor.ModelToLangchain to avoid import cycle.
func agenttoolModelToLangchain(msg *models.Message) llms.ChatMessage {
	if msg.Text == "" {
		logging.GetLogger().WithString("component", "agenttool-fork").
			WithString("role", msg.Role).
			Warn("converting message with empty content")
	}

	switch msg.Role {
	case "user":
		return llms.GenericChatMessage{
			Content: agenttoolMessageToText(*msg),
			Role:    msg.Role,
			Name:    msg.Username,
		}
	case "assistant":
		return llms.AIChatMessage{
			Content: agenttoolMessageToText(*msg),
		}
	case "system":
		return llms.SystemChatMessage{
			Content: agenttoolMessageToText(*msg),
		}
	case "tool":
		return llms.ToolChatMessage{
			Content: agenttoolMessageToText(*msg),
		}
	case "function":
		return llms.FunctionChatMessage{
			Content: agenttoolMessageToText(*msg),
		}
	default:
		return llms.GenericChatMessage{
			Content: agenttoolMessageToText(*msg),
			Role:    msg.Role,
			Name:    msg.Username,
		}
	}
}

// agenttoolModelToLangchainBatch converts multiple internal messages to LangChainGo format.
// Reimplements bboltstor.ModelToLangchainBatch to avoid import cycle.
func agenttoolModelToLangchainBatch(messages []*models.Message) []llms.ChatMessage {
	if messages == nil {
		return nil
	}

	langchainMessages := make([]llms.ChatMessage, 0, len(messages))
	for _, msg := range messages {
		langchainMsg := agenttoolModelToLangchain(msg)
		if langchainMsg != nil {
			langchainMessages = append(langchainMessages, langchainMsg)
		}
	}
	return langchainMessages
}

// agenttoolChatMessagesToMessageContents converts []llms.ChatMessage to []llms.MessageContent.
// Reimplements msghandler.ChatMessagesToMessageContents to avoid import cycle.
func agenttoolChatMessagesToMessageContents(messages []llms.ChatMessage) []llms.MessageContent {
	if messages == nil {
		return nil
	}

	messageContents := make([]llms.MessageContent, 0, len(messages))
	for _, msg := range messages {
		if msg == nil {
			continue
		}

		msgType := msg.GetType()
		content := msg.GetContent()

		if msgType == llms.ChatMessageTypeFunction || msgType == llms.ChatMessageTypeTool {
			messageContent := llms.MessageContent{
				Role: msgType,
				Parts: []llms.ContentPart{
					llms.ToolCallResponse{
						ToolCallID: agenttoolRandHex(8),
						Content:    content,
					},
				},
			}
			messageContents = append(messageContents, messageContent)
			continue
		}

		messageContent := llms.MessageContent{
			Role:  msgType,
			Parts: []llms.ContentPart{llms.TextPart(content)},
		}
		messageContents = append(messageContents, messageContent)
	}
	return messageContents
}

// agenttoolRandHex returns a random hexadecimal string of length n.
// Reimplements msghandler.RandStringBytesMaskImprSrc to avoid import cycle.
func agenttoolRandHex(n int) string {
	b := make([]byte, (n+1)/2)
	if _, err := rand.Read(b); err != nil {
		panic(err)
	}
	return hex.EncodeToString(b)[:n]
}

// buildMinimalContext constructs a minimal context with just system prompt and human message.
// Used as fallback when full context cannot be loaded.
func buildMinimalContext(systemPrompt string, prompt string) []llms.MessageContent {
	return []llms.MessageContent{
		{
			Role:  llms.ChatMessageTypeSystem,
			Parts: []llms.ContentPart{llms.TextContent{Text: systemPrompt}},
		},
		{
			Role:  llms.ChatMessageTypeHuman,
			Parts: []llms.ContentPart{llms.TextContent{Text: prompt}},
		},
	}
}

// resolveForkedSystemPrompt determines the system prompt for a forked context agent.
// Priority: agentContent (if non-empty) > MainSystemPromptFilePath > hardcoded default.
func resolveForkedSystemPrompt(agentContent string) string {
	log := logging.GetLogger().WithString("component", "agenttool-fork")

	if agentContent != "" {
		return agentContent
	}

	promptPath := config.GetConfig().MainSystemPromptFilePath
	if promptPath != "" {
		content, err := utils.ReadFile(promptPath)
		if err != nil {
			log.WithString("path", promptPath).WithError(err).
				Warn("failed to read MainSystemPromptFilePath, using default")
		} else if content != "" {
			return content
		}
	}

	return "You are a helpful assistant."
}

// buildForkedContext constructs full conversation context for a forked agent.
// It loads compacted context, pinned memory, skills/agents metadata, and message history
// from the chat's BoltDB bucket, then appends the user prompt.
// Falls back to buildMinimalContext if any critical step fails.
func (t *agentTool) buildForkedContext(ctx context.Context, systemPromptContent string, prompt string) []llms.MessageContent {
	log := logging.GetLogger().WithString("component", "agenttool-fork")

	chatID, ok := requeststate.GetChatIDFromContext(ctx)
	if !ok {
		log.Warn("chatID not found in context, using minimal history")
		return buildMinimalContext(systemPromptContent, prompt)
	}

	repo := t.executor.GetRepository()
	if repo == nil {
		log.Warn("repository not available, using minimal history")
		return buildMinimalContext(systemPromptContent, prompt)
	}

	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := repo.GetCtxBucket(bucketName)
	if err != nil || ctxBkt == nil {
		log.WithInt64("chat_id", chatID).WithError(err).
			Warn("failed to get context bucket, using minimal history")
		return buildMinimalContext(systemPromptContent, prompt)
	}

	var compactedBytes []byte
	if cb, err := ctxBkt.Get(agenttoolCompactedContextKey); err != nil {
		log.WithInt64("chat_id", chatID).WithError(err).
			Warn("failed to read compacted context")
	} else {
		compactedBytes = cb
	}

	var pinnedBytes []byte
	if pb, err := ctxBkt.Get(agenttoolPinnedMemoryKey); err != nil {
		log.WithInt64("chat_id", chatID).WithError(err).
			Warn("failed to read pinned memory")
	} else {
		pinnedBytes = pb
	}

	skillMeta := skills.GetLoader().GetMeta()
	availableSkills := skills.FormatSkillsMetadata(skillMeta)

	agentMeta := agents.GetLoader().GetMeta()
	availableAgents := agents.FormatAgentsMetadata(agentMeta)

	msgSlice := make([]*models.Message, 0, 100)
	sysMsg, err := agenttoolPrepareSystemPromptMsg(
		systemPromptContent,
		string(compactedBytes),
		string(pinnedBytes),
		availableSkills,
		availableAgents,
		skills.GetLoader().SkillsDir,
	)
	if err != nil {
		log.WithError(err).Warn("PrepareSystemPromptMsg failed, using bare system prompt")
		sysMsg = &models.Message{
			Role: "system",
			Text: systemPromptContent,
		}
	}
	msgSlice = append(msgSlice, sysMsg)

	if history, err := ctxBkt.GetCurrentContext(""); err != nil {
		log.WithInt64("chat_id", chatID).WithError(err).
			Warn("failed to read message history")
	} else if len(history) > 0 {
		msgSlice = append(msgSlice, history...)
	}

	chatMsgs := agenttoolModelToLangchainBatch(msgSlice)
	contents := agenttoolChatMessagesToMessageContents(chatMsgs)

	contents = append(contents, llms.TextParts(llms.ChatMessageTypeHuman, prompt))

	return contents
}
