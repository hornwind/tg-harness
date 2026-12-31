package aletheia

import (
	"context"
	"errors"
	"fmt"
	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// reviserSystemPrompt is the system message for the reviser agent.
// It instructs the agent to use available tools when helpful for improving solutions.
const reviserSystemPrompt = `You are a solution reviser agent with access to tools.
Your task is to improve solutions based on verification feedback.
Use available tools when helpful to analyze issues and validate improvements.
Address all identified issues while maintaining correctness and structure.`

// ReviserAgent refines solutions based on verifier feedback.
// It takes an existing solution and improves it to address identified issues.
type ReviserAgent struct {
	backendName string
	logger      *logging.Logger
	history     []llms.MessageContent
}

// NewReviserAgent creates a new ReviserAgent with the specified backend.
// The backendName must correspond to a registered backend in the BackendRegistry.
func NewReviserAgent(backendName string) *ReviserAgent {
	return &ReviserAgent{
		backendName: backendName,
		logger:      logging.GetLogger().WithString("agent", "reviser"),
		history:     make([]llms.MessageContent, 0),
	}
}

// buildReviserOpts assembles the reviser's call options from the backend's
// thinking mode and the tool set. Extracted so the option set is testable
// without a live backend or LLM.
func buildReviserOpts(mode llms.ThinkingMode, tools []llms.Tool) []llms.CallOption {
	return []llms.CallOption{
		llms.WithThinkingBudget(16384),
		llms.WithReturnThinking(true),
		llms.WithTools(tools),
		llms.WithThinkingMode(mode),
	}
}

// Revise refines a solution based on verifier feedback and identified issues.
// It uses the lightweight-agent pattern to enable tool-calling capabilities.
//
// Parameters:
//   - ctx: context for cancellation and timeout
//   - problem: the original problem statement
//   - solution: the current solution to revise (must not be nil)
//   - verifierOutput: the verification output containing feedback and issues
//   - attempt: current attempt number (1-indexed)
//   - requestID: correlation ID for logging
//   - chatID: Telegram chat ID for logging
//
// Returns a revised Solution with metadata tracking the revision.
func (r *ReviserAgent) Revise(ctx context.Context, problem string, solution *Solution, verifierOutput *VerifierOutput, attempt int, requestID string, chatID int64) (*Solution, error) {
	start := time.Now()

	// Entry log (before nil checks - avoid accessing nil verifierOutput)
	r.logger.WithString("request_id", requestID).
		WithInt64("chat_id", chatID).
		WithInt("attempt", attempt).
		WithInt("problem_length", len(problem)).
		Debug("reviser started")

	// Nil checks for defensive programming
	if solution == nil {
		r.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("reviser failed: solution cannot be nil")
		return nil, fmt.Errorf("solution cannot be nil")
	}
	if verifierOutput == nil {
		r.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("reviser failed: verifierOutput cannot be nil")
		return nil, fmt.Errorf("verifierOutput cannot be nil")
	}

	// Get backend from registry
	backend, err := core.GetBackendRegistry().GetBackend(r.backendName)
	if err != nil {
		r.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithError(err).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("reviser failed: backend retrieval error")
		return nil, fmt.Errorf("backend %q not found: %w", r.backendName, err)
	}

	r.logger.WithString("request_id", requestID).
		WithInt64("chat_id", chatID).
		WithString("backend", r.backendName).
		Debug("backend retrieved")

	// Get LLM from backend
	llm := backend.GetLLM()

	// Get tools
	tools := GetAllTools()

	r.logger.WithString("request_id", requestID).
		WithInt64("chat_id", chatID).
		WithInt("attempt", attempt).
		WithInt("tool_count", len(tools)).
		WithInt("issues_count", len(verifierOutput.Issues)).
		Info("revising solution")

	// Create tool executor adapter
	llmTools := ToolsToLLMTools(tools)
	params := backend.GetScaledParameters(0)
	executor := delegatetask.NewExecutionExecutor(delegatetask.Parent{Tools: llmTools, Backend: backend, Sampling: params, ReplayReasoning: true}, NewToolExecutorAdapter(tools))

	// Create lightweight agent
	agent := lightweight.New(llm, executor,
		lightweight.WithMaxIterations(96),
		lightweight.WithLogger(r.logger),
		// This reviser's own named backend capacity, so its executions
		// report their own utilization.
		lightweight.WithContextCapacity(int64(backend.GetContextLength())),
	)

	// Join issues for the prompt
	issues := strings.Join(verifierOutput.Issues, "; ")

	// Build the revision prompt
	prompt := buildReviserPrompt(problem, solution.Content, verifierOutput.Feedback, issues, attempt)

	// Build history (flush previous history to prevent duplicate SystemMessages)
	r.history = lightweight.BuildHistory(reviserSystemPrompt, prompt, nil)

	// Convert tools

	// LLM options for DeepSeek
	llmOpts := buildReviserOpts(backend.GetThinkingMode(), llmTools)
	llmOpts = append(llmOpts, llms.WithTemperature(params.Temperature), llms.WithTopP(params.TopP), llms.WithFrequencyPenalty(params.FrequencyPenalty), llms.WithPresencePenalty(params.PresencePenalty))

	// Submit to pool for execution
	pool := agentpool.GetManager().Pool()
	if pool == nil {
		r.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("reviser failed: agent pool not initialized")
		return nil, errors.New("agent pool not initialized")
	}

	task := &agentpool.AgentTask{
		ID:         requestID,
		Agent:      agent,
		History:    &r.history,
		LLMOptions: llmOpts,
	}

	poolResult, err := pool.SubmitSync(ctx, task)
	if err != nil {
		// Log full history for debugging API errors (e.g., missing reasoning_content)
		r.logHistoryForDebug(requestID, chatID, attempt, r.history)
		r.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithError(err).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("reviser failed: pool submission error")
		return nil, fmt.Errorf("pool submission failed: %w", err)
	}
	if poolResult.Error != nil {
		// Log full history for debugging API errors (e.g., missing reasoning_content)
		r.logHistoryForDebug(requestID, chatID, attempt, r.history)
		r.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithError(poolResult.Error).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("reviser failed: agent execution error")
		return nil, fmt.Errorf("agent execution failed: %w", poolResult.Error)
	}
	resp := poolResult.Response

	if len(resp.Choices) == 0 {
		r.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("reviser failed: no response choices")
		return nil, fmt.Errorf("no response from agent")
	}

	output := resp.Choices[0].Content

	// Build and return revised solution with metadata
	result := &Solution{
		Content:   output,
		Timestamp: time.Now(),
		RequestID: requestID,
		ChatID:    chatID,
		Metadata: map[string]any{
			"revised":          true,
			"attempt":          attempt,
			"revision_of":      solution.Content,
			"issues_addressed": issues,
			"backend":          r.backendName,
			"tool_count":       len(tools),
		},
	}

	// Success exit log
	r.logger.WithString("request_id", requestID).
		WithInt64("chat_id", chatID).
		WithInt("attempt", attempt).
		WithInt("content_length", len(result.Content)).
		WithInt64("duration_ms", formatDuration(time.Since(start))).
		Debug("reviser completed")

	return result, nil
}

// Clear resets the agent's conversation history.
// This should be called after a Solve() cycle completes to prevent memory buildup.
func (r *ReviserAgent) Clear() {
	r.history = make([]llms.MessageContent, 0)
}

// logHistoryForDebug logs the entire message history for debugging API errors.
// This is especially useful for diagnosing issues like missing reasoning_content
// in assistant messages with tool calls.
func (r *ReviserAgent) logHistoryForDebug(requestID string, chatID int64, attempt int, history []llms.MessageContent) {
	for i, msg := range history {
		// Log basic message info
		logEntry := r.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithInt("msg_index", i).
			WithString("role", string(msg.Role))

		// Log reasoning content if present (critical for DeepSeek tool calls)
		if msg.ReasoningContent != "" {
			logEntry = logEntry.WithString("reasoning_content_len", fmt.Sprintf("%d", len(msg.ReasoningContent)))
		} else {
			logEntry = logEntry.WithBool("reasoning_content_present", false)
		}

		// Log parts summary
		partsInfo := make([]string, 0, len(msg.Parts))
		for _, part := range msg.Parts {
			switch p := part.(type) {
			case llms.TextContent:
				partsInfo = append(partsInfo, fmt.Sprintf("Text[%d]", len(p.Text)))
			case llms.ToolCall:
				partsInfo = append(partsInfo, fmt.Sprintf("ToolCall[%s]", p.FunctionCall.Name))
			case llms.ToolCallResponse:
				partsInfo = append(partsInfo, fmt.Sprintf("ToolResponse[%s]", p.ToolCallID))
			default:
				partsInfo = append(partsInfo, fmt.Sprintf("%T", p))
			}
		}
		logEntry = logEntry.WithString("parts", fmt.Sprintf("%v", partsInfo))

		logEntry.Debug("reviser history debug")
	}
}
