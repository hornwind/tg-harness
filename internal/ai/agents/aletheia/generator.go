package aletheia

import (
	"context"
	"errors"
	"fmt"
	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// GeneratorAgent generates solutions for problems using an LLM backend.
// It handles initial solution generation and restart cases after critical issues.
type GeneratorAgent struct {
	backendName string
	logger      *logging.Logger
	history     []llms.MessageContent
}

// generatorSystemPrompt is the system message for the generator agent.
// It instructs the agent to use available tools when helpful for solution generation.
const generatorSystemPrompt = `You are a solution generator agent with access to tools.
Given a problem, generate a comprehensive solution using available tools when helpful.
Provide your solution in a clear, structured format.

If your answer exceeds 2000 characters, do not return it inline.
Instead, write the full answer into a markdown file (with a .md extension) using a file-writing tool,
then return only the absolute file path together with an explicit instruction to read the complete answer from that file.
The inline reply must be short: state that the full solution is in the file and give its absolute path, for example:
"The complete solution is in <ABSOLUTE_PATH>. Read the file to get the answer."`

// NewGeneratorAgent creates a new GeneratorAgent with the specified backend.
// The backendName must correspond to a registered backend in the BackendRegistry.
func NewGeneratorAgent(backendName string) *GeneratorAgent {
	return &GeneratorAgent{
		backendName: backendName,
		logger:      logging.GetLogger().WithString("agent", "generator"),
		history:     make([]llms.MessageContent, 0),
	}
}

// buildGeneratorOpts assembles the generator's call options from the
// backend's thinking mode and the tool set. Extracted so the option set is
// testable without a live backend or LLM.
func buildGeneratorOpts(mode llms.ThinkingMode, tools []llms.Tool) []llms.CallOption {
	return []llms.CallOption{
		llms.WithThinkingBudget(16384),
		llms.WithTools(tools),
		llms.WithReturnThinking(true),
		llms.WithThinkingMode(mode),
	}
}

// generate is the internal implementation shared by Generate and GenerateWithFeedback.
// It uses lightweight-agent pattern for tool-calling capabilities.
func (g *GeneratorAgent) generate(ctx context.Context, problem, contextStr, feedback string, attempt int, requestID string, chatID int64) (*Solution, error) {
	start := time.Now()

	// Entry log
	g.logger.WithString("request_id", requestID).
		WithInt64("chat_id", chatID).
		WithInt("attempt", attempt).
		WithInt("problem_length", len(problem)).
		WithInt("context_length", len(contextStr)).
		WithBool("has_feedback", feedback != "").
		Debug("generator started")

	// Get backend from registry
	backend, err := core.GetBackendRegistry().GetBackend(g.backendName)
	if err != nil {
		g.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithError(err).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("generator failed: backend retrieval error")
		return nil, fmt.Errorf("backend not found %q: %w", g.backendName, err)
	}

	llm := backend.GetLLM()
	tools := GetAllTools()

	// Create tool executor adapter
	llmTools := ToolsToLLMTools(tools)
	params := backend.GetScaledParameters(0)
	executor := delegatetask.NewExecutionExecutor(delegatetask.Parent{Tools: llmTools, Backend: backend, Sampling: params, ReplayReasoning: true}, NewToolExecutorAdapter(tools))

	// Create lightweight agent
	agent := lightweight.New(llm, executor,
		lightweight.WithMaxIterations(96),
		lightweight.WithLogger(g.logger),
		// This generator's own named backend capacity, so its executions
		// report their own utilization.
		lightweight.WithContextCapacity(int64(backend.GetContextLength())),
	)

	// Build prompt (feedback may be empty for initial generation)
	prompt := buildGeneratorPrompt(problem, contextStr, feedback)

	// Build history (flush previous history to prevent duplicate SystemMessages)
	g.history = lightweight.BuildHistory(generatorSystemPrompt, prompt, nil)

	// LLM options for DeepSeek
	llmOpts := buildGeneratorOpts(backend.GetThinkingMode(), llmTools)
	llmOpts = append(llmOpts, llms.WithTemperature(params.Temperature), llms.WithTopP(params.TopP), llms.WithFrequencyPenalty(params.FrequencyPenalty), llms.WithPresencePenalty(params.PresencePenalty))

	// Submit to pool for execution
	pool := agentpool.GetManager().Pool()
	if pool == nil {
		g.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("generator failed: agent pool not initialized")
		return nil, errors.New("agent pool not initialized")
	}

	task := &agentpool.AgentTask{
		ID:         requestID,
		Agent:      agent,
		History:    &g.history,
		LLMOptions: llmOpts,
	}

	poolResult, err := pool.SubmitSync(ctx, task)
	if err != nil {
		// Log full history for debugging API errors (e.g., missing reasoning_content)
		g.logHistoryForDebug(requestID, chatID, attempt, g.history)
		g.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithError(err).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("generator failed: pool submission error")
		return nil, fmt.Errorf("pool submission failed: %w", err)
	}
	if poolResult.Error != nil {
		// Log full history for debugging API errors (e.g., missing reasoning_content)
		g.logHistoryForDebug(requestID, chatID, attempt, g.history)
		g.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithError(poolResult.Error).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("generator failed: agent execution error")
		return nil, fmt.Errorf("agent execution failed: %w", poolResult.Error)
	}
	resp := poolResult.Response

	if len(resp.Choices) == 0 {
		g.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("generator failed: no response choices")
		return nil, fmt.Errorf("no response from agent")
	}

	solution := &Solution{
		Content:   resp.Choices[0].Content,
		Timestamp: time.Now(),
		RequestID: requestID,
		ChatID:    chatID,
		Metadata: map[string]any{
			"has_feedback":    feedback != "",
			"backend":         g.backendName,
			"feedback_length": len(feedback),
			"tool_count":      len(tools),
		},
	}

	// Success exit log
	g.logger.WithString("request_id", requestID).
		WithInt64("chat_id", chatID).
		WithInt("attempt", attempt).
		WithInt("content_length", len(solution.Content)).
		WithInt64("duration_ms", formatDuration(time.Since(start))).
		Debug("generator completed")

	return solution, nil
}

// Generate creates a solution for the given problem.
// For initial generation, pass an empty contextStr.
// The method retrieves the LLM from the backend registry and invokes it
// with a structured prompt.
func (g *GeneratorAgent) Generate(ctx context.Context, problem string, contextStr string, attempt int, requestID string, chatID int64) (*Solution, error) {
	return g.generate(ctx, problem, contextStr, "", attempt, requestID, chatID)
}

// GenerateWithFeedback generates a new solution incorporating verifier feedback.
// This is used for restart cases where the previous solution needs significant revision.
func (g *GeneratorAgent) GenerateWithFeedback(ctx context.Context, problem string, contextStr string, feedback string, attempt int, requestID string, chatID int64) (*Solution, error) {
	start := time.Now()

	// Entry log
	g.logger.WithString("request_id", requestID).
		WithInt64("chat_id", chatID).
		WithInt("attempt", attempt).
		WithInt("feedback_length", len(feedback)).
		Debug("generator with feedback started")

	// Validate feedback parameter
	if feedback == "" {
		g.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("generator failed: feedback parameter is empty")
		return nil, fmt.Errorf("feedback parameter cannot be empty")
	}

	solution, err := g.generate(ctx, problem, contextStr, feedback, attempt, requestID, chatID)
	if err != nil {
		return nil, err
	}

	// Success exit log
	g.logger.WithString("request_id", requestID).
		WithInt64("chat_id", chatID).
		WithInt("attempt", attempt).
		WithInt("content_length", len(solution.Content)).
		WithInt64("duration_ms", formatDuration(time.Since(start))).
		Debug("generator with feedback completed")

	return solution, nil
}

// Clear resets the agent's conversation history.
// This should be called after a Solve() cycle completes to prevent memory buildup.
func (g *GeneratorAgent) Clear() {
	g.history = make([]llms.MessageContent, 0)
}

// logHistoryForDebug logs the entire message history for debugging API errors.
// This is especially useful for diagnosing issues like missing reasoning_content
// in assistant messages with tool calls.
func (g *GeneratorAgent) logHistoryForDebug(requestID string, chatID int64, attempt int, history []llms.MessageContent) {
	for i, msg := range history {
		// Log basic message info
		logEntry := g.logger.WithString("request_id", requestID).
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

		logEntry.Debug("generator history debug")
	}
}
