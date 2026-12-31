package aletheia

import (
	"context"
	"encoding/json"
	"fmt"
	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	"regexp"
	"strconv"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// verifierSystemPrompt is the system message for the verifier agent.
// It instructs the agent to use available tools for analysis and provide JSON output.
const verifierSystemPrompt = `You are a solution verifier. You have access to tools for analysis.

IMPORTANT: Your final response MUST be valid JSON matching this schema:
{
    "route": "approve"|"revise"|"restart",
    "score": 0.0-1.0,
    "feedback": "detailed feedback string",
    "reasoning": "explanation of routing decision (min 10 chars)",
    "issues": ["optional", "array", "of", "issues"]
}

Use available tools to analyze the solution before providing your routing decision.`

// VerifierAgent evaluates generated solutions and determines the next routing action.
// It uses an LLM backend to assess solution quality against a configurable threshold.
type VerifierAgent struct {
	// backendName is the name of the backend to use from the registry.
	backendName string

	// threshold is the quality threshold for approval (0.0-1.0).
	// Solutions scoring at or above this threshold are approved.
	threshold float64

	// logger provides structured logging for the verifier.
	logger *logging.Logger

	// history stores conversation messages for multi-turn verification.
	history []llms.MessageContent
}

// NewVerifierAgent creates a new VerifierAgent instance.
//
// Parameters:
//   - backendName: name of the AI backend to use from the registry
//   - threshold: quality threshold for approval (0.0-1.0)
//
// Returns a configured VerifierAgent ready to verify solutions.
func NewVerifierAgent(backendName string, threshold float64) *VerifierAgent {
	return &VerifierAgent{
		backendName: backendName,
		threshold:   threshold,
		logger:      logging.GetLogger().WithString("agent", "verifier"),
		history:     make([]llms.MessageContent, 0),
	}
}

// buildVerifierOpts assembles the verifier's call options from the
// backend's thinking mode and the tool set. Extracted so the option set is
// testable without a live backend or LLM.
func buildVerifierOpts(mode llms.ThinkingMode, tools []llms.Tool) []llms.CallOption {
	return []llms.CallOption{
		llms.WithThinkingBudget(16384),
		llms.WithReturnThinking(true),
		llms.WithTools(tools),
		llms.WithThinkingMode(mode),
	}
}

// Verify evaluates a solution and returns a routing decision.
//
// Parameters:
//   - ctx: context for cancellation and timeout
//   - problem: the original problem statement
//   - solution: the candidate solution to evaluate (must not be nil)
//   - attempt: current attempt number (1-indexed)
//   - requestID: correlation ID for logging
//   - chatID: Telegram chat ID for logging
//
// Returns a VerifierOutput with routing decision and feedback.
// This method never returns an error - all error cases return a valid VerifierOutput
// to maintain Solve() loop continuity.
func (v *VerifierAgent) Verify(ctx context.Context, problem string, solution *Solution, attempt int, requestID string, chatID int64) (*VerifierOutput, error) {
	start := time.Now()

	// Entry log
	v.logger.WithString("request_id", requestID).
		WithInt64("chat_id", chatID).
		WithInt("attempt", attempt).
		WithInt("problem_length", len(problem)).
		Debug("verifier started")

	// Defensive check for nil solution
	if solution == nil {
		v.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("verifier failed: nil solution provided")
		return v.defaultReviseOutput("nil solution provided"), nil
	}

	// Retrieve the backend from the registry
	backend, err := core.GetBackendRegistry().GetBackend(v.backendName)
	if err != nil {
		v.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithError(err).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("verifier failed: backend retrieval error")
		return v.defaultReviseOutput(fmt.Sprintf("backend retrieval failed: %s", err)), nil
	}

	// Log backend retrieval for debugging
	v.logger.WithString("request_id", requestID).
		WithInt64("chat_id", chatID).
		WithString("backend", v.backendName).
		Debug("backend retrieved")

	// Get LLM from backend
	llm := backend.GetLLM()

	// Get tools and create tool executor adapter
	tools := GetAllTools()
	llmTools := ToolsToLLMTools(tools)
	params := backend.GetScaledParameters(0)
	executor := delegatetask.NewExecutionExecutor(delegatetask.Parent{Tools: llmTools, Backend: backend, Sampling: params, ReplayReasoning: true}, NewToolExecutorAdapter(tools))

	// Create lightweight agent
	agent := lightweight.New(llm, executor,
		lightweight.WithMaxIterations(96),
		lightweight.WithLogger(v.logger),
		// This verifier's own named backend capacity, so its executions
		// report their own utilization.
		lightweight.WithContextCapacity(int64(backend.GetContextLength())),
	)

	// Build the verification prompt
	prompt := buildVerifierPrompt(problem, solution.Content, v.threshold, attempt)
	v.logger.WithString("request_id", requestID).
		WithInt64("chat_id", chatID).
		WithInt("prompt_length", len(prompt)).
		Debug("verifier prompt built")

	// Build history (flush previous history to prevent duplicate SystemMessages)
	v.history = lightweight.BuildHistory(verifierSystemPrompt, prompt, nil)

	// Convert tools to LLM tools format

	// LLM options for DeepSeek
	llmOpts := buildVerifierOpts(backend.GetThinkingMode(), llmTools)
	llmOpts = append(llmOpts, llms.WithTemperature(params.Temperature), llms.WithTopP(params.TopP), llms.WithFrequencyPenalty(params.FrequencyPenalty), llms.WithPresencePenalty(params.PresencePenalty))

	// Submit to pool for execution
	pool := agentpool.GetManager().Pool()
	if pool == nil {
		v.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("verifier failed: agent pool not initialized")
		// CRITICAL: Return default output, NOT error - preserves Solve() loop
		return v.defaultReviseOutput("agent pool not initialized"), nil
	}

	task := &agentpool.AgentTask{
		ID:         requestID,
		Agent:      agent,
		History:    &v.history,
		LLMOptions: llmOpts,
	}

	result, err := pool.SubmitSync(ctx, task)
	if err != nil {
		// Log full history for debugging API errors (e.g., missing reasoning_content)
		v.logHistoryForDebug(requestID, chatID, attempt, v.history)
		v.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithError(err).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("verifier failed: pool submission error")
		// CRITICAL: Return default output, NOT error - preserves Solve() loop
		return v.defaultReviseOutput(fmt.Sprintf("pool submission failed: %s", err)), nil
	}
	if result.Error != nil {
		// Log full history for debugging API errors (e.g., missing reasoning_content)
		v.logHistoryForDebug(requestID, chatID, attempt, v.history)
		v.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithError(result.Error).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("verifier failed: agent execution error")
		// CRITICAL: Return default output, NOT error - preserves Solve() loop
		return v.defaultReviseOutput("agent execution failed"), nil //nolint:nilerr // Failed verification requests another revision so the solve loop can continue.
	}
	resp := result.Response

	// Check for empty response
	if len(resp.Choices) == 0 {
		v.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("verifier failed: no response choices")
		return v.defaultReviseOutput("no response from agent"), nil
	}

	// Extract content from response
	content := resp.Choices[0].Content

	// Parse JSON from content
	var output VerifierOutput
	err = json.Unmarshal([]byte(content), &output)
	if err != nil {
		if candidate, method, ok := extractVerifierJSON(content); ok {
			if err = json.Unmarshal([]byte(candidate), &output); err == nil {
				v.logger.WithString("request_id", requestID).
					WithInt64("chat_id", chatID).
					WithInt("attempt", attempt).
					WithString("extraction", method).
					Warn("verifier response contained prose/fence, extracted JSON")
			}
		}
	}
	if err != nil {
		if recovered, ok := recoverScoreApproval(content, v.threshold); ok {
			v.logger.WithString("request_id", requestID).
				WithInt64("chat_id", chatID).
				WithInt("attempt", attempt).
				WithFloat64("score", recovered.Score).
				WithFloat64("threshold", v.threshold).
				Warn("verifier response malformed; approved via recovered score")
			return recovered, nil
		}
		// Return parsing error as feedback - LLM can self-correct in next iteration
		v.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithError(err).
			WithString("result_preview", truncate(content, 200)).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("verifier failed: JSON parsing error")
		return &VerifierOutput{
			Route:     RouteRevise,
			Score:     0,
			Feedback:  fmt.Sprintf("JSON parsing failed: %v\n\nYour response was:\n%s", err, content),
			Reasoning: "Output was not valid JSON",
			Issues:    []string{"invalid_json_format"},
		}, nil
	}

	// Validate the output
	if err := ValidateVerifierOutput(output); err != nil {
		v.logger.WithString("request_id", requestID).
			WithInt64("chat_id", chatID).
			WithInt("attempt", attempt).
			WithError(err).
			WithInt64("duration_ms", formatDuration(time.Since(start))).
			Error("verifier failed: output validation error")
		return v.defaultReviseOutput(fmt.Sprintf("validation failed: %s", err)), nil
	}

	// Success exit log with full decision details (INFO level)
	v.logger.WithString("request_id", requestID).
		WithInt64("chat_id", chatID).
		WithInt("attempt", attempt).
		WithString("route", string(output.Route)).
		WithFloat64("score", output.Score).
		WithString("feedback", output.Feedback).
		WithString("reasoning", output.Reasoning).
		WithInt("issues_count", len(output.Issues)).
		WithString("issues", strings.Join(output.Issues, ", ")).
		WithInt64("duration_ms", formatDuration(time.Since(start))).
		Info("verification complete")

	return &output, nil
}

// extractVerifierJSON extracts the JSON object from an LLM response that may
// wrap it in prose or a markdown code fence. Tries the last fenced block first
// (strongest signal), then the first-{/last-} span.
func extractVerifierJSON(content string) (candidate string, method string, ok bool) {
	// Walk back over "```" markers: the last one is often the closing fence,
	// so keep searching until a marker acts as an opener - a line (optional
	// language tag) followed by a body terminated by another fence.
	searchEnd := len(content)
	for {
		open := strings.LastIndex(content[:searchEnd], "```")
		if open < 0 {
			break
		}
		after := content[open+3:]
		lineEnd := strings.Index(after, "\n")
		if lineEnd < 0 {
			searchEnd = open
			continue
		}
		body := after[lineEnd+1:]
		closeIdx := strings.Index(body, "```")
		if closeIdx < 0 {
			searchEnd = open
			continue
		}
		if block := strings.TrimSpace(body[:closeIdx]); json.Valid([]byte(block)) {
			return block, "fenced", true
		}
		// Fenced content is not JSON; fall back to the brace span.
		break
	}

	first := strings.Index(content, "{")
	last := strings.LastIndex(content, "}")
	if first >= 0 && last > first {
		if span := content[first : last+1]; json.Valid([]byte(span)) {
			return span, "brace_span", true
		}
	}
	return "", "", false
}

// scorePattern captures a score value from malformed verifier output, e.g. JSON
// truncated before the closing brace.
var scorePattern = regexp.MustCompile(`"score"\s*:\s*([0-9]*\.?[0-9]+)`)

// recoverScoreApproval builds an approve decision from a malformed verifier
// response when it carries a score at or above the approval threshold. This
// keeps a sound verification from being discarded only because the model
// emitted broken JSON (e.g. truncated output).
func recoverScoreApproval(content string, threshold float64) (*VerifierOutput, bool) {
	m := scorePattern.FindStringSubmatch(content)
	if m == nil {
		return nil, false
	}
	score, err := strconv.ParseFloat(m[1], 64)
	if err != nil || score < 0 || score > 1 || score < threshold {
		return nil, false
	}
	return &VerifierOutput{
		Route: RouteApprove,
		Score: score,
		Feedback: fmt.Sprintf(
			"Approved programmatically: the verifier response was malformed, but it carried a score of %.2f at or above the approval threshold of %.2f.",
			score, threshold,
		),
		Reasoning: fmt.Sprintf(
			"Verifier output could not be parsed as JSON, so approval was recovered from the reported score %.2f meeting the threshold %.2f.",
			score, threshold,
		),
		Issues: []string{"json_malformed_score_recovered"},
	}, true
}

// defaultReviseOutput creates a default VerifierOutput with RouteRevise for error cases.
// This ensures the Solve() loop continues with meaningful feedback even when errors occur.
// CRITICAL: Feedback field must always be populated - it's required for agent iteration.
func (v *VerifierAgent) defaultReviseOutput(reason string) *VerifierOutput {
	return &VerifierOutput{
		Route:     RouteRevise,
		Score:     0.5,
		Feedback:  fmt.Sprintf("Verification processing issue: %s. Please review and revise.", reason),
		Issues:    []string{fmt.Sprintf("Verification issue: %s", reason)},
		Reasoning: fmt.Sprintf("Defaulting to revise due to: %s", reason),
	}
}

// truncate shortens a string to maxLen characters for logging purposes.
// Uses rune-safe truncation to avoid breaking multi-byte UTF-8 characters.
func truncate(s string, maxLen int) string {
	runes := []rune(s)
	if len(runes) <= maxLen {
		return s
	}
	return string(runes[:maxLen]) + "..."
}

// Clear resets the agent's conversation history.
// This should be called after a Solve() cycle completes to prevent memory buildup.
func (v *VerifierAgent) Clear() {
	v.history = make([]llms.MessageContent, 0)
}

// logHistoryForDebug logs the entire message history for debugging API errors.
// This is especially useful for diagnosing issues like missing reasoning_content
// in assistant messages with tool calls.
func (v *VerifierAgent) logHistoryForDebug(requestID string, chatID int64, attempt int, history []llms.MessageContent) {
	for i, msg := range history {
		// Log basic message info
		logEntry := v.logger.WithString("request_id", requestID).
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

		logEntry.Debug("verifier history debug")
	}
}
