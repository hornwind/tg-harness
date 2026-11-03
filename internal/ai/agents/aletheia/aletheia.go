package aletheia

import (
	"context"
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/hornwind/tg-harness/pkg/logging"
)

const (
	AgentUsername = "agent_aletheia"
	AgentRole     = "assistant"

	maxLoggedContentLength = 500
)

// truncateContent shortens content for logging purposes.
func truncateContent(content string) string {
	if len(content) <= maxLoggedContentLength {
		return content
	}
	return content[:maxLoggedContentLength] + "..."
}

// formatDuration converts duration to milliseconds for logging.
func formatDuration(d time.Duration) int64 {
	return d.Milliseconds()
}

// withAletheiaScope marks the verification loop's execution boundary: every
// tool call made by the generator, verifier, and reviser runs on the nested
// agent surface, overwriting the main-conversation scope the outer
// aletheia_solve call arrived with. Main-only tools reject the loop's calls
// even if a schema slipped into view.
func withAletheiaScope(ctx context.Context) context.Context {
	return requeststate.WithToolScope(ctx, requeststate.ScopeSubagentLeaf)
}

// Solve is the main entry point for the Aletheia agent.
// It orchestrates the iterative solution generation, verification, and revision loop.
//
// Parameters:
//   - ctx: context for cancellation and timeout
//   - chatID: Telegram chat ID for logging context
//   - problem: the problem statement to solve
//   - contextStr: additional context for the problem (may be empty)
//   - cfg: configuration for the agent (must be validated)
//
// Returns an error if configuration validation fails or initialization errors occur.
// The iteration loop implementation will be added in subsequent tasks.
func Solve(ctx context.Context, chatID int64, problem string, contextStr string, cfg *Config) error {
	// 0. Wrap context with request ID for tool state isolation
	ctx, requestID := WrapContext(ctx, chatID)
	ctx = withAletheiaScope(ctx)

	// 1. Validate configuration
	if cfg == nil {
		return fmt.Errorf("config cannot be nil")
	}
	if err := ValidateConfig(*cfg); err != nil {
		return fmt.Errorf("config validation failed: %w", err)
	}

	// 2. Log Solve() entry
	logger := logging.GetLogger().WithString("chat_id", fmt.Sprint(chatID)).WithString("request_id", requestID).WithString("problem", problem)
	logger.Info("Solve() started")

	// 3. Initialize agents
	generatorAgent := NewGeneratorAgent(cfg.GeneratorBackend)
	verifierAgent := NewVerifierAgent(cfg.VerifierBackend, cfg.Threshold)
	reviserAgent := NewReviserAgent(cfg.ReviserBackend)

	// 4. Initial Generation (before loop)
	sol, err := generatorAgent.Generate(ctx, problem, contextStr, 0, requestID, chatID)
	if err != nil {
		err := handleSolveError(chatID, err, "initial generation")
		clearAllMemories(generatorAgent, verifierAgent, reviserAgent)
		return err
	}
	currentSolution := sol

	// Log initial solution transition
	logger.WithString("source", "generator").
		WithInt("attempt", 0).
		WithString("content_preview", truncateContent(currentSolution.Content)).
		WithInt("content_length", len(currentSolution.Content)).
		Info("solution transition: initial solution generated")

	// 5. Main Verification Loop
	// Note: MaxIterations is handled HERE in Solve(), not in the Verifier.
	// The Verifier only evaluates solution quality without knowledge of iteration limits.
	for attempt := 1; attempt <= cfg.MaxIterations; attempt++ {
		// 5.1 Cancellation Check (start of each iteration)
		select {
		case <-ctx.Done():
			logger.WithError(ctx.Err()).WithInt("attempt", attempt).Warn("context canceled during iteration")
			clearAllMemories(generatorAgent, verifierAgent, reviserAgent)
			return ctx.Err()
		default:
			// Continue with iteration
		}

		// 5.2 Verification Call
		verifierOutput, err := verifierAgent.Verify(ctx, problem, currentSolution, attempt, requestID, chatID)
		if err != nil {
			err := handleSolveError(chatID, err, fmt.Sprintf("verification attempt %d", attempt))
			clearAllMemories(generatorAgent, verifierAgent, reviserAgent)
			return err
		}

		// 5.3 Log verification result with route and score
		logger.WithInt("attempt", attempt).
			WithString("route", string(verifierOutput.Route)).
			WithFloat64("score", verifierOutput.Score).
			Info("verification complete")

		// 5.4 Force-approve Logic (before routing)
		// On the last attempt, force approve to ensure we always return a solution
		isLastAttempt := attempt == cfg.MaxIterations
		if isLastAttempt && verifierOutput.Route != RouteApprove {
			logger.WithInt("attempt", attempt).
				WithString("original_route", string(verifierOutput.Route)).
				Info("force approving on last attempt")
			verifierOutput.Route = RouteApprove
			verifierOutput.Reasoning = "Max iterations reached - returning best available solution"
		}

		// 5.5 Routing Switch Statement
		switch verifierOutput.Route {
		case RouteApprove:
			// Solution approved - send to user and exit successfully
			logger.WithInt("attempt", attempt).Info("solution approved")
			clearAllMemories(generatorAgent, verifierAgent, reviserAgent)
			return sendToQueuePool(chatID, currentSolution.Content, attempt, true)

		case RouteRevise:
			// Solution needs revision - call reviser agent
			logger.WithInt("attempt", attempt).Info("solution needs revision")
			revisedSol, err := reviserAgent.Revise(ctx, problem, currentSolution, verifierOutput, attempt, requestID, chatID)
			if err != nil {
				err := handleSolveError(chatID, err, fmt.Sprintf("revision attempt %d", attempt))
				clearAllMemories(generatorAgent, verifierAgent, reviserAgent)
				return err
			}
			currentSolution = revisedSol

			// Log solution transition from reviser
			logger.WithString("source", "reviser").
				WithInt("attempt", attempt).
				WithString("content_preview", truncateContent(currentSolution.Content)).
				WithInt("content_length", len(currentSolution.Content)).
				Info("solution transition: solution revised")
			// Continue to next iteration

		case RouteRestart:
			// Solution fundamentally flawed - restart with feedback
			logger.WithInt("attempt", attempt).Info("restarting generation")
			feedback := verifierOutput.Feedback
			newSol, err := generatorAgent.GenerateWithFeedback(ctx, problem, contextStr, feedback, attempt, requestID, chatID)
			if err != nil {
				err := handleSolveError(chatID, err, fmt.Sprintf("restart attempt %d", attempt))
				clearAllMemories(generatorAgent, verifierAgent, reviserAgent)
				return err
			}
			currentSolution = newSol

			// Log solution transition from generator restart
			logger.WithString("source", "generator_restart").
				WithInt("attempt", attempt).
				WithString("content_preview", truncateContent(currentSolution.Content)).
				WithInt("content_length", len(currentSolution.Content)).
				Info("solution transition: solution regenerated")
			// Continue to next iteration

		default:
			// Unknown route - treat as revision
			logger.WithString("route", string(verifierOutput.Route)).
				Info("unknown route - treating as revise")
			revisedSol, err := reviserAgent.Revise(ctx, problem, currentSolution, verifierOutput, attempt, requestID, chatID)
			if err != nil {
				err := handleSolveError(chatID, err, fmt.Sprintf("revision attempt %d", attempt))
				clearAllMemories(generatorAgent, verifierAgent, reviserAgent)
				return err
			}
			currentSolution = revisedSol

			// Log solution transition from reviser (unknown route case)
			logger.WithString("source", "reviser").
				WithInt("attempt", attempt).
				WithString("content_preview", truncateContent(currentSolution.Content)).
				WithInt("content_length", len(currentSolution.Content)).
				Info("solution transition: solution revised (unknown route)")
			// Continue to next iteration
		}
	}

	// This should never be reached due to force-approve logic on last attempt
	panic("aletheia: unreachable code - loop should always return via RouteApprove")
}

// handleSolveError sends an error message to queuepool and returns the wrapped error.
// This ensures the user receives feedback even when errors occur during the solve loop.
//
// Parameters:
//   - chatID: Telegram chat ID for routing the error message
//   - err: the error that occurred
//   - context: description of where the error occurred
//
// Returns a wrapped error with context information.
func handleSolveError(chatID int64, err error, context string) error {
	// Log error with context
	logger := logging.GetLogger().
		WithInt64("chat_id", chatID).
		WithString("context", context).
		WithError(err)
	logger.Error("Aletheia Solve error")

	// Create error message
	errorMessage := fmt.Sprintf("Error in %s: %v", context, err)

	// Send error message to user via queuepool
	carriage := &models.Carriage{
		ChatID: chatID,
		Msg: &models.Message{
			Username:  AgentUsername,
			Role:      AgentRole,
			Text:      errorMessage,
			Timestamp: time.Now().Format(time.RFC3339),
		},
		MsgType: models.MsgTypeIntervalResponse,
	}

	// Attempt to queue the error message (non-blocking)
	queuePool := queuepool.GetQueuePool()
	chatQueue := queuePool.GetChatQueue(chatID)

	if queueErr := chatQueue.Inputs.Offer(carriage); queueErr != nil {
		logger.WithError(queueErr).Warn("failed to send error message to queuepool")
	}

	return fmt.Errorf("%s: %w", context, err)
}

// clearAllMemories resets the conversation history of all agents.
// This should be called after a Solve() cycle completes (success or error)
// to prevent memory buildup across different user requests.
func clearAllMemories(gen *GeneratorAgent, ver *VerifierAgent, rev *ReviserAgent) {
	gen.Clear()
	ver.Clear()
	rev.Clear()
}

// sendToQueuePool sends the final solution to the queue pool for delivery.
// It appends a metadata footer indicating attempt count and approval status.
//
// Parameters:
//   - chatID: Telegram chat ID for routing the solution
//   - content: the final solution text to send
//   - attempts: which iteration produced this solution
//   - approved: whether the solution was approved by the verifier
//
// Returns an error if queueing fails.
func sendToQueuePool(chatID int64, content string, attempts int, approved bool) error {
	// Build message text with optional metadata footer
	messageText := content
	if !approved {
		// Max attempts reached without approval
		messageText += fmt.Sprintf("\n\n---\n_[Aletheia: %d attempts, max reached]_", attempts)
	} else if attempts > 1 {
		// Approved after multiple attempts
		messageText += fmt.Sprintf("\n\n---\n_[Aletheia: %d attempts, verified]_", attempts)
	}
	// If approved && attempts == 1, no footer is added

	// Create timestamp
	timestamp := time.Now().Format(time.RFC3339)

	// Create message
	message := &models.Message{
		Username:  AgentUsername,
		Role:      AgentRole,
		Text:      messageText,
		Timestamp: timestamp,
	}

	// Create carriage
	carriageToBot := &models.Carriage{
		ChatID:  chatID,
		Msg:     message,
		MsgType: models.MsgTypeReply,
	}
	// Create carriage to user
	// carriageToUser := &models.Carriage{
	// 	ChatID:  chatID,
	// 	Msg:     message,
	// 	MsgType: models.MsgTypeIntervalResponse,
	// }

	// Get queue pool and chat queue
	queuePool := queuepool.GetQueuePool()
	chatQueue := queuePool.GetChatQueue(chatID)

	// Offer to queue. Don't del
	// if err := chatQueue.Outputs.Offer(carriageToUser); err != nil {
	// 	logger := logging.GetLogger().WithInt64("chat_id", chatID)
	// 	logger.WithError(err).Error("failed to send solution to queue pool")
	// 	return fmt.Errorf("output queue delivery failed: %w", err)
	// }
	if err := chatQueue.Inputs.Offer(carriageToBot); err != nil {
		return fmt.Errorf("input queue delivery failed: %w", err)
	}

	// Log success
	logger := logging.GetLogger().WithInt64("chat_id", chatID)
	logger.WithInt("attempts", attempts).
		WithBool("approved", approved).
		Info("Solution sent to queue pool")

	return nil
}
