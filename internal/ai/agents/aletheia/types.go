package aletheia

import (
	"time"
)

// RouteDecision defines the possible routing decisions from the verifier.
// It controls the iteration flow of the agent loop.
type RouteDecision string

const (
	// RouteApprove indicates the solution is acceptable and iteration should stop.
	// The solution will be returned as the final result.
	RouteApprove RouteDecision = "approve"

	// RouteRevise indicates the solution needs improvement.
	// The agent will receive feedback and refine the existing solution.
	RouteRevise RouteDecision = "revise"

	// RouteRestart indicates the solution is fundamentally flawed.
	// The agent will start fresh, discarding the current approach.
	RouteRestart RouteDecision = "restart"
)

// VerifierOutput contains the result of verifying a solution.
// It provides the routing decision, reasoning, and optional improvement suggestions.
type VerifierOutput struct {
	// Route determines the next action in the iteration loop.
	// Must be one of: approve, revise, restart.
	Route RouteDecision `json:"route" validate:"required,oneof=approve revise restart"`

	// Score is the quality score of the solution (0.0-1.0).
	// Solutions scoring at or above the threshold are approved.
	Score float64 `json:"score" validate:"required,gte=0,lte=1"`

	// Feedback provides detailed feedback for the solution.
	// Required field for agent iteration continuity.
	Feedback string `json:"feedback" validate:"required,min=1"`

	// Reasoning explains why this routing decision was made.
	// Must be at least 10 characters to ensure meaningful feedback.
	Reasoning string `json:"reasoning" validate:"required,min=10"`

	// Issues provides optional improvement hints for the agent.
	// May be empty if no specific issues apply.
	Issues []string `json:"issues,omitempty"`
}

// Solution represents a generated solution from the agent.
// It contains the actual content and optional metadata.
type Solution struct {
	// Content is the main solution text or data.
	// Required for a valid solution.
	Content string `json:"content" validate:"required"`

	// RequestID is the correlation ID for the request.
	RequestID string `json:"request_id,omitempty"`

	// ChatID is the Telegram chat ID for the request.
	ChatID int64 `json:"chat_id,omitempty"`

	// Metadata contains optional additional information about the solution.
	// Can include metrics, sources, confidence scores, etc.
	Metadata map[string]any `json:"metadata,omitempty"`

	// Timestamp records when the solution was generated.
	Timestamp time.Time `json:"timestamp"`
}

// AgentState tracks the execution state of an agent session.
// It maintains iteration history and current routing status.
type AgentState struct {
	// Iteration is the current iteration number (0-indexed).
	Iteration int `json:"iteration"`

	// MaxIterations limits the total number of iterations allowed.
	// Must be between 1 and 10 inclusive.
	MaxIterations int `json:"max_iterations" validate:"required,min=1,max=10"`

	// ChatID identifies the Telegram chat this agent session belongs to.
	// Matches the pattern used in models.Carriage.ChatID.
	ChatID int64 `json:"chat_id"`

	// StartTime records when the agent session began.
	StartTime time.Time `json:"start_time"`

	// History contains records of all completed iterations.
	History []IterationRecord `json:"history"`

	// LastRoute stores the most recent routing decision.
	LastRoute RouteDecision `json:"last_route"`
}

// IterationRecord captures the data from a single agent iteration.
// It links input, output, and verification results.
type IterationRecord struct {
	// Iteration is the iteration number this record represents.
	Iteration int `json:"iteration"`

	// Timestamp records when this iteration occurred.
	Timestamp time.Time `json:"timestamp"`

	// Input is the original query or refined input for this iteration.
	Input string `json:"input"`

	// Output contains the solution generated during this iteration.
	Output Solution `json:"output"`

	// VerifierOutput contains the verification result for the output.
	VerifierOutput VerifierOutput `json:"verifier_output"`
}

// Config holds configuration parameters for the Aletheia agent.
// All fields are validated to ensure safe operation.
type Config struct {
	// MaxIterations limits how many times the agent may iterate.
	// Must be between 1 and 10 inclusive.
	MaxIterations int `json:"max_iterations" validate:"required,min=1,max=10"`

	// TimeoutSeconds limits the total execution time for the agent loop.
	// Must be between 10 and 600 seconds (10 minutes max).
	TimeoutSeconds int `json:"timeout_seconds" validate:"required,min=10,max=600"`

	// EnableLogging controls whether detailed iteration logs are captured.
	// When false, only essential information is recorded.
	EnableLogging bool `json:"enable_logging,omitempty"`

	// GeneratorBackend specifies the AI backend name for solution generation.
	// Must be a registered backend in the BackendRegistry.
	GeneratorBackend string `json:"generator_backend" validate:"required"`

	// VerifierBackend specifies the AI backend name for verification.
	// Must be a registered backend in the BackendRegistry.
	VerifierBackend string `json:"verifier_backend" validate:"required"`

	// ReviserBackend specifies the AI backend name for solution revision.
	// Must be a registered backend in the BackendRegistry.
	ReviserBackend string `json:"reviser_backend" validate:"required"`

	// Threshold is the quality threshold for solution approval (0.0-1.0).
	// Solutions scoring at or above this threshold are approved.
	// Use gte=0 instead of required since 0.0 is a valid threshold value.
	Threshold float64 `json:"threshold" validate:"gte=0,lte=1"`
}

// Result contains the final outcome of an Aletheia agent execution.
// It indicates success/failure and includes the final solution if successful.
type Result struct {
	// Success indicates whether the agent produced an approved solution.
	Success bool `json:"success"`

	// FinalSolution contains the approved solution if Success is true.
	// May be empty if the agent failed or exceeded iterations.
	FinalSolution *Solution `json:"final_solution,omitempty"`

	// TotalIterations reports how many iterations were executed.
	TotalIterations int `json:"total_iterations"`

	// Duration reports the total execution time of the agent loop.
	Duration time.Duration `json:"duration"`

	// Error contains any error that occurred during execution.
	// Nil if execution completed without errors.
	Error error `json:"error,omitempty"`
}

// NewAgentState creates a new AgentState with the specified configuration.
func NewAgentState(chatID int64, cfg *Config) *AgentState {
	return &AgentState{
		Iteration:     0,
		MaxIterations: cfg.MaxIterations,
		ChatID:        chatID,
		StartTime:     time.Now(),
		History:       make([]IterationRecord, 0, cfg.MaxIterations),
		LastRoute:     "",
	}
}

// NewSolution creates a new Solution with the current timestamp.
func NewSolution(content string) *Solution {
	return &Solution{
		Content:   content,
		Timestamp: time.Now(),
	}
}

// AddIteration records a new iteration in the agent state history.
func (s *AgentState) AddIteration(input string, output Solution, verifierOutput VerifierOutput) {
	record := IterationRecord{
		Iteration:      s.Iteration,
		Timestamp:      time.Now(),
		Input:          input,
		Output:         output,
		VerifierOutput: verifierOutput,
	}
	s.History = append(s.History, record)
	s.LastRoute = verifierOutput.Route
	s.Iteration++
}

// ElapsedDuration returns the time elapsed since the agent started.
func (s *AgentState) ElapsedDuration() time.Duration {
	return time.Since(s.StartTime)
}
