// Adapted from MCP Sequential Thinking; modified for this Go integration.
// Original portions Copyright (c) 2024 Anthropic, PBC. See LICENSE and NOTICE.md.

package sequentialthinking

import (
	"context"
	"encoding/json"
	"fmt"
	"strconv"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Package logger
var log = logging.GetLogger()

// Error types for sequential thinking operations
var (
	// ErrInvalidThought is returned when thought data fails validation
	ErrInvalidThought = fmt.Errorf("invalid thought data")

	// ErrBranchNotFound is returned when a branch ID is not found
	ErrBranchNotFound = fmt.Errorf("branch not found")
)

// sequentialthinking result vocabulary for metrics.ToolCallsTotal. The
// universal error value comes from metrics; the single success value is
// local to this package. Every successful Call is one processed thought.
const (
	resultThought metrics.ToolResult = "thought"
)

// ThoughtData represents a single thought step in the sequential thinking process.
// This matches the TypeScript interface exactly.
type ThoughtData struct {
	Thought           string `json:"thought"`                     // The current thinking step
	ThoughtNumber     int    `json:"thoughtNumber"`               // Sequential number of this thought (1-indexed)
	TotalThoughts     int    `json:"totalThoughts"`               // Estimated total thoughts in the process
	IsRevision        bool   `json:"isRevision,omitempty"`        // Whether this thought revises previous thinking
	RevisesThought    int    `json:"revisesThought,omitempty"`    // Which thought number is being revised (0 if none)
	BranchFromThought int    `json:"branchFromThought,omitempty"` // Which thought to branch from (0 if none)
	BranchID          string `json:"branchId,omitempty"`          // Identifier for this branch (empty if main)
	NeedsMoreThoughts bool   `json:"needsMoreThoughts,omitempty"` // If reaching end but realizing more thoughts needed
	NextThoughtNeeded bool   `json:"nextThoughtNeeded"`           // Whether another thought step is needed
}

// ThoughtInput represents the input parameters for the OpenAI function calling interface.
// This matches the tool schema parameters.
type ThoughtInput struct {
	Thought           string  `json:"thought" validate:"required"`             // The current thinking step
	NextThoughtNeeded bool    `json:"nextThoughtNeeded" validate:"required"`   // Whether another thought step is needed
	ThoughtNumber     int     `json:"thoughtNumber" validate:"required,min=1"` // Current number in sequence
	TotalThoughts     int     `json:"totalThoughts" validate:"required,min=1"` // Current estimate of thoughts needed
	IsRevision        *bool   `json:"isRevision,omitempty"`                    // Whether this revises previous thinking
	RevisesThought    *int    `json:"revisesThought,omitempty"`                // Which thought number is being reconsidered
	BranchFromThought *int    `json:"branchFromThought,omitempty"`             // Branching point thought number
	BranchID          *string `json:"branchId,omitempty"`                      // Identifier for the current branch
	NeedsMoreThoughts *bool   `json:"needsMoreThoughts,omitempty"`             // If reaching end but realizing more thoughts needed
}

// ThoughtResult represents the output of a thinking step.
type ThoughtResult struct {
	ThoughtNumber        int      `json:"thoughtNumber"`        // Current thought number
	TotalThoughts        int      `json:"totalThoughts"`        // Current total thoughts estimate
	NextThoughtNeeded    bool     `json:"nextThoughtNeeded"`    // Whether another thought is needed
	Branches             []string `json:"branches"`             // List of active branch IDs
	ThoughtHistoryLength int      `json:"thoughtHistoryLength"` // Number of thoughts in history
}

// Helper functions

// String returns a string representation of ThoughtData for debugging
func (td ThoughtData) String() string {
	return fmt.Sprintf("ThoughtData{Number: %d/%d, Revision: %v, Branch: %s, Length: %d}",
		td.ThoughtNumber, td.TotalThoughts, td.IsRevision, td.BranchID, len(td.Thought))
}

// Validate performs basic validation on ThoughtData
func (td *ThoughtData) Validate() error {
	if td.Thought == "" {
		return fmt.Errorf("%w: thought cannot be empty", ErrInvalidThought)
	}
	if td.ThoughtNumber < 1 {
		return fmt.Errorf("%w: thoughtNumber must be positive", ErrInvalidThought)
	}
	if td.TotalThoughts < 1 {
		return fmt.Errorf("%w: totalThoughts must be positive", ErrInvalidThought)
	}
	return nil
}

// String returns a string representation of ThoughtInput for debugging
func (ti ThoughtInput) String() string {
	return fmt.Sprintf("ThoughtInput{Thought: %.20s..., Number: %d/%d, Next: %v}",
		ti.Thought, ti.ThoughtNumber, ti.TotalThoughts, ti.NextThoughtNeeded)
}

// Validate performs basic validation on ThoughtInput
func (ti *ThoughtInput) Validate() error {
	if ti.Thought == "" {
		return fmt.Errorf("%w: thought cannot be empty", ErrInvalidThought)
	}
	if ti.ThoughtNumber < 1 {
		return fmt.Errorf("%w: thoughtNumber must be positive", ErrInvalidThought)
	}
	if ti.TotalThoughts < 1 {
		return fmt.Errorf("%w: totalThoughts must be positive", ErrInvalidThought)
	}
	return nil
}

// String returns a string representation of ThoughtResult for debugging
func (tr ThoughtResult) String() string {
	return fmt.Sprintf("ThoughtResult{Number: %d/%d, Next: %v, Branches: %d, History: %d}",
		tr.ThoughtNumber, tr.TotalThoughts, tr.NextThoughtNeeded, len(tr.Branches), tr.ThoughtHistoryLength)
}

// SequentialThinkingState represents the per-request state for sequential thinking
type SequentialThinkingState struct {
	Thoughts []ThoughtData            // Thought history for this request
	Branches map[string][]ThoughtData // Branch storage for this request
	Step     int                      // Current step in the thinking process
}

// Validate ensures the state is valid for use
func (sts *SequentialThinkingState) Validate() error {
	if sts.Thoughts == nil {
		sts.Thoughts = []ThoughtData{}
	}
	if sts.Branches == nil {
		sts.Branches = make(map[string][]ThoughtData)
	}
	return nil
}

// Cleanup releases resources held by the state
func (sts *SequentialThinkingState) Cleanup() error {
	// Clean up any resources held by the state
	sts.Thoughts = nil
	sts.Branches = nil
	return nil
}

// requestScopedSequentialThinkingTool implements request-scoped state management
type requestScopedSequentialThinkingTool struct {
	stateManager requeststate.RequestStateManager
}

// NewSequentialThinkingTool creates a new request-scoped sequential thinking tool
func NewSequentialThinkingTool() *requestScopedSequentialThinkingTool {
	// Get the default state manager - this should be initialized in the MessageHandler
	stateManager := requeststate.NewDefaultRequestStateManager()
	return &requestScopedSequentialThinkingTool{
		stateManager: stateManager,
	}
}

// Name returns the tool name for LangChain integration
func (t *requestScopedSequentialThinkingTool) Name() string {
	return "sequentialthinking"
}

// Description returns the tool description for AI understanding
func (t *requestScopedSequentialThinkingTool) Description() string {
	return `A detailed tool for dynamic and reflective self-talk through thoughts.
This tool helps analyze problems through a flexible thinking process that can adapt and evolve.
Each thought can build on, question, or revise previous insights as understanding deepens.

When to use this tool:
- Multi-step reasoning
- Breaking down complex problems into steps
- Planning and design with room for revision
- Analysis that might need course correction
- Problems where the full scope might not be clear initially
- Tasks that need to maintain context over multiple steps
- Situations where irrelevant information needs to be filtered out

Key features:
- You can adjust totalThoughts up or down as you progress
- You can question or revise previous thoughts
- You can add more thoughts even after reaching what seemed like the end
- You can express uncertainty and explore alternative approaches
- Not every thought needs to build linearly - you can branch or backtrack
- Generates a solution hypothesis
- Verifies the hypothesis based on the Chain of Thought steps
- Repeats the process until satisfied
- Provides a correct answer

Parameters explained:
- thought: Your current thinking step, which can include:
  * Regular analytical steps
  * Revisions of previous thoughts
  * Questions about previous decisions
  * Realizations about needing more analysis
  * Changes in approach
  * Hypothesis generation
  * Hypothesis verification
- nextThoughtNeeded: True if you need more thinking, even if at what seemed like the end
- thoughtNumber: Current number in sequence (can go beyond initial total if needed)
- totalThoughts: Current estimate of thoughts needed (can be adjusted up/down)
- isRevision: A boolean indicating if this thought revises previous thinking
- revisesThought: If isRevision is true, which thought number is being reconsidered
- branchFromThought: If branching, which thought number is the branching point
- branchId: Identifier for the current branch (if any)
- needsMoreThoughts: If reaching end but realizing more thoughts needed

You should:
1. Start with an initial estimate of needed thoughts, but be ready to adjust
2. Feel free to question or revise previous thoughts
3. Don't hesitate to add more thoughts if needed, even at the "end"
4. Express uncertainty when present
5. Mark thoughts that revise previous thinking or branch into new paths
6. Ignore information that is irrelevant to the current step
7. Generate a solution hypothesis when appropriate
8. Verify the hypothesis based on the Chain of Thought steps
9. Repeat the process until satisfied with the solution
10. Provide a single, ideally correct answer as the final output
11. Only set nextThoughtNeeded to false when truly done and a satisfactory answer is reached`
}

// GetOpenAISchema returns the OpenAI function calling schema for this tool
func (t *requestScopedSequentialThinkingTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        "sequentialthinking",
			Description: t.Description(),
			Parameters: map[string]interface{}{
				"type": "object",
				"properties": map[string]interface{}{
					"thought": map[string]interface{}{
						"type":        "string",
						"description": "Your current thinking step, which can include: Regular analytical steps, Revisions of previous thoughts, Questions about previous decisions, Realizations about needing more analysis, Changes in approach, Hypothesis generation, Hypothesis verification",
					},
					"nextThoughtNeeded": map[string]interface{}{
						"type":        "boolean",
						"description": "Whether another thought step is needed, even if at what seemed like the end",
					},
					"thoughtNumber": map[string]interface{}{
						"type":        "integer",
						"minimum":     1,
						"description": "Current thought number in sequence (can go beyond initial total if needed)",
					},
					"totalThoughts": map[string]interface{}{
						"type":        "integer",
						"minimum":     1,
						"description": "Current estimate of thoughts needed (can be adjusted up/down)",
					},
					"isRevision": map[string]interface{}{
						"type":        "boolean",
						"description": "Whether this revises previous thinking",
					},
					"revisesThought": map[string]interface{}{
						"type":        "integer",
						"minimum":     0,
						"description": "Which thought is being reconsidered (required if isRevision is true)",
					},
					"branchFromThought": map[string]interface{}{
						"type":        "integer",
						"minimum":     0,
						"description": "Branching point thought number",
					},
					"branchId": map[string]interface{}{
						"type":        "string",
						"description": "Branch identifier (required if branchFromThought is provided)",
					},
					"needsMoreThoughts": map[string]interface{}{
						"type":        "boolean",
						"description": "If reaching end but realizing more thoughts are needed",
					},
				},
				"required": []string{"thought", "nextThoughtNeeded", "thoughtNumber", "totalThoughts"},
			},
		},
	}
}

// ValidateParameters validates the input parameters for the tool
func (t *requestScopedSequentialThinkingTool) ValidateParameters(params map[string]interface{}) error {
	if params == nil {
		return fmt.Errorf("parameters cannot be nil")
	}

	// Check required thought parameter
	thought, exists := params["thought"]
	if !exists {
		return fmt.Errorf("missing required parameter: thought")
	}

	thoughtStr, ok := thought.(string)
	if !ok {
		return fmt.Errorf("thought parameter must be a string")
	}

	if thoughtStr == "" {
		return fmt.Errorf("thought parameter cannot be empty")
	}

	// Check required nextThoughtNeeded parameter
	nextThoughtNeeded, exists := params["nextThoughtNeeded"]
	if !exists {
		return fmt.Errorf("missing required parameter: nextThoughtNeeded")
	}

	if _, ok := nextThoughtNeeded.(bool); !ok {
		return fmt.Errorf("nextThoughtNeeded parameter must be a boolean")
	}

	// Check required thoughtNumber parameter
	thoughtNumber, exists := params["thoughtNumber"]
	if !exists {
		return fmt.Errorf("missing required parameter: thoughtNumber")
	}

	thoughtNum, err := parseIntParameter(thoughtNumber, "thoughtNumber")
	if err != nil {
		return err
	}

	if thoughtNum < 1 {
		return fmt.Errorf("thoughtNumber must be positive")
	}

	// Check required totalThoughts parameter
	totalThoughts, exists := params["totalThoughts"]
	if !exists {
		return fmt.Errorf("missing required parameter: totalThoughts")
	}

	totalNum, err := parseIntParameter(totalThoughts, "totalThoughts")
	if err != nil {
		return err
	}

	if totalNum < 1 {
		return fmt.Errorf("totalThoughts must be positive")
	}

	// Validate optional parameters
	if isRevision, exists := params["isRevision"]; exists {
		if _, ok := isRevision.(bool); !ok {
			return fmt.Errorf("isRevision parameter must be a boolean")
		}
	}

	if revisesThought, exists := params["revisesThought"]; exists {
		revNum, err := parseIntParameter(revisesThought, "revisesThought")
		if err != nil {
			return err
		}
		if revNum < 0 {
			return fmt.Errorf("revisesThought cannot be negative")
		}
	}

	if branchFromThought, exists := params["branchFromThought"]; exists {
		branchNum, err := parseIntParameter(branchFromThought, "branchFromThought")
		if err != nil {
			return err
		}
		if branchNum < 0 {
			return fmt.Errorf("branchFromThought cannot be negative")
		}
	}

	if branchID, exists := params["branchId"]; exists {
		if _, ok := branchID.(string); !ok {
			return fmt.Errorf("branchId parameter must be a string")
		}
	}

	return nil
}

// executeWithState executes the tool using the provided state
func (t *requestScopedSequentialThinkingTool) executeWithState(ctx context.Context, state *SequentialThinkingState, params map[string]interface{}) (interface{}, error) {
	// Extract parameters with proper type conversion
	thought := params["thought"].(string)
	nextThoughtNeeded := params["nextThoughtNeeded"].(bool)
	thoughtNumber, _ := parseIntParameter(params["thoughtNumber"], "thoughtNumber")
	totalThoughts, _ := parseIntParameter(params["totalThoughts"], "totalThoughts")

	isRevision := false
	if val, exists := params["isRevision"]; exists {
		isRevision = val.(bool)
	}

	revisesThought := 0
	if val, exists := params["revisesThought"]; exists {
		revisesThought, _ = parseIntParameter(val, "revisesThought")
	}

	branchFromThought := 0
	if val, exists := params["branchFromThought"]; exists {
		branchFromThought, _ = parseIntParameter(val, "branchFromThought")
	}

	branchID := ""
	if val, exists := params["branchId"]; exists {
		branchID = val.(string)
	}

	needsMoreThoughts := false
	if val, exists := params["needsMoreThoughts"]; exists {
		needsMoreThoughts = val.(bool)
	}

	// Create ThoughtData
	thoughtData := ThoughtData{
		Thought:           thought,
		ThoughtNumber:     thoughtNumber,
		TotalThoughts:     totalThoughts,
		IsRevision:        isRevision,
		RevisesThought:    revisesThought,
		BranchFromThought: branchFromThought,
		BranchID:          branchID,
		NeedsMoreThoughts: needsMoreThoughts,
		NextThoughtNeeded: nextThoughtNeeded,
	}

	// Process the thought using the core algorithm
	result, err := t.processThought(state, &thoughtData)
	if err != nil {
		return nil, fmt.Errorf("thought processing failed: %w", err)
	}

	// Update state in manager
	requestID, _ := requeststate.GetRequestIDFromContext(ctx)
	if err := t.stateManager.SetState(requestID, t.Name(), state); err != nil {
		// Log error but don't fail the operation
		log.WithError(err).Warn("failed to save sequential thinking state")
	}

	return result, nil
}

// processThought processes a single thought step using the provided state
func (t *requestScopedSequentialThinkingTool) processThought(state *SequentialThinkingState, input *ThoughtData) (*ThoughtResult, error) {
	if input == nil {
		return nil, fmt.Errorf("thought input cannot be nil")
	}

	// Validate the thought data
	if err := input.Validate(); err != nil {
		return nil, fmt.Errorf("thought validation failed: %w", err)
	}

	// Core algorithm from TypeScript:
	// 1. Adjust totalThoughts if thoughtNumber exceeds it (dynamic total adjustment)
	if input.ThoughtNumber > input.TotalThoughts {
		input.TotalThoughts = input.ThoughtNumber
	}

	// 2. Add to thought history
	state.Thoughts = append(state.Thoughts, *input)

	// 3. Handle branching
	if input.BranchFromThought > 0 && input.BranchID != "" {
		state.Branches[input.BranchID] = append(state.Branches[input.BranchID], *input)
	}

	// 4. Log the thought
	t.logThought(input)

	// 5. Create result matching TypeScript format
	branchKeys := make([]string, 0, len(state.Branches))
	for key := range state.Branches {
		branchKeys = append(branchKeys, key)
	}

	result := &ThoughtResult{
		ThoughtNumber:        input.ThoughtNumber,
		TotalThoughts:        input.TotalThoughts,
		NextThoughtNeeded:    input.NextThoughtNeeded,
		Branches:             branchKeys,
		ThoughtHistoryLength: len(state.Thoughts),
	}

	log.WithInt("thought_number", result.ThoughtNumber).
		WithInt("total_thoughts", result.TotalThoughts).
		WithBool("next_needed", result.NextThoughtNeeded).
		WithInt("history_length", result.ThoughtHistoryLength).
		Debug("Processed thought successfully")

	return result, nil
}

// initializeState creates a new SequentialThinkingState
func (t *requestScopedSequentialThinkingTool) initializeState() *SequentialThinkingState {
	return &SequentialThinkingState{
		Thoughts: []ThoughtData{},
		Branches: make(map[string][]ThoughtData),
		Step:     0,
	}
}

// logThought logs a thought in a formatted way
func (t *requestScopedSequentialThinkingTool) logThought(thought *ThoughtData) {
	log.WithString("tool", "sequentialthinking").
		WithInt("thought_number", thought.ThoughtNumber).
		WithInt("total_thoughts", thought.TotalThoughts).
		WithBool("is_revision", thought.IsRevision).
		WithString("branch_id", thought.BranchID).
		WithInt("revises_thought", thought.RevisesThought).
		WithInt("branch_from_thought", thought.BranchFromThought).
		WithBool("next_needed", thought.NextThoughtNeeded).
		WithString("thought", thought.Thought).
		Debug("Thought processed")
}

// Call implements the tools.Tool interface for LangChain compatibility
func (t *requestScopedSequentialThinkingTool) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	// 1. Extract request-scoped state BEFORE JSON unmarshaling
	requestID, exists := requeststate.GetRequestIDFromContext(ctx)
	if !exists {
		return "", fmt.Errorf("request ID not found in context")
	}

	// 2. Unmarshal JSON input to params map
	var params map[string]interface{}
	if err := json.Unmarshal([]byte(input), &params); err != nil {
		return "", fmt.Errorf("failed to parse input: %w", err)
	}

	// 3. Validate parameters
	if err := t.ValidateParameters(params); err != nil {
		return "", fmt.Errorf("invalid parameters: %w", err)
	}

	// 4. Execute core logic (inlined from ExecuteWithContext)
	// Get existing state or create new
	var state *SequentialThinkingState
	if s, exists := t.stateManager.GetState(requestID, t.Name()); exists {
		stsState, ok := s.(*SequentialThinkingState)
		if !ok {
			stsState = t.initializeState()
			if err := t.stateManager.SetState(requestID, t.Name(), stsState); err != nil {
				return "", fmt.Errorf("failed to initialize tool state: %w", err)
			}
		}

		// Validate state integrity
		if err := stsState.Validate(); err != nil {
			if err := t.stateManager.SetState(requestID, t.Name(), t.initializeState()); err != nil {
				return "", fmt.Errorf("failed to reinitialize tool state: %w", err)
			}
			stsState = t.initializeState()
		}
		state = stsState
	} else {
		// Initialize new state for this request
		stsState := t.initializeState()
		if err := t.stateManager.SetState(requestID, t.Name(), stsState); err != nil {
			return "", fmt.Errorf("failed to initialize tool state: %w", err)
		}
		state = stsState
	}

	// Execute with state
	result, err := t.executeWithState(ctx, state, params)
	if err != nil {
		return "", err
	}

	// 5. Marshal result to JSON
	resultJSON, err := json.Marshal(result)
	if err != nil {
		return "", fmt.Errorf("failed to marshal result: %w", err)
	}

	callResult = resultThought
	return string(resultJSON), nil
}

// parseIntParameter is a helper to parse integer parameters from various types
func parseIntParameter(param interface{}, paramName string) (int, error) {
	switch v := param.(type) {
	case int:
		return v, nil
	case float64:
		return int(v), nil
	case string:
		if intVal, err := strconv.Atoi(v); err == nil {
			return intVal, nil
		}
		return 0, fmt.Errorf("%s parameter must be a valid integer", paramName)
	default:
		return 0, fmt.Errorf("%s parameter must be a number", paramName)
	}
}

// ProcessThought implements the LangChainTool interface
func (t *requestScopedSequentialThinkingTool) ProcessThought(ctx context.Context, input *ThoughtData) (*ThoughtResult, error) {
	// Get request ID from context
	requestID, exists := requeststate.GetRequestIDFromContext(ctx)
	if !exists {
		return nil, fmt.Errorf("request ID not found in context")
	}

	// Get existing state or create new
	var state *SequentialThinkingState
	if s, exists := t.stateManager.GetState(requestID, t.Name()); exists {
		stsState := s.(*SequentialThinkingState)
		state = stsState
	} else {
		// Initialize new state for this request
		stsState := t.initializeState()
		if err := t.stateManager.SetState(requestID, t.Name(), stsState); err != nil {
			return nil, fmt.Errorf("failed to initialize tool state: %w", err)
		}
		state = stsState
	}

	// Process the thought
	result, err := t.processThought(state, input)
	if err != nil {
		return nil, err
	}

	// Update state in manager after processing
	if err := t.stateManager.SetState(requestID, t.Name(), state); err != nil {
		// Log error but don't fail the operation
		log.WithError(err).Warn("failed to save sequential thinking state")
	}

	return result, nil
}

// HasRequestScopedState indicates that this tool maintains request-scoped state
func (t *requestScopedSequentialThinkingTool) HasRequestScopedState() bool {
	return true
}

// Note: Branch operations are simplified in this implementation
// The core sequential thinking functionality works without complex branch management
