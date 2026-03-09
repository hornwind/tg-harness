package aletheia

import (
	"fmt"
	"strings"
)

// buildGeneratorPrompt creates a prompt for the Generator agent.
// It handles two cases:
//   - Initial generation (feedback is empty)
//   - Restart after critical issues (feedback contains verifier feedback)
//
// Parameters:
//   - problem: The problem statement to solve
//   - context: Additional context information (can be empty)
//   - feedback: Verifier feedback from previous attempt (empty for initial generation)
//
// Returns a formatted prompt string for the Generator LLM.
func buildGeneratorPrompt(problem, context, feedback string) string {
	if feedback != "" {
		// Restart case: previous attempt was rejected due to critical issues
		return fmt.Sprintf(`You are a solution generator. Your previous attempt was rejected due to critical issues.

Problem: %s

%s

Previous Attempt Feedback:
%s

Please generate a NEW solution that addresses the critical issues mentioned above. Take a fundamentally different approach if necessary.

Provide your solution in a clear, structured format.`,
			problem,
			formatContext(context),
			feedback)
	}

	// Initial generation case
	return fmt.Sprintf(`You are a solution generator. Given the following problem, provide a comprehensive solution.

Problem: %s

%s

Provide your solution in a clear, structured format.`,
		problem,
		formatContext(context))
}

// buildVerifierPrompt creates a prompt for the Verifier agent with structured JSON output.
// The prompt includes routing instructions and JSON format specification.
//
// Parameters:
//   - problem: The original problem statement
//   - solution: The candidate solution to evaluate
//   - threshold: Quality threshold for approval (0.0-1.0)
//   - attempt: Current attempt number (for context in prompt)
//
// Returns a formatted prompt string that instructs the LLM to output JSON.
func buildVerifierPrompt(problem, solution string, threshold float64, attempt int) string {
	return fmt.Sprintf(`You are a solution verifier. Analyze the following solution and decide how to route it.

Attempt Number: %d

Problem: %s
Solution: %s

Quality Threshold: %.2f

Evaluate the solution and output a JSON object with your routing decision:

ROUTING OPTIONS:
1. "approve" - Solution meets quality threshold (score >= %.2f), no blocking issues
2. "revise" - Minor issues that can be fixed (missing edge cases, documentation, minor bugs)
3. "restart" - Critical issues requiring fresh approach (fundamental misunderstanding, wrong architecture, security flaws)

OUTPUT FORMAT (JSON):
{
    "route": "approve",
    "score": 0.85,
    "feedback": "Detailed feedback for the solution",
    "issues": ["issue1", "issue2"],
    "reasoning": "Brief explanation of routing decision"
}

Note: route must be one of: "approve", "revise", or "restart". Score must be a number between 0.0 and 1.0. Feedback is required.

Respond ONLY with valid JSON, no additional text.`,
		attempt,
		problem, solution,
		threshold, threshold)
}

// buildReviserPrompt creates a prompt for the Reviser agent.
// The prompt includes the original problem, current solution, feedback, and identified issues.
//
// Parameters:
//   - problem: The original problem statement
//   - solution: The current solution to revise
//   - feedback: Verification feedback from the Verifier
//   - issues: Comma-separated list of identified issues
//   - attempt: Current attempt number (for context in prompt)
//
// Returns a formatted prompt string for the Reviser LLM.
func buildReviserPrompt(problem, solution, feedback, issues string, attempt int) string {
	return fmt.Sprintf(`You are a solution reviser. Improve the following solution based on the verification feedback.

Original Problem: %s
Current Solution: %s
Verification Feedback: %s
Issues Identified: %s
Attempt Number: %d

Revise the solution to address all identified issues while maintaining correctness.
Provide the improved solution:`,
		problem, solution, feedback, issues, attempt)
}

// formatContext formats optional context for inclusion in prompts.
// Returns empty string if context is empty or whitespace-only, otherwise wraps it with a prefix.
//
// Parameters:
//   - context: The context string to format (can be empty)
//
// Returns formatted context string or empty string.
func formatContext(context string) string {
	if strings.TrimSpace(context) == "" {
		return ""
	}
	return fmt.Sprintf("Additional Context: %s", context)
}