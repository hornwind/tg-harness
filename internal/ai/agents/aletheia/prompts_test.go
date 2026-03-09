package aletheia

import (
	"strings"
	"testing"
)

// TestBuildGeneratorPrompt tests the generator prompt builder
func TestBuildGeneratorPrompt(t *testing.T) {
	tests := []struct {
		name           string
		problem        string
		context        string
		feedback       string
		wantContains   []string
		wantNotContain []string
	}{
		{
			name:           "initial generation without feedback",
			problem:        "Design a REST API",
			context:        "Use Go language",
			feedback:       "",
			wantContains:   []string{"Design a REST API", "Additional Context: Use Go language", "solution generator", "Provide your solution"},
			wantNotContain: []string{"previous attempt", "Previous Attempt Feedback", "critical issues"},
		},
		{
			name:           "initial generation without context or feedback",
			problem:        "Write a function",
			context:        "",
			feedback:       "",
			wantContains:   []string{"Write a function", "solution generator"},
			wantNotContain: []string{"Additional Context", "Previous Attempt Feedback"},
		},
		{
			name:           "restart with feedback",
			problem:        "Design a REST API",
			context:        "Use Go language",
			feedback:       "The solution missed error handling",
			wantContains:   []string{"Design a REST API", "Additional Context: Use Go language", "Previous Attempt Feedback", "The solution missed error handling", "critical issues", "NEW solution", "fundamentally different approach"},
			wantNotContain: []string{},
		},
		{
			name:           "restart with feedback but no context",
			problem:        "Write a function",
			context:        "",
			feedback:       "The solution has security vulnerabilities",
			wantContains:   []string{"Write a function", "Previous Attempt Feedback", "The solution has security vulnerabilities", "critical issues", "NEW solution"},
			wantNotContain: []string{"Additional Context"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := buildGeneratorPrompt(tt.problem, tt.context, tt.feedback)

			// Check required content
			for _, want := range tt.wantContains {
				if !strings.Contains(result, want) {
					t.Errorf("buildGeneratorPrompt() missing expected content %q", want)
				}
			}

			// Check content that should NOT be present
			for _, notWant := range tt.wantNotContain {
				if strings.Contains(result, notWant) {
					t.Errorf("buildGeneratorPrompt() unexpectedly contains %q", notWant)
				}
			}

			// Ensure result is non-empty
			if result == "" {
				t.Error("buildGeneratorPrompt() returned empty string")
			}
		})
	}
}

// TestBuildVerifierPrompt tests the verifier prompt builder
func TestBuildVerifierPrompt(t *testing.T) {
	tests := []struct {
		name         string
		problem      string
		solution     string
		threshold    float64
		attempt      int
		wantContains []string
	}{
		{
			name:         "basic verifier prompt",
			problem:      "Design a REST API",
			solution:     "Here is the API design...",
			threshold:    0.8,
			attempt:      1,
			wantContains: []string{
				"solution verifier",
				"Design a REST API",
				"Here is the API design...",
				"Attempt Number: 1",
				"Quality Threshold: 0.80",
				"approve",
				"revise",
				"restart",
				"JSON",
				"route",
				"score",
				"reasoning",
				"issues",
				"Respond ONLY with valid JSON",
			},
		},
		{
			name:         "verifier prompt at attempt 3",
			problem:      "Write tests",
			solution:     "Test cases...",
			threshold:    0.9,
			attempt:      3,
			wantContains: []string{
				"Attempt Number: 3",
				"Quality Threshold: 0.90",
				"score >= 0.90",
			},
		},
		{
			name:         "verifier prompt with low threshold",
			problem:      "Simple task",
			solution:     "Simple solution",
			threshold:    0.5,
			attempt:      1,
			wantContains: []string{
				"Quality Threshold: 0.50",
				"score >= 0.50",
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := buildVerifierPrompt(tt.problem, tt.solution, tt.threshold, tt.attempt)

			// Check required content
			for _, want := range tt.wantContains {
				if !strings.Contains(result, want) {
					t.Errorf("buildVerifierPrompt() missing expected content %q", want)
				}
			}

			// Verify JSON format instructions are present
			jsonFormatChecks := []string{
				`"route"`,
				`"score"`,
				`"feedback"`,
				`"reasoning"`,
				`"issues"`,
			}
			for _, check := range jsonFormatChecks {
				if !strings.Contains(result, check) {
					t.Errorf("buildVerifierPrompt() missing JSON format field %q", check)
				}
			}

			// Verify routing options are documented
			routingChecks := []string{
				`"approve"`,
				`"revise"`,
				`"restart"`,
			}
			for _, check := range routingChecks {
				if !strings.Contains(result, check) {
					t.Errorf("buildVerifierPrompt() missing routing option %q", check)
				}
			}

			// Ensure result is non-empty
			if result == "" {
				t.Error("buildVerifierPrompt() returned empty string")
			}
		})
	}
}

// TestBuildReviserPrompt tests the reviser prompt builder
func TestBuildReviserPrompt(t *testing.T) {
	tests := []struct {
		name         string
		problem      string
		solution     string
		feedback     string
		issues       string
		attempt      int
		wantContains []string
	}{
		{
			name:     "basic reviser prompt",
			problem:  "Design a REST API",
			solution: "Here is the API design...",
			feedback: "Missing error handling",
			issues:   "No input validation; Missing error responses",
			attempt:  2,
			wantContains: []string{
				"solution reviser",
				"Original Problem: Design a REST API",
				"Current Solution: Here is the API design...",
				"Verification Feedback: Missing error handling",
				"Issues Identified: No input validation; Missing error responses",
				"Attempt Number: 2",
				"Revise the solution",
				"address all identified issues",
				"Provide the improved solution",
			},
		},
		{
			name:     "reviser prompt at attempt 5",
			problem:  "Complex problem",
			solution: "Complex solution",
			feedback: "Needs improvement",
			issues:   "Issue 1; Issue 2; Issue 3",
			attempt:  5,
			wantContains: []string{
				"Attempt Number: 5",
				"Complex problem",
				"Complex solution",
			},
		},
		{
			name:     "reviser prompt with empty issues",
			problem:  "Simple problem",
			solution: "Simple solution",
			feedback: "Minor improvements needed",
			issues:   "",
			attempt:  1,
			wantContains: []string{
				"Issues Identified:",
				"Minor improvements needed",
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := buildReviserPrompt(tt.problem, tt.solution, tt.feedback, tt.issues, tt.attempt)

			// Check required content
			for _, want := range tt.wantContains {
				if !strings.Contains(result, want) {
					t.Errorf("buildReviserPrompt() missing expected content %q", want)
				}
			}

			// Verify all required fields are present
			requiredFields := []string{
				"Original Problem:",
				"Current Solution:",
				"Verification Feedback:",
				"Issues Identified:",
				"Attempt Number:",
			}
			for _, field := range requiredFields {
				if !strings.Contains(result, field) {
					t.Errorf("buildReviserPrompt() missing required field %q", field)
				}
			}

			// Ensure result is non-empty
			if result == "" {
				t.Error("buildReviserPrompt() returned empty string")
			}
		})
	}
}

// TestFormatContext tests the context formatting helper
func TestFormatContext(t *testing.T) {
	tests := []struct {
		name     string
		context  string
		expected string
	}{
		{
			name:     "empty context returns empty string",
			context:  "",
			expected: "",
		},
		{
			name:     "non-empty context gets wrapped",
			context:  "Use Go language",
			expected: "Additional Context: Use Go language",
		},
		{
			name:     "context with special characters",
			context:  "Use Go with context.Context and error handling",
			expected: "Additional Context: Use Go with context.Context and error handling",
		},
		{
			name:     "multiline context",
			context:  "Line 1\nLine 2\nLine 3",
			expected: "Additional Context: Line 1\nLine 2\nLine 3",
		},
		{
			name:     "context with whitespace only treated as empty",
			context:  "   ",
			expected: "",
		},
		{
			name:     "context with leading/trailing whitespace preserved",
			context:  "  actual content  ",
			expected: "Additional Context:   actual content  ",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			result := formatContext(tt.context)
			if result != tt.expected {
				t.Errorf("formatContext() = %q, want %q", result, tt.expected)
			}
		})
	}
}

// TestPromptRoutingInstructions verifies that verifier prompts contain required routing instructions
func TestPromptRoutingInstructions(t *testing.T) {
	result := buildVerifierPrompt("test problem", "test solution", 0.8, 1)

	// Define expected routing instructions
	expectedRoutingInstructions := []string{
		`"approve" - Solution meets quality threshold`,
		`"revise" - Minor issues that can be fixed`,
		`"restart" - Critical issues requiring fresh approach`,
	}

	for _, instruction := range expectedRoutingInstructions {
		if !strings.Contains(result, instruction) {
			t.Errorf("Verifier prompt missing routing instruction: %q", instruction)
		}
	}

	// Verify routing criteria are clear
	criteria := []string{
		"no blocking issues",
		"missing edge cases",
		"fundamental misunderstanding",
		"wrong architecture",
		"security flaws",
	}

	for _, criterion := range criteria {
		if !strings.Contains(result, criterion) {
			t.Errorf("Verifier prompt missing routing criterion: %q", criterion)
		}
	}
}

// TestPromptOutputFormat verifies that verifier prompt specifies correct JSON output format
func TestPromptOutputFormat(t *testing.T) {
	result := buildVerifierPrompt("test problem", "test solution", 0.8, 1)

	// Verify JSON structure example with explicit numeric value
	jsonFields := []string{
		`"route": "approve"`,
		`"score": 0.85`,
		`"reasoning"`,
		`"issues"`,
	}

	for _, field := range jsonFields {
		if !strings.Contains(result, field) {
			t.Errorf("Verifier prompt missing JSON format specification: %q", field)
		}
	}

	// Verify score range explanation is present
	if !strings.Contains(result, "Score must be a number between 0.0 and 1.0") {
		t.Error("Verifier prompt missing score range explanation")
	}

	// Verify route options explanation is present
	if !strings.Contains(result, `route must be one of: "approve", "revise", or "restart"`) {
		t.Error("Verifier prompt missing route options explanation")
	}

	// Verify instruction to output only JSON
	if !strings.Contains(result, "Respond ONLY with valid JSON") {
		t.Error("Verifier prompt missing JSON-only instruction")
	}
}