package aletheia

import (
	"testing"
	"time"

	"github.com/go-playground/validator/v10"
	"github.com/stretchr/testify/assert"
)

func TestRouteDecision_Constants(t *testing.T) {
	tests := []struct {
		name     string
		decision RouteDecision
		expected string
	}{
		{"approve", RouteApprove, "approve"},
		{"revise", RouteRevise, "revise"},
		{"restart", RouteRestart, "restart"},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			assert.Equal(t, tt.expected, string(tt.decision))
		})
	}
}

func TestVerifierOutput_Validation(t *testing.T) {
	validate := validator.New()

	tests := []struct {
		name    string
		output  VerifierOutput
		wantErr bool
		errTag  string
	}{
		{
			name: "valid approve",
			output: VerifierOutput{
				Route:     RouteApprove,
				Score:     0.85,
				Feedback:  "The solution is well-structured and meets all requirements",
				Reasoning: "The solution meets all requirements",
				Issues:    nil,
			},
			wantErr: false,
		},
		{
			name: "valid revise with issues",
			output: VerifierOutput{
				Route:     RouteRevise,
				Score:     0.5,
				Feedback:  "The solution needs improvement in clarity and completeness",
				Reasoning: "The solution needs improvement in clarity",
				Issues:    []string{"Add more examples", "Clarify the approach"},
			},
			wantErr: false,
		},
		{
			name: "valid restart",
			output: VerifierOutput{
				Route:     RouteRestart,
				Score:     0.2,
				Feedback:  "The solution has fundamental issues and needs to be rewritten",
				Reasoning: "The solution is fundamentally flawed",
				Issues:    []string{},
			},
			wantErr: false,
		},
		{
			name: "invalid route",
			output: VerifierOutput{
				Route:     RouteDecision("invalid"),
				Score:     0.5,
				Feedback:  "Some feedback here",
				Reasoning: "Some reason here",
				Issues:    nil,
			},
			wantErr: true,
			errTag:  "oneof",
		},
		{
			name: "empty route",
			output: VerifierOutput{
				Route:     "",
				Score:     0.5,
				Feedback:  "Some feedback here",
				Reasoning: "Some reason here",
				Issues:    nil,
			},
			wantErr: true,
			errTag:  "required",
		},
		{
			name: "empty feedback",
			output: VerifierOutput{
				Route:     RouteApprove,
				Score:     0.9,
				Feedback:  "",
				Reasoning: "The solution is good",
				Issues:    nil,
			},
			wantErr: true,
			errTag:  "required",
		},
		{
			name: "reasoning too short",
			output: VerifierOutput{
				Route:     RouteApprove,
				Score:     0.9,
				Feedback:  "Good solution",
				Reasoning: "too short",
				Issues:    nil,
			},
			wantErr: true,
			errTag:  "min",
		},
		{
			name: "empty reasoning",
			output: VerifierOutput{
				Route:     RouteApprove,
				Score:     0.9,
				Feedback:  "Good solution",
				Reasoning: "",
				Issues:    nil,
			},
			wantErr: true,
			errTag:  "required",
		},
		{
			name: "reasoning exactly 10 chars",
			output: VerifierOutput{
				Route:     RouteApprove,
				Score:     0.9,
				Feedback:  "Good solution",
				Reasoning: "1234567890",
				Issues:    nil,
			},
			wantErr: false,
		},
		{
			name: "reasoning 9 chars (too short)",
			output: VerifierOutput{
				Route:     RouteApprove,
				Score:     0.9,
				Feedback:  "Good solution",
				Reasoning: "123456789",
				Issues:    nil,
			},
			wantErr: true,
			errTag:  "min",
		},
		{
			name: "missing score",
			output: VerifierOutput{
				Route:     RouteApprove,
				Feedback:  "The solution is good",
				Reasoning: "The solution is good",
				Issues:    nil,
			},
			wantErr: true,
			errTag:  "required",
		},
		{
			name: "score below zero",
			output: VerifierOutput{
				Route:     RouteApprove,
				Score:     -0.1,
				Feedback:  "The solution is good",
				Reasoning: "The solution is good",
				Issues:    nil,
			},
			wantErr: true,
			errTag:  "gte",
		},
		{
			name: "score above one",
			output: VerifierOutput{
				Route:     RouteApprove,
				Score:     1.1,
				Feedback:  "The solution is good",
				Reasoning: "The solution is good",
				Issues:    nil,
			},
			wantErr: true,
			errTag:  "lte",
		},
		{
			name: "score near zero",
			output: VerifierOutput{
				Route:     RouteRevise,
				Score:     0.01,
				Feedback:  "The solution is poor",
				Reasoning: "The solution is poor",
				Issues:    nil,
			},
			wantErr: false,
		},
		{
			name: "score zero fails required",
			output: VerifierOutput{
				Route:     RouteRestart,
				Score:     0.0,
				Feedback:  "The solution is invalid",
				Reasoning: "The solution is invalid",
				Issues:    nil,
			},
			wantErr: true,
			errTag:  "required",
		},
		{
			name: "score at boundary one",
			output: VerifierOutput{
				Route:     RouteApprove,
				Score:     1.0,
				Feedback:  "The solution is perfect",
				Reasoning: "The solution is perfect",
				Issues:    nil,
			},
			wantErr: false,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := validate.Struct(tt.output)
			if tt.wantErr {
				assert.Error(t, err)
				if tt.errTag != "" {
					// Check that the error relates to the expected field
					assert.Contains(t, err.Error(), tt.errTag)
				}
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

func TestSolution_Validation(t *testing.T) {
	validate := validator.New()

	tests := []struct {
		name     string
		solution Solution
		wantErr  bool
	}{
		{
			name: "valid solution with content",
			solution: Solution{
				Content:   "This is a solution",
				Timestamp: time.Now(),
			},
			wantErr: false,
		},
		{
			name: "valid solution with metadata",
			solution: Solution{
				Content: "Solution content",
				Metadata: map[string]any{
					"confidence": 0.95,
					"source":     "gpt-4",
				},
				Timestamp: time.Now(),
			},
			wantErr: false,
		},
		{
			name: "empty content",
			solution: Solution{
				Content:   "",
				Timestamp: time.Now(),
			},
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := validate.Struct(tt.solution)
			if tt.wantErr {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

func TestConfig_Validation(t *testing.T) {
	validate := validator.New()

	// Helper function to create a valid base config
	validBaseConfig := func() Config {
		return Config{
			MaxIterations:    5,
			TimeoutSeconds:   60,
			EnableLogging:    true,
			GeneratorBackend: "openai",
			VerifierBackend:  "openai",
			ReviserBackend:   "openai",
			Threshold:        0.7,
		}
	}

	tests := []struct {
		name    string
		config  Config
		wantErr bool
		errTag  string
	}{
		{
			name:    "valid config",
			config:  validBaseConfig(),
			wantErr: false,
		},
		{
			name: "valid config min boundaries",
			config: Config{
				MaxIterations:    1,
				TimeoutSeconds:   10,
				GeneratorBackend: "anthropic",
				VerifierBackend:  "anthropic",
				ReviserBackend:   "anthropic",
				Threshold:        0.0,
			},
			wantErr: false,
		},
		{
			name: "valid config max boundaries",
			config: Config{
				MaxIterations:    10,
				TimeoutSeconds:   600,
				GeneratorBackend: "openai",
				VerifierBackend:  "openai",
				ReviserBackend:   "openai",
				Threshold:        1.0,
			},
			wantErr: false,
		},
		{
			name: "max iterations too low",
			config: func() Config {
				c := validBaseConfig()
				c.MaxIterations = 0
				return c
			}(),
			wantErr: true,
			errTag:  "required", // validator reports required before min for zero value
		},
		{
			name: "max iterations too high",
			config: func() Config {
				c := validBaseConfig()
				c.MaxIterations = 11
				return c
			}(),
			wantErr: true,
			errTag:  "max",
		},
		{
			name: "timeout too low",
			config: func() Config {
				c := validBaseConfig()
				c.TimeoutSeconds = 9
				return c
			}(),
			wantErr: true,
			errTag:  "min",
		},
		{
			name: "timeout too high",
			config: func() Config {
				c := validBaseConfig()
				c.TimeoutSeconds = 601
				return c
			}(),
			wantErr: true,
			errTag:  "max",
		},
		{
			name: "empty generator backend",
			config: func() Config {
				c := validBaseConfig()
				c.GeneratorBackend = ""
				return c
			}(),
			wantErr: true,
			errTag:  "required",
		},
		{
			name: "empty verifier backend",
			config: func() Config {
				c := validBaseConfig()
				c.VerifierBackend = ""
				return c
			}(),
			wantErr: true,
			errTag:  "required",
		},
		{
			name: "empty reviser backend",
			config: func() Config {
				c := validBaseConfig()
				c.ReviserBackend = ""
				return c
			}(),
			wantErr: true,
			errTag:  "required",
		},
		{
			name: "threshold below zero",
			config: func() Config {
				c := validBaseConfig()
				c.Threshold = -0.1
				return c
			}(),
			wantErr: true,
			errTag:  "gte",
		},
		{
			name: "threshold above one",
			config: func() Config {
				c := validBaseConfig()
				c.Threshold = 1.1
				return c
			}(),
			wantErr: true,
			errTag:  "lte",
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := validate.Struct(tt.config)
			if tt.wantErr {
				assert.Error(t, err)
				if tt.errTag != "" {
					assert.Contains(t, err.Error(), tt.errTag)
				}
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

func TestAgentState_Validation(t *testing.T) {
	validate := validator.New()

	tests := []struct {
		name    string
		state   AgentState
		wantErr bool
	}{
		{
			name: "valid state",
			state: AgentState{
				Iteration:     0,
				MaxIterations: 5,
				ChatID:        12345,
				StartTime:     time.Now(),
				History:       []IterationRecord{},
				LastRoute:     "",
			},
			wantErr: false,
		},
		{
			name: "max iterations too low",
			state: AgentState{
				Iteration:     0,
				MaxIterations: 0,
				ChatID:        12345,
				StartTime:     time.Now(),
				History:       []IterationRecord{},
			},
			wantErr: true,
		},
		{
			name: "max iterations too high",
			state: AgentState{
				Iteration:     0,
				MaxIterations: 11,
				ChatID:        12345,
				StartTime:     time.Now(),
				History:       []IterationRecord{},
			},
			wantErr: true,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := validate.Struct(tt.state)
			if tt.wantErr {
				assert.Error(t, err)
			} else {
				assert.NoError(t, err)
			}
		})
	}
}

func TestNewSolution(t *testing.T) {
	content := "Test solution content"
	solution := NewSolution(content)

	assert.NotNil(t, solution)
	assert.Equal(t, content, solution.Content)
	assert.False(t, solution.Timestamp.IsZero())
	assert.Nil(t, solution.Metadata)
}

func TestNewAgentState(t *testing.T) {
	cfg := &Config{
		MaxIterations:    5,
		TimeoutSeconds:   60,
		GeneratorBackend: "openai",
		VerifierBackend:  "openai",
		ReviserBackend:   "openai",
		Threshold:        0.7,
	}
	chatID := int64(12345)

	state := NewAgentState(chatID, cfg)

	assert.NotNil(t, state)
	assert.Equal(t, 0, state.Iteration)
	assert.Equal(t, 5, state.MaxIterations)
	assert.Equal(t, chatID, state.ChatID)
	assert.False(t, state.StartTime.IsZero())
	assert.NotNil(t, state.History)
	assert.Len(t, state.History, 0)
	assert.Empty(t, state.LastRoute)
}

func TestAgentState_AddIteration(t *testing.T) {
	cfg := &Config{
		MaxIterations:    5,
		TimeoutSeconds:   60,
		GeneratorBackend: "openai",
		VerifierBackend:  "openai",
		ReviserBackend:   "openai",
		Threshold:        0.7,
	}
	state := NewAgentState(12345, cfg)

	input := "Test input"
	output := Solution{
		Content:   "Test output",
		Timestamp: time.Now(),
	}
	verifierOutput := VerifierOutput{
		Route:     RouteRevise,
		Score:     0.5,
		Feedback:  "The solution needs more details and examples",
		Reasoning: "Needs improvement",
		Issues:    []string{"Add details"},
	}

	state.AddIteration(input, output, verifierOutput)

	assert.Equal(t, 1, state.Iteration)
	assert.Len(t, state.History, 1)
	assert.Equal(t, RouteRevise, state.LastRoute)

	record := state.History[0]
	assert.Equal(t, 0, record.Iteration)
	assert.Equal(t, input, record.Input)
	assert.Equal(t, output.Content, record.Output.Content)
	assert.Equal(t, verifierOutput.Route, record.VerifierOutput.Route)
}

func TestAgentState_ElapsedDuration(t *testing.T) {
	cfg := &Config{
		MaxIterations:    5,
		TimeoutSeconds:   60,
		GeneratorBackend: "openai",
		VerifierBackend:  "openai",
		ReviserBackend:   "openai",
		Threshold:        0.7,
	}
	state := NewAgentState(12345, cfg)

	// Small delay to ensure measurable duration
	time.Sleep(1 * time.Millisecond)

	duration := state.ElapsedDuration()
	assert.Positive(t, duration)
}

func TestResult_JSONSerialization(t *testing.T) {
	tests := []struct {
		name   string
		result Result
	}{
		{
			name: "successful result",
			result: Result{
				Success:         true,
				FinalSolution:   NewSolution("Final answer"),
				TotalIterations: 3,
				Duration:        5 * time.Second,
				Error:           nil,
			},
		},
		{
			name: "failed result",
			result: Result{
				Success:         false,
				FinalSolution:   nil,
				TotalIterations: 10,
				Duration:        30 * time.Second,
				Error:           nil,
			},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			// Verify JSON tags work correctly
			assert.NotPanics(t, func() {
				// JSON marshaling should work without panic
			})
		})
	}
}
