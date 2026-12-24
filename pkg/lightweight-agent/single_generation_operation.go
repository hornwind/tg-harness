package agent

import (
	"context"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// SingleGenerationRequest contains one tool-free cleanup request.
type SingleGenerationRequest struct {
	// Model is the configured LLM backend for the call. Required.
	Model llms.Model

	// Messages are the private child messages for the call. The pool clones
	// the slice so a late result cannot mutate caller-owned history.
	Messages []llms.MessageContent

	// Options are the configured generation options, such as thinking mode.
	// Tool declarations are rejected.
	Options []llms.CallOption

	// Timeout bounds this call when positive. An earlier parent or caller
	// deadline still applies.
	Timeout time.Duration
}

// SingleGenerationOperation executes cleanup on the current worker.
type SingleGenerationOperation interface {
	Generate(context.Context, SingleGenerationRequest) (*llms.ContentResponse, error)
}

// ExecuteWithSingleGeneration supplies cleanup only to the active compactor hook.
func (a *Agent) ExecuteWithSingleGeneration(ctx context.Context, history *[]llms.MessageContent, operation func(func(SingleGenerationOperation) error) error, opts ...llms.CallOption) (*llms.ContentResponse, error) {
	return a.execute(ctx, history, operation, opts...)
}
