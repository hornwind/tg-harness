package agent

import (
	"context"
	"fmt"
	"sync"

	"github.com/hornwind/tg-harness/pkg/contextstatus"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// Agent is a stateless AI agent with recursive tool calling capability.
// It does not store conversation state - history is passed by pointer and mutated in-place.
type Agent struct {
	llm      llms.Model
	executor ToolExecutor
	options  Options
	mu       sync.Mutex // Protects history mutations via appendAssistantMessage
}

// New creates a new stateless agent with the given LLM and tool executor.
// Options can be passed to configure max iterations and logging.
func New(llm llms.Model, executor ToolExecutor, opts ...Option) *Agent {
	options := defaultOptions()
	options.apply(opts...)

	return &Agent{
		llm:      llm,
		executor: executor,
		options:  options,
	}
}

// Execute runs the agent with the given history, tools, and LLM options.
// History is mutated in-place via pointer - tool call results are appended.
// Returns the final LLM response after all tool calls are resolved.
//
// The agent will recursively call tools until:
// 1. LLM returns a response with no tool calls
// 2. Max iterations is reached (returns ErrMaxIterationsExceeded)
// 3. Context is cancelled
func (a *Agent) Execute(
	ctx context.Context,
	history *[]llms.MessageContent,
	llmOpts ...llms.CallOption,
) (*llms.ContentResponse, error) {
	// One fresh context-status tracker per execution. Recursive tool-loop
	// frames inherit this binding; rebinding inside a frame would reset the
	// notification watermark every iteration and flood the conversation
	// with synthetic status calls. The bound context flows into every
	// generation, tool execution, and child execution below.
	ctx = contextstatus.Bind(ctx, contextstatus.New(a.options.ContextCapacity, contextstatus.InjectOn))

	// Initial LLM call
	firstResp, err := a.llm.GenerateContent(ctx, *history, llmOpts...)
	if err != nil {
		return nil, err
	}

	// we'll save firstResp if tool call exists in tool loop
	// appendAssistantMessage(history, firstResp, a.options.Logger)

	// Enter tool loop
	finalResp, err := a.toolLoop(ctx, history, firstResp, llmOpts, 0)
	if err != nil {
		// ShowMessageContents requires io.Writer; *logging.Logger implements it via Write.
		if a.options.Logger != nil {
			llms.ShowMessageContents(a.options.Logger, *history)
		}
		return nil, fmt.Errorf("process failed in toolCallHandler: %w", err)
	}

	a.mu.Lock()
	appendAssistantMessage(history, finalResp, a.options.Logger)
	a.mu.Unlock()

	return finalResp, err
}
