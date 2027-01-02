package agent

import (
	"context"
	"errors"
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
// WithSingleGeneration returns the first response without changing caller-owned history or context status.
//
// The agent will recursively call tools until:
// 1. LLM returns a response with no tool calls
// 2. Max iterations is reached (returns ErrMaxIterationsExceeded)
// 3. Context is canceled
func (a *Agent) Execute(
	ctx context.Context,
	history *[]llms.MessageContent,
	llmOpts ...llms.CallOption,
) (*llms.ContentResponse, error) {
	return a.execute(ctx, history, nil, llmOpts...)
}

func (a *Agent) execute(ctx context.Context, history *[]llms.MessageContent, operation func(func(SingleGenerationOperation) error) error, llmOpts ...llms.CallOption) (*llms.ContentResponse, error) {
	if a.options.singleGeneration {
		resp, err := a.generate(ctx, *history, llmOpts...)
		if err != nil {
			return nil, err
		}
		a.observeResponseUsage(resp)
		return resp, nil
	}
	if finalizer, ok := a.options.sessionCompactor.(SessionCompactorFinalizer); ok {
		defer finalizer.FinalizeExecution()
	}

	// One fresh context-status tracker per execution. Recursive tool-loop
	// frames inherit this binding; rebinding inside a frame would reset the
	// notification watermark every iteration and flood the conversation
	// with synthetic status calls. The bound context flows into every
	// generation, tool execution, and child execution below.
	ctx = contextstatus.Bind(ctx, contextstatus.New(a.options.ContextCapacity, contextstatus.InjectOn))

	initial := len(*history)
	// Initial LLM call
	firstResp, err := a.generateWorking(ctx, history, llmOpts, operation)
	if err != nil {
		return nil, err
	}

	// we'll save firstResp if tool call exists in tool loop
	// appendAssistantMessage(history, firstResp, a.options.Logger)

	// Enter tool loop
	finalResp, err := a.toolLoopWithSingleGeneration(ctx, history, firstResp, llmOpts, 0, initial, operation)
	if err != nil {
		// ShowMessageContents requires io.Writer; *logging.Logger implements it via Write.
		// Opt-in session compaction failures may follow sensitive history, so
		// only legacy executions retain the diagnostic dump.
		compactionTerminal := errors.Is(err, ErrCompactionStorm) ||
			errors.Is(err, ErrMandatoryBudgetExceeded) ||
			errors.Is(err, ErrCompactionStorageFailed)
		if a.options.Logger != nil && a.options.sessionCompactor == nil && !compactionTerminal {
			llms.ShowMessageContents(a.options.Logger, *history)
		}
		return nil, fmt.Errorf("process failed in toolCallHandler: %w", err)
	}

	a.mu.Lock()
	appendAssistantMessage(history, finalResp, a.options.Logger)
	a.mu.Unlock()

	return finalResp, err
}

// generateWorking wraps one working generation with the optional session
// compaction lifecycle. The submitted history length is captured after
// BeforeRequest and paired with usage before the response mutates history.
func (a *Agent) generateWorking(
	ctx context.Context,
	history *[]llms.MessageContent,
	opts []llms.CallOption,
	operation func(func(SingleGenerationOperation) error) error,
) (*llms.ContentResponse, error) {
	if a.options.sessionCompactor != nil {
		before := a.options.sessionCompactor.BeforeRequest
		if compactor, ok := a.options.sessionCompactor.(interface {
			BeforeRequestWithSingleGeneration(context.Context, *[]llms.MessageContent, SingleGenerationOperation) error
		}); ok && operation != nil {
			before = func(c context.Context, h *[]llms.MessageContent) error {
				return operation(func(op SingleGenerationOperation) error { return compactor.BeforeRequestWithSingleGeneration(c, h, op) })
			}
		}

		var counter compactionCounter
		var beforeCount int
		if a.options.usageCollector != nil {
			if c, ok := a.options.sessionCompactor.(compactionCounter); ok {
				counter = c
				beforeCount = c.CompactionCount()
			}
		}

		preflightErr := before(ctx, history)
		if counter != nil && counter.CompactionCount() > beforeCount {
			a.options.usageCollector.closeSegment()
		}
		if preflightErr != nil {
			return nil, preflightErr
		}
	}
	submittedLen := len(*history)
	resp, err := a.generate(ctx, *history, opts...)
	if err != nil {
		return nil, err
	}
	a.observeResponseUsage(resp)
	if a.options.sessionCompactor != nil {
		if err := a.options.sessionCompactor.ObserveResponse(ctx, ResponseObservation{
			SubmittedLen:   submittedLen,
			GenerationInfo: firstChoiceGenerationInfo(resp),
		}); err != nil {
			return nil, fmt.Errorf("session response observation failed: %w", err)
		}
	}
	return resp, nil
}

// compactionCounter reports the number of committed working-history
// replacements. Its absence means the compactor provides no segment signal.
type compactionCounter interface {
	CompactionCount() int
}

func firstChoiceGenerationInfo(resp *llms.ContentResponse) map[string]any {
	if resp == nil || len(resp.Choices) == 0 || resp.Choices[0] == nil {
		return nil
	}
	return resp.Choices[0].GenerationInfo
}

// observeResponseUsage records one successful generation. Observation is
// best effort and never changes the response or its error.
func (a *Agent) observeResponseUsage(resp *llms.ContentResponse) {
	if a.options.usageCollector == nil {
		return
	}
	a.options.usageCollector.Observe(firstChoiceGenerationInfo(resp))
}

// generate keeps model failures inside the execution boundary so callers can
// finish accepted work before a worker's context is canceled during cleanup.
func (a *Agent) generate(ctx context.Context, history []llms.MessageContent, opts ...llms.CallOption) (resp *llms.ContentResponse, err error) {
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("%w: %w", ErrContextCancelled, err)
	}
	defer func() {
		if recovered := recover(); recovered != nil {
			if a.options.Logger != nil {
				a.options.Logger.
					WithString("panic_type", fmt.Sprintf("%T", recovered)).
					Error("model call panicked")
			}
			resp = nil
			err = fmt.Errorf("%w (panic recovered); check the model backend", ErrModelPanic)
		}
		if ctxErr := ctx.Err(); ctxErr != nil {
			resp = nil
			err = fmt.Errorf("%w: %w", ErrContextCancelled, ctxErr)
		}
	}()
	resp, err = a.llm.GenerateContent(ctx, history, opts...)
	if err == nil && (resp == nil || len(resp.Choices) == 0 || resp.Choices[0] == nil) {
		return nil, fmt.Errorf("%w: LLM returned no choices", ErrNoContent)
	}
	return resp, err
}
