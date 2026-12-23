package agentpool

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

// SingleGenerationRequest describes one synchronous, tool-free single
// generation executed through the concrete lightweight agent.
type SingleGenerationRequest = lightweight.SingleGenerationRequest

// InlineSingleGeneration is the task-scoped capability for running a
// synchronous single generation on the active worker without occupying
// another pool slot.
//
// The pool supplies the operation directly to the compactor hook and revokes
// it before that synchronous hook returns to the working agent.
// A zero value, a revoked capability and a capability from another pool are
// rejected.
type InlineSingleGeneration struct {
	*inlineGenerationState
}

type inlineGenerationState struct {
	pool    *AgentPool
	execCtx context.Context
	cancel  context.CancelFunc

	mu      sync.Mutex
	revoked bool
	running bool
	done    chan struct{}
}

func newInlineSingleGeneration(p *AgentPool, parentCtx context.Context) *InlineSingleGeneration {
	execCtx, cancel := context.WithCancel(parentCtx)
	return &InlineSingleGeneration{inlineGenerationState: &inlineGenerationState{
		pool:    p,
		execCtx: execCtx,
		cancel:  cancel,
	}}
}

func (s *InlineSingleGeneration) revoke() {
	if s == nil || s.inlineGenerationState == nil {
		return
	}
	s.mu.Lock()
	already := s.revoked
	s.revoked = true
	done := s.done
	s.mu.Unlock()
	if !already {
		s.cancel()
	}
	if done != nil {
		<-done
	}
}

// RunSingleGeneration executes one synchronous, tool-free single generation
// through the concrete lightweight agent configured with WithSingleGeneration.
//
// When inline is a live task-scoped capability from this pool, the call runs
// on that task's active worker and inherits the task's cancellation, request
// identity and deadline. Passing a nil inline capability uses normal bounded
// submission through the pool queue and waits on ctx. A capability from
// another pool, a revoked capability or an already-running capability is
// rejected rather than queued.
//
// Tool declarations in req.Options are rejected. The pool clones req.Messages
// so the request inputs stay detached from a task that may still run after ctx
// is canceled.
func (p *AgentPool) RunSingleGeneration(ctx context.Context, req SingleGenerationRequest, inline *InlineSingleGeneration) (*llms.ContentResponse, error) {
	if inline != nil {
		return p.runInlineSingleGeneration(ctx, req, inline)
	}
	return p.runSubmittedSingleGeneration(ctx, req)
}

func (p *AgentPool) runSubmittedSingleGeneration(ctx context.Context, req SingleGenerationRequest) (*llms.ContentResponse, error) {
	if err := validateSingleGenerationRequest(req); err != nil {
		return nil, err
	}
	history := cloneSingleGenerationMessages(req.Messages)
	result, err := p.SubmitSync(ctx, &AgentTask{
		Agent:      lightweight.New(req.Model, nil, lightweight.WithSingleGeneration()),
		History:    &history,
		LLMOptions: append([]llms.CallOption(nil), req.Options...),
		Timeout:    req.Timeout,
	})
	if err != nil {
		if result != nil && result.Error != nil {
			return nil, result.Error
		}
		return nil, err
	}
	if result == nil || result.Response == nil {
		if result != nil && result.Error != nil {
			return nil, result.Error
		}
		return nil, fmt.Errorf("%w: single generation returned no response", lightweight.ErrNoContent)
	}
	return result.Response, nil
}

func (p *AgentPool) runInlineSingleGeneration(ctx context.Context, req SingleGenerationRequest, inline *InlineSingleGeneration) (*llms.ContentResponse, error) {
	if inline.inlineGenerationState == nil || inline.pool != p {
		return nil, ErrInlineUnavailable
	}

	inline.mu.Lock()
	switch {
	case inline.revoked:
		inline.mu.Unlock()
		return nil, ErrInlineUnavailable
	case inline.running:
		inline.mu.Unlock()
		return nil, ErrInlineInProgress
	}
	inline.running = true
	inline.done = make(chan struct{})
	inline.mu.Unlock()
	defer func() {
		inline.mu.Lock()
		inline.running = false
		close(inline.done)
		inline.done = nil
		inline.mu.Unlock()
	}()

	if err := validateSingleGenerationRequest(req); err != nil {
		return nil, err
	}
	if err := ctx.Err(); err != nil {
		return nil, wrapSingleGenerationContextError(err)
	}
	if err := inline.execCtx.Err(); err != nil {
		return nil, wrapSingleGenerationContextError(err)
	}

	childCtx, cancel := singleGenerationContext(inline.execCtx, ctx, req.Timeout)
	defer cancel()

	history := cloneSingleGenerationMessages(req.Messages)
	resp, err := lightweight.New(req.Model, nil, lightweight.WithSingleGeneration()).
		Execute(childCtx, &history, req.Options...)
	// A detached caller context cannot drop the parent execution's own
	// cancellation, so check both sources before publishing any result.
	if ctxErr := generationContextError(ctx); ctxErr != nil {
		return nil, wrapSingleGenerationContextError(ctxErr)
	}
	if execErr := generationContextError(inline.execCtx); execErr != nil {
		return nil, wrapSingleGenerationContextError(execErr)
	}
	if err != nil {
		return nil, err
	}
	return resp, nil
}

// deadlineOrigin identifies which source supplied the selected deadline.
type deadlineOrigin uint8

const (
	deadlineNone deadlineOrigin = iota
	deadlineParent
	deadlineCaller
	deadlineTimeout
)

// singleGenerationContext derives the child context from the active task
// execution so parent cancellation, request identity and the parent deadline
// always inherit, then applies the caller's deadline and cancellation plus the
// request timeout when earlier or shorter.
//
// The derived context reports the earliest deadline and preserves cancellation
// from both the worker and the caller.
func singleGenerationContext(parent, caller context.Context, timeout time.Duration) (context.Context, context.CancelFunc) {
	deadline, origin := earliestDeadline(parent, caller, timeout)
	var (
		ctx    context.Context
		cancel context.CancelFunc
	)
	if origin != deadlineNone {
		ctx, cancel = context.WithDeadline(parent, deadline)
	} else {
		ctx, cancel = context.WithCancel(parent)
	}
	stop := context.AfterFunc(caller, cancel)
	return ctx, func() {
		stop()
		cancel()
	}
}

// earliestDeadline returns the earliest deadline among the parent, caller and
// timeout and reports which source supplied it. Ties keep the earlier source
// in parent, caller, timeout order because comparisons are strict.
func earliestDeadline(parent, caller context.Context, timeout time.Duration) (time.Time, deadlineOrigin) {
	var (
		deadline time.Time
		origin   deadlineOrigin
	)
	if d, has := parent.Deadline(); has {
		deadline, origin = d, deadlineParent
	}
	if d, has := caller.Deadline(); has && (origin == deadlineNone || d.Before(deadline)) {
		deadline, origin = d, deadlineCaller
	}
	if timeout > 0 {
		if d := time.Now().Add(timeout); origin == deadlineNone || d.Before(deadline) {
			deadline, origin = d, deadlineTimeout
		}
	}
	return deadline, origin
}

func cloneSingleGenerationMessages(messages []llms.MessageContent) []llms.MessageContent {
	cloned := append([]llms.MessageContent(nil), messages...)
	for i := range cloned {
		cloned[i].Parts = append([]llms.ContentPart(nil), cloned[i].Parts...)
		for j, part := range cloned[i].Parts {
			cloned[i].Parts[j] = cloneGenerationPart(part)
		}
	}
	return cloned
}

func validateSingleGenerationRequest(req SingleGenerationRequest) error {
	if req.Model == nil {
		return fmt.Errorf("%w: model is required", ErrInvalidSingleGeneration)
	}
	var opts llms.CallOptions
	for _, opt := range req.Options {
		if opt != nil {
			opt(&opts)
		}
	}
	if len(opts.Tools) > 0 || len(opts.Functions) > 0 || opts.ToolChoice != nil {
		return fmt.Errorf("%w: tool declarations are not supported", ErrInvalidSingleGeneration)
	}
	return nil
}

func wrapSingleGenerationContextError(err error) error {
	return fmt.Errorf("%w: %w: %w", ErrGenerationContextEnded, lightweight.ErrContextCancelled, err)
}

func clonePartPointer[T any](value *T) *T {
	if value == nil {
		return nil
	}
	cloned := *value
	return &cloned
}

func cloneGenerationPart(part llms.ContentPart) llms.ContentPart {
	switch value := part.(type) {
	case *llms.BinaryContent:
		if value == nil {
			return value
		}
		cloned := cloneGenerationPart(*value).(llms.BinaryContent)
		return &cloned
	case *llms.ToolCall:
		if value == nil {
			return value
		}
		cloned := cloneGenerationPart(*value).(llms.ToolCall)
		return &cloned
	case *llms.CachedContent:
		if value == nil {
			return value
		}
		cloned := cloneGenerationPart(*value).(llms.CachedContent)
		return &cloned
	case *llms.TextContent:
		return clonePartPointer(value)
	case *llms.ToolCallResponse:
		return clonePartPointer(value)
	case *llms.ImageURLContent:
		return clonePartPointer(value)
	case *llms.ThinkingContent:
		return clonePartPointer(value)
	case *llms.RedactedThinkingContent:
		return clonePartPointer(value)
	case llms.BinaryContent:
		value.Data = append([]byte(nil), value.Data...)
		return value
	case llms.ToolCall:
		if value.FunctionCall != nil {
			call := *value.FunctionCall
			value.FunctionCall = &call
		}
		return value
	case llms.CachedContent:
		value.ContentPart = cloneGenerationPart(value.ContentPart)
		if value.CacheControl != nil {
			control := *value.CacheControl
			value.CacheControl = &control
		}
		return value
	default:
		return part
	}
}

func (s *InlineSingleGeneration) Generate(ctx context.Context, req lightweight.SingleGenerationRequest) (*llms.ContentResponse, error) {
	if s == nil || s.inlineGenerationState == nil {
		return nil, ErrInlineUnavailable
	}
	return s.pool.RunSingleGeneration(ctx, req, s)
}

func generationContextError(ctx context.Context) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	if deadline, ok := ctx.Deadline(); ok && !time.Now().Before(deadline) {
		return context.DeadlineExceeded
	}
	return nil
}
