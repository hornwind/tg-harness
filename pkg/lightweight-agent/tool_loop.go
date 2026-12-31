package agent

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/pkg/contextstatus"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// ToolRound borrows the submitted prefix only until the current batch joins.
// History and all nested values are read-only. A negative boundary is invalid.
type ToolRound struct {
	History         []llms.MessageContent
	ProtectedPrefix int
}

type ToolRoundBinder interface {
	BindToolRound(ToolRound) ToolExecutor
}

type workingStartProvider interface{ WorkingStart() int }

func (a *Agent) toolLoopWithSingleGeneration(ctx context.Context, history *[]llms.MessageContent, resp *llms.ContentResponse, llmOpts []llms.CallOption, depth, initial int, operation func(func(SingleGenerationOperation) error) error) (*llms.ContentResponse, error) {
	// Enforce max iterations (0 = unlimited). Check before doing any work at
	// this depth so the limit is the number of tool-call rounds executed, and
	// history never ends with an unanswered tool_call.
	if a.options.MaxIterations > 0 && depth >= a.options.MaxIterations {
		if a.options.Logger != nil {
			a.options.Logger.
				WithInt("max_iterations", a.options.MaxIterations).
				WithInt("depth", depth).
				Error("Max iterations exceeded: stopping tool loop to prevent runaway recursion")
		}
		return nil, fmt.Errorf("%w: reached %d iterations", ErrMaxIterationsExceeded, depth)
	}

	// Empty response (no choices) is an error per the package contract.
	if len(resp.Choices) == 0 {
		return nil, fmt.Errorf("%w: LLM returned a response with no choices", ErrNoContent)
	}

	executor := a.executor
	choice := resp.Choices[0]
	if executor == nil && (len(choice.ToolCalls) > 0 || choice.FuncCall != nil) {
		return nil, fmt.Errorf("%w: model requested tool calls but no tool executor is configured", ErrUnexpectedToolCalls)
	}

	// Record this response's token usage as the current observation and
	// possibly append one synthetic status call, before the assistant
	// message reaches history.
	a.observeAndInject(ctx, resp)

	// No tool calls - return the response.
	if len(resp.Choices[0].ToolCalls) == 0 {
		return resp, nil
	}

	if binder, ok := executor.(ToolRoundBinder); ok {
		start := initial
		if provider, ok := a.options.sessionCompactor.(workingStartProvider); ok {
			start = provider.WorkingStart()
		} else if a.options.sessionCompactor != nil || (depth > 0 && a.options.CompactionHook != nil) {
			start = -1
		}
		h := *history
		executor = binder.BindToolRound(ToolRound{History: h[:len(h):len(h)], ProtectedPrefix: start})
		if executor == nil {
			return nil, errors.New("tool round binding failed")
		}
	}
	// Add first response to history (protected by mutex)
	a.mu.Lock()
	appendAssistantMessage(history, resp, a.options.Logger)
	a.mu.Unlock()

	if a.options.Logger != nil {
		a.options.Logger.WithInt("count", len(resp.Choices[0].ToolCalls)).WithInt("depth", depth).Debug("Tool calls detected")
	}

	// Execute tool calls (appends results to history)
	a.executeToolCalls(ctx, executor, resp.Choices[0].ToolCalls, history, a.options.Logger)

	// Compaction hook: fires before the next LLM call, strictly after the
	// tool batch of this round completed (executeToolCalls ends in a wait),
	// on the single-goroutine loop. The hook may rewrite the history through
	// the pointer; the rebuilt slice is what GenerateContent receives. A hook
	// error wrapping ErrCompactionStorm aborts the loop; any other error is
	// logged and swallowed so compaction failures never break a run.
	if a.options.CompactionHook != nil {
		if hookErr := a.options.CompactionHook(ctx, history, resp.Choices[0].GenerationInfo); hookErr != nil {
			if errors.Is(hookErr, ErrCompactionStorm) {
				return nil, hookErr
			}
			if a.options.Logger != nil {
				a.options.Logger.
					WithString("error_category", SafeErrorCategory(hookErr)).
					Warn("compaction hook failed; continuing without compaction")
			}
		}
	}

	// Generate next response with tools
	nextResp, err := a.generateWorking(ctx, history, llmOpts, operation)
	if err != nil {
		return nil, err
	}

	// appendAssistantMessage(history, nextResp, a.options.Logger)

	// Guard against empty Choices on the follow-up response (e.g. model
	// stopped, hit max tokens, or returned no content). Per the package
	// contract this is an error, not a success.
	if len(nextResp.Choices) == 0 {
		return nil, fmt.Errorf("%w: LLM returned a follow-up response with no choices after tool execution", ErrNoContent)
	}

	// Recurse if more tool calls
	if len(nextResp.Choices[0].ToolCalls) > 0 {
		return a.toolLoopWithSingleGeneration(ctx, history, nextResp, llmOpts, depth+1, initial, operation)
	}

	// Terminal response: final answers update the usage view too, but never
	// receive a synthetic call (the tool-call list is empty).
	a.observeAndInject(ctx, nextResp)

	// Return final response
	return nextResp, nil
}

// observeAndInject runs once per successful response, before the assistant
// message is appended to history. It records the first choice's token usage
// as the current observation and, when the automatic policy allows, appends
// one synthetic context_status call after all model-supplied calls. It never
// appends history itself and never advances the notification watermark: the
// watermark moves only when the status tool successfully reports, inside the
// tool's own Call.
func (a *Agent) observeAndInject(ctx context.Context, resp *llms.ContentResponse) {
	if resp == nil || len(resp.Choices) == 0 {
		return
	}
	tracker, ok := contextstatus.FromContext(ctx)
	if !ok {
		return
	}
	choice := resp.Choices[0]
	tracker.Observe(choice.GenerationInfo["TotalTokens"])
	if len(choice.ToolCalls) == 0 {
		// Terminal answers stay final: no model roundtrip is added solely
		// to report utilization.
		return
	}
	names := make([]string, 0, len(choice.ToolCalls))
	for _, tc := range choice.ToolCalls {
		if tc.FunctionCall != nil {
			names = append(names, tc.FunctionCall.Name)
		}
	}
	if !tracker.ShouldInject(names) {
		return
	}
	// One synthetic call after all model-supplied calls. The type field is
	// serialized without omitempty, so an empty type would emit "type":""
	// and providers would reject the replayed call.
	// Choices holds pointers, so the choice variable above aliases the
	// shared struct and this in-place append mutates the response itself.
	choice.ToolCalls = append(choice.ToolCalls, llms.ToolCall{
		ID:   fmt.Sprintf("call_ctxstatus_%d", time.Now().UnixNano()),
		Type: "function",
		FunctionCall: &llms.FunctionCall{
			Name:      contextstatus.ToolName,
			Arguments: "{}",
		},
	})
}
