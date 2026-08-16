package agent

import (
	"context"
	"errors"
	"fmt"

	"github.com/tmc/langchaingo/llms"
)

// toolLoop recursively executes tool calls until LLM returns content or max iterations reached.
// History is mutated in-place via pointer.
func (a *Agent) toolLoop(
	ctx context.Context,
	history *[]llms.MessageContent,
	resp *llms.ContentResponse,
	llmOpts []llms.CallOption,
	depth int,
) (*llms.ContentResponse, error) {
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

	// No tool calls - return the response.
	if len(resp.Choices[0].ToolCalls) == 0 {
		return resp, nil
	}

	// Add first response to history (protected by mutex)
	a.mu.Lock()
	appendAssistantMessage(history, resp, a.options.Logger)
	a.mu.Unlock()

	if a.options.Logger != nil {
		a.options.Logger.WithInt("count", len(resp.Choices[0].ToolCalls)).WithInt("depth", depth).Debug("Tool calls detected")
	}

	// Execute tool calls (appends results to history)
	if err := a.executeToolCalls(ctx, a.executor, resp.Choices[0].ToolCalls, history, a.options.Logger); err != nil {
		return nil, err
	}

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
					WithError(hookErr).
					Warn("compaction hook failed; continuing without compaction")
			}
		}
	}

	// Generate next response with tools
	nextResp, err := a.llm.GenerateContent(ctx, *history, llmOpts...)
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
		return a.toolLoop(ctx, history, nextResp, llmOpts, depth+1)
	}

	// Return final response
	return nextResp, nil
}
