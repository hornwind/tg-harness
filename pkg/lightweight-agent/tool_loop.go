package agent

import (
	"context"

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
	// Check for tool calls in response
	if len(resp.Choices) == 0 || len(resp.Choices[0].ToolCalls) == 0 {
		// No tool calls - return the response
		return resp, nil
	}

	// Add first response to history (protected by mutex)
	a.mu.Lock()
	appendAssistantMessage(history, resp)
	a.mu.Unlock()

	if a.options.Logger != nil {
		a.options.Logger.Debug("Tool calls detected", "count", len(resp.Choices[0].ToolCalls), "depth", depth)
	}

	// Execute tool calls (appends results to history)
	if err := a.executeToolCalls(ctx, a.executor, resp.Choices[0].ToolCalls, history, a.options.Logger); err != nil {
		return nil, err
	}

	// Generate next response with tools
	nextResp, err := a.llm.GenerateContent(ctx, *history, llmOpts...)
	if err != nil {
		return nil, err
	}

	// appendAssistantMessage(history, nextResp)

	// Recurse if more tool calls
	if len(nextResp.Choices[0].ToolCalls) > 0 {
		return a.toolLoop(ctx, history, nextResp, llmOpts, depth+1)
	}

	// Return final response
	return nextResp, nil
}
