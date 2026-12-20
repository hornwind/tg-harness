package msghandler

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/parallel"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// toolCallProcessor is the subset of *tools.ToolExecutor needed to execute
// tool calls. It mirrors the ToolExecutor interface in pkg/lightweight-agent
// and exists so tests can inject a mock without a real tool registry.
type toolCallProcessor interface {
	ProcessToolCall(ctx context.Context, toolCall llms.ToolCall) (interface{}, error)
}

// executeSingleToolCall runs one tool call through the processor and returns
// the ToolCallResponse message to append to history. Per-call errors never
// propagate: they become error ToolCallResponses for the LLM, exactly as in
// the previous sequential implementation.
func executeSingleToolCall(ctx context.Context, processor toolCallProcessor, toolCall llms.ToolCall) llms.MessageContent {
	message, _ := executeSingleToolCallOutcome(ctx, processor, toolCall)
	return message
}

func executeSingleToolCallOutcome(ctx context.Context, processor toolCallProcessor, toolCall llms.ToolCall) (llms.MessageContent, bool) {
	// Main-turn dispatch is the outermost tool surface: bind Main only when
	// no scope marker is present so a context that already carries one keeps
	// it.
	if _, ok := requeststate.ToolScopeFromContext(ctx); !ok {
		ctx = requeststate.WithToolScope(ctx, requeststate.ScopeMain)
	}

	log.WithString("toolName", toolCall.FunctionCall.Name).
		WithString("toolCallID", toolCall.ID).
		Debug("Executing tool call")

	// Execute the tool - ProcessToolCall now returns different types
	result, err := processor.ProcessToolCall(ctx, toolCall)
	if err != nil {
		log.WithError(err).
			WithString("toolName", toolCall.FunctionCall.Name).
			Error("Tool execution failed")

		// Error response for the LLM
		return llms.MessageContent{
			Role: llms.ChatMessageTypeTool,
			// ReasoningContent: (*history)[len(*history)-1].ReasoningContent,
			Parts: []llms.ContentPart{
				llms.ToolCallResponse{
					ToolCallID: toolCall.ID,
					Name:       toolCall.FunctionCall.Name,
					Content:    err.Error(),
				},
			},
		}, true
	}

	// Handle different result types from ProcessToolCall
	// Result may be: string (already JSON), []byte (already JSON), or interface{} (needs marshaling)
	var resultJSON []byte
	switch v := result.(type) {
	case string:
		// String result - use directly as JSON
		resultJSON = []byte(v)
	case []byte:
		// []byte result - use directly as JSON
		resultJSON = v
	case nil:
		// Nil result - use empty JSON object
		resultJSON = []byte("{}")
	default:
		// interface{} result - marshal to JSON
		resultJSON, err = json.Marshal(result)
		if err != nil {
			log.WithError(err).
				WithString("toolName", toolCall.FunctionCall.Name).
				Error("Failed to marshal tool result")

			// Error response for the LLM
			return llms.MessageContent{
				Role: llms.ChatMessageTypeTool,
				// ReasoningContent: (*history)[len(*history)-1].ReasoningContent,
				Parts: []llms.ContentPart{
					llms.ToolCallResponse{
						ToolCallID: toolCall.ID,
						Name:       toolCall.FunctionCall.Name,
						Content:    fmt.Sprintf("Failed to marshal tool result: %s", err.Error()),
					},
				},
			}, true
		}
	}

	log.WithString("toolName", toolCall.FunctionCall.Name).
		WithInt("resultLength", len(string(resultJSON))).
		Debug("Tool executed successfully, result added to history")

	// ToolCallResponse message with JSON string content
	return llms.MessageContent{
		Role: llms.ChatMessageTypeTool,
		// ReasoningContent: (*history)[len(*history)-1].ReasoningContent,
		Parts: []llms.ContentPart{
			llms.ToolCallResponse{
				ToolCallID: toolCall.ID,
				Name:       toolCall.FunctionCall.Name,
				Content:    string(resultJSON), // Tool result as JSON string
			},
		},
	}, false
}

// executeToolCallsWith executes tool calls and appends their responses to
// history in tool-call order. Calls whose name matches parallel.Matches run
// concurrently via sync.WaitGroup.Go; every other call runs inline in
// original order. Results are collected into preallocated indexed slots
// (each goroutine writes only its own slot, so no locking is needed) and
// appended in one batch after wg.Wait(), preserving the response order
// required by the tool-calls-history rule.
func executeToolCallsWith(ctx context.Context, processor toolCallProcessor, toolCalls []llms.ToolCall, history *[]llms.MessageContent) error {
	_, err := executeToolCallsWithOutcomes(ctx, processor, toolCalls, history)
	return err
}

// executeToolCallsWithOutcomes also reports whether each executed call ended
// in a known error, in original call order.
func executeToolCallsWithOutcomes(ctx context.Context, processor toolCallProcessor, toolCalls []llms.ToolCall, history *[]llms.MessageContent) ([]bool, error) {
	log.WithInt("toolCallCount", len(toolCalls)).Debug("Executing tool calls")

	responses := make([]llms.MessageContent, len(toolCalls))
	outcomes := make([]bool, len(toolCalls))

	var wg sync.WaitGroup
	for i, toolCall := range toolCalls {
		if parallel.Matches(toolCall.FunctionCall.Name) {
			slot := i
			call := toolCall
			// Each goroutine writes only its own slot of responses. The
			// recover below is required because Go cannot recover a panic
			// across goroutines: without it, a panicking tool would crash
			// the whole process instead of being converted into an error
			// response. The sequential inline path intentionally keeps
			// propagating panics so the caller's deferred recovery still
			// handles them as before.
			wg.Go(func() {
				defer func() {
					if r := recover(); r != nil {
						log.WithString("toolName", call.FunctionCall.Name).
							WithString("toolCallID", call.ID).
							WithAny("panic", r).
							Error("Tool panicked during parallel execution")
						responses[slot] = llms.MessageContent{
							Role: llms.ChatMessageTypeTool,
							Parts: []llms.ContentPart{
								llms.ToolCallResponse{
									ToolCallID: call.ID,
									Name:       call.FunctionCall.Name,
									Content: fmt.Sprintf(
										"tool %q panicked during execution: %v. The tool call failed; retry the call or try a different approach",
										call.FunctionCall.Name, r,
									),
								},
							},
						}
						outcomes[slot] = true
					}
				}()
				responses[slot], outcomes[slot] = executeSingleToolCallOutcome(ctx, processor, call)
			})
			continue
		}
		// Sequential tool: run inline, in original order.
		responses[i], outcomes[i] = executeSingleToolCallOutcome(ctx, processor, toolCall)
	}
	wg.Wait()

	// Append all responses in original call order.
	*history = append(*history, responses...)
	return outcomes, nil
}
