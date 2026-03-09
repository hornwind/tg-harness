// Package agent provides a stateless AI agent with recursive tool calling capability.
//
// The agent extracts the proven tool-calling pattern from msghandler into a reusable,
// testable component. It handles the complete tool loop: generating responses,
// executing tools, appending results to history, and recursing until done.
//
// # Key Features
//
//   - Stateless: No internal conversation storage, history passed by pointer
//   - Recursive tool calling: Handles multi-step tool interactions
//   - ReasoningContent preservation: DeepSeek-style reasoning preserved correctly
//   - Configurable iterations: Prevent infinite loops with max iteration limit
//   - Optional logging: Plug in any logger implementing the Logger interface
//
// # Basic Usage
//
//	agent := agent.New(llm, executor, agent.WithMaxIterations(25))
//
//	history := agent.BuildHistory("You are helpful.", "What is 2+2?", nil)
//
//	resp, err := agent.Execute(ctx, &history, tools)
//	if err != nil {
//	    // Handle error
//	}
//	fmt.Println(resp.Choices[0].Content)
//
// # With Memory
//
//	// Previous conversation from storage
//	memory := []llms.MessageContent{
//	    llms.TextParts(llms.ChatMessageTypeHuman, "Hello"),
//	    llms.TextParts(llms.ChatMessageTypeAI, "Hi there!"),
//	}
//
//	history := agent.BuildHistory("You are helpful.", "Continue our chat", memory)
//
// # With Structured User Content
//
//	userParts := []llms.ContentPart{
//	    llms.TextContent("What's in this image?"),
//	    llms.BinaryContent{Data: imageData, MIMEType: "image/png"},
//	}
//	history := agent.BuildHistoryWithParts("You are helpful.", userParts, nil)
//
// # Tool Calling Flow
//
//  1. Agent calls LLM with current history and tools
//  2. If response has tool calls:
//     - Append assistant message to history
//     - Execute each tool, append results to history
//     - Recurse with updated history
//  3. If no tool calls, return final response
//
// # History Mutation
//
// History is passed by pointer and mutated in-place. Tool call results are appended
// automatically. This allows callers to maintain conversation state:
//
//	history := agent.BuildHistory(system, user, nil)
//	resp1, _ := agent.Execute(ctx, &history, tools)
//	// history now contains tool call results
//	history = append(history, llms.TextParts(llms.ChatMessageTypeHuman, "Follow-up"))
//	resp2, _ := agent.Execute(ctx, &history, tools)
//
// # ReasoningContent
//
// DeepSeek models return ReasoningContent alongside regular content. This package
// preserves it as a separate field on MessageContent, NOT in Parts:
//
//	assistantMsg.ReasoningContent = resp.Choices[0].ReasoningContent
//
// # Error Handling
//
// Tool execution errors are appended as tool responses and the loop continues.
// This allows the LLM to recover from tool errors. The loop only stops on:
//   - ErrMaxIterationsExceeded: Too many recursive calls
//   - ErrNoContent: Empty LLM response
//   - LLM API errors
//   - Context cancellation
package agent
