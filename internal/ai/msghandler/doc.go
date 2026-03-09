// Package msghandler provides AI-powered message processing and response generation
// with advanced context injection and conversation summarization capabilities.
//
// # Core Architecture
//
// The package implements a singleton MessageHandler that provides two main processing
// workflows:
//
//   - Immediate Response: Direct AI processing without additional context
//   - Reply Response: Enhanced processing with accumulated conversation context
//
// # Message Processing Workflows
//
// ## Immediate Response Workflow
//
// The HandleImmediateResponse method processes messages directly through the AI
// backend without additional context injection. This is suitable for:
//
//   - Private messages where no accumulation exists
//   - Initial messages in a conversation
//   - Fallback processing when context injection fails
//
//   // Basic immediate response
//   handler := msghandler.NewMessageHandler(repository)
//   response, err := handler.HandleImmediateResponse(ctx, chatID, carriage)
//
// ## Reply Response Workflow with Context Injection
//
// The HandleReplyResponse method implements a sophisticated workflow that enhances
// AI responses by providing accumulated conversation context. The workflow consists
// of five phases:
//
//   1. Accumulation Retrieval - Fetch accumulated messages from storage
//   2. AI Summarization - Generate concise summary of accumulated context
//   3. Context Injection - Inject summary via the Instructions field
//   4. Response Generation - Delegate to immediate response with enhanced context
//   5. Cleanup - Clear accumulation to prevent memory buildup
//
//   // Enhanced reply response with context injection
//   response, err := handler.HandleReplyResponse(ctx, chatID, carriage)
//
// # Context Injection Pattern
//
// The package uses a context injection pattern where accumulated conversation
// context is provided to the AI alongside the current message. This is implemented
// by injecting context into the Instructions field of the message:
//
//   Instructions format: "Context: <ai_summary>\n\nOriginal message: <user_text>"
//
// This enables the AI to understand both the historical conversation context and
// the immediate user input, providing more relevant and contextual responses.
//
// # Graceful Fallback Strategy
//
// The reply response workflow implements multiple fallback mechanisms to ensure
// system reliability:
//
//   - Storage failures → Immediate response without context
//   - Empty accumulation → Immediate response (no context needed)
//   - Summarization failures → Immediate response with original message
//   - Context injection failures → Immediate response with original message
//
// This ensures that even if advanced context injection fails, the system continues
// to provide basic AI responses.
//
// # Integration with Consumer System
//
// The package integrates with the consumer system (internal/ai/worker) where
// message type determines the processing workflow:
//
//   - "private" messages → HandleImmediateResponse
//   - "reply" messages → HandleReplyResponse with fallback
//   - "mention" messages → HandleReplyResponse with fallback
//   - other types → Accumulation for future processing
//
// # Error Handling and Logging
//
// The package uses structured logging with Uber Zap and provides comprehensive
// error handling at each phase of the processing workflow. All errors are logged
// with appropriate context (chatID, operation, etc.) for debugging and monitoring.
//
// # Performance Considerations
//
//   - Uses 120-second timeout for all AI operations
//   - Implements efficient string concatenation with strings.Builder
//   - Non-blocking cleanup operations that don't affect response flow
//   - Context cancellation support for graceful shutdown
//
// # Thread Safety
//
// The MessageHandler uses a singleton pattern and is thread-safe for concurrent
// use across multiple goroutines. All storage operations are protected by the
// underlying repository implementation.
//
// # Configuration
//
// The package requires proper AI backend configuration through the backend registry
// (internal/ai/core). The default backend must be configured for AI operations to
// function correctly.
//
// # Usage Example
//
//	// Initialize message handler with repository
//	handler := msghandler.NewMessageHandler(repository)
//
//	// Process different message types
//	switch message.Type {
//	case "private":
//		response, err := handler.HandleImmediateResponse(ctx, chatID, carriage)
//	case "reply", "mention":
//		response, err := handler.HandleReplyResponse(ctx, chatID, carriage)
//	default:
//		// Message will be accumulated for future processing
//	}
package msghandler