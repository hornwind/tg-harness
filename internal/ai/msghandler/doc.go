// Package msghandler provides AI-powered message processing and response generation
// with advanced context injection, conversation summarization, and context compaction
// capabilities.
//
// # Core Architecture
//
// The package implements a singleton MessageHandler that provides several processing
// workflows, each living in a dedicated file:
//
//   - Immediate Response: Direct AI processing without additional context
//   - Reply Response: Enhanced processing with accumulated conversation context
//   - Accumulation Response: Summarize accumulated messages into a single reply
//   - Internal Thinking: Persist reasoning content as a system message
//   - Context Compaction: Shrink long contexts by summarizing the older portion
//
// # File Organization
//
// The package was split from a single handlers.go into focused files:
//
//   - handlers.go — singleton lifecycle (NewMessageHandler, GetMessageHandler),
//     HandleImmediateResponse, the recursive tool-call loop (toolCallHandler,
//     executeToolCalls), and CleanupAccumulation
//   - generation.go — generateOnChatWorker runs a main-turn model request
//     synchronously. generatePooled submits one model request to the shared
//     agent pool for auxiliary generation and future callers that need shared
//     pool scheduling.
//   - reply.go — HandleReplyResponse, HandleAccumulationResponse,
//     createEnhancedReplyMessage, summarizeMessages
//   - compaction.go — context compaction and archiving: filterToolCallMessages,
//     trimLeadingToolResponses, contextCompaction, archiveContextMessages,
//     CompactContextWithPinnedMemory, summarizeMessagesWithInstructions
//   - context.go — context building (buildContext), PrepareSystemPromptMsg,
//     appendWikiIndexToContext, context-length tracking (storeContextLength,
//     getStoredContextLength, parseCurrentContextLength, checkContextLength),
//     parameter scaling (calculateScaledParameters), HandleInternalThinking
//   - helpers.go — ChatMessagesToMessageContents, extractReasoningContent,
//     messageWords, updateMessageHistory, RandStringBytesMaskImprSrc
//   - doc.go — package documentation (this file)
//
// # Message Processing Workflows
//
// ## Immediate Response Workflow
//
// The HandleImmediateResponse method (handlers.go) processes messages directly
// through the AI backend without additional context injection. This is suitable for:
//
//   - Private messages where no accumulation exists
//   - Initial messages in a conversation
//   - Fallback processing when context injection fails
//
// It builds the conversation context via buildContext, appends the incoming message,
// selects the default chat backend from the registry, computes scaled parameters from
// the stored context length, and runs one model call on the chat worker. The response
// is fed through toolCallHandler, which executes any tool calls and uses the same
// generation route for retries and continuations. Model requests inherit the
// turn's context and use the registered backend's HTTP timeout. The assistant
// message (with ReasoningContent preserved) and any tool-chain messages are
// persisted to the chat bucket. checkContextLength may trigger auto-compaction
// afterwards.
//
//	// Basic immediate response
//	handler := msghandler.NewMessageHandler(repository)
//	response, err := handler.HandleImmediateResponse(ctx, chatID, carriage)
//
// ## Reply Response Workflow with Context Injection
//
// The HandleReplyResponse method (reply.go) implements a five-phase workflow that
// enhances AI responses by providing accumulated conversation context:
//
//  1. Accumulation Retrieval - Fetch accumulated messages from storage
//
//  2. AI Summarization - Generate concise summary of accumulated context
//     (for small accumulations of fewer than 5 messages, messages are concatenated
//     directly to avoid the cost of an extra LLM call)
//
//  3. Context Injection - Inject summary via the Instructions field
//
//  4. Response Generation - Delegate to HandleImmediateResponse with enhanced context
//
//  5. Cleanup - Clear accumulation to prevent memory buildup
//
//     // Enhanced reply response with context injection
//     response, err := handler.HandleReplyResponse(ctx, chatID, carriage)
//
// ## Accumulation Response Workflow
//
// The HandleAccumulationResponse method (reply.go) processes a chat's accumulated
// messages as a single summarization turn. It fetches the "accumulation" prefix
// context, clears it, summarizes the messages with the configured SummarizationPrompt,
// wraps the resulting summary in a MsgTypeSummary carriage, and delegates to
// HandleImmediateResponse. The summary carriage triggers the "summary-answering-rules"
// skill injection inside HandleImmediateResponse. Empty accumulation returns
// (nil, nil) without error.
//
//	// Process accumulated messages
//	response, err := handler.HandleAccumulationResponse(ctx, chatID)
//
// ## Internal Thinking Workflow
//
// The HandleInternalThinking method (context.go) persists reasoning or
// "internal thinking" content supplied in the carriage as part of the conversation
// history. It rewrites the message Role to "system" (so the reasoning is visible to
// the model as a system message but not echoed as user content), skips empty text,
// and stores the message in the chat bucket via StoreMessages. The method is used to
// surface a model's thinking trace back into context for later turns.
//
//	// Persist a reasoning trace into the chat context
//	err := handler.HandleInternalThinking(ctx, chatID, carriage)
//
// ## Context Compaction Workflow
//
// When a conversation grows too long, the package summarizes the older portion to
// keep the working context small. Compaction lives in compaction.go and is driven by
// the following package-level constants (defined in handlers.go):
//
//   - autoCompactTriggerPercentage = 55  (fraction of the backend's max context length)
//   - autoCompactPercentage        = 75  (fraction of the current context that gets summarized)
//   - compactionPercentage         = 82  (used by CompactContextWithPinnedMemory)
//
// Auto-compaction is triggered by checkContextLength (context.go), which is invoked
// from HandleImmediateResponse after every generation. When the reported TotalTokens
// exceed 55% of the configured backend context length, it calls contextCompaction
// with a 75% percentage. The contextCompaction method:
//
//  1. Reads any prior compacted summary (compacted_context key) and prepends it
//     to the current context.
//  2. Splits the combined slice: the first 75% (the "head") is summarized and
//     written back to compacted_context; the remaining 25% (the "tail") becomes
//     the new active context after trimLeadingToolResponses strips any orphaned
//     tool responses from its start.
//  3. Reloads skills and agents from disk, injects persisted skills and a skills
//     system_reminder into the fresh context, and stores it via
//     StoreAndSwitchContext.
//  4. Archives the unfiltered head to a JSONL file under
//     ./archive/context_<chatID>/ via archiveContextMessages.
//  5. Resets the stored context length to 512 tokens (baseline estimate) and
//     clears the loaded_skills marker.
//  6. Fires the wiki pipeline asynchronously when ChatWiki auto-compile is enabled.
//
// filterToolCallMessages and trimLeadingToolResponses (compaction.go) prepare
// messages for compaction: filterToolCallMessages drops tool-role messages and
// messages carrying ToolCalls so incomplete tool-call sequences are never sent to
// the summarizer; trimLeadingToolResponses removes leading tool messages from the
// kept tail to prevent LLM API errors caused by orphaned tool responses.
//
// CompactContextWithPinnedMemory is the tool-facing entry point. It stores the
// supplied memory string under the pinned_memory key (which buildContext reads and
// injects into every subsequent system prompt as <pinned_memory>), then invokes
// contextCompaction with compactionPercentage (82%). summarizeMessagesWithInstructions
// is a variant of summarizeMessages that appends caller-supplied instructions to the
// base SummarizationPrompt so the summarizer can focus on specific aspects of the
// conversation (for example, "preserve technical decisions").
//
//	// Tool-initiated compaction with a pinned memory slot
//	err := handler.CompactContextWithPinnedMemory(ctx, chatID, "remember the API key")
//
// # Context Injection Pattern
//
// The package uses a context injection pattern where accumulated conversation
// context is provided to the AI alongside the current message. This is implemented
// by injecting context into the Instructions field of the message:
//
//	Instructions format: "Context: <ai_summary>\n\nOriginal message: <user_text>"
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
//   - Uses a 480-second timeout for the reply response workflow (reply.go); other
//     workflows inherit cancellation and deadlines from the caller-supplied context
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
// function correctly. Compaction thresholds are fixed package-level constants; the
// SummarizationPrompt, ContextCompactionPrompt, MainSystemPromptFilePath,
// ExampleDialogue, and ChatWiki settings come from the global config.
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
