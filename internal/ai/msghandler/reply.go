package msghandler

import (
	"context"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/notifier"
	"github.com/hornwind/tg-harness/internal/ai/steering"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendmessage"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendsticker"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

var (
	// replyMessageTimeout is the maximum duration for AI operations.
	replyMessageTimeout = 100 * time.Minute
)

// imageGenerationToolName is excluded from summarization helper schemas:
// summarization must never start a billed image generation.
const imageGenerationToolName = "image_generation"

// HandleReplyResponse processes reply messages with AI-powered context injection and summarization.
//
// This function implements the core reply message workflow that enhances AI responses by
// providing accumulated conversation context. The workflow consists of four main phases:
// 1) Accumulation Retrieval - fetch accumulated messages from storage
// 2) AI Summarization - generate concise summary of accumulated context
// 3) Context Injection - inject summary into the message via Instructions field
// 4) Response Generation - delegate to immediate response handler with enhanced context
// 5) Cleanup - clear accumulated messages to prevent memory buildup
//
// Parameters:
//   - ctx: Context for operation cancellation and timeout handling
//   - chatID: Unique identifier for the chat
//   - carriage: Message carriage containing the original reply message
//
// Returns:
//   - *models.Carriage: Enhanced response carriage with AI-generated reply
//   - error: Error if response generation fails (after fallback attempts)
//
// Graceful Fallback Strategy:
// The function implements fallback mechanisms to ensure reliability:
//   - Storage failures before consumption fall back to immediate response (no context)
//   - Empty accumulation falls back to immediate response (no context needed)
//   - Once consumption begins, failures return their error: the consumed
//     records and the acknowledgment intent stay durable for the retry, and
//     no fallback generation runs for a failed consuming turn
//
// Performance Considerations:
// - Uses 120-second timeout for AI operations to prevent hanging
// - All cleanup operations are non-blocking and error-tolerant
// - Context injection preserves original message metadata and structure
func (mh *MessageHandler) HandleReplyResponse(ctx context.Context, chatID int64, carriage *models.Carriage) (*models.Carriage, error) {
	ctx, poll := steering.Consume(ctx)
	ctx, sender := sendmessage.Consume(ctx)
	ctx, stickerSender := sendsticker.Consume(ctx)
	log.WithString("chatID", strconv.FormatInt(chatID, 10)).
		WithString("operation", "HandleReplyResponse").
		Info("Processing reply response")

	notifier := notifier.GetNotifier()
	notifier.Notify(chatID)
	// Phase 1: Timeout Setup - Create timeout context for AI operations
	// This ensures the entire workflow completes within reasonable time
	ctxWithTimeout, cancel := context.WithTimeout(ctx, replyMessageTimeout)
	defer cancel()

	// Phase 2: Storage Access - Get context bucket for this chat
	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
	if err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Error("Failed to get context bucket, falling back to immediate response")
		// Fallback: Handle message without context injection
		return mh.HandleImmediateResponse(sendsticker.Bind(sendmessage.Bind(steering.Bind(ctx, poll), sender), stickerSender), chatID, carriage)
	}

	// Validate context bucket before attempting operations
	if ctxBkt == nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			Error("Context bucket is nil, falling back to immediate response")
		// Fallback: Handle message without context injection
		return mh.HandleImmediateResponse(sendsticker.Bind(sendmessage.Bind(steering.Bind(ctx, poll), sender), stickerSender), chatID, carriage)
	}

	// Phase 3: Recovery guard and identity-bearing snapshot. A leftover
	// intent from an earlier turn is completed or validated before this
	// turn consumes anything; every recovery error blocks the snapshot.
	ackStore, err := accumulationAckCapability(ctxBkt)
	if err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Error("Context bucket lacks accumulation ack capability")
		return nil, err
	}
	if err := recoverAckIntent(ctxWithTimeout, chatID, ackStore); err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Error("Failed to recover accumulation ack intent")
		return nil, err
	}

	keyed, err := ackStore.GetCurrentContextWithNormalizedTimestamps("accumulation", time.Now())
	if err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Error("Failed to get accumulation context, falling back to immediate response")
		// Fallback: Handle message without accumulated context
		return mh.HandleImmediateResponse(sendsticker.Bind(sendmessage.Bind(steering.Bind(ctx, poll), sender), stickerSender), chatID, carriage)
	}

	// Handle empty accumulation gracefully - no context available to inject.
	// Nothing is consumed, so no intent is written.
	if len(keyed) == 0 {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			Debug("Accumulation context empty, falling back to immediate response")
		// Fallback: Handle message directly (no context needed)
		return mh.HandleImmediateResponse(sendsticker.Bind(sendmessage.Bind(steering.Bind(ctx, poll), sender), stickerSender), chatID, carriage)
	}

	accumulated := make([]*models.Message, 0, len(keyed))
	identities := make([]bboltstor.RecordIdentity, 0, len(keyed))
	for _, km := range keyed {
		accumulated = append(accumulated, km.Msg)
		identities = append(identities, km.Identity)
	}

	log.WithString("chatID", strconv.FormatInt(chatID, 10)).
		WithInt("accumulatedCount", len(accumulated)).
		Debug("Starting summarization process")

	// The consuming turn starts here: the intent is durable before any
	// summarization or generation, so a failure leaves recoverable records
	// instead of destroying them up front. From here on, failures return
	// their error - no fallback generation for a failed consuming turn.
	if err := writeAckIntent(ackStore, identities, ackStageGenerating); err != nil {
		return nil, fmt.Errorf("failed to persist accumulation ack intent for chat %d: %w", chatID, err)
	}

	ctx = context.WithValue(ctx, accumulationOwnerKey{}, true)

	// Phase 4: Context Processing - Generate summary of accumulated context
	// Optimization: For small accumulations (< 5 messages), build summary directly
	// to avoid costly AI summarization. For larger accumulations, use AI summarization.
	var summary string
	if len(accumulated) < 5 {
		// Fast path: Build summary directly for small accumulations
		var builder strings.Builder
		for _, msg := range accumulated {
			fmt.Fprintf(&builder, "%s\n", msg.StringForSummarization())
		}
		summary = builder.String()
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithInt("accumulatedCount", len(accumulated)).
			Debug("Using direct message concatenation (small accumulation)")
	} else {
		// Slow path: Use AI summarization for larger accumulations
		summarizationPrompt := config.GetConfig().SummarizationPrompt
		summary, err = mh.summarizeMessages(ctxWithTimeout, chatID, summarizationPrompt, accumulated)
		if err != nil {
			log.WithString("chatID", strconv.FormatInt(chatID, 10)).
				WithError(err).
				Warn("Summarization failed")
			// Records and the generating intent stay for the retry.
			return nil, err
		}
	}

	log.WithString("chatID", strconv.FormatInt(chatID, 10)).
		WithInt("summaryLength", len(summary)).
		Debug("Successfully generated summary for context injection")

	// Phase 5: Context Injection - Create enhanced message with injected context
	enhancedMsg, err := mh.createEnhancedReplyMessage(carriage.Msg, summary)
	if err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Error("Failed to create enhanced reply message")
		return nil, err
	}

	// Create enhanced carriage preserving all original metadata
	// This ensures message routing and delivery remain intact
	enhancedCarriage := &models.Carriage{
		ReplyTo:   carriage.ReplyTo,
		MsgType:   models.MsgTypeReply,
		ChatID:    carriage.ChatID,    // Preserve chat identifier
		Recipient: carriage.Recipient, // Preserve delivery target
		Msg:       enhancedMsg,        // Use enhanced message with context
	}

	log.WithString("chatID", strconv.FormatInt(chatID, 10)).
		Info("Calling HandleImmediateResponse with context injection")

	// Phase 6: Response Generation - Delegate to existing immediate response handler
	// This reuses the established AI processing pipeline with the enhanced message
	answerCarriage, err := mh.HandleImmediateResponse(sendsticker.Bind(sendmessage.Bind(steering.Bind(ctx, poll), sender), stickerSender), chatID, enhancedCarriage)
	if err != nil {
		// This is a critical failure - even immediate response failed
		return nil, err
	}

	// The enhanced turn's history is committed: acknowledge the consumed
	// records now, never before. The answer is held until the bounded,
	// idempotent acknowledgment completes or the context cancels.
	if err := finalizeAccumulationAck(ctxWithTimeout, chatID, ackStore, identities); err != nil {
		return nil, err
	}

	return answerCarriage, nil
}

func (mh *MessageHandler) HandleAccumulationResponse(ctx context.Context, chatID int64) (*models.Carriage, error) {
	bucketName := strconv.FormatInt(chatID, 10)
	notifier := notifier.GetNotifier()
	notifier.Notify(chatID)
	ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
	if err != nil {
		return nil, err
	}
	// Validate context bucket before attempting operations
	if ctxBkt == nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			Error("Context bucket is nil")
		return nil, err
	}
	// Recovery guard and identity-bearing snapshot: a leftover intent from
	// an earlier turn is completed or validated before this turn consumes
	// anything; every recovery error blocks the snapshot.
	ackStore, err := accumulationAckCapability(ctxBkt)
	if err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Error("Context bucket lacks accumulation ack capability")
		return nil, err
	}
	if err := recoverAckIntent(ctx, chatID, ackStore); err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Error("Failed to recover accumulation ack intent")
		return nil, err
	}

	keyed, err := ackStore.GetCurrentContextWithNormalizedTimestamps("accumulation", time.Now())
	if err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Error("Failed to get accumulation context")
		return nil, err
	}

	// Handle empty accumulation gracefully - no context available to inject.
	// Nothing is consumed, so no intent is written.
	if len(keyed) == 0 {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			Warn("Accumulation context empty")
		return nil, nil //nolint:nilnil // empty accumulation means nothing to inject, not a failure
	}

	accumulated := make([]*models.Message, 0, len(keyed))
	identities := make([]bboltstor.RecordIdentity, 0, len(keyed))
	for _, km := range keyed {
		accumulated = append(accumulated, km.Msg)
		identities = append(identities, km.Identity)
	}

	// The consuming turn starts here: the intent is durable before any
	// summarization or generation, so a failure leaves recoverable records
	// instead of destroying them up front.
	if err := writeAckIntent(ackStore, identities, ackStageGenerating); err != nil {
		return nil, fmt.Errorf("failed to persist accumulation ack intent for chat %d: %w", chatID, err)
	}

	// Generate concise summary of accumulated context
	summarizationPrompt := config.GetConfig().SummarizationPrompt
	summary, err := mh.summarizeMessages(ctx, chatID, summarizationPrompt, accumulated)
	if err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Warn("Summarization failed")
		// Records and the generating intent stay for the retry.
		return nil, err
	}

	sumCarriage := &models.Carriage{
		ChatID:  chatID,
		MsgType: models.MsgTypeSummary,
		Msg:     models.NewMessage(true, 0, "", "user", summary, config.GetConfig().CooldownAnswerPrompt, ""),
	}

	answerCarriage, err := mh.HandleImmediateResponse(ctx, chatID, sumCarriage)
	if err != nil {
		return nil, err
	}

	// The summary turn's history is committed: advance the intent to
	// committed and acknowledge exactly the consumed records. The completed
	// answer is held until the bounded, idempotent acknowledgment completes
	// or the context cancels; a committed turn is never regenerated.
	if err := finalizeAccumulationAck(ctx, chatID, ackStore, identities); err != nil {
		return nil, err
	}

	return answerCarriage, nil
}

// createEnhancedReplyMessage creates a new message with AI-generated context injected into the instructions field.
//
// This function implements the context injection pattern where accumulated conversation context
// is provided to the AI alongside the original message. The context is injected via the
// Instructions field, allowing the AI to understand the broader conversation history when
// generating a response.
//
// Parameters:
//   - originalMsg: The original user message that triggered the reply
//   - summary: AI-generated summary of accumulated conversation context
//
// Returns:
//   - *models.Message: Enhanced message with context in Instructions field
//   - error: Error if original message is nil
//
// Context Injection Strategy:
// The function uses a structured format: "Context: <summary>\n\nOriginal message: <text>"
// This provides clear separation between accumulated context and the immediate message,
// enabling the AI to distinguish between historical context and current input.
//
// Error Handling:
// - Returns original message unchanged if summary is empty (no-op case)
// - Returns error if original message is nil (invalid input case)
func (mh *MessageHandler) createEnhancedReplyMessage(originalMsg *models.Message, summary string) (*models.Message, error) {
	if originalMsg == nil {
		return nil, fmt.Errorf("original message cannot be nil")
	}

	// Handle empty summary case - no context to inject, return original message
	// This is a graceful no-op that maintains the original flow when no context is available
	if summary == "" {
		log.Warn("Empty summary provided for context injection")
		return originalMsg, nil
	}

	// Create enhanced instructions with structured context and original message
	// The two-section format helps AI distinguish between historical context and current input
	enhancedInstructions := fmt.Sprintf("Context: %s\n\nOriginal message: %s", summary, originalMsg.Text)

	// Create new message preserving all original fields while adding context via Instructions
	// The Instructions field is used as the context injection mechanism
	enhancedMsg := models.NewMessage(
		false,
		originalMsg.ID,         // Preserve original message ID
		originalMsg.Username,   // Preserve original username
		originalMsg.Role,       // Preserve original role (typically "user")
		originalMsg.Text,       // Preserve original message text
		enhancedInstructions,   // Inject context via Instructions field
		originalMsg.RelatedMsg, // Preserve related message references
	)

	// add timestamp from original message
	enhancedMsg.Timestamp = originalMsg.Timestamp

	// Log context injection for debugging and monitoring
	log.WithString("username", originalMsg.Username).
		WithInt("summaryLength", len(summary)).
		WithInt("originalTextLength", len(originalMsg.Text)).
		Debug("Created enhanced reply message with context injection")

	return enhancedMsg, nil
}

// summarizeMessages generates AI-powered summaries of accumulated conversation messages.
//
// This function implements the summarization phase of the reply message workflow. It takes
// accumulated messages from the conversation, concatenates them with user context, and uses
// an AI backend with tool support to generate a concise summary that can be injected into
// the reply message.
//
// Parameters:
//   - ctx: Context for operation cancellation and timeout handling
//   - chatID: Unique identifier for the chat (used for logging)
//   - accumulated: Slice of accumulated messages to be summarized
//
// Returns:
//   - string: AI-generated summary of the conversation
//   - error: Error if AI backend is unavailable or summarization fails
//
// Summarization Strategy:
// 1. Build temporary history with system prompt from SummarizationPrompt config
// 2. Build conversation data using strings.Builder for efficient concatenation
// 3. Pass the built conversation data as the next user message
// 4. Use GenerateContent with tools (same pattern as HandleImmediateResponse)
// 5. Handle tool calls if present in the response
//
// Performance Considerations:
// - Uses strings.Builder for efficient concatenation of multiple messages
// - Supports tool calling during summarization for enhanced context understanding
// - Should be called with appropriate timeout context to prevent hanging
func (mh *MessageHandler) summarizeMessages(ctx context.Context, chatID int64, prompt string, accumulated []*models.Message) (string, error) {
	if len(accumulated) == 0 {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			Debug("No messages to summarize")
		return "", nil
	}
	log.WithString("chatID", strconv.FormatInt(chatID, 10)).
		WithString("operation", "summarizeMessages").
		Debug("Starting message summarization")

	// Retrieve the summarization AI backend from the global registry
	backend, err := core.GetBackendRegistry().GetBackendByPurpose(models.ModelPurposeSummarization)
	if err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Error("Failed to get summarization AI backend")
		return "", fmt.Errorf("failed to get AI backend: %w", err)
	}
	llm := backend.GetLLM()
	if llm == nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			Error("AI backend is nil")
		return "", fmt.Errorf("AI backend is nil")
	}

	// The summarization loop is its own execution on its own backend: bind
	// a fresh tracker from this backend's capacity so helper usage and its
	// watermark stay separate from every conversation's state. When called
	// from the reply or accumulation flows no tracker exists yet, so this
	// is an independent binding; when called from compaction flows an
	// outer binding is live and this fresh binding shadows it for the
	// helper's scope only. A backend without a configured capacity
	// silently disables percentage checking while the status tool stays
	// callable.
	ctx = contextstatus.Bind(ctx, contextstatus.New(int64(backend.GetContextLength()), contextstatus.InjectOn))

	// Build temporary history with system prompt from config
	// summarizationPrompt := config.GetConfig().SummarizationPrompt
	msgs := []llms.MessageContent{
		{
			Role: llms.ChatMessageTypeSystem,
			Parts: []llms.ContentPart{
				llms.TextPart(prompt),
			},
		},
	}

	// Efficiently concatenate message texts with usernames for context preservation
	// Using strings.Builder for optimal performance with multiple concatenations
	var builder strings.Builder
	for _, msg := range accumulated {
		fmt.Fprintf(&builder, "%s\n", msg.StringForSummarization())
	}
	conversationText := builder.String()

	log.WithString("chatID", strconv.FormatInt(chatID, 10)).
		WithInt("messageCount", len(accumulated)).
		Debug("Concatenated messages for summarization")

	// Add the conversation as a user message
	msgs = append(msgs, llms.MessageContent{
		Role: llms.ChatMessageTypeHuman,
		Parts: []llms.ContentPart{
			llms.TextPart(conversationText),
		},
	})

	log.WithString("chatID", strconv.FormatInt(chatID, 10)).
		WithString("operation", "summarizeMessages").
		Debug("Built message history for summarization")

	// Get tools from tool executor (only thinking tools for summarization)
	var toolsList []llms.Tool
	if mh.toolExecutor != nil {
		toolsList = mh.toolExecutor.GetToolSchemas(tools.WithoutTools(sendmessage.Name, sendsticker.Name, imageGenerationToolName))
		log.WithInt("toolsCount", len(toolsList)).Debug("Loaded thinking tools from executor for summarization")
	} else {
		toolsList = make([]llms.Tool, 0)
		log.Warn("No tool executor available for summarization, using empty tool list")
	}

	// Generate summary using GenerateContent with tools.
	// Summarization tokens are NOT recorded as chat-scoped tokens, so
	// recordTokens is false; only latency is observed.
	backendName := backend.GetName()
	if backendName == "" {
		backendName = "unknown"
		log.WithString("component", "metrics").
			WithString("backend", backendName).
			Warn("backend name empty; falling back to unknown")
	}
	resp0, err := trackLLMCall(chatID, backendName, false, func() (*llms.ContentResponse, error) {
		return llm.GenerateContent(
			ctx,
			msgs,
			llms.WithTemperature(
				float64(backend.GetTemperature())),
			llms.WithTools(toolsList),
			llms.WithThinkingBudget(65536),
			llms.WithReturnThinking(true),
			llms.WithThinkingMode(backend.GetThinkingMode()),
		)
	})
	if err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Error("Failed to generate AI summary")
		return "", fmt.Errorf("failed to generate summary: %w", err)
	}

	// Handle tool calls if present (same pattern as HandleImmediateResponse)
	historyptr := &msgs
	// Use fixed backend parameters for summarization (not context-scaled)
	summarizationParams := core.ScaledParameters{
		Temperature:      float64(backend.GetTemperature()),
		TopP:             float64(backend.GetTopP()),
		FrequencyPenalty: float64(backend.GetFrequencyPenalty()),
		PresencePenalty:  float64(backend.GetPresencePenalty()),
	}
	resp, err := mh.toolCallHandler(ctx, chatID, backend, historyptr, &toolsList, resp0, summarizationParams, false, nil)
	if err != nil {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			WithError(err).
			Error("Summarization toolCallHandler failed")
		return "", fmt.Errorf("process failed in toolCallHandler during summarization: %w", err)
	}

	// Extract the summary content
	summary := resp.Choices[0].Content
	if strings.TrimSpace(summary) == "" {
		log.WithString("chatID", strconv.FormatInt(chatID, 10)).
			Warn("LLM returned empty summary during summarization")
		return "", fmt.Errorf("LLM returned empty summary")
	}

	log.WithString("chatID", strconv.FormatInt(chatID, 10)).
		WithInt("summaryLength", len(summary)).
		Debug("Generated AI summary")
	return summary, nil
}
