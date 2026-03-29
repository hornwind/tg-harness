package msghandler_test

import (
	"context"
	"fmt"
	"log"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/msghandler"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
)

// ExampleMessageHandler demonstrates basic usage patterns for the MessageHandler.
//
// This example shows how to:
//   1. Initialize the message handler with a repository
//   2. Process different message types using appropriate workflows
//   3. Handle errors gracefully with fallback strategies
//   4. Use context for timeout and cancellation control
func ExampleMessageHandler() {
	// Initialize repository (example with BoltDB)
	repo, err := bboltstor.OpenOrCreateRepository("chat_data.db", "contexts")
	if err != nil {
		log.Fatalf("Failed to initialize repository: %v", err)
	}
	defer repo.Close()

	// Initialize message handler (singleton pattern)
	handler := msghandler.NewMessageHandler(repo)

	// Example chat ID and context
	chatID := int64(12345)
	ctx := context.Background()

	// Example 1: Handle private message with immediate response
	privateMsg := &models.Message{
		ID:       1,
		Username: "user1",
		Role:     "user",
		Text:     "Hello, how can you help me?",
	}

	privateCarriage := &models.Carriage{
		MsgType:   models.MsgTypePrivate,
		ChatID:    chatID,
		Recipient: "user1",
		Msg:       privateMsg,
	}

	fmt.Println("Processing private message...")
	response, err := handler.HandleImmediateResponse(ctx, chatID, privateCarriage)
	if err != nil {
		fmt.Printf("Error processing private message: %v\n", err)
		return
	}

	fmt.Printf("Private message response: %s\n", response.Msg.Text)

	// Example 2: Handle reply message with context injection
	replyMsg := &models.Message{
		ID:       2,
		Username: "user2",
		Role:     "user",
		Text:     "Can you summarize our conversation?",
	}

	replyCarriage := &models.Carriage{
		MsgType:   models.MsgTypeReply,
		ChatID:    chatID,
		Recipient: "user2",
		Msg:       replyMsg,
	}

	fmt.Println("Processing reply message with context injection...")
	response, err = handler.HandleReplyResponse(ctx, chatID, replyCarriage)
	if err != nil {
		fmt.Printf("Error processing reply message: %v\n", err)
		return
	}

	fmt.Printf("Reply message response: %s\n", response.Msg.Text)
}

// ExampleMessageHandler_timeout demonstrates context usage for timeout control.
//
// This example shows how to:
//   1. Use context with timeout for AI operations
//   2. Implement graceful cancellation handling
//   3. Handle context timeout scenarios
//
// Note: Renamed from ExampleMessageHandlerWithTimeout to avoid compilation errors
// since MessageHandlerWithTimeout is not an exported function.
func ExampleMessageHandler_timeout() {
	repo, err := bboltstor.OpenOrCreateRepository("chat_data.db", "contexts")
	if err != nil {
		log.Fatalf("Failed to initialize repository: %v", err)
	}
	defer repo.Close()

	handler := msghandler.NewMessageHandler(repo)

	// Create context with 30-second timeout
	ctx, cancel := context.WithTimeout(context.Background(), 30*time.Second)
	defer cancel()

	chatID := int64(12345)
	msg := &models.Message{
		ID:       3,
		Username: "user3",
		Role:     "user",
		Text:     "Tell me about your capabilities",
	}

	carriage := &models.Carriage{
		MsgType:   models.MsgTypeReply,
		ChatID:    chatID,
		Recipient: "user3",
		Msg:       msg,
	}

	fmt.Println("Processing message with timeout...")
	response, err := handler.HandleReplyResponse(ctx, chatID, carriage)
	if err != nil {
		if ctx.Err() == context.DeadlineExceeded {
			fmt.Println("Request timed out after 30 seconds")
		} else {
			fmt.Printf("Error processing message: %v\n", err)
		}
		return
	}

	fmt.Printf("Response received: %s\n", response.Msg.Text)
}

// ExampleMessageHandler_errors demonstrates comprehensive error handling patterns.
//
// This example shows how to:
//   1. Handle different types of processing errors
//   2. Implement fallback strategies
//   3. Log errors appropriately
//   4. Continue processing despite individual failures
//
// Note: Renamed from ExampleErrorHandling to avoid compilation errors
// since ErrorHandling is not an exported function.
func ExampleMessageHandler_errors() {
	repo, err := bboltstor.OpenOrCreateRepository("chat_data.db", "contexts")
	if err != nil {
		log.Fatalf("Failed to initialize repository: %v", err)
	}
	defer repo.Close()

	handler := msghandler.NewMessageHandler(repo)

	ctx := context.Background()
	chatID := int64(12345)

	// Process multiple messages with error handling
	messages := []struct {
		name    string
		msg     *models.Message
		msgType models.MsgType
	}{
		{
			name: "private message",
			msg: &models.Message{
				ID:       4,
				Username: "user1",
				Role:     "user",
				Text:     "Help me with something",
			},
			msgType: models.MsgTypePrivate,
		},
		{
			name: "reply message",
			msg: &models.Message{
				ID:       5,
				Username: "user2",
				Role:     "user",
				Text:     "What were we discussing?",
			},
			msgType: models.MsgTypeReply,
		},
		{
			name: "mention message",
			msg: &models.Message{
				ID:       6,
				Username: "user3",
				Role:     "user",
				Text:     "@bot can you help?",
			},
			msgType: models.MsgTypeMention,
		},
	}

	for _, tc := range messages {
		fmt.Printf("\nProcessing %s...\n", tc.name)

		carriage := &models.Carriage{
			MsgType:   tc.msgType,
			ChatID:    chatID,
			Recipient: tc.msg.Username,
			Msg:       tc.msg,
		}

		var response *models.Carriage
		var err error

		// Choose processing method based on message type
		switch tc.msgType {
		case models.MsgTypePrivate:
			response, err = handler.HandleImmediateResponse(ctx, chatID, carriage)
		case models.MsgTypeReply, models.MsgTypeMention:
			response, err = handler.HandleReplyResponse(ctx, chatID, carriage)
		default:
			fmt.Printf("Unknown message type: %s\n", tc.msgType)
			continue
		}

		// Handle errors with appropriate fallbacks
		if err != nil {
			fmt.Printf("Error processing %s: %v\n", tc.name, err)

			// For reply/mention types, try fallback to immediate response
			if tc.msgType == models.MsgTypeReply || tc.msgType == models.MsgTypeMention {
				fmt.Printf("Attempting fallback to immediate response...\n")
				response, err = handler.HandleImmediateResponse(ctx, chatID, carriage)
				if err != nil {
					fmt.Printf("Fallback also failed: %v\n", err)
					continue
				}
				fmt.Printf("Fallback successful\n")
			} else {
				continue
			}
		}

		if response != nil && response.Msg != nil {
			fmt.Printf("Response: %s\n", response.Msg.Text)
		}
	}
}

// ExampleMessageHandler_consumerIntegration demonstrates integration with the consumer system.
//
// This example shows how the message handler integrates with the consumer
// workflow and message routing patterns.
//
// Note: Renamed from ExampleConsumerIntegration to avoid compilation errors
// since ConsumerIntegration is not an exported type.
func ExampleMessageHandler_consumerIntegration() {
	fmt.Print(`
Consumer Integration Pattern:

The message handler integrates with the consumer system (internal/ai/worker)
through the messageRuler function which routes messages based on type:

1. Private messages → HandleImmediateResponse
   - Direct AI processing without context injection
   - Used for one-on-one conversations

2. Reply messages → HandleReplyResponse with fallback
   - Context injection with accumulated conversation summary
   - Falls back to immediate response if context injection fails

3. Mention messages → HandleReplyResponse with fallback
   - Same workflow as reply messages
   - Context injection provides conversation history

4. Other message types → Accumulation
   - Stored in accumulation bucket for future processing
   - Used when the next reply/mention arrives

Error Handling:
- All processing errors are logged but don't stop the consumer
- Reply/mention processing includes automatic fallback to immediate response
- This ensures system availability even when advanced features fail

Performance:
- 120-second timeout for all AI operations
- Non-blocking cleanup operations
- Context cancellation support for graceful shutdown

Example consumer flow:
1. Message arrives in queue
2. messageRuler routes based on MsgType
3. Appropriate handler method is called
4. Response is queued for delivery
5. Cleanup operations run asynchronously
`)
}

// ExampleMessageHandler_bestPractices demonstrates recommended usage patterns and best practices.
//
// This example shows:
//   1. Proper context usage
//   2. Resource management
//   3. Error handling patterns
//   4. Performance considerations
//
// Note: Renamed from ExampleBestPractices to avoid compilation errors
// since BestPractices is not an exported type.
func ExampleMessageHandler_bestPractices() {
	fmt.Print(`
Best Practices for Message Handler Usage:

1. Context Management:
   - Always use context with appropriate timeouts for AI operations
   - Handle context cancellation gracefully
   - Use context.Background() only for short-lived operations

2. Error Handling:
   - Always check for errors and implement fallbacks
   - Log errors with appropriate context (chatID, operation)
   - Continue processing despite individual message failures

3. Resource Management:
   - Close repository connections when done
   - Use singleton pattern for MessageHandler instances
   - Defer cleanup operations to ensure they run

4. Performance:
   - Use appropriate timeouts (30-120 seconds for AI operations)
   - Avoid blocking operations in the main consumer loop
   - Implement graceful degradation for high-load scenarios

5. Message Type Handling:
   - Use HandleImmediateResponse for private messages
   - Use HandleReplyResponse for reply/mention messages
   - Implement fallback strategies for reply/mention processing

6. Monitoring:
   - Monitor fallback rates to detect AI backend issues
   - Track processing times for performance optimization
   - Log operation details for debugging and auditing

7. Testing:
   - Test both success and failure scenarios
   - Mock AI backends for unit testing
   - Test timeout and cancellation behavior
`)
}