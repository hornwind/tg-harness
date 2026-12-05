package tgrouter

import (
	"context"
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// QueueIntegration handles integration between TGRouter and QueuePool
type QueueIntegration struct {
	queuePool *queuepool.QueuePool
	// sendFunc, when non-nil, overrides the production Offer path. It is a
	// test seam (TASK-006) so the intake handler can be tested without the
	// global queuepool singleton. Production leaves it nil.
	sendFunc func(context.Context, *models.Carriage) error
}

// NewQueueIntegration creates a new queue integration instance
func NewQueueIntegration() *QueueIntegration {
	return &QueueIntegration{
		queuePool: queuepool.GetQueuePool(),
	}
}

// SendMessageToQueue sends a message to the appropriate chat queue. The
// queue Offer is an immediate, non-blocking operation: ctx is checked once up
// front so an intake crossing a shutdown boundary fails instead of enqueueing
// into a tearing-down queue; it does not cancel an in-flight offer.
func (qi *QueueIntegration) SendMessageToQueue(ctx context.Context, carriage *models.Carriage) error {
	if carriage == nil {
		return fmt.Errorf("carriage cannot be nil")
	}
	if err := ctx.Err(); err != nil {
		return fmt.Errorf("queue send skipped, context done for chat %d: %w", carriage.ChatID, err)
	}
	if qi.sendFunc != nil {
		return qi.sendFunc(ctx, carriage)
	}

	// Get or create chat queue
	chatQueue := qi.queuePool.GetChatQueue(carriage.ChatID)
	if chatQueue == nil {
		return fmt.Errorf("failed to get or create chat queue for chat ID %d", carriage.ChatID)
	}

	// Send message to Inputs queue
	err := chatQueue.Inputs.Offer(carriage)
	if err != nil {
		return fmt.Errorf("failed to send message to queue: %w", err)
	}

	logging.GetLogger().
		WithInt64("chatID", carriage.ChatID).
		WithString("msgType", string(carriage.MsgType)).
		Debug("message enqueued")

	return nil
}

// ReceiveMessageFromQueue receives a message from the appropriate chat
// queue. The queue Get is an immediate, non-blocking operation: ctx is
// checked once up front so a canceled consumer never touches the queue pool;
// it does not cancel an in-flight get.
func (qi *QueueIntegration) ReceiveMessageFromQueue(ctx context.Context, chatID int64) (*models.Carriage, error) {
	if err := ctx.Err(); err != nil {
		return nil, fmt.Errorf("queue receive skipped, context done for chat %d: %w", chatID, err)
	}

	// Get chat queue
	chatQueue := qi.queuePool.GetChatQueue(chatID)
	if chatQueue == nil {
		return nil, fmt.Errorf("chat queue not found for chat ID %d", chatID)
	}

	// Try to get message from Outputs queue
	carriage, err := chatQueue.Outputs.Get()
	if err != nil {
		return nil, fmt.Errorf("failed to receive message from queue: %w", err)
	}

	return carriage, nil
}

// safeResponseHandler wraps the response handler with a panic guard. The
// monitor runs without any recovery of its own, so a handler panicking on a
// malformed carriage would kill the whole process; here the carriage is
// dropped, logged, and the monitor keeps polling.
func safeResponseHandler(responseHandler func(context.Context, *models.Carriage)) func(context.Context, *models.Carriage) {
	return func(ctx context.Context, carriage *models.Carriage) {
		defer func() {
			if r := recover(); r != nil {
				logging.GetLogger().
					WithString("component", "queue-monitor").
					WithAny("panic", r).
					Error("Response handler panic; carriage dropped")
			}
		}()
		responseHandler(ctx, carriage)
	}
}

// StartResponseMonitoring starts monitoring for responses from all chat queues.
// The monitor's ctx is passed through to every handler invocation so the
// delivery path (send retries, pacing) is shutdown-aware.
func (qi *QueueIntegration) StartResponseMonitoring(ctx context.Context, responseHandler func(context.Context, *models.Carriage)) error {
	if responseHandler == nil {
		return fmt.Errorf("response handler cannot be nil")
	}
	handler := safeResponseHandler(responseHandler)

	ticker := time.NewTicker(1 * time.Second)
	defer ticker.Stop()

	// Start a for loop to monitor all chat queues for responses
	for {
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-ticker.C:

			// Get all chat queues
			chatQueues := qi.queuePool.GetMap()

			// Check each queue for responses
			for _, chatQueue := range chatQueues {
				if !chatQueue.Outputs.IsEmpty() {
					// Try to get a message without blocking
					carriage, err := chatQueue.Outputs.Get()
					if err == nil && carriage != nil {
						if carriage.MsgType != models.MsgTypeNotifier {
							logging.GetLogger().
								WithInt64("chatID", carriage.ChatID).
								Debug("response dequeued for send")
						}
						sendStart := time.Now()
						// Handle the response
						handler(ctx, carriage)
						if carriage.MsgType != models.MsgTypeNotifier {
							logging.GetLogger().
								WithInt64("chatID", carriage.ChatID).
								WithInt64("elapsedMs", time.Since(sendStart).Milliseconds()).
								Debug("telegram send completed")
						}
					}
				}
			}
		}
	}
}
