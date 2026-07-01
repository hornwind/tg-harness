package tgrouter

import (
	"context"
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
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

// SendMessageToQueue sends a message to the appropriate chat queue
func (qi *QueueIntegration) SendMessageToQueue(ctx context.Context, carriage *models.Carriage) error {
	if carriage == nil {
		return fmt.Errorf("carriage cannot be nil")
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

	return nil
}

// ReceiveMessageFromQueue receives a message from the appropriate chat queue
func (qi *QueueIntegration) ReceiveMessageFromQueue(ctx context.Context, chatID int64) (*models.Carriage, error) {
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

// StartResponseMonitoring starts monitoring for responses from all chat queues
func (qi *QueueIntegration) StartResponseMonitoring(ctx context.Context, responseHandler func(*models.Carriage)) error {
	if responseHandler == nil {
		return fmt.Errorf("response handler cannot be nil")
	}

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
						// Handle the response
						responseHandler(carriage)
					}
				}
			}
		}
	}
}
