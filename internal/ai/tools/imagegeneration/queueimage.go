package imagegeneration

import (
	"fmt"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Initialize logger for this package
var log = logging.GetLogger()

// enqueueImage enqueues an image generation request to the chat's output queue.
// It creates a Carriage struct with the image path and prompt message, then enqueues it for processing.
func enqueueImage(chatID int64, imagePath string, prompt string) error {
	// Get queue pool singleton
	qp := queuepool.GetQueuePool()
	if qp == nil {
		err := fmt.Errorf("failed to get queue pool singleton")
		log.WithInt64("chatID", chatID).
			WithString("imagePath", imagePath).
			WithError(err).
			Error("failed to enqueue image: queue pool is nil")
		return err
	}

	// Retrieve chat-specific queue
	chatQueue := qp.GetChatQueue(chatID)
	if chatQueue == nil {
		err := fmt.Errorf("failed to get chat queue for chat %d", chatID)
		log.WithInt64("chatID", chatID).
			WithString("imagePath", imagePath).
			WithError(err).
			Error("failed to enqueue image: chat queue is nil")
		return err
	}

	// Create message with prompt context
	message := &models.Message{
		Username: "image_generator",
		Role:     "assistant",
		Text:     fmt.Sprintf("Image generation successful. Prompt: %s", prompt),
	}

	// Create carriage for history (Inputs queue)
	carriageToBot := &models.Carriage{
		ChatID:  chatID,
		MsgType: models.MsgTypeMention,
		Msg:     message,
	}

	// Create carriage for user delivery (Outputs queue)
	carriageToUser := &models.Carriage{
		ChatID:  chatID,
		MsgType: models.MsgTypeOutputImages,
		Images:  []string{imagePath},
		Msg:     message,
	}

	// Enqueue to chat's input queue (for history)
	if err := chatQueue.Inputs.Offer(carriageToBot); err != nil {
		log.WithInt64("chatID", chatID).
			WithString("imagePath", imagePath).
			WithError(err).
			Warn("failed to enqueue image to input queue for history")
		// Continue to output queue even if history enqueue fails
	}

	// Enqueue to chat's output queue
	if err := chatQueue.Outputs.Offer(carriageToUser); err != nil {
		// Check if error indicates queue is at capacity
		if err.Error() == "queue is at capacity" {
			log.WithInt64("chatID", chatID).
				WithString("imagePath", imagePath).
				WithError(err).
				Error("queue at capacity - image saved but not delivered")

			// Note: Image file exists at imagePath for manual recovery
			// Operator can manually enqueue or delete orphaned files
			return fmt.Errorf("queue at capacity: %w", err)
		}

		// Generic queue error
		log.WithInt64("chatID", chatID).
			WithString("imagePath", imagePath).
			WithError(err).
			Error("failed to enqueue image to output queue")
		return fmt.Errorf("failed to enqueue image: %w", err)
	}

	// Log successful enqueue
	log.WithInt64("chatID", chatID).
		WithString("imagePath", imagePath).
		Info("successfully enqueued image generation")

	return nil
}
