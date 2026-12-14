package imagegeneration

import (
	"fmt"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// log is the package-level logger; loggers are safe for concurrent use.
var log = logging.GetLogger()

// chatQueueSource resolves the input and output queues for one chat. The
// production implementation is the queue pool singleton; tests inject a source
// that returns real queues.
type chatQueueSource interface {
	GetChatQueue(chatID int64) *queuepool.ChatQueue
}

// defaultChatQueueSource returns the production queue source.
func defaultChatQueueSource() chatQueueSource {
	return queuepool.GetQueuePool()
}

// enqueueImageDelivery offers one output carriage carrying every saved path,
// then the mention-type success note. The success note is written only after
// the output carriage was accepted by its queue.
func enqueueImageDelivery(source chatQueueSource, chatID int64, imagePaths []string, prompt string) error {
	chatQueue, err := chatQueueFor(source, chatID)
	if err != nil {
		return err
	}

	message := &models.Message{
		Username: imageGeneratorIdentity,
		Role:     "assistant",
		Text:     successNoteText(len(imagePaths), prompt),
	}

	output := &models.Carriage{
		ChatID:  chatID,
		MsgType: models.MsgTypeOutputImages,
		Images:  imagePaths,
		Msg:     message,
	}
	if err := chatQueue.Outputs.Offer(output); err != nil {
		return fmt.Errorf("failed to enqueue generated images for delivery: %w", err)
	}

	note := &models.Carriage{
		ChatID:  chatID,
		MsgType: models.MsgTypeMention,
		Msg:     message,
	}
	if err := chatQueue.Inputs.Offer(note); err != nil {
		log.WithInt64("chat_id", chatID).
			WithInt("delivered_count", len(imagePaths)).
			WithError(err).
			Warn("Failed to enqueue image generation success note")
	}

	return nil
}

// enqueueToolNotice offers an assistant-role failure notice to the input queue
// using the dedicated tool-notice type, which stores history without dispatch.
func enqueueToolNotice(source chatQueueSource, chatID int64, text string) error {
	chatQueue, err := chatQueueFor(source, chatID)
	if err != nil {
		return err
	}

	notice := &models.Carriage{
		ChatID:  chatID,
		MsgType: models.MsgTypeToolNotice,
		Msg: &models.Message{
			Username: imageGeneratorIdentity,
			Role:     "assistant",
			Text:     text,
		},
	}
	if err := chatQueue.Inputs.Offer(notice); err != nil {
		return fmt.Errorf("failed to enqueue image generation notice: %w", err)
	}
	return nil
}

// chatQueueFor resolves the chat's queues or returns an actionable error.
func chatQueueFor(source chatQueueSource, chatID int64) (*queuepool.ChatQueue, error) {
	if source == nil {
		return nil, fmt.Errorf("image generation delivery is unavailable: no chat queue source is configured")
	}
	chatQueue := source.GetChatQueue(chatID)
	if chatQueue == nil {
		return nil, fmt.Errorf("image generation delivery is unavailable: no queue exists for chat %d", chatID)
	}
	return chatQueue, nil
}

// successNoteText states the delivered count. The prompt argument is kept for
// call-site compatibility and is intentionally not rendered.
func successNoteText(count int, _ string) string {
	noun := "images"
	if count == 1 {
		noun = "image"
	}
	return fmt.Sprintf("Image generation successful: %d %s delivered.", count, noun)
}
