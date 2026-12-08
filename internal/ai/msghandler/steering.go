package msghandler

import (
	"context"
	"encoding/json"
	"fmt"
	"strconv"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/steering"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendmessage"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendsticker"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

type accumulationOwnerKey struct{}
type chatSteeringRun struct {
	sender            sendmessage.Sender
	stickerSender     sendsticker.Sender
	poll              steering.Poll
	accumulationOwned bool
}

func (mh *MessageHandler) prepareIncoming(ctx context.Context, chatID int64, carriage *models.Carriage) (llms.ChatMessage, error) {
	carriage.Msg.Instructions = fmt.Sprintf("%s\n%s", carriage.Msg.Instructions, config.GetConfig().ReplyAnswerPrompt)
	msg, err := mh.withUserContext(ctx, chatID, carriage, bboltstor.ModelToLangchain(carriage.Msg))
	if err != nil {
		return nil, fmt.Errorf("graph user context canceled: %w", err)
	}
	return msg, nil
}

func (mh *MessageHandler) persistIncoming(chatID int64, msg *models.Message) error {
	bucket, err := mh.storage.GetCtxBucket(strconv.FormatInt(chatID, 10))
	if err != nil {
		return fmt.Errorf("get steering context bucket: %w", err)
	}
	if err := bucket.StoreMessages("", []models.Message{*msg}); err != nil {
		return fmt.Errorf("persist steering input: %w", err)
	}
	return nil
}

func (mh *MessageHandler) injectSteering(ctx context.Context, chatID int64, run *chatSteeringRun, history *[]llms.MessageContent, assistantIndex int) error {
	var preparationErr error
	carriage, err := run.poll(ctx, func(c *models.Carriage) bool {
		if c.MsgType == models.MsgTypePrivate || run.accumulationOwned {
			return true
		}
		bucket, err := mh.storage.GetCtxBucket(strconv.FormatInt(chatID, 10))
		if err != nil {
			preparationErr = err
			return false
		}
		accumulated, err := bucket.GetCurrentContext("accumulation")
		if err != nil {
			preparationErr = err
			return false
		}
		// Another accumulation snapshot needs its own ordinary consuming turn.
		return len(accumulated) == 0
	})
	if err != nil {
		return err
	}
	if preparationErr != nil {
		return fmt.Errorf("check steering accumulation: %w", preparationErr)
	}
	if carriage == nil {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	prepared, err := mh.prepareIncoming(ctx, chatID, carriage)
	if err != nil {
		return err
	}
	if err := mh.persistIncoming(chatID, carriage.Msg); err != nil {
		return err
	}
	payload, err := json.Marshal(struct {
		Type      models.MsgType  `json:"type"`
		Message   *models.Message `json:"message"`
		ReplyTo   int             `json:"reply_to,omitempty"`
		Recipient string          `json:"recipient,omitempty"`
		Content   string          `json:"content"`
	}{carriage.MsgType, carriage.Msg, carriage.ReplyTo, carriage.Recipient, prepared.GetContent()})
	if err != nil {
		return fmt.Errorf("encode steering input: %w", err)
	}
	id := fmt.Sprintf("call_steering_%d", time.Now().UnixNano())
	call := llms.ToolCall{ID: id, Type: "function", FunctionCall: &llms.FunctionCall{Name: "incoming_message", Arguments: "{}"}}
	(*history)[assistantIndex].Parts = append((*history)[assistantIndex].Parts, call)
	*history = append(*history, llms.MessageContent{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{llms.ToolCallResponse{ToolCallID: id, Name: "incoming_message", Content: string(payload)}}})
	return nil
}
