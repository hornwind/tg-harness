package msghandler

import (
	"context"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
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
	carriages, err := run.poll(ctx, func(c *models.Carriage) bool {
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
	if len(carriages) == 0 {
		return nil
	}
	type messageMetadata struct {
		Type      models.MsgType `json:"type"`
		MessageID int            `json:"message_id"`
		Username  string         `json:"username"`
		ReplyTo   int            `json:"reply_to,omitempty"`
		Recipient string         `json:"recipient,omitempty"`
	}
	metadata := make([]messageMetadata, 0, len(carriages))
	var content strings.Builder
	for i, carriage := range carriages {
		if err := ctx.Err(); err != nil {
			return err
		}
		prepared, err := mh.prepareIncoming(ctx, chatID, carriage)
		if err != nil {
			return err
		}
		if i > 0 {
			if carriage.Msg.Username == carriages[i-1].Msg.Username {
				content.WriteByte('\n')
			} else {
				content.WriteString("\n---\n")
			}
		}
		content.WriteString(prepared.GetContent())
		metadata = append(metadata, messageMetadata{
			Type: carriage.MsgType, MessageID: carriage.Msg.ID,
			Username: carriage.Msg.Username,
			ReplyTo:  carriage.ReplyTo, Recipient: carriage.Recipient,
		})
	}
	payload, err := json.Marshal(struct {
		Messages []messageMetadata `json:"messages"`
		Content  string            `json:"content"`
	}{Messages: metadata, Content: content.String()})
	if err != nil {
		return fmt.Errorf("encode steering input: %w", err)
	}
	id := fmt.Sprintf("call_steering_%d", time.Now().UnixNano())
	call := llms.ToolCall{ID: id, Type: "function", FunctionCall: &llms.FunctionCall{Name: "incoming_message", Arguments: "{}"}}
	(*history)[assistantIndex].Parts = append((*history)[assistantIndex].Parts, call)
	*history = append(*history, llms.MessageContent{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{llms.ToolCallResponse{ToolCallID: id, Name: "incoming_message", Content: string(payload)}}})
	return nil
}
