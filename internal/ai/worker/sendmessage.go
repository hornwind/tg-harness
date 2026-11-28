package worker

import (
	"context"

	"github.com/hornwind/tg-harness/internal/models"
)

func (mr *MessageRuler) sendMessage(ctx context.Context, text string) error {
	return mr.deliver(ctx, &models.Carriage{ChatID: mr.chatID, MsgType: models.MsgTypeReplyResponse, Msg: &models.Message{Text: text}})
}
