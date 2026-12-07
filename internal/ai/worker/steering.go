package worker

import (
	"context"
	"errors"
	"strconv"

	"github.com/adrianbrad/queue"
	"github.com/hornwind/tg-harness/internal/ai/steering"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
)

func (mr *MessageRuler) steeringContext(ctx context.Context) (context.Context, func(error) error) {
	var claimed []*models.Carriage
	// Polling reports no eligible follow-up with (nil, nil).
	poll := func(ctx context.Context, accept func(*models.Carriage) bool) (*models.Carriage, error) {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		head, err := mr.queue.Inputs.Peek()
		if errors.Is(err, queue.ErrNoElementsAvailable) {
			return nil, nil //nolint:nilnil
		}
		if err != nil {
			return nil, err
		}
		if head == nil || head.Msg == nil || head.ChatID != mr.chatID {
			return nil, nil //nolint:nilnil
		}
		switch head.MsgType {
		case models.MsgTypePrivate, models.MsgTypeMention, models.MsgTypeReply:
		default:
			return nil, nil //nolint:nilnil
		}
		// Queued media must pass through normal preparation before steering can consume it.
		if len(head.Images) != 0 || len(head.Files) != 0 || head.Sticker != nil || head.RelatedSticker != nil || !accept(head) {
			return nil, nil //nolint:nilnil
		}
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		c, err := mr.queue.Inputs.Get()
		if err != nil {
			return nil, err
		}
		claimed = append(claimed, c)
		metrics.MessagesTotal.WithLabelValues(strconv.FormatInt(mr.chatID, 10), string(c.MsgType)).Inc()
		return c, nil
	}
	return steering.Bind(ctx, poll), func(cause error) error {
		if cause == nil {
			return nil
		}
		for _, c := range claimed {
			log.WithInt64("chatID", mr.chatID).WithInt("messageID", c.Msg.ID).WithError(cause).Warn("steering message failed in owning turn; not replaying")
			if ctx.Err() == nil {
				cause = errors.Join(cause, mr.offerFailureReply(ctx, c, cause))
			}
		}
		return cause
	}
}
