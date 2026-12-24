package tgrouter

import (
	"context"
	"errors"
	"fmt"
	"os"
	"strings"

	"github.com/hornwind/tg-harness/internal/models"
	tele "gopkg.in/telebot.v4"
)

func (o *routerOptions) stickerIntakeHandler(ctx context.Context, c tele.Context) error {
	msg := c.Message()
	if msg == nil || msg.Sticker == nil {
		return nil
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	sticker := stickerMetadata(msg)
	if sticker.UniqueID != "" && !o.hasStickerCaption(sticker.UniqueID) {
		sticker.ImagePath = o.downloadSticker(ctx, c.Chat().ID, msg)
	}
	if err := ctx.Err(); err != nil {
		return err
	}
	msgType, text := o.classifyImageTurn(o.isReplyToBot(msg), msg.Caption, msg.CaptionEntities, selectMsgType(c.Chat().Type))
	text = forwardedTag(msg).wrap(text)
	sender := ""
	if msg.Sender != nil {
		sender = msg.Sender.Username
	}
	carriage := &models.Carriage{
		ChatID:         c.Chat().ID,
		Recipient:      c.Chat().Recipient(),
		MsgType:        msgType,
		Msg:            models.NewMessage(true, msg.ID, sender, "user", text, "", buildRelatedMessage(c.Chat().ID, msg.ReplyTo)),
		Sticker:        sticker,
		RelatedSticker: stickerMetadata(msg.ReplyTo),
	}
	if msgType == models.MsgTypeReply || msgType == models.MsgTypeMention {
		carriage.ReplyTo = msg.ID
	}
	return o.queueIntegration.SendMessageToQueue(ctx, carriage)
}

func (o *routerOptions) hasStickerCaption(uniqueID string) bool {
	if o.stickerCaptions == nil {
		return false
	}
	caption, found, err := o.stickerCaptions.Get(uniqueID)
	if err != nil {
		logger.WithError(err).WithString("stickerID", uniqueID).Warn("failed to check sticker caption cache")
		return false
	}
	return found && strings.TrimSpace(caption) != ""
}

func (o *routerOptions) downloadSticker(ctx context.Context, chatID int64, msg *tele.Message) string {
	fileID := msg.Sticker.FileID
	ext := ".webp"
	if msg.Sticker.Animated || msg.Sticker.Video {
		if msg.Sticker.Thumbnail == nil {
			return ""
		}
		fileID = msg.Sticker.Thumbnail.FileID
		ext = "_preview.jpg"
	}
	if fileID == "" || ctx.Err() != nil {
		return ""
	}
	path := fmt.Sprintf("%s/sticker_%d_%d%s", imagesDir, chatID, msg.ID, ext)
	if err := os.MkdirAll(imagesDir, 0o755); err != nil {
		logger.WithError(err).Warn("failed to create sticker image directory")
		return ""
	}
	file, err := o.downloader.FileByID(fileID)
	if err != nil {
		logger.WithError(err).Warn("failed to resolve sticker image")
		return ""
	}
	if err := ctx.Err(); err != nil {
		return ""
	}
	if err := o.downloader.Download(&file, path); err != nil {
		logger.WithError(err).Warn("failed to download sticker image")
		if removeErr := os.Remove(path); removeErr != nil && !errors.Is(removeErr, os.ErrNotExist) {
			logger.WithError(removeErr).Warn("failed to remove partial sticker image")
		}
		return ""
	}
	return path
}
