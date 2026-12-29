package tgrouter

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/hornwind/tg-harness/internal/models"
	tele "gopkg.in/telebot.v4"
)

func localImagePath(chatID int64, msg *tele.Message) string {
	if msg == nil {
		return ""
	}
	ext := ".jpg"
	switch {
	case msg.Photo != nil:
	case msg.Document != nil && strings.HasPrefix(msg.Document.MIME, "image/"):
		if documentExt := filepath.Ext(msg.Document.FileName); documentExt != "" {
			ext = documentExt
		}
	default:
		return ""
	}
	// Keep the leading "./" used by the vision tool's rendered paths.
	return fmt.Sprintf("%s/tg_%d_%d%s", imagesDir, chatID, msg.ID, ext)
}

func buildRelatedMessage(chatID int64, replied *tele.Message) string {
	if replied == nil {
		return ""
	}
	text := replied.Text
	if text == "" {
		text = replied.Caption
	}
	if replied.Sticker != nil && replied.Sender != nil && replied.Sender.Username != "" {
		text = fmt.Sprintf("%s\nSticker from %s.", text, replied.Sender.Username)
		text = strings.TrimSpace(text)
	}
	path := localImagePath(chatID, replied)
	if path != "" {
		if info, err := os.Stat(path); err == nil && info.Mode().IsRegular() {
			text = buildImageText(text, []string{path})
		}
	} else if replied.Document != nil {
		if root, err := os.OpenRoot(filesDir); err == nil {
			defer func() { _ = root.Close() }()
			name := documentPath(chatID, replied)
			if info, err := root.Lstat(name); err == nil && info.Mode().IsRegular() {
				file := documentFile(name, info.Size(), replied.Document.MIME)
				text, _, _ = renderAttachments(text, []inboundFile{file}, false)
			}
		}
	}
	return forwardedTag(replied).wrap(text)
}

func stickerMetadata(msg *tele.Message) *models.StickerMetadata {
	if msg == nil || msg.Sticker == nil {
		return nil
	}
	return &models.StickerMetadata{
		UniqueID:  msg.Sticker.UniqueID,
		Emoji:     msg.Sticker.Emoji,
		IsPreview: msg.Sticker.Animated || msg.Sticker.Video,
	}
}
