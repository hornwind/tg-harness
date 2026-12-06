package tgrouter

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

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
	path := localImagePath(chatID, replied)
	if path == "" {
		return text
	}
	info, err := os.Stat(path)
	if err != nil || !info.Mode().IsRegular() {
		return text
	}
	return buildImageText(text, []string{path})
}
