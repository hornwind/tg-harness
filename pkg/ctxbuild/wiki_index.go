package ctxbuild

import (
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/hornwind/tg-harness/internal/models"
)

// AppendWikiIndexToContext stores the wiki index as a system_reminder message.
// No-op if WikiDir is empty or index file is absent.
// Fire-and-forget: does NOT acquire the per-chat lock (matching today's
// behavior per D3 and the Risks table line 740).
func (m *manager) AppendWikiIndexToContext(chatID int64) {
	if m.opts.WikiDir == "" {
		return
	}

	indexPath := filepath.Join(m.opts.WikiDir, fmt.Sprintf("%d", chatID), "index.md")
	content, err := os.ReadFile(indexPath)
	if err != nil {
		m.logger.WithError(err).WithInt64("chatID", chatID).
			Warn("failed to read wiki index, skipping")
		return
	}

	var text strings.Builder
	// DELIBERATE DIVERGENCE from original (context.go:290 writes IndexPrompt
	// + "\n" unconditionally): when WikiIndexPrompt is empty, we omit it
	// entirely instead of writing a lone newline. This avoids a leading blank
	// line before "## Wiki Index". Do NOT "fix" this back to unconditional.
	if m.opts.WikiIndexPrompt != "" {
		text.WriteString(m.opts.WikiIndexPrompt)
		text.WriteByte('\n')
	}
	text.WriteString("## Wiki Index: ")
	text.WriteString(filepath.Join(m.opts.WikiDir, fmt.Sprintf("%d", chatID)))
	text.WriteByte('\n')
	text.Write(content)

	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := m.repo.GetCtxBucket(bucketName)
	if err != nil {
		m.logger.WithError(err).WithInt64("chatID", chatID).
			Warn("failed to get context bucket for wiki index, skipping")
		return
	}

	msg := models.Message{
		Role:     "system",
		Username: "system_reminder",
		Text:     text.String(),
	}
	if err := ctxBkt.StoreMessages("", []models.Message{msg}); err != nil {
		m.logger.WithError(err).WithInt64("chatID", chatID).
			Warn("failed to store wiki index message")
	}
}
