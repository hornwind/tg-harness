package ctxbuild

import (
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
)

// archiveContextMessages writes messages to a JSONL archive file.
// Non-fatal: any error is logged at Warn and does not fail the caller.
// Mirrors msghandler.archiveContextMessages (compaction.go:228) without
// importing it. Called by CommitCompaction.
func (m *manager) archiveContextMessages(chatID int64, messages []*models.Message) {
	if len(messages) == 0 {
		return
	}

	dir := filepath.Join(m.opts.ArchiveDir, fmt.Sprintf("context_%d", chatID))
	if err := os.MkdirAll(dir, 0755); err != nil {
		m.logger.WithError(err).WithInt64("chatID", chatID).
			Warn("failed to create context archive directory")
		return
	}

	fileName := fmt.Sprintf("%s_%d.jsonl", time.Now().Format("2006-01-02-150405"), chatID)
	path := filepath.Join(dir, fileName)

	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0644)
	if err != nil {
		m.logger.WithError(err).WithString("path", path).
			Warn("failed to open context archive file")
		return
	}
	defer func() {
		if err := f.Close(); err != nil {
			m.logger.WithError(err).WithString("path", path).
				Warn("failed to close context archive file")
		}
	}()

	encoder := json.NewEncoder(f)
	for _, msg := range messages {
		if err := encoder.Encode(msg); err != nil {
			m.logger.WithError(err).
				Warn("failed to encode message to context archive")
		}
	}

	if err := f.Sync(); err != nil {
		m.logger.WithError(err).WithString("path", path).
			Warn("failed to sync context archive file")
		return
	}

	m.logger.WithString("path", path).
		WithInt("messages", len(messages)).
		WithInt64("chatID", chatID).
		Info("context archived after compaction")
}
