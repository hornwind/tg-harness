package ctxbuild

import (
	"bytes"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
)

// archiveContextMessages writes complete stored records to a JSONL archive
// file, one compact JSON line per record in the supplied order. Original
// record bytes are preserved (including unknown fields and v1/legacy shapes)
// and only whitespace needed for line framing is removed. Non-fatal: any error
// is logged at Warn and does not fail the caller. Called by CommitCompaction
// after a successful atomic context switch.
func (m *manager) archiveContextMessages(chatID int64, messages []*models.Message) {
	if len(messages) == 0 {
		return
	}

	dir := filepath.Join(m.opts.ArchiveDir, fmt.Sprintf("context_%d", chatID))
	if err := os.MkdirAll(dir, 0o700); err != nil {
		m.logger.WithError(err).WithInt64("chatID", chatID).
			Warn("failed to create context archive directory")
		return
	}

	fileName := fmt.Sprintf("%s_%d.jsonl", time.Now().Format("2006-01-02-150405"), chatID)
	path := filepath.Join(dir, fileName)

	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o600)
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

	for _, msg := range messages {
		if msg == nil {
			m.logger.WithInt64("chatID", chatID).
				Warn("failed to encode nil message to context archive")
			continue
		}
		line, err := archiveLine(msg)
		if err != nil {
			m.logger.WithError(err).WithInt64("chatID", chatID).
				Warn("failed to encode message to context archive")
			continue
		}
		if _, err := f.Write(append(line, '\n')); err != nil {
			m.logger.WithError(err).WithString("path", path).
				Warn("failed to write message to context archive")
			return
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

// archiveLine encodes one record as compact JSON without altering its values
// or key order. Raw storage bytes are preferred; plain test messages fall back
// to the models.Message JSON encoding.
func archiveLine(msg *models.Message) ([]byte, error) {
	if len(msg.StorageRecord) > 0 {
		var compact bytes.Buffer
		if err := json.Compact(&compact, msg.StorageRecord); err != nil {
			return nil, fmt.Errorf("failed to compact stored record: %w", err)
		}
		return compact.Bytes(), nil
	}
	var buf bytes.Buffer
	encoder := json.NewEncoder(&buf)
	encoder.SetEscapeHTML(false)
	if err := encoder.Encode(msg); err != nil {
		return nil, err
	}
	return bytes.TrimSuffix(buf.Bytes(), []byte("\n")), nil
}
