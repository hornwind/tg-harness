package memory

import (
	"bytes"
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
)

// JournalStore is the narrow storage seam the journal service consumes.
// Satisfied structurally by *bboltstor.Repository.
type JournalStore interface {
	InitJournalBucket(chatID int64) error
	GetJournalRow(chatID int64, uuid string) (bboltstor.JournalRow, error)
	PutJournalRow(chatID int64, row bboltstor.JournalRow) error
	UpdateJournalRow(chatID int64, uuid string, mutate func(*bboltstor.JournalRow) error) error
	DeleteJournalRow(chatID int64, uuid string) error
	ForEachJournalRow(visit func(chatID int64, key string, raw []byte) error) error
	// AdmitJournalRow durably admits one pending row in a single Update
	// transaction; returns the allocated per-chat sequence.
	AdmitJournalRow(chatID int64, adm bboltstor.JournalAdmission, limits bboltstor.JournalAdmissionLimits, now time.Time) (uint64, error)
}

var _ JournalStore = (*bboltstor.Repository)(nil)

// ScanRecordKind classifies one row observed by ScanJournal.
type ScanRecordKind int

const (
	// ScanDecoded: the row decoded fully and its group matches the outer
	// chat bucket; Row is populated.
	ScanDecoded ScanRecordKind = iota
	// ScanCorrupt: decode failed; Err is *bboltstor.UnknownJournalRowVersionError
	// or *bboltstor.CorruptJournalRowError. The stored bytes are untouched.
	ScanCorrupt
	// ScanGroupMismatch: the row decoded, but its canonical group does not
	// equal the outer chat bucket's ID; treat as blocking for that chat.
	ScanGroupMismatch
)

// ScanRecord is one streamed journal row with its classification. Raw is a
// defensive copy, valid after the callback returns; Row is populated for
// ScanDecoded and ScanGroupMismatch (both carried a decoded row) and nil
// for ScanCorrupt; Err carries the typed cause for ScanCorrupt and a
// descriptive cause for ScanGroupMismatch.
type ScanRecord struct {
	ChatID int64
	Key    string
	Raw    []byte
	Row    *bboltstor.JournalRow
	Kind   ScanRecordKind
	Err    error
}

// ScanJournal streams every journal row as a classified ScanRecord:
// decode each raw row, and when it decodes, validate its canonical group
// against the outer chat bucket (group must equal fmt.Sprintf("%d", chatID)).
// Corrupt and mismatched rows are reported, never repaired or removed —
// their handling policy (blocking, counting, diagnostics) belongs to the
// startup validation pass. visit returning an error aborts the scan and is
// returned unchanged. The scan performs no writes and no engine or LLM
// calls.
func ScanJournal(store JournalStore, visit func(ScanRecord) error) error {
	return store.ForEachJournalRow(func(chatID int64, key string, raw []byte) error {
		record := ScanRecord{
			ChatID: chatID,
			Key:    key,
			Raw:    bytes.Clone(raw),
		}
		row, err := bboltstor.DecodeJournalRow(key, raw)
		switch {
		case err != nil:
			record.Kind = ScanCorrupt
			record.Err = err
		case row.Group != fmt.Sprintf("%d", chatID):
			record.Kind = ScanGroupMismatch
			record.Row = &row
			record.Err = fmt.Errorf("journal row %q stored in chat bucket %d carries group %q; the row does not belong to this chat. Block the chat and reconcile the row's placement manually", key, chatID, row.Group)
		default:
			record.Kind = ScanDecoded
			record.Row = &row
		}
		return visit(record)
	})
}
