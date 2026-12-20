package ctxbuild

import (
	"bytes"
	"fmt"
	"slices"

	"github.com/hornwind/tg-harness/internal/messagestorage"
	"github.com/hornwind/tg-harness/internal/models"
)

// CompactionStateStore is the narrow coherent-state capability ctxbuild needs
// for planning and committing compactions. ReadCompactionState returns the
// main history, the requested key values that exist, and an opaque revision
// for one snapshot. Missing keys are omitted from the values map; any read
// failure returns an error instead of a partial result. CommitCompactionState
// validates the raw history, requested values and revision, then atomically
// replaces the main history and applies updates (summary, baseline, pins) in
// one storage transaction. A stale snapshot or failed validation changes
// nothing.
type CompactionStateStore interface {
	ReadCompactionState(keys []string) ([]*models.Message, map[string][]byte, string, error)
	CommitCompactionState(expected []*models.Message, expectedValues map[string][]byte, revision string, tail []*models.Message, updates map[string][]byte) error
}

type compactionSnapshot struct {
	history  []*models.Message
	values   map[string][]byte
	revision string
}

// compactionStore resolves the coherent-state capability from a context
// bucket. A bucket without the capability is rejected rather than falling
// back to separate summary and history writes.
func compactionStore(ctxBkt models.ContextBucket, operation string, chatID int64) (CompactionStateStore, error) {
	if ctxBkt == nil {
		return nil, fmt.Errorf(
			"%s failed for chat %d: context bucket is nil. Ensure the chat bucket exists or initialize it",
			operation, chatID,
		)
	}
	store, ok := ctxBkt.(CompactionStateStore)
	if !ok {
		return nil, fmt.Errorf(
			"%s failed for chat %d: context bucket does not support coherent compaction state (ReadCompactionState/CommitCompactionState); refusing to use separate writes",
			operation, chatID,
		)
	}
	return store, nil
}

func readCompactionSnapshot(store CompactionStateStore, operation string, chatID int64, keys []string) (*compactionSnapshot, error) {
	history, values, revision, err := store.ReadCompactionState(slices.Clone(keys))
	if err != nil {
		return nil, fmt.Errorf(
			"%s failed for chat %d: could not read coherent compaction state; no summary, generation, archive or pin change was made. Cause: %w",
			operation, chatID, err,
		)
	}
	return &compactionSnapshot{
		history:  history,
		values:   cloneValues(values),
		revision: revision,
	}, nil
}

func cloneValues(values map[string][]byte) map[string][]byte {
	out := make(map[string][]byte, len(values))
	for k, v := range values {
		if v == nil {
			out[k] = nil
			continue
		}
		out[k] = bytes.Clone(v)
	}
	return out
}

func messageValues(messages []*models.Message) []models.Message {
	out := make([]models.Message, len(messages))
	for i, msg := range messages {
		if msg != nil {
			out[i] = *msg
		}
	}
	return out
}

func cloneMessages(messages []*models.Message) []*models.Message {
	if len(messages) == 0 {
		return nil
	}
	return slices.Clone(messages)
}

// buildCompactionPlan builds a plan from a coherent snapshot. The full raw
// history is validated and the requested cut advances through any completed
// tool group before being applied. Plan.Head is the summarizer input (optional
// previous summary plus visible head content); archive head keeps only raw
// snapshot rows in key order.
func buildCompactionPlan(chatID int64, snap *compactionSnapshot, percentage int, target *messagestorage.Origin) (*CompactionPlan, error) {
	if err := validateHistoryForReplay(snap.history, target, "compaction", chatID); err != nil {
		return nil, err
	}

	rawHistory := snap.history
	plan := &CompactionPlan{
		ChatID:          chatID,
		Percentage:      percentage,
		expectedHistory: cloneMessages(rawHistory),
		expectedValues:  cloneValues(snap.values),
		revision:        snap.revision,
		snapshotBound:   true,
	}

	summaryBytes, hasSummaryKey := snap.values[KeyCompactedContext]
	hasSummary := hasSummaryKey && len(summaryBytes) > 0

	total := len(rawHistory)
	offset := 0
	if hasSummary {
		total++
		offset = 1
	}
	if total == 0 {
		return plan, nil
	}

	count := total * percentage / 100
	historyCut := max(count-offset, 0)
	historyCut = min(historyCut, len(rawHistory))

	if len(rawHistory) > 0 {
		adjusted, err := messagestorage.ValidateAndAdjustSplit(messageValues(rawHistory), historyCut)
		if err != nil {
			return nil, fmt.Errorf(
				"compaction failed for chat %d: history does not form valid tool call groups; storage was not modified. Cause: %w",
				chatID, err,
			)
		}
		historyCut = adjusted
	}

	headRaw := rawHistory[:historyCut]
	plan.Tail = rawHistory[historyCut:]
	plan.archiveHead = cloneMessages(headRaw)

	if count > 0 {
		summaryHead, err := summarizeInputMessages(headRaw)
		if err != nil {
			return nil, fmt.Errorf(
				"compaction failed for chat %d: could not render head for summarization; storage was not modified. Cause: %w",
				chatID, err,
			)
		}
		if hasSummary {
			plan.Head = append(plan.Head, &models.Message{
				Role:     "user",
				Username: previousSummaryUsername,
				Text:     string(summaryBytes),
			})
		}
		plan.Head = append(plan.Head, summaryHead...)
	}

	return plan, nil
}

const previousSummaryUsername = "previous_compacted_context"

// summarizeInputMessages renders raw head rows for summarization. Visible
// text, attribution, related text, reply_context, tool calls and tool results
// are kept; stored instructions and private reasoning are excluded. The fields
// are folded into Text because the caller renders Head with
// models.Message.StringForSummarization.
func summarizeInputMessages(head []*models.Message) ([]*models.Message, error) {
	out := make([]*models.Message, 0, len(head))
	for i, msg := range head {
		if msg == nil {
			return nil, fmt.Errorf("head record %d is nil", i)
		}
		text, err := messagestorage.VisibleText(*msg)
		if err != nil {
			return nil, fmt.Errorf("head record %d cannot be projected: %w", i, err)
		}
		out = append(out, &models.Message{
			Role:      msg.Role,
			Username:  msg.Username,
			Timestamp: msg.Timestamp,
			Text:      text,
		})
	}
	return out, nil
}

// validateBoundPlan checks that a commit plan came from a coherent snapshot
// and that its expected history, tail and current options are replayable.
func validateBoundPlan(plan *CompactionPlan, target *messagestorage.Origin, chatID int64) error {
	if plan == nil {
		return fmt.Errorf("commit compaction failed for chat %d: compaction plan is nil; prepare a plan before committing", chatID)
	}
	if !plan.snapshotBound {
		return fmt.Errorf("commit compaction failed for chat %d: compaction plan is not bound to a storage snapshot; prepare it with Build, PrepareCompaction or CompactContextWithPinnedMemory", chatID)
	}
	if err := validateHistoryForReplay(plan.expectedHistory, target, "commit compaction", chatID); err != nil {
		return err
	}
	return validateHistoryForReplay(plan.Tail, target, "commit compaction", chatID)
}
