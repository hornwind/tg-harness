package ctxbuild

import (
	"context"
	"strconv"

	"github.com/hornwind/tg-harness/internal/models"
)

// PrepareCompaction performs a read-only split of the chat's history into a
// head (the portion to summarize) and a tail (the portion to keep verbatim).
// It does NOT mutate storage. The caller summarizes plan.Head and then
// calls CommitCompaction to finalize.
//
// percentage controls where the split occurs: count = len(history)*percentage/100.
// Must be greater than zero; percentage <= 0 yields ErrInvalidCompactionPercentage.
func (m *manager) PrepareCompaction(ctx context.Context, chatID int64, percentage int) (*CompactionPlan, error) {
	if percentage <= 0 {
		return nil, ErrInvalidCompactionPercentage
	}

	// Acquire per-chat lock (D3).
	entry := m.acquireLock(chatID)
	defer m.releaseLock(chatID, entry)
	entry.mu.Lock()
	defer entry.mu.Unlock()

	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := m.repo.GetCtxBucket(bucketName)
	if err != nil {
		return nil, bucketError("prepare compaction", chatID, err)
	}

	return m.splitForCompaction(chatID, ctxBkt, percentage), nil
}

// CommitCompaction finalizes a compaction with the caller-produced summary.
// The summary replaces the stored compacted_context; the tail replaces the
// live history; the head is archived (non-fatal on archive error). Side
// effects follow D6 exactly: skills/agents reloads and the wiki pipeline
// trigger are delegated to the caller. When plan.MerkleEnvelope is non-nil
// (set by Build on a static-context change), it is written to KeyMerkleTree
// AFTER StoreAndSwitchContext swaps the live history. Writing it before the
// switch would commit the new baseline while the live history is still the
// un-compacted old data, suppressing the retry; a switch failure must leave
// the stale envelope so the next Build re-detects and retries. The write is
// non-fatal: a write failure also means the next Build re-detects and retries.
func (m *manager) CommitCompaction(ctx context.Context, chatID int64, summary string, plan *CompactionPlan) error {
	// Acquire per-chat lock (D3).
	entry := m.acquireLock(chatID)
	defer m.releaseLock(chatID, entry)
	entry.mu.Lock()
	defer entry.mu.Unlock()

	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := m.repo.GetCtxBucket(bucketName)
	if err != nil {
		return bucketError("commit compaction", chatID, err)
	}

	// Step 1: Store summary (always, even when empty, to clear stale data).
	if err := ctxBkt.Set(KeyCompactedContext, []byte(summary)); err != nil {
		return storeError("commit compaction", chatID, "Set compacted_context", err.Error())
	}

	// Step 2: Build newContext from plan.Tail.
	var tailLen int
	if plan != nil {
		tailLen = len(plan.Tail)
	}
	newContext := make([]*models.Message, 0, tailLen+2)

	if plan != nil {
		newContext = append(newContext, plan.Tail...)
	}

	// Step 3: Trim leading orphan tool messages. A tool-role message at the
	// start has no preceding tool_call, which LLM APIs reject. splitForCompaction
	// already trims, but the caller may supply a plan built another way, so
	// re-trim at the storage boundary.
	newContext = trimLeadingToolResponses(newContext)

	// Step 4: StoreAndSwitchContext (replaces live history).
	if err := ctxBkt.StoreAndSwitchContext("", newContext); err != nil {
		return storeError("commit compaction", chatID, "StoreAndSwitchContext", err.Error())
	}

	// Persist the merkle envelope carried by the plan. Build sets this only
	// when it detected a static-context change. This write runs AFTER
	// StoreAndSwitchContext so a history-switch failure leaves the stale
	// envelope in place; the next Build then re-detects and retries. Writing
	// it earlier would commit the new baseline before the history is actually
	// swapped, suppressing the retry and (because Build prepends
	// compacted_context) serving duplicated content. Token/tool compaction
	// paths leave plan.MerkleEnvelope nil, so the stored envelope is
	// preserved untouched. Non-fatal: a write failure means the next Build
	// re-detects and retries.
	if plan != nil && plan.MerkleEnvelope != nil {
		if err := ctxBkt.Set(KeyMerkleTree, plan.MerkleEnvelope); err != nil {
			m.logger.WithError(err).WithInt64("chatID", chatID).
				Warn("failed to write merkle envelope")
		}
	}

	// Dreaming capture: hand the committed summary to the configured
	// callback between the merkle write above and the archive step below.
	// An empty summary never captures. The callback cannot fail this
	// commit: its error is logged as a capture coverage loss and dropped,
	// so the missed output is visible without endangering the live chat.
	// Compactions that never reach this point (a write without a switch)
	// never capture.
	if summary != "" && m.opts.CompactionCapture != nil {
		if err := m.opts.CompactionCapture(chatID, summary); err != nil {
			m.logger.WithError(err).WithInt64("chatID", chatID).
				Warn("dreaming capture failed; the compaction summary is absent from the dreaming buffer (coverage loss)")
		}
	}

	// Step 5: Archive head (non-fatal; errors logged inside the helper).
	if plan != nil {
		m.archiveContextMessages(chatID, plan.Head)
	}

	// Step 6: Reset context_length to 512 (non-fatal).
	if err := ctxBkt.Set(KeyContextLength, encodeContextLength(512)); err != nil {
		m.logger.WithError(err).WithInt64("chatID", chatID).
			Warn("failed to reset context length after compaction")
	}

	// Step 7: Clear loaded_skills (non-fatal).
	if err := ctxBkt.Set(KeyLoadedSkills, nil); err != nil {
		m.logger.WithError(err).WithInt64("chatID", chatID).
			Warn("failed to clear loaded_skills during compaction")
	}

	return nil
}

// CompactContextWithPinnedMemory sets the chat's pinned memory and returns a
// CompactionPlan for the caller to summarize (D2: the module is LLM-free).
// The split uses Options.PinnedCompactionPercentage (default 82). Returns
// (*CompactionPlan, error) per D5.
func (m *manager) CompactContextWithPinnedMemory(ctx context.Context, chatID int64, memory string) (*CompactionPlan, error) {
	// Acquire per-chat lock (D3).
	entry := m.acquireLock(chatID)
	defer m.releaseLock(chatID, entry)
	entry.mu.Lock()
	defer entry.mu.Unlock()

	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := m.repo.GetCtxBucket(bucketName)
	if err != nil {
		return nil, bucketError("compact with pinned memory", chatID, err)
	}

	if err := ctxBkt.Set(KeyPinnedMemory, []byte(memory)); err != nil {
		return nil, storeError("compact with pinned memory", chatID, "Set pinned_memory", err.Error())
	}

	return m.splitForCompaction(chatID, ctxBkt, m.opts.PinnedCompactionPercentage), nil
}
