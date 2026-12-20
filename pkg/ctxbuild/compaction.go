package ctxbuild

import (
	"bytes"
	"context"
	"fmt"
	"strconv"
)

// PrepareCompaction performs a read-only split of the chat's history into a
// head (the portion to summarize) and a tail (the portion to keep verbatim).
// It reads one coherent snapshot and does not mutate storage. The caller
// summarizes plan.Head and then calls CommitCompaction to finalize.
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

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := m.repo.GetCtxBucket(bucketName)
	if err != nil {
		return nil, bucketError("prepare compaction", chatID, err)
	}
	store, err := compactionStore(ctxBkt, "prepare compaction", chatID)
	if err != nil {
		return nil, err
	}
	snap, err := readCompactionSnapshot(store, "prepare compaction", chatID, []string{KeyCompactedContext})
	if err != nil {
		return nil, err
	}
	return buildCompactionPlan(chatID, snap, percentage, m.opts.ChatTarget)
}

// CommitCompaction finalizes a compaction with the caller-produced summary.
// The summary, retained tail, incarnation pointer and any merkle baseline or
// pin update commit atomically through the coherent-state capability after
// validating the raw snapshot. A stale plan or failed write leaves the
// previous history and summary intact. Post-commit dreaming capture, archive
// and context cleanup remain non-fatal.
func (m *manager) CommitCompaction(ctx context.Context, chatID int64, summary string, plan *CompactionPlan) error {
	// Acquire per-chat lock (D3).
	entry := m.acquireLock(chatID)
	defer m.releaseLock(chatID, entry)
	entry.mu.Lock()
	defer entry.mu.Unlock()

	if err := ctx.Err(); err != nil {
		return err
	}

	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := m.repo.GetCtxBucket(bucketName)
	if err != nil {
		return bucketError("commit compaction", chatID, err)
	}
	store, err := compactionStore(ctxBkt, "commit compaction", chatID)
	if err != nil {
		return err
	}
	if err := validateBoundPlan(plan, m.opts.ChatTarget, chatID); err != nil {
		return err
	}

	updates := map[string][]byte{
		KeyCompactedContext: []byte(summary),
	}
	for key, value := range plan.updates {
		updates[key] = bytes.Clone(value)
	}
	if plan.MerkleEnvelope != nil {
		updates[KeyMerkleTree] = bytes.Clone(plan.MerkleEnvelope)
	}

	if err := store.CommitCompactionState(
		plan.expectedHistory,
		cloneValues(plan.expectedValues),
		plan.revision,
		plan.Tail,
		updates,
	); err != nil {
		return fmt.Errorf(
			"commit compaction failed for chat %d: coherent state validation or atomic switch failed; the previous history and summary remain active. Retry with a fresh plan. Cause: %w",
			chatID, err,
		)
	}

	// Dreaming capture: hand the committed summary to the configured
	// callback. An empty summary never captures. Its error is logged as a
	// capture coverage loss and dropped.
	if summary != "" && m.opts.CompactionCapture != nil {
		if err := m.opts.CompactionCapture(chatID, summary); err != nil {
			m.logger.WithError(err).WithInt64("chatID", chatID).
				Warn("dreaming capture failed; the compaction summary is absent from the dreaming buffer (coverage loss)")
		}
	}

	// Archive raw head rows only (never the synthetic previous summary).
	// Non-fatal; errors logged inside the helper.
	m.archiveContextMessages(chatID, plan.archiveHead)

	// Reset context_length to 512 (non-fatal).
	if err := ctxBkt.Set(KeyContextLength, encodeContextLength(512)); err != nil {
		m.logger.WithError(err).WithInt64("chatID", chatID).
			Warn("failed to reset context length after compaction")
	}

	// Clear loaded_skills (non-fatal).
	if err := ctxBkt.Set(KeyLoadedSkills, nil); err != nil {
		m.logger.WithError(err).WithInt64("chatID", chatID).
			Warn("failed to clear loaded_skills during compaction")
	}

	return nil
}

// CompactContextWithPinnedMemory returns a CompactionPlan carrying the
// pinned-memory update for the caller to summarize and commit (D2: the module
// is LLM-free). The pin and compaction commit atomically in CommitCompaction;
// a read or planning failure leaves pinned memory unchanged. The split uses
// Options.PinnedCompactionPercentage (default 82).
func (m *manager) CompactContextWithPinnedMemory(ctx context.Context, chatID int64, memory string) (*CompactionPlan, error) {
	// Acquire per-chat lock (D3).
	entry := m.acquireLock(chatID)
	defer m.releaseLock(chatID, entry)
	entry.mu.Lock()
	defer entry.mu.Unlock()

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := m.repo.GetCtxBucket(bucketName)
	if err != nil {
		return nil, bucketError("compact with pinned memory", chatID, err)
	}
	store, err := compactionStore(ctxBkt, "compact with pinned memory", chatID)
	if err != nil {
		return nil, err
	}
	snap, err := readCompactionSnapshot(
		store, "compact with pinned memory", chatID,
		[]string{KeyCompactedContext, KeyPinnedMemory},
	)
	if err != nil {
		return nil, err
	}
	plan, err := buildCompactionPlan(chatID, snap, m.opts.PinnedCompactionPercentage, m.opts.ChatTarget)
	if err != nil {
		return nil, err
	}
	plan.updates = map[string][]byte{KeyPinnedMemory: []byte(memory)}
	return plan, nil
}
