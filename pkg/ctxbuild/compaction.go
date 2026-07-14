package ctxbuild

import (
	"context"
	"fmt"
	"strconv"
	"strings"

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
// trigger are delegated to the caller. The new rules SHA is written LAST so
// that a partial failure forces a retry on the next Build.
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

	// Step 2: Build newContext from plan.Tail; prepend skills reminder if set.
	var tailLen int
	if plan != nil {
		tailLen = len(plan.Tail)
	}
	newContext := make([]*models.Message, 0, tailLen+2)
	if m.opts.SkillsReminder != "" {
		newContext = append(newContext, &models.Message{
			Role:     "system",
			Username: "system_reminder",
			Text:     m.opts.SkillsReminder,
		})
	}
	if plan != nil {
		newContext = append(newContext, plan.Tail...)
	}

	// Step 3: Re-inject persisted skills (deduped against tail content).
	for _, skillName := range m.opts.PersistedSkills {
		marker := fmt.Sprintf("<loaded_skill name=\"%s\">", skillName)
		alreadyPresent := false
		for _, msg := range newContext {
			if msg != nil && strings.Contains(msg.Text, marker) {
				alreadyPresent = true
				break
			}
		}
		if alreadyPresent {
			continue
		}
		content, ok := m.opts.SkillsContent[skillName]
		if !ok {
			m.logger.WithString("skillName", skillName).
				WithInt64("chatID", chatID).
				Warn("skill content not found in SkillsContent, skipping injection")
			continue
		}
		newContext = append(newContext, &models.Message{
			Role: "system",
			Text: fmt.Sprintf("<loaded_skill name=\"%s\">\n%s\n</loaded_skill>", skillName, content),
		})
	}

	// Step 4: StoreAndSwitchContext (replaces live history).
	if err := ctxBkt.StoreAndSwitchContext("", newContext); err != nil {
		return storeError("commit compaction", chatID, "StoreAndSwitchContext", err.Error())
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

	// Step 8: Record current rules SHA LAST so a partial failure above forces
	// a retry on the next Build (which will re-detect the stale SHA).
	rulesIdx, err := loadRulesIndex(m.opts.RulesDir, m.logger)
	if err != nil {
		m.logger.WithError(err).WithInt64("chatID", chatID).
			Warn("failed to compute rules SHA during commit; next Build will retry")
	} else {
		if err := ctxBkt.Set(KeyRulesSHA, []byte(rulesIdx.SHA)); err != nil {
			m.logger.WithError(err).WithInt64("chatID", chatID).
				Warn("failed to store rules SHA; next Build will detect stale SHA and retry compaction")
		}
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
