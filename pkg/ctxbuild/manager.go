package ctxbuild

import (
	"context"
	"encoding/hex"
	"fmt"
	"maps"
	"os"
	"slices"
	"strconv"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Compile-time interface conformance.
var _ Manager = (*manager)(nil)

// chatLockEntry wraps a per-chat mutex with reference counting for eviction.
// Eviction deletes only at refcount zero, never via idle-probe/TryLock (D3).
type chatLockEntry struct {
	mu       sync.Mutex
	refCount int
	lastUsed time.Time
	created  time.Time
}

// chatLockCoord serializes load-or-create and eviction operations to prevent
// the race where a concurrent loader creates a duplicate entry for the same
// chat. There is NO lock-free fast path (D3 non-negotiable contract).
var chatLockCoord sync.Mutex

// manager is the concrete implementation of the Manager interface.
// It is unexported; New returns the interface.
//
// D3 Variant B (delete-on-last-release): no sweeper goroutine; entries are
// deleted inline by releaseLock when refcount drops to zero. Close is a no-op.
type manager struct {
	repo   models.Repository
	opts   Options
	logger *logging.Logger

	locks   sync.Map // map[int64]*chatLockEntry
	closed  bool
	closeMu sync.Mutex
}

// New creates a new Manager with the given repository and options.
func New(repo models.Repository, opts ...Option) Manager {
	o := defaultOptions()
	o.apply(opts...)
	m := &manager{
		repo: repo,
		opts: o,
	}
	if o.Logger != nil {
		m.logger = o.Logger
	} else {
		m.logger = logging.GetLogger()
	}
	return m
}

// Close is a no-op for D3 Variant B (delete-on-last-release, no sweeper).
// Idempotent.
func (m *manager) Close() error {
	m.closeMu.Lock()
	defer m.closeMu.Unlock()
	m.closed = true
	return nil
}

// --- D3 per-chat lock map ---

// acquireLock does load-or-create AND refcount++ atomically under the
// coordination lock. No lock-free fast path.
func (m *manager) acquireLock(chatID int64) *chatLockEntry {
	chatLockCoord.Lock()
	defer chatLockCoord.Unlock()

	val, ok := m.locks.Load(chatID)
	var entry *chatLockEntry
	if ok {
		entry = val.(*chatLockEntry)
	} else {
		entry = &chatLockEntry{
			refCount: 0,
			created:  time.Now(),
			lastUsed: time.Now(),
		}
		m.locks.Store(chatID, entry)
	}
	entry.refCount++
	return entry
}

// releaseLock decrements refcount under the coordination lock.
// Variant B: deletes the entry from the map at refcount==0.
func (m *manager) releaseLock(chatID int64, entry *chatLockEntry) {
	chatLockCoord.Lock()
	defer chatLockCoord.Unlock()

	entry.refCount--
	entry.lastUsed = time.Now()
	if entry.refCount <= 0 {
		m.locks.Delete(chatID)
	}
}

// --- Build ---

// Build assembles the full LLM turn context under the per-chat lock and returns
// either a ready message list or a pending-compaction signal if the static
// context (system prompt, agents, skills reminder, rules, or tool_catalog)
// changed since the last Build.
func (m *manager) Build(ctx context.Context, chatID int64) (*BuildResult, error) {
	// Step 1: acquire per-chat lock (D3).
	entry := m.acquireLock(chatID)
	defer m.releaseLock(chatID, entry)
	entry.mu.Lock()
	defer entry.mu.Unlock()

	// Step 2: resolve system prompt.
	systemPrompt := m.opts.SystemPrompt
	if systemPrompt == "" && m.opts.SystemPromptPath != "" {
		raw, err := os.ReadFile(m.opts.SystemPromptPath)
		if err != nil {
			return nil, fmt.Errorf(
				"context build failed: could not read system prompt file %q. Check the path and file permissions. Cause: %s",
				m.opts.SystemPromptPath, err,
			)
		}
		systemPrompt = string(raw)
	}
	if systemPrompt == "" {
		return nil, ErrEmptySystemPrompt
	}

	// Step 3: open context bucket (raw Telegram ID, no prefix).
	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := m.repo.GetCtxBucket(bucketName)
	if err != nil {
		return nil, bucketError("context build", chatID, err)
	}

	// Step 4: load current rules index (sorted; the gate uses rulesIdx.Rules).
	rulesIdx, err := loadRulesIndex(m.opts.RulesDir, m.logger)
	if err != nil {
		return nil, err
	}

	// Step 4b: read one coherent snapshot of history and relevant keys.
	// Missing keys are omitted; read failures fail closed before any
	// summary, generation, archive or pin change.
	store, err := compactionStore(ctxBkt, "context build", chatID)
	if err != nil {
		return nil, err
	}
	snapshotKeys := []string{KeyCompactedContext, KeyPinnedMemory}
	if m.opts.EnableMerkleCompaction {
		snapshotKeys = append(snapshotKeys, KeyMerkleTree)
	}
	snap, err := readCompactionSnapshot(store, "context build", chatID, snapshotKeys)
	if err != nil {
		return nil, err
	}

	// Reject malformed or foreign history even when a pending compaction
	// would otherwise be returned. No fallback conversion is attempted.
	if err := validateHistoryForReplay(snap.history, m.opts.ChatTarget, "context build", chatID); err != nil {
		return nil, err
	}

	// Step 5: merkle static-context change detection (gated). The baseline
	// and history come from the same coherent snapshot read above.
	if m.opts.EnableMerkleCompaction {
		historyNonEmpty := len(snap.history) > 0
		baseline, baselinePresent := snap.values[KeyMerkleTree]

		changed, culprit, newEnvelope, currentRoot, storedRoot, err := detectContextChangeWithBaseline(
			systemPrompt,
			m.opts.AvailableAgents,
			m.opts.SkillsReminder,
			rulesIdx.Rules,
			m.opts.ForkToolCatalog,
			historyNonEmpty,
			baseline,
			baselinePresent,
		)
		if err != nil {
			return nil, fmt.Errorf("merkle change detection failed: %w", err)
		}

		if changed {
			plan, err := buildCompactionPlan(chatID, snap, m.opts.AutoCompactionPercentage, m.opts.ChatTarget)
			if err != nil {
				return nil, err
			}
			plan.MerkleEnvelope = newEnvelope

			m.logger.WithInt64("chatID", chatID).
				WithString("trigger", culprit).
				WithString("oldRoot", shortHex(storedRoot)).
				WithString("newRoot", shortHex(currentRoot)).
				Info("static context changed, triggering compaction")

			return &BuildResult{
				Status:            BuildStatusPendingCompaction,
				PendingCompaction: plan,
			}, nil
		}

		// Seed case: write baseline envelope when no stored envelope exists,
		// history is empty, or the stored envelope is the legacy version being
		// migrated. Runs under the per-chat lock (entry.mu acquired at
		// step 1), so concurrent Builds for the same chat cannot double-write.
		if storedRoot == nil && len(newEnvelope) > 0 {
			m.logger.WithInt64("chatID", chatID).Debug("seeding merkle baseline envelope")
			if err := ctxBkt.Set(KeyMerkleTree, newEnvelope); err != nil {
				m.logger.WithError(err).WithInt64("chatID", chatID).
					Warn("failed to seed merkle baseline envelope")
			}
		}
	}
	// When the flag is off, static-context changes never trigger compaction:
	// the legacy rules-SHA gate was removed, so nothing else detects them.
	// This is an emergency brake / gradual-rollout mechanism, not a restore
	// of legacy behavior.

	if err := ctx.Err(); err != nil {
		return nil, err
	}

	// Step 6: assemble messages in exact order. Trusted configured
	// instructions are emitted directly as system MessageContent; stored
	// historical rows and summaries/pins remain unprivileged user content.
	contents := make([]llms.MessageContent, 0, len(snap.history)+8)

	// 6.1 Base system prompt (bare text, no wrapper).
	contents = append(contents, systemMessage(systemPrompt))

	// 6.2 Rules: one <rule> system message per entry, already sorted.
	for _, msg := range rulesToMessages(rulesIdx) {
		contents = append(contents, systemMessage(msg.Text))
	}

	// 6.3 Available agents (skip when empty).
	if m.opts.AvailableAgents != "" {
		contents = append(contents, systemMessage(fmt.Sprintf("<available_agents>\n%s\n</available_agents>", m.opts.AvailableAgents)))
	}

	// 6.4 Skills reminder (verbatim, skip when empty; caller already wraps it).
	if m.opts.SkillsReminder != "" {
		contents = append(contents, systemMessage(m.opts.SkillsReminder))
	}

	// 6.5 Loaded skills: alphabetical by name, skip empty bodies, read-only
	// iteration over the caller's map.
	for _, name := range slices.Sorted(maps.Keys(m.opts.PersistedSkillsContent)) {
		body := m.opts.PersistedSkillsContent[name]
		if body == "" {
			continue
		}
		contents = append(contents, systemMessage(fmt.Sprintf("<loaded_skill name=%q>\n%s\n</loaded_skill>", name, body)))
	}

	// 6.6 Deferred-tool catalog: an injected, pre-rendered display message.
	if m.opts.ForkToolCatalog != "" {
		contents = append(contents, systemMessage(m.opts.ForkToolCatalog))
	}
	protectedStaticCount := len(contents)

	// 6.7 Pinned memory (skip when empty; never emit lone wrapper tags).
	// Pinned memory is unverified historical content, never system authority.
	pinnedMemoryCount := 0
	if pinnedMemory, ok := snap.values[KeyPinnedMemory]; ok && len(pinnedMemory) > 0 {
		contents = append(contents, historicalUserMessage(fmt.Sprintf("<pinned_memory>\n%s\n</pinned_memory>", string(pinnedMemory))))
		pinnedMemoryCount = 1
	}

	// 6.8 Compacted context (skip when empty). Prior summaries remain
	// historical unprivileged user content.
	priorSummaryCount := 0
	if compactedContext, ok := snap.values[KeyCompactedContext]; ok && len(compactedContext) > 0 {
		contents = append(contents, historicalUserMessage(fmt.Sprintf("<context_summary>\n%s\n</context_summary>", string(compactedContext))))
		priorSummaryCount = 1
	}

	// 6.9 Example dialog: verbatim, configured roles preserved.
	dialogue, err := projectConfiguredDialogue(m.opts.ExampleDialogue)
	if err != nil {
		return nil, err
	}
	exampleStart := len(contents)
	contents = append(contents, dialogue...)
	exampleCount := len(contents) - exampleStart

	// 6.10 Live DB history (oldest-first). Drop any stale persisted
	// skills-reminder entry: Build emits a fresh copy at step 6.4, so a
	// persisted copy with identical text would be duplicated. Content-based
	// filter (Text equality plus Role=="system" for safety) -- not Username,
	// because Username="system_reminder" is shared with the wiki-index
	// message which has different text and must be preserved.
	filteredHistory := make([]*models.Message, 0, len(snap.history))
	for _, msg := range snap.history {
		if m.opts.SkillsReminder != "" &&
			msg != nil &&
			msg.Role == "system" &&
			msg.Text == m.opts.SkillsReminder {
			m.logger.WithInt64("chatID", chatID).Info("dropping stale persisted skills-reminder")
			continue
		}
		filteredHistory = append(filteredHistory, msg)
	}
	projectedHistory, err := projectHistoryMessages(filteredHistory, m.opts.CharacterName, m.opts.ChatTarget, chatID)
	if err != nil {
		return nil, err
	}
	historyStart := len(contents)
	contents = append(contents, projectedHistory...)
	inheritedCount := len(contents) - historyStart

	// Step 8: return ready.
	return &BuildResult{
		Status:   BuildStatusReady,
		Messages: contents,
		Composition: Composition{
			ProtectedStatic:       protectedStaticCount,
			ProtectedPinnedMemory: pinnedMemoryCount,
			EligiblePriorSummary:  priorSummaryCount,
			ProtectedExamples:     exampleCount,
			EligibleInherited:     inheritedCount,
		},
	}, nil
}

// --- trimLeadingToolResponses ---

// trimLeadingToolResponses removes leading tool-role messages from the tail
// after a compaction split. This prevents the new context from starting with
// a ToolCallResponse that has no preceding ToolCall (which causes API errors).
func trimLeadingToolResponses(messages []*models.Message) []*models.Message {
	for i, msg := range messages {
		if msg.Role != "tool" {
			return messages[i:]
		}
	}
	return []*models.Message{}
}

// shortHex returns the first ~8 hex characters of b for concise log output.
func shortHex(b []byte) string {
	h := hex.EncodeToString(b)
	if len(h) > 8 {
		return h[:8]
	}
	return h
}
