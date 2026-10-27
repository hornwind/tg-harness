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

	// Step 5: merkle static-context change detection (gated). The detection
	// block only runs when EnableMerkleCompaction is true. The history read
	// here is local to the gate (only historyNonEmpty is consumed); step 6.9
	// performs its own independent read for message assembly.
	if m.opts.EnableMerkleCompaction {
		history, err := ctxBkt.GetCurrentContext("")
		if err != nil {
			return nil, fmt.Errorf("failed to read current context for merkle detection: %w", err)
		}
		historyNonEmpty := len(history) > 0

		changed, culprit, newEnvelope, currentRoot, storedRoot, err := detectContextChange(
			ctxBkt,
			systemPrompt,
			m.opts.AvailableAgents,
			m.opts.SkillsReminder,
			rulesIdx.Rules,
			m.opts.ForkToolCatalog,
			historyNonEmpty,
		)
		if err != nil {
			return nil, fmt.Errorf("merkle change detection failed: %w", err)
		}

		if changed {
			plan := m.splitForCompaction(chatID, ctxBkt, m.opts.AutoCompactionPercentage)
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
		// storedRoot is nil exactly in these cases (no stored envelope, empty
		// history, or legacy migration); detectContextChange always returns a
		// non-nil newEnvelope on success, so a len-only guard would write on
		// every Build.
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

	// Step 6: assemble messages in exact order.
	var allMessages []*models.Message

	// Pinned memory and compacted context are read once; miss-errors are
	// treated as empty content by the guards on the wraps below.
	compactedContext, _ := ctxBkt.Get(KeyCompactedContext)
	pinnedMemory, _ := ctxBkt.Get(KeyPinnedMemory)

	// 6.1 Base system prompt (bare text, no wrapper).
	allMessages = append(allMessages, &models.Message{
		Role: "system",
		Text: systemPrompt,
	})

	// 6.2 Pinned memory (skip when empty; never emit lone wrapper tags).
	if len(pinnedMemory) > 0 {
		allMessages = append(allMessages, &models.Message{
			Role: "system",
			Text: fmt.Sprintf("<pinned_memory>\n%s\n</pinned_memory>", string(pinnedMemory)),
		})
	}

	// 6.3 Compacted context (skip when empty).
	if len(compactedContext) > 0 {
		allMessages = append(allMessages, &models.Message{
			Role: "system",
			Text: fmt.Sprintf("<context_summary>\n%s\n</context_summary>", string(compactedContext)),
		})
	}

	// 6.4 Loaded skills: alphabetical by name, skip empty bodies, read-only
	// iteration over the caller's map.
	for _, name := range slices.Sorted(maps.Keys(m.opts.PersistedSkillsContent)) {
		body := m.opts.PersistedSkillsContent[name]
		if body == "" {
			continue
		}
		allMessages = append(allMessages, &models.Message{
			Role: "system",
			Text: fmt.Sprintf("<loaded_skill name=%q>\n%s\n</loaded_skill>", name, body),
		})
	}

	// 6.5 Available agents (skip when empty).
	if m.opts.AvailableAgents != "" {
		allMessages = append(allMessages, &models.Message{
			Role: "system",
			Text: fmt.Sprintf("<available_agents>\n%s\n</available_agents>", m.opts.AvailableAgents),
		})
	}

	// 6.6 Skills reminder (verbatim, skip when empty; caller already wraps it).
	if m.opts.SkillsReminder != "" {
		allMessages = append(allMessages, &models.Message{
			Role: "system",
			Text: m.opts.SkillsReminder,
		})
	}

	// 6.7 Rules: one <rule> system message per entry, already sorted.
	allMessages = append(allMessages, rulesToMessages(rulesIdx)...)

	// 6.7.5 Deferred-tool catalog: an injected, pre-rendered display
	// message. The same option string is hashed as the tool_catalog leaf of
	// the merkle static-context detection above, so a catalog change between
	// restarts triggers compaction on the next Build; the envelope write
	// itself happens in the detection block, not here. An empty option
	// value emits nothing, keeping legacy output byte-identical.
	if m.opts.ForkToolCatalog != "" {
		allMessages = append(allMessages, &models.Message{
			Role: "system",
			Text: m.opts.ForkToolCatalog,
		})
	}

	// 6.8 Example dialog: verbatim, original roles preserved.
	for i := range m.opts.ExampleDialogue {
		msg := m.opts.ExampleDialogue[i]
		allMessages = append(allMessages, &msg)
	}

	// 6.9 Live DB history (oldest-first). Drop any stale persisted
	// skills-reminder entry: Build emits a fresh copy at step 6.6, so a
	// persisted copy with identical text would be duplicated. Content-based
	// filter (Text equality plus Role=="system" for safety) -- not Username,
	// because Username="system_reminder" is shared with the wiki-index
	// message which has different text and must be preserved.
	history, err := ctxBkt.GetCurrentContext("")
	if err != nil {
		return nil, storeError("context build", chatID, "GetCurrentContext (history read)", err.Error())
	}
	for _, msg := range history {
		if m.opts.SkillsReminder != "" &&
			msg != nil &&
			msg.Role == "system" &&
			msg.Text == m.opts.SkillsReminder {
			m.logger.WithInt64("chatID", chatID).Info("dropping stale persisted skills-reminder")
			continue
		}
		allMessages = append(allMessages, msg)
	}

	// Step 7: convert to llms.MessageContent.
	chatMsgs := ModelToChatMessageBatch(allMessages, m.opts.CharacterName)
	contents := ChatMessagesToMessageContents(chatMsgs)

	validateToolCallHistory(contents)
	contents = sanitizeToolCallHistory(contents)

	// Step 8: return ready.
	return &BuildResult{
		Status:   BuildStatusReady,
		Messages: contents,
	}, nil
}

// --- splitForCompaction ---

// splitForCompaction reads history and splits at percentage without mutating
// storage. PrepareCompaction is a thin wrapper around it.
func (m *manager) splitForCompaction(chatID int64, ctxBkt models.ContextBucket, percentage int) *CompactionPlan {
	var list []*models.Message

	// 1. Prepend prior compacted_context as a synthetic user message if present.
	if compacted, err := ctxBkt.Get(KeyCompactedContext); err == nil && len(compacted) > 0 {
		list = append(list, &models.Message{
			Role:     "user",
			Text:     string(compacted),
			Username: "previous_compacted_context",
		})
	}

	// 2. Append current context.
	history, _ := ctxBkt.GetCurrentContext("")
	list = append(list, history...)

	// 3. Empty list -> nil plan fields.
	if len(list) == 0 {
		return &CompactionPlan{
			ChatID:     chatID,
			Head:       nil,
			Tail:       nil,
			Percentage: percentage,
		}
	}

	// 4. Split at percentage boundary; trim leading tool messages from tail.
	count := len(list) * percentage / 100
	head := list[:count]
	tail := trimLeadingToolResponses(list[count:])

	return &CompactionPlan{
		ChatID:     chatID,
		Head:       head,
		Tail:       tail,
		Percentage: percentage,
	}
}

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
