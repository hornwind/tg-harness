// Package sessioncompact implements repository-independent, in-memory
// history compaction for a running agent session. It exposes the instrument
// as a lightweight-agent compaction hook: dual-signal trigger, pinned-prefix
// split, verbatim markdown archive written before any mutation, a bare LLM
// cleanup pass, an in-place history rebuild with a read-back reminder, and a
// storm guard that aborts the loop after repeated ineffective attempts.
//
// The instrument is generic: identity (archive file name), backend, context
// length, and configuration are constructor-injected; nothing about a
// specific session type is hard-coded. One Compactor serves exactly one
// session; its state is single-goroutine by the hook contract.
package sessioncompact

import (
	"context"
	"fmt"
	"path/filepath"
	"strings"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"go.uber.org/zap"

	"github.com/hornwind/tg-harness/pkg/config"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// defaultCleanupPrompt is used when the configured cleanup prompt is empty.
const defaultCleanupPrompt = `You are a session-history compactor.
The user message contains the verbatim transcript of the older part of a working AI session.
Produce a faithful, information-dense summary that preserves, in order of importance:
1. Decisions made and their rationale.
2. File paths, identifiers, commands, URLs, and configuration values.
3. Tool interactions that produced load-bearing results (what was called, with which arguments, what came back).
4. Exact error messages and their resolutions.
5. Open questions and pending work.
Do not editorialize and do not omit concrete details; the summary fully replaces the transcript in the working context.`

// Compactor holds the per-session compaction state. Its hook runs on the
// agent's single-goroutine tool loop, so no locking is needed - but a
// Compactor must never be shared across sessions.
type Compactor struct {
	cfg          config.CompactionConfig
	backend      llms.Model
	contextLen   int
	identity     string
	chatID       int64
	logger       *logging.Logger
	thinkingMode llms.ThinkingMode // supplied by the constructing site; drives the cleanup call's mode option

	// seq numbers archive files within the session.
	seq int

	// ineffective counts consecutive compaction attempts that produced no
	// durable reduction. Any compaction proven effective (the next hook
	// check is below the trigger) resets it.
	ineffective int

	// pendingEval marks that a rebuild happened and is awaiting the next
	// trigger check to be judged effective or ineffective.
	pendingEval bool

	// writeFile is the archive write seam; overridable in tests.
	writeFile func(path string, data []byte) error
}

// New creates a Compactor for one session. Ratios are clamped into (0, 1];
// the identity is sanitized for use as a file-name prefix. The thinking
// mode must be supplied by the constructing site; there is no default here.
func New(cfg config.CompactionConfig, backend llms.Model, contextLength int, identity string, chatID int64, logger *logging.Logger, thinkingMode llms.ThinkingMode) *Compactor {
	if cfg.TriggerRatio <= 0 || cfg.TriggerRatio > 1 {
		cfg.TriggerRatio = 0.75
	}
	if cfg.CompactRatio <= 0 || cfg.CompactRatio > 1 {
		cfg.CompactRatio = 0.5
	}
	if cfg.CharFallbackCeiling <= 0 {
		cfg.CharFallbackCeiling = 400000
	}
	if cfg.ArchiveDir == "" {
		cfg.ArchiveDir = "./orchestrator_archive"
	}
	return &Compactor{
		cfg:          cfg,
		backend:      backend,
		contextLen:   contextLength,
		identity:     sanitizeIdentity(identity),
		chatID:       chatID,
		logger:       logger,
		thinkingMode: thinkingMode,
		writeFile:    writeFileAtomically,
	}
}

// Hook returns the compaction hook to pass to lightweight.WithCompactionHook.
func (c *Compactor) Hook() lightweight.CompactionHook {
	return c.compact
}

// compact runs one trigger evaluation and, when the session is over its
// limit, one archive-split-cleanup-rebuild cycle. All failures are
// fail-open (logged, history untouched) except the storm sentinel.
func (c *Compactor) compact(ctx context.Context, history *[]llms.MessageContent, generationInfo map[string]any) error {
	signal, fires := c.triggerFires(*history, generationInfo)

	if !fires {
		if c.pendingEval {
			// The previous rebuild got the session below the trigger: it was
			// effective, so the ineffective streak is broken.
			c.ineffective = 0
			c.pendingEval = false
			c.log().WithString("signal", signal).Info("compaction confirmed effective")
		}
		return nil
	}

	if c.pendingEval {
		// The previous rebuild left the session still over the trigger.
		c.pendingEval = false
		c.ineffective++
		c.log().WithInt("ineffective_attempts", c.ineffective).
			Warn("compaction was ineffective: trigger still fires after rebuild")
		if err := c.stormError(); err != nil {
			return err
		}
	}

	return c.attempt(ctx, history, signal)
}

// attempt performs the split, archive, cleanup, and rebuild. Every known-
// ineffective outcome increments the storm counter and fails open.
func (c *Compactor) attempt(ctx context.Context, history *[]llms.MessageContent, signal string) error {
	pinEnd := pinnedPrefixLen(*history)
	unpinned := (*history)[pinEnd:]

	headCount := int(float64(len(unpinned)) * c.cfg.CompactRatio)
	if len(unpinned) == 0 || headCount == 0 {
		c.ineffective++
		c.log().WithInt("ineffective_attempts", c.ineffective).
			WithString("signal", signal).
			Warn("compaction ineffective: nothing splittable under the pinned prefix")
		return c.stormError()
	}

	head := unpinned[:headCount]
	tail := trimLeadingToolResponses(unpinned[headCount:])
	if len(tail) == 0 {
		c.ineffective++
		c.log().WithInt("ineffective_attempts", c.ineffective).
			WithString("signal", signal).
			Warn("compaction ineffective: tail empty after trimming orphaned tool responses")
		return c.stormError()
	}

	// Write the archive BEFORE mutating history: while the write can fail,
	// the in-memory history is the fallback and must stay intact.
	c.seq++
	path := filepath.Join(c.cfg.ArchiveDir, fmt.Sprintf("%s_%03d.md", c.identity, c.seq))
	if err := writeArchive(c.writeFile, path, head); err != nil {
		c.ineffective++
		c.log().WithInt("ineffective_attempts", c.ineffective).
			WithString("signal", signal).
			WithString("path", path).
			WithError(err).
			Warn("compaction failed: archive could not be written; history left untouched")
		return c.stormError()
	}

	// Cleanup pass: no tools and no thinking budget; only the
	// construction-supplied thinking mode. Errors or empty output degrade
	// to a reminder-only system message; the archive file remains the
	// source of truth for the removed content.
	cleanup := c.cleanupHead(ctx, head)

	// Rebuild: pinned prefix + one system message + trimmed tail. The tail
	// never starts with a tool response, keeping the history a valid
	// message sequence.
	rebuilt := make([]llms.MessageContent, 0, pinEnd+1+len(tail))
	rebuilt = append(rebuilt, (*history)[:pinEnd]...)
	rebuilt = append(rebuilt, llms.MessageContent{
		Role: llms.ChatMessageTypeSystem,
		Parts: []llms.ContentPart{
			llms.TextContent{Text: c.compactionMessage(cleanup, path)},
		},
	})
	rebuilt = append(rebuilt, tail...)
	*history = rebuilt
	c.pendingEval = true

	c.log().WithString("signal", signal).
		WithInt("archived_messages", len(head)).
		WithString("path", path).
		WithBool("cleanup_ok", cleanup != "").
		WithInt("history_length", len(*history)).
		Info("compaction completed")
	return nil
}

// triggerFires evaluates the dual-signal trigger and returns which signal
// decided (for audit logging) and whether compaction is due. Either signal
// firing triggers a compaction.
func (c *Compactor) triggerFires(history []llms.MessageContent, generationInfo map[string]any) (string, bool) {
	tokens, ok := extractTotalTokens(generationInfo)
	if ok && c.contextLen > 0 {
		ratio := float64(tokens) / float64(c.contextLen)
		if ratio >= c.cfg.TriggerRatio {
			return "tokens", true
		}
	}
	if c.charCount(history) >= c.cfg.CharFallbackCeiling {
		return "chars", true
	}
	return "none", false
}

// extractTotalTokens reads GenerationInfo["TotalTokens"] defensively: the
// value may arrive as any numeric type depending on the provider path, and
// 0/missing/unparseable all mean the token signal is unavailable.
func extractTotalTokens(generationInfo map[string]any) (int64, bool) {
	if generationInfo == nil {
		return 0, false
	}
	raw, present := generationInfo["TotalTokens"]
	if !present {
		return 0, false
	}
	switch v := raw.(type) {
	case int:
		return int64(v), v > 0
	case int32:
		return int64(v), v > 0
	case int64:
		return v, v > 0
	case uint64:
		return int64(v), v > 0
	case float64:
		return int64(v), v > 0
	case float32:
		return int64(v), v > 0
	case string:
		var parsed int64
		if _, err := fmt.Sscanf(v, "%d", &parsed); err != nil {
			return 0, false
		}
		return parsed, parsed > 0
	default:
		return 0, false
	}
}

// charCount is the fallback signal: the total rendered length of the
// in-memory history.
func (c *Compactor) charCount(history []llms.MessageContent) int {
	return len(renderTranscript(history))
}

// cleanupHead runs the bare cleanup call over the flattened head text.
// Returns the cleaned-up text, or "" when the pass degraded.
func (c *Compactor) cleanupHead(ctx context.Context, head []llms.MessageContent) string {
	prompt := c.cfg.CleanupPrompt
	if prompt == "" {
		prompt = defaultCleanupPrompt
	}
	msgs := []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem, prompt),
		llms.TextParts(llms.ChatMessageTypeHuman, renderTranscript(head)),
	}
	resp, err := c.backend.GenerateContent(ctx, msgs, llms.WithThinkingMode(c.thinkingMode))
	if err != nil {
		c.log().WithError(err).Warn("cleanup pass failed; degrading to reminder-only compaction message")
		return ""
	}
	if resp == nil || len(resp.Choices) == 0 || strings.TrimSpace(resp.Choices[0].Content) == "" {
		c.log().Warn("cleanup pass returned empty output; degrading to reminder-only compaction message")
		return ""
	}
	return resp.Choices[0].Content
}

// compactionMessage builds the post-compaction system message: the cleanup
// output (when available) followed by the archive reminder. The reminder
// must always name the archive path and how to read it back.
func (c *Compactor) compactionMessage(cleanup, path string) string {
	abs, err := filepath.Abs(path)
	if err != nil {
		abs = path
	}
	var sb strings.Builder
	if cleanup != "" {
		sb.WriteString(cleanup)
		sb.WriteString("\n\n")
	}
	fmt.Fprintf(&sb,
		"Earlier session history was compacted.\nThe verbatim transcript of the archived older part of this session (messages, tool calls with their arguments, and tool responses) is stored at %s.\nWhen you need a detail from the archived part, read that file back with the available file-read tools.",
		abs,
	)
	return sb.String()
}

// stormError returns the loop-aborting sentinel once the ineffective streak
// reaches the threshold, nil otherwise.
func (c *Compactor) stormError() error {
	if c.ineffective >= 2 {
		return fmt.Errorf("%w: %d consecutive ineffective compaction attempts", lightweight.ErrCompactionStorm, c.ineffective)
	}
	return nil
}

// log returns the component-tagged logger. When no logger was injected, a
// no-op logger is returned so call sites never need nil guards.
func (c *Compactor) log() *logging.Logger {
	if c.logger == nil {
		return &logging.Logger{SugaredLogger: zap.NewNop().Sugar()}
	}
	return c.logger.
		WithString("component", "sessioncompact").
		WithInt64("chat_id", c.chatID).
		WithString("session_id", c.identity)
}

// pinnedPrefixLen returns the length of the never-archived pinned prefix:
// the maximal leading run of system messages plus the first human message
// that follows it. Flattening the static prefix would lobotomize the
// session on its first compaction, so it is preserved verbatim.
func pinnedPrefixLen(history []llms.MessageContent) int {
	i := 0
	for i < len(history) && history[i].Role == llms.ChatMessageTypeSystem {
		i++
	}
	if i < len(history) && history[i].Role == llms.ChatMessageTypeHuman {
		i++
	}
	return i
}

// trimLeadingToolResponses removes the ENTIRE leading run of tool-role
// messages from the tail after a compaction split, keeping parallel
// multi-call groups intact: one assistant multi-tool-call turn yields
// several consecutive tool messages, and a cut may land inside that run.
// Without this trim the rebuilt history would start with a ToolCallResponse
// whose requesting tool call was archived away, which providers reject.
func trimLeadingToolResponses(messages []llms.MessageContent) []llms.MessageContent {
	for i, msg := range messages {
		if msg.Role != llms.ChatMessageTypeTool {
			return messages[i:]
		}
	}
	return []llms.MessageContent{}
}

// sanitizeIdentity keeps archive file names free of path separators and
// other filesystem-hostile characters. Identities are internally generated,
// but defense here guarantees no path traversal even if generation changes.
func sanitizeIdentity(identity string) string {
	var sb strings.Builder
	for _, r := range identity {
		switch {
		case r >= 'a' && r <= 'z', r >= 'A' && r <= 'Z', r >= '0' && r <= '9', r == '-', r == '_':
			sb.WriteRune(r)
		default:
			sb.WriteRune('_')
		}
	}
	return sb.String()
}
