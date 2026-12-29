package msghandler

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/skills"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendmessage"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendsticker"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/wiki/pipeline"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

var (
	compactionPercentage = 82
)

// dreamingCaptureMu guards dreamingCapture, the callback published by
// SetDreamingCaptureFunc. Package-level state keeps the MessageHandler
// struct unchanged; the handler is a process-wide singleton, so there is
// exactly one capture callback per process.
var (
	dreamingCaptureMu sync.RWMutex
	dreamingCapture   ctxbuild.CaptureFunc
)

// SetDreamingCaptureFunc publishes or withdraws the dreaming capture
// callback applied to every manager newCtxManager constructs, reaching
// every msghandler compaction path that commits. Called at router wiring
// with a closure over the dreaming buffer and config; the compaction
// commit invokes the callback and never fails on its error.
func (mh *MessageHandler) SetDreamingCaptureFunc(fn ctxbuild.CaptureFunc) {
	dreamingCaptureMu.Lock()
	defer dreamingCaptureMu.Unlock()
	dreamingCapture = fn
}

// currentDreamingCapture returns the published callback, or nil when none
// is set (compaction managers then behave exactly as before).
func currentDreamingCapture() ctxbuild.CaptureFunc {
	dreamingCaptureMu.RLock()
	defer dreamingCaptureMu.RUnlock()
	return dreamingCapture
}

// filterToolCallMessages removes tool role messages and messages with tool calls
// from the slice. Used before summarization to avoid sending incomplete tool call
// sequences to the LLM.
func filterToolCallMessages(messages []*models.Message) []*models.Message {
	var filtered []*models.Message
	for _, msg := range messages {
		if msg.Role == "tool" {
			continue
		}
		if len(msg.ToolCalls) > 0 {
			continue
		}
		filtered = append(filtered, msg)
	}
	return filtered
}

// trimLeadingToolResponses removes leading tool-role messages from the slice.
// This prevents orphaned tool responses at the start of compacted context,
// which would cause LLM API errors (tool response without preceding tool_calls).
func trimLeadingToolResponses(messages []*models.Message) []*models.Message {
	for i, msg := range messages {
		if msg.Role != "tool" {
			return messages[i:]
		}
	}
	return []*models.Message{}
}

// newCtxManager constructs a minimal ctxbuild.Manager for the compaction path.
// Only the options the compaction surface actually needs are passed: the
// character name (kept for consistency with ctxBuild; it is inert on the
// compaction path because only Build reads it) and the archive
// base directory. ctxbuild appends the per-chat context_<chatID> segment
// internally, so the common base is all that is needed here. The dreaming
// capture callback, when published via SetDreamingCaptureFunc, is applied
// so every commit through this constructor captures.
func (mh *MessageHandler) newCtxManager() ctxbuild.Manager {
	opts := []ctxbuild.Option{
		ctxbuild.WithCharacterName(config.GetConfig().CharacterName),
		ctxbuild.WithArchiveDir("./archive"),
	}
	if backend, err := core.GetBackendRegistry().GetBackend("default"); err == nil && backend != nil {
		opts = append(opts, ctxbuild.WithChatTarget(backend.ChatOrigin()))
	}
	if capture := currentDreamingCapture(); capture != nil {
		opts = append(opts, ctxbuild.WithCompactionCapture(capture))
	}
	return ctxbuild.New(mh.storage, opts...)
}

// summarizeAndCommit runs the shared post-split tail of a compaction:
// summarize Head via the LLM, commit the compaction via ctxbuild, then fire
// the caller-side side effects that ctxbuild cannot perform itself (skills
// and agents reloads and the wiki pipeline trigger). All side-effect
// failures are non-fatal (Warn-and-continue).
func (mh *MessageHandler) summarizeAndCommit(
	ctx context.Context,
	mgr ctxbuild.Manager,
	chatID int64,
	plan *ctxbuild.CompactionPlan,
) error {
	var summary string
	if len(plan.Head) > 0 {
		var err error
		summary, err = mh.summarizeMessages(ctx, chatID, config.GetConfig().ContextCompactionPrompt, plan.Head)
		if err != nil {
			return fmt.Errorf("failed to summarize context before compaction: %w. The summarization step did not complete; compaction was aborted and the chat history was not modified. Retry the tool call, and if it persists inform the user the summarization backend may be unavailable", err)
		}
	}
	if err := mgr.CommitCompaction(ctx, chatID, summary, plan); err != nil {
		return fmt.Errorf("context compaction failed at the storage layer: %w. The chat history was not modified. Retry the tool call", err)
	}
	if err := skills.GetLoader().Scan(); err != nil {
		log.WithError(err).Warn("failed to reload skills after context compaction (non-fatal)")
	}
	if err := agents.GetLoader().Scan(); err != nil {
		log.WithError(err).Warn("failed to reload agents after context compaction (non-fatal)")
	}
	if cfg := config.GetConfig(); cfg != nil && cfg.ChatWiki.Enabled && cfg.ChatWiki.AutoCompile {
		go pipeline.Get().TriggerWikiPipeline(chatID)
	}
	return nil
}

func (mh *MessageHandler) contextCompaction(ctx context.Context, chatID int64, percentage int) error {
	if percentage <= 0 {
		return fmt.Errorf("percentage cannot be zero or negative")
	}
	mgr := mh.newCtxManager()
	plan, err := mgr.PrepareCompaction(ctx, chatID, percentage)
	if err != nil {
		return fmt.Errorf("context compaction failed at the storage layer: %w. The chat history was not modified. Retry the tool call", err)
	}
	return mh.summarizeAndCommit(ctx, mgr, chatID, plan)
}

// LEGACY implementation - kept commented for manual removal after the ctxbuild migration is verified.
/*
func (mh *MessageHandler) contextCompaction(ctx context.Context, chatID int64, percentage int) error {
	if percentage <= 0 {
		return fmt.Errorf("percentage cannot be zero or negative")
	}
	bucketName := strconv.FormatInt(chatID, 10)
	// Get context from database
	ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
	if err != nil {
		return fmt.Errorf("failed to get context bucket %s: %w", bucketName, err)
	}

	prevCompactedContext, err := ctxBkt.Get(compactedContextKey)
	if err != nil {
		log.Errorf("Error getting compacted context from DB: %v", err)
	}

	contextFromDB, err := ctxBkt.GetCurrentContext("")
	if err != nil {
		log.Errorf("Error getting context from DB: %v", err)
		return fmt.Errorf("failed to get current context: %w", err)
	}

	if len(contextFromDB) == 0 {
		log.Debug("Context from DB is empty, using system prompt only")
		return nil
	}

	currentContext := make([]*models.Message, 0, len(contextFromDB)+1)

	if len(prevCompactedContext) > 0 { // append previous compacted context to current context
		currentContext = append(currentContext, &models.Message{
			ID:       1,
			Role:     "user",
			Username: "previous_compacted_context",
			Text:     string(prevCompactedContext),
		})
	}

	currentContext = append(currentContext, contextFromDB...)

	compactionCount := len(currentContext) * percentage / 100
	compactionContext := currentContext[:compactionCount]
	contextTail := currentContext[compactionCount:]
	contextTail = trimLeadingToolResponses(contextTail)

	// Filter tool call messages from compactionContext before summarization.
	// compactionContext = filterToolCallMessages(compactionContext)

	var summarizedText string
	if len(compactionContext) == 0 {
		log.Debug("Compaction context empty after tool call filtering, skipping summarization")
		summarizedText = ""
	} else {
		compactionPrompt := config.GetConfig().ContextCompactionPrompt
		var err error
		summarizedText, err = mh.summarizeMessages(ctx, chatID, compactionPrompt, compactionContext)
		if err != nil {
			log.Errorf("Error summarizing messages: %v", err)
			return fmt.Errorf("failed to summarize messages: %w", err)
		}
	}

	// Store compacted context (always written, even when empty, to clear stale data)
	ctxBkt.Set(compactedContextKey, []byte(summarizedText))

	// Reload skills from disk to pick up any file changes before building new context
	if err := skills.GetLoader().Scan(); err != nil {
		log.WithError(err).Warn("failed to reload skills during context compaction")
		// Non-fatal: continue with compaction
	}

	newContext := make([]*models.Message, 0, len(contextTail)+2)
	// Start new context from summarized part
	// newContext = append(newContext, summarized)
	newContext = append(newContext, contextTail...)

	// Prepend skills system_reminder to new context
	skillMeta := skills.GetLoader().GetMeta()
	if len(skillMeta) > 0 {
		skillsList := skills.FormatSkillsMetadata(skillMeta)
		if rendered, err := skills.RenderSkillsReminder(skills.GetLoader().SkillsDir, skillsList); err != nil {
			log.WithError(err).Warn("failed to render skills system_reminder, skipping")
		} else {
			skillsMsg := &models.Message{
				Role:     "system",
				Username: "system_reminder",
				Text:     rendered,
			}
			newContext = append([]*models.Message{skillsMsg}, newContext...)
		}
	}

	// Skills injected once per fresh context (after compaction), replacing the former
	// per-turn buildContext injection to avoid re-sending skill content on every message.
	injectedCount := 0
	for _, skillName := range persistedSkills {
		// Skip if the skill is already present in the fresh context (prevents
		// duplicates when a prior injection survived into the kept tail).
		marker := fmt.Sprintf("<loaded_skill name=\"%s\">", skillName)
		alreadyPresent := false
		for _, m := range newContext {
			if m != nil && strings.Contains(m.Text, marker) {
				alreadyPresent = true
				break
			}
		}
		if alreadyPresent {
			continue
		}

		skill, err := skills.GetLoader().GetSkill(skillName)
		if err != nil {
			log.WithError(err).
				WithString("skillName", skillName).
				Warn("failed to load skill for context compaction, skipping")
			continue
		}

		newContext = append(newContext, &models.Message{
			ID:   0,
			Role: "system",
			Text: fmt.Sprintf("<loaded_skill name=\"%s\">\n%s\n</loaded_skill>", skillName, skill.Content),
		})
		injectedCount++
	}
	if injectedCount > 0 {
		log.WithInt("count", injectedCount).
			WithInt64("chatID", chatID).
			Debug("injected skills into fresh context after compaction")
	}

	ctxBkt.StoreAndSwitchContext("", newContext)

	// Archive uses original unfiltered head - tool call messages preserved for debugging.
	mh.archiveContextMessages(chatID, currentContext[:compactionCount])

	// Reset stored tokens to baseline (system prompt estimate)
	// This ensures next request uses appropriate default parameters
	if err := mh.storeContextLength(chatID, 512); err != nil {
		log.WithError(err).WithInt64("chatID", chatID).
			Warn("failed to reset context length after compaction")
		// Don't fail the compaction - token reset is non-critical
	} else {
		log.WithInt64("chatID", chatID).WithInt("resetTokens", 512).
			Debug("context length reset after compaction")
	}

	// Clear loaded skills during context rotation
	// This ensures fresh skill loading after compaction
	if err := ctxBkt.Set("loaded_skills", nil); err != nil {
		log.WithError(err).
			WithInt64("chatID", chatID).
			Warn("failed to clear loaded_skills during compaction")
		// Non-fatal: continue with compaction
	} else {
		log.WithInt64("chatID", chatID).Debug("cleared loaded_skills during context compaction")
	}

	// Reload agents during compaction
	if err := agents.GetLoader().Scan(); err != nil {
		log.WithError(err).Warn("failed to reload agents during context compaction")
		// Non-fatal: continue with compaction
	}

	// Trigger wiki pipeline (async, fire-and-forget)
	if cfg := config.GetConfig(); cfg != nil && cfg.ChatWiki.Enabled && cfg.ChatWiki.AutoCompile {
		log.WithInt64("chatID", chatID).Debug("triggering wiki pipeline (async, fire-and-forget)")
		go pipeline.Get().TriggerWikiPipeline(chatID)
	}

	return nil
}
*/

func (mh *MessageHandler) archiveContextMessages(chatID int64, messages []*models.Message) {
	if len(messages) == 0 {
		return
	}

	dir := fmt.Sprintf("./archive/context_%d", chatID)
	if err := os.MkdirAll(dir, 0755); err != nil {
		log.WithError(err).WithInt64("chatID", chatID).Warn("failed to create context archive directory")
		return
	}

	fileName := fmt.Sprintf("%s_%d.jsonl", time.Now().Format("2006-01-02-150405"), chatID)
	path := filepath.Join(dir, fileName)

	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0644)
	if err != nil {
		log.WithError(err).WithString("path", path).Warn("failed to open context archive file")
		return
	}
	defer func() {
		if err := f.Close(); err != nil {
			log.WithError(err).WithString("path", path).Warn("failed to close context archive file")
		}
	}()

	encoder := json.NewEncoder(f)
	for _, msg := range messages {
		if err := encoder.Encode(msg); err != nil {
			log.WithError(err).Warn("failed to encode message to context archive")
		}
	}

	if err := f.Sync(); err != nil {
		log.WithError(err).WithString("path", path).Warn("failed to sync context archive file")
		return
	}

	log.WithString("path", path).
		WithInt("messages", len(messages)).
		WithInt64("chatID", chatID).
		Info("context archived after compaction")
}

// CompactContextWithInstructions performs context compaction with custom summarization instructions.
//
// This method implements the context compaction tool functionality, allowing the AI to proactively
// request conversation context reduction when it grows too large. The compaction uses a fixed 75%
// percentage (same as auto-compaction) and accepts custom instructions for the summarization process.
//
// The instructions parameter allows the AI to specify what aspects of the conversation to focus on
// during summarization (e.g., "preserve technical decisions", "focus on action items", "keep API details").
//
// Parameters:
//   - ctx: Context for operation cancellation and timeout handling
//   - chatID: Unique identifier for the chat whose context should be compacted
//   - instructions: Custom instructions for the summarization process
//
// Returns:
//   - error: Error if context bucket access, summarization, or storage fails
//
// Compaction Strategy:
// 1. Retrieve current context from database
// 2. Handle empty context gracefully (returns nil, no error)
// 3. Calculate compaction count: 75% of context length
// 4. Summarize the first 75% with custom instructions
// 5. Create new context: [summary] + [remaining 25%]
// 6. Persist via StoreAndSwitchContext
//
// Error Handling:
// - Empty context returns nil (graceful no-op)
// - Storage failures return wrapped error
// - Summarization failures return wrapped error
func (mh *MessageHandler) CompactContextWithPinnedMemory(
	ctx context.Context,
	chatID int64,
	memory string,
) error {
	ctxBkt, err := mh.storage.GetCtxBucket(strconv.FormatInt(chatID, 10))
	if err != nil {
		return fmt.Errorf("failed to open chat storage bucket for pinned-memory compaction: %w. The chat history was not modified. Retry the tool call; if it persists, the database may be unavailable", err)
	}
	contextFromDB, err := ctxBkt.GetCurrentContext("")
	if err != nil {
		return fmt.Errorf("failed to read current chat history before pinned-memory compaction: %w. The chat history was not modified. Retry the tool call", err)
	}
	// Preserve the legacy tool contract: empty history short-circuits before
	// pinned memory is set or compaction runs. Pinned memory MUST NOT be
	// written on empty history.
	if len(contextFromDB) == 0 {
		log.WithInt64("chatID", chatID).
			Debug("Context from DB is empty, nothing to compact")
		return nil
	}
	mgr := mh.newCtxManager()
	plan, err := mgr.CompactContextWithPinnedMemory(ctx, chatID, memory)
	if err != nil {
		return fmt.Errorf("failed to prepare pinned-memory compaction at the storage layer: %w. The chat history was not modified. Retry the tool call", err)
	}
	if err := mh.summarizeAndCommit(ctx, mgr, chatID, plan); err != nil {
		return fmt.Errorf("pinned-memory compaction failed: %w", err)
	}
	log.WithInt64("chatID", chatID).
		WithString("memory", memory).
		Info("context compacted with pinned memory")

	return nil
}

// ForceCompaction runs the plain 75/25 head/tail context compaction for a
// chat on demand (the Telegram /compact command). No pinned_memory is
// written, and unlike the automatic size-trigger path it refuses to commit
// a compaction that would summarize nothing.
//
// Returns compacted=false with a nil error when there is nothing worth
// compacting: the chat history is empty, or the prepared split leaves the
// to-summarize part empty (history smaller than the split). Both no-op
// cases leave storage completely untouched. Returns compacted=true after
// the shared summarize-and-commit tail commits. Errors are self-contained
// and human-facing: they name the chat, describe the cause, and state that
// the history was not modified.
func (mh *MessageHandler) ForceCompaction(ctx context.Context, chatID int64) (bool, error) {
	return mh.forceCompaction(ctx, chatID, autoCompactPercentage)
}

// ForceFullCompaction runs the 100% variant of the on-demand context
// compaction (the Telegram /cleanup_context command). No pinned_memory is
// written. The whole history plus the previous compacted_context summary
// is summarized into a fresh compacted_context and the live history is
// cleared.
//
// With a non-empty history the prepared split never leaves the
// to-summarize part empty, so the only no-op is an empty chat history
// (compacted=false, storage completely untouched). Returns compacted=true
// after the shared summarize-and-commit tail commits. Errors are
// self-contained and human-facing, identical to ForceCompaction.
func (mh *MessageHandler) ForceFullCompaction(ctx context.Context, chatID int64) (bool, error) {
	return mh.forceCompaction(ctx, chatID, fullCompactPercentage)
}

// forceCompaction is the shared body of the on-demand compaction commands:
// it prepares the percentage head/tail split of the chat history and runs
// the shared summarize-and-commit tail with the result. The empty-history
// and empty-Head gates and the error wording are identical for every
// percentage.
func (mh *MessageHandler) forceCompaction(ctx context.Context, chatID int64, percentage int) (bool, error) {
	ctxBkt, err := mh.storage.GetCtxBucket(strconv.FormatInt(chatID, 10))
	if err != nil {
		return false, fmt.Errorf("context compaction failed for chat %d: could not open chat storage: %v. The context is unchanged; retry the command or continue chatting", chatID, err)
	}
	contextFromDB, err := ctxBkt.GetCurrentContext("")
	if err != nil {
		return false, fmt.Errorf("context compaction failed for chat %d: could not read chat history: %v. The context is unchanged; retry the command or continue chatting", chatID, err)
	}
	if len(contextFromDB) == 0 {
		log.WithInt64("chatID", chatID).
			Debug("Context from DB is empty, nothing to compact")
		return false, nil
	}
	mgr := mh.newCtxManager()
	plan, err := mgr.PrepareCompaction(ctx, chatID, percentage)
	if err != nil {
		return false, fmt.Errorf("context compaction failed for chat %d: could not prepare the compaction plan: %v. The context is unchanged; retry the command or continue chatting", chatID, err)
	}
	// Unlike the automatic path, refuse to commit an empty compaction:
	// summarizeAndCommit would still rewrite the history keys even when
	// the split leaves nothing to summarize.
	if len(plan.Head) == 0 {
		log.WithInt64("chatID", chatID).
			Debug("Prepared compaction head is empty, nothing to compact")
		return false, nil
	}
	if err := mh.summarizeAndCommit(ctx, mgr, chatID, plan); err != nil {
		return false, rewrapForChatUser(chatID, err)
	}
	log.WithInt64("chatID", chatID).
		Info("context compacted on demand")

	return true, nil
}

// rewrapForChatUser strips the LLM-tool phrasing ("Retry the tool call")
// from compaction-tail errors and returns a self-contained, human-facing
// message for a user who typed a slash command. The tail always wraps its
// root cause with %w exactly once, so Unwrap yields the real cause; if it
// ever does not, fall back to a cause-less message rather than leak the
// tool wording.
func rewrapForChatUser(chatID int64, err error) error {
	cause := errors.Unwrap(err)
	if cause == nil {
		return fmt.Errorf("context compaction failed for chat %d: the compaction step failed. The context is unchanged; retry the command or continue chatting", chatID)
	}
	return fmt.Errorf("context compaction failed for chat %d: %v. The context is unchanged; retry the command or continue chatting", chatID, cause)
}

// LEGACY implementation - kept commented for manual removal after the ctxbuild migration is verified.
/*
func (mh *MessageHandler) CompactContextWithPinnedMemory(
	ctx context.Context,
	chatID int64,
	memory string,
) error {
	bucketName := strconv.FormatInt(chatID, 10)

	// Get context from database
	ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
	if err != nil {
		return fmt.Errorf("failed to get context bucket %s: %w", bucketName, err)
	}

	contextFromDB, err := ctxBkt.GetCurrentContext("")
	if err != nil {
		return fmt.Errorf("failed to get current context: %w", err)
	}

	if len(contextFromDB) == 0 {
		log.WithInt64("chatID", chatID).
			Debug("Context from DB is empty, nothing to compact")
		return nil
	}

	if err := ctxBkt.Set(pinnedMemoryKey, []byte(memory)); err != nil {
		return fmt.Errorf("failed to set pinned memory: %w", err)
	}

	if err := mh.contextCompaction(ctx, chatID, compactionPercentage); err != nil {
		return fmt.Errorf("failed to compact context: %w", err)
	}

	log.WithInt64("chatID", chatID).
		WithInt("originalCount", len(contextFromDB)).
		// WithInt("compactedCount", compactionCount).
		// WithInt("newCount", len(newContext)).
		WithString("memory", memory).
		Info("context compacted with pinned memory")

	return nil
}
*/

// summarizeMessagesWithInstructions summarizes messages with custom instructions.
//
// This helper method wraps the existing summarizeMessages functionality, integrating custom
// instructions into the summarization process. The instructions are appended to the system
// prompt to guide the AI's summarization focus (e.g., "preserve technical decisions",
// "focus on action items", "keep API details").
//
// Parameters:
//   - ctx: Context for operation cancellation and timeout handling
//   - chatID: Unique identifier for the chat (used for logging and backend selection)
//   - messages: Slice of messages to be summarized
//   - instructions: Custom instructions for the summarization process
//
// Returns:
//   - string: AI-generated summary of the messages
//   - error: Error if backend retrieval, summarization, or tool execution fails
//
// Implementation Strategy:
// The method creates a modified system prompt by appending the instructions to the base
// summarization prompt. This allows the AI to use the instructions during the summarization
// process rather than just prepending them to the result.
func (mh *MessageHandler) summarizeMessagesWithInstructions(
	ctx context.Context,
	chatID int64,
	messages []*models.Message,
	instructions string,
) (string, error) {
	ctx = requeststate.WithToolScope(ctx, requeststate.ScopeSummarization)
	if len(messages) == 0 {
		log.WithInt64("chatID", chatID).
			Debug("No messages to summarize with instructions")
		return "", nil
	}

	log.WithInt64("chatID", chatID).
		WithString("operation", "summarizeMessagesWithInstructions").
		WithString("instructions", instructions).
		Debug("Starting message summarization with instructions")

	// Retrieve the summarization AI backend from the global registry
	backend, err := core.GetBackendRegistry().GetBackendByPurpose(models.ModelPurposeSummarization)
	if err != nil {
		log.WithInt64("chatID", chatID).
			WithError(err).
			Error("Failed to get summarization AI backend")
		return "", fmt.Errorf("failed to get AI backend: %w", err)
	}
	llm := backend.GetLLM()
	if llm == nil {
		log.WithInt64("chatID", chatID).
			Error("AI backend is nil")
		return "", fmt.Errorf("AI backend is nil")
	}

	// This helper runs while the outer conversation's tracker binding is
	// live: bind a fresh helper tracker from this backend's capacity so the
	// helper's usage, capacity, and watermark stay separate from the outer
	// conversation's. The fresh binding shadows the outer one for this
	// helper's scope only.
	ctx = contextstatus.Bind(ctx, contextstatus.New(int64(backend.GetContextLength()), contextstatus.InjectOn))

	// Build modified system prompt with instructions
	baseSummarizationPrompt := config.GetConfig().SummarizationPrompt
	modifiedPrompt := baseSummarizationPrompt
	if instructions != "" {
		modifiedPrompt = fmt.Sprintf("%s\n\nAdditional Instructions: %s", baseSummarizationPrompt, instructions)
	}

	msgs := []llms.MessageContent{
		{
			Role: llms.ChatMessageTypeSystem,
			Parts: []llms.ContentPart{
				llms.TextPart(modifiedPrompt),
			},
		},
	}

	// Efficiently concatenate message texts with usernames for context preservation
	var builder strings.Builder
	for _, msg := range messages {
		text, err := attributedVisibleText(msg)
		if err != nil {
			return "", fmt.Errorf("failed to render message for summary: %w", err)
		}
		builder.WriteString(text)
		builder.WriteByte('\n')
	}
	conversationText := builder.String()

	log.WithInt64("chatID", chatID).
		WithInt("messageCount", len(messages)).
		Debug("Concatenated messages for summarization with instructions")

	// Add the conversation as a user message
	msgs = append(msgs, llms.MessageContent{
		Role: llms.ChatMessageTypeHuman,
		Parts: []llms.ContentPart{
			llms.TextPart(conversationText),
		},
	})

	// Get tools from tool executor (only thinking tools for summarization)
	var toolsList []llms.Tool
	if mh.toolExecutor != nil {
		toolsList = mh.toolExecutor.GetToolSchemas(tools.WithoutTools(sendmessage.Name, sendsticker.Name, imageGenerationToolName, executeCommandToolName, shellInfoToolName))
		log.WithInt("toolsCount", len(toolsList)).Debug("Loaded thinking tools from executor for summarization with instructions")
	} else {
		toolsList = make([]llms.Tool, 0)
		log.Warn("No tool executor available for summarization, using empty tool list")
	}

	// Generate summary using GenerateContent with tools.
	// Compaction summarization tokens are NOT recorded as chat-scoped
	// tokens, so recordTokens is false; only latency is observed.
	backendName := backend.GetName()
	if backendName == "" {
		backendName = "unknown"
		log.WithString("component", "metrics").
			WithString("backend", backendName).
			Warn("backend name empty; falling back to unknown")
	}
	resp0, err := trackLLMCall(chatID, backendName, false, func() (*llms.ContentResponse, error) {
		return generatePooled(
			ctx,
			backend,
			msgs,
			llms.WithTemperature(
				float64(backend.GetTemperature())),
			llms.WithTools(toolsList),
			llms.WithThinkingBudget(65536),
			llms.WithReturnThinking(true),
			llms.WithThinkingMode(backend.GetThinkingMode()),
		)
	})
	if err != nil {
		log.WithInt64("chatID", chatID).
			WithError(err).
			Error("Failed to generate AI summary with instructions")
		return "", fmt.Errorf("failed to generate summary: %w", err)
	}

	// Handle tool calls if present
	historyptr := &msgs
	// Use fixed backend parameters for summarization (not context-scaled)
	summarizationParams := core.ScaledParameters{
		Temperature:      float64(backend.GetTemperature()),
		TopP:             float64(backend.GetTopP()),
		FrequencyPenalty: float64(backend.GetFrequencyPenalty()),
		PresencePenalty:  float64(backend.GetPresencePenalty()),
	}
	resp, err := mh.toolCallHandler(ctx, chatID, backend, historyptr, &toolsList, resp0, summarizationParams, false, nil, nil, generatePooled)
	if err != nil {
		log.WithInt64("chatID", chatID).
			WithError(err).
			Error("Summarization toolCallHandler failed with instructions")
		return "", fmt.Errorf("process failed in toolCallHandler during summarization: %w", err)
	}

	// Extract the summary content
	summary := resp.Choices[0].Content
	if strings.TrimSpace(summary) == "" {
		log.WithInt64("chatID", chatID).
			Warn("LLM returned empty summary during summarization with instructions")
		return "", fmt.Errorf("LLM returned empty summary")
	}

	log.WithInt64("chatID", chatID).
		WithInt("summaryLength", len(summary)).
		Debug("Generated AI summary with instructions")

	return summary, nil
}
