package msghandler

import (
	"context"
	"encoding/binary"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/ctxwiring"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/skills"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/prompts"
	parameterscaling "github.com/hornwind/tg-harness/pkg/parameter-scaling"
	"github.com/hornwind/tg-harness/pkg/utils"
)

var (
	autoCompactPercentage = 75
	// fullCompactPercentage is the 100% split behind /cleanup_context: the
	// whole history is summarized, leaving an empty live tail.
	fullCompactPercentage = 100
	// autoCompactTriggerPercentage = 75
	persistedSkills = []string{
		"improved-thinking",
	}
)

func (mh *MessageHandler) HandleInternalThinking(ctx context.Context, chatID int64, carriage *models.Carriage) error {
	msgToSave := carriage.Msg
	msgToSave.Role = "system"
	msgsToStore := make([]models.Message, 0, 1)

	if strings.TrimSpace(msgToSave.Text) == "" {
		log.WithString("LLM returned empty response, skipping message creation", msgToSave.Text).Warn()
	} else {
		msgsToStore = append(msgsToStore, *msgToSave)
	}

	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
	if err != nil {
		return fmt.Errorf("failed to get context bucket %s: %w", bucketName, err)
	}

	if err := ctxBkt.StoreMessages("", msgsToStore); err != nil {
		return fmt.Errorf("failed to store messages: %w", err)
	}
	return nil
}

// calculateScaledParameters calculates scaled parameters based on context utilization.
// It centralizes the scaling logic for reuse across handlers.
//
// Parameters:
//   - ctx: Request context
//   - chatID: Chat identifier
//   - backend: AI backend to use for scaling
//
// Returns:
//   - scaledParams: Scaled parameters from backend.GetScaledParameters(utilization)
//   - err: Error if occurred
//
// Logging:
//   - Debug level to avoid spam in production
//   - Includes all scaled values for debugging
//   - Includes utilization percentage in log
func (mh *MessageHandler) calculateScaledParameters(chatID int64, backend *core.Backend) (core.ScaledParameters, error) {
	// Get stored token count
	storedTokens, err := mh.getStoredContextLength(chatID)
	if err != nil {
		log.WithError(err).WithInt64("chatID", chatID).Warn("failed to get stored tokens")
		return core.ScaledParameters{}, err
	}

	// Get context length from backend (0 means no scaling config)
	contextLength := backend.GetContextLength()
	if contextLength <= 0 {
		log.Warn("backend context length is 0, returning defaults")
		// Return defaults when no context length configured
		return backend.GetScaledParameters(0), nil
	}

	// Calculate utilization using stored tokens and context length
	utilization := parameterscaling.Ratio(storedTokens, int(float64(contextLength)))
	scaledParams := backend.GetScaledParameters(utilization)

	log.WithInt("chatID", int(chatID)).
		WithInt("storedTokens", storedTokens).
		WithInt("contextLength", contextLength).
		WithFloat64("utilization", utilization).
		WithFloat64("temperature", scaledParams.Temperature).
		WithFloat64("topP", scaledParams.TopP).
		WithFloat64("frequencyPenalty", scaledParams.FrequencyPenalty).
		WithFloat64("presencePenalty", scaledParams.PresencePenalty).
		Debug("calculated scaled parameters")

	return scaledParams, nil
}

func (mh *MessageHandler) ctxBuild(ctx context.Context, chatID int64, injectEphemeralSkills []string, extraOpts ...ctxbuild.Option) ([]llms.MessageContent, ctxbuild.Composition, error) {
	ctxManager := ctxwiring.NewManager(mh.storage, config.GetConfig().EnableMerkleCompaction, requeststate.ScopeMain, extraOpts...)

	buldResult, err := ctxManager.Build(ctx, chatID)
	if err != nil {
		return nil, ctxbuild.Composition{}, err
	}

	// Honor the discriminated-union contract documented in pkg/ctxbuild/doc.go.
	// When Build detects a static-context change, it returns PendingCompaction
	// with a CompactionPlan. The caller must summarize the plan's Head via LLM,
	// commit the compaction, then re-Build to obtain the compacted history.
	if buldResult.Status == ctxbuild.BuildStatusPendingCompaction {
		if err := mh.summarizeAndCommit(ctx, ctxManager, chatID, buldResult.PendingCompaction); err != nil {
			return nil, ctxbuild.Composition{}, fmt.Errorf(
				"failed to summarize and commit static-context compaction: %w. The chat history was not modified; the next request will retry change detection",
				err,
			)
		}
		buldResult, err = ctxManager.Build(ctx, chatID)
		if err != nil {
			return nil, ctxbuild.Composition{}, err
		}
		// Guard: if the rebuild STILL returns PendingCompaction, something went
		// wrong (e.g., CommitCompaction failed silently). Return an error rather
		// than returning nil messages.
		if buldResult.Status == ctxbuild.BuildStatusPendingCompaction {
			return nil, ctxbuild.Composition{}, fmt.Errorf(
				"static-context compaction did not converge: Build returned PendingCompaction again after summarizeAndCommit. The compaction commit succeeded (history was compacted) but the merkle envelope was not persisted, so change detection re-fired. The next request will retry envelope persistence",
			)
		}
	}

	history := buldResult.Messages

	if len(injectEphemeralSkills) > 0 {
		loader := skills.GetLoader()
		for _, skillName := range injectEphemeralSkills {
			skill, err := loader.GetSkill(skillName)
			if err != nil {
				log.WithError(err).
					WithString("skillName", skillName).
					Warn("failed to load additional skill for context injection, skipping")
				continue
			}

			history = append(history, llms.MessageContent{
				Role: llms.ChatMessageTypeSystem,
				Parts: []llms.ContentPart{llms.TextContent{
					Text: fmt.Sprintf("<loaded_skill name=\"%s\">\n%s\n</loaded_skill>", skillName, skill.Content),
				}},
			})
		}
	}

	c := buldResult.Composition
	c.EligibleInherited += len(history) - len(buldResult.Messages)
	return history, c, nil
}

func (mh *MessageHandler) buildContext(chatID int64, addSkills []string) ([]llms.ChatMessage, error) {
	ccm := make([]*models.Message, 0, 100)

	bucketName := strconv.FormatInt(chatID, 10)

	mainSystemPromptFilePath := config.GetConfig().MainSystemPromptFilePath
	mainSystemPrompt, err := utils.ReadFile(mainSystemPromptFilePath)
	if err != nil {
		return nil, fmt.Errorf("failed to read mainSystemPrompt file: %w", err)
	}

	// characterName := config.GetConfig().CharacterName

	// Get context from database
	ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
	if err != nil {
		return nil, fmt.Errorf("failed to get context bucket %s: %w", bucketName, err)
	}

	cc, err := ctxBkt.Get(compactedContextKey)
	if err != nil {
		log.Errorf("Error getting compacted context from DB: %v", err)
		// Don't fail pipeline
	}

	pinnedMemory, err := ctxBkt.Get(pinnedMemoryKey)
	if err != nil {
		log.Errorf("Error getting pinned memory from DB: %v", err)
		// Don't fail pipeline
	}

	// Get available agents metadata
	agentMeta := agents.GetLoader().GetMeta()
	availableAgents := agents.FormatAgentsMetadata(agentMeta)

	// Log agent names only (without descriptions)
	agentNames := make([]string, len(agentMeta))
	for i, meta := range agentMeta {
		agentNames[i] = meta.Name
	}
	log.WithString("agents", strings.Join(agentNames, ", ")).Debug("Available agents")

	firstSystemMsg, err := PrepareSystemPromptMsg(mainSystemPrompt, string(cc), string(pinnedMemory), "", availableAgents, "")
	if err != nil {
		return nil, fmt.Errorf("prepare system prompt: %w", err)
	}

	ccm = append(ccm, firstSystemMsg)

	// Add example dialog from global config
	dialodueStarter := config.GetConfig().ExampleDialogue
	if len(dialodueStarter) > 0 {
		for _, v := range dialodueStarter {
			ccm = append(ccm, &v)
		}
	}

	contextFromDB, err := ctxBkt.GetCurrentContext("")
	if err != nil {
		log.Errorf("Error getting context from DB: %v", err)
		return nil, fmt.Errorf("failed to get current context: %w", err)
	}

	if len(contextFromDB) == 0 {
		log.Debug("Context from DB is empty, using system prompt only")
		// return bboltstor.ModelToLangchainBatch(ccm), nil
		addSkills = append(addSkills, persistedSkills...)
	}

	// Add context messages from database
	ccm = append(ccm, contextFromDB...)

	loader := skills.GetLoader()

	// Inject additional skills from addSkills
	if len(addSkills) > 0 {
		injectedCount := 0
		for _, skillName := range addSkills {
			skill, err := loader.GetSkill(skillName)
			if err != nil {
				log.WithError(err).
					WithString("skillName", skillName).
					Warn("failed to load additional skill for context injection, skipping")
				continue
			}

			// Inject as system message with skill content
			skillMsg := &models.Message{
				ID:   0,
				Role: "system",
				Text: fmt.Sprintf("<loaded_skill name=\"%s\">\n%s\n</loaded_skill>", skillName, skill.Content),
			}
			ccm = append(ccm, skillMsg)
			injectedCount++
		}
		if injectedCount > 0 {
			log.WithInt("count", injectedCount).Debug("injected additional skills into context")
		}
	}

	return bboltstor.ModelToLangchainBatch(ccm), nil
}

func (mh *MessageHandler) storeContextLength(chatID int64, totalTokens int) error {
	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
	if err != nil {
		return err
	}
	buf := make([]byte, 8)
	binary.BigEndian.PutUint64(buf, uint64(totalTokens))
	return ctxBkt.Set(contextLengthKey, buf)
}

func (mh *MessageHandler) getStoredContextLength(chatID int64) (int, error) {
	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := mh.storage.GetCtxBucket(bucketName)
	if err != nil {
		return 0, err
	}
	buf, err := ctxBkt.Get(contextLengthKey)
	if err != nil {
		return 0, err
	}
	if len(buf) < 8 {
		return 0, fmt.Errorf("invalid context length data: expected 8 bytes, got %d", len(buf))
	}
	return int(binary.BigEndian.Uint64(buf)), nil
}

func (mh *MessageHandler) parseCurrentContextLength(generationInfo map[string]any) int {
	var totalTokens int
	if tt, ok := generationInfo["TotalTokens"]; ok {
		switch i := tt.(type) {
		case int:
			totalTokens = i
		case int32:
			totalTokens = int(i)
		case int64:
			totalTokens = int(i)
		}
	}
	return totalTokens
}

func (mh *MessageHandler) checkContextLength(ctx context.Context, chatID int64, generationInfo map[string]any) error {
	for k, v := range generationInfo {
		// "ThinkingContent" is the only text-valued key in this map; all
		// others are token counts. The model's full reasoning text does
		// not belong in logs.
		if k == "ThinkingContent" {
			continue
		}
		log.WithString("key", k).
			WithAny("value", v).
			Debug("Generation info")
	}
	totalTokens := mh.parseCurrentContextLength(generationInfo)

	// Mirror the context length into the gauge and bump the observation
	// counter so a flat gauge can be told apart from a dead process. Set
	// runs even when totalTokens is 0 (parse failure) -- the counter still
	// advances. Isolated in a closure so the recover covers only recording;
	// backend lookup or compaction panics still propagate.
	func() {
		defer func() {
			if r := recover(); r != nil {
				log.WithString("component", "metrics").
					WithAny("panic", r).
					Error("context gauge recording panicked; swallowed to protect chat reply")
			}
		}()
		chatIDStr := strconv.FormatInt(chatID, 10)
		metrics.ContextLengthTokens.WithLabelValues(chatIDStr).Set(float64(totalTokens))
		metrics.ContextObservationsTotal.WithLabelValues(chatIDStr).Inc()
	}()

	conversationBackend, err := core.GetBackendRegistry().GetBackendByPurpose(models.ModelPurposeChat)
	if err != nil {
		return err
	}
	// maxContextLength := conversationBackend.GetContextLength()
	// contextSumTriggerAt := maxContextLength * autoCompactTriggerPercentage / 100
	contextSumTriggerAt := conversationBackend.GetTriggerCompactionAt()
	if contextSumTriggerAt <= 0 {
		log.WithInt64("chatID", chatID).
			Warn("trigger_compaction_at is not configured, skipping compaction check")
		return nil
	}
	if totalTokens > contextSumTriggerAt {
		// Compact context
		log.Infof("Trigger context compaction at %d", contextSumTriggerAt)
		return mh.contextCompaction(ctx, chatID, autoCompactPercentage)
	}

	return nil
}

// appendWikiIndexToContext reads the wiki index for a chat and appends it as a
// system_reminder message to the active context bucket. Extracted as a testable
// helper from the PostCompileFunc closure.
func appendWikiIndexToContext(repo models.Repository, chatID int64) {
	cfg := config.GetConfig()
	if cfg == nil || cfg.ChatWiki.WikiDir == "" {
		return
	}

	indexPath := filepath.Join(cfg.ChatWiki.WikiDir, fmt.Sprintf("%d", chatID), "index.md")
	content, err := os.ReadFile(indexPath)
	if err != nil {
		log.WithError(err).WithInt64("chatID", chatID).
			Warn("PostCompileFunc: failed to read wiki index, skipping")
		return
	}

	var text strings.Builder
	text.WriteString(cfg.ChatWiki.IndexPrompt)
	text.WriteByte('\n')
	text.WriteString("## Wiki Index: ")
	text.WriteString(filepath.Join(cfg.ChatWiki.WikiDir, fmt.Sprintf("%d", chatID)))
	text.WriteByte('\n')
	text.Write(content)

	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := repo.GetCtxBucket(bucketName)
	if err != nil {
		log.WithError(err).WithInt64("chatID", chatID).
			Warn("PostCompileFunc: failed to get context bucket, skipping")
		return
	}

	msg := models.Message{
		Role:     "system",
		Username: "system_reminder",
		Text:     text.String(),
	}
	if err := ctxBkt.StoreMessages("", []models.Message{msg}); err != nil {
		log.WithError(err).WithInt64("chatID", chatID).
			Warn("PostCompileFunc: failed to store wiki index message")
	}
}

// PrepareSystemPromptMsg creates a system prompt message based on the provided
// system prompt, context, memory, available skills, and available agents.
func PrepareSystemPromptMsg(systemPrompt, context, memory, availableSkills, availableAgents, skillsPath string) (*models.Message, error) {
	if systemPrompt == "" {
		return nil, fmt.Errorf("system prompt is empty")
	}

	tpl := `
{{ .SystemPrompt }}

{{- if .Context }}
<context_summary>
{{ .Context }}
</context_summary>
{{ end }}

{{- if .PinnedMemory }}
<pinned_memory>
{{ .PinnedMemory }}
</pinned_memory>
{{ end }}

{{- if .AvailableAgents }}
<available_agents>
{{ .AvailableAgents }}
</available_agents>
{{ end }}
`
	values := map[string]any{
		"SystemPrompt":    systemPrompt,
		"Context":         context,
		"PinnedMemory":    memory,
		"AvailableAgents": availableAgents,
	}
	promptMsg, err := prompts.RenderTemplate(tpl, prompts.TemplateFormatGoTemplate, values)
	if err != nil {
		log.Error("Failed to render system prompt template")
		return nil, err
	}
	tpl = promptMsg

	return &models.Message{
		ID:   0,
		Role: "system",
		Text: tpl,
	}, nil
}
