package graphtools

import (
	"context"
	"encoding/json"
	"fmt"
	"time"

	"github.com/google/uuid"
	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Outcome phrasing constants; tests assert against these so wording
// cannot drift.
const (
	phraseNotAccepted        = "not accepted"
	phraseOutcomeUnknown     = "acceptance outcome unknown"
	noteAcceptedNoVisibility = "durably accepted for asynchronous processing; processing completion and search visibility are not guaranteed"
)

// AddMemoryTool stores one character-authored episode per Call.
type AddMemoryTool struct {
	submitter memory.EpisodeSubmitter
	limits    config.GraphMemoryToolLimitsConfig
}

// NewAddMemoryTool binds the admission seam and the effective input caps.
func NewAddMemoryTool(submitter memory.EpisodeSubmitter, limits config.GraphMemoryToolLimitsConfig) *AddMemoryTool {
	return &AddMemoryTool{submitter: submitter, limits: limits}
}

func (t *AddMemoryTool) Name() string        { return ToolNameAddMemory }
func (t *AddMemoryTool) Description() string { return addMemoryDescription }

func (t *AddMemoryTool) GetOpenAISchema() llms.Tool { return addMemoryDeclaration() }

// ValidateParameters always succeeds: strict validation lives in Call,
// where rejections can carry actionable wording.
func (t *AddMemoryTool) ValidateParameters(_ map[string]any) error { return nil }

func (t *AddMemoryTool) HasRequestScopedState() bool { return false }

// Call runs the scope guard, argument validation, fresh-UUID generation,
// then the admission Submit. Rejections return self-contained errors;
// acceptance returns a JSON document.
func (t *AddMemoryTool) Call(ctx context.Context, input string) (string, error) {
	started := time.Now()
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
		metrics.GraphMemoryOperationDuration.WithLabelValues(t.Name(), string(callResult)).Observe(time.Since(started).Seconds())
	}()

	log := logging.GetLogger().
		WithString("component", "graphtools").
		WithString("tool", t.Name())

	scope, err := requireMainScope(ctx, t.Name())
	if err != nil {
		logToolFailure(ctx, t.Name(), err)
		return "", err
	}

	args, reason := parseAddMemoryArgs(input, t.limits)
	if reason != "" {
		callErr := fmt.Errorf("add_memory not accepted: %s", reason)
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	}

	// Fresh UUID per invocation; repeated content is a new authored
	// action, never deduplicated.
	episodeUUID := uuid.NewString()

	result := t.submitter.Submit(ctx, memory.SubmitRequest{
		Name:              args.name,
		Content:           args.text,
		SourceDescription: args.sourceDescription,
		ReferenceTime:     args.referenceTime,
		UUID:              episodeUUID,
		ChatID:            scope.chatID,
		Actor: bboltstor.JournalActor{
			// Host actor record: the executor/authoring character with the
			// canonical chat scope as its ID.
			Kind: "character",
			ID:   scope.group,
		},
	})
	switch result.Outcome {
	case memory.SubmitAccepted:
		doc, encErr := json.Marshal(map[string]any{
			"accepted": true,
			"uuid":     episodeUUID,
			"note":     noteAcceptedNoVisibility,
		})
		if encErr != nil {
			callErr := fmt.Errorf("add_memory accepted episode uuid %s but encoding the response failed: %s. The write is durable; report this uuid if the reply is lost", episodeUUID, encErr.Error())
			logToolFailure(ctx, t.Name(), callErr)
			return "", callErr
		}
		log.WithInt64("chat_id", scope.chatID).
			WithString("uuid", episodeUUID).
			WithAny("sequence", result.Sequence).
			Info("memory submission accepted")
		callResult = resultAccepted
		return string(doc), nil
	case memory.SubmitNotAccepted:
		log.WithInt64("chat_id", scope.chatID).
			WithString("uuid", episodeUUID).
			WithString("cause", "definitely_not_accepted").
			Warn("memory submission not accepted")
		// The refusal text can carry storage or service detail of unbounded
		// length; the model-facing error must stay inside the error-text
		// budget, so the detail passes through the sanitizer before use.
		callErr := fmt.Errorf(
			"add_memory %s: %s. Fix the reported condition or retry later; this attempt was not recorded",
			phraseNotAccepted, memory.SanitizeErrorText(result.Err.Error()))
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	default: // memory.SubmitOutcomeUnknown
		log.WithInt64("chat_id", scope.chatID).
			WithString("uuid", episodeUUID).
			WithString("cause", "outcome_unknown").
			Error("memory submission outcome unknown")
		callErr := fmt.Errorf(
			"add_memory %s for episode uuid %s in chat %d: the journal transaction result could not be established, so the write may already be durable. A new invocation uses a fresh UUID and may create a duplicate memory; record this uuid and ask the operator to check the journal before retrying",
			phraseOutcomeUnknown, episodeUUID, scope.chatID)
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	}
}
