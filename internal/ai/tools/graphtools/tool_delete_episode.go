package graphtools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/google/uuid"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Warning codes derived from the durable summary-refresh state. At most one
// is emitted per deletion, so no ordering applies. They are optional detail:
// the result budget may clip them, while summary_refresh always survives.

// warningSummaryRefreshIncompleteOrUnknown marks a refresh that did not
// complete, or one whose completion could not be established.
const warningSummaryRefreshIncompleteOrUnknown = "summary-refresh-incomplete-or-unknown"

// warningSummaryRefreshStaleKept marks a kept prior summary that may
// reference the deleted episode.
const warningSummaryRefreshStaleKept = "summary-refresh-stale-kept"

// warningSummaryRefreshStaleAndIncomplete marks a removal where the prior
// summary was kept and another survivor's refresh did not complete.
const warningSummaryRefreshStaleAndIncomplete = "summary-refresh-stale-and-incomplete"

// EpisodeDeleter is the delete_episode seam: service admission, the
// per-chat mutation gate, blocked-chat refusal, the per-operation
// deadline, and unknown-outcome construction live behind it in the memory
// service; the return carries the acknowledged cleanup counts and the
// summary-refresh state. Satisfied by *memory.Service.
type EpisodeDeleter interface {
	DeleteEpisode(ctx context.Context, chatID int64, episodeUUID string) (graphmemory.ScopedEpisodeRemovalResult, error)
}

// DeleteEpisodeTool deletes exactly one episode behind the deletion seam.
// The tool body owns the guard, the UUID validation, the seam call, the
// completion-envelope assembly, and the outcome-to-error mapping; the seam
// owns admission and serialization.
type DeleteEpisodeTool struct {
	deleter EpisodeDeleter
	limits  config.GraphMemoryToolLimitsConfig
	caps    ResultCaps
}

// NewDeleteEpisodeTool binds the deletion seam, the effective input caps,
// and the shared output caps whose ResultBudgetBytes bounds the encoded
// completion envelope.
func NewDeleteEpisodeTool(deleter EpisodeDeleter, limits config.GraphMemoryToolLimitsConfig, caps ResultCaps) *DeleteEpisodeTool {
	return &DeleteEpisodeTool{deleter: deleter, limits: limits, caps: caps}
}

func (t *DeleteEpisodeTool) Name() string        { return ToolNameDeleteEpisode }
func (t *DeleteEpisodeTool) Description() string { return deleteEpisodeDescription }

func (t *DeleteEpisodeTool) GetOpenAISchema() llms.Tool { return deleteEpisodeDeclaration() }

// ValidateParameters always succeeds: strict validation lives in Call.
func (t *DeleteEpisodeTool) ValidateParameters(_ map[string]any) error { return nil }

func (t *DeleteEpisodeTool) HasRequestScopedState() bool { return false }

// deleteEpisodeDescription states mechanics and honest outcome semantics
// only: the synchronous uncertainty of a non-journaled mutation, the
// possible summary-refresh gap and the stale retained summary, and the
// absent erasure or saga guarantee.
const deleteEpisodeDescription = `Delete one episode from this chat's graph memory, remove its support from associated facts, and remove facts/entities that become unsupported under the retention rules. Shared facts and entities with remaining references are retained. Summary refresh may be incomplete. A retained summary may be stale and may reference the deleted episode. This synchronous operation is not journaled; partial or unknown results require inspection before retry. It does not guarantee complete erasure or repair saga/community state.`

// deleteEpisodeParameters is the single-argument schema. The uuid property
// carries no description: the tool description already states the
// contract, and the model receives the episode UUID from get_episodes.
var deleteEpisodeParameters = map[string]any{
	"type": "object",
	"properties": map[string]any{
		"uuid": map[string]any{
			"type":   "string",
			"format": "uuid",
		},
	},
	"required":             []string{"uuid"},
	"additionalProperties": false,
}

func deleteEpisodeDeclaration() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        ToolNameDeleteEpisode,
			Description: deleteEpisodeDescription,
			Parameters:  deleteEpisodeParameters,
		},
	}
}

// deleteEpisodeArgs is the validated delete_episode input.
type deleteEpisodeArgs struct {
	episodeUUID uuid.UUID
}

// parseDeleteEpisodeArgs requires uuid with canonical UUID syntax. The
// parse canonicalizes the value so case or hyphen variants of one UUID
// behave identically on retry.
func parseDeleteEpisodeArgs(input string, limits config.GraphMemoryToolLimitsConfig) (deleteEpisodeArgs, string) {
	raw, reason := parseToolObject(input, limits.MaxRawArgsBytes)
	if reason != "" {
		return deleteEpisodeArgs{}, reason
	}
	for key := range raw {
		switch key {
		case "uuid":
		default:
			return deleteEpisodeArgs{}, fmt.Sprintf(
				"unknown argument %q; the only allowed argument is uuid", key)
		}
	}
	field, present := raw["uuid"]
	if !present {
		return deleteEpisodeArgs{}, "uuid is required: pass the episode UUID in canonical form exactly as returned by get_episodes"
	}
	if isJSONNull(field) {
		return deleteEpisodeArgs{}, "uuid must be a string, not null; pass the episode UUID in canonical form exactly as returned by get_episodes"
	}
	var text string
	if err := json.Unmarshal(field, &text); err != nil {
		return deleteEpisodeArgs{}, "uuid must be a string; pass the episode UUID in canonical form exactly as returned by get_episodes"
	}
	parsed, err := uuid.Parse(text)
	if err != nil {
		return deleteEpisodeArgs{}, fmt.Sprintf(
			"uuid %q is not a UUID; pass the episode UUID in canonical form exactly as returned by get_episodes, for example 123e4567-e89b-12d3-a456-426614174000",
			boundedEcho(text, 64))
	}
	return deleteEpisodeArgs{episodeUUID: parsed}, ""
}

// deletionEnvelopeFromResult assembles the completion envelope from the
// acknowledged cleanup counts. Only the exact complete state reports
// completed/complete. Every other state sets completed-with-warning, copies
// the state into summary_refresh, and adds one warning code for that state;
// an unrecognized state degrades to incomplete-or-unknown with the incomplete
// warning, so the envelope never claims a certainly fresh summary.
func deletionEnvelopeFromResult(episodeUUID string, res graphmemory.ScopedEpisodeRemovalResult) envelope.EpisodeDeletionEnvelope {
	env := envelope.EpisodeDeletionEnvelope{
		Outcome: string(graphmemory.OutcomeCompleted),
		UUID:    episodeUUID,
		Deleted: res.EpisodeDeleted,
		Affected: envelope.DeletionAffected{
			FactsDeleted:    res.FactsDeleted,
			FactsUpdated:    res.FactsUpdated,
			EntitiesDeleted: res.EntitiesDeleted,
		},
		SummaryRefresh: string(graphmemory.SummaryRefreshComplete),
		Warnings:       []envelope.Warning{},
	}
	switch res.SummaryRefresh {
	case graphmemory.SummaryRefreshComplete:
		return env
	case graphmemory.SummaryRefreshStaleKept:
		env.SummaryRefresh = string(graphmemory.SummaryRefreshStaleKept)
		env.Warnings = []envelope.Warning{{Code: warningSummaryRefreshStaleKept}}
	case graphmemory.SummaryRefreshStaleAndIncomplete:
		env.SummaryRefresh = string(graphmemory.SummaryRefreshStaleAndIncomplete)
		env.Warnings = []envelope.Warning{{Code: warningSummaryRefreshStaleAndIncomplete}}
	default:
		// Incomplete-or-unknown and every unrecognized state: the
		// conservative fallback that keeps the old behavior for the empty
		// value and for any future state this build does not know.
		env.SummaryRefresh = string(graphmemory.SummaryRefreshIncompleteOrUnknown)
		env.Warnings = []envelope.Warning{{Code: warningSummaryRefreshIncompleteOrUnknown}}
	}
	env.Outcome = string(graphmemory.OutcomeCompletedWithWarning)
	return env
}

// Call guards the scope, validates and canonicalizes the episode UUID,
// delegates to the deletion seam with the trusted chat ID, and maps the
// outcome: an acknowledged result (including a resolved miss) becomes the
// completion envelope encoded under the result budget; the
// unknown-outcome sentinel becomes an error that never carries a count
// and never advises an automatic rerun; every other error proves this
// call dispatched no semantic mutation. The operation is synchronous: no
// journal submission and no accepted response exist on this path.
func (t *DeleteEpisodeTool) Call(ctx context.Context, input string) (string, error) {
	callResult := metrics.ToolResultError
	defer func() {
		chatID, exists := requeststate.GetChatIDFromContext(ctx)
		if !exists {
			chatID = 0
		}
		metrics.RecordToolCall(chatID, t.Name(), callResult)
	}()

	log := logging.GetLogger().
		WithString("component", "graphtools").
		WithString("tool", t.Name())

	scope, err := requireMainScope(ctx, t.Name())
	if err != nil {
		logToolFailure(ctx, t.Name(), err)
		return "", err
	}
	args, reason := parseDeleteEpisodeArgs(input, t.limits)
	if reason != "" {
		// The returned rejection may echo a bounded slice of the rejected
		// argument for the model's benefit; the log carries the classified
		// cause only, never deletion arguments.
		logToolFailure(ctx, t.Name(), errors.New("delete_episode failed argument validation"))
		return "", fmt.Errorf("delete_episode failed argument validation: %s", reason)
	}
	// parseDeleteEpisodeArgs already canonicalized the UUID, so case or
	// hyphen variants of one UUID behave identically on retry.
	canonical := args.episodeUUID.String()
	res, err := t.deleter.DeleteEpisode(ctx, scope.chatID, canonical)
	if err != nil {
		if errors.Is(err, memory.ErrDeleteEpisodeUnknownOutcome) {
			log.WithInt64("chat_id", scope.chatID).
				WithString("uuid", canonical).
				WithString("outcome", "partial-or-unknown").
				Warn("episode deletion outcome")
			callErr := fmt.Errorf(
				"delete_episode has an unknown outcome for episode %s: the deletion may be fully or partially applied to the graph (cause: %s). No deletion counts are knowable for this call. Do not retry automatically and do not assume the episode is gone; inspect this chat's graph memory (for example with get_episodes) before deciding whether to call delete_episode again",
				canonical, memory.SanitizeErrorText(err.Error()))
			logToolFailure(ctx, t.Name(), callErr)
			return "", callErr
		}
		callErr := fmt.Errorf("delete_episode refused or failed before any graph change was dispatched: %w", err)
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	}
	env := deletionEnvelopeFromResult(canonical, res)
	encoded, err := envelope.EncodeUnderBudget(&env, t.caps.ResultBudgetBytes)
	if err != nil {
		// Unreachable under a validated configuration: the budget floor
		// covers this envelope's mandatory core, so only warning entries
		// can ever be clipped. Failing here means the configured budget is
		// below the floor the configuration validation should have
		// rejected.
		callErr := fmt.Errorf(
			"delete_episode completed but its result envelope cannot be encoded within the %d-byte result budget: %s; raise graphmemory.search.result_budget_bytes above the mandatory envelope size",
			t.caps.ResultBudgetBytes, err.Error())
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	}
	callResult = resultDeletedZero
	if env.Outcome == string(graphmemory.OutcomeCompletedWithWarning) {
		callResult = resultDeletedWithWarning
	} else if res.EpisodeDeleted > 0 {
		callResult = resultDeleted
	}
	log.WithInt64("chat_id", scope.chatID).
		WithString("uuid", canonical).
		WithString("outcome", env.Outcome).
		WithInt("facts_deleted", res.FactsDeleted).
		WithInt("facts_updated", res.FactsUpdated).
		WithInt("entities_deleted", res.EntitiesDeleted).
		Info("episode deletion outcome")
	return string(encoded), nil
}
