package graphtools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// DeleteEntityEdgeTool deletes exactly one edge behind the deletion seam.
// Gate acquisition, blocked-chat refusal, and the typed unknown-outcome
// construction are the deletion layer's; this body owns the guard, the
// UUID validation, the seam call, and the three-valued outcome mapping.
type DeleteEntityEdgeTool struct {
	deleter EdgeDeleter
	limits  config.GraphMemoryToolLimitsConfig
}

// NewDeleteEntityEdgeTool binds the deletion seam and the effective
// input caps.
func NewDeleteEntityEdgeTool(deleter EdgeDeleter, limits config.GraphMemoryToolLimitsConfig) *DeleteEntityEdgeTool {
	return &DeleteEntityEdgeTool{deleter: deleter, limits: limits}
}

func (t *DeleteEntityEdgeTool) Name() string        { return ToolNameDeleteEntityEdge }
func (t *DeleteEntityEdgeTool) Description() string { return deleteEntityEdgeDescription }

func (t *DeleteEntityEdgeTool) GetOpenAISchema() llms.Tool { return deleteEntityEdgeDeclaration() }

// ValidateParameters always succeeds: strict validation lives in Call.
func (t *DeleteEntityEdgeTool) ValidateParameters(_ map[string]any) error { return nil }

func (t *DeleteEntityEdgeTool) HasRequestScopedState() bool { return false }

// deleteEntityEdgeEnvelope is the complete success or miss result: a count
// only. deleted=0 is the same byte output for every no-match cause, so the
// envelope is never an existence oracle.
type deleteEntityEdgeEnvelope struct {
	Deleted int `json:"deleted"`
}

// Call guards the scope, validates and canonicalizes the edge UUID, then
// delegates to the deletion seam with the trusted chat ID. The three-valued
// outcome mapping is here: success and miss marshal the count-only envelope,
// the unknown-outcome sentinel becomes an error that never carries a count,
// and every other error is a definite pre-deletion refusal. The seam owns
// the lifecycle admission and the mutation gate; this body adds no brackets
// of its own.
func (t *DeleteEntityEdgeTool) Call(ctx context.Context, input string) (string, error) {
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
	args, reason := parseDeleteArgs(input, t.limits)
	if reason != "" {
		// The returned rejection may echo a bounded slice of the rejected
		// argument for the model's benefit; the log carries the classified
		// cause only, never deletion arguments.
		logToolFailure(ctx, t.Name(), errors.New("delete_entity_edge failed argument validation"))
		return "", fmt.Errorf("delete_entity_edge failed argument validation: %s", reason)
	}
	// parseDeleteArgs already canonicalized the UUID, so case or hyphen
	// variants of one UUID behave identically on retry.
	canonical := args.edgeUUID.String()
	deleted, err := t.deleter.DeleteEntityEdge(ctx, scope.chatID, canonical)
	if err != nil {
		if errors.Is(err, memory.ErrDeleteUnknownOutcome) {
			log.WithInt64("chat_id", scope.chatID).
				WithString("uuid", canonical).
				WithString("outcome", "unknown_outcome").
				Warn("edge deletion outcome")
			callErr := fmt.Errorf(
				"delete_entity_edge failed with an unknown outcome for edge %s: the deletion may or may not have been applied to the graph (cause: %s). Do not assume the edge still exists or is gone; retrying the same UUID is safe; the operation is idempotent and a retry returns deleted=0 once the edge is no longer present",
				canonical, err.Error())
			logToolFailure(ctx, t.Name(), callErr)
			return "", callErr
		}
		callErr := fmt.Errorf("delete_entity_edge refused or failed before any deletion was attempted: %w", err)
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	}
	doc, _ := json.Marshal(deleteEntityEdgeEnvelope{Deleted: deleted}) //nolint:errchkjson // an int-only envelope cannot fail to marshal
	outcome := "deleted_zero"
	callResult = resultDeletedZero
	if deleted > 0 {
		outcome = "deleted_one"
		callResult = resultDeleted
	}
	log.WithInt64("chat_id", scope.chatID).
		WithString("uuid", canonical).
		WithString("outcome", outcome).
		Info("edge deletion outcome")
	return string(doc), nil
}
