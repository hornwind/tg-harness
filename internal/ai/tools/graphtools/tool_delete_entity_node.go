package graphtools

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"

	"github.com/google/uuid"

	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// nodeDeleteArgs is the validated delete_entity_node input.
type nodeDeleteArgs struct {
	nodeUUID uuid.UUID
}

// parseNodeDeleteArgs requires node_uuid with canonical UUID syntax. It
// mirrors parseDeleteArgs: the raw cap runs before any decode, the key set is
// exact, absence and JSON null are different rejections, and a malformed UUID
// echoes at most 64 bytes.
func parseNodeDeleteArgs(input string, limits config.GraphMemoryToolLimitsConfig) (nodeDeleteArgs, string) {
	raw, reason := parseToolObject(input, limits.MaxRawArgsBytes)
	if reason != "" {
		return nodeDeleteArgs{}, reason
	}
	for key := range raw {
		switch key {
		case "node_uuid":
		default:
			return nodeDeleteArgs{}, fmt.Sprintf(
				"unknown argument %q; the only allowed argument is node_uuid", key)
		}
	}
	field, present := raw["node_uuid"]
	if !present {
		return nodeDeleteArgs{}, "node_uuid is required: pass the canonical UUID of the node to delete"
	}
	if isJSONNull(field) {
		return nodeDeleteArgs{}, "node_uuid must be a string, not null; pass the canonical UUID of the node to delete"
	}
	var text string
	if err := json.Unmarshal(field, &text); err != nil {
		return nodeDeleteArgs{}, "node_uuid must be a string; pass the canonical UUID of the node to delete"
	}
	parsed, err := uuid.Parse(text)
	if err != nil {
		return nodeDeleteArgs{}, fmt.Sprintf(
			"node_uuid %q is not a UUID; pass the node UUID in canonical form exactly as returned by search_nodes, for example 123e4567-e89b-12d3-a456-426614174000",
			boundedEcho(text, 64))
	}
	return nodeDeleteArgs{nodeUUID: parsed}, ""
}

// deleteEntityNodeEnvelope is the complete success or miss result: a count
// only. deleted=0 is the same byte output for every no-match cause, so the
// envelope is never an existence oracle.
type deleteEntityNodeEnvelope struct {
	Deleted int `json:"deleted"`
}

// DeleteEntityNodeTool deletes exactly one entity node behind the deletion
// seam. Gate acquisition, blocked-chat refusal, the episode-attribution and
// fact-support refusal checks, and the typed unknown-outcome construction are
// the service's; this body owns the scope guard, the UUID validation and
// canonicalization, the seam call, and the three-outcome mapping.
type DeleteEntityNodeTool struct {
	deleter NodeDeleter
	limits  config.GraphMemoryToolLimitsConfig
}

// NewDeleteEntityNodeTool binds the deletion seam and the effective input caps.
func NewDeleteEntityNodeTool(deleter NodeDeleter, limits config.GraphMemoryToolLimitsConfig) *DeleteEntityNodeTool {
	return &DeleteEntityNodeTool{deleter: deleter, limits: limits}
}

func (t *DeleteEntityNodeTool) Name() string        { return ToolNameDeleteEntityNode }
func (t *DeleteEntityNodeTool) Description() string { return deleteEntityNodeDescription }

func (t *DeleteEntityNodeTool) GetOpenAISchema() llms.Tool { return deleteEntityNodeDeclaration() }

// ValidateParameters always succeeds: strict validation lives in Call.
func (t *DeleteEntityNodeTool) ValidateParameters(_ map[string]any) error { return nil }

func (t *DeleteEntityNodeTool) HasRequestScopedState() bool { return false }

// Call guards the scope, validates and canonicalizes the node UUID, then
// delegates to the deletion seam with the trusted chat ID. Success and miss
// marshal the count-only envelope. The unknown-outcome sentinel becomes an
// error that carries no count. Every other error is a definite no-mutation
// outcome: the service distinguishes a pre-dispatch refusal from a confirmed
// no-mutation guard refusal, and this body must not infer the distinction
// from the cause's kind or text.
func (t *DeleteEntityNodeTool) Call(ctx context.Context, input string) (string, error) {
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
	args, reason := parseNodeDeleteArgs(input, t.limits)
	if reason != "" {
		// The returned rejection may echo a bounded slice of the rejected
		// argument for the model's benefit; the log carries the classified
		// cause only, never deletion arguments.
		logToolFailure(ctx, t.Name(), errors.New("delete_entity_node failed argument validation"))
		return "", fmt.Errorf("delete_entity_node failed argument validation: %s", reason)
	}
	// The parser canonicalized the UUID, so case or hyphen variants of one
	// UUID behave identically on retry.
	canonical := args.nodeUUID.String()
	deleted, err := t.deleter.DeleteEntityNode(ctx, scope.chatID, canonical)
	if err != nil {
		if errors.Is(err, memory.ErrNodeDeleteUnknownOutcome) {
			log.WithInt64("chat_id", scope.chatID).
				WithString("group", scope.group).
				WithString("uuid", canonical).
				WithString("outcome", "unknown_outcome").
				Warn("node deletion outcome")
			callErr := fmt.Errorf(
				"delete_entity_node failed with an unknown outcome for node %s: the deletion may or may not have been applied to the graph (cause: %s). Do not assume the node still exists or is gone; retrying the same UUID is safe, and a retry reports zero deletions once the node is no longer present",
				canonical, err.Error())
			logToolFailure(ctx, t.Name(), callErr)
			return "", callErr
		}
		log.WithInt64("chat_id", scope.chatID).
			WithString("group", scope.group).
			WithString("uuid", canonical).
			WithString("outcome", "refused").
			Warn("node deletion outcome")
		callErr := fmt.Errorf(
			"delete_entity_node refused or failed without deleting node %s; the node was not removed. Cause: %w. Resolve the stated cause and retry, or inspect the node's episodes and facts when the cause is a support refusal",
			canonical, err)
		logToolFailure(ctx, t.Name(), callErr)
		return "", callErr
	}
	doc, _ := json.Marshal(deleteEntityNodeEnvelope{Deleted: deleted}) //nolint:errchkjson // an int-only envelope cannot fail to marshal
	outcome := "deleted_zero"
	callResult = resultDeletedZero
	if deleted > 0 {
		outcome = "deleted_one"
		callResult = resultDeleted
	}
	log.WithInt64("chat_id", scope.chatID).
		WithString("group", scope.group).
		WithString("uuid", canonical).
		WithString("outcome", outcome).
		Info("node deletion outcome")
	return string(doc), nil
}
