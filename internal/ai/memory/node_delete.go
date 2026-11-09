package memory

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// ErrNodeDeleteUnknownOutcome is the sentinel for a node deletion whose detach
// was entered but whose completion could not be established. The node may or
// may not be deleted on the server. It is never paired with a deleted count;
// callers detect it with errors.Is and report an unknown outcome. A retry is
// safe: once the node is gone the operation returns zero.
var ErrNodeDeleteUnknownOutcome = errors.New(
	"node deletion outcome is unknown: the node may or may not have been deleted from the graph; a retry is safe because it returns deleted=0 once the node is gone")

// DeleteEntityNode deletes one entity node strictly inside the chat's graph
// group, serialized against worker AddEpisode attempts, edge deletion, episode
// deletion, and triplet writes by the shared per-chat mutation gate for the
// entire engine call. The group is derived here from the trusted chat ID, so an
// argument-sourced group is structurally impossible. The operation writes no
// journal row.
//
// Returns 1 when the node existed in the group and the detach was acknowledged,
// and 0 with a nil error only when the node was absent (already deleted, or
// owned by another chat: indistinguishable by design). A policy refusal returns
// 0 with an error. Any error means the caller learns no count: a
// *graphmemory.PartialOrUnknownError is wrapped with ErrNodeDeleteUnknownOutcome;
// every other error proves the node was not removed (a refusal before dispatch,
// a read failure, validation, shutdown, or a storage-confirmed no-mutation
// refusal after a dispatched guarded query).
func (svc *Service) DeleteEntityNode(ctx context.Context, chatID int64, nodeUUID string) (int, error) {
	if strings.TrimSpace(nodeUUID) == "" {
		return 0, fmt.Errorf(
			"node deletion for chat %d was refused: the node UUID is blank; pass the node UUID exactly as returned by get_episode_entities and retry",
			chatID)
	}
	// The group is always the canonical chat group, never caller input. It is
	// derived before admission so every audit record can carry it.
	group := strconv.FormatInt(chatID, 10)
	if err := svc.life.BeginCall(); err != nil {
		logging.GetLogger().
			WithString("component", "graphmemory-node-delete").
			WithInt64("chat_id", chatID).
			WithString("group", group).
			WithString("uuid", nodeUUID).
			Warn("node deletion refused: the memory service is shutting down")
		return 0, fmt.Errorf(
			"node deletion for chat %d was refused before any deletion was attempted: %w",
			chatID, err)
	}
	// Registered before the release defer so LIFO frees the chat before the
	// caller leaves the active set. The node-delete engine call registers no
	// engine-invoked callbacks, so Release never waits here.
	defer svc.life.EndCall()
	claim, err := svc.gate.Acquire(ctx, chatID)
	if err != nil {
		return 0, fmt.Errorf(
			"node deletion for chat %d was refused before any deletion was attempted: %w",
			chatID, err)
	}
	defer claim.Release()
	// An abandoned tool call cancels the engine call through the caller
	// context; the AfterFunc tie adds the drain-grace expiry bound, so a stuck
	// engine call cannot outlive the service close.
	callCtx, cancel := context.WithCancel(ctx)
	stop := context.AfterFunc(svc.life.OpContext(), cancel)
	defer stop()
	defer cancel()
	res, err := svc.sched.engine.DeleteEntityNode(callCtx, group, nodeUUID)
	if partial, entered := errors.AsType[*graphmemory.PartialOrUnknownError](err); entered {
		logging.GetLogger().
			WithString("component", "graphmemory-node-delete").
			WithInt64("chat_id", chatID).
			WithString("group", group).
			WithString("uuid", partial.TargetUUID).
			WithString("outcome", "unknown_outcome").
			Warn("node deletion outcome is unknown: the detach was dispatched but completion could not be established")
		return 0, fmt.Errorf("%w: %s", ErrNodeDeleteUnknownOutcome, SanitizeErrorText(err.Error()))
	}
	if err != nil {
		// Every non-sentinel error proves the node was not removed: a refusal
		// before dispatch, a read failure or validation error, shutdown, or a
		// storage-confirmed no-mutation refusal after a dispatched guarded query.
		logging.GetLogger().
			WithString("component", "graphmemory-node-delete").
			WithInt64("chat_id", chatID).
			WithString("group", group).
			WithString("uuid", nodeUUID).
			WithString("outcome", "refused_or_failed").
			WithError(err).
			Warn("node deletion refused or failed without deleting the node")
		return 0, err
	}
	outcome := "deleted_zero"
	if res.Deleted > 0 {
		outcome = "deleted_one"
	}
	logging.GetLogger().
		WithString("component", "graphmemory-node-delete").
		WithInt64("chat_id", chatID).
		WithString("group", group).
		WithString("uuid", nodeUUID).
		WithString("outcome", outcome).
		Info("node deletion outcome")
	return res.Deleted, nil
}
