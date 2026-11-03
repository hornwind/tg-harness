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

// ErrDeleteUnknownOutcome is the sentinel for a deletion whose delete
// statement was entered but whose remote result could not be established.
// The edge may or may not be deleted on the server. It is never paired
// with a deleted count; callers detect it with errors.Is and report an
// unknown-outcome error advising an idempotent retry by the same UUID.
var ErrDeleteUnknownOutcome = errors.New("edge deletion outcome is unknown: the deletion may or may not have been applied to the graph")

// DeleteEntityEdge deletes one entity edge strictly inside the chat's graph
// group, serialized against worker AddEpisode attempts by the shared per-chat
// mutation gate for the entire engine call. The group is derived here from
// the trusted chat ID, so an argument-sourced group is structurally
// impossible. The operation writes no journal row.
//
// Returns 1 when an edge with the UUID existed in the group and the delete
// completed, 0 when no such edge exists there (absent, already deleted, or
// owned by another chat: indistinguishable by design). Any error means no
// count is knowable to the caller: a *DeleteEntityEdgeError from the engine
// (delete statement entered) is wrapped with ErrDeleteUnknownOutcome; every
// other error proves this call dispatched no delete.
func (svc *Service) DeleteEntityEdge(ctx context.Context, chatID int64, edgeUUID string) (int, error) {
	if strings.TrimSpace(edgeUUID) == "" {
		return 0, fmt.Errorf(
			"edge deletion for chat %d was refused: the edge UUID is blank; pass the edge UUID exactly as returned by search_memory_facts and retry",
			chatID)
	}
	if err := svc.life.BeginCall(); err != nil {
		logging.GetLogger().
			WithString("component", "graphmemory-delete").
			WithInt64("chat_id", chatID).
			WithString("uuid", edgeUUID).
			Warn("edge deletion refused: the memory service is shutting down")
		return 0, fmt.Errorf(
			"edge deletion for chat %d was refused before any deletion was attempted: %w",
			chatID, err)
	}
	// Registered before the release defer so LIFO frees the chat before the
	// caller leaves the active set. The delete engine call registers no
	// engine-invoked callbacks, so Release never waits here.
	defer svc.life.EndCall()
	claim, err := svc.gate.Acquire(ctx, chatID)
	if err != nil {
		return 0, fmt.Errorf(
			"edge deletion for chat %d was refused before any deletion was attempted: %w",
			chatID, err)
	}
	defer claim.Release()
	// An abandoned tool call cancels the engine call through the caller
	// context; the AfterFunc tie adds the drain-grace expiry bound, so a
	// stuck engine call cannot outlive the service close.
	callCtx, cancel := context.WithCancel(ctx)
	stop := context.AfterFunc(svc.life.OpContext(), cancel)
	defer stop()
	defer cancel()
	// The group is always the canonical chat group, never caller input.
	group := strconv.FormatInt(chatID, 10)
	res, err := svc.sched.engine.DeleteEntityEdge(callCtx, &group, edgeUUID)
	if _, entered := errors.AsType[*graphmemory.DeleteEntityEdgeError](err); entered {
		logging.GetLogger().
			WithString("component", "graphmemory-delete").
			WithInt64("chat_id", chatID).
			WithString("uuid", edgeUUID).
			Warn("edge deletion outcome is unknown: the delete statement was entered but the remote result could not be established")
		return 0, fmt.Errorf("%w: %s", ErrDeleteUnknownOutcome, SanitizeErrorText(err.Error()))
	}
	if err != nil {
		return 0, err
	}
	return res.Deleted, nil
}
