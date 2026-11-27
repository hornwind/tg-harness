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

// ErrDeleteEpisodeUnknownOutcome is the sentinel for an episode deletion
// whose first destructive statement was entered but whose completion could
// not be established. The graph may be partially cleaned up. It is never
// paired with a deleted count; callers detect it with errors.Is, must not
// retry blindly, and must inspect the episode before trying again.
var ErrDeleteEpisodeUnknownOutcome = errors.New(
	"episode deletion outcome is unknown: the deletion may be fully or partially applied; inspect the episode before retrying")

// DeleteEpisode deletes one episode strictly inside the chat's graph group,
// serialized against worker AddEpisode attempts, edge deletion, and triplet
// mutations by the shared per-chat gate for the entire engine call,
// including the survivor summary rebuild. The group is derived here from
// the trusted chat ID, so an argument-sourced group is structurally
// impossible. The operation writes no journal row and never blocks the chat
// on its own uncertain outcome: later mutations for the chat stay
// admissible, and a still-pending accepted write can recreate data.
//
// The gate orders client calls only: it cannot revoke an already-dispatched
// remote command, and it does not order durable FIFO positions of already
// accepted journal jobs against this synchronous call.
func (svc *Service) DeleteEpisode(ctx context.Context, chatID int64, episodeUUID string) (graphmemory.ScopedEpisodeRemovalResult, error) {
	if chatID == 0 {
		return graphmemory.ScopedEpisodeRemovalResult{}, fmt.Errorf(
			"episode deletion was refused: chat ID %d is not a trusted nonzero chat; the caller must supply the request's chat identity",
			chatID)
	}
	if strings.TrimSpace(episodeUUID) == "" {
		return graphmemory.ScopedEpisodeRemovalResult{}, fmt.Errorf(
			"episode deletion for chat %d was refused: the episode UUID is blank; pass the episode UUID exactly as returned by get_episodes and retry",
			chatID)
	}
	if err := svc.life.BeginCall(); err != nil {
		logging.GetLogger().
			WithString("component", "graphmemory-episode-delete").
			WithInt64("chat_id", chatID).
			WithString("uuid", episodeUUID).
			Warn("episode deletion refused: the memory service is shutting down")
		return graphmemory.ScopedEpisodeRemovalResult{}, fmt.Errorf(
			"episode deletion for chat %d was refused before any deletion was attempted: %w",
			chatID, err)
	}
	// Registered before the release defer so LIFO frees the chat before the
	// caller leaves the active set.
	defer svc.life.EndCall()
	claim, err := svc.gate.Acquire(ctx, chatID)
	if err != nil {
		// Covers: shutting-down gate, blocked chat (before engine access),
		// and caller cancellation while waiting for the chat token.
		return graphmemory.ScopedEpisodeRemovalResult{}, fmt.Errorf(
			"episode deletion for chat %d was refused before any deletion was attempted: %w",
			chatID, err)
	}
	defer claim.Release()
	// The scoped removal seam registers no engine-invoked callbacks, so
	// Release never waits here (same contract as edge deletion).
	callCtx, cancel := context.WithTimeout(ctx, svc.sched.cfg.JobTimeout)
	stop := context.AfterFunc(svc.life.OpContext(), cancel)
	defer stop()
	defer cancel()
	// The group is always the canonical chat group, never caller input.
	group := strconv.FormatInt(chatID, 10)
	res, err := svc.sched.engine.DeleteEpisode(callCtx, &group, episodeUUID)
	if partial, entered := errors.AsType[*graphmemory.PartialOrUnknownError](err); entered {
		logging.GetLogger().
			WithString("component", "graphmemory-episode-delete").
			WithInt64("chat_id", chatID).
			WithString("uuid", partial.TargetUUID).
			Warn("episode deletion outcome is unknown: the first destructive statement was entered but completion could not be established")
		return graphmemory.ScopedEpisodeRemovalResult{}, fmt.Errorf("%w: %s", ErrDeleteEpisodeUnknownOutcome, SanitizeErrorText(err.Error()))
	}
	if err != nil {
		return graphmemory.ScopedEpisodeRemovalResult{}, err
	}
	return res, nil
}
