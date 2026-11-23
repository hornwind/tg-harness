package memory

import (
	"context"
	"fmt"
	"strconv"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// GetEpisodeEntities reads the entities and fact edges associated with
// episode UUIDs strictly inside the chat's graph group. The chat ID —
// never a caller group string — crosses this seam and the group is
// derived here from trusted state. It is a read: it joins the service
// drain set but never acquires the per-chat mutation gate and is never
// refused for a chat that is blocked pending journal reconciliation — it
// can therefore observe partial state while a mutation for the same chat
// is in flight. The engine-call timeout bounds the whole lookup. Input
// UUIDs arrive canonicalized, deduplicated, and sorted from the tool
// layer; the engine's result crosses verbatim. An empty batch is a
// caller bug refused here without admission.
func (svc *Service) GetEpisodeEntities(ctx context.Context, chatID int64, episodeUUIDs []string) (graphmemory.EpisodeContents, error) {
	if chatID == 0 {
		return graphmemory.EpisodeContents{}, fmt.Errorf(
			"episode entity lookup was refused: chat ID %d is not a trusted nonzero chat; the caller must supply the request's chat identity",
			chatID)
	}
	if len(episodeUUIDs) == 0 {
		return graphmemory.EpisodeContents{}, fmt.Errorf(
			"episode entity lookup for chat %d was refused: the episode UUID batch is empty; pass at least one episode UUID",
			chatID)
	}
	if err := svc.life.BeginCall(); err != nil {
		logging.GetLogger().
			WithString("component", "graphmemory-episode-entities").
			WithInt64("chat_id", chatID).
			Warn("episode entity lookup refused: the memory service is shutting down")
		return graphmemory.EpisodeContents{}, fmt.Errorf(
			"episode entity lookup for chat %d was refused before any read was attempted: %w",
			chatID, err)
	}
	defer svc.life.EndCall()
	// No gate acquisition and no blocked-chat check: reads stay admissible
	// in blocked chats and overlap mutations by design.
	callCtx, cancel := context.WithTimeout(ctx, svc.sched.cfg.JobTimeout)
	stop := context.AfterFunc(svc.life.OpContext(), cancel)
	defer stop()
	defer cancel()
	group := strconv.FormatInt(chatID, 10)
	return svc.sched.engine.GetEpisodeEntities(callCtx, group, episodeUUIDs)
}
