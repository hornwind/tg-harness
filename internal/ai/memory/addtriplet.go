package memory

import (
	"context"
	"errors"
	"fmt"
	"slices"
	"strconv"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// ErrAddTripletUnknownOutcome is the sentinel for a triplet mutation whose
// first possible semantic write (entity save batch) was entered but whose
// completion could not be established. It never carries node/edge counts;
// callers detect it with errors.Is, must not retry blindly, and must
// inspect the graph before trying again.
var ErrAddTripletUnknownOutcome = errors.New(
	"add_triplet outcome is unknown: the fact may be fully or partially stored; inspect the graph before retrying")

// TripletRequest is the trusted, already-validated triplet input. Names and
// fact text are nonblank and length-bounded by the tool layer; UUID fields
// are canonical or empty (empty means the endpoint is resolved or created
// by name through the engine's ordinary scoped resolution).
type TripletRequest struct {
	SourceNodeName string
	EdgeName       string
	Fact           string
	TargetNodeName string
	SourceNodeUUID string
	TargetNodeUUID string
}

// AddTriplet writes one fact between two entities without creating an
// episode, serialized against every other same-chat mutation by the shared
// gate for preflight, inference, and all persistence. Supplied endpoint
// UUIDs are resolved strictly inside the chat's group under the held gate
// before any engine dispatch; a missing, cross-chat, or wrong-kind UUID
// fails identically as a predispatch refusal, and no entity is silently
// created or name-resolved for it. The operation writes no journal row and
// never blocks the chat on its own uncertain outcome.
//
// The gate orders client calls only: it cannot revoke an already-dispatched
// remote command, and it does not order durable FIFO positions of already
// accepted journal jobs against this synchronous call.
func (svc *Service) AddTriplet(ctx context.Context, chatID int64, req TripletRequest) (graphmemory.ScopedTripletResult, error) {
	if chatID <= 0 {
		return graphmemory.ScopedTripletResult{}, fmt.Errorf(
			"add_triplet was refused: chat ID %d is not a trusted nonzero chat; the caller must supply the request's chat identity",
			chatID)
	}
	if err := svc.life.BeginCall(); err != nil {
		logging.GetLogger().
			WithString("component", "graphmemory-triplet").
			WithInt64("chat_id", chatID).
			Warn("add_triplet refused: the memory service is shutting down")
		return graphmemory.ScopedTripletResult{}, fmt.Errorf(
			"add_triplet for chat %d was refused before any graph write was attempted: %w",
			chatID, err)
	}
	defer svc.life.EndCall()
	claim, err := svc.gate.Acquire(ctx, chatID)
	if err != nil {
		return graphmemory.ScopedTripletResult{}, fmt.Errorf(
			"add_triplet for chat %d was refused before any graph write was attempted: %w",
			chatID, err)
	}
	defer claim.Release()
	// The scoped triplet seam registers no engine-invoked callbacks, so
	// Release never waits here (same contract as edge deletion).
	callCtx, cancel := context.WithTimeout(ctx, svc.sched.cfg.JobTimeout)
	stop := context.AfterFunc(svc.life.OpContext(), cancel)
	defer stop()
	defer cancel()
	// The group is always the canonical chat group, never caller input; it
	// travels inside the scoped input, stamped exactly once here.
	group := strconv.FormatInt(chatID, 10)
	if err := svc.preflightTripletEndpoints(callCtx, group, req); err != nil {
		return graphmemory.ScopedTripletResult{}, err
	}
	in := graphmemory.ScopedTripletInput{
		GroupID:        group,
		SourceName:     req.SourceNodeName,
		TargetName:     req.TargetNodeName,
		EdgeName:       req.EdgeName,
		Fact:           req.Fact,
		SourceNodeUUID: req.SourceNodeUUID,
		TargetNodeUUID: req.TargetNodeUUID,
	}
	res, err := svc.sched.engine.AddTriplet(callCtx, in)
	if partial, entered := errors.AsType[*graphmemory.PartialOrUnknownError](err); entered {
		logging.GetLogger().
			WithString("component", "graphmemory-triplet").
			WithInt64("chat_id", chatID).
			WithString("uuid", partial.TargetUUID).
			Warn("add_triplet outcome is unknown: the first semantic write was entered but completion could not be established")
		return graphmemory.ScopedTripletResult{}, fmt.Errorf("%w: %s", ErrAddTripletUnknownOutcome, SanitizeErrorText(err.Error()))
	}
	if err != nil {
		return graphmemory.ScopedTripletResult{}, err
	}
	return res, nil
}

// preflightTripletEndpoints resolves every supplied endpoint UUID strictly
// inside the chat's group while the caller holds the chat's mutation gate.
// The group-scoped Entity-only lookup makes missing, cross-chat, and
// wrong-kind UUIDs indistinguishable, so one refusal text covers all
// three; no engine mutation seam is reached when it fires. Equal supplied
// UUIDs (a self-loop) collapse to one lookup.
func (svc *Service) preflightTripletEndpoints(ctx context.Context, group string, req TripletRequest) error {
	supplied := make([]string, 0, 2)
	for _, uuid := range []string{req.SourceNodeUUID, req.TargetNodeUUID} {
		if uuid != "" && !slices.Contains(supplied, uuid) {
			supplied = append(supplied, uuid)
		}
	}
	if len(supplied) == 0 {
		return nil
	}
	nodes, err := svc.sched.engine.GetNodesByUUIDs(ctx, group, supplied)
	if err != nil {
		return fmt.Errorf(
			"add_triplet was refused before any graph write: the entity lookup for the supplied node UUIDs failed: %s; retry in a moment",
			SanitizeErrorText(err.Error()))
	}
	resolved := make(map[string]struct{}, len(nodes))
	for _, node := range nodes {
		resolved[node.UUID] = struct{}{}
	}
	for _, uuid := range supplied {
		if _, ok := resolved[uuid]; !ok {
			return fmt.Errorf(
				"add_triplet was refused before any graph write: node UUID %s does not identify an entity in this chat's graph memory; use a UUID returned by search_nodes in this chat, or omit the endpoint UUID to create or resolve the entity by name",
				uuid)
		}
	}
	return nil
}
