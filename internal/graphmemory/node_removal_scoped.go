package graphmemory

import (
	"context"
	"errors"
	"fmt"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// opDeleteEntityNode names the node removal. It lives here rather than in the
// shared const block so parallel work on that file stays conflict-free.
const opDeleteEntityNode = "delete-entity-node"

// DeleteEntityNodeResult reports a definite single-node deletion outcome.
// Deleted is 1 when the node was observed in the group and the detach was
// acknowledged, and 0 when the existence read found no such node (absent,
// already deleted, or owned by another group; the three are deliberately
// indistinguishable). The reused detach returns no affected-row count, so one
// is an observed-success count: it never claims the backend removed a row.
type DeleteEntityNodeResult struct {
	Deleted int
}

// knownNoMutation is the structural marker a storage adapter attaches to a
// guarded deletion it provably refused before mutating anything. The method is
// the discriminator: the error kind and the message text cannot establish a
// no-mutation outcome on their own.
type knownNoMutation interface {
	KnownNoMutation() bool
}

// nodeRemovalRefusal names the one support condition that blocks a removal.
// The empty value means the node carries no support and may be deleted.
type nodeRemovalRefusal string

const (
	refusalEpisodeAttributed nodeRemovalRefusal = "episode-attributed"
	refusalFactSupported     nodeRemovalRefusal = "fact-supported"
)

// DeleteEntityNode deletes one entity node strictly inside one group's graph,
// and only when nothing supports it. groupID nil means the configured default
// group; the caller above the engine always passes the derived chat group.
// nodeUUID must be non-blank.
//
// Contract:
//   - missing / already-deleted / cross-group target: Deleted 0, no error, no
//     graph mutation, no model calls
//   - a node any episode still mentions, or that any RELATES_TO edge still
//     touches: an actionable refusal error and no mutation; membership edges
//     are not support and do not refuse the deletion
//   - a support-free node: the detach removes the node and every incident edge
//     that remains, including a membership edge
//   - a confirmed no-mutation storage refusal is returned as the storage error
//     itself, never as an unknown outcome
//   - any other failure after the detach dispatch returns
//     *PartialOrUnknownError with this operation and the node UUID; never a
//     count
func (g *GraphMemory) DeleteEntityNode(ctx context.Context, groupID *string, nodeUUID string) (DeleteEntityNodeResult, error) {
	const op = opDeleteEntityNode
	ctx, release, err := g.beginOp(ctx, op)
	if err != nil {
		return DeleteEntityNodeResult{}, err
	}
	defer release()

	if strings.TrimSpace(nodeUUID) == "" {
		return DeleteEntityNodeResult{}, grapherr.NewValidationError(op,
			"the node UUID is blank: pass the UUID of the entity node to delete from the group")
	}
	bound, err := g.bound(ctx, groupID)
	if err != nil {
		return DeleteEntityNodeResult{}, err
	}

	// Existence: the group-scoped plural read with a one-element slice. The
	// group scope belongs to the read, so a foreign-group UUID resolves to
	// nothing here.
	found, err := bound.ops.entities.GetByUUIDs(ctx, []string{nodeUUID})
	if err != nil {
		return DeleteEntityNodeResult{}, err
	}
	if len(found) == 0 {
		return DeleteEntityNodeResult{Deleted: 0}, nil
	}
	node := found[0]

	// Policy check: refuse while anything still supports the node.
	refusal, err := checkNodeRemovalSupport(ctx, bound, node.UUID)
	if err != nil {
		return DeleteEntityNodeResult{}, err
	}
	if refusal != "" {
		return DeleteEntityNodeResult{}, nodeRemovalRefusalError(op, node.UUID, refusal)
	}

	// Re-check immediately before the detach. The caller's per-chat gate
	// serializes new mutations and narrows this window; it cannot revoke a
	// command already dispatched to the backend.
	var boundary dispatchBoundary
	refusal, err = checkNodeRemovalSupport(ctx, bound, node.UUID)
	if err != nil {
		return DeleteEntityNodeResult{}, err
	}
	if refusal != "" {
		return DeleteEntityNodeResult{}, nodeRemovalRefusalError(op, node.UUID, refusal)
	}

	boundary.Cross()
	if err := bound.ops.helpers.DeleteEntityNodes(ctx, []string{node.UUID}); err != nil {
		var confirmed knownNoMutation
		if errors.As(err, &confirmed) {
			// The storage layer proved the guarded statement deleted nothing;
			// the error already names the condition and the recovery.
			return DeleteEntityNodeResult{}, err
		}
		return DeleteEntityNodeResult{}, boundary.wrapFailure(op, node.UUID, err)
	}
	return DeleteEntityNodeResult{Deleted: 1}, nil
}

// checkNodeRemovalSupport reports which support condition blocks the removal,
// or the empty refusal when the node is support-free. Attribution is read
// first so an attributed node costs one read; the fact read runs only when no
// episode mentions the node.
func checkNodeRemovalSupport(ctx context.Context, bound boundStorage, nodeUUID string) (nodeRemovalRefusal, error) {
	mentioners, err := bound.ops.helpers.EpisodesByNode(ctx, nodeUUID)
	if err != nil {
		return "", err
	}
	if len(mentioners) > 0 {
		return refusalEpisodeAttributed, nil
	}
	incident, err := bound.ops.removal.IncidentEntityEdges(ctx, []string{nodeUUID})
	if err != nil {
		return "", err
	}
	if len(incident) > 0 {
		return refusalFactSupported, nil
	}
	return "", nil
}

// nodeRemovalRefusalError renders one support refusal as an actionable
// validation error: it names the reason, the node UUID, and the recovery path.
// The generic validation recovery line is appended by the taxonomy and is not
// repeated here.
func nodeRemovalRefusalError(op, nodeUUID string, refusal nodeRemovalRefusal) error {
	if refusal == refusalFactSupported {
		return grapherr.NewValidationError(op, fmt.Sprintf(
			"the entity node %s cannot be deleted because at least one RELATES_TO fact relationship still touches it; delete those facts first and retry",
			nodeUUID))
	}
	return grapherr.NewValidationError(op, fmt.Sprintf(
		"the entity node %s cannot be deleted because at least one stored episode still mentions it; delete the episodes that mention it first and retry, because a node is removed together with its last mentioning episode",
		nodeUUID))
}
