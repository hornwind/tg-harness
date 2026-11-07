package bolt

import (
	"context"
	"errors"
	"fmt"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// Operations named by the update failures.
const (
	opMergeNodeAttributes  = "merge-node-attributes"
	opSaveInvalidatedEdges = "save-invalidated-edges"
)

// MergeNodeAttributes updates one entity node's attributes additively: stored
// keys the incoming set omits keep their values, repeated scalars take the
// incoming value, arrays union by element kind, an explicit nil removes the
// stored property, and base-key collisions are skipped rather than rejected,
// which is what the FalkorDB write path does.
//
// The whole read-merge-write runs under the per-identity process lock and
// dispatches one save statement, so a concurrent writer on the same identity
// cannot lose an accepted union. A missing stored node merges from an empty set
// and creates the node: a post-delete update legitimately recreates, and a
// resurrection guard would forbid a documented behavior.
//
// The node's own group field and the caller's scope are two statements of the
// same fact; when both are present they must agree, because writing the node
// into a partition other than the one the caller named would be a silent
// cross-group move.
func (s *Store) MergeNodeAttributes(ctx context.Context, group *string, node models.EntityNode) error {
	if err := ctx.Err(); err != nil {
		return grapherr.NewCancelledError(opMergeNodeAttributes, err)
	}
	partition, err := resolvePartitionScope(group)
	if err != nil {
		return err
	}
	if node.GroupID != "" && node.GroupID != partition {
		return validationErrorf(opMergeNodeAttributes,
			"the node %s names group partition %q while the call scope resolves to %q: the update would land in a partition the caller did not name. Correct the node's group or the scope so both name the same partition, then retry; nothing was written",
			node.UUID, node.GroupID, partition)
	}
	node.GroupID = partition
	incoming, err := s.prevalidateEntityNodes([]models.EntityNode{node}, s.root.VectorDimension())
	if err != nil {
		return restateUpdateRejection(opMergeNodeAttributes, err)
	}

	key := guardKey(string(kindEntityNode), partition, node.UUID)
	s.guard.Lock(key)
	defer s.guard.Unlock(key)

	stored, err := s.findEntityNode(ctx, opMergeNodeAttributes, nodeKey{kind: kindEntityNode, groupID: partition, uuid: node.UUID})
	if err != nil {
		return err
	}
	statement, _, err := prepareEntityNode(node, incoming[0], stored.Attributes)
	if err != nil {
		return err
	}
	return s.exec(ctx, opMergeNodeAttributes, statement.query, statement.params)
}

// SaveInvalidatedEdges persists edges whose temporal window the application
// closed or whose support list changed. The complete batch is validated before
// the first save, so a malformed row costs no dispatch; the saves then run one
// edge at a time under that edge's identity locks. A failure partway leaves the
// earlier saves acknowledged and the later edges untouched: the caller receives
// the classified error and the partial outcome stands, with no rollback
// attempted or claimed. An empty batch is a no-op.
func (s *Store) SaveInvalidatedEdges(ctx context.Context, group *string, edges []models.EntityEdge) error {
	if err := ctx.Err(); err != nil {
		return grapherr.NewCancelledError(opSaveInvalidatedEdges, err)
	}
	if len(edges) == 0 {
		return nil
	}
	partition, err := resolvePartitionScope(group)
	if err != nil {
		return err
	}
	batch := make([]models.EntityEdge, len(edges))
	rows := make([]relRow, len(edges))
	for i, edge := range edges {
		if edge.GroupID != "" && edge.GroupID != partition {
			return validationErrorf(opSaveInvalidatedEdges,
				"the edge %s at index %d names group partition %q while the call scope resolves to %q: the update would land in a partition the caller did not name. Correct the edge's group or the scope so both name the same partition, then retry; nothing was written",
				edge.UUID, i, edge.GroupID, partition)
		}
		edge.GroupID = partition
		batch[i] = edge
		rows[i] = relRow{
			uuid:      edge.UUID,
			groupID:   partition,
			source:    edge.SourceNodeUUID,
			target:    edge.TargetNodeUUID,
			createdAt: edge.CreatedAt,
		}
	}
	if _, err := prevalidateEntityEdges(batch, s.root.VectorDimension()); err != nil {
		return restateUpdateRejection(opSaveInvalidatedEdges, err)
	}
	if err := stagePairs(relRelatesTo, rows); err != nil {
		return restateUpdateRejection(opSaveInvalidatedEdges, err)
	}
	for i, edge := range batch {
		if err := s.SaveEntityEdgeBatch(ctx, []models.EntityEdge{edge}); err != nil {
			s.root.logger.WithString("op", opSaveInvalidatedEdges).
				WithString("group_id", partition).
				WithInt("acknowledged", i).
				WithInt("total", len(batch)).
				WithError(err).
				Warn("an edge update batch stopped partway; the acknowledged updates stand and the later edges were not attempted")
			return partialSaveError(i, len(edges), err)
		}
	}
	return nil
}

// restateUpdateRejection reports a row rejection under the update operation. The
// update path shares the save path's row rules instead of restating them, so only
// the operation label has to be corrected for observability.
func restateUpdateRejection(op string, err error) error {
	typed, ok := errors.AsType[*grapherr.Error](err)
	if !ok {
		return grapherr.NewValidationError(op, err.Error())
	}
	return &grapherr.Error{Kind: typed.Kind, Op: op, Detail: typed.Detail, Cause: typed.Cause}
}

// partialSaveError reports a sequential save that failed after some edges were
// acknowledged. The error keeps the classifier of the failure and states the
// partial outcome instead of implying an atomicity the batch never had.
func partialSaveError(acknowledged, total int, cause error) error {
	failure := grapherr.KindQuery
	if typed, ok := errors.AsType[*grapherr.Error](cause); ok {
		failure = typed.Kind
		switch {
		case typed.Cause != nil:
			cause = typed.Cause
		default:
			// The nested error's recovery line describes its own kind, not
			// what this unit already touched, and stating it twice reads as a
			// contradiction; keep only the detail.
			cause = errors.New(typed.Detail)
		}
	}
	return &grapherr.Error{
		Kind: failure,
		Op:   opSaveInvalidatedEdges,
		Detail: fmt.Sprintf(
			"%d of %d edge updates were acknowledged before this failure, so those updates stand; the %d later edges were not attempted and nothing is rolled back. Re-read the affected edges to see what is stored, then send the edges whose update is still missing",
			acknowledged, total, total-acknowledged),
		Cause: cause,
	}
}
