package driver

import (
	"context"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// falkorPersistence is the FalkorDB persistence adapter: the assembled
// per-scope operation sets over the root's typed repositories and the
// moved pipeline mechanics. It owns no state beyond the root; the scope
// binding below routes every operation set to its graph view.
type falkorPersistence struct{ root *Root }

// NewFalkorPersistence assembles the per-scope persistence set over the
// root the composition layer constructed: one value whose exported
// methods expose every persistence operation set (node/edge/episode/saga/
// community saves and reads, pipeline lookups, helper and deletion
// operations, community machinery). The composition layer in the consumer
// package is the named cross-package caller; the concrete type
// deliberately stays unexported, making this constructor the adapter's
// single exported name.
func NewFalkorPersistence(root *Root) falkorPersistence {
	return falkorPersistence{root: root}
}

// Scope binds every operation set to one group scope. A nil group and the
// explicit underscore both resolve to the reserved default scope; every
// other value, including the explicit empty string, is kept verbatim. The
// view resolution is the single routing authority: the bound operations
// address exactly the graph key this scope maps to.
func (p falkorPersistence) Scope(groupID *string) falkorScope {
	return falkorScope{ops: pipelineOps{root: p.root, view: newView(p.root, groupID)}}
}

// falkorScope carries the bound view each operation set dispatches
// through. Its accessor methods hand out the per-set values; the sets
// share nothing mutable.
type falkorScope struct{ ops pipelineOps }

// Episodes returns the episodic-node repository of the bound scope.
func (s falkorScope) Episodes() *EpisodicNodeRepo {
	return s.ops.view.Episodes()
}

// Entities returns the entity-node repository of the bound scope.
func (s falkorScope) Entities() *EntityNodeRepo {
	return s.ops.view.EntityNodes()
}

// Edges returns the edge repository of the bound scope.
func (s falkorScope) Edges() *EdgeRepo {
	return s.ops.view.Edges()
}

// Sagas returns the saga-node repository of the bound scope.
func (s falkorScope) Sagas() *SagaNodeRepo {
	return s.ops.view.Sagas()
}

// Communities returns the community-node repository of the bound scope.
func (s falkorScope) Communities() *CommunityNodeRepo {
	return s.ops.view.Communities()
}

// Memberships returns the membership-edge repository of the bound scope;
// membership edges ride the shared edge repository.
func (s falkorScope) Memberships() *EdgeRepo {
	return s.ops.view.Edges()
}

// Lookups returns the pipeline store lookups of the bound scope: the
// prior-episode window, the exact-name node lookup and the saga lookups.
func (s falkorScope) Lookups() lookupOps {
	return lookupOps{s.ops}
}

// Helpers returns the episode maintenance operations of the bound scope.
func (s falkorScope) Helpers() episodeHelperOps {
	return episodeHelperOps{s.ops}
}

// Removal widens the helper set with the incident RELATES_TO read of the
// retention rule.
func (s falkorScope) Removal() removalOps {
	return removalOps{episodeHelperOps{s.ops}}
}

// Deletion returns the record-kind-restricted destructive helpers of the
// bound scope.
func (s falkorScope) Deletion() deletionOps {
	return deletionOps{s.ops}
}

// CommunityQueries returns the community machinery lookups of the bound
// scope, including the two community-edge endpoint matches.
func (s falkorScope) CommunityQueries() communityQueryOps {
	return communityQueryOps{s.ops}
}

// removalOps is the helper set plus the incident RELATES_TO read only the
// scoped removal needs.
type removalOps struct{ episodeHelperOps }

// IncidentEntityEdges returns the RELATES_TO edges incident to the given
// node UUIDs in either orientation; an empty UUID list reads nothing.
func (r removalOps) IncidentEntityEdges(ctx context.Context, nodeUUIDs []string) ([]models.EntityEdge, error) {
	if len(nodeUUIDs) == 0 {
		return nil, nil
	}
	return r.view.Edges().GetIncidentByNodeUUIDs(ctx, nodeUUIDs)
}
