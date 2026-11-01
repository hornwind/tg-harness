package driver

import (
	"context"
	"fmt"
	"maps"
	"slices"
	"strings"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/graphlog"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

const opBuildIndices = "build-indices"

// BuildIndicesAndConstraints creates or verifies the full index inventory
// for one group's graph key. It is an ADMINISTRATIVE, caller-sequential
// operation: the caller guarantees no concurrent operations for the group,
// including a concurrent first-use initialization of the same key.
//
// With deleteExisting the key is introspected and every reported index is
// dropped first (this is the only code path in the package that drops
// indexes), so a key holding wrong-dimension or foreign indexes can be
// rebuilt; the drops target every index the server reports, not only the
// driver's own inventory. The rebuild itself always routes through the
// readiness retry entry: a key stuck failed after an earlier attempt
// recovers here, and a stale ready record is refreshed after the drops.
func (r *Root) BuildIndicesAndConstraints(ctx context.Context, groupID string, deleteExisting bool) error {
	if err := models.ValidateGroupID(groupID); err != nil {
		return err
	}
	key := newView(r, &groupID).graphKey
	if deleteExisting {
		init, ok := r.initializer.(*falkorIndexInitializer)
		if !ok {
			return grapherr.NewValidationError(opBuildIndices,
				"the delete-existing rebuild requires the driver's own index layer, but a different index initializer is installed: construct the driver through New so the administrative drop path exists, or drop the graph instead")
		}
		release, err := r.beginAdmission(opBuildIndices)
		if err != nil {
			return err
		}
		err = init.dropAll(ctx, key)
		release()
		if err != nil {
			return err
		}
	}
	return r.RetryInitialization(ctx, key)
}

// dropAll drops every index introspected on one graph key. It is the only
// place the driver issues DROP statements; the readiness initializer never
// drops anything. The caller already holds drain admission and guarantees
// no concurrent same-graph operations. The caller's context AND shutdown
// admission are checked before the introspection and before every DROP
// boundary, so neither a canceled caller nor a Close that stopped
// admission mid-sequence has further statements dispatched.
func (f *falkorIndexInitializer) dropAll(ctx context.Context, key string) error {
	if err := f.root.checkDispatchBoundary(ctx, opBuildIndices); err != nil {
		return err
	}
	client, err := f.root.control(ctx)
	if err != nil {
		return err
	}
	// One options value serves every dispatch: the configured per-query
	// timeout applies to the introspection and the DROP statements alike.
	options := f.root.queryOptions()
	records, err := f.introspect(ctx, client, key, options)
	if err != nil {
		return dispatchError(opBuildIndices, fmt.Sprintf(
			"reading the indexes of graph key %q for the administrative rebuild", key), err)
	}
	slices.SortStableFunc(records, func(a, b indexRecord) int {
		if c := strings.Compare(a.label, b.label); c != 0 {
			return c
		}
		return strings.Compare(a.entityType, b.entityType)
	})
	for _, rec := range records {
		for _, attr := range slices.Sorted(maps.Keys(rec.types)) {
			for _, kind := range sortedKinds(rec.types[attr]) {
				cypher, droppable, err := dropStatement(rec, attr, kind)
				if err != nil {
					return err
				}
				if !droppable {
					f.root.logger.Warn("skipping an index kind the rebuild cannot drop",
						graphlog.Field{Key: "graph_key", Value: key},
						graphlog.Field{Key: "label", Value: rec.label},
						graphlog.Field{Key: "property", Value: attr},
						graphlog.Field{Key: "kind", Value: kind})
					continue
				}
				if err := f.root.checkDispatchBoundary(ctx, opBuildIndices); err != nil {
					return err
				}
				if err := f.run(ctx, client, key, cypher, options); err != nil {
					return dispatchError(opBuildIndices, fmt.Sprintf(
						"dropping the %s index on :%s(%s) of graph key %q during the administrative rebuild",
						kind, rec.label, attr, key), err)
				}
			}
		}
	}
	return nil
}

// dropStatement renders the DROP statement for one introspected index. The
// label and property come from the server, so both pass the identifier
// validation before any formatting; property names share the label
// identifier charset. droppable is false for kinds with no known drop form.
func dropStatement(rec indexRecord, attr, kind string) (cypher string, droppable bool, err error) {
	if err := AssertLabel(rec.label); err != nil {
		return "", false, grapherr.NewValidationError(opBuildIndices, fmt.Sprintf(
			"the server reported an index on label %q, which is not safe to interpolate into a drop statement: the administrative rebuild refuses to guess a drop form for it. Inspect the graph key manually and drop the index by hand: %v",
			rec.label, err))
	}
	if err := AssertLabel(attr); err != nil {
		return "", false, grapherr.NewValidationError(opBuildIndices, fmt.Sprintf(
			"the server reported an index on property %q of label %q, which is not safe to interpolate into a drop statement: the administrative rebuild refuses to guess a drop form for it. Inspect the graph key manually and drop the index by hand: %v",
			attr, rec.label, err))
	}
	switch kind {
	case kindNameRange:
		// Drop forms verified against the pinned image: range indexes take
		// the attribute form (one drop per attribute of a composite), and
		// vector indexes require their own DROP VECTOR form - the range
		// form reports "no such index" for a vector attribute.
		return fmt.Sprintf("DROP INDEX ON :%s(%s)", rec.label, attr), true, nil
	case kindNameVector:
		if rec.entityType == entityTypeRelationship {
			return fmt.Sprintf("DROP VECTOR INDEX FOR ()-[e:%s]-() ON (e.%s)", rec.label, attr), true, nil
		}
		return fmt.Sprintf("DROP VECTOR INDEX FOR (n:%s) ON (n.%s)", rec.label, attr), true, nil
	case kindNameFulltext:
		if rec.entityType == entityTypeRelationship {
			return fmt.Sprintf("DROP FULLTEXT INDEX FOR ()-[e:%s]-() ON (e.%s)", rec.label, attr), true, nil
		}
		return fmt.Sprintf("DROP FULLTEXT INDEX FOR (n:%s) ON (n.%s)", rec.label, attr), true, nil
	default:
		return "", false, nil
	}
}

// sortedKinds decodes the kind list one attribute reports, in stable order.
func sortedKinds(declared any) []string {
	items, ok := declared.([]any)
	if !ok {
		return nil
	}
	kinds := make([]string, 0, len(items))
	for _, item := range items {
		if kind, isStr := item.(string); isStr {
			kinds = append(kinds, kind)
		}
	}
	slices.Sort(kinds)
	return kinds
}
