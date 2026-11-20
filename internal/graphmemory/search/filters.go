// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package search

import (
	"errors"
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

const opSearchFilters = "search-filters"

// DateOp is one comparison operator of a date filter. The first six
// operators compare against a bound date parameter; the two null checks
// take no date.
type DateOp uint8

const (
	DateEq DateOp = iota
	DateNeq
	DateGt
	DateLt
	DateGte
	DateLte
	DateIsNull
	DateIsNotNull
)

// String renders the operator exactly as it appears in a WHERE fragment.
func (op DateOp) String() string {
	switch op {
	case DateEq:
		return "="
	case DateNeq:
		return "<>"
	case DateGt:
		return ">"
	case DateLt:
		return "<"
	case DateGte:
		return ">="
	case DateLte:
		return "<="
	case DateIsNull:
		return "IS NULL"
	case DateIsNotNull:
		return "IS NOT NULL"
	default:
		return fmt.Sprintf("DateOp(%d)", uint8(op))
	}
}

// needsDate reports whether the operator references a date parameter.
func (op DateOp) needsDate() bool { return op <= DateLte }

// DateFilter is one AND-list member: an optional instant plus a required
// comparison operator. OR lists are the outer slice.
type DateFilter struct {
	Date *time.Time
	Op   DateOp
}

// Validate rejects a value operator without a date: comparing against a
// missing instant silently matches nothing, so the caller must supply the
// date or switch to a null-check operator. Rendering implements the same
// distinction and binds a null parameter for this combination;
// validation is enforced at the search entry, not by the renderer.
func (f DateFilter) Validate() error {
	if f.Op.needsDate() && f.Date == nil {
		return grapherr.NewValidationError(opSearchFilters, fmt.Sprintf(
			"date filter uses the operator %q without a date: supply Date, or use the IS NULL / IS NOT NULL operators which take none",
			f.Op,
		))
	}
	return nil
}

// NodeSearchFilter carries ONLY the fields node search applies: endpoint
// label alternation. AnySet reports whether any field is set; a present
// but empty slice counts as set, mirroring the pinned None check.
type NodeSearchFilter struct {
	NodeLabels []string
}

// AnySet implements Filter.
func (f *NodeSearchFilter) AnySet() bool { return f != nil && f.NodeLabels != nil }

// EdgeSearchFilter carries ONLY the fields edge search applies. Date
// fields are OR-lists of AND-lists; the renderer keys their parameters by
// OR- and AND-index so parallel OR groups never overwrite each other.
type EdgeSearchFilter struct {
	EdgeTypes           []string
	EdgeUUIDs           []string
	EdgeSourceNodeUUIDs []string
	EdgeTargetNodeUUIDs []string
	NodeLabels          []string // endpoint labels
	ValidAt             [][]DateFilter
	InvalidAt           [][]DateFilter
	CreatedAt           [][]DateFilter
	ExpiredAt           [][]DateFilter
}

// AnySet implements Filter.
func (f *EdgeSearchFilter) AnySet() bool {
	if f == nil {
		return false
	}
	set := f.EdgeTypes != nil ||
		f.EdgeUUIDs != nil ||
		f.EdgeSourceNodeUUIDs != nil ||
		f.EdgeTargetNodeUUIDs != nil ||
		f.NodeLabels != nil ||
		f.ValidAt != nil ||
		f.InvalidAt != nil ||
		f.CreatedAt != nil ||
		f.ExpiredAt != nil
	return set
}

// dateFields lists the four edge date fields in the fixed render order.
func (f *EdgeSearchFilter) dateFields() []struct {
	name   string
	groups [][]DateFilter
} {
	return []struct {
		name   string
		groups [][]DateFilter
	}{
		{"valid_at", f.ValidAt},
		{"invalid_at", f.InvalidAt},
		{"created_at", f.CreatedAt},
		{"expired_at", f.ExpiredAt},
	}
}

// Validate rejects filter combinations the search entry refuses: a value
// operator without a date, or an endpoint label unsafe to interpolate
// into a label alternation.
func (f *EdgeSearchFilter) Validate() error {
	if f == nil {
		return nil
	}
	for _, field := range f.dateFields() {
		for i, group := range field.groups {
			for j, df := range group {
				if err := df.Validate(); err != nil {
					return grapherr.NewValidationError(opSearchFilters, fmt.Sprintf(
						"%s OR-group %d position %d: %v",
						field.name, i, j, grapherrDetail(err),
					))
				}
			}
		}
	}
	for _, label := range f.NodeLabels {
		if err := models.ValidateLabel(label); err != nil {
			return err
		}
	}
	return nil
}

// grapherrDetail extracts the actionable part of a grapherr error for
// nesting inside a larger detail message.
func grapherrDetail(err error) string {
	if graphErr, ok := errors.AsType[*grapherr.Error](err); ok {
		return graphErr.Detail
	}
	return err.Error()
}
