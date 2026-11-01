// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package search

import (
	"errors"
	"fmt"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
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
// date or switch to a null-check operator. Rendering (DateParams) stays
// total and binds a null parameter for this combination; validation is
// enforced at the search entry, not by the renderer.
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
// fields are OR-lists of AND-lists; DateParams keys their parameters by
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

// DateParams renders one date field's OR-of-AND groups into the i_j keyed
// parameter map plus the field's WHERE fragment. The fragment shape is
// byte-identical to the pinned constructor: one pair of outer parens,
// " AND " joining comparisons inside a group, " OR " joining groups, and
// per-comparison parens with NO per-OR-group parens - so a group mixing
// AND and OR relies on AND binding tighter, and an empty group list
// renders "()" / "( OR )" exactly as upstream does.
//
// Parameters are keyed {field}_{i}_{j} with i the OR-group index and j
// the AND-index, the fix for the pinned inner-index-only keying where
// later OR groups overwrote earlier groups' dates. Every value-operator
// occurrence binds a parameter (null when Date is absent, preserving
// upstream's bind-even-when-missing behavior); null-check operators bind
// nothing. Rendering is total; the returned error is always nil and the
// signature keeps it for callers that pipeline validation downstream.
func DateParams(field string, groups [][]DateFilter) (map[string]any, []string, error) {
	params := map[string]any{}
	var b strings.Builder
	b.WriteString("(")
	for i, group := range groups {
		for j, df := range group {
			if df.Op.needsDate() {
				params[ijKey(field, i, j)] = dateParam(df.Date)
			}
		}
		b.WriteString(andComparisons(field, i, group))
		if i != len(groups)-1 {
			b.WriteString(" OR ")
		}
	}
	b.WriteString(")")
	return params, []string{b.String()}, nil
}

// ijKey builds the composite parameter key: field_ORindex_ANDindex.
func ijKey(field string, i, j int) string {
	return fmt.Sprintf("%s_%d_%d", field, i, j)
}

// dateParam encodes one comparison value: the Python-compatible ISO
// string, or the shared null sentinel for an absent date.
func dateParam(date *time.Time) any {
	if date == nil {
		return driver.NullValue{}
	}
	return utils.FormatPythonISO(*date)
}

// andComparisons renders one OR group: its comparisons AND-joined, each
// comparison parenthesized against the edge binding e.
func andComparisons(field string, i int, group []DateFilter) string {
	parts := make([]string, len(group))
	for j, df := range group {
		if df.Op.needsDate() {
			parts[j] = fmt.Sprintf("(e.%s %s $%s)", field, df.Op, ijKey(field, i, j))
		} else {
			parts[j] = fmt.Sprintf("(e.%s %s)", field, df.Op)
		}
	}
	return strings.Join(parts, " AND ")
}

// nodeFilterClauses renders the node filter surface: a label alternation
// inlined on the node binding. A nil filter or unset field renders no
// clause.
func nodeFilterClauses(f *NodeSearchFilter) ([]string, map[string]any, error) {
	if f == nil || f.NodeLabels == nil {
		return nil, nil, nil
	}
	if err := validateLabels(f.NodeLabels); err != nil {
		return nil, nil, err
	}
	return []string{fmt.Sprintf("n:%s", strings.Join(f.NodeLabels, "|"))}, map[string]any{}, nil
}

// edgeFilterClauses renders the edge filter surface in the pinned field
// order: edge type and UUID membership (lowercase "in"), endpoint UUID
// membership against n (source) and m (target), endpoint label
// alternations AND-joined across both endpoints, then the four date
// fields' OR-of-AND fragments.
func edgeFilterClauses(f *EdgeSearchFilter) ([]string, map[string]any, error) {
	if f == nil {
		return nil, nil, nil
	}
	clauses := make([]string, 0, 9)
	params := map[string]any{}
	if f.EdgeTypes != nil {
		clauses = append(clauses, "e.name in $edge_types")
		params["edge_types"] = f.EdgeTypes
	}
	if f.EdgeUUIDs != nil {
		clauses = append(clauses, "e.uuid in $edge_uuids")
		params["edge_uuids"] = f.EdgeUUIDs
	}
	if f.EdgeSourceNodeUUIDs != nil {
		clauses = append(clauses, "n.uuid IN $edge_source_node_uuids")
		params["edge_source_node_uuids"] = f.EdgeSourceNodeUUIDs
	}
	if f.EdgeTargetNodeUUIDs != nil {
		clauses = append(clauses, "m.uuid IN $edge_target_node_uuids")
		params["edge_target_node_uuids"] = f.EdgeTargetNodeUUIDs
	}
	if f.NodeLabels != nil {
		if err := validateLabels(f.NodeLabels); err != nil {
			return nil, nil, err
		}
		alternation := strings.Join(f.NodeLabels, "|")
		clauses = append(clauses, fmt.Sprintf("n:%s AND m:%s", alternation, alternation))
	}
	for _, field := range f.dateFields() {
		if field.groups == nil {
			continue
		}
		dateParams, fragments, err := DateParams(field.name, field.groups)
		if err != nil {
			return nil, nil, err
		}
		for key, value := range dateParams {
			params[key] = value
		}
		clauses = append(clauses, fragments...)
	}
	return clauses, params, nil
}

// validateLabels rejects labels unsafe to interpolate into a label
// alternation before any query text is built.
func validateLabels(labels []string) error {
	for _, label := range labels {
		if err := models.ValidateLabel(label); err != nil {
			return err
		}
	}
	return nil
}
