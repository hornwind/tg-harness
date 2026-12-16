package driver

import (
	"fmt"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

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
func DateParams(field string, groups [][]search.DateFilter) (map[string]any, []string, error) {
	params := map[string]any{}
	var b strings.Builder
	b.WriteString("(")
	for i, group := range groups {
		for j, df := range group {
			if dateOpNeedsDate(df.Op) {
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
		return NullValue{}
	}
	return utils.FormatPythonISO(*date)
}

// andComparisons renders one OR group: its comparisons AND-joined, each
// comparison parenthesized against the edge binding e.
func andComparisons(field string, i int, group []search.DateFilter) string {
	parts := make([]string, len(group))
	for j, df := range group {
		if dateOpNeedsDate(df.Op) {
			parts[j] = fmt.Sprintf("(e.%s %s $%s)", field, df.Op, ijKey(field, i, j))
		} else {
			parts[j] = fmt.Sprintf("(e.%s %s)", field, df.Op)
		}
	}
	return strings.Join(parts, " AND ")
}

// dateOpNeedsDate reports whether the operator references a date
// parameter: the two null checks take no date.
func dateOpNeedsDate(op search.DateOp) bool { return op <= search.DateLte }

// nodeFilterClauses renders the node filter surface: a label alternation
// inlined on the node binding. A nil filter or unset field renders no
// clause.
func nodeFilterClauses(f *search.NodeSearchFilter) ([]string, map[string]any, error) {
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
func edgeFilterClauses(f *search.EdgeSearchFilter) ([]string, map[string]any, error) {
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
	// The four edge date fields in the pinned render order; the filter
	// type keeps its own accessor for the validation walk.
	for _, field := range []struct {
		name   string
		groups [][]search.DateFilter
	}{
		{"valid_at", f.ValidAt},
		{"invalid_at", f.InvalidAt},
		{"created_at", f.CreatedAt},
		{"expired_at", f.ExpiredAt},
	} {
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

// validateLabels rejects an explicitly empty label list and labels unsafe to
// interpolate into a label alternation before any query text is built. A nil
// label field means unset and is handled by the callers before this check.
func validateLabels(labels []string) error {
	if len(labels) == 0 {
		return grapherr.NewValidationError("search-filters",
			"the label filter is set but lists no labels: an empty alternation matches nothing or everything depending on the renderer, so it is rejected before any query text is built. Supply at least one label, or leave the filter unset")
	}
	for _, label := range labels {
		if err := models.ValidateLabel(label); err != nil {
			return err
		}
	}
	return nil
}
