package temporallane

import (
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// storedInterval is one fact's persisted temporal state. The reference
// predicate judges these values, and they are read back from what the engine
// actually stored, never predicted from the seeding script.
type storedInterval struct {
	uuid      string
	validAt   *time.Time
	invalidAt *time.Time
	createdAt time.Time
}

// bounds is one shape's temporal predicate inputs. A nil field means the
// shape does not constrain that dimension, and such a field must reach the
// engine as a nil group list: a present but empty list is read as a set
// filter and renders a broken empty conjunction.
type bounds struct {
	validAfter    *time.Time
	validBefore   *time.Time
	invalidAfter  *time.Time
	invalidBefore *time.Time
	createdAfter  *time.Time
	createdBefore *time.Time
	asOf          *time.Time
}

// anySet reports whether the shape constrains anything at all.
func (b bounds) anySet() bool {
	return b.validAfter != nil || b.validBefore != nil ||
		b.invalidAfter != nil || b.invalidBefore != nil ||
		b.createdAfter != nil || b.createdBefore != nil ||
		b.asOf != nil
}

// validate rejects a shape the filter rules do not define: a point-in-time
// instant combined with explicit validity bounds. The two are alternatives,
// not combinable inputs.
func (b bounds) validate() error {
	if b.asOf == nil {
		return nil
	}
	if b.validAfter != nil || b.validBefore != nil || b.invalidAfter != nil || b.invalidBefore != nil {
		return fmt.Errorf(
			"the shape supplies a point-in-time instant together with explicit validity bounds: express one or the other")
	}
	return nil
}

// edgeFilter renders the engine filter groups this shape submits. This is
// the shape table's construction side; admits below is its independent
// judgement side, so a mistake in one does not hide itself in the other.
func (b bounds) edgeFilter() search.EdgeSearchFilter {
	var filter search.EdgeSearchFilter
	if b.asOf != nil {
		// A fact that becomes valid exactly at the instant is inside the
		// window; a fact that stops being valid exactly at the instant is
		// outside it.
		filter.ValidAt = [][]search.DateFilter{
			{{Op: search.DateIsNull}},
			{{Date: b.asOf, Op: search.DateLte}},
		}
		filter.InvalidAt = [][]search.DateFilter{
			{{Op: search.DateIsNull}},
			{{Date: b.asOf, Op: search.DateGt}},
		}
	} else {
		filter.ValidAt = validGroups(b.validAfter, b.validBefore)
		filter.InvalidAt = invalidGroups(b.invalidAfter, b.invalidBefore)
	}
	filter.CreatedAt = createdGroups(b.createdAfter, b.createdBefore)
	return filter
}

// validGroups renders the validity-start alternatives. An unknown start
// abstains, so the is-null alternative sits beside the single conjunction
// that holds a range's two comparisons.
func validGroups(after, before *time.Time) [][]search.DateFilter {
	abstain := []search.DateFilter{{Op: search.DateIsNull}}
	switch {
	case after == nil && before == nil:
		return nil
	case after != nil && before == nil:
		return [][]search.DateFilter{abstain, {{Date: after, Op: search.DateGte}}}
	case after == nil && before != nil:
		return [][]search.DateFilter{abstain, {{Date: before, Op: search.DateLte}}}
	default:
		return [][]search.DateFilter{abstain, {
			{Date: after, Op: search.DateGte},
			{Date: before, Op: search.DateLte},
		}}
	}
}

// invalidGroups renders the validity-end alternatives. An unknown end means
// the fact never ended: it passes a lower bound, so that shape carries the
// is-null alternative; it fails an upper bound, so the upper-bound shape and
// the range carry none.
func invalidGroups(after, before *time.Time) [][]search.DateFilter {
	neverEnded := []search.DateFilter{{Op: search.DateIsNull}}
	switch {
	case after == nil && before == nil:
		return nil
	case after != nil && before == nil:
		return [][]search.DateFilter{neverEnded, {{Date: after, Op: search.DateGte}}}
	case after == nil && before != nil:
		return [][]search.DateFilter{{{Date: before, Op: search.DateLte}}}
	default:
		return [][]search.DateFilter{{
			{Date: after, Op: search.DateGte},
			{Date: before, Op: search.DateLte},
		}}
	}
}

// createdGroups renders the creation-time alternatives. The creation stamp
// is always populated, so these bounds are inclusive and never abstain.
func createdGroups(after, before *time.Time) [][]search.DateFilter {
	switch {
	case after == nil && before == nil:
		return nil
	case after != nil && before == nil:
		return [][]search.DateFilter{{{Date: after, Op: search.DateGte}}}
	case after == nil && before != nil:
		return [][]search.DateFilter{{{Date: before, Op: search.DateLte}}}
	default:
		return [][]search.DateFilter{{
			{Date: after, Op: search.DateGte},
			{Date: before, Op: search.DateLte},
		}}
	}
}

// admits is the reference predicate: the in-memory judgement of one stored
// interval against these bounds. It is written from the documented semantics
// rather than from the engine's rendering code.
func (b bounds) admits(in storedInterval) bool {
	if b.asOf != nil {
		if in.validAt != nil && in.validAt.After(*b.asOf) {
			return false
		}
		if in.invalidAt != nil && !in.invalidAt.After(*b.asOf) {
			return false
		}
	} else {
		if !admitsValidAt(in.validAt, b.validAfter, b.validBefore) {
			return false
		}
		if !admitsInvalidAt(in.invalidAt, b.invalidAfter, b.invalidBefore) {
			return false
		}
	}
	if b.createdAfter != nil && in.createdAt.Before(*b.createdAfter) {
		return false
	}
	if b.createdBefore != nil && in.createdAt.After(*b.createdBefore) {
		return false
	}
	return true
}

// admitsValidAt judges one validity start: unknown abstains, a known start
// must satisfy every supplied bound.
func admitsValidAt(validAt, after, before *time.Time) bool {
	if validAt == nil {
		return true
	}
	if after != nil && validAt.Before(*after) {
		return false
	}
	if before != nil && validAt.After(*before) {
		return false
	}
	return true
}

// admitsInvalidAt judges one validity end: unknown means never ended, which
// passes a lower bound and fails an upper bound (and therefore a range).
func admitsInvalidAt(invalidAt, after, before *time.Time) bool {
	if invalidAt == nil {
		return before == nil
	}
	if after != nil && invalidAt.Before(*after) {
		return false
	}
	if before != nil && invalidAt.After(*before) {
		return false
	}
	return true
}

// admittedSet is the predicate's answer for the whole stored corpus.
func (b bounds) admittedSet(intervals []storedInterval) map[string]struct{} {
	out := make(map[string]struct{}, len(intervals))
	for _, interval := range intervals {
		if b.admits(interval) {
			out[interval.uuid] = struct{}{}
		}
	}
	return out
}
