// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package utils

import (
	"fmt"
	"regexp"
	"time"
)

// parseLayouts are the accepted timestamp shapes, tried in order: a datetime
// with a Z or ±HH:MM zone suffix, a naive datetime (read as UTC), and a bare
// date. Fractional seconds of any length are optional on both datetime
// layouts; a lowercase z suffix is rejected, matching the reference parser.
var parseLayouts = []string{
	"2006-01-02T15:04:05.999999999Z07:00",
	"2006-01-02T15:04:05.999999999",
	"2006-01-02",
}

// FormatPythonISO renders t as Python datetime.isoformat() does after UTC
// normalization: a +00:00 suffix, and six fractional digits only when the
// microsecond part is nonzero (sub-microsecond nanoseconds are truncated;
// Python datetime resolution is microseconds). The fraction's presence is
// mixed precision, so lexicographic ordering of these strings is NOT a total
// order across the second/microsecond boundary: a value with a fraction
// sorts after the whole-second value one second later. Parse before ordering
// or comparing stored strings.
func FormatPythonISO(t time.Time) string {
	u := t.UTC()
	if micros := u.Nanosecond() / int(time.Microsecond); micros != 0 {
		return fmt.Sprintf("%s.%06d+00:00", u.Format("2006-01-02T15:04:05"), micros)
	}
	return fmt.Sprintf("%s+00:00", u.Format("2006-01-02T15:04:05"))
}

// ParseFlexible accepts the timestamp forms the pipeline receives: bare
// dates, naive datetimes (interpreted as UTC, the upstream ensure_utc
// assumption for zoneless values), and datetimes with a Z or ±HH:MM suffix
// (normalized to UTC). All other inputs are errors; callers log and skip
// parse failures, so the error text names the accepted shapes.
func ParseFlexible(s string) (time.Time, error) {
	var lastErr error
	for _, layout := range parseLayouts {
		t, err := time.Parse(layout, s)
		if err == nil {
			return t.UTC(), nil
		}
		lastErr = err
	}
	return time.Time{}, fmt.Errorf("cannot parse timestamp %q as ISO 8601 (accepted: YYYY-MM-DD, YYYY-MM-DDTHH:MM:SS[.fraction], or either datetime form with a Z or ±HH:MM zone suffix; naive values are read as UTC): %s", s, lastErr)
}

// The three patterns below mirror the reference implementation in
// graphiti_core/utils/maintenance/temporal_edge_utils.py word for word; keep
// them in sync with that file.
var (
	futureAssertionRe = regexp.MustCompile(`(?i)\b(will|shall|is going to|are going to|going to|plans? to|planned to|planning to|intends? to|intended to|expects? to|expected to|promises? to|promised to|scheduled to|is scheduled to|are scheduled to|set to|aims? to|aimed to|committed to)\b|[a-z]+'ll\b`)
	deadlineRe        = regexp.MustCompile(`(?i)\b(by|before|no later than|deadline|due by|due on)\b`)
	ongoingStateEndRe = regexp.MustCompile(`(?i)\b(until|through|thru|expires?|expired|ends?|ended|ending|stops?|stopped|ceases?|ceased|no longer)\b`)
)

// NormalizeFutureBounds clamps temporal bounds on future-tense facts, the
// policy of normalize_future_temporal_bounds in the reference port: for a
// planned, promised or scheduled fact, valid_at is the statement's reference
// time, not the future occurrence date. invalid_at is only for facts that
// stop being true, so an invalid_at past the reference time is dropped only
// when the fact reads as a soft deadline: deadline wording present and no
// ongoing-state-end wording. Inputs are normalized to UTC; a nil reference
// disables both adjustments.
func NormalizeFutureBounds(fact string, reference, validAt, invalidAt *time.Time) (*time.Time, *time.Time) {
	if reference == nil || !futureAssertionRe.MatchString(fact) {
		return utcPtr(validAt), utcPtr(invalidAt)
	}
	ref := reference.UTC()
	valid := utcPtr(validAt)
	invalid := utcPtr(invalidAt)
	if valid == nil || valid.After(ref) {
		valid = &ref
	}
	if invalid != nil && invalid.After(ref) && deadlineRe.MatchString(fact) && !ongoingStateEndRe.MatchString(fact) {
		invalid = nil
	}
	return valid, invalid
}

func utcPtr(t *time.Time) *time.Time {
	if t == nil {
		return nil
	}
	u := t.UTC()
	return &u
}
