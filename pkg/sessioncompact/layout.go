package sessioncompact

import (
	"fmt"
	"math"
)

// WorkingStart returns the committed prefix length, or -1 for invalid metadata.
func (s *Session) WorkingStart() int {
	resolved, err := resolveLayout(s.layout, math.MaxInt)
	if err != nil {
		return -1
	}
	return resolved.spans[SegmentEligibleWorking].start
}

// SegmentKind identifies one construction-owned part of a session history.
// Kinds follow the fixed construction order from protected static context
// through eligible working history.
type SegmentKind int

const (
	// SegmentProtectedStatic is the configured static context (system prompt,
	// rules, available agents, reminders, loaded skills, tool catalog, or the
	// complete minimal prefix for isolated sessions).
	SegmentProtectedStatic SegmentKind = iota
	// SegmentProtectedPinnedMemory is the protected pinned-memory message.
	SegmentProtectedPinnedMemory
	// SegmentEligiblePriorSummary is the prior chat summary before examples;
	// it is eligible input to inherited compaction and is consumed once.
	SegmentEligiblePriorSummary
	// SegmentProtectedExamples is the configured example dialog.
	SegmentProtectedExamples
	// SegmentEligibleInherited is inherited conversation eligible for
	// inherited-region compaction.
	SegmentEligibleInherited
	// SegmentProtectedTask is the protected agent instructions, loaded skills
	// and original task.
	SegmentProtectedTask
	// SegmentEligibleWorking is working history eligible for working-region
	// compaction. It is always the last segment and extends to history end.
	SegmentEligibleWorking
)

// Segment records how many messages one construction segment owns.
type Segment struct {
	Kind  SegmentKind
	Count int
}

// Layout carries construction-owned segment boundaries for a session. It is
// metadata only and never enters model messages or persisted records.
type Layout struct {
	Segments []Segment
}

// ForkCounts holds the construction counts observed for a forked session.
type ForkCounts struct {
	ProtectedStatic       int
	ProtectedPinnedMemory int
	EligiblePriorSummary  int
	ProtectedExamples     int
	EligibleInherited     int
	ProtectedTask         int
}

// NewMinimalLayout protects the complete minimal construction prefix and
// leaves all later messages eligible as working history.
func NewMinimalLayout(protected int) Layout {
	return Layout{Segments: []Segment{
		{Kind: SegmentProtectedStatic, Count: protected},
		{Kind: SegmentEligibleWorking},
	}}
}

// NewForkLayout builds the ordered fork segment layout. Working history is
// open-ended and derived from the current history length.
func NewForkLayout(c ForkCounts) Layout {
	return Layout{Segments: []Segment{
		{Kind: SegmentProtectedStatic, Count: c.ProtectedStatic},
		{Kind: SegmentProtectedPinnedMemory, Count: c.ProtectedPinnedMemory},
		{Kind: SegmentEligiblePriorSummary, Count: c.EligiblePriorSummary},
		{Kind: SegmentProtectedExamples, Count: c.ProtectedExamples},
		{Kind: SegmentEligibleInherited, Count: c.EligibleInherited},
		{Kind: SegmentProtectedTask, Count: c.ProtectedTask},
		{Kind: SegmentEligibleWorking},
	}}
}

func cloneLayout(layout Layout) Layout {
	return Layout{Segments: append([]Segment(nil), layout.Segments...)}
}

const segmentKindCount = int(SegmentEligibleWorking) + 1

type segmentSpan struct {
	start int
	end   int
}

type resolvedLayout struct {
	layout  Layout
	spans   [segmentKindCount]segmentSpan
	present [segmentKindCount]bool
}

// resolveLayout validates construction metadata against the current history
// and computes one contiguous span per segment. The working segment is
// open-ended: its messages are everything after the fixed construction
// prefix, so appended working turns stay covered without mutating metadata.
func resolveLayout(layout Layout, historyLen int) (resolvedLayout, error) {
	var out resolvedLayout
	if len(layout.Segments) == 0 {
		return out, fmt.Errorf("layout has no segments")
	}
	cursor := 0
	prevKind := SegmentKind(-1)
	sawWorking := false
	for i, seg := range layout.Segments {
		if seg.Kind < SegmentProtectedStatic || seg.Kind > SegmentEligibleWorking {
			return out, fmt.Errorf("segment %d has unknown kind %d", i, seg.Kind)
		}
		if seg.Count < 0 {
			return out, fmt.Errorf("segment %d has negative count %d", i, seg.Count)
		}
		if seg.Kind <= prevKind {
			return out, fmt.Errorf("segment %d kind %d is out of order", i, seg.Kind)
		}
		if seg.Kind == SegmentEligiblePriorSummary && seg.Count > 1 {
			return out, fmt.Errorf("eligible prior summary segment counts %d messages, want at most one", seg.Count)
		}
		if seg.Kind == SegmentEligibleWorking {
			if i != len(layout.Segments)-1 {
				return out, fmt.Errorf("working segment must be last")
			}
			if cursor > historyLen {
				return out, fmt.Errorf("construction prefix exceeds history length %d", historyLen)
			}
			out.present[seg.Kind] = true
			out.spans[seg.Kind] = segmentSpan{start: cursor, end: historyLen}
			sawWorking = true
			prevKind = seg.Kind
			continue
		}
		if seg.Count > historyLen-cursor {
			return out, fmt.Errorf("segment %d kind %d count %d exceeds history length %d", i, seg.Kind, seg.Count, historyLen)
		}
		end := cursor + seg.Count
		out.present[seg.Kind] = true
		out.spans[seg.Kind] = segmentSpan{start: cursor, end: end}
		cursor = end
		prevKind = seg.Kind
	}
	if !sawWorking {
		return out, fmt.Errorf("layout has no working segment")
	}
	priorLen := out.spans[SegmentEligiblePriorSummary].end - out.spans[SegmentEligiblePriorSummary].start
	if priorLen > 0 && !out.present[SegmentEligibleInherited] {
		return out, fmt.Errorf("eligible prior summary requires an eligible inherited segment")
	}
	out.layout = cloneLayout(layout)
	for i := range out.layout.Segments {
		if out.layout.Segments[i].Kind == SegmentEligibleWorking {
			out.layout.Segments[i].Count = historyLen - cursor
		}
	}
	return out, nil
}

func (r resolvedLayout) spanOf(kind SegmentKind) segmentSpan {
	return r.spans[kind]
}

func (r resolvedLayout) has(kind SegmentKind) bool {
	return r.present[kind]
}
