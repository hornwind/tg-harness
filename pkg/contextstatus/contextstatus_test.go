package contextstatus

import (
	"context"
	"math"
	"sync"
	"testing"
)

func TestParseTokens(t *testing.T) {
	tests := []struct {
		name string
		in   any
		want int64
		ok   bool
	}{
		{name: "int", in: 72400, want: 72400, ok: true},
		{name: "int8", in: int8(120), want: 120, ok: true},
		{name: "int16", in: int16(7240), want: 7240, ok: true},
		{name: "int32", in: int32(72400), want: 72400, ok: true},
		{name: "int64", in: int64(72400), want: 72400, ok: true},
		{name: "uint", in: uint(72400), want: 72400, ok: true},
		{name: "uint8", in: uint8(255), want: 255, ok: true},
		{name: "uint16", in: uint16(7240), want: 7240, ok: true},
		{name: "uint32", in: uint32(72400), want: 72400, ok: true},
		{name: "uint64", in: uint64(72400), want: 72400, ok: true},
		{name: "integral float64", in: float64(72400), want: 72400, ok: true},
		{name: "integral float32", in: float32(72400), want: 72400, ok: true},
		{name: "whole decimal string", in: "72400", want: 72400, ok: true},
		{name: "zero int", in: 0, ok: false},
		{name: "zero string", in: "0", ok: false},
		{name: "negative", in: -5, ok: false},
		{name: "negative string", in: "-5", ok: false},
		{name: "fractional float is rejected not truncated", in: 72400.7, ok: false},
		{name: "fractional float32 is rejected", in: float32(72400.7), ok: false},
		{name: "decimal string is rejected not truncated", in: "12.5", ok: false},
		{name: "padded string is rejected", in: " 72400", ok: false},
		{name: "NaN", in: math.NaN(), ok: false},
		{name: "infinity", in: math.Inf(1), ok: false},
		{name: "negative infinity", in: math.Inf(-1), ok: false},
		{name: "float magnitude past int64", in: 1e300, ok: false},
		{name: "max int64 accepted", in: int64(math.MaxInt64), want: math.MaxInt64, ok: true},
		{name: "uint64 overflow", in: uint64(math.MaxInt64) + 1, ok: false},
		{name: "overflow string", in: "99999999999999999999999", ok: false},
		{name: "nil", in: nil, ok: false},
		{name: "empty string", in: "", ok: false},
		{name: "unsupported kind bool", in: true, ok: false},
		{name: "unsupported kind struct", in: struct{}{}, ok: false},
		{name: "unsupported kind map", in: map[string]int{}, ok: false},
		{name: "unsupported kind slice", in: []int{}, ok: false},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, ok := ParseTokens(tt.in)
			if ok != tt.ok {
				t.Fatalf("ParseTokens(%v) ok = %v, want %v", tt.in, ok, tt.ok)
			}
			if ok && got != tt.want {
				t.Fatalf("ParseTokens(%v) = %d, want %d", tt.in, got, tt.want)
			}
		})
	}
}

// observePct records the token count corresponding to pct percent against a
// tracker created with the matching 100000-token capacity.
func observePct(tr *Tracker, pct float64) Snapshot {
	return tr.Observe(int64(math.Round(pct * 1000)))
}

func TestInitialThresholdStrict(t *testing.T) {
	tr := New(100000, InjectOn)
	snap := observePct(tr, 70.0)
	if snap.Utilization != 0.70 {
		t.Fatalf("exact 70%% must report 0.70, got %v", snap.Utilization)
	}
	if tr.ShouldInject([]string{"search"}) {
		t.Fatal("exact 70% must not inject: the threshold is strictly greater")
	}
	observePct(tr, 70.01)
	if !tr.ShouldInject([]string{"search"}) {
		t.Fatal("70.01% must inject")
	}
}

func TestWatermarkGrowthSequence(t *testing.T) {
	tr := New(100000, InjectOn)

	snap := observePct(tr, 72)
	if !tr.ShouldInject([]string{"search"}) {
		t.Fatal("72% must inject on the first crossing")
	}
	tr.Acknowledge(snap)

	observePct(tr, 75)
	if tr.ShouldInject([]string{"search"}) {
		t.Fatal("75% must not inject: only three points above the 72% watermark")
	}
	after := observePct(tr, 76.99)
	if tr.ShouldInject([]string{"search"}) {
		t.Fatal("76.99% must not inject: under five points above the watermark")
	}
	if !after.WatermarkSet || after.Watermark != 0.72 {
		t.Fatalf("watermark must stay at the acknowledged 0.72 across observations, got %v (set=%v)", after.Watermark, after.WatermarkSet)
	}
	observePct(tr, 77)
	if !tr.ShouldInject([]string{"search"}) {
		t.Fatal("77% must inject: exactly five points above the watermark")
	}
}

func TestJumpAndGrowth(t *testing.T) {
	tr := New(100000, InjectOn)

	snap := observePct(tr, 69)
	if tr.ShouldInject([]string{"search"}) {
		t.Fatal("69% is below the threshold and must not inject")
	}
	if !snap.UsedValid || snap.Seq != 1 {
		t.Fatal("69% is still observed as the latest response")
	}

	snap = observePct(tr, 93)
	if !tr.ShouldInject([]string{"search"}) {
		t.Fatal("93% must inject once the threshold is crossed")
	}
	tr.Acknowledge(snap)

	observePct(tr, 97.99)
	if tr.ShouldInject([]string{"search"}) {
		t.Fatal("97.99% must not inject: under five points above 93%")
	}
	observePct(tr, 98)
	if !tr.ShouldInject([]string{"search"}) {
		t.Fatal("98% must inject: five points above 93%")
	}
}

func TestManualAckMovesWatermark(t *testing.T) {
	// A manual report at 72% becomes the watermark even though no automatic
	// notice fired first.
	tr := New(100000, InjectOn)
	tr.Acknowledge(observePct(tr, 72))
	observePct(tr, 73)
	if tr.ShouldInject([]string{"search"}) {
		t.Fatal("73% after a manual 72% acknowledgment must not inject")
	}
	observePct(tr, 76.99)
	if tr.ShouldInject([]string{"search"}) {
		t.Fatal("76.99% after a manual 72% acknowledgment must not inject")
	}
	observePct(tr, 77)
	if !tr.ShouldInject([]string{"search"}) {
		t.Fatal("77% after a manual 72% acknowledgment must inject")
	}

	// An automatic notice at 80% followed by a manual report at 74% moves
	// the watermark down; the next automatic notice needs 79%.
	tr2 := New(100000, InjectOn)
	snap80 := observePct(tr2, 80)
	if !tr2.ShouldInject([]string{"search"}) {
		t.Fatal("80% must inject")
	}
	tr2.Acknowledge(snap80)
	tr2.Acknowledge(observePct(tr2, 74))
	if cur := tr2.Snapshot(); !cur.WatermarkSet || cur.Watermark != 0.74 {
		t.Fatalf("manual ack must replace the watermark downward, got %v (set=%v)", cur.Watermark, cur.WatermarkSet)
	}
	observePct(tr2, 78.99)
	if tr2.ShouldInject([]string{"search"}) {
		t.Fatal("78.99% after the downward 74% watermark must not inject")
	}
	observePct(tr2, 79)
	if !tr2.ShouldInject([]string{"search"}) {
		t.Fatal("79% after the downward 74% watermark must inject")
	}

	// Manual acknowledgment is never threshold-limited: a report below the
	// 70% threshold is still acknowledged.
	tr3 := New(100000, InjectOn)
	tr3.Acknowledge(observePct(tr3, 50))
	if cur := tr3.Snapshot(); !cur.WatermarkSet || cur.Watermark != 0.50 {
		t.Fatalf("a manual ack below the threshold must still set the watermark, got %v (set=%v)", cur.Watermark, cur.WatermarkSet)
	}
}

func TestObserveInvalidatesStaleUsage(t *testing.T) {
	tr := New(100000, InjectOn)
	snap := observePct(tr, 80)
	if !snap.UtilizationValid || snap.Utilization != 0.80 {
		t.Fatalf("setup: 80%% must be a valid observation, got %+v", snap)
	}

	stale := tr.Observe(nil)
	if stale.UsedValid {
		t.Fatal("nil usage must invalidate the token count")
	}
	if stale.UsedReason == "" {
		t.Fatal("an invalid observation must carry a plain-language reason")
	}
	if stale.UtilizationValid {
		t.Fatal("the stale 80% utilization must not survive an invalid observation")
	}
	if stale.Seq != 2 {
		t.Fatalf("sequence must advance past the invalid observation, got %d", stale.Seq)
	}
	if tr.ShouldInject([]string{"search"}) {
		t.Fatal("unavailable utilization must suppress injection")
	}
}

func TestInvalidCapacityDisablesPercent(t *testing.T) {
	cases := []struct {
		name     string
		capacity int64
	}{
		{name: "zero capacity", capacity: 0},
		{name: "negative capacity", capacity: -5},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			tr := New(tc.capacity, InjectOn)
			snap := tr.Observe(72400)
			if snap.CapacityValid {
				t.Fatal("capacity must be invalid")
			}
			if snap.CapacityReason == "" {
				t.Fatal("invalid capacity must carry a plain-language reason")
			}
			if !snap.UsedValid || snap.UsedTokens != 72400 {
				t.Fatal("token counts stay reportable without a percentage")
			}
			if snap.UtilizationValid {
				t.Fatal("no percentage may be derived without a valid capacity")
			}
			if tr.ShouldInject([]string{"search"}) {
				t.Fatal("unavailable utilization must suppress injection")
			}
			// The tracker keeps functioning; an ack without utilization is
			// a no-op and never sets the watermark.
			tr.Acknowledge(snap)
			if tr.Snapshot().WatermarkSet {
				t.Fatal("an unavailable result must never advance the watermark")
			}
		})
	}
}

func TestOver100UtilizationNotClamped(t *testing.T) {
	tr := New(100000, InjectOn)
	snap := observePct(tr, 105)
	if snap.Utilization != 1.05 {
		t.Fatalf("105%% must report exactly 1.05, got %v", snap.Utilization)
	}
	if !tr.ShouldInject([]string{"search"}) {
		t.Fatal("over-100% utilization must cross the threshold")
	}
	tr.Acknowledge(snap)
	if cur := tr.Snapshot(); !cur.WatermarkSet || cur.Watermark != 1.05 {
		t.Fatalf("the watermark must store 1.05 exactly, got %v (set=%v)", cur.Watermark, cur.WatermarkSet)
	}

	// No rounding anywhere in the decision path: a non-terminating ratio
	// keeps full float precision.
	third := New(3, InjectOn).Observe(1)
	if third.Utilization != 1.0/3.0 {
		t.Fatalf("utilization must be the unrounded ratio, got %v", third.Utilization)
	}
}

func TestExistingStatusCallSuppresses(t *testing.T) {
	tr := New(100000, InjectOn)
	observePct(tr, 75)
	if !tr.ShouldInject([]string{"search"}) {
		t.Fatal("setup: 75% with a plain tool call must inject")
	}
	if tr.ShouldInject([]string{"search", ToolName}) {
		t.Fatal("a model-requested status call must suppress the synthetic injection")
	}
	if tr.ShouldInject([]string{ToolName}) {
		t.Fatal("a lone model-requested status call must suppress the synthetic injection")
	}
}

func TestEmptyNameListSuppresses(t *testing.T) {
	tr := New(100000, InjectOn)
	observePct(tr, 99)
	if tr.ShouldInject(nil) {
		t.Fatal("a nil name list (final answer) must not inject")
	}
	if tr.ShouldInject([]string{}) {
		t.Fatal("an empty name list (final answer) must not inject")
	}
}

func TestBindingShadowAndIndependence(t *testing.T) {
	parentTracker := New(100000, InjectOn)
	childTracker := New(200000, InjectOn)

	if _, ok := FromContext(context.Background()); ok {
		t.Fatal("an unbound context must not resolve a tracker")
	}
	parent := Bind(context.Background(), parentTracker)
	if got, ok := FromContext(parent); !ok || got != parentTracker {
		t.Fatal("the parent context must resolve its own tracker")
	}

	child := Bind(parent, childTracker)
	if got, ok := FromContext(child); !ok || got != childTracker {
		t.Fatal("a child binding must shadow the parent tracker")
	}
	if got, _ := FromContext(parent); got != parentTracker {
		t.Fatal("the parent binding must be unaffected by the child binding")
	}

	// Sibling bindings stay independent even when both would carry the same
	// chat, request, and actor values: the API accepts no such identifiers,
	// only the binding decides.
	sibling := Bind(parent, New(100000, InjectOff))
	if tr, _ := FromContext(sibling); tr == parentTracker || tr == childTracker {
		t.Fatal("a sibling binding must resolve its own tracker")
	}
	childTracker.Observe(90000)
	if cur := parentTracker.Snapshot(); cur.Seq != 0 {
		t.Fatal("observing one tracker must not touch the other")
	}
}

// coherent checks that a snapshot's derived parts agree with its raw parts.
func coherent(s Snapshot, capacity int64) bool {
	if s.Seq == 0 {
		return false
	}
	if !s.CapacityValid || s.Capacity != capacity {
		return false
	}
	if s.UsedValid && s.UsedTokens <= 0 {
		return false
	}
	if s.UtilizationValid {
		return s.UsedValid && s.Utilization == float64(s.UsedTokens)/float64(capacity)
	}
	return true
}

func TestConcurrentSnapshotAndAck(t *testing.T) {
	ctx := t.Context()
	tr := New(100000, InjectOn)

	var wg sync.WaitGroup
	for range 8 {
		wg.Go(func() {
			for i := range 250 {
				if ctx.Err() != nil {
					return
				}
				snap := tr.Observe(60000 + int64(i%50))
				if !coherent(snap, 100000) {
					t.Errorf("incoherent observation: %+v", snap)
				}
				cur := tr.Snapshot()
				if !coherent(cur, 100000) {
					t.Errorf("incoherent snapshot: %+v", cur)
				}
				if snap.UtilizationValid {
					tr.Acknowledge(snap)
				}
				tr.ShouldInject([]string{"search"})
			}
		})
	}
	wg.Wait()

	final := tr.Snapshot()
	if final.Seq == 0 {
		t.Fatal("observations must have been recorded")
	}
	if !final.WatermarkSet {
		t.Fatal("at least one acknowledgment must have landed")
	}
	if !coherent(final, 100000) {
		t.Fatalf("incoherent final snapshot: %+v", final)
	}
}
