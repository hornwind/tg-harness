// Package contextstatus owns the execution-scoped state behind the
// context_status tool: strict token parsing, the latest usage observation,
// the automatic-injection watermark, and the per-execution context binding.
package contextstatus

import (
	"context"
	"fmt"
	"math"
	"slices"
	"strconv"
	"sync"
)

// ToolName is the registered name of the context status tool. The adapter and
// every injection seam reference this single constant.
const ToolName = "context_status"

const (
	// initialThreshold is the utilization the first automatic call must
	// strictly exceed.
	initialThreshold = 0.70
	// growthStep is the minimum rise over the watermark required by later
	// automatic calls.
	growthStep = 0.05
	// compareEpsilon absorbs binary floating-point noise when comparing a
	// rise against growthStep; the initial threshold stays epsilon-free
	// because the division and the literal produce the same double.
	compareEpsilon = 1e-9
)

// ParseTokens validates one provider token representation. It accepts
// integer kinds, finite integral floats, and whole decimal strings. Zero,
// negatives, fractional values, non-finite floats, magnitudes past int64,
// nil, and any other kind are unavailable. Truncation is never performed:
// a fractional value that a lenient extractor would round down (72400.7,
// "12.5") is rejected here instead.
func ParseTokens(v any) (int64, bool) {
	switch n := v.(type) {
	case int:
		return positive(int64(n))
	case int8:
		return positive(int64(n))
	case int16:
		return positive(int64(n))
	case int32:
		return positive(int64(n))
	case int64:
		return positive(n)
	case uint:
		if uint64(n) > math.MaxInt64 {
			return 0, false
		}
		return positive(int64(n))
	case uint8:
		return positive(int64(n))
	case uint16:
		return positive(int64(n))
	case uint32:
		return positive(int64(n))
	case uint64:
		if n > math.MaxInt64 {
			return 0, false
		}
		return positive(int64(n))
	case float32:
		// A float32 converts to float64 exactly, so the integrality and
		// magnitude checks on the wider type are still exact.
		return parseFloat(float64(n))
	case float64:
		return parseFloat(n)
	case string:
		parsed, err := strconv.ParseInt(n, 10, 64)
		if err != nil {
			return 0, false
		}
		return positive(parsed)
	default:
		return 0, false
	}
}

func positive(n int64) (int64, bool) {
	if n <= 0 {
		return 0, false
	}
	return n, true
}

func parseFloat(f float64) (int64, bool) {
	// The magnitude guard must run before the conversion: converting a
	// float outside the int64 range gives an implementation-dependent value.
	if math.IsNaN(f) || math.IsInf(f, 0) || f >= float64(math.MaxInt64) || f <= float64(math.MinInt64) {
		return 0, false
	}
	if math.Trunc(f) != f {
		return 0, false
	}
	return positive(int64(f))
}

// Snapshot is an immutable view of the latest observation plus the watermark.
type Snapshot struct {
	Seq        uint64 // response sequence within the execution, starts at 1
	UsedTokens int64  // valid only when UsedValid
	UsedValid  bool
	UsedReason string // plain-language unavailability reason when !UsedValid

	Capacity       int64 // valid only when CapacityValid
	CapacityValid  bool
	CapacityReason string

	Utilization      float64 // unrounded used/capacity; valid only when UtilizationValid
	UtilizationValid bool

	Watermark    float64 // exact unrounded utilization of the last acknowledged result
	WatermarkSet bool
}

// InjectMode is the explicit automatic-injection permission for one
// execution. An enum, not a bool.
type InjectMode int

const (
	InjectOff InjectMode = iota
	InjectOn
)

// Tracker owns the latest observation and the automatic watermark for exactly
// one logical model conversation execution. A fresh tracker belongs to one
// execution even if another execution shares its chat, request, or actor
// identifiers; nothing in this API reads such identifiers.
type Tracker struct {
	mu             sync.Mutex
	seq            uint64
	used           int64
	usedValid      bool
	usedReason     string
	capacity       int64
	capacityValid  bool
	capacityReason string
	inject         InjectMode
	watermark      float64
	watermarkSet   bool
}

// New creates a tracker for one execution. A capacity that is zero or
// negative records an unavailability reason: percentage checking disables
// while the status tool itself stays available. inject is the explicit
// automatic-injection permission for this execution.
func New(capacity int64, inject InjectMode) *Tracker {
	t := &Tracker{capacity: capacity, inject: inject}
	switch {
	case capacity == 0:
		t.capacityReason = "context capacity is zero, so no percentage can be computed"
	case capacity < 0:
		t.capacityReason = fmt.Sprintf("context capacity %d is negative, so no percentage can be computed", capacity)
	default:
		t.capacityValid = true
	}
	return t
}

// Observe replaces the latest observation from the newest first-choice
// response. Invalid or missing usage records an unavailable observation; a
// previous response is never served as current. The watermark is untouched.
func (t *Tracker) Observe(usage any) Snapshot {
	t.mu.Lock()
	defer t.mu.Unlock()
	t.seq++
	if n, ok := ParseTokens(usage); ok {
		t.used, t.usedValid, t.usedReason = n, true, ""
	} else {
		t.used, t.usedValid, t.usedReason = 0, false, reasonUnusable(usage)
	}
	return t.snapshotLocked()
}

// Snapshot returns the current immutable observation under the lock.
func (t *Tracker) Snapshot() Snapshot {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.snapshotLocked()
}

// ShouldInject applies the automatic decision for the response currently
// being processed. existingNames are the function names of the model's
// requested calls in this response. It returns false when automatic
// injection is disabled, the name list is empty (final answers stay final),
// an existing call is named exactly ToolName, utilization is unavailable,
// or the threshold/watermark rule does not pass.
func (t *Tracker) ShouldInject(existingNames []string) bool {
	t.mu.Lock()
	defer t.mu.Unlock()

	switch {
	case t.inject == InjectOff:
		return false
	case len(existingNames) == 0:
		return false
	case slices.Contains(existingNames, ToolName):
		// A model-requested status call suppresses the synthetic addition.
		return false
	}

	snap := t.snapshotLocked()
	if !snap.UtilizationValid {
		return false
	}
	if !snap.WatermarkSet {
		return snap.Utilization > initialThreshold
	}
	return snap.Utilization > initialThreshold &&
		snap.Utilization-snap.Watermark >= growthStep-compareEpsilon
}

// Acknowledge records the exact utilization of a successfully reported
// snapshot as the new watermark, including downward movement. It is the
// adapter's last action before returning a usable-percentage result; error
// returns and unavailable results never call it. A snapshot without valid
// utilization is ignored.
func (t *Tracker) Acknowledge(s Snapshot) {
	t.mu.Lock()
	defer t.mu.Unlock()
	if !s.UtilizationValid {
		return
	}
	t.watermark = s.Utilization
	t.watermarkSet = true
}

func (t *Tracker) snapshotLocked() Snapshot {
	var snap Snapshot
	snap.Seq = t.seq
	snap.UsedTokens = t.used
	snap.UsedValid = t.usedValid
	snap.UsedReason = t.usedReason
	snap.Capacity = t.capacity
	snap.CapacityValid = t.capacityValid
	snap.CapacityReason = t.capacityReason
	if t.usedValid && t.capacityValid {
		snap.Utilization = float64(t.used) / float64(t.capacity)
		snap.UtilizationValid = true
	}
	snap.Watermark = t.watermark
	snap.WatermarkSet = t.watermarkSet
	return snap
}

func reasonUnusable(usage any) string {
	if usage == nil {
		return "the response reported no token usage"
	}
	return fmt.Sprintf("token usage value %v is not a usable whole token count", usage)
}

type trackerKey struct{}

// Bind returns a child context carrying t under a private key. A child
// binding shadows any inherited tracker.
func Bind(ctx context.Context, t *Tracker) context.Context {
	return context.WithValue(ctx, trackerKey{}, t)
}

// FromContext returns the execution-bound tracker, if any.
func FromContext(ctx context.Context) (*Tracker, bool) {
	t, ok := ctx.Value(trackerKey{}).(*Tracker)
	if !ok || t == nil {
		return nil, false
	}
	return t, true
}
