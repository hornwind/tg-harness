package agent

import (
	"math"
	"sync"

	"github.com/hornwind/tg-harness/pkg/contextstatus"
)

// TokenUsage holds provider-reported token counts for one model response.
// Each field is zero when the provider did not report that counter.
type TokenUsage struct {
	PromptTokens     int64
	CompletionTokens int64
	TotalTokens      int64
}

// ExecutionUsage is an execution's working-usage state. Compacted is the
// saturating sum of the final observations of closed segments; Current is the
// last usable observation in the open segment.
type ExecutionUsage struct {
	Compacted TokenUsage
	Current   TokenUsage
}

// UsageCollector records provider usage for one agent execution and exposes a
// concurrency-safe snapshot. Create a fresh zero-value collector for each
// execution, attach it with WithUsageCollector, and keep it for that
// execution's lifetime. Do not reuse, copy or reset a live collector, and do
// not share one across executions. Observe and segment closure are serialized
// by the single execution owner; Snapshot may be called concurrently.
type UsageCollector struct {
	mu    sync.Mutex
	usage ExecutionUsage
}

// Snapshot returns a detached copy of the current segment state. It is safe to
// call concurrently with Observe and segment closure, including while
// cancellation unwinds.
func (c *UsageCollector) Snapshot() ExecutionUsage {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.usage
}

// Observe ingests one provider generation-info map. It reads only
// PromptTokens, CompletionTokens and TotalTokens with contextstatus.ParseTokens.
// When at least one counter is valid, a fresh triple with zero for unavailable
// fields replaces Current. When no counter is valid (nil or empty map, all
// zero, or all invalid), Current is unchanged. The map is not retained.
func (c *UsageCollector) Observe(info map[string]any) {
	var observed TokenUsage
	var available bool

	if n, ok := contextstatus.ParseTokens(info["PromptTokens"]); ok {
		observed.PromptTokens = n
		available = true
	}
	if n, ok := contextstatus.ParseTokens(info["CompletionTokens"]); ok {
		observed.CompletionTokens = n
		available = true
	}
	if n, ok := contextstatus.ParseTokens(info["TotalTokens"]); ok {
		observed.TotalTokens = n
		available = true
	}

	if !available {
		return
	}
	c.mu.Lock()
	c.usage.Current = observed
	c.mu.Unlock()
}

// closeSegment adds the open segment's last observation to Compacted with
// saturating component-wise addition and clears Current. The execution owner
// calls it only after a committed working-history replacement.
func (c *UsageCollector) closeSegment() {
	c.mu.Lock()
	defer c.mu.Unlock()

	c.usage.Compacted.PromptTokens = addSaturating(c.usage.Compacted.PromptTokens, c.usage.Current.PromptTokens)
	c.usage.Compacted.CompletionTokens = addSaturating(c.usage.Compacted.CompletionTokens, c.usage.Current.CompletionTokens)
	c.usage.Compacted.TotalTokens = addSaturating(c.usage.Compacted.TotalTokens, c.usage.Current.TotalTokens)
	c.usage.Current = TokenUsage{}
}

func addSaturating(a, b int64) int64 {
	if b > 0 && a > math.MaxInt64-b {
		return math.MaxInt64
	}
	return a + b
}
