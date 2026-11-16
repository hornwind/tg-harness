package search

import (
	"slices"
	"testing"
)

// testVectorDim is the shared query vector width the orchestration tests feed
// every method.
const testVectorDim = 4

// testVector is the shared query vector the orchestration tests feed every
// method: a deterministic ladder so method-level assertions stay readable.
func testVector() []float32 {
	vector := make([]float32, testVectorDim)
	for i := range testVectorDim {
		vector[i] = float32(i)
	}
	return vector
}

// An empty group-ID list and the singleton [""] list both normalize to
// "no group supplied": no group conditions apply and the search runs on
// the configured group's graph. The adapter enforces the same rule before
// binding a searcher; this pin holds the consumer-side copy.
func TestEmptyGroupListAndSingletonEmptyMeanDefaultGraph(t *testing.T) {
	t.Parallel()
	for name, groupIDs := range map[string][]string{
		"nil":       nil,
		"empty":     {},
		"singleton": {""},
	} {
		if got := normalizeSearchGroups(groupIDs); got != nil {
			t.Errorf("%s: normalizeSearchGroups = %v, want nil", name, got)
		}
	}
	if got := normalizeSearchGroups([]string{"g1"}); !slices.Equal(got, []string{"g1"}) {
		t.Errorf("a real group list must pass through, got %v", got)
	}
}
