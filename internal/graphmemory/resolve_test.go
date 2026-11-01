package graphmemory

import (
	"slices"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// Regression: the label-promotion predicate once compared in the wrong
// direction - it demanded the extracted specific set be both longer than
// and a subset of the canonical one, which no set satisfies, so promotion
// never fired. Upstream promotes when the canonical specific set is the
// strict subset of the extracted one.
func TestPromoteResolvedNodeLabels(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		extracted []string
		resolved  []string
		want      []string
	}{
		{
			name:      "canonical_specific_subset_of_extracted_promotes",
			extracted: []string{"Entity", "Person"},
			resolved:  []string{"Entity"},
			want:      []string{"Entity", "Person"},
		},
		{
			name:      "promotion_merges_both_specific_sets_in_order",
			extracted: []string{"Entity", "Person", "Organization"},
			resolved:  []string{"Entity", "Organization"},
			want:      []string{"Entity", "Organization", "Person"},
		},
		{
			name:      "equal_specific_sets_stay",
			extracted: []string{"Entity", "Person"},
			resolved:  []string{"Entity", "Person"},
			want:      []string{"Entity", "Person"},
		},
		{
			name:      "extracted_strict_subset_of_canonical_stays",
			extracted: []string{"Entity"},
			resolved:  []string{"Entity", "Person"},
			want:      []string{"Entity", "Person"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			t.Parallel()
			got := promoteResolvedNode(
				models.EntityNode{Labels: tt.extracted},
				models.EntityNode{Labels: tt.resolved},
			)
			if !slices.Equal(got.Labels, tt.want) {
				t.Fatalf("promoted labels = %v, want %v", got.Labels, tt.want)
			}
		})
	}
}
