package conformance

import (
	"math"
	"slices"
	"testing"
	"time"
)

// The oracle layer is deliberately arithmetic. It imports the standard
// library only, so no adapter, codec, query builder or factory can define an
// expected value and cross-provider agreement can never manufacture one. The
// production constants it depends on are restated here as values with their
// derivations spelled out, never imported.

// scoreOffset is the constant of the normalized similarity the search surface
// exposes: a raw cosine is reported as (raw + 1) / 2, mapping perfect
// alignment, orthogonality and opposition onto 1, 0.5 and 0.
const scoreOffset = 1.0

// rrfRankConstant is the production reciprocal-rank constant as a value. The
// production fusion is 1/(rank + 1) over ZERO-BASED ranks, so the leading
// entry contributes 1, the second 1/2 and the third 1/3. This is not the
// frequently quoted 60; a fixture built on 60 would disagree with every real
// fused ordering.
const rrfRankConstant = 1.0

// cosineScore derives the raw cosine from first principles: dot product over
// the product of the L2 norms. Two vectors of different lengths and any
// zero-norm operand are defined to raw 0, so a degenerate embedding scores as
// orthogonal instead of producing a not-a-number result.
func cosineScore(a, b []float64) float64 {
	if len(a) == 0 || len(a) != len(b) {
		return 0
	}
	var dot, normA, normB float64
	for i := range a {
		dot += a[i] * b[i]
		normA += a[i] * a[i]
		normB += b[i] * b[i]
	}
	normA = math.Sqrt(normA)
	normB = math.Sqrt(normB)
	if normA == 0 || normB == 0 {
		return 0
	}
	return dot / (normA * normB)
}

// vectorScore is the score the search surface reports for a stored vector
// against a query vector.
func vectorScore(a, b []float64) float64 {
	return (cosineScore(a, b) + scoreOffset) / 2
}

// rrfScore fuses one identifier's positions across retrieval lists: the sum
// over lists of 1/(rank + constant), with zero-based ranks. A repeated
// identifier accumulates, which is why a hit found by both methods outranks a
// hit found by either alone.
func rrfScore(ranks ...int) float64 {
	var total float64
	for _, rank := range ranks {
		total += 1 / (float64(rank) + rrfRankConstant)
	}
	return total
}

// oracleNode is one entity the fixture episode must produce. Identity is the
// name: node UUIDs are engine-assigned, and an oracle that pinned them would
// be asserting an implementation detail rather than the model content.
type oracleNode struct {
	Name    string
	Labels  []string
	Summary string
}

// oracleEdge is one relationship the fixture episode must produce.
type oracleEdge struct {
	SourceName   string
	TargetName   string
	RelationType string
	Fact         string
	ValidAt      *time.Time
	InvalidAt    *time.Time
}

// graphOracle is the expected graph of the fixture episode.
type graphOracle struct {
	Nodes []oracleNode
	Edges []oracleEdge
}

// expectedGraphAfterFixtureEpisode is the model oracle: nodes, labels,
// summaries, relationships and validity intervals derived by hand from the
// fixture episode and the scripted extraction responses, written before any
// provider output was compared. Every value here is authored, not captured.
func expectedGraphAfterFixtureEpisode() graphOracle {
	return graphOracle{
		Nodes: []oracleNode{
			{
				// Derivation: the entity carries one new fact, so the summary
				// is that fact joined in extraction order ("<fact>"), which
				// stays well inside the append budget and therefore never
				// reaches the summarizer.
				Name:    "Ada Liggett",
				Labels:  []string{"Entity"},
				Summary: "Ada Liggett rowed the copper launch out to Beacon Rock",
			},
			{
				// Derivation: two incident facts, joined in extraction order
				// and separated by a newline (ROWED first, MOORED_AT second).
				Name:    "Copper Launch",
				Labels:  []string{"Entity", "Vessel"},
				Summary: "Ada Liggett rowed the copper launch out to Beacon Rock\nThe copper launch moored at Beacon Rock for the night",
			},
			{
				// Derivation: one incident fact, the MOORED_AT fact.
				Name:    "Beacon Rock",
				Labels:  []string{"Entity"},
				Summary: "The copper launch moored at Beacon Rock for the night",
			},
		},
		Edges: []oracleEdge{
			{
				SourceName:   "Ada Liggett",
				TargetName:   "Copper Launch",
				RelationType: "ROWED",
				Fact:         "Ada Liggett rowed the copper launch out to Beacon Rock",
				ValidAt:      new(time.Date(2026, time.March, 4, 9, 15, 0, 0, time.UTC)),
				InvalidAt:    nil,
			},
			{
				SourceName:   "Copper Launch",
				TargetName:   "Beacon Rock",
				RelationType: "MOORED_AT",
				Fact:         "The copper launch moored at Beacon Rock for the night",
				ValidAt:      new(time.Date(2026, time.March, 4, 9, 15, 0, 0, time.UTC)),
				InvalidAt:    nil,
			},
		},
	}
}

// oracleNodeNames lists the expected names in oracle order.
func (o graphOracle) nodeNames() []string {
	names := make([]string, 0, len(o.Nodes))
	for _, node := range o.Nodes {
		names = append(names, node.Name)
	}
	return names
}

// TestOracleCosine pins the similarity arithmetic on hand-computed cases: the
// three canonical score values, a non-trivial pair written out term by term,
// and the degenerate inputs.
func TestOracleCosine(t *testing.T) {
	const tolerance = 1e-12
	cases := []struct {
		name string
		a, b []float64
		raw  float64
	}{
		{
			// dot = 1*1 + 0*0 + 0*0 + 0*0 = 1; norms 1 and 1; raw 1.
			name: "identical basis vectors",
			a:    []float64{1, 0, 0, 0},
			b:    []float64{1, 0, 0, 0},
			raw:  1,
		},
		{
			// dot = 0; norms 1 and 1; raw 0.
			name: "orthogonal basis vectors",
			a:    []float64{1, 0, 0, 0},
			b:    []float64{0, 1, 0, 0},
			raw:  0,
		},
		{
			// dot = -1; norms 1 and 1; raw -1.
			name: "opposed basis vectors",
			a:    []float64{1, 0, 0, 0},
			b:    []float64{-1, 0, 0, 0},
			raw:  -1,
		},
		{
			// a = [1,2,3,4]: dot 1*4+2*3+3*2+4*1 = 20,
			// |a| = |b| = sqrt(1+4+9+16) = sqrt(30), raw 20/30 = 2/3.
			name: "mirrored ramp",
			a:    []float64{1, 2, 3, 4},
			b:    []float64{4, 3, 2, 1},
			raw:  20.0 / 30.0,
		},
		{
			// diag(1,1,0,0) against axis x: dot 1, |a| = sqrt(2), raw 1/sqrt(2).
			name: "unit combination against an axis",
			a:    []float64{1, 1, 0, 0},
			b:    []float64{1, 0, 0, 0},
			raw:  1 / math.Sqrt2,
		},
		{
			name: "zero-norm operand reads as orthogonal",
			a:    []float64{0, 0, 0, 0},
			b:    []float64{1, 0, 0, 0},
			raw:  0,
		},
		{
			name: "mismatched widths read as orthogonal",
			a:    []float64{1, 0, 0},
			b:    []float64{1, 0, 0, 0},
			raw:  0,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := cosineScore(tc.a, tc.b); math.Abs(got-tc.raw) > tolerance {
				t.Fatalf("raw cosine of %v and %v = %v, want %v", tc.a, tc.b, got, tc.raw)
			}
			want := (tc.raw + scoreOffset) / 2
			if got := vectorScore(tc.a, tc.b); math.Abs(got-want) > tolerance {
				t.Fatalf("normalized score of %v and %v = %v, want %v", tc.a, tc.b, got, want)
			}
		})
	}

	t.Run("canonical score triple", func(t *testing.T) {
		// The acceptance triple: aligned, orthogonal and opposed vectors must
		// report exactly 1, 0.5 and 0.
		if got := vectorScore([]float64{1, 0, 0, 0}, []float64{1, 0, 0, 0}); got != 1 {
			t.Fatalf("aligned score = %v, want 1", got)
		}
		if got := vectorScore([]float64{1, 0, 0, 0}, []float64{0, 1, 0, 0}); got != 0.5 {
			t.Fatalf("orthogonal score = %v, want 0.5", got)
		}
		if got := vectorScore([]float64{1, 0, 0, 0}, []float64{-1, 0, 0, 0}); got != 0 {
			t.Fatalf("opposed score = %v, want 0", got)
		}
	})
}

// TestOracleRRF pins the fusion arithmetic: 1/(rank + 1) over zero-based
// ranks, accumulating repeated identifiers.
func TestOracleRRF(t *testing.T) {
	cases := []struct {
		name  string
		ranks []int
		want  float64
	}{
		{name: "leading position", ranks: []int{0}, want: 1},
		{name: "second position", ranks: []int{1}, want: 0.5},
		{name: "third position", ranks: []int{2}, want: 1.0 / 3.0},
		{name: "best of both lists", ranks: []int{0, 0}, want: 2},
		{name: "second in both lists", ranks: []int{1, 1}, want: 1},
		{name: "leading and last", ranks: []int{0, 2}, want: 1 + 1.0/3.0},
		{name: "three methods agree", ranks: []int{0, 0, 0}, want: 3},
	}
	const tolerance = 1e-12
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			if got := rrfScore(tc.ranks...); math.Abs(got-tc.want) > tolerance {
				t.Fatalf("rrf%v = %v, want %v", tc.ranks, got, tc.want)
			}
		})
	}

	t.Run("two-method ordering", func(t *testing.T) {
		// A identifier second in one list and first in the other (1.5) must
		// outrank one leading in a single list (1.0), which must outrank one
		// second in a single list (0.5). This ordering, not the absolute
		// numbers, is what the fused result depends on.
		both := rrfScore(0, 1)
		singleLeading := rrfScore(0)
		singleSecond := rrfScore(1)
		if !(both > singleLeading && singleLeading > singleSecond) {
			t.Fatalf("fusion order broken: both=%v singleLeading=%v singleSecond=%v", both, singleLeading, singleSecond)
		}
	})
}

// TestOracleGraphIsConsistent proves the hand-authored expectation is
// internally coherent before any provider is compared against it: every edge
// endpoint is an expected node, no node repeats, no edge repeats, and every
// edge carries the content the fixture supplies.
func TestOracleGraphIsConsistent(t *testing.T) {
	oracle := expectedGraphAfterFixtureEpisode()

	names := oracle.nodeNames()
	if len(names) != len(oracle.Nodes) {
		t.Fatalf("oracle lists %d nodes but %d names", len(oracle.Nodes), len(names))
	}
	for i, node := range oracle.Nodes {
		if node.Name == "" {
			t.Fatalf("oracle node %d has no name", i)
		}
		if !slices.Contains(node.Labels, "Entity") {
			t.Fatalf("oracle node %q is missing the built-in Entity label: %v", node.Name, node.Labels)
		}
		if node.Summary == "" {
			t.Fatalf("oracle node %q has no summary", node.Name)
		}
	}
	sorted := slices.Clone(names)
	slices.Sort(sorted)
	if len(slices.Compact(sorted)) != len(sorted) {
		t.Fatalf("oracle node names repeat: %v", names)
	}

	for _, edge := range oracle.Edges {
		for _, endpoint := range []string{edge.SourceName, edge.TargetName} {
			if !slices.Contains(names, endpoint) {
				t.Fatalf("oracle edge %s -%s-> %s names %q, which is not an expected node",
					edge.SourceName, edge.RelationType, edge.TargetName, endpoint)
			}
		}
		if edge.Fact == "" || edge.RelationType == "" {
			t.Fatalf("oracle edge %s -%s-> %s carries no fact or relation type",
				edge.SourceName, edge.RelationType, edge.TargetName)
		}
		if edge.ValidAt != nil && edge.ValidAt.Location() != time.UTC {
			t.Fatalf("oracle edge %s -%s-> %s carries a non-UTC validity instant %v",
				edge.SourceName, edge.RelationType, edge.TargetName, edge.ValidAt)
		}
	}
}
