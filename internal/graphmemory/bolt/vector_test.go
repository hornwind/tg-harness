package bolt

import (
	"context"
	"errors"
	"fmt"
	"math"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// Independent-oracle fixtures for the vector candidate operations. Every
// expected score below is derived from the contract formula
// (1 + raw cosine) / 2 with the arithmetic written out next to it; none is
// captured from the adapter's own output.
//
// The fixtures run at a four-component width so the hand arithmetic stays
// readable. The configured width comes from the root, so a fixture root is
// built with exactly that dimension.

// vectorFixtureDimension is the embedding width the oracle fixtures use.
const vectorFixtureDimension = 4

// vectorFixturePartition is the group partition every vector fixture binds.
func vectorFixturePartition() SearchPartition {
	return SearchPartition{GroupID: "g1"}
}

// vectorFixtureDate is the fixed instant the date-filter fixtures compare
// against.
func vectorFixtureDate() time.Time {
	return time.Date(2026, 1, 2, 3, 4, 5, 0, time.UTC)
}

// vectorDate returns a pointer to a fresh copy of the fixture instant, so each
// filter fragment owns its own value.
func vectorDate() *time.Time { return new(vectorFixtureDate()) }

// vectorRow is one scripted statement row: the candidate identity and the
// stored embedding the projection returned.
func vectorRow(uuid string, embedding ...float64) map[string]any {
	return map[string]any{"uuid": uuid, "embedding": embedding}
}

// vectorQuery is the fixture query embedding: the first axis, so an identical
// stored vector scores 1, an orthogonal one 0.5 and an opposed one 0.
func vectorQuery() []float32 {
	return []float32{1, 0, 0, 0}
}

// vectorNodeFilterSet sets the scope's only filter field.
func vectorNodeFilterSet() *search.NodeSearchFilter {
	return &search.NodeSearchFilter{NodeLabels: []string{"Entity", "PilotTag"}}
}

// vectorEdgeFilterFull sets every edge filter family: type and UUID
// membership, both endpoint UUID memberships, endpoint label alternation and
// all four date fields, including an OR-of-AND group carrying both null
// operators.
func vectorEdgeFilterFull() *search.EdgeSearchFilter {
	return &search.EdgeSearchFilter{
		EdgeTypes:           []string{"RELATES_TO"},
		EdgeUUIDs:           []string{"fact-a-1"},
		EdgeSourceNodeUUIDs: []string{"ent-a-1"},
		EdgeTargetNodeUUIDs: []string{"ent-a-2"},
		NodeLabels:          []string{"Entity", "PilotTag"},
		ValidAt: [][]search.DateFilter{
			{{Date: vectorDate(), Op: search.DateGte}, {Op: search.DateIsNull}},
			{{Date: vectorDate(), Op: search.DateLte}},
		},
		InvalidAt: [][]search.DateFilter{{{Date: vectorDate(), Op: search.DateEq}}},
		CreatedAt: [][]search.DateFilter{{{Op: search.DateIsNotNull}}},
		ExpiredAt: [][]search.DateFilter{{{Date: vectorDate(), Op: search.DateNeq}}},
	}
}

// vectorProvider names one provider's constructors under test.
type vectorProvider struct {
	name       string
	candidates func(t *testing.T, root *Root, partition SearchPartition) VectorCandidates
	pipeline   func(t *testing.T, root *Root, partition SearchPartition, reader search.EntityReader) pipelineSimilarity
}

// vectorProviders lists both providers with their own constructors, so every
// fixture below runs each provider's real statement builders and engine.
func vectorProviders() []vectorProvider {
	return []vectorProvider{
		{
			name: "memgraph",
			candidates: func(t *testing.T, root *Root, partition SearchPartition) VectorCandidates {
				t.Helper()
				candidates, err := NewMemgraphVectorCandidates(root, partition)
				if err != nil {
					t.Fatalf("NewMemgraphVectorCandidates: %v", err)
				}
				return candidates
			},
			pipeline: func(t *testing.T, root *Root, partition SearchPartition, reader search.EntityReader) pipelineSimilarity {
				t.Helper()
				queries, err := NewMemgraphPipelineQueries(root, partition, reader)
				if err != nil {
					t.Fatalf("NewMemgraphPipelineQueries: %v", err)
				}
				return queries
			},
		},
		{
			name: "neo4j",
			candidates: func(t *testing.T, root *Root, partition SearchPartition) VectorCandidates {
				t.Helper()
				candidates, err := NewNeo4jVectorCandidates(root, partition)
				if err != nil {
					t.Fatalf("NewNeo4jVectorCandidates: %v", err)
				}
				return candidates
			},
			pipeline: func(t *testing.T, root *Root, partition SearchPartition, reader search.EntityReader) pipelineSimilarity {
				t.Helper()
				queries, err := NewNeo4jPipelineQueries(root, partition, reader)
				if err != nil {
					t.Fatalf("NewNeo4jPipelineQueries: %v", err)
				}
				return queries
			},
		},
	}
}

// vectorScope names one similarity scope and dispatches its candidate call
// through the shared seam.
type vectorScope struct {
	name string
	call func(ctx context.Context, candidates VectorCandidates, query search.Query, limit int, minScore float64, nodeFilter *search.NodeSearchFilter, edgeFilter *search.EdgeSearchFilter) ([]search.Candidate, error)
}

// vectorScopes lists the three similarity scopes. The community scope takes no
// filter by contract, so its call ignores both filter arguments.
func vectorScopes() []vectorScope {
	return []vectorScope{
		{
			name: "entity",
			call: func(ctx context.Context, candidates VectorCandidates, query search.Query, limit int, minScore float64, nodeFilter *search.NodeSearchFilter, _ *search.EdgeSearchFilter) ([]search.Candidate, error) {
				return candidates.NodeCandidates(ctx, query, limit, minScore, nodeFilter)
			},
		},
		{
			name: "fact",
			call: func(ctx context.Context, candidates VectorCandidates, query search.Query, limit int, minScore float64, _ *search.NodeSearchFilter, edgeFilter *search.EdgeSearchFilter) ([]search.Candidate, error) {
				return candidates.EdgeCandidates(ctx, query, limit, minScore, edgeFilter)
			},
		},
		{
			name: "community",
			call: func(ctx context.Context, candidates VectorCandidates, query search.Query, limit int, minScore float64, _ *search.NodeSearchFilter, _ *search.EdgeSearchFilter) ([]search.Candidate, error) {
				return candidates.CommunityCandidates(ctx, query, limit, minScore)
			},
		},
	}
}

// scoresByUUID maps a candidate set onto its scores, failing the test on a
// duplicate identity.
func scoresByUUID(t *testing.T, candidates []search.Candidate) map[string]float64 {
	t.Helper()
	scores := make(map[string]float64, len(candidates))
	for _, candidate := range candidates {
		if _, present := scores[candidate.UUID]; present {
			t.Fatalf("candidate %q appears twice in one result set", candidate.UUID)
		}
		scores[candidate.UUID] = candidate.Score
	}
	return scores
}

// uuidsOf lists a candidate set's identities in order.
func uuidsOf(candidates []search.Candidate) []string {
	uuids := make([]string, len(candidates))
	for i, candidate := range candidates {
		uuids[i] = candidate.UUID
	}
	return uuids
}

// assertScore compares a score exactly against a hand-derived value.
func assertScore(t *testing.T, uuid string, got, want float64) {
	t.Helper()
	if got != want {
		t.Fatalf("candidate %q scored %v, want exactly %v", uuid, got, want)
	}
}

// assertScoreWithin compares a score against a hand-derived value within a
// tolerance that only absorbs floating-point association, never the formula.
func assertScoreWithin(t *testing.T, uuid string, got, want float64) {
	t.Helper()
	if math.Abs(got-want) > 1e-12 {
		t.Fatalf("candidate %q scored %v, want %v within 1e-12", uuid, got, want)
	}
}

// TestVectorOracleKnownTriples pins the score conversion on every scope of
// both providers: identical 1, orthogonal 0.5, opposed 0, plus an irregular
// pair whose expectation is the written-out arithmetic.
func TestVectorOracleKnownTriples(t *testing.T) {
	t.Parallel()
	for _, provider := range vectorProviders() {
		t.Run(provider.name, func(t *testing.T) {
			t.Parallel()
			for _, scope := range vectorScopes() {
				t.Run(scope.name, func(t *testing.T) {
					t.Parallel()
					root, transport := newVectorTransportRoot(t)
					candidates := provider.candidates(t, root, vectorFixturePartition())
					transport.scriptRows(
						vectorRow("identical", 1, 0, 0, 0),
						vectorRow("orthogonal", 0, 1, 0, 0),
						vectorRow("opposed", -1, 0, 0, 0),
					)
					// Query [1,0,0,0]:
					//   [1,0,0,0]: dot 1, both norms 1, raw 1, score (1+1)/2 = 1
					//   [0,1,0,0]: dot 0, both norms 1, raw 0, score (1+0)/2 = 0.5
					//   [-1,0,0,0]: dot -1, both norms 1, raw -1, score (1-1)/2 = 0
					got, err := scope.call(t.Context(), candidates, search.Query{Embedding: vectorQuery()}, 10, -1, nil, nil)
					if err != nil {
						t.Fatalf("%s candidates: %v", scope.name, err)
					}
					scores := scoresByUUID(t, got)
					assertScore(t, "identical", scores["identical"], 1)
					assertScore(t, "orthogonal", scores["orthogonal"], 0.5)
					assertScore(t, "opposed", scores["opposed"], 0)

					// Irregular pair [1,2,3,4] against [4,3,2,1]:
					//   dot = 1*4 + 2*3 + 3*2 + 4*1 = 4 + 6 + 6 + 4 = 20
					//   |[1,2,3,4]|^2 = 1 + 4 + 9 + 16 = 30
					//   |[4,3,2,1]|^2 = 16 + 9 + 4 + 1 = 30
					//   raw cosine = 20 / (sqrt(30) * sqrt(30))
					//   score = (1 + raw cosine) / 2
					transport.scriptRows(vectorRow("irregular", 4, 3, 2, 1))
					got, err = scope.call(t.Context(), candidates, search.Query{Embedding: []float32{1, 2, 3, 4}}, 10, -1, nil, nil)
					if err != nil {
						t.Fatalf("%s candidates: %v", scope.name, err)
					}
					rawCosine := 20 / (math.Sqrt(30) * math.Sqrt(30))
					if len(got) != 1 {
						t.Fatalf("the irregular fixture returned %d candidates, want 1", len(got))
					}
					assertScoreWithin(t, "irregular", got[0].Score, (1+rawCosine)/2)
				})
			}
		})
	}
}

// TestVectorStrictThresholdAtEquality pins the strict comparison: a candidate
// whose score equals the minimum exactly is excluded, and one epsilon below
// the score keeps it.
func TestVectorStrictThresholdAtEquality(t *testing.T) {
	t.Parallel()
	for _, provider := range vectorProviders() {
		t.Run(provider.name, func(t *testing.T) {
			t.Parallel()
			for _, scope := range vectorScopes() {
				t.Run(scope.name, func(t *testing.T) {
					t.Parallel()
					root, transport := newVectorTransportRoot(t)
					candidates := provider.candidates(t, root, vectorFixturePartition())
					transport.scriptRows(vectorRow("orthogonal", 0, 1, 0, 0))
					// The orthogonal score is (1 + 0) / 2 = 0.5 exactly in
					// float64, so the threshold below is compared at equality
					// rather than near it.
					atEquality, err := scope.call(t.Context(), candidates, search.Query{Embedding: vectorQuery()}, 10, 0.5, nil, nil)
					if err != nil {
						t.Fatalf("%s candidates at equality: %v", scope.name, err)
					}
					if len(atEquality) != 0 {
						t.Fatalf("a candidate scoring exactly the minimum was kept: %v", atEquality)
					}
					below, err := scope.call(t.Context(), candidates, search.Query{Embedding: vectorQuery()}, 10, 0.5-1e-9, nil, nil)
					if err != nil {
						t.Fatalf("%s candidates below the boundary: %v", scope.name, err)
					}
					if len(below) != 1 {
						t.Fatalf("a candidate scoring above the minimum was dropped: %v", below)
					}
					assertScore(t, "orthogonal", below[0].Score, 0.5)
				})
			}
		})
	}
}

// TestVectorZeroNormDeterministic pins the zero-norm rule: a stored zero vector
// scores as orthogonal (raw cosine 0, score 0.5) instead of producing NaN, so
// the ranking stays well defined and the threshold still applies.
func TestVectorZeroNormDeterministic(t *testing.T) {
	t.Parallel()
	for _, provider := range vectorProviders() {
		t.Run(provider.name, func(t *testing.T) {
			t.Parallel()
			for _, scope := range vectorScopes() {
				t.Run(scope.name, func(t *testing.T) {
					t.Parallel()
					root, transport := newVectorTransportRoot(t)
					candidates := provider.candidates(t, root, vectorFixturePartition())
					transport.scriptRows(
						vectorRow("zero-norm", 0, 0, 0, 0),
						vectorRow("orthogonal", 0, 1, 0, 0),
						vectorRow("identical", 1, 0, 0, 0),
					)
					got, err := scope.call(t.Context(), candidates, search.Query{Embedding: vectorQuery()}, 10, 0, nil, nil)
					if err != nil {
						t.Fatalf("%s candidates: %v", scope.name, err)
					}
					scores := scoresByUUID(t, got)
					// A zero stored vector has raw cosine 0 by rule, so the
					// score is (1 + 0) / 2 = 0.5.
					assertScore(t, "zero-norm", scores["zero-norm"], 0.5)
					for uuid, score := range scores {
						if math.IsNaN(score) {
							t.Fatalf("candidate %q scored NaN", uuid)
						}
					}
					// The zero vector ties the orthogonal one; both rank below
					// the identical vector and the order is stable.
					if got[0].UUID != "identical" {
						t.Fatalf("the identical vector did not rank first: %v", uuidsOf(got))
					}
					if want := []string{"identical", "zero-norm", "orthogonal"}; fmt.Sprint(uuidsOf(got)) != fmt.Sprint(want) {
						t.Fatalf("the zero-norm ranking is %v, want %v", uuidsOf(got), want)
					}

					excluded, err := scope.call(t.Context(), candidates, search.Query{Embedding: vectorQuery()}, 10, 0.5, nil, nil)
					if err != nil {
						t.Fatalf("%s candidates at equality: %v", scope.name, err)
					}
					if want := []string{"identical"}; fmt.Sprint(uuidsOf(excluded)) != fmt.Sprint(want) {
						t.Fatalf("the zero-norm candidate was not excluded at the equality boundary: %v", uuidsOf(excluded))
					}
				})
			}
		})
	}
}

// TestVectorOrderDescendingAndTieStability pins the order: distinct
// hand-computed scores descend, and a tie class keeps the stream order the
// statement returned.
func TestVectorOrderDescendingAndTieStability(t *testing.T) {
	t.Parallel()
	for _, provider := range vectorProviders() {
		t.Run(provider.name, func(t *testing.T) {
			t.Parallel()
			for _, scope := range vectorScopes() {
				t.Run(scope.name, func(t *testing.T) {
					t.Parallel()
					root, transport := newVectorTransportRoot(t)
					candidates := provider.candidates(t, root, vectorFixturePartition())
					// Query [1,0,0,0] and stored vectors:
					//   [1,0,0,0]:  raw 1,             score 1
					//   [1,1,0,0]:  raw 1/sqrt(2),     score (1 + 1/sqrt(2)) / 2
					//   [0,1,0,0]:  raw 0,             score 0.5
					//   [0,1,0,0]:  raw 0,             score 0.5
					//   [-1,1,0,0]: raw -1/sqrt(2),    score (1 - 1/sqrt(2)) / 2
					transport.scriptRows(
						vectorRow("high", 1, 0, 0, 0),
						vectorRow("tie-first", 0, 1, 0, 0),
						vectorRow("mid", 1, 1, 0, 0),
						vectorRow("tie-second", 0, 1, 0, 0),
						vectorRow("low", -1, 1, 0, 0),
					)
					got, err := scope.call(t.Context(), candidates, search.Query{Embedding: vectorQuery()}, 10, 0, nil, nil)
					if err != nil {
						t.Fatalf("%s candidates: %v", scope.name, err)
					}
					want := []string{"high", "mid", "tie-first", "tie-second", "low"}
					if fmt.Sprint(uuidsOf(got)) != fmt.Sprint(want) {
						t.Fatalf("the ranking is %v, want %v", uuidsOf(got), want)
					}
					scores := scoresByUUID(t, got)
					assertScoreWithin(t, "mid", scores["mid"], (1+1/math.Sqrt(2))/2)
					assertScoreWithin(t, "low", scores["low"], (1-1/math.Sqrt(2))/2)
					assertScore(t, "tie-first", scores["tie-first"], 0.5)
					assertScore(t, "tie-second", scores["tie-second"], 0.5)
				})
			}
		})
	}
}

// TestVectorScoresAllEligibleBeforeLimit pins the absence of any candidate cap:
// a stream of eleven hundred eligible rows whose unique best candidate is
// returned last still ranks it first, and the survivors truncate exactly at the
// caller's limit, after scoring.
func TestVectorScoresAllEligibleBeforeLimit(t *testing.T) {
	t.Parallel()
	for _, provider := range vectorProviders() {
		t.Run(provider.name, func(t *testing.T) {
			t.Parallel()
			root, transport := newVectorTransportRoot(t)
			probe := provider.candidates(t, root, vectorFixturePartition())
			rows := make([]map[string]any, 0, 1101)
			for i := range 1100 {
				rows = append(rows, vectorRow(fmt.Sprintf("distractor-%04d", i), 0, 1, 0, 0))
			}
			rows = append(rows, vectorRow("target", 1, 0, 0, 0))
			transport.scriptRows(rows...)
			got, err := probe.NodeCandidates(t.Context(), search.Query{Embedding: vectorQuery()}, 3, 0.4, nil)
			if err != nil {
				t.Fatalf("NodeCandidates: %v", err)
			}
			if len(got) != 3 {
				t.Fatalf("the result carries %d candidates, want exactly the limit 3", len(got))
			}
			if got[0].UUID != "target" {
				t.Fatalf("the last streamed row, the unique best match, did not rank first: %v", uuidsOf(got))
			}
			statement := transport.last(t).cypher
			if strings.Contains(strings.ToUpper(statement), "LIMIT") {
				t.Fatalf("the exact statement carries a limit clause:\n%s", statement)
			}
			if count := transport.count(); count != 1 {
				t.Fatalf("one candidate operation dispatched %d statements, want 1", count)
			}

			// A non-positive limit yields no candidates and spends no scan:
			// the dispatch count stays where the positive-limit call left it.
			none, err := probe.NodeCandidates(t.Context(), search.Query{Embedding: vectorQuery()}, 0, 0.4, nil)
			if err != nil {
				t.Fatalf("NodeCandidates with a zero limit: %v", err)
			}
			if none != nil {
				t.Fatalf("a zero limit returned %d candidates, want none", len(none))
			}
			if count := transport.count(); count != 1 {
				t.Fatalf("a zero limit dispatched a statement: %d statements recorded, want the single positive-limit dispatch", count)
			}
		})
	}
}

// TestVectorExhaustionFailsExplicitly pins the failure contract: an
// interrupted statement or an expired caller deadline returns a classified
// error and no candidates at all, never the rows read before the interruption.
func TestVectorExhaustionFailsExplicitly(t *testing.T) {
	t.Parallel()
	for _, provider := range vectorProviders() {
		t.Run(provider.name, func(t *testing.T) {
			t.Parallel()
			root, transport := newVectorTransportRoot(t)
			candidates := provider.candidates(t, root, vectorFixturePartition())

			// Rows read before the stream failed are discarded, so the caller
			// cannot mistake a partial set for a complete one.
			transport.script = func(context.Context, string, map[string]any) ([]map[string]any, error) {
				return []map[string]any{vectorRow("read-before-failure", 1, 0, 0, 0)}, errors.New("the result stream was reset by the server")
			}
			got, err := candidates.NodeCandidates(t.Context(), search.Query{Embedding: vectorQuery()}, 10, 0, nil)
			classified, ok := errors.AsType[*grapherr.Error](err)
			if !ok {
				t.Fatalf("the interrupted scan returned an unclassified error: %v", err)
			}
			if classified.Kind != grapherr.KindQuery {
				t.Fatalf("the interrupted scan failed with kind %v, want the query kind: %v", classified.Kind, err)
			}
			if got != nil {
				t.Fatalf("the interrupted scan returned %d candidates, want none", len(got))
			}
			if !strings.Contains(err.Error(), "discarded") {
				t.Fatalf("the failure message does not state that partial rows were discarded: %v", err)
			}

			// A caller deadline that expires inside the statement is a
			// cancellation, not a query failure.
			ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
			defer cancel()
			transport.script = func(ctx context.Context, _ string, _ map[string]any) ([]map[string]any, error) {
				<-ctx.Done()
				return nil, ctx.Err()
			}
			got, err = candidates.NodeCandidates(ctx, search.Query{Embedding: vectorQuery()}, 10, 0, nil)
			classified, ok = errors.AsType[*grapherr.Error](err)
			if !ok {
				t.Fatalf("the expired deadline returned an unclassified error: %v", err)
			}
			if classified.Kind != grapherr.KindCancelled {
				t.Fatalf("the expired deadline failed with kind %v, want the canceled kind: %v", classified.Kind, err)
			}
			if got != nil {
				t.Fatalf("the expired deadline returned %d candidates, want none", len(got))
			}
			if !strings.Contains(err.Error(), "discarded") {
				t.Fatalf("the cancellation message does not state that partial rows were discarded: %v", err)
			}
		})
	}
}

// TestVectorMalformedStoredVectorRejected pins the read-side rejection: a
// stored vector of the wrong width or carrying a non-finite component fails the
// operation, naming the record, instead of being skipped or scored.
func TestVectorMalformedStoredVectorRejected(t *testing.T) {
	t.Parallel()
	tests := []struct {
		name string
		row  map[string]any
		want string
	}{
		{
			name: "wrong width",
			row:  vectorRow("wrong-width", 1, 0, 0),
			want: "carries 3 components while the query carries 4",
		},
		{
			name: "non-finite component",
			row:  vectorRow("non-finite", 1, 0, 0, math.Inf(1)),
			want: "non-finite component",
		},
		{
			name: "no stored embedding",
			row:  map[string]any{"uuid": "no-embedding"},
			want: "carries no stored embedding",
		},
	}
	for _, provider := range vectorProviders() {
		t.Run(provider.name, func(t *testing.T) {
			t.Parallel()
			for _, test := range tests {
				t.Run(test.name, func(t *testing.T) {
					t.Parallel()
					root, transport := newVectorTransportRoot(t)
					candidates := provider.candidates(t, root, vectorFixturePartition())
					transport.scriptRows(test.row)
					got, err := candidates.NodeCandidates(t.Context(), search.Query{Embedding: vectorQuery()}, 10, 0, nil)
					classified, ok := errors.AsType[*grapherr.Error](err)
					if !ok {
						t.Fatalf("the malformed record returned an unclassified error: %v", err)
					}
					if classified.Kind != grapherr.KindValidation {
						t.Fatalf("the malformed record failed with kind %v, want the validation kind: %v", classified.Kind, err)
					}
					if !strings.Contains(err.Error(), test.want) {
						t.Fatalf("the failure message does not report %q: %v", test.want, err)
					}
					if got != nil {
						t.Fatalf("the malformed record returned %d candidates, want none", len(got))
					}
				})
			}
		})
	}
}

// TestVectorQueryWidthRejected pins the boundary check at the seam: a query
// vector whose width disagrees with the configured dimension is rejected
// before any statement is dispatched.
func TestVectorQueryWidthRejected(t *testing.T) {
	t.Parallel()
	for _, provider := range vectorProviders() {
		t.Run(provider.name, func(t *testing.T) {
			t.Parallel()
			root, transport := newVectorTransportRoot(t)
			candidates := provider.candidates(t, root, vectorFixturePartition())
			_, err := candidates.NodeCandidates(t.Context(), search.Query{Embedding: []float32{1, 0, 0}}, 10, 0, nil)
			classified, ok := errors.AsType[*grapherr.Error](err)
			if !ok {
				t.Fatalf("a wrong-width query returned an unclassified error: %v", err)
			}
			if classified.Kind != grapherr.KindValidation {
				t.Fatalf("a wrong-width query failed with kind %v, want the validation kind: %v", classified.Kind, err)
			}
			if count := transport.count(); count != 0 {
				t.Fatalf("a wrong-width query dispatched %d statements, want none", count)
			}
		})
	}
}

// vectorReader is a scripted entity reader that returns the entities it holds
// in the order the test declares, which is never the candidate order: the
// lookup must reorder them.
type vectorReader struct {
	nodes []models.EntityNode
	order []string
	asked []string
}

func (r *vectorReader) NodesByUUIDs(_ context.Context, uuids []string) ([]models.EntityNode, error) {
	r.asked = append([]string(nil), uuids...)
	byUUID := make(map[string]models.EntityNode, len(r.nodes))
	for _, node := range r.nodes {
		byUUID[node.UUID] = node
	}
	shuffled := make([]models.EntityNode, 0, len(uuids))
	for _, uuid := range r.order {
		if node, present := byUUID[uuid]; present {
			shuffled = append(shuffled, node)
		}
	}
	return shuffled, nil
}

func (r *vectorReader) EdgesByUUIDs(context.Context, []string) ([]models.EntityEdge, error) {
	return nil, nil
}

func (r *vectorReader) CommunitiesByUUIDs(context.Context, []string) ([]models.CommunityNode, error) {
	return nil, nil
}

func (r *vectorReader) EpisodesByUUIDs(context.Context, []string) ([]models.EpisodicNode, error) {
	return nil, nil
}

// newVectorReader builds a reader holding one entity per UUID, returned in the
// given order.
func newVectorReader(order []string) *vectorReader {
	nodes := make([]models.EntityNode, len(order))
	for i, uuid := range order {
		nodes[i] = models.EntityNode{UUID: uuid, Name: uuid, GroupID: "g1"}
	}
	return &vectorReader{nodes: nodes, order: order}
}

// TestVectorPipelineSimilarityHydratesInCandidateOrder pins the ingestion
// lookup: the exact entity scan without filter fields, the shared scoring
// pipeline, and hydration that follows the scored order even though the reader
// answers in another one.
func TestVectorPipelineSimilarityHydratesInCandidateOrder(t *testing.T) {
	t.Parallel()
	for _, provider := range vectorProviders() {
		t.Run(provider.name, func(t *testing.T) {
			t.Parallel()
			root, transport := newVectorTransportRoot(t)
			reader := newVectorReader([]string{"opposed", "irregular", "identical", "orthogonal"})
			queries := provider.pipeline(t, root, vectorFixturePartition(), reader)
			transport.scriptRows(
				vectorRow("identical", 1, 0, 0, 0),
				vectorRow("orthogonal", 0, 1, 0, 0),
				vectorRow("opposed", -1, 0, 0, 0),
				vectorRow("irregular", 4, 3, 2, 1),
			)
			// Query [1,2,3,4] against the three axis vectors and the irregular
			// pair:
			//   [1,2,3,4]: dot 1, raw 1/sqrt(30),   score (1 + 1/sqrt(30)) / 2
			//   [4,3,2,1]: dot 20, raw 20/(sqrt(30)*sqrt(30)), score (1 + raw)/2
			//   [0,1,0,0]: dot 2, raw 2/sqrt(30),   score (1 + 2/sqrt(30)) / 2
			//   [-1,0,0,0]: dot -1, raw -1/sqrt(30), score (1 - 1/sqrt(30)) / 2
			nodes, err := queries.NodeSimilarity(t.Context(), []float32{1, 2, 3, 4}, 10, -1)
			if err != nil {
				t.Fatalf("NodeSimilarity: %v", err)
			}
			// The irregular pair scores highest, then the orthogonal axis, then
			// the identical axis, then the opposed one.
			want := []string{"irregular", "orthogonal", "identical", "opposed"}
			got := make([]string, len(nodes))
			for i, node := range nodes {
				got[i] = node.UUID
			}
			if fmt.Sprint(got) != fmt.Sprint(want) {
				t.Fatalf("NodeSimilarity returned %v, want %v", got, want)
			}
			if asked := reader.asked; fmt.Sprint(asked) != fmt.Sprint(want) {
				t.Fatalf("the lookup asked the reader for %v, want the scored order %v", asked, want)
			}
			statement := transport.last(t).cypher
			if !strings.Contains(statement, "MATCH (n:Entity)") {
				t.Fatalf("the lookup did not dispatch the exact entity scan:\n%s", statement)
			}
			if strings.Contains(strings.ToUpper(statement), "LIMIT") {
				t.Fatalf("the lookup statement carries a limit clause:\n%s", statement)
			}
			if strings.Contains(statement, " AND ") {
				t.Fatalf("the filter-free lookup rendered a filter clause:\n%s", statement)
			}
			if count := strings.Count(statement, ".group_id = $group_id"); count != 1 {
				t.Fatalf("the lookup statement carries %d partition predicates:\n%s", count, statement)
			}
			if transport.count() != 1 {
				t.Fatalf("the lookup dispatched %d statements, want 1", transport.count())
			}
		})
	}
}

// TestVectorPipelineSimilarityThresholdAndLimit pins the pipeline's boundary
// behavior through its hydrated result: a candidate scoring exactly the
// minimum is excluded, and the survivors truncate at the limit.
func TestVectorPipelineSimilarityThresholdAndLimit(t *testing.T) {
	t.Parallel()
	for _, provider := range vectorProviders() {
		t.Run(provider.name, func(t *testing.T) {
			t.Parallel()
			root, transport := newVectorTransportRoot(t)
			reader := newVectorReader([]string{"orthogonal", "identical"})
			queries := provider.pipeline(t, root, vectorFixturePartition(), reader)
			transport.scriptRows(
				vectorRow("identical", 1, 0, 0, 0),
				vectorRow("orthogonal", 0, 1, 0, 0),
			)
			atEquality, err := queries.NodeSimilarity(t.Context(), vectorQuery(), 10, 0.5)
			if err != nil {
				t.Fatalf("NodeSimilarity at equality: %v", err)
			}
			if len(atEquality) != 1 || atEquality[0].UUID != "identical" {
				t.Fatalf("the equality boundary kept %v, want only the identical candidate", entityUUIDs(atEquality))
			}
			limited, err := queries.NodeSimilarity(t.Context(), vectorQuery(), 1, 0)
			if err != nil {
				t.Fatalf("NodeSimilarity with a limit: %v", err)
			}
			if len(limited) != 1 || limited[0].UUID != "identical" {
				t.Fatalf("the limit kept %v, want only the best candidate", entityUUIDs(limited))
			}
		})
	}
}

// nodeUUIDs lists hydrated entities by identity.
func entityUUIDs(nodes []models.EntityNode) []string {
	uuids := make([]string, len(nodes))
	for i, node := range nodes {
		uuids[i] = node.UUID
	}
	return uuids
}

// TestVectorPipelineConstructorsRejectMissingBindings pins the constructor
// guards: a lookup without its transport root, its partition or its reader is
// rejected with a classified error rather than failing later at dispatch.
func TestVectorPipelineConstructorsRejectMissingBindings(t *testing.T) {
	t.Parallel()
	root, _ := newVectorTransportRoot(t)
	reader := newVectorReader(nil)
	tests := []struct {
		name  string
		build func() error
	}{
		{
			name: "memgraph nil root",
			build: func() error {
				_, err := NewMemgraphPipelineQueries(nil, vectorFixturePartition(), reader)
				return err
			},
		},
		{
			name: "memgraph empty partition",
			build: func() error {
				_, err := NewMemgraphPipelineQueries(root, SearchPartition{}, reader)
				return err
			},
		},
		{
			name: "memgraph nil reader",
			build: func() error {
				_, err := NewMemgraphPipelineQueries(root, vectorFixturePartition(), nil)
				return err
			},
		},
		{
			name: "neo4j nil root",
			build: func() error {
				_, err := NewNeo4jPipelineQueries(nil, vectorFixturePartition(), reader)
				return err
			},
		},
		{
			name: "neo4j empty partition",
			build: func() error {
				_, err := NewNeo4jPipelineQueries(root, SearchPartition{}, reader)
				return err
			},
		},
		{
			name: "neo4j nil reader",
			build: func() error {
				_, err := NewNeo4jPipelineQueries(root, vectorFixturePartition(), nil)
				return err
			},
		},
		{
			name: "memgraph candidates nil root",
			build: func() error {
				_, err := NewMemgraphVectorCandidates(nil, vectorFixturePartition())
				return err
			},
		},
		{
			name: "neo4j candidates empty partition",
			build: func() error {
				_, err := NewNeo4jVectorCandidates(root, SearchPartition{})
				return err
			},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			t.Parallel()
			classified, ok := errors.AsType[*grapherr.Error](test.build())
			if !ok {
				t.Fatalf("%s returned an unclassified error", test.name)
			}
			if classified.Kind != grapherr.KindValidation {
				t.Fatalf("%s failed with kind %v, want the validation kind", test.name, classified.Kind)
			}
		})
	}
}
