package bolt

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// vectorBarrierWait bounds every wait on the observation barrier. Without it a
// path that stops dispatching would block the test until the package timeout,
// reporting a hang instead of the failure.
const vectorBarrierWait = 2 * time.Second

// waitForVectorEvent returns the next value of ch, failing the test when none
// arrives within the barrier bound.
func waitForVectorEvent[T any](t *testing.T, ch <-chan T, outcome string) T {
	t.Helper()
	select {
	case value := <-ch:
		return value
	case <-time.After(vectorBarrierWait):
		var zero T
		t.Fatalf("the exact vector scan %s within %v", outcome, vectorBarrierWait)
		return zero
	}
}

// vectorTransport is a scripted transport whose statements can be held open
// inside the dispatch. Holding one open is what makes the observation point
// observable: a test can change the underlying data while a statement is in
// flight and check that the returned set is the one the dispatch selected.
type vectorTransport struct {
	mu         sync.Mutex
	statements []searchStatement
	script     func(ctx context.Context, statement string, params map[string]any) ([]map[string]any, error)
}

// connect hands the root a driver over this transport.
func (t *vectorTransport) connect(ctx context.Context, _ targetSpec) (driverHandle, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return &vectorDriver{transport: t}, nil
}

// scriptRows answers every statement with the given rows.
func (t *vectorTransport) scriptRows(rows ...map[string]any) {
	t.mu.Lock()
	t.script = func(context.Context, string, map[string]any) ([]map[string]any, error) {
		return rows, nil
	}
	t.mu.Unlock()
}

// record appends one statement and answers it through the current script.
func (t *vectorTransport) record(ctx context.Context, statement string, params map[string]any) ([]map[string]any, error) {
	t.mu.Lock()
	t.statements = append(t.statements, searchStatement{cypher: statement, params: maps.Clone(params)})
	script := t.script
	t.mu.Unlock()
	if script == nil {
		return nil, nil
	}
	return script(ctx, statement, params)
}

// count reports how many statements were dispatched.
func (t *vectorTransport) count() int {
	t.mu.Lock()
	defer t.mu.Unlock()
	return len(t.statements)
}

// last returns the most recent statement, failing the test when none ran.
func (transport *vectorTransport) last(t *testing.T) searchStatement {
	t.Helper()
	transport.mu.Lock()
	defer transport.mu.Unlock()
	if len(transport.statements) == 0 {
		t.Fatal("no statement was dispatched")
	}
	return transport.statements[len(transport.statements)-1]
}

// reset drops everything recorded so far.
func (t *vectorTransport) reset() {
	t.mu.Lock()
	t.statements = nil
	t.mu.Unlock()
}

// vectorDriver is the driver handle over a transport.
type vectorDriver struct {
	transport *vectorTransport
}

func (d *vectorDriver) newSession(ctx context.Context) (sessionHandle, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return &vectorSession{transport: d.transport}, nil
}

func (d *vectorDriver) beginTx(context.Context) (txHandle, error) {
	return nil, fmt.Errorf("the vector adapters never open an explicit transaction")
}

func (d *vectorDriver) close(context.Context) error { return nil }

// vectorSession answers statements through the transport.
type vectorSession struct {
	transport *vectorTransport
}

func (s *vectorSession) runStatement(ctx context.Context, statement string, params map[string]any) ([]map[string]any, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	return s.transport.record(ctx, statement, params)
}

func (s *vectorSession) close(context.Context) error { return nil }

// newVectorTransportRoot builds a ready root at the oracle width over the
// observation transport and clears anything the readiness path dispatched.
func newVectorTransportRoot(t *testing.T) (*Root, *vectorTransport) {
	t.Helper()
	cfg := testConfig()
	cfg.VectorDimension = vectorFixtureDimension
	transport := &vectorTransport{}
	root := mustRoot(t, cfg, readyDialect())
	root.connect = transport.connect
	if err := root.EnsureReady(t.Context()); err != nil {
		t.Fatalf("warm vector readiness: %v", err)
	}
	transport.reset()
	return root, transport
}

// vectorFilterVariant is one filter shape a candidate operation runs under.
type vectorFilterVariant struct {
	name       string
	nodeFilter *search.NodeSearchFilter
	edgeFilter *search.EdgeSearchFilter
}

// vectorFilterVariants lists the filter shapes whose dispatch count the
// observation pin covers: none, an explicitly typed nil pointer, and every
// field set.
func vectorFilterVariants(scope string) []vectorFilterVariant {
	switch scope {
	case "entity":
		return []vectorFilterVariant{
			{name: "no filter"},
			{name: "typed-nil filter", nodeFilter: (*search.NodeSearchFilter)(nil)},
			{name: "every field", nodeFilter: vectorNodeFilterSet()},
		}
	case "fact":
		return []vectorFilterVariant{
			{name: "no filter"},
			{name: "typed-nil filter", edgeFilter: (*search.EdgeSearchFilter)(nil)},
			{name: "every field", edgeFilter: vectorEdgeFilterFull()},
		}
	default:
		return []vectorFilterVariant{{name: "no filter"}}
	}
}

// TestVectorSingleDispatchPerOperation pins the declared observation point:
// one candidate operation dispatches exactly one statement, whatever scope and
// filter shape it runs under.
func TestVectorSingleDispatchPerOperation(t *testing.T) {
	t.Parallel()
	for _, provider := range vectorProviders() {
		t.Run(provider.name, func(t *testing.T) {
			t.Parallel()
			for _, scope := range vectorScopes() {
				t.Run(scope.name, func(t *testing.T) {
					t.Parallel()
					for _, variant := range vectorFilterVariants(scope.name) {
						t.Run(variant.name, func(t *testing.T) {
							t.Parallel()
							root, transport := newVectorTransportRoot(t)
							candidates := provider.candidates(t, root, vectorFixturePartition())
							transport.scriptRows(vectorRow("candidate", 1, 0, 0, 0))
							got, err := scope.call(t.Context(), candidates, search.Query{Embedding: vectorQuery()}, 10, 0, variant.nodeFilter, variant.edgeFilter)
							if err != nil {
								t.Fatalf("%s candidates: %v", scope.name, err)
							}
							if len(got) != 1 {
								t.Fatalf("the operation returned %d candidates, want 1", len(got))
							}
							if count := transport.count(); count != 1 {
								t.Fatalf("one candidate operation dispatched %d statements, want exactly 1", count)
							}
						})
					}
				})
			}
		})
	}
}

// TestVectorObservationSnapshotSurvivesMidStatementMutation pins the snapshot:
// while a statement is held open the underlying data version changes, and the
// released statement still yields the rows it was dispatched against, with no
// second read and no merge.
func TestVectorObservationSnapshotSurvivesMidStatementMutation(t *testing.T) {
	t.Parallel()
	for _, provider := range vectorProviders() {
		t.Run(provider.name, func(t *testing.T) {
			t.Parallel()
			for _, scope := range vectorScopes() {
				t.Run(scope.name, func(t *testing.T) {
					t.Parallel()
					root, transport := newVectorTransportRoot(t)
					candidates := provider.candidates(t, root, vectorFixturePartition())
					var (
						mu      sync.Mutex
						version = 1
					)
					snapshots := map[int][]map[string]any{
						1: {vectorRow("dispatched", 1, 0, 0, 0)},
						2: {vectorRow("committed-later", 1, 0, 0, 0)},
					}
					inside := make(chan struct{})
					release := make(chan struct{})
					transport.mu.Lock()
					transport.script = func(ctx context.Context, _ string, _ map[string]any) ([]map[string]any, error) {
						mu.Lock()
						rows := snapshots[version]
						mu.Unlock()
						close(inside)
						select {
						case <-release:
							return rows, nil
						case <-ctx.Done():
							return nil, ctx.Err()
						}
					}
					transport.mu.Unlock()

					type outcome struct {
						candidates []search.Candidate
						err        error
					}
					done := make(chan outcome, 1)
					go func() {
						got, err := scope.call(t.Context(), candidates, search.Query{Embedding: vectorQuery()}, 10, 0, nil, nil)
						done <- outcome{candidates: got, err: err}
					}()

					waitForVectorEvent(t, inside, "never dispatched a statement")
					mu.Lock()
					version = 2
					mu.Unlock()
					close(release)

					result := waitForVectorEvent(t, done, "did not return after its statement was released")
					if result.err != nil {
						t.Fatalf("%s candidates: %v", scope.name, result.err)
					}
					if len(result.candidates) != 1 || result.candidates[0].UUID != "dispatched" {
						t.Fatalf("the operation returned %v, want the set dispatched before the mutation", uuidsOf(result.candidates))
					}
					if count := transport.count(); count != 1 {
						t.Fatalf("the operation read the graph %d times, want 1", count)
					}
				})
			}
		})
	}
}

// vectorFactory names one provider's scope-searcher factory under test.
type vectorFactory struct {
	name  string
	build func(t *testing.T, root *Root) search.ScopeSearchers
}

// vectorFactories lists both providers' factories.
func vectorFactories() []vectorFactory {
	return []vectorFactory{
		{
			name: "memgraph",
			build: func(t *testing.T, root *Root) search.ScopeSearchers {
				t.Helper()
				factory, err := NewMemgraphScopeSearchers(root)
				if err != nil {
					t.Fatalf("NewMemgraphScopeSearchers: %v", err)
				}
				return factory
			},
		},
		{
			name: "neo4j",
			build: func(t *testing.T, root *Root) search.ScopeSearchers {
				t.Helper()
				factory, err := NewNeo4jScopeSearchers(root)
				if err != nil {
					t.Fatalf("NewNeo4jScopeSearchers: %v", err)
				}
				return factory
			},
		},
	}
}

// TestVectorSeamIsLiveThroughTheProductionFactory pins the filling of the
// candidate seam: a production-constructed searcher set dispatches the exact
// scan for every similarity scope instead of failing with the unwired-seam
// error, and the statement carries the binding's partition.
func TestVectorSeamIsLiveThroughTheProductionFactory(t *testing.T) {
	t.Parallel()
	for _, provider := range vectorFactories() {
		t.Run(provider.name, func(t *testing.T) {
			t.Parallel()
			root, transport := newVectorTransportRoot(t)
			set, err := provider.build(t, root).Searchers([]string{"g1"})
			if err != nil {
				t.Fatalf("Searchers: %v", err)
			}
			transport.scriptRows(vectorRow("live", 1, 0, 0, 0))
			query := search.Query{Embedding: vectorQuery()}
			cases := []struct {
				name    string
				call    func(ctx context.Context) ([]search.Candidate, error)
				project string
			}{
				{
					name: "entity",
					call: func(ctx context.Context) ([]search.Candidate, error) {
						return set.Node.NodeCandidates(ctx, search.MethodCosineSimilarity, query, 10, 0, nil)
					},
					project: "n.name_embedding AS embedding",
				},
				{
					name: "fact",
					call: func(ctx context.Context) ([]search.Candidate, error) {
						return set.Edge.EdgeCandidates(ctx, search.MethodCosineSimilarity, query, 10, 0, nil)
					},
					project: "e.fact_embedding AS embedding",
				},
				{
					name: "community",
					call: func(ctx context.Context) ([]search.Candidate, error) {
						return set.Community.CommunityCandidates(ctx, search.MethodCosineSimilarity, query, 10, 0)
					},
					project: "c.name_embedding AS embedding",
				},
			}
			for _, test := range cases {
				transport.reset()
				got, err := test.call(t.Context())
				if err != nil {
					t.Fatalf("%s similarity through the factory: %v", test.name, err)
				}
				if len(got) != 1 {
					t.Fatalf("%s similarity returned %d candidates, want 1", test.name, len(got))
				}
				statement := transport.last(t)
				if !strings.Contains(statement.cypher, test.project) {
					t.Fatalf("the %s statement does not project the stored embedding:\n%s", test.name, statement.cypher)
				}
				if statement.params["group_id"] != "g1" {
					t.Fatalf("the %s statement queried the partition %v, want g1", test.name, statement.params["group_id"])
				}
				if count := transport.count(); count != 1 {
					t.Fatalf("%s similarity dispatched %d statements, want 1", test.name, count)
				}
			}
		})
	}
}

// TestVectorNilSeamStillFailsExplicitly pins the guard: a searcher built
// without a vector engine still fails its similarity methods with the
// classified unwired-seam error instead of returning an empty result that would
// read as "nothing matched".
func TestVectorNilSeamStillFailsExplicitly(t *testing.T) {
	t.Parallel()
	root, transport := newVectorTransportRoot(t)
	query := search.Query{Embedding: vectorQuery()}
	searchers := []struct {
		name string
		call func(ctx context.Context) ([]search.Candidate, error)
	}{
		{
			name: "memgraph",
			call: func(ctx context.Context) ([]search.Candidate, error) {
				searcher := &MemgraphSearcher{root: root, partition: vectorFixturePartition()}
				return searcher.NodeCandidates(ctx, search.MethodCosineSimilarity, query, 10, 0, nil)
			},
		},
		{
			name: "neo4j",
			call: func(ctx context.Context) ([]search.Candidate, error) {
				searcher := &Neo4jSearcher{root: root, partition: vectorFixturePartition()}
				return searcher.CommunityCandidates(ctx, search.MethodCosineSimilarity, query, 10, 0)
			},
		},
	}
	for _, searcher := range searchers {
		got, err := searcher.call(t.Context())
		classified, ok := errors.AsType[*grapherr.Error](err)
		if !ok {
			t.Fatalf("the %s unwired searcher returned an unclassified error: %v", searcher.name, err)
		}
		if classified.Kind != grapherr.KindValidation {
			t.Fatalf("the %s unwired searcher failed with kind %v, want the validation kind", searcher.name, classified.Kind)
		}
		if !strings.Contains(err.Error(), "not wired") {
			t.Fatalf("the %s unwired searcher does not name the missing wiring: %v", searcher.name, err)
		}
		if got != nil {
			t.Fatalf("the %s unwired searcher returned %d candidates", searcher.name, len(got))
		}
	}
	if count := transport.count(); count != 0 {
		t.Fatalf("an unwired searcher dispatched %d statements, want none", count)
	}
}

// TestVectorRouteResolvesExactWhileAcceptanceIsFalse pins the disabled
// approximate path: every scope and filter shape routes exact on both
// providers, because neither gate has published its evidence.
func TestVectorRouteResolvesExactWhileAcceptanceIsFalse(t *testing.T) {
	t.Parallel()
	for _, entry := range vectorDialects() {
		t.Run(entry.name, func(t *testing.T) {
			t.Parallel()
			if entry.dialect.annAccepted() {
				t.Fatalf("the %s approximate path is accepted without published gate evidence", entry.name)
			}
			variants := []struct {
				name   string
				filter search.Filter
			}{
				{name: "no filter", filter: nil},
				{name: "typed-nil node filter", filter: (*search.NodeSearchFilter)(nil)},
				{name: "every node field", filter: vectorNodeFilterSet()},
				{name: "typed-nil edge filter", filter: (*search.EdgeSearchFilter)(nil)},
				{name: "every edge field", filter: vectorEdgeFilterFull()},
			}
			for _, variant := range variants {
				if got := vectorRoute(entry.dialect, variant.filter); got != routeVectorExact {
					t.Fatalf("the %s route under %q is %v, want the exact route", entry.name, variant.name, got)
				}
			}
		})
	}
}

// TestVectorAcceptedApproximatePathFailsLoudly pins the guard behind the
// acceptance switches: with a provider's acceptance flipped on while no
// measured approximate statement exists, the engine refuses the query with a
// classified failure instead of dispatching the exact scan under an
// approximate label. It is deliberately not parallel: it writes package state
// that parallel tests read.
func TestVectorAcceptedApproximatePathFailsLoudly(t *testing.T) {
	root, transport := newVectorTransportRoot(t)
	query := search.Query{Embedding: vectorQuery()}
	tests := []struct {
		name   string
		accept *bool
		build  func(root *Root) (VectorCandidates, error)
	}{
		{
			name:   "memgraph",
			accept: &memgraphAnnAccepted,
			build: func(root *Root) (VectorCandidates, error) {
				return NewMemgraphVectorCandidates(root, vectorFixturePartition())
			},
		},
		{
			name:   "neo4j",
			accept: &neo4jAnnAccepted,
			build: func(root *Root) (VectorCandidates, error) {
				return NewNeo4jVectorCandidates(root, vectorFixturePartition())
			},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			candidates, err := test.build(root)
			if err != nil {
				t.Fatalf("%s candidates: %v", test.name, err)
			}
			*test.accept = true
			t.Cleanup(func() { *test.accept = false })
			got, err := candidates.NodeCandidates(t.Context(), query, 10, 0, nil)
			classified, ok := errors.AsType[*grapherr.Error](err)
			if !ok {
				t.Fatalf("an accepted approximate path without a statement returned an unclassified error: %v", err)
			}
			if classified.Kind != grapherr.KindQuery {
				t.Fatalf("the accepted approximate path failed with kind %v, want the query kind: %v", classified.Kind, err)
			}
			if !strings.Contains(err.Error(), "no measured approximate statement") {
				t.Fatalf("the failure does not name the missing measured statement: %v", err)
			}
			if got != nil {
				t.Fatalf("the accepted approximate path returned %d candidates", len(got))
			}
			if count := transport.count(); count != 0 {
				t.Fatalf("the accepted approximate path dispatched %d statements, want none", count)
			}
		})
	}
}

// TestVectorAnnGateRecordsStayUnevaluated pins the gate scaffold: neither
// provider has an acceptance flag set, both evidence records are untouched, and
// each record carries exactly the seven fields the gate publishes.
func TestVectorAnnGateRecordsStayUnevaluated(t *testing.T) {
	t.Parallel()
	if memgraphAnnAccepted || neo4jAnnAccepted {
		t.Fatalf("an approximate path is accepted: memgraph %v, neo4j %v", memgraphAnnAccepted, neo4jAnnAccepted)
	}
	if memgraphAnnGate != (annGateEvidence{}) {
		t.Fatalf("the memgraph gate record is evaluated: %+v", memgraphAnnGate)
	}
	if neo4jAnnGate != (annGateEvidence{}) {
		t.Fatalf("the neo4j gate record is evaluated: %+v", neo4jAnnGate)
	}
	// The record's shape is the gate's publication list, so the names are
	// compared rather than the field count: any seven fields would satisfy a
	// count.
	typ := reflect.TypeFor[annGateEvidence]()
	names := make([]string, typ.NumField())
	for i := range typ.NumField() {
		names[i] = typ.Field(i).Name
	}
	want := []string{
		"dataset",
		"filterShape",
		"k",
		"eligibleExactOracle",
		"acceptedRecallThreshold",
		"measuredRecall",
		"measuredLatency",
	}
	if !slices.Equal(names, want) {
		t.Fatalf("the gate record carries %v, want %v", names, want)
	}
}
