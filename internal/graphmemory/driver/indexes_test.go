package driver

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"

	falkordb "github.com/FalkorDB/falkordb-go/v2"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

func testVectorSettings() VectorSettings {
	return VectorSettings{Dimension: 8, Metric: metricCosine}
}

// pinnedStopwords is the upstream stopword list transcribed from the pinned
// source graphiti_core/driver/falkordb/__init__.py.
var pinnedStopwords = []string{
	"a", "is", "the", "an", "and", "are", "as", "at", "be", "but", "by",
	"for", "if", "in", "into", "it", "no", "not", "of", "on", "or", "such",
	"that", "their", "then", "there", "these", "they", "this", "to", "was",
	"will", "with",
}

// pythonListRepr renders a word list the way str(STOPWORDS) does upstream:
// single quotes, comma-space, square brackets.
func pythonListRepr(words []string) string {
	quoted := make([]string, len(words))
	for i, word := range words {
		quoted[i] = fmt.Sprintf("'%s'", word)
	}
	return fmt.Sprintf("[%s]", strings.Join(quoted, ", "))
}

// expectedStatements is the normative plan, transcribed from the pinned
// graphiti_core/graph_queries.py (FalkorDB provider block) for range and
// fulltext statements, and from the capability-gate-verified syntax for the
// vector statements.
func expectedStatements() []struct {
	name   string
	kind   indexKind
	cypher string
} {
	stopwords := pythonListRepr(pinnedStopwords)
	vectorSuffix := fmt.Sprintf(" OPTIONS {dimension: 8, similarityFunction: '%s'}", metricCosine)
	return []struct {
		name   string
		kind   indexKind
		cypher string
	}{
		{"entity_range", kindRange, "CREATE INDEX FOR (n:Entity) ON (n.uuid, n.group_id, n.name, n.created_at)"},
		{"episodic_range", kindRange, "CREATE INDEX FOR (n:Episodic) ON (n.uuid, n.group_id, n.created_at, n.valid_at)"},
		{"community_range", kindRange, "CREATE INDEX FOR (n:Community) ON (n.uuid)"},
		{"saga_range", kindRange, "CREATE INDEX FOR (n:Saga) ON (n.uuid, n.group_id, n.name)"},
		{"relates_to_range", kindRange, "CREATE INDEX FOR ()-[e:RELATES_TO]-() ON (e.uuid, e.group_id, e.name, e.created_at, e.expired_at, e.valid_at, e.invalid_at)"},
		{"mentions_range", kindRange, "CREATE INDEX FOR ()-[e:MENTIONS]-() ON (e.uuid, e.group_id)"},
		{"has_member_range", kindRange, "CREATE INDEX FOR ()-[e:HAS_MEMBER]-() ON (e.uuid)"},
		{"has_episode_range", kindRange, "CREATE INDEX FOR ()-[e:HAS_EPISODE]-() ON (e.uuid, e.group_id)"},
		{"next_episode_range", kindRange, "CREATE INDEX FOR ()-[e:NEXT_EPISODE]-() ON (e.uuid, e.group_id)"},
		{"episode_content", kindFulltext, fmt.Sprintf("CREATE FULLTEXT INDEX FOR (n:Episodic) ON (n.content, n.source, n.source_description, n.group_id) OPTIONS {stopwords: %s}", stopwords)},
		{"node_name_and_summary", kindFulltext, fmt.Sprintf("CREATE FULLTEXT INDEX FOR (n:Entity) ON (n.name, n.summary, n.group_id) OPTIONS {stopwords: %s}", stopwords)},
		{"community_name", kindFulltext, fmt.Sprintf("CREATE FULLTEXT INDEX FOR (n:Community) ON (n.name, n.group_id) OPTIONS {stopwords: %s}", stopwords)},
		{"edge_name_and_fact", kindFulltext, "CREATE FULLTEXT INDEX FOR ()-[e:RELATES_TO]-() ON (e.name, e.fact, e.group_id)"},
		{"entity_name_embedding", kindVector, fmt.Sprintf("CREATE VECTOR INDEX FOR (n:Entity) ON (n.name_embedding)%s", vectorSuffix)},
		{"community_name_embedding", kindVector, fmt.Sprintf("CREATE VECTOR INDEX FOR (n:Community) ON (n.name_embedding)%s", vectorSuffix)},
		{"relates_to_fact_embedding", kindVector, fmt.Sprintf("CREATE VECTOR INDEX FOR ()-[e:RELATES_TO]-() ON (e.fact_embedding)%s", vectorSuffix)},
	}
}

// The issuing order is part of the contract: every range statement precedes
// every fulltext statement, and the vector DDL comes last.
func TestIndexPlanOrderingRangeThenFulltextThenVector(t *testing.T) {
	t.Parallel()
	plan := indexPlan(testVectorSettings())
	for i := 1; i < len(plan); i++ {
		if plan[i].Kind < plan[i-1].Kind {
			t.Fatalf("statement %d (%s, %s) breaks the range-before-fulltext-before-vector order after %s",
				i, plan[i].Name, plan[i].Kind, plan[i-1].Name)
		}
	}
	var firstVector int
	for i, st := range plan {
		if st.Kind == kindVector {
			firstVector = i
			break
		}
	}
	for _, st := range plan[firstVector:] {
		if st.Kind != kindVector {
			t.Fatalf("%s appears after the vector statements", st.Name)
		}
	}
}

// The inventory is a mechanical port of the pinned upstream constants: nine
// range indexes (two of them single-property upstream and kept that way),
// four fulltext indexes with the stopword option on exactly the three node
// statements and the stopword list repr byte-matching str(STOPWORDS), plus
// the two required node vector indexes and the relationship vector index
// the capability gate proved supported.
func TestIndexPlanMatchesUpstreamInventory(t *testing.T) {
	t.Parallel()
	plan := indexPlan(testVectorSettings())
	want := expectedStatements()
	if len(plan) != len(want) {
		t.Fatalf("plan has %d statements, want %d", len(plan), len(want))
	}
	var ranges, fulltexts, vectors, nodeVectors, relVectors, stopwordDeclarations int
	for i, st := range plan {
		if st.Name != want[i].name {
			t.Errorf("statement %d is %s, want %s", i, st.Name, want[i].name)
		}
		if st.Cypher != want[i].cypher {
			t.Errorf("%s cypher mismatch:\n got %q\nwant %q", st.Name, st.Cypher, want[i].cypher)
		}
		if st.Kind != want[i].kind {
			t.Errorf("%s kind = %s, want %s", st.Name, st.Kind, want[i].kind)
		}
		switch st.Kind {
		case kindRange:
			ranges++
		case kindFulltext:
			fulltexts++
			if st.DeclaresStopwords != strings.Contains(st.Cypher, "OPTIONS {stopwords:") {
				t.Errorf("%s stopword declaration flag does not match its statement text", st.Name)
			}
			if st.DeclaresStopwords {
				stopwordDeclarations++
				if !strings.Contains(st.Cypher, pythonListRepr(pinnedStopwords)) {
					t.Errorf("%s does not embed the pinned stopword list repr byte-for-byte: %s", st.Name, st.Cypher)
				}
			}
		case kindVector:
			vectors++
			if st.EntityType == entityTypeNode {
				nodeVectors++
			} else {
				relVectors++
				if !st.FallbackEligible {
					t.Errorf("%s must be the fallback-eligible statement", st.Name)
				}
			}
		}
	}
	if ranges != 9 {
		t.Errorf("range statements = %d, want the nine upstream range indexes", ranges)
	}
	if fulltexts != 4 {
		t.Errorf("fulltext statements = %d, want the four upstream fulltext indexes", fulltexts)
	}
	if stopwordDeclarations != 3 {
		t.Errorf("stopword-declaring statements = %d, want exactly the three node fulltext indexes", stopwordDeclarations)
	}
	if nodeVectors != 2 {
		t.Errorf("node vector statements = %d, want Entity.name_embedding and Community.name_embedding", nodeVectors)
	}
	// The capability gate proved relationship vector indexing supported on
	// the pinned image, so the plan carries the relationship vector DDL and
	// execution decides per server.
	if relVectors != 1 {
		t.Errorf("relationship vector statements = %d, want RELATES_TO.fact_embedding", relVectors)
	}
	if vectors != nodeVectors+relVectors {
		t.Errorf("vector statements = %d, want %d", vectors, nodeVectors+relVectors)
	}
	// The two single-property upstream range indexes stay single-property.
	for _, st := range plan {
		if st.Name == "community_range" || st.Name == "has_member_range" {
			if len(st.Attrs) != 1 || st.Attrs[0] != "uuid" {
				t.Errorf("%s must index exactly n.uuid upstream-verbatim, got %v", st.Name, st.Attrs)
			}
		}
	}
}

// fakeIndexExecutor scripts the DDL seam: it records every dispatched
// statement and answers introspection per call, so tests can distinguish
// the pre-validation read from the post-run verification read.
type fakeIndexExecutor struct {
	mu               sync.Mutex
	dispatched       []string
	introspectCalls  int
	introspectResult func(call int) ([]indexRecord, error)
	runErr           func(cypher string) error
}

func (f *fakeIndexExecutor) run(_ context.Context, _ *falkordb.FalkorDB, _, cypher string, _ *falkordb.QueryOptions) error {
	f.mu.Lock()
	f.dispatched = append(f.dispatched, cypher)
	f.mu.Unlock()
	if f.runErr != nil {
		return f.runErr(cypher)
	}
	return nil
}

func (f *fakeIndexExecutor) introspect(_ context.Context, _ *falkordb.FalkorDB, _ string, _ *falkordb.QueryOptions) ([]indexRecord, error) {
	f.mu.Lock()
	f.introspectCalls++
	call := f.introspectCalls
	f.mu.Unlock()
	if f.introspectResult != nil {
		return f.introspectResult(call)
	}
	return nil, nil
}

func (f *fakeIndexExecutor) statements() []string {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]string(nil), f.dispatched...)
}

func (f *fakeIndexExecutor) reset() {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.dispatched = nil
}

// inventoryRecords renders the db.indexes() rows a fully built graph key
// reports: one row per label and entity type, every attribute carrying its
// statement kinds, and the vector options on the vector attributes.
func inventoryRecords(vs VectorSettings) []indexRecord {
	type rowKey struct{ label, entityType string }
	rows := map[rowKey]*indexRecord{}
	rowFor := func(label, entityType string) *indexRecord {
		key := rowKey{label, entityType}
		if rows[key] == nil {
			rows[key] = &indexRecord{
				label:      label,
				entityType: entityType,
				types:      map[string]any{},
				options:    map[string]any{},
			}
		}
		return rows[key]
	}
	addKind := func(rec *indexRecord, attr, kind string) {
		declared, _ := rec.types[attr].([]any)
		rec.types[attr] = append(declared, any(kind))
	}
	for _, st := range indexPlan(vs) {
		rec := rowFor(st.Label, st.EntityType)
		for _, attr := range st.Attrs {
			addKind(rec, attr, st.Kind.serverName())
			if st.Kind == kindVector {
				rec.options[attr] = map[string]any{
					"dimension":          int64(vs.Dimension),
					"similarityFunction": vs.Metric,
				}
			}
		}
	}
	out := make([]indexRecord, 0, len(rows))
	for _, rec := range rows {
		out = append(out, *rec)
	}
	return out
}

// withoutRelationshipVector removes the relationship vector coverage a
// server lacking the capability would never report.
func withoutRelationshipVector(records []indexRecord) []indexRecord {
	out := append([]indexRecord(nil), records...)
	for i := range out {
		if out[i].label == "RELATES_TO" && out[i].entityType == entityTypeRelationship {
			delete(out[i].types, "fact_embedding")
			delete(out[i].options, "fact_embedding")
		}
	}
	return out
}

// newIndexHarness installs the real index initializer over the fake DDL
// seam. The default introspection script answers the pre-validation read
// with an empty graph and every later read with the full inventory.
func newIndexHarness(t *testing.T) (*testHarness, *fakeIndexExecutor) {
	t.Helper()
	h := newTestHarness(t)
	fake := &fakeIndexExecutor{
		introspectResult: func(call int) ([]indexRecord, error) {
			if call == 1 {
				return nil, nil
			}
			return inventoryRecords(testVectorSettings()), nil
		},
	}
	h.root.initializer = &falkorIndexInitializer{root: h.root, run: fake.run, introspect: fake.introspect}
	return h, fake
}

// The pinned idempotency policy is case-sensitive SUBSTRING containment in
// both directions: a wrapped server error containing the pinned substring
// is ignored, while a near-miss (case variant, lowercase variant) or a
// stopwords configuration conflict fails initialization.
func TestIdempotencyIgnoresOnlyPinnedSubstringErrors(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name      string
		serverErr string
		ignored   bool
	}{
		{"wrapped server error containing the pinned substring is ignored", "Attribute 'uuid' is already indexed", true},
		{"exact pinned stopwords substring is ignored", "Stopwords are already set", true},
		{"case variant is not the pinned substring", "Already indexed", false},
		{"lowercase stopwords variant is not the pinned substring", "stopwords are already set", false},
		{"stopwords configuration conflict must surface", "Can not override index configuration", false},
		{"unrelated server failure must surface", "memory overflow", false},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			h, fake := newIndexHarness(t)
			serverErr := tc.serverErr
			fake.runErr = func(string) error { return errors.New(serverErr) }
			view := h.root.View(strPtr("chat-idem"))
			err := view.EnsureReady(t.Context())
			if tc.ignored {
				if err != nil {
					t.Fatalf("initialization must ignore the pinned error, got %v", err)
				}
				if state := h.root.Readiness(view.GraphKey()).State; state != StateReady {
					t.Fatalf("state = %s, want ready", state)
				}
				return
			}
			if err == nil {
				t.Fatal("initialization must fail on an error outside the pinned ignore list")
			}
			ge, ok := errors.AsType[*grapherr.Error](err)
			if !ok || ge.Kind != grapherr.KindReadiness {
				t.Fatalf("failure must be Readiness-kind, got %v", err)
			}
			if state := h.root.Readiness(view.GraphKey()).State; state != StateFailed {
				t.Fatalf("state = %s, want failed", state)
			}
		})
	}
}

// A pre-existing vector index with the wrong dimension or metric fails the
// attempt BEFORE any DDL is dispatched: the introspection result is the
// sole source of the incompatible classification, and existing indexes are
// never silently dropped or recreated.
func TestIncompatibleDimensionFailsExplicitly(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name      string
		dimension int64
		metric    string
	}{
		{"wrong dimension", 4, metricCosine},
		{"wrong metric", 8, "euclidean"},
		{"vector kind without readable options", 0, ""},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			h, fake := newIndexHarness(t)
			existing := []indexRecord{{
				label:      "Entity",
				entityType: entityTypeNode,
				types:      map[string]any{"name_embedding": []any{kindNameVector}},
				options:    map[string]any{},
			}}
			if tc.dimension != 0 || tc.metric != "" {
				existing[0].options["name_embedding"] = map[string]any{
					"dimension":          tc.dimension,
					"similarityFunction": tc.metric,
				}
			}
			fake.introspectResult = func(int) ([]indexRecord, error) { return existing, nil }
			view := h.root.View(strPtr("chat-incompat"))
			err := view.EnsureReady(t.Context())
			if err == nil {
				t.Fatal("incompatible vector index must fail initialization")
			}
			ge, ok := errors.AsType[*grapherr.Error](err)
			if !ok || ge.Kind != grapherr.KindReadiness {
				t.Fatalf("failure must be Readiness-kind, got %v", err)
			}
			if !strings.Contains(ge.Detail, "entity_name_embedding=incompatible") {
				t.Fatalf("failure must carry the per-index detail, got %q", ge.Detail)
			}
			if !strings.Contains(ge.Detail, "never drops or recreates") {
				t.Fatalf("failure must state the no-drop policy, got %q", ge.Detail)
			}
			snap := h.root.Readiness(view.GraphKey())
			if snap.State != StateFailed {
				t.Fatalf("state = %s, want failed", snap.State)
			}
			if got := snap.Indexes["entity_name_embedding"]; got != IndexIncompatible {
				t.Fatalf("snapshot index state = %s, want incompatible", got)
			}
			if dispatched := fake.statements(); len(dispatched) != 0 {
				t.Fatalf("incompatible index must fail before any DDL dispatch, got %d statements", len(dispatched))
			}
		})
	}
}

// A required index the server refuses to build fails readiness with the
// per-index detail: fulltext indexes and node vector indexes are required;
// only the relationship vector index may fall back.
func TestMissingRequiredFulltextIsReadinessError(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name        string
		failingText string
		indexName   string
	}{
		{"episodic fulltext rejected", "CREATE FULLTEXT INDEX FOR (n:Episodic)", "episode_content"},
		{"community node vector rejected", "CREATE VECTOR INDEX FOR (n:Community)", "community_name_embedding"},
		{"entity range rejected", "CREATE INDEX FOR (n:Entity)", "entity_range"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			h, fake := newIndexHarness(t)
			failing := tc.failingText
			fake.runErr = func(cypher string) error {
				if strings.Contains(cypher, failing) {
					return errors.New("server rejected the statement")
				}
				return nil
			}
			view := h.root.View(strPtr("chat-missing"))
			err := view.EnsureReady(t.Context())
			if err == nil {
				t.Fatal("rejected required index must fail initialization")
			}
			ge, ok := errors.AsType[*grapherr.Error](err)
			if !ok || ge.Kind != grapherr.KindReadiness {
				t.Fatalf("failure must be Readiness-kind, got %v", err)
			}
			if !strings.Contains(ge.Detail, fmt.Sprintf("%s=failed", tc.indexName)) {
				t.Fatalf("failure must name the failed index, got %q", ge.Detail)
			}
			snap := h.root.Readiness(view.GraphKey())
			if got := snap.Indexes[tc.indexName]; got != IndexFailed {
				t.Fatalf("snapshot index state for %s = %s, want failed", tc.indexName, got)
			}
		})
	}
}

// A server that rejects the relationship vector DDL (with anything but a
// network error) does not fail readiness: the exact-similarity fallback
// latches, the snapshot records the index absent, and later attempts skip
// the statement entirely. A network failure on the same statement instead
// fails the attempt, because it says nothing about server capability.
func TestRelationshipVectorFallbackFlag(t *testing.T) {
	t.Parallel()
	h, _ := newIndexHarness(t)
	relVectorText := "CREATE VECTOR INDEX FOR ()-[e:RELATES_TO]-() ON (e.fact_embedding)"

	// A successful build proves support.
	view := h.root.View(strPtr("chat-relvec"))
	if err := view.EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}
	if !h.root.RelationshipVectorSupported() {
		t.Fatal("successful relationship vector DDL must report support")
	}

	// A server without the capability: the relationship vector DDL is
	// rejected, the verification introspection never reports it.
	noRelVector := &fakeIndexExecutor{
		introspectResult: func(call int) ([]indexRecord, error) {
			if call == 1 {
				return nil, nil
			}
			return withoutRelationshipVector(inventoryRecords(testVectorSettings())), nil
		},
		runErr: func(cypher string) error {
			if strings.Contains(cypher, relVectorText) {
				return errors.New("vector indexes on relationships are not supported")
			}
			return nil
		},
	}
	h.root.initializer = &falkorIndexInitializer{root: h.root, run: noRelVector.run, introspect: noRelVector.introspect}
	fallback := h.root.View(strPtr("chat-relvec-fallback"))
	if err := fallback.EnsureReady(t.Context()); err != nil {
		t.Fatalf("missing relationship vector support must not fail readiness: %v", err)
	}
	if h.root.RelationshipVectorSupported() {
		t.Fatal("rejected relationship vector DDL must clear the support flag")
	}
	snap := h.root.Readiness(fallback.GraphKey())
	if got := snap.Indexes["relates_to_fact_embedding"]; got != IndexAbsent {
		t.Fatalf("snapshot index state = %s, want absent", got)
	}
	if state := snap.State; state != StateReady {
		t.Fatalf("state = %s, want ready", state)
	}

	// The latched fallback skips the statement on every later attempt: a
	// fresh fake with an empty pre-read proves the skip is the latch, not
	// satisfied-coverage short-circuiting, because every other statement
	// still dispatches against the empty introspection.
	skipFake := &fakeIndexExecutor{
		introspectResult: func(call int) ([]indexRecord, error) {
			if call == 1 {
				return nil, nil
			}
			return withoutRelationshipVector(inventoryRecords(testVectorSettings())), nil
		},
		runErr: func(cypher string) error {
			if strings.Contains(cypher, relVectorText) {
				return errors.New("vector indexes on relationships are not supported")
			}
			return nil
		},
	}
	h.root.initializer = &falkorIndexInitializer{root: h.root, run: skipFake.run, introspect: skipFake.introspect}
	if err := h.root.RetryInitialization(t.Context(), fallback.GraphKey()); err != nil {
		t.Fatalf("RetryInitialization: %v", err)
	}
	dispatched := skipFake.statements()
	if len(dispatched) != len(indexPlan(testVectorSettings()))-1 {
		t.Fatalf("a latched fallback must dispatch every statement except the relationship vector one, got %d: %v", len(dispatched), dispatched)
	}
	for _, cypher := range dispatched {
		if strings.Contains(cypher, relVectorText) {
			t.Fatal("a latched fallback must skip the relationship vector statement entirely")
		}
	}

	// A transport failure on the relationship vector DDL fails the attempt
	// instead of latching the fallback. The latch resets to unknown first so
	// the statement is attempted again.
	transportFake := &fakeIndexExecutor{
		introspectResult: func(call int) ([]indexRecord, error) {
			if call == 1 {
				return nil, nil
			}
			return inventoryRecords(testVectorSettings()), nil
		},
		runErr: func(cypher string) error {
			if strings.Contains(cypher, relVectorText) {
				return &fakeNetError{}
			}
			return nil
		},
	}
	h.root.initializer = &falkorIndexInitializer{root: h.root, run: transportFake.run, introspect: transportFake.introspect}
	h.root.mu.Lock()
	h.root.relVectorKnown, h.root.relVectorSupported = false, false
	h.root.mu.Unlock()
	transportKey := h.root.View(strPtr("chat-relvec-transport")).GraphKey()
	if err := h.root.RetryInitialization(t.Context(), transportKey); err == nil {
		t.Fatal("a network failure must fail the attempt, not latch the fallback")
	}
	if state := h.root.Readiness(transportKey).State; state != StateFailed {
		t.Fatalf("state = %s, want failed", state)
	}
}

// The administrative delete-existing rebuild derives its drops from index
// introspection: every reported kind on every reported attribute is dropped
// (the only DROP statements in the package), then the full plan rebuilds
// through the readiness retry entry.
func TestBuildIndicesDeleteExistingUsesIntrospection(t *testing.T) {
	t.Parallel()
	h, fake := newIndexHarness(t)
	existing := []indexRecord{
		{
			label:      "Entity",
			entityType: entityTypeNode,
			types: map[string]any{
				"uuid":           []any{kindNameRange},
				"name":           []any{kindNameRange, kindNameFulltext},
				"name_embedding": []any{kindNameVector},
			},
			options: map[string]any{
				"name_embedding": map[string]any{"dimension": int64(8), "similarityFunction": metricCosine},
			},
		},
		{
			label:      "RELATES_TO",
			entityType: entityTypeRelationship,
			types:      map[string]any{"fact": []any{kindNameFulltext}},
			options:    map[string]any{},
		},
	}
	fake.introspectResult = func(call int) ([]indexRecord, error) {
		if call == 1 {
			return existing, nil
		}
		if call == 2 {
			return nil, nil
		}
		return inventoryRecords(testVectorSettings()), nil
	}

	if err := h.root.BuildIndicesAndConstraints(t.Context(), "chat-rebuild", true); err != nil {
		t.Fatalf("BuildIndicesAndConstraints: %v", err)
	}
	statements := fake.statements()
	wantDrops := []string{
		"DROP FULLTEXT INDEX FOR (n:Entity) ON (n.name)",
		"DROP INDEX ON :Entity(name)",
		"DROP VECTOR INDEX FOR (n:Entity) ON (n.name_embedding)",
		"DROP INDEX ON :Entity(uuid)",
		"DROP FULLTEXT INDEX FOR ()-[e:RELATES_TO]-() ON (e.fact)",
	}
	if len(statements) < len(wantDrops) {
		t.Fatalf("rebuild dispatched %d statements, want at least the %d drops: %v", len(statements), len(wantDrops), statements)
	}
	for i, want := range wantDrops {
		if statements[i] != want {
			t.Fatalf("drop %d = %q, want %q (full sequence: %v)", i, statements[i], want, statements)
		}
	}
	plan := indexPlan(testVectorSettings())
	for i, st := range plan {
		got := statements[len(wantDrops)+i]
		if got != st.Cypher {
			t.Fatalf("rebuild statement %d after the drops = %q, want the plan statement %q", i, got, st.Cypher)
		}
	}
	if state := h.root.Readiness("chat-rebuild").State; state != StateReady {
		t.Fatalf("state = %s, want ready", state)
	}

	// An introspected label the identifier validation rejects blocks the
	// rebuild before any drop is dispatched.
	fake.reset()
	unsafe := []indexRecord{{
		label:      "bad-label!",
		entityType: entityTypeNode,
		types:      map[string]any{"uuid": []any{kindNameRange}},
		options:    map[string]any{},
	}}
	fake.introspectResult = func(int) ([]indexRecord, error) { return unsafe, nil }
	err := h.root.BuildIndicesAndConstraints(t.Context(), "chat-unsafe", true)
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindValidation {
		t.Fatalf("unsafe introspected label must be a Validation rejection, got %v", err)
	}
	for _, cypher := range fake.statements() {
		if strings.Contains(cypher, "DROP") {
			t.Fatalf("unsafe label must block every drop, got %q", cypher)
		}
	}
}

// The administrative rebuild is the recovery path for a failed key: it
// routes through the readiness retry entry, starting a fresh attempt even
// though ordinary operations keep receiving the recorded failure. Without
// delete-existing no drop is ever dispatched, and the fresh attempt runs
// the full idempotent plan even from ready state.
func TestBuildIndicesRecoversFailedKey(t *testing.T) {
	t.Parallel()
	h, fake := newIndexHarness(t)
	view := h.root.View(strPtr("chat-recover"))
	fake.runErr = func(string) error { return errors.New("server rejected everything") }
	if err := view.EnsureReady(t.Context()); err == nil {
		t.Fatal("want the scripted failure")
	}
	// Ordinary first use keeps failing: the failure is sticky.
	if err := view.EnsureReady(t.Context()); err == nil {
		t.Fatal("failure must stay sticky for ordinary operations")
	}

	// installFreshFake replaces the seam with a fresh one whose pre-read
	// reports an empty graph, so the next attempt really dispatches the
	// plan instead of skipping against a satisfied inventory.
	installFreshFake := func() *fakeIndexExecutor {
		fresh := &fakeIndexExecutor{
			introspectResult: func(call int) ([]indexRecord, error) {
				if call == 1 {
					return nil, nil
				}
				return inventoryRecords(testVectorSettings()), nil
			},
		}
		h.root.initializer = &falkorIndexInitializer{root: h.root, run: fresh.run, introspect: fresh.introspect}
		return fresh
	}

	recovered := installFreshFake()
	if err := h.root.BuildIndicesAndConstraints(t.Context(), "chat-recover", false); err != nil {
		t.Fatalf("rebuild must recover the failed key: %v", err)
	}
	if state := h.root.Readiness("chat-recover").State; state != StateReady {
		t.Fatalf("state = %s, want ready", state)
	}
	if got := len(recovered.statements()); got != len(indexPlan(testVectorSettings())) {
		t.Fatalf("recovery attempt dispatched %d statements, want the full plan: %v", got, recovered.statements())
	}
	for _, cypher := range recovered.statements() {
		if strings.Contains(cypher, "DROP") {
			t.Fatalf("delete-existing=false must never drop, got %q", cypher)
		}
	}

	// The retry entry runs a fresh attempt even from ready state, so a
	// repeated rebuild re-issues the idempotent plan.
	again := installFreshFake()
	if err := h.root.BuildIndicesAndConstraints(t.Context(), "chat-recover", false); err != nil {
		t.Fatalf("rebuild of a ready key: %v", err)
	}
	if got := len(again.statements()); got != len(indexPlan(testVectorSettings())) {
		t.Fatalf("rebuild of a ready key dispatched %d statements, want the full plan", got)
	}
}

// fakeNetError satisfies net.Error for the transport classification.
type fakeNetError struct{}

func (e *fakeNetError) Error() string   { return "dial tcp: i/o timeout" }
func (e *fakeNetError) Timeout() bool   { return true }
func (e *fakeNetError) Temporary() bool { return true }
