package driver

import (
	"context"
	"errors"
	"os"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// TestIntegration_IndexBuildTwiceAndRebuild exercises the real index layer
// against the pinned server: the full inventory builds through the real
// dispatch path, a second build is idempotent, a pre-existing wrong-
// dimension vector index fails initialization explicitly with the
// incompatible classification, and the administrative delete-existing
// rebuild drops the offending index and recovers the key. The empty graph
// key is covered as its own case. Server behavior evidence:
// features/graph-pkg/evidence/capability-gate.md.
func TestIntegration_IndexBuildTwiceAndRebuild(t *testing.T) {
	addr := os.Getenv(envTestAddr)
	digest := os.Getenv(envTestDigest)
	if addr == "" || digest == "" {
		t.Skipf("needs %s and %s pointing at a pinned-image server (see features/graph-pkg/evidence/capability-gate.md); got addr=%q digest=%q",
			envTestAddr, envTestDigest, addr, digest)
	}
	if digest != pinnedImageDigest {
		t.Skipf("server digest %q is not the pinned %s; refusing to run against an unpinned server", digest, pinnedImageDigest)
	}

	root, err := New(Config{
		Addr:            addr,
		VectorDimension: 8,
		Metric:          metricCosine,
		ConnectTimeout:  2 * time.Second,
		ReadTimeout:     5 * time.Second,
		WriteTimeout:    5 * time.Second,
		QueryTimeout:    5 * time.Second,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	groups := []string{"idx012", "idx012-wrong", ""}
	t.Cleanup(func() {
		for _, group := range groups {
			if err := root.DeleteGroup(context.WithoutCancel(t.Context()), group); err != nil {
				t.Errorf("cleanup DeleteGroup(%q): %v", group, err)
			}
		}
		if err := root.Close(); err != nil {
			t.Errorf("Close: %v", err)
		}
	})

	// First build: the real DDL path creates the whole inventory.
	view := root.View(strPtr("idx012"))
	if err := view.EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}
	if !root.RelationshipVectorSupported() {
		t.Fatal("the pinned image supports relationship vector indexing, so the support flag must be set")
	}
	client, err := root.control(t.Context())
	if err != nil {
		t.Fatalf("control: %v", err)
	}
	rows := mustIntrospect(t, root, "idx012")
	for _, tc := range []struct {
		label, entityType, attr, kind string
	}{
		{"Entity", entityTypeNode, "uuid", kindNameRange},
		{"Entity", entityTypeNode, "name_embedding", kindNameVector},
		{"Community", entityTypeNode, "name_embedding", kindNameVector},
		{"RELATES_TO", entityTypeRelationship, "fact", kindNameFulltext},
		{"RELATES_TO", entityTypeRelationship, "fact_embedding", kindNameVector},
		{"NEXT_EPISODE", entityTypeRelationship, "group_id", kindNameRange},
	} {
		if !indexReported(rows, tc.label, tc.entityType, tc.attr, tc.kind) {
			t.Errorf("index %s on %s %s.%s missing after the build", tc.kind, tc.entityType, tc.label, tc.attr)
		}
	}
	dim, metric, found := vectorOptions(rows, ddlStatement{
		Kind: kindVector, Label: "Entity", EntityType: entityTypeNode, Attrs: []string{"name_embedding"},
	})
	if !found || dim != 8 || !strings.EqualFold(metric, metricCosine) {
		t.Fatalf("entity vector index reports dimension %d metric %q found=%v, want 8/cosine", dim, metric, found)
	}

	// Second build: idempotent through the administrative entry, which
	// always routes through the retry path.
	if err := root.BuildIndicesAndConstraints(t.Context(), "idx012", false); err != nil {
		t.Fatalf("second build must be idempotent: %v", err)
	}
	if state := root.Readiness("idx012").State; state != StateReady {
		t.Fatalf("state after the second build = %s, want ready", state)
	}

	// A delete-existing rebuild of the fully built key drops and recreates
	// the whole inventory, exercising every drop form (node and
	// relationship, range, fulltext and vector) against the live server.
	if err := root.BuildIndicesAndConstraints(t.Context(), "idx012", true); err != nil {
		t.Fatalf("delete-existing rebuild of the full inventory: %v", err)
	}
	rebuiltFull := mustIntrospect(t, root, "idx012")
	for _, tc := range []struct {
		label, entityType, attr, kind string
	}{
		{"Entity", entityTypeNode, "uuid", kindNameRange},
		{"Entity", entityTypeNode, "name_embedding", kindNameVector},
		{"RELATES_TO", entityTypeRelationship, "fact", kindNameFulltext},
		{"RELATES_TO", entityTypeRelationship, "fact_embedding", kindNameVector},
		{"HAS_MEMBER", entityTypeRelationship, "uuid", kindNameRange},
	} {
		if !indexReported(rebuiltFull, tc.label, tc.entityType, tc.attr, tc.kind) {
			t.Errorf("index %s on %s %s.%s missing after the full rebuild", tc.kind, tc.entityType, tc.label, tc.attr)
		}
	}

	// A pre-existing wrong-dimension vector index fails initialization
	// explicitly, before any DDL, and is never dropped silently.
	if _, err := client.SelectGraph("idx012-wrong").Query(
		"CREATE VECTOR INDEX FOR (n:Entity) ON (n.name_embedding) OPTIONS {dimension: 4, similarityFunction: 'cosine'}",
		nil, nil); err != nil {
		t.Fatalf("pre-creating the wrong-dimension index: %v", err)
	}
	wrong := root.View(strPtr("idx012-wrong"))
	initErr := wrong.EnsureReady(t.Context())
	if initErr == nil {
		t.Fatal("wrong-dimension vector index must fail initialization")
	}
	ge, ok := errors.AsType[*grapherr.Error](initErr)
	if !ok || ge.Kind != grapherr.KindReadiness {
		t.Fatalf("failure must be Readiness-kind, got %v", initErr)
	}
	if !strings.Contains(ge.Detail, "entity_name_embedding=incompatible") {
		t.Fatalf("failure must carry the per-index detail, got %q", ge.Detail)
	}
	if snap := root.Readiness("idx012-wrong"); snap.Indexes["entity_name_embedding"] != IndexIncompatible {
		t.Fatalf("snapshot index state = %v, want incompatible", snap.Indexes["entity_name_embedding"])
	}
	if !indexReported(mustIntrospect(t, root, "idx012-wrong"), "Entity", entityTypeNode, "name_embedding", kindNameVector) {
		t.Fatal("the incompatible index must still exist: it is never dropped implicitly")
	}

	// The administrative delete-existing rebuild drops the incompatible
	// index (the drop forms for range, fulltext and vector indexes are
	// exercised here against the live server) and recovers the key.
	if err := root.BuildIndicesAndConstraints(t.Context(), "idx012-wrong", true); err != nil {
		t.Fatalf("delete-existing rebuild must recover the wrong-dimension key: %v", err)
	}
	if state := root.Readiness("idx012-wrong").State; state != StateReady {
		t.Fatalf("state after the rebuild = %s, want ready", state)
	}
	rebuilt := mustIntrospect(t, root, "idx012-wrong")
	if dim, _, _ := vectorOptions(rebuilt, ddlStatement{
		Kind: kindVector, Label: "Entity", EntityType: entityTypeNode, Attrs: []string{"name_embedding"},
	}); dim != 8 {
		t.Fatalf("rebuilt entity vector index reports dimension %d, want 8", dim)
	}

	// The empty graph key builds its inventory exactly like any other key.
	empty := root.View(strPtr(""))
	if err := empty.EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady on the empty graph key: %v", err)
	}
	if !indexReported(mustIntrospect(t, root, ""), "Entity", entityTypeNode, "name_embedding", kindNameVector) {
		t.Fatal("the empty graph key must carry the vector inventory")
	}
}

func mustIntrospect(t *testing.T, root *Root, key string) []indexRecord {
	t.Helper()
	client, err := root.control(t.Context())
	if err != nil {
		t.Fatalf("control for introspecting graph key %q: %v", key, err)
	}
	rows, err := listGraphIndexes(t.Context(), client, key, root.queryOptions())
	if err != nil {
		t.Fatalf("introspecting graph key %q: %v", key, err)
	}
	return rows
}

// indexReported checks one attribute's kind on the introspection rows.
func indexReported(rows []indexRecord, label, entityType, attr, kind string) bool {
	rec := findRecord(rows, label, entityType)
	return rec != nil && attrHasKind(*rec, attr, kind)
}
