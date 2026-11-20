package driver

import (
	"context"
	"os"
	"slices"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// repoIntegrationDigest pins the server image the repository round trips
// were verified against (features/graph-pkg/evidence/capability-gate.md).
const repoIntegrationDigest = "sha256:725b74d400124862c9e0f318c56bfb3c55b97cd7f301d9dfe8685980fb3c8195"

// repoTestRoot is the shared integration harness: a real root against the
// env-pinned server, built by New so the real index initializer builds the
// full inventory on each graph key's first use. Cleanup drops every graph
// key the server lists, closes the root and asserts the server ends empty.
func repoTestRoot(t *testing.T) *Root {
	t.Helper()
	addr := os.Getenv("GRAPHMEMORY_TEST_ADDR")
	digest := os.Getenv("GRAPHMEMORY_TEST_DIGEST")
	if addr == "" || digest == "" {
		t.Skipf("skipping pinned-image integration test: set GRAPHMEMORY_TEST_ADDR and GRAPHMEMORY_TEST_DIGEST (the address of a falkordb/falkordb:v4.22.3 container and its image digest) to run it; got addr=%q digest=%q", addr, digest)
	}
	if digest != repoIntegrationDigest {
		t.Skipf("skipping: GRAPHMEMORY_TEST_DIGEST %q does not match the pinned digest %q; run against the pinned image and retry", digest, repoIntegrationDigest)
	}
	root, err := New(Config{
		Addr:            addr,
		VectorDimension: 4,
		Metric:          "cosine",
		ConnectTimeout:  5 * time.Second,
		ReadTimeout:     5 * time.Second,
		WriteTimeout:    5 * time.Second,
		QueryTimeout:    10 * time.Second,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}

	// The container this suite runs against is dedicated to the run, so
	// teardown drops every graph key the server lists (queries auto-create
	// their keys) and verifies the server ends empty.
	t.Cleanup(func() {
		ctx := context.Background()
		client, err := root.control(ctx)
		if err != nil {
			t.Fatalf("cleanup control: %v", err)
		}
		graphs, err := client.ListGraphs()
		if err != nil {
			t.Fatalf("cleanup GRAPH.LIST: %v", err)
		}
		for _, key := range graphs {
			_ = client.SelectGraph(key).Delete()
		}
		graphs, err = client.ListGraphs()
		if err != nil {
			t.Fatalf("cleanup GRAPH.LIST (verify): %v", err)
		}
		if len(graphs) != 0 {
			t.Fatalf("cleanup must leave no graph keys behind, found %v", graphs)
		}
		_ = root.Close()
	})
	return root
}

// The parameter escape corpus round-trips byte-identically for quotes,
// backslashes and newlines; NUL is stripped on the way in and reads back as
// the stripped text. An explicit nil on re-save removes the property.
func TestIntegration_ParameterEscapeCorpusRoundTrip(t *testing.T) {
	root := repoTestRoot(t)
	view := root.View(strPtr("it-escape"))

	corpus := map[string]any{
		"quotes":  `he said "hi" and 'bye'`,
		"slashes": `back\slash\\and//path`,
		"newline": "line one\nline two",
		"nul":     "nul\x00byte",
		"tabs":    "a\tb",
	}
	node := models.EntityNode{
		UUID:          "it-escape-1",
		GroupID:       "it-escape",
		Name:          `weird "name" \n`,
		Summary:       "escape corpus",
		NameEmbedding: []float32{1, 0, 0, 0},
		Labels:        []string{"Person"},
		Attributes:    corpus,
		CreatedAt:     time.Date(2026, 10, 31, 11, 0, 0, 0, time.UTC),
	}
	if err := view.EntityNodes().SaveBatch(t.Context(), []models.EntityNode{node}); err != nil {
		t.Fatalf("SaveBatch: %v", err)
	}
	back, err := view.EntityNodes().GetByUUIDs(t.Context(), []string{node.UUID})
	if err != nil {
		t.Fatalf("GetByUUIDs: %v", err)
	}
	if len(back) != 1 {
		t.Fatalf("expected the saved node back, got %d", len(back))
	}
	attrs := back[0].Attributes
	for key, want := range map[string]string{
		"quotes":  corpus["quotes"].(string),
		"slashes": corpus["slashes"].(string),
		"newline": corpus["newline"].(string),
		"nul":     "nulbyte",
		"tabs":    "a\tb",
	} {
		if got, ok := attrs[key].(string); !ok || got != want {
			t.Fatalf("attribute %q round trip mismatch: got %#v want %#v", key, attrs[key], want)
		}
	}

	// Re-saving with an explicit nil removes the property server-side.
	node.Attributes = map[string]any{"quotes": nil}
	if err := view.EntityNodes().SaveBatch(t.Context(), []models.EntityNode{node}); err != nil {
		t.Fatalf("SaveBatch (removal): %v", err)
	}
	back, err = view.EntityNodes().GetByUUIDs(t.Context(), []string{node.UUID})
	if err != nil {
		t.Fatalf("GetByUUIDs (removal): %v", err)
	}
	if _, present := back[0].Attributes["quotes"]; present {
		t.Fatalf("explicit nil must remove the property, still present: %v", back[0].Attributes)
	}
	// The other keys survive the additive merge.
	if got, ok := back[0].Attributes["slashes"].(string); !ok || got != corpus["slashes"].(string) {
		t.Fatalf("untouched attribute must survive the re-save, got %#v", back[0].Attributes["slashes"])
	}
}

// The empty graph key is a real key: the view with an explicit empty group
// writes and reads through it end to end.
func TestIntegration_EmptyGraphKeyWriteRead(t *testing.T) {
	root := repoTestRoot(t)
	view := root.View(strPtr(""))
	if key := view.GraphKey(); key != "" {
		t.Fatalf("explicit empty group must keep the empty graph key, got %q", key)
	}
	episode := models.EpisodicNode{
		UUID:        "it-empty-ep-1",
		GroupID:     "",
		Name:        "empty key episode",
		Content:     "content on the empty graph key",
		Source:      models.SourceMessage,
		ValidAt:     time.Date(2026, 10, 31, 12, 0, 0, 0, time.UTC),
		CreatedAt:   time.Date(2026, 10, 31, 12, 0, 1, 0, time.UTC),
		EntityEdges: []string{"edge-1"},
	}
	if err := view.Episodes().SaveBatch(t.Context(), []models.EpisodicNode{episode}); err != nil {
		t.Fatalf("SaveBatch on empty graph key: %v", err)
	}
	back, found, err := view.Episodes().findByUUID(t.Context(), episode.UUID)
	if err != nil {
		t.Fatalf("findByUUID on empty graph key: %v", err)
	}
	if !found || back.Content != episode.Content {
		t.Fatalf("empty graph key round trip failed: found=%v content=%q", found, back.Content)
	}
	if !slices.Equal(back.EntityEdges, []string{"edge-1"}) {
		t.Fatalf("entity_edges round trip failed: %v", back.EntityEdges)
	}
}

// Entity saves go through UNWIND with parameter-bound vecf32 embeddings;
// the vector index must see exactly those nodes (a plain-list property is
// silently skipped, which is why the wrap is mandatory).
func TestIntegration_UnwindVecf32VectorIndexReadBack(t *testing.T) {
	root := repoTestRoot(t)
	view := root.View(strPtr("it-vecf32"))

	base := time.Date(2026, 10, 31, 13, 0, 0, 0, time.UTC)
	nodes := []models.EntityNode{
		{
			UUID: "vec-a", GroupID: "it-vecf32", Name: "alpha", Summary: "s",
			NameEmbedding: []float32{1, 0, 0, 0}, Labels: []string{"Person"},
			CreatedAt: base,
		},
		{
			UUID: "vec-b", GroupID: "it-vecf32", Name: "beta", Summary: "s",
			NameEmbedding: []float32{0, 1, 0, 0}, Labels: []string{"Person"},
			CreatedAt: base,
		},
	}
	if err := view.EntityNodes().SaveBatch(t.Context(), nodes); err != nil {
		t.Fatalf("SaveBatch: %v", err)
	}
	rows, err := execStatement(t.Context(), view, clientExecutor{root: root}, "vector-readback",
		"CALL db.idx.vector.queryNodes('Entity', 'name_embedding', 10, vecf32([1.0, 0.0, 0.0, 0.0])) YIELD node, score RETURN node.uuid AS uuid, score AS score", nil)
	if err != nil {
		t.Fatalf("vector index read-back: %v", err)
	}
	if len(rows) < 1 {
		t.Fatal("vector index returned nothing; the UNWIND+vecf32 write is not index-visible")
	}
	if rows[0]["uuid"] != "vec-a" {
		t.Fatalf("nearest node must be vec-a (identical vector, distance 0), got %v", rows[0])
	}
	found := false
	for _, row := range rows {
		if row["uuid"] == "vec-b" {
			found = true
		}
	}
	if !found {
		t.Fatal("vec-b must also be index-visible; only plain-list writes are skipped")
	}
}
