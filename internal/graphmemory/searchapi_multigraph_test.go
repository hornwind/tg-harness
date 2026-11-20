package graphmemory

import (
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// newSearchAPIMemory builds a GraphMemory over a lazy, never-connected
// root: the search path performs no I/O until a statement dispatches, so
// view resolution and dependency construction are observable without a
// server (any dispatch would surface as a connection failure).
func newSearchAPIMemory(t *testing.T, groupID string) *GraphMemory {
	t.Helper()
	root, err := driver.New(driver.Config{
		Addr:            "unused-local",
		VectorDimension: 4,
		Metric:          "cosine",
		ConnectTimeout:  time.Second,
		ReadTimeout:     time.Second,
		WriteTimeout:    time.Second,
		QueryTimeout:    time.Second,
	})
	if err != nil {
		t.Fatalf("driver.New: %v", err)
	}
	t.Cleanup(func() { _ = root.Close() })
	g, err := New(falkorStorageFor(root), &scriptedLLM{}, &fakeEmbedder{}, nil, Config{GroupID: groupID})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	return g
}

// falkorRoot returns the lazy root behind one of these test memories, the
// authority the storage boundary maps a search scope through.
func falkorRoot(g *GraphMemory) *driver.Root {
	return g.storage.(*falkorStorage).root
}

// The search group scope resolves each graph the way group routing
// requires: nil is the no-filter scope on the CONFIGURED group's graph,
// "_" names the DEFAULT graph's group even when the configured group
// differs, and any other group is its own graph key. Dependencies
// construct over every resolved view without dispatching.
func TestSearchGroupScopeViewRouting(t *testing.T) {
	t.Parallel()
	defaultConfigured := newSearchAPIMemory(t, "")
	groupConfigured := newSearchAPIMemory(t, "c")

	// The storage boundary resolves a search scope through the same view
	// constructor asserted here, so pinning the resolved graph key pins the
	// routing; the dependency construction proves the scope assembles.
	assertKey := func(g *GraphMemory, groupID *string, want string) {
		t.Helper()
		group, err := g.resolveGroup(groupID)
		if err != nil {
			t.Fatalf("scope %v: %v", groupID, err)
		}
		if key := falkorRoot(g).View(group).GraphKey(); key != want {
			t.Fatalf("scope %v resolved graph key %q, want %q", groupID, key, want)
		}
		if _, err := g.searchGroupDeps(groupID); err != nil {
			t.Fatalf("deps for scope %v: %v", groupID, err)
		}
	}

	// The no-filter scope follows the CONFIGURATION: the default graph
	// when unset, the configured group's own key otherwise.
	assertKey(defaultConfigured, nil, "default_db")
	assertKey(groupConfigured, nil, "c")
	// "_" always names the default graph, never the configured group.
	assertKey(defaultConfigured, strPtr("_"), "default_db")
	assertKey(groupConfigured, strPtr("_"), "default_db")
	// Every other group is its own graph key.
	assertKey(defaultConfigured, strPtr("a"), "a")
	assertKey(groupConfigured, strPtr("a"), "a")
}

// The public search wires the multigraph entry end to end: a blank query
// short-circuits every per-group run, so the no-filter scopes and a
// fan-out over requested groups all return empty results WITHOUT ever
// dispatching - on the never-connected root, any dispatch would fail the
// call instead.
func TestSearchMultigraphWiringBlankQuery(t *testing.T) {
	t.Parallel()
	g := newSearchAPIMemory(t, "")
	for name, groupIDs := range map[string][]string{
		"no-filter": nil,
		"singleton": {""},
		"multi":     {"a", "b"},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			results, err := g.Search(t.Context(), search.SearchInput{
				Query:    "   ",
				GroupIDs: groupIDs,
				Recipe:   &search.NodeHybridRRF,
			})
			if err != nil {
				t.Fatalf("Search: %v", err)
			}
			if len(results.Nodes) != 0 || len(results.Edges) != 0 {
				t.Fatalf("blank query returned %+v, want empty results", results.Nodes)
			}
		})
	}
}
