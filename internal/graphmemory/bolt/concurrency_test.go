package bolt

import (
	"context"
	"fmt"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// saveWorkers is the number of concurrent savers of one identity.
const saveWorkers = 8

// overlapDeadline bounds a held statement: a store that serializes distinct
// identities fails the overlap assertion quickly instead of hanging the test.
const overlapDeadline = 5 * time.Second

// overlapGate holds the statements it admits until two of them are in flight at
// the same time. The recorded high-water mark is then evidence of genuine
// concurrency rather than of scheduler luck.
type overlapGate struct {
	mu      sync.Mutex
	arrived int
	open    chan struct{}
	opened  bool
}

func newOverlapGate() *overlapGate {
	return &overlapGate{open: make(chan struct{})}
}

func (g *overlapGate) hold() {
	g.mu.Lock()
	g.arrived++
	if g.arrived >= 2 && !g.opened {
		g.opened = true
		close(g.open)
	}
	g.mu.Unlock()
	select {
	case <-g.open:
	case <-time.After(overlapDeadline):
	}
}

// releasedSavers starts n goroutines behind one channel-close barrier and
// collects their errors.
func releasedSavers(n int, save func(index int) error) []error {
	release := make(chan struct{})
	errs := make(chan error, n)
	var wg sync.WaitGroup
	for i := range n {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-release
			errs <- save(i)
		}()
	}
	close(release)
	wg.Wait()
	close(errs)

	out := make([]error, 0, n)
	for err := range errs {
		out = append(out, err)
	}
	return out
}

// mustAllSucceed fails the test on the first collected save error.
func mustAllSucceed(t *testing.T, errs []error) {
	t.Helper()
	for _, err := range errs {
		if err != nil {
			t.Fatalf("a concurrent save failed: %v", err)
		}
	}
}

// tagSet indexes the elements of a stored string array.
func tagSet(t *testing.T, value any) map[string]bool {
	t.Helper()
	tags, ok := value.([]string)
	if !ok {
		t.Fatalf("stored tags are %T, want []string", value)
	}
	set := make(map[string]bool, len(tags))
	for _, tag := range tags {
		set[tag] = true
	}
	return set
}

func TestSameKeySaveUnionNoLoss(t *testing.T) {
	ctx := context.Background()

	t.Run("entity node", func(t *testing.T) {
		state := newGraphState()
		h := newNodeHarness(t)
		h.fake.respond = state.respond
		key := nodeKey{kind: kindEntityNode, groupID: "g1", uuid: "n1"}

		dim := testConfig().VectorDimension
		seed := models.EntityNode{
			UUID:          key.uuid,
			GroupID:       key.groupID,
			Name:          "alpha",
			NameEmbedding: testVector(dim, 0.5),
			CreatedAt:     testTime(),
			Attributes:    models.Attributes{"tags": []string{"stored"}},
		}
		if err := h.store.SaveEntityNode(ctx, seed); err != nil {
			t.Fatalf("seeding the stored element: %v", err)
		}

		errs := releasedSavers(saveWorkers, func(index int) error {
			node := models.EntityNode{
				UUID:          key.uuid,
				GroupID:       key.groupID,
				Name:          "alpha",
				NameEmbedding: testVector(dim, 0.5),
				CreatedAt:     testTime(),
				Attributes:    models.Attributes{"tags": []string{workerTag(index)}},
			}
			return h.store.SaveEntityNodeBatch(ctx, []models.EntityNode{node})
		})
		mustAllSucceed(t, errs)

		props, ok := state.nodeProps(key)
		if !ok {
			t.Fatal("the concurrent saves stored no node")
		}
		assertUnionHoldsEverySide(t, props["tags"])
	})

	t.Run("entity edge", func(t *testing.T) {
		state := newGraphState()
		for _, uuid := range []string{"s1", "t1"} {
			state.addNode(nodeKey{kind: kindEntityNode, groupID: "g1", uuid: uuid})
		}
		h := newNodeHarness(t)
		h.fake.respond = state.respond
		key := relKey{kind: relRelatesTo, groupID: "g1", uuid: "r1"}

		seed := entityEdgeBuilder("r1", "s1", "t1")
		seed.Attributes = models.Attributes{"tags": []string{"stored"}}
		if err := h.store.SaveEntityEdgeBatch(ctx, []models.EntityEdge{seed}); err != nil {
			t.Fatalf("seeding the stored element: %v", err)
		}

		errs := releasedSavers(saveWorkers, func(index int) error {
			edge := entityEdgeBuilder("r1", "s1", "t1")
			edge.Attributes = models.Attributes{"tags": []string{workerTag(index)}}
			return h.store.SaveEntityEdgeBatch(ctx, []models.EntityEdge{edge})
		})
		mustAllSucceed(t, errs)

		props, ok := state.relProps(key)
		if !ok {
			t.Fatal("the concurrent saves stored no relationship")
		}
		assertUnionHoldsEverySide(t, props["tags"])
	})
}

// workerTag names the array element one concurrent saver contributes.
func workerTag(index int) string {
	return fmt.Sprintf("worker-%d", index)
}

// assertUnionHoldsEverySide proves the guard closed the load/merge/write window:
// the stored element and every saver's element survived.
func assertUnionHoldsEverySide(t *testing.T, value any) {
	t.Helper()
	set := tagSet(t, value)
	if !set["stored"] {
		t.Fatalf("the stored element was lost: %v", set)
	}
	for i := range saveWorkers {
		if !set[workerTag(i)] {
			t.Fatalf("the element %q of saver %d was lost: %v", workerTag(i), i, set)
		}
	}
	if len(set) != saveWorkers+1 {
		t.Fatalf("the merged set has %d elements, want %d: %v", len(set), saveWorkers+1, set)
	}
}

func TestDistinctKeysOverlap(t *testing.T) {
	ctx := context.Background()
	state := newGraphState()
	gate := newOverlapGate()
	state.hold = gate.hold
	for i := range saveWorkers {
		state.addNode(nodeKey{kind: kindEntityNode, groupID: "g1", uuid: distinctUUID(i)})
	}
	h := newNodeHarness(t)
	h.fake.respond = state.respond

	errs := releasedSavers(saveWorkers, func(index int) error {
		node := models.EntityNode{
			UUID:          distinctUUID(index),
			GroupID:       "g1",
			Name:          "alpha",
			CreatedAt:     testTime(),
			NameEmbedding: testVector(testConfig().VectorDimension, 0.5),
		}
		return h.store.SaveEntityNodeBatch(ctx, []models.EntityNode{node})
	})
	mustAllSucceed(t, errs)

	peak := h.fake.peak.Load()
	t.Logf("statement-boundary high-water mark = %d", peak)
	if peak < 2 {
		t.Fatalf("statement-boundary high-water mark = %d, want at least 2: distinct identities must not be serialized", peak)
	}
	if writes := len(h.fake.writes()); writes != saveWorkers {
		t.Fatalf("recorded %d writes, want one per saver", writes)
	}
}

// distinctUUID names the identity of one distinct-key saver.
func distinctUUID(index int) string {
	return fmt.Sprintf("node-%d", index)
}
