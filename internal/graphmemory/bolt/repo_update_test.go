package bolt

import (
	"errors"
	"fmt"
	"reflect"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// entityFor builds the update input of one entity node of a partition.
func entityFor(uuid, group string, attributes models.Attributes) models.EntityNode {
	return models.EntityNode{
		UUID:          uuid,
		GroupID:       group,
		Name:          fmt.Sprintf("name-of-%s", uuid),
		Attributes:    attributes,
		NameEmbedding: testVector(1024, 0.5),
		CreatedAt:     testTime(),
	}
}

// edgeFor builds the update input of one fact edge of a partition.
func edgeFor(uuid, source, target string, expiredAt *time.Time) models.EntityEdge {
	return models.EntityEdge{
		UUID:           uuid,
		GroupID:        "g1",
		SourceNodeUUID: source,
		TargetNodeUUID: target,
		Fact:           fmt.Sprintf("fact-of-%s", uuid),
		FactEmbedding:  testVector(1024, 0.25),
		CreatedAt:      testTime(),
		ExpiredAt:      expiredAt,
	}
}

func TestMergeNodeAttributesSemantics(t *testing.T) {
	tests := []struct {
		name     string
		stored   models.Attributes
		incoming models.Attributes
		want     models.Attributes
		wantErr  []string
	}{
		{
			name:     "omitted stored keys keep their values",
			stored:   models.Attributes{"keep": "stored"},
			incoming: models.Attributes{"fresh": "new"},
			want:     models.Attributes{"keep": "stored", "fresh": "new"},
		},
		{
			name:     "a repeated scalar takes the incoming value",
			stored:   models.Attributes{"score": int64(1)},
			incoming: models.Attributes{"score": int64(2)},
			want:     models.Attributes{"score": int64(2)},
		},
		{
			name:     "an explicit nil removes the stored property",
			stored:   models.Attributes{"gone": "value", "kept": "value"},
			incoming: models.Attributes{"gone": nil},
			want:     models.Attributes{"kept": "value"},
		},
		{
			name:     "arrays union by element kind",
			stored:   models.Attributes{"tags": []string{"a"}},
			incoming: models.Attributes{"tags": []string{"b", "a"}},
			want:     models.Attributes{"tags": []string{"a", "b"}},
		},
		{
			name:     "a base key collision is skipped, never rejected",
			stored:   models.Attributes{},
			incoming: models.Attributes{"name": "shadow", "tag": "kept"},
			want:     models.Attributes{"tag": "kept"},
		},
		{
			name:     "a cross-kind array union fails before any write",
			stored:   models.Attributes{"tags": []string{"a"}},
			incoming: models.Attributes{"tags": []int64{1}},
			wantErr:  []string{"do not agree on one scalar array element kind", "nothing was written"},
		},
	}
	for _, test := range tests {
		t.Run(test.name, func(t *testing.T) {
			h := newGraphHarness(t)
			h.fake.seedNode("n1", "g1", []string{string(kindEntityNode)}, test.stored)
			err := h.store.MergeNodeAttributes(t.Context(), new("g1"), entityFor("n1", "g1", test.incoming))
			if len(test.wantErr) > 0 {
				assertRefused(t, err, test.wantErr...)
				assertNoMutation(t, h.fake)
				if mutations := h.fake.mutatingDispatchCount(); mutations != 0 {
					t.Fatalf("the rejected merge dispatched %d mutating statement(s)", mutations)
				}
				stored, readErr := h.store.GetEntityNodeByUUID(t.Context(), "g1", "n1")
				if readErr != nil {
					t.Fatalf("reading the untouched node: %v", readErr)
				}
				if !reflect.DeepEqual(stored.Attributes, test.stored) {
					t.Fatalf("stored attributes = %v, want the untouched %v", stored.Attributes, test.stored)
				}
				return
			}
			if err != nil {
				t.Fatalf("MergeNodeAttributes: %v", err)
			}
			if writes := h.fake.writeCount(); writes != 1 {
				t.Fatalf("want exactly one save statement, saw %d", writes)
			}
			node, err := h.store.GetEntityNodeByUUID(t.Context(), "g1", "n1")
			if err != nil {
				t.Fatalf("reading the merged node: %v", err)
			}
			if !reflect.DeepEqual(node.Attributes, test.want) {
				t.Fatalf("merged attributes = %v, want %v", node.Attributes, test.want)
			}
			if node.Name != "name-of-n1" {
				t.Fatalf("the base name field = %q: a base-key attribute must not shadow it", node.Name)
			}
		})
	}
}

func TestMergeNodeAttributesRejectsReservedLabelsPreDispatch(t *testing.T) {
	h := newGraphHarness(t)
	h.fake.seedNode("n1", "g1", []string{string(kindEntityNode)}, nil)
	node := entityFor("n1", "g1", nil)
	node.Labels = []string{"Episodic"}

	err := h.store.MergeNodeAttributes(t.Context(), new("g1"), node)
	assertRefused(t, err, "Episodic", "nothing was written")
	if dispatches := h.fake.dispatchCount(); dispatches != 0 {
		t.Fatalf("the rejected update dispatched %d statement(s)", dispatches)
	}
}

func TestMergeNodeAttributesCreatesMissingNode(t *testing.T) {
	h := newGraphHarness(t)
	err := h.store.MergeNodeAttributes(t.Context(), new("g1"), entityFor("fresh", "g1", models.Attributes{"tag": "value"}))
	if err != nil {
		t.Fatalf("MergeNodeAttributes: %v", err)
	}
	node, err := h.store.GetEntityNodeByUUID(t.Context(), "g1", "fresh")
	if err != nil {
		t.Fatalf("reading the created node: %v", err)
	}
	if node.Name != "name-of-fresh" || !reflect.DeepEqual(node.Attributes, models.Attributes{"tag": "value"}) {
		t.Fatalf("created node = %+v", node)
	}
}

func TestMergeNodeAttributesRejectsScopeMismatch(t *testing.T) {
	h := newGraphHarness(t)
	node := entityFor("n1", "g2", nil)
	err := h.store.MergeNodeAttributes(t.Context(), new("g1"), node)
	assertRefused(t, err, `"g2"`, `"g1"`, "nothing was written")
	if dispatches := h.fake.dispatchCount(); dispatches != 0 {
		t.Fatalf("the rejected update dispatched %d statement(s)", dispatches)
	}
}

func TestMergeNodeAttributesRMWProtected(t *testing.T) {
	h := newGraphHarness(t)
	h.fake.seedNode("n1", "g1", []string{string(kindEntityNode)}, models.Attributes{"tags": []string{}})
	if err := h.store.MergeNodeAttributes(t.Context(), new("g1"), entityFor("n1", "g1", models.Attributes{"tags": []string{}})); err != nil {
		t.Fatalf("seeding the array: %v", err)
	}

	tags := []string{"left", "right"}
	errs := make([]error, len(tags))
	var wg sync.WaitGroup
	for i, tag := range tags {
		wg.Go(func() {
			errs[i] = h.store.MergeNodeAttributes(t.Context(), new("g1"), entityFor("n1", "g1", models.Attributes{"tags": []string{tag}}))
		})
	}
	wg.Wait()
	for i, err := range errs {
		if err != nil {
			t.Fatalf("concurrent merge %d: %v", i, err)
		}
	}
	node, err := h.store.GetEntityNodeByUUID(t.Context(), "g1", "n1")
	if err != nil {
		t.Fatalf("reading the merged node: %v", err)
	}
	stored := stringElements(node.Attributes["tags"])
	slices.Sort(stored)
	if !slices.Equal(stored, tags) {
		t.Fatalf("stored tags = %v, want %v: a concurrent union was lost", stored, tags)
	}
}

func TestMergeAndDeleteStaySerial(t *testing.T) {
	h := newGraphHarness(t)
	h.fake.seedNode("n1", "g1", []string{string(kindEntityNode)}, models.Attributes{"tag": "stored"})

	var wg sync.WaitGroup
	var mergeErr, deleteErr error
	wg.Go(func() {
		mergeErr = h.store.MergeNodeAttributes(t.Context(), new("g1"), entityFor("n1", "g1", models.Attributes{"tag": "merged"}))
	})
	wg.Go(func() {
		deleteErr = h.store.DeleteEntityNodes(t.Context(), new("g1"), []string{"n1"})
	})
	wg.Wait()
	if mergeErr != nil {
		t.Fatalf("concurrent merge: %v", mergeErr)
	}
	if deleteErr != nil {
		t.Fatalf("concurrent delete: %v", deleteErr)
	}
	node, err := h.store.GetEntityNodeByUUID(t.Context(), "g1", "n1")
	if errors.Is(err, grapherr.ErrNotFound) {
		// The delete ran last: the node is gone, which is the serial outcome.
		return
	}
	if err != nil {
		t.Fatalf("reading the surviving node: %v", err)
	}
	if !reflect.DeepEqual(node.Attributes, models.Attributes{"tag": "merged"}) {
		t.Fatalf("surviving attributes = %v, want the complete merged set: a torn write was observed", node.Attributes)
	}
}

func TestSaveInvalidatedEdgesPartialOutcome(t *testing.T) {
	h := newGraphHarness(t)
	first := h.seedEntity("a", "g1")
	second := h.seedEntity("b", "g1")
	third := h.seedEntity("c", "g1")
	h.fake.seedRel("e1", "RELATES_TO", new("g1"), first, second)
	h.fake.seedRel("e2", "RELATES_TO", new("g1"), first, third)
	h.fake.seedRel("e3", "RELATES_TO", new("g1"), second, third)

	expired := testTime()
	edges := []models.EntityEdge{
		edgeFor("e1", "a", "b", &expired),
		edgeFor("e2", "a", "c", &expired),
		edgeFor("e3", "b", "c", &expired),
	}
	h.fake.failMutatingAt = 2

	err := h.store.SaveInvalidatedEdges(t.Context(), new("g1"), edges)
	if err == nil {
		t.Fatal("want a partial-outcome failure, got nil")
	}
	for _, fragment := range []string{"1 of 3 edge updates were acknowledged", "nothing is rolled back"} {
		if !strings.Contains(err.Error(), fragment) {
			t.Fatalf("the failure does not state the partial outcome (%q): %v", fragment, err)
		}
	}
	typed, ok := errors.AsType[*grapherr.Error](err)
	if !ok || typed.Kind != grapherr.KindQuery {
		t.Fatalf("want the classifier of the transport failure, got %T: %v", err, err)
	}

	wantExpired := utils.FormatPythonISO(expired)
	if got := h.fake.findFactRel("e1", "g1").props["expired_at"]; got != wantExpired {
		t.Fatalf("the acknowledged save did not land: expired_at = %v, want %v", got, wantExpired)
	}
	if got := h.fake.findFactRel("e3", "g1").props["expired_at"]; got != nil {
		t.Fatalf("the untried edge was written: expired_at = %v", got)
	}
}

func TestSaveInvalidatedEdgesRejectsMalformedBatchBeforeDispatch(t *testing.T) {
	h := newGraphHarness(t)
	h.seedEntity("a", "g1")
	expired := testTime()
	edges := []models.EntityEdge{
		edgeFor("e1", "a", "a", &expired),
		edgeFor("e2", "a", "", &expired),
	}
	err := h.store.SaveInvalidatedEdges(t.Context(), new("g1"), edges)
	assertRefused(t, err, "target node UUID is empty", "nothing was written")
	if dispatches := h.fake.dispatchCount(); dispatches != 0 {
		t.Fatalf("the rejected batch dispatched %d statement(s)", dispatches)
	}
}

// stringElements reads an attribute array as strings whatever typed or widened
// shape the decode produced.
func stringElements(value any) []string {
	switch typed := value.(type) {
	case []string:
		return slices.Clone(typed)
	case []any:
		out := make([]string, 0, len(typed))
		for _, element := range typed {
			if text, ok := element.(string); ok {
				out = append(out, text)
			}
		}
		return out
	default:
		return nil
	}
}
