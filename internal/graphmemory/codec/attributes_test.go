package codec

import (
	"errors"
	"maps"
	"reflect"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

func assertMergeValidationError(t *testing.T, err error, want string) {
	t.Helper()
	if err == nil {
		t.Fatalf("the merge must be rejected, want an error containing %q", want)
	}
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok {
		t.Fatalf("%v is not a *grapherr.Error", err)
	}
	if ge.Kind != grapherr.KindValidation {
		t.Errorf("%v has kind %v, want KindValidation", err, ge.Kind)
	}
	if !strings.Contains(err.Error(), want) {
		t.Errorf("the error does not contain %q: %v", want, err)
	}
}

func TestMergeAdditiveSemantics(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name     string
		existing models.Attributes
		incoming models.Attributes
		want     models.Attributes
	}{
		{
			name:     "omitted key is preserved",
			existing: models.Attributes{"kept": "stored"},
			incoming: models.Attributes{},
			want:     models.Attributes{"kept": "stored"},
		},
		{
			name:     "scalar replacement takes the incoming value",
			existing: models.Attributes{"score": int64(1)},
			incoming: models.Attributes{"score": int64(2)},
			want:     models.Attributes{"score": int64(2)},
		},
		{
			name:     "explicit nil removes the stored property",
			existing: models.Attributes{"drop": int64(1), "keep": int64(2)},
			incoming: models.Attributes{"drop": nil},
			want:     models.Attributes{"keep": int64(2)},
		},
		{
			name:     "new key is added",
			existing: models.Attributes{"old": "a"},
			incoming: models.Attributes{"fresh": []string{"x"}},
			want:     models.Attributes{"old": "a", "fresh": []string{"x"}},
		},
		{
			name:     "base key collision is dropped",
			existing: models.Attributes{"old": "a"},
			incoming: models.Attributes{"name": "shadow attempt"},
			want:     models.Attributes{"old": "a"},
		},
		{
			name:     "array union keeps stored order then unseen incoming",
			existing: models.Attributes{"tags": []string{"a", "b"}},
			incoming: models.Attributes{"tags": []string{"b", "c"}},
			want:     models.Attributes{"tags": []string{"a", "b", "c"}},
		},
		{
			name:     "incoming duplicate is deduped once appended",
			existing: models.Attributes{"tags": []int64{1}},
			incoming: models.Attributes{"tags": []int64{2, 2}},
			want:     models.Attributes{"tags": []int64{1, 2}},
		},
		{
			name:     "stored nil value is dropped",
			existing: models.Attributes{"ghost": nil},
			incoming: models.Attributes{"real": int64(1)},
			want:     models.Attributes{"real": int64(1)},
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			existingBefore := cloneAttributes(c.existing)
			incomingBefore := cloneAttributes(c.incoming)
			got, err := MergeAdditive(c.existing, c.incoming, NodeBaseKeys, "entity node")
			if err != nil {
				t.Fatalf("MergeAdditive failed: %v", err)
			}
			if !reflect.DeepEqual(got, c.want) {
				t.Fatalf("MergeAdditive = %#v, want %#v", got, c.want)
			}
			if !reflect.DeepEqual(c.existing, existingBefore) {
				t.Errorf("the existing map was mutated: %#v, want %#v", c.existing, existingBefore)
			}
			if !reflect.DeepEqual(c.incoming, incomingBefore) {
				t.Errorf("the incoming map was mutated: %#v, want %#v", c.incoming, incomingBefore)
			}
		})
	}
}

func TestMergeAdditiveRejectsCrossKind(t *testing.T) {
	t.Parallel()
	cases := []struct {
		name     string
		existing models.Attributes
		incoming models.Attributes
	}{
		{
			name:     "integer over stored floating",
			existing: models.Attributes{"rank": []float64{1.5}},
			incoming: models.Attributes{"rank": []int64{1}},
		},
		{
			name:     "floating over stored integer",
			existing: models.Attributes{"rank": []int64{1}},
			incoming: models.Attributes{"rank": []float64{1.5}},
		},
	}
	for _, c := range cases {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			got, err := MergeAdditive(c.existing, c.incoming, NodeBaseKeys, "entity node")
			if got != nil {
				t.Errorf("a rejected merge must return no map, got %#v", got)
			}
			assertMergeValidationError(t, err, `"rank"`)
		})
	}
}

func TestMergeAdditiveEmptyArrays(t *testing.T) {
	t.Parallel()
	got, err := MergeAdditive(
		models.Attributes{"tags": []any{}},
		models.Attributes{"tags": []string{"new"}},
		NodeBaseKeys, "entity node",
	)
	if err != nil {
		t.Fatalf("a decoded empty array must accept any typed incoming array: %v", err)
	}
	if want := []string{"new"}; !reflect.DeepEqual(got["tags"], want) {
		t.Errorf("tags = %#v, want %#v", got["tags"], want)
	}

	got, err = MergeAdditive(
		models.Attributes{"tags": []string{"a"}},
		models.Attributes{"tags": []any{}},
		NodeBaseKeys, "entity node",
	)
	if err != nil {
		t.Fatalf("a decoded empty incoming array must not disturb the stored array: %v", err)
	}
	if want := []string{"a"}; !reflect.DeepEqual(got["tags"], want) {
		t.Errorf("tags = %#v, want %#v", got["tags"], want)
	}

	// A typed empty array carries its kind, unlike a decoded []any{}; the
	// asymmetry is pinned deliberately so a later rewire cannot quietly
	// coerce one kind into the other.
	got, err = MergeAdditive(
		models.Attributes{"tags": []string{"a"}},
		models.Attributes{"tags": []int64{}},
		NodeBaseKeys, "entity node",
	)
	if got != nil {
		t.Errorf("a typed empty cross-kind array must be rejected, got %#v", got)
	}
	assertMergeValidationError(t, err, `"tags"`)
}

func TestMergeAdditiveLegacyFloatingArray(t *testing.T) {
	t.Parallel()
	got, err := MergeAdditive(
		models.Attributes{"ranks": []float64{1.5}},
		models.Attributes{"ranks": []any{float64(1), float64(2.5)}},
		NodeBaseKeys, "entity node",
	)
	if err != nil {
		t.Fatalf("a legacy floating array must union with unclaimed numbers: %v", err)
	}
	if want := []float64{1.5, 1, 2.5}; !reflect.DeepEqual(got["ranks"], want) {
		t.Errorf("ranks = %#v, want %#v", got["ranks"], want)
	}
	if _, isFloat := got["ranks"].([]float64); !isFloat {
		t.Errorf("the union must retain the floating kind, got %T", got["ranks"])
	}
}

func TestAttributesFromRecord(t *testing.T) {
	t.Parallel()
	nodeRaw := map[string]any{
		"uuid":    "1",
		"name":    "Ada",
		"summary": "pioneer",
		"labels":  []any{"Person"},
		"rank":    []any{int64(9)},
		"ratio":   float64(0.5),
	}
	nodeAttrs, err := AttributesFromRecord(nodeRaw, NodeBaseKeys, "entity node")
	if err != nil {
		t.Fatalf("a well-formed node record must decode: %v", err)
	}
	wantNode := models.Attributes{"rank": []int64{9}, "ratio": float64(0.5)}
	if !reflect.DeepEqual(nodeAttrs, wantNode) {
		t.Errorf("node attributes = %#v, want %#v", nodeAttrs, wantNode)
	}

	edgeRaw := map[string]any{
		"uuid":      "1",
		"fact":      "linked",
		"summary":   "an edge summary is not a base key",
		"weight":    int32(4),
		"embedding": []any{float64(0.25)},
	}
	edgeAttrs, err := AttributesFromRecord(edgeRaw, EdgeBaseKeys, "entity edge")
	if err != nil {
		t.Fatalf("a well-formed edge record must decode: %v", err)
	}
	wantEdge := models.Attributes{
		"summary":   "an edge summary is not a base key",
		"weight":    int64(4),
		"embedding": []float64{0.25},
	}
	if !reflect.DeepEqual(edgeAttrs, wantEdge) {
		t.Errorf("edge attributes = %#v, want %#v", edgeAttrs, wantEdge)
	}

	malformed := []struct {
		name string
		raw  map[string]any
		want string
	}{
		{
			name: "nested map remainder",
			raw:  map[string]any{"nested": map[string]any{"a": 1}},
			want: "entity node record",
		},
		{
			name: "heterogeneous array remainder",
			raw:  map[string]any{"mixed": []any{int64(1), "a"}},
			want: "entity node record",
		},
	}
	for _, c := range malformed {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			_, err := AttributesFromRecord(c.raw, NodeBaseKeys, "entity node")
			assertMergeValidationError(t, err, c.want)
		})
	}
}

func TestRejectReservedKeys(t *testing.T) {
	t.Parallel()
	if err := RejectReservedKeys(models.Attributes{"anything": int64(1)}, nil, "save-attributes"); err != nil {
		t.Fatalf("an empty reserved list must accept every attribute: %v", err)
	}
	err := RejectReservedKeys(
		models.Attributes{"score": int64(1), "internal_revision": int64(2)},
		[]string{"internal_revision"},
		"save-attributes",
	)
	assertMergeValidationError(t, err, `"internal_revision"`)
	if err := RejectReservedKeys(nil, []string{"internal_revision"}, "save-attributes"); err != nil {
		t.Errorf("an empty attribute map has no collision: %v", err)
	}
}

func cloneAttributes(attrs models.Attributes) models.Attributes {
	out := make(models.Attributes, len(attrs))
	maps.Copy(out, attrs)
	return out
}
