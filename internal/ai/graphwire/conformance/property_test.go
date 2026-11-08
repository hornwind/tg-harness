package conformance

import (
	"math"
	"reflect"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// Seeded property gates over the canonical value domain, executed through
// the production adapters against the pinned servers. The seed corpora run
// in normal test mode ONLY when the matrix environment is supplied: without
// the provider endpoint/digest pairs every target skips, exactly like the
// rest of the live matrix, so a plain `go test` exercises nothing here. The
// same targets are runnable under -fuzz for longer exploration, again with
// that environment. Inputs are bounded so a fuzz run cannot produce values
// the fixture embedder or the server would reject for reasons unrelated to
// the property.

// propertyValueCap bounds a generated string so the property stays about
// the value domain, not about request size limits.
const propertyValueCap = 64

// FuzzValueRoundTrip proves any bounded text value survives a write and a
// read unchanged.
func FuzzValueRoundTrip(f *testing.F) {
	for _, seed := range []string{"harbour note", "", "grüß — ✓ 灯台", strings.Repeat("x", propertyValueCap)} {
		f.Add(seed)
	}
	f.Fuzz(func(t *testing.T, text string) {
		if len(text) > propertyValueCap {
			return
		}
		roundTripAttributes(t, models.Attributes{"value": text})
	})
}

// FuzzIntegerBoundaryRoundTrip proves signed 64-bit values, including the
// representability boundaries, survive a round trip.
func FuzzIntegerBoundaryRoundTrip(f *testing.F) {
	for _, seed := range []int64{0, 1, -1, 1 << 53, 1<<53 + 1, math.MaxInt64, math.MinInt64} {
		f.Add(seed)
	}
	f.Fuzz(func(t *testing.T, number int64) {
		roundTripAttributes(t, models.Attributes{"number": number})
	})
}

// FuzzArrayRoundTrip proves homogeneous string arrays survive a round trip
// in order.
func FuzzArrayRoundTrip(f *testing.F) {
	f.Add("one", "two")
	f.Add("", "灯台")
	f.Add("single", "single")
	f.Fuzz(func(t *testing.T, first, second string) {
		if len(first) > propertyValueCap || len(second) > propertyValueCap {
			return
		}
		roundTripAttributes(t, models.Attributes{"items": []string{first, second}})
	})
}

// roundTripAttributes writes one attribute set through the production
// stack on every supplied provider and compares the read-back values.
func roundTripAttributes(t *testing.T, attributes models.Attributes) {
	t.Helper()
	for _, tgt := range matrixTargets(t) {
		t.Run(tgt.provider, func(t *testing.T) {
			env := newMatrixEnv(t, tgt)
			group := testGroup(t, "property")
			env.observer.purgeGroupOnCleanup(t, group)

			result, err := env.gm.AddTriplet(t.Context(),
				models.EntityNode{UUID: nodeUUID("property keeper"), Name: "property keeper", GroupID: group, Attributes: attributes},
				models.EntityNode{UUID: nodeUUID("property partner"), Name: "property partner", GroupID: group},
				models.EntityEdge{GroupID: group, Name: "PROPERTY", Fact: "the property keeper carries the value",
					ValidAt: new(corpusHarborReferenceTime)},
				nil)
			if err != nil {
				t.Fatalf("writing the property attributes on %s failed: %v", tgt.provider, err)
			}
			stored, err := env.gm.GetNodesByUUIDs(t.Context(), group, []string{result.Nodes[0].UUID})
			if err != nil || len(stored) != 1 {
				t.Fatalf("reading the property node from %s returned %d records (err %v), want 1", tgt.provider, len(stored), err)
			}
			for key, want := range attributes {
				if got := stored[0].Attributes[key]; !sameAttribute(tgt.provider, got, want) {
					t.Fatalf("the %s round trip changed %q from %#v (%T) to %#v (%T)",
						tgt.provider, key, want, want, got, got)
				}
			}
		})
	}
}

// sameAttribute compares a stored value with the authored one on one provider.
// Any two empty slices are equal because the empty array is kind-neutral by
// contract. An array keeps its element kind on the typed providers. On the
// provider that decodes arrays generically, a non-empty array compares by
// element value and order: the container type is the recorded envelope
// limitation, the elements are not.
func sameAttribute(provider string, got, want any) bool {
	if reflect.DeepEqual(got, want) {
		return true
	}
	gotValue, wantValue := reflect.ValueOf(got), reflect.ValueOf(want)
	if gotValue.Kind() != reflect.Slice || wantValue.Kind() != reflect.Slice {
		return false
	}
	if gotValue.Len() == 0 && wantValue.Len() == 0 {
		return true
	}
	if provider != providerFalkorDB || gotValue.Len() != wantValue.Len() {
		return false
	}
	for index := range gotValue.Len() {
		if !reflect.DeepEqual(gotValue.Index(index).Interface(), wantValue.Index(index).Interface()) {
			return false
		}
	}
	return true
}
