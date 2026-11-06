package driver

import (
	"fmt"
	"reflect"
	"slices"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// TestPinLegacyDynamicLabelStrippedOnRead pins the legacy label stripping
// both decode paths share: labels() of a stored entity carries the implicit
// Entity label and, on data written before the write path stopped emitting
// it, a dynamic Entity_<group id without dashes> label. Neither belongs to
// the model, so a read exposes only the node's own labels. The write path
// never produces the dynamic label today; stored data may still carry it.
func TestPinLegacyDynamicLabelStrippedOnRead(t *testing.T) {
	t.Parallel()

	const groupID = "fixture-group"
	row := map[string]any{
		"uuid":       "node-1",
		"name":       "Ada",
		"group_id":   groupID,
		"created_at": "2026-10-31T09:00:00",
		"summary":    "one summary",
		"labels":     []any{"Entity", "Entity_fixturegroup", "Person", "Researcher"},
		"attributes": map[string]any{"tier": int64(2)},
	}

	decoders := []struct {
		name   string
		decode func(map[string]any) ([]string, error)
	}{
		{
			name: "repository record decode",
			decode: func(row map[string]any) ([]string, error) {
				node, err := entityNodeFromRow(row)
				return node.Labels, err
			},
		},
		{
			name: "pipeline record decode",
			decode: func(row map[string]any) ([]string, error) {
				nodes, err := pipelineEntityNodesFromRows([]map[string]any{row})
				if err != nil {
					return nil, err
				}
				return nodes[0].Labels, nil
			},
		},
	}
	want := []string{"Person", "Researcher"}
	for _, decoder := range decoders {
		t.Run(decoder.name, func(t *testing.T) {
			labels, err := decoder.decode(row)
			if err != nil {
				t.Fatalf("decode: %v", err)
			}
			if !slices.Equal(labels, want) {
				t.Fatalf("labels decoded to %v, want %v: the implicit Entity label and the dynamic group label must both be stripped", labels, want)
			}
		})
	}
}

// TestPinCodecWidthNormalizationSeam pins the sanctioned width delta at the
// encode seam. Before the canonical value layer was wired here, ToParam was
// the only gate and rejected every narrow width, even though attribute
// validation accepted it:
//
//	parameter "v" rejected: value of type int32 is not a supported parameter: the pinned client would panic before sending anything; supported shapes are string, bool, int, int64, finite float64, NullValue, []string, []int64, []bool, []float64 and []float32 vectors
//
// The same rejection covered uint16 and every other width ToParam does not
// list. Normalization now runs before ToParam, folding signed and unsigned
// widths into int64 and float32 into float64, so those values encode. The
// widths ToParam already accepted must still encode unchanged: the delta
// widens the accepted domain without rewriting an accepted wire value.
func TestPinCodecWidthNormalizationSeam(t *testing.T) {
	t.Parallel()

	t.Run("narrow widths normalize", func(t *testing.T) {
		t.Parallel()
		tests := []struct {
			name     string
			value    any
			want     any
			wantType string
		}{
			{name: "int32 becomes int64", value: int32(7), want: int64(7), wantType: "int64"},
			{name: "uint16 becomes int64", value: uint16(9), want: int64(9), wantType: "int64"},
			{name: "non-vector float32 becomes float64", value: float32(1.5), want: float64(1.5), wantType: "float64"},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				encoded, err := EncodeProperties(map[string]any{"v": tc.value})
				if err != nil {
					t.Fatalf("EncodeProperties(%T): %v", tc.value, err)
				}
				if got := fmt.Sprintf("%T", encoded["v"]); got != tc.wantType {
					t.Fatalf("encoded %T as %s, want %s", tc.value, got, tc.wantType)
				}
				if !reflect.DeepEqual(encoded["v"], tc.want) {
					t.Fatalf("encoded %T as %v, want %v", tc.value, encoded["v"], tc.want)
				}
			})
		}
	})

	t.Run("previously accepted values keep their wire text", func(t *testing.T) {
		t.Parallel()
		// The canonical layer folds EVERY integer width into int64, the
		// width ToParam already accepted, so an int value changes seam type
		// from int to int64. The pinned client renders int with
		// strconv.Itoa and int64 with strconv.FormatInt(base 10), which
		// produce the same decimal text for the same value, so the query
		// bytes and the stored property are unchanged. int64 and float64
		// pass through untouched.
		tests := []struct {
			name     string
			value    any
			want     any
			wantType string
		}{
			{name: "int folds to int64 with the same wire text", value: 3, want: int64(3), wantType: "int64"},
			{name: "int64 passes through", value: int64(3), want: int64(3), wantType: "int64"},
			{name: "float64 passes through", value: 3.25, want: 3.25, wantType: "float64"},
		}
		for _, tc := range tests {
			t.Run(tc.name, func(t *testing.T) {
				t.Parallel()
				encoded, err := EncodeProperties(map[string]any{"v": tc.value})
				if err != nil {
					t.Fatalf("EncodeProperties(%T): %v", tc.value, err)
				}
				if got := fmt.Sprintf("%T", encoded["v"]); got != tc.wantType {
					t.Fatalf("encoded %T as %s, want %s: a previously accepted width must not be rewritten", tc.value, got, tc.wantType)
				}
				if !reflect.DeepEqual(encoded["v"], tc.want) {
					t.Fatalf("encoded %T as %v, want %v", tc.value, encoded["v"], tc.want)
				}
			})
		}
	})

	t.Run("non-scalar shapes stay rejected before normalization", func(t *testing.T) {
		t.Parallel()
		nested := models.Attributes{"nested": map[string]any{"inner": int64(1)}}
		if err := models.ValidateAttributes(nested); err == nil {
			t.Fatal("a nested map passed attribute validation; shape validation must reject it before any width normalization")
		}
		mixed := models.Attributes{"mixed": []any{"text", int64(1)}}
		if err := models.ValidateAttributes(mixed); err == nil {
			t.Fatal("a heterogeneous array passed attribute validation; shape validation must reject it before any width normalization")
		}
		if _, err := EncodeProperties(nested); err == nil {
			t.Fatal("the encode seam accepted a nested map; nested values must never reach the wire")
		}
	})
}
