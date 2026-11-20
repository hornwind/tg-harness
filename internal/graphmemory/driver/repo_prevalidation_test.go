package driver

import (
	"errors"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// Values that pass prevalidation's shape check but fail parameter conversion
// must reject the whole batch with zero writes dispatched: the first row's
// MERGE may not leave before the last row's conversion has succeeded. Only
// non-finite numbers reach the conversion stage now: every integer width and
// float32 normalize into the wire domain first.
func TestSaveBatchConversionFailureZeroWrites(t *testing.T) {
	t.Parallel()
	for name, bad := range map[string]any{
		"nan-float": math.NaN(),
		"inf-float": math.Inf(1),
		"inf-slice": []float64{math.Inf(1)},
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			exec := newRecordingExecutor()
			exec.respond = respondEntityReads(nil)
			second := validNode("d02-bad")
			second.Attributes = map[string]any{"bad": bad}
			batch := []models.EntityNode{validNode("d02-ok"), second}
			err := repoWith(t, exec).EntityNodes().SaveBatch(t.Context(), batch)
			if err == nil {
				t.Fatal("batch with a non-convertible attribute must fail")
			}
			assertValidationKind(t, err)
			if !strings.Contains(err.Error(), "bad") {
				t.Fatalf("rejection must name the offending attribute, got: %v", err)
			}
			if writes := exec.writes(); len(writes) != 0 {
				t.Fatalf("conversion failure must reject before the first write; got %d write statements", len(writes))
			}
		})
	}
}

// A genuine server failure after the batch's writes began surfaces unchanged
// and the earlier auto-committed row stands: front-loading validation does
// not make the batch transactional.
func TestSaveBatchServerFailureMidBatchKeepsEarlierWrites(t *testing.T) {
	t.Parallel()
	exec := newRecordingExecutor()
	boom := errors.New("server closed mid-batch")
	exec.respond = func(stmt repoStatement) ([]map[string]any, error) {
		if strings.Contains(stmt.query, "MERGE") && writeNodeUUID(stmt) == "d02-fail" {
			return nil, boom
		}
		return nil, nil
	}
	batch := []models.EntityNode{validNode("d02-first"), validNode("d02-fail")}
	err := repoWith(t, exec).EntityNodes().SaveBatch(t.Context(), batch)
	if !errors.Is(err, boom) {
		t.Fatalf("the server failure must surface unchanged, got %v", err)
	}
	// Both writes were dispatched in order; the server failed the second, so
	// the first row's auto-commit stands with nothing to roll it back.
	writes := exec.writes()
	if len(writes) != 2 {
		t.Fatalf("both rows must reach dispatch before the failure, got %d writes", len(writes))
	}
	if uuid := writeNodeUUID(writes[0]); uuid != "d02-first" {
		t.Fatalf("the first dispatched write must be the first row, got %q", uuid)
	}
	if uuid := writeNodeUUID(writes[1]); uuid != "d02-fail" {
		t.Fatalf("the failed write must be the second row, got %q", uuid)
	}
}

// writeNodeUUID extracts the uuid carried by one dispatched entity-node
// write row.
func writeNodeUUID(stmt repoStatement) string {
	rows := stmt.params["nodes"].([]any)
	row := rows[0].(map[string]any)
	uuid, _ := row["uuid"].(string)
	return uuid
}

// MergeAttributesAdditive crosses the same batch validation as SaveBatch: a
// wrong-width, non-finite or UUID-less node is rejected before any statement
// instead of being written through the unvalidated path.
func TestMergeAttributesAdditiveValidatesBeforeWrite(t *testing.T) {
	t.Parallel()
	short := validNode("d05-short")
	short.NameEmbedding = []float32{1}
	wide := validNode("d05-wide")
	wide.NameEmbedding = []float32{1, 0, 0, 0, 0}
	nonFinite := validNode("d05-nan")
	nonFinite.NameEmbedding = []float32{float32(math.NaN()), 0, 0, 0}
	for name, node := range map[string]models.EntityNode{
		"short-embedding": short,
		"wide-embedding":  wide,
		"non-finite":      nonFinite,
		"empty-uuid":      validNode(""),
	} {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			exec := newRecordingExecutor()
			exec.respond = respondEntityReads(nil)
			err := repoWith(t, exec).EntityNodes().MergeAttributesAdditive(t.Context(), node)
			if err == nil {
				t.Fatal("invalid node must be rejected")
			}
			assertValidationKind(t, err)
			if exec.statementCount() != 0 {
				t.Fatalf("validation must precede even the pre-write read, got %d statements", exec.statementCount())
			}
		})
	}
}

// The valid MergeAttributesAdditive path keeps the additive overlay and
// array-union semantics after routing through the shared validation.
func TestMergeAttributesAdditiveOverlayAndUnion(t *testing.T) {
	t.Parallel()
	stored := validNode("d05-keep")
	stored.Attributes = map[string]any{
		"tier":   int64(1),
		"tags":   []string{"old"},
		"stored": "kept-value",
	}
	exec := newRecordingExecutor()
	exec.respond = respondEntityReads([]map[string]any{entityNodeReadRow(stored)})
	incoming := validNode("d05-keep")
	incoming.Attributes = map[string]any{
		"tier": int64(2),
		"tags": []string{"new"},
	}
	if err := repoWith(t, exec).EntityNodes().MergeAttributesAdditive(t.Context(), incoming); err != nil {
		t.Fatalf("MergeAttributesAdditive: %v", err)
	}
	writes := exec.writes()
	if len(writes) != 1 {
		t.Fatalf("expected exactly one write, got %d", len(writes))
	}
	row := writes[0].params["nodes"].([]any)[0].(map[string]any)
	if row["tier"] != int64(2) {
		t.Fatalf("repeated scalar must take the incoming value, got %v", row["tier"])
	}
	if got := row["tags"].([]string); !slices.Equal(got, []string{"old", "new"}) {
		t.Fatalf("scalar arrays must union stored-first, got %v", got)
	}
	if row["stored"] != "kept-value" {
		t.Fatalf("untouched stored key must survive, got %v", row["stored"])
	}
}
