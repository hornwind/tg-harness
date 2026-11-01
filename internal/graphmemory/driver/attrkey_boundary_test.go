package driver

import (
	"fmt"
	"strings"
	"testing"

	falkordb "github.com/FalkorDB/falkordb-go/v2"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// The pinned client renders parameter map keys unquoted into its CYPHER
// prefix, so a parameter key IS interpolated query text. This pins that
// client behavior as the reason attribute keys must satisfy the identifier
// grammar before anything is dispatched.
func TestClientRendersParameterKeysUnquoted(t *testing.T) {
	t.Parallel()
	header := falkordb.BuildParamsHeader(map[string]any{"display-name": int64(1)})
	if !strings.Contains(header, "display-name=1") {
		t.Fatalf("pinned client is expected to render map keys raw in the header, got %q", header)
	}
}

// Attribute keys become parameter map keys, so an unsafe key must reject the
// save with zero statements dispatched on both the entity-node and the
// entity-edge path.
func TestSaveRejectsUnsafeAttributeKeys(t *testing.T) {
	t.Parallel()
	for name, key := range map[string]string{
		"hyphen":      "display-name",
		"space":       "display name",
		"quote":       `display"name`,
		"brace":       "{morpheus}",
		"backtick":    "`drop`",
		"comment":     "//comment",
		"nul":         "nul\x00key",
		"non-ascii":   "ключ",
		"digit-first": "1st",
	} {
		t.Run(fmt.Sprintf("entity-%s", name), func(t *testing.T) {
			t.Parallel()
			exec := newRecordingExecutor()
			exec.respond = respondEntityReads(nil)
			node := validNode("key-entity")
			node.Attributes = map[string]any{key: "value"}
			err := repoWith(t, exec).EntityNodes().SaveBatch(t.Context(), []models.EntityNode{node})
			if err == nil {
				t.Fatal("unsafe attribute key must reject the save")
			}
			assertValidationKind(t, err)
			if !strings.Contains(err.Error(), fmt.Sprintf("%q", key)) {
				t.Fatalf("rejection must name the offending key, got: %v", err)
			}
			if exec.statementCount() != 0 {
				t.Fatalf("unsafe key must reject before any statement, got %d", exec.statementCount())
			}
		})
		t.Run(fmt.Sprintf("edge-%s", name), func(t *testing.T) {
			t.Parallel()
			exec := newRecordingExecutor()
			exec.respond = respondEntityReads(nil)
			edge := validEdge("key-edge")
			edge.Attributes = map[string]any{key: "value"}
			err := repoWith(t, exec).Edges().SaveEntityEdgeBatch(t.Context(), []models.EntityEdge{edge})
			if err == nil {
				t.Fatal("unsafe attribute key must reject the edge save")
			}
			assertValidationKind(t, err)
			if !strings.Contains(err.Error(), fmt.Sprintf("%q", key)) {
				t.Fatalf("rejection must name the offending key, got: %v", err)
			}
			if exec.statementCount() != 0 {
				t.Fatalf("unsafe key must reject before any statement, got %d", exec.statementCount())
			}
		})
	}
}

// Keys that satisfy the grammar still save and ride the row unchanged.
func TestSaveAcceptsIdentifierAttributeKeys(t *testing.T) {
	t.Parallel()
	exec := newRecordingExecutor()
	exec.respond = respondEntityReads(nil)
	node := validNode("key-safe")
	node.Attributes = map[string]any{"display_name": "v", "_x": int64(1), "A1_b": true}
	if err := repoWith(t, exec).EntityNodes().SaveBatch(t.Context(), []models.EntityNode{node}); err != nil {
		t.Fatalf("identifier keys must save: %v", err)
	}
	writes := exec.writes()
	if len(writes) != 1 {
		t.Fatalf("expected one write, got %d", len(writes))
	}
	row := writes[0].params["nodes"].([]any)[0].(map[string]any)
	if row["display_name"] != "v" || row["_x"] != int64(1) || row["A1_b"] != true {
		t.Fatalf("safe keys must ride the row unchanged, got %v", row)
	}
}

// The parameter boundary rejects unsafe map keys even when the map was built
// internally rather than from caller attributes, closing the unquoted-header
// path at the serialization seam itself.
func TestClientParamsRejectsUnsafeMapKeys(t *testing.T) {
	t.Parallel()
	if _, err := clientParams(map[string]any{"rows": []any{map[string]any{"display-name": "v"}}}); err == nil {
		t.Fatal("unsafe nested map key must be rejected at the parameter boundary")
	} else {
		assertValidationKind(t, err)
	}
	if _, err := clientParams(map[string]any{"display name": "v"}); err == nil {
		t.Fatal("unsafe top-level parameter key must be rejected at the parameter boundary")
	} else {
		assertValidationKind(t, err)
	}
}
