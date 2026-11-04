package driver

import (
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// incidentRow shapes one fact-edge row exactly as the pinned client returns
// it, mirroring the shared read projection the incident lookup reuses.
func incidentRow(uuid, source, target string) map[string]any {
	return map[string]any{
		"uuid":             uuid,
		"group_id":         "repo-test",
		"source_node_uuid": source,
		"target_node_uuid": target,
		"created_at":       utils.FormatPythonISO(time.Date(2026, 10, 31, 9, 0, 0, 0, time.UTC)),
		"name":             "relates to",
		"fact":             fmt.Sprintf("fact of %s", uuid),
		"episodes":         []any{"ep-1"},
		"attributes":       map[string]any{},
	}
}

// TestDriverGetIncidentByNodeUUIDs pins the incident fact-edge read: both
// orientations of endpoint membership return through the shared projection,
// absent UUIDs simply match nothing, and an empty list dispatches nothing.
func TestDriverGetIncidentByNodeUUIDs(t *testing.T) {
	t.Parallel()

	t.Run("both orientations and absent uuids tolerated", func(t *testing.T) {
		t.Parallel()
		exec := newRecordingExecutor()
		rows := []map[string]any{
			incidentRow("edge-out", "node-a", "node-x"),
			incidentRow("edge-in", "node-x", "node-a"),
		}
		exec.respond = func(stmt repoStatement) ([]map[string]any, error) {
			if strings.Contains(stmt.query, "RELATES_TO") {
				return rows, nil
			}
			return nil, nil
		}

		edges, err := repoWith(t, exec).Edges().GetIncidentByNodeUUIDs(t.Context(), []string{"node-a", "node-absent"})
		if err != nil {
			t.Fatalf("incident read: %v", err)
		}
		if len(edges) != 2 || edges[0].UUID != "edge-out" || edges[1].UUID != "edge-in" {
			t.Fatalf("edges = %+v, want the outgoing and incoming incident rows", edges)
		}
		if edges[0].SourceNodeUUID != "node-a" || edges[0].TargetNodeUUID != "node-x" {
			t.Fatalf("row decoding must keep the stored direction, got %+v", edges[0])
		}
		if len(exec.statements) != 1 {
			t.Fatalf("one statement serves the whole endpoint list, got %d", len(exec.statements))
		}
		query := exec.statements[0].query
		for _, want := range []string{
			"(n:Entity)-[e:RELATES_TO]->(m:Entity)",
			"n.uuid IN $uuids OR m.uuid IN $uuids",
		} {
			if !strings.Contains(query, want) {
				t.Fatalf("the incident statement must contain %q:\n%s", want, query)
			}
		}
	})

	t.Run("empty list dispatches nothing", func(t *testing.T) {
		t.Parallel()
		exec := newRecordingExecutor()
		edges, err := repoWith(t, exec).Edges().GetIncidentByNodeUUIDs(t.Context(), nil)
		if err != nil {
			t.Fatalf("empty list: %v", err)
		}
		if len(edges) != 0 {
			t.Fatalf("empty list returned %+v, want an empty result", edges)
		}
		if exec.statementCount() != 0 {
			t.Fatalf("an empty list must not dispatch, got %d statements", exec.statementCount())
		}
	})

	t.Run("empty string uuid rejected before dispatch", func(t *testing.T) {
		t.Parallel()
		exec := newRecordingExecutor()
		_, err := repoWith(t, exec).Edges().GetIncidentByNodeUUIDs(t.Context(), []string{"node-a", ""})
		ge, ok := errors.AsType[*grapherr.Error](err)
		if err == nil || !ok || ge.Kind != grapherr.KindValidation {
			t.Fatalf("an empty UUID element must be a validation error, got %v", err)
		}
		if exec.statementCount() != 0 {
			t.Fatalf("a rejected list dispatches nothing, got %d statements", exec.statementCount())
		}
	})
}
