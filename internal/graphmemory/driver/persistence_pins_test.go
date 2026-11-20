package driver

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"reflect"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// pinnedStatements copies the recorder's statement log so a test can inspect
// text, graph key and parameters without racing the executor.
func pinnedStatements(e *repoRecordingExecutor) []repoStatement {
	e.mu.Lock()
	defer e.mu.Unlock()
	return slices.Clone(e.statements)
}

// TestPinSortUUIDsDescByteWiseAndApplyLimit pins the two package-side merge
// helpers directly: ordering is plain byte-wise string comparison with no
// numeric interpretation, equal UUIDs keep their merge order, and the limit
// spelling distinguishes "no limit" from "zero rows".
func TestPinSortUUIDsDescByteWiseAndApplyLimit(t *testing.T) {
	t.Parallel()

	type sortItem struct {
		uuid string
		seq  int
	}
	uuidOf := func(item sortItem) string { return item.uuid }

	t.Run("descending order is byte-wise", func(t *testing.T) {
		t.Parallel()
		items := []sortItem{{uuid: "10", seq: 0}, {uuid: "9", seq: 1}, {uuid: "2", seq: 2}}
		sortUUIDsDesc(items, uuidOf)
		got := make([]string, len(items))
		for i, item := range items {
			got[i] = item.uuid
		}
		want := []string{"9", "2", "10"}
		if !slices.Equal(got, want) {
			t.Fatalf("sorted %v, want %v: the comparison is byte-wise, so \"9\" sorts before \"10\"", got, want)
		}
	})

	t.Run("sort is stable under equal UUIDs", func(t *testing.T) {
		t.Parallel()
		items := []sortItem{
			{uuid: "alpha", seq: 0},
			{uuid: "beta", seq: 1},
			{uuid: "alpha", seq: 2},
			{uuid: "alpha", seq: 3},
		}
		sortUUIDsDesc(items, uuidOf)
		got := make([]int, len(items))
		for i, item := range items {
			got[i] = item.seq
		}
		want := []int{1, 0, 2, 3}
		if !slices.Equal(got, want) {
			t.Fatalf("equal UUIDs reordered to %v, want %v: the sort must stay stable so the group-merge order survives", got, want)
		}
	})

	items := []int{10, 20, 30}
	limits := []struct {
		name  string
		limit int
		want  []int
	}{
		{name: "negative means unlimited", limit: -1, want: []int{10, 20, 30}},
		{name: "zero means zero rows", limit: 0, want: []int{}},
		{name: "positive truncates", limit: 2, want: []int{10, 20}},
		{name: "limit above length keeps every row", limit: 5, want: []int{10, 20, 30}},
	}
	for _, tc := range limits {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			got := applyLimit(items, tc.limit)
			if len(got) != len(tc.want) || (len(tc.want) > 0 && !slices.Equal(got, tc.want)) {
				t.Fatalf("applyLimit(limit=%d) returned %v, want %v", tc.limit, got, tc.want)
			}
		})
	}
}

// TestPinBaseEdgeKindsWholeRewrite pins the four base edge kinds: MENTIONS,
// HAS_MEMBER, HAS_EPISODE and NEXT_EPISODE each rewrite the whole edge from
// base fields only, so no additive attribute merge and no extra read runs.
// An empty batch dispatches nothing and one invalid UUID rejects the batch
// with zero writes.
func TestPinBaseEdgeKindsWholeRewrite(t *testing.T) {
	t.Parallel()

	createdAt := time.Date(2026, 10, 31, 9, 0, 0, 0, time.UTC)
	createdISO := utils.FormatPythonISO(createdAt)

	type pinBaseEdge struct {
		uuid   string
		source string
		target string
		group  string
	}
	validEdge := pinBaseEdge{uuid: "edge-1", source: "source-1", target: "target-1", group: "repo-test"}

	tests := []struct {
		name       string
		query      string
		save       func(context.Context, *EdgeRepo, []pinBaseEdge) error
		wantParams map[string]any
		wantRow    map[string]any
	}{
		{
			name:  "mentions",
			query: qMentionsSave,
			save: func(ctx context.Context, repo *EdgeRepo, edges []pinBaseEdge) error {
				out := make([]models.MentionsEdge, len(edges))
				for i, edge := range edges {
					out[i] = models.MentionsEdge{
						UUID:           edge.uuid,
						GroupID:        edge.group,
						SourceNodeUUID: edge.source,
						TargetNodeUUID: edge.target,
						CreatedAt:      createdAt,
					}
				}
				return repo.SaveMentionsBatch(ctx, out)
			},
			wantRow: map[string]any{
				"uuid":             "edge-1",
				"group_id":         "repo-test",
				"source_node_uuid": "source-1",
				"target_node_uuid": "target-1",
				"created_at":       createdISO,
			},
		},
		{
			name:  "has-member",
			query: qMembershipSave,
			save: func(ctx context.Context, repo *EdgeRepo, edges []pinBaseEdge) error {
				out := make([]models.CommunityMembershipEdge, len(edges))
				for i, edge := range edges {
					out[i] = models.CommunityMembershipEdge{
						UUID:           edge.uuid,
						GroupID:        edge.group,
						SourceNodeUUID: edge.source,
						TargetNodeUUID: edge.target,
						CreatedAt:      createdAt,
					}
				}
				return repo.SaveMembershipBatch(ctx, out)
			},
			wantParams: map[string]any{
				"community_uuid": "source-1",
				"entity_uuid":    "target-1",
				"uuid":           "edge-1",
				"group_id":       "repo-test",
				"created_at":     createdISO,
			},
		},
		{
			name:  "has-episode",
			query: qHasEpisodeSave,
			save: func(ctx context.Context, repo *EdgeRepo, edges []pinBaseEdge) error {
				out := make([]models.HasEpisodeEdge, len(edges))
				for i, edge := range edges {
					out[i] = models.HasEpisodeEdge{
						UUID:           edge.uuid,
						GroupID:        edge.group,
						SourceNodeUUID: edge.source,
						TargetNodeUUID: edge.target,
						CreatedAt:      createdAt,
					}
				}
				return repo.SaveHasEpisodeBatch(ctx, out)
			},
			wantParams: map[string]any{
				"saga_uuid":    "source-1",
				"episode_uuid": "target-1",
				"uuid":         "edge-1",
				"group_id":     "repo-test",
				"created_at":   createdISO,
			},
		},
		{
			name:  "next-episode",
			query: qNextEpisodeSave,
			save: func(ctx context.Context, repo *EdgeRepo, edges []pinBaseEdge) error {
				out := make([]models.NextEpisodeEdge, len(edges))
				for i, edge := range edges {
					out[i] = models.NextEpisodeEdge{
						UUID:           edge.uuid,
						GroupID:        edge.group,
						SourceNodeUUID: edge.source,
						TargetNodeUUID: edge.target,
						CreatedAt:      createdAt,
					}
				}
				return repo.SaveNextEpisodeBatch(ctx, out)
			},
			wantParams: map[string]any{
				"source_episode_uuid": "source-1",
				"target_episode_uuid": "target-1",
				"uuid":                "edge-1",
				"group_id":            "repo-test",
				"created_at":          createdISO,
			},
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Run("valid batch writes base fields only", func(t *testing.T) {
				exec := newRecordingExecutor()
				repo := repoWith(t, exec).Edges()
				if err := tc.save(t.Context(), repo, []pinBaseEdge{validEdge}); err != nil {
					t.Fatalf("save: %v", err)
				}
				stmts := pinnedStatements(exec)
				if len(stmts) != 1 {
					t.Fatalf("the batch dispatched %d statements, want exactly 1: these kinds run no attribute merge and issue no read", len(stmts))
				}
				stmt := stmts[0]
				if stmt.query != tc.query {
					t.Fatalf("statement text changed\n got: %q\nwant: %q", stmt.query, tc.query)
				}
				if stmt.key != "repo-test" {
					t.Fatalf("dispatched to graph key %q, want %q", stmt.key, "repo-test")
				}
				if tc.wantRow != nil {
					rows, ok := stmt.params["episodic_edges"].([]any)
					if !ok || len(rows) != 1 {
						t.Fatalf("episodic_edges parameter is %T with %d rows, want one row", stmt.params["episodic_edges"], len(rows))
					}
					row, ok := rows[0].(map[string]any)
					if !ok {
						t.Fatalf("row is %T, want a property map", rows[0])
					}
					if !reflect.DeepEqual(row, tc.wantRow) {
						t.Fatalf("persisted row %v, want %v: only base fields may be written", row, tc.wantRow)
					}
					if keys := slices.Sorted(maps.Keys(stmt.params)); !slices.Equal(keys, []string{"episodic_edges"}) {
						t.Fatalf("top-level parameters are %v, want only episodic_edges", keys)
					}
					return
				}
				if !reflect.DeepEqual(stmt.params, tc.wantParams) {
					t.Fatalf("parameters %v, want %v: only base fields may be written", stmt.params, tc.wantParams)
				}
			})

			t.Run("empty batch dispatches nothing", func(t *testing.T) {
				exec := newRecordingExecutor()
				repo := repoWith(t, exec).Edges()
				if err := tc.save(t.Context(), repo, nil); err != nil {
					t.Fatalf("an empty batch must be a no-op, got %v", err)
				}
				if got := exec.statementCount(); got != 0 {
					t.Fatalf("an empty batch dispatched %d statements, want 0", got)
				}
			})

			t.Run("invalid UUID rejects the batch with zero writes", func(t *testing.T) {
				exec := newRecordingExecutor()
				repo := repoWith(t, exec).Edges()
				batch := []pinBaseEdge{
					validEdge,
					{uuid: "", source: "source-2", target: "target-2", group: "repo-test"},
				}
				err := tc.save(t.Context(), repo, batch)
				if err == nil {
					t.Fatal("a batch carrying an empty UUID must be rejected before any write")
				}
				var gErr *grapherr.Error
				if !errors.As(err, &gErr) || gErr.Kind != grapherr.KindValidation {
					t.Fatalf("rejection is %v, want a Validation-kind error", err)
				}
				if got := exec.statementCount(); got != 0 {
					t.Fatalf("a rejected batch dispatched %d statements, want 0", got)
				}
			})
		})
	}
}

// TestPinSagaRoundTrip pins the saga node persistence surface: save writes
// the whole node and renders absent watermarks as property removal, reads
// decode the record, the group read merges per group key, and an empty UUID
// is rejected before any write.
func TestPinSagaRoundTrip(t *testing.T) {
	t.Parallel()

	createdAt := time.Date(2026, 10, 31, 9, 0, 0, 0, time.UTC)
	saga := models.SagaNode{
		UUID:             "saga-1",
		GroupID:          "repo-test",
		Name:             "the arc",
		Summary:          "one arc",
		CreatedAt:        createdAt,
		FirstEpisodeUUID: "episode-1",
		LastEpisodeUUID:  "episode-2",
	}

	t.Run("save, get and group read through the fake executor", func(t *testing.T) {
		exec := newRecordingExecutor()
		repo := &SagaNodeRepo{view: repoWith(t, exec).view, exec: exec}

		if err := repo.Save(t.Context(), saga); err != nil {
			t.Fatalf("Save: %v", err)
		}
		saves := pinnedStatements(exec)
		if len(saves) != 1 {
			t.Fatalf("one saga save dispatched %d statements, want 1", len(saves))
		}
		if saves[0].query != qSagaSave {
			t.Fatalf("save statement text changed\n got: %q\nwant: %q", saves[0].query, qSagaSave)
		}
		for _, key := range []string{"last_summarized_at", "last_summarized_episode_valid_at"} {
			value, present := saves[0].params[key]
			if !present {
				t.Fatalf("save omitted %q; an absent watermark is written as an explicit null, never left out of the parameter map", key)
			}
			if value != nil {
				t.Fatalf("save wrote %q as %v, want null so the server removes the property", key, value)
			}
		}
		if got := saves[0].params["created_at"]; got != utils.FormatPythonISO(createdAt) {
			t.Fatalf("save wrote created_at as %v, want the ISO form", got)
		}

		watermark := time.Date(2026, 11, 1, 12, 0, 0, 0, time.UTC)
		summarized := saga
		summarized.LastSummarizedAt = &watermark
		summarized.LastSummarizedEpisodeValidAt = &watermark
		if err := repo.Save(t.Context(), summarized); err != nil {
			t.Fatalf("Save with watermarks: %v", err)
		}
		saves = pinnedStatements(exec)
		last := saves[len(saves)-1]
		if got := last.params["last_summarized_at"]; got != utils.FormatPythonISO(watermark) {
			t.Fatalf("save wrote last_summarized_at as %v, want %q", got, utils.FormatPythonISO(watermark))
		}

		row := map[string]any{
			"uuid":                             saga.UUID,
			"name":                             saga.Name,
			"group_id":                         saga.GroupID,
			"created_at":                       utils.FormatPythonISO(createdAt),
			"summary":                          saga.Summary,
			"first_episode_uuid":               saga.FirstEpisodeUUID,
			"last_episode_uuid":                saga.LastEpisodeUUID,
			"last_summarized_at":               nil,
			"last_summarized_episode_valid_at": nil,
		}
		exec.respond = func(repoStatement) ([]map[string]any, error) {
			return []map[string]any{row}, nil
		}

		got, err := repo.GetByUUID(t.Context(), saga.UUID)
		if err != nil {
			t.Fatalf("GetByUUID: %v", err)
		}
		if !reflect.DeepEqual(got, saga) {
			t.Fatalf("GetByUUID returned %+v, want %+v", got, saga)
		}
		reads := pinnedStatements(exec)
		wantGet := fmt.Sprintf("%s\nRETURN%s", qSagaByUUID, qSagaReturn)
		if reads[len(reads)-1].query != wantGet {
			t.Fatalf("get statement text changed\n got: %q\nwant: %q", reads[len(reads)-1].query, wantGet)
		}

		grouped, err := repo.GetByGroupIDs(t.Context(), []string{saga.GroupID}, -1)
		if err != nil {
			t.Fatalf("GetByGroupIDs: %v", err)
		}
		if len(grouped) != 1 || !reflect.DeepEqual(grouped[0], saga) {
			t.Fatalf("GetByGroupIDs returned %+v, want the saved saga", grouped)
		}
		reads = pinnedStatements(exec)
		wantGroup := fmt.Sprintf("%s\nRETURN%s\nORDER BY s.uuid DESC%s", qSagaByGroup, qSagaReturn, "")
		if reads[len(reads)-1].query != wantGroup {
			t.Fatalf("group read statement text changed\n got: %q\nwant: %q", reads[len(reads)-1].query, wantGroup)
		}
	})

	t.Run("empty UUID is rejected before any write", func(t *testing.T) {
		exec := newRecordingExecutor()
		repo := &SagaNodeRepo{view: repoWith(t, exec).view, exec: exec}
		invalid := saga
		invalid.UUID = ""
		err := repo.Save(t.Context(), invalid)
		if err == nil {
			t.Fatal("a saga with an empty UUID must be rejected")
		}
		var gErr *grapherr.Error
		if !errors.As(err, &gErr) || gErr.Kind != grapherr.KindValidation {
			t.Fatalf("rejection is %v, want a Validation-kind error", err)
		}
		if got := exec.statementCount(); got != 0 {
			t.Fatalf("a rejected saga dispatched %d statements, want 0", got)
		}
	})
}

// TestPinGroupKeyRoutingAliasSet pins scope-to-graph-key routing at the
// adapter boundary: an unset scope and the explicit underscore share the
// reserved default graph key, an explicit default_db names that same key as
// an alias, the empty string is a real key kept verbatim, and any other
// group is its own key. TestGraphKeyRouting covers the same mapping through
// arbitrary groups; this pin fixes the alias set.
func TestPinGroupKeyRoutingAliasSet(t *testing.T) {
	t.Parallel()

	persistence := NewFalkorPersistence(repoWith(t, newRecordingExecutor()).root)
	tests := []struct {
		name      string
		group     *string
		wantKey   string
		wantGroup string
	}{
		{name: "unset scope", group: nil, wantKey: "default_db", wantGroup: "_"},
		{name: "underscore scope", group: strPtr("_"), wantKey: "default_db", wantGroup: "_"},
		{name: "default_db aliases the reserved key", group: strPtr("default_db"), wantKey: "default_db", wantGroup: "default_db"},
		{name: "empty group is a real key", group: strPtr(""), wantKey: "", wantGroup: ""},
		{name: "explicit group is its own key", group: strPtr("tenant-a"), wantKey: "tenant-a", wantGroup: "tenant-a"},
	}
	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			scope := persistence.Scope(tc.group)
			if got := scope.ops.view.GraphKey(); got != tc.wantKey {
				t.Fatalf("scope %v resolved to graph key %q, want %q", tc.group, got, tc.wantKey)
			}
			if got := scope.ops.view.GroupID(); got != tc.wantGroup {
				t.Fatalf("scope %v resolved to group property %q, want %q", tc.group, got, tc.wantGroup)
			}
		})
	}
}

// TestPinEdgeGroupReadEmptyIsError pins the asymmetry between the edge group
// reads and the empty-list spellings: an empty merged result is an error for
// both entity edges and mentions, an empty UUID list errors on the mentions
// variant but is a tolerated no-op on the entity edge variant.
func TestPinEdgeGroupReadEmptyIsError(t *testing.T) {
	t.Parallel()

	emptyExecutor := func(t *testing.T) *repoRecordingExecutor {
		t.Helper()
		exec := newRecordingExecutor()
		exec.respond = func(repoStatement) ([]map[string]any, error) {
			return nil, nil
		}
		return exec
	}
	assertGroupsEmpty := func(t *testing.T, err error) {
		t.Helper()
		if err == nil {
			t.Fatal("an empty merged result must be an error on this edge lookup")
		}
		var gErr *grapherr.Error
		if !errors.As(err, &gErr) || gErr.Kind != grapherr.KindQuery {
			t.Fatalf("error is %v, want a Query-kind error", err)
		}
		if !strings.Contains(gErr.Detail, "no edges found for group IDs") {
			t.Fatalf("error detail is %q, want the empty-group explanation", gErr.Detail)
		}
	}

	t.Run("entity edge group read errors on an empty result", func(t *testing.T) {
		exec := emptyExecutor(t)
		_, err := repoWith(t, exec).Edges().GetByGroupIDs(t.Context(), []string{"repo-test"}, -1)
		assertGroupsEmpty(t, err)
		if got := exec.statementCount(); got != 1 {
			t.Fatalf("the group read dispatched %d statements, want the one query before the empty-result error", got)
		}
	})

	t.Run("mentions group read errors on an empty result", func(t *testing.T) {
		exec := emptyExecutor(t)
		_, err := repoWith(t, exec).Edges().GetMentionsByGroupIDs(t.Context(), []string{"repo-test"}, -1)
		assertGroupsEmpty(t, err)
		if got := exec.statementCount(); got != 1 {
			t.Fatalf("the group read dispatched %d statements, want the one query before the empty-result error", got)
		}
	})

	t.Run("mentions empty UUID list errors without dispatch", func(t *testing.T) {
		exec := newRecordingExecutor()
		_, err := repoWith(t, exec).Edges().GetMentionsByUUIDs(t.Context(), nil)
		if err == nil {
			t.Fatal("an empty UUID list must raise on the mentions variant")
		}
		var gErr *grapherr.Error
		if !errors.As(err, &gErr) || gErr.Kind != grapherr.KindQuery {
			t.Fatalf("error is %v, want a Query-kind error", err)
		}
		if got := exec.statementCount(); got != 0 {
			t.Fatalf("an empty UUID list dispatched %d statements, want 0", got)
		}
	})

	t.Run("entity edge empty UUID list is a tolerated no-op", func(t *testing.T) {
		exec := newRecordingExecutor()
		edges, err := repoWith(t, exec).Edges().GetEntityEdgeByUUIDs(t.Context(), []string{})
		if err != nil {
			t.Fatalf("an empty UUID list must be tolerated on the entity edge variant, got %v", err)
		}
		if edges != nil {
			t.Fatalf("empty UUID list returned %v, want nil", edges)
		}
		if got := exec.statementCount(); got != 0 {
			t.Fatalf("an empty UUID list dispatched %d statements, want 0", got)
		}
	})
}

// TestPinMovedQueryTextCorpus is the anti-drift pin for the extraction: every
// statement text that moved out of the consumer package must stay
// byte-identical to the value it had there. The expected strings are embedded
// literally, so any reformatting, re-wrapping or keyword edit fails here even
// when the statement still means the same thing.
//
// The required and forbidden keyword lists on the destructive and DISTINCT
// statements carry the assertions the earlier per-statement pins made before
// the texts moved; exact equality already implies them, and they stay as the
// recorded intent of each restriction.
func TestPinMovedQueryTextCorpus(t *testing.T) {
	t.Parallel()

	tests := []struct {
		name      string
		got       string
		want      string
		required  []string
		forbidden []string
	}{
		{
			name: "prior episodes",
			got:  qPriorEpisodes,
			want: `
MATCH (e:Episodic)
WHERE e.valid_at <= $reference_time
AND e.group_id IN $group_ids
AND e.source = $source
RETURN
e.uuid AS uuid,
e.name AS name,
e.group_id AS group_id,
e.created_at AS created_at,
e.source AS source,
e.source_description AS source_description,
e.content AS content,
e.valid_at AS valid_at,
e.entity_edges AS entity_edges
ORDER BY e.valid_at DESC, e.created_at DESC
LIMIT $num_episodes`,
		},
		{
			name: "nodes by names",
			got:  qNodesByNames,
			want: `
MATCH (n:Entity)
WHERE n.group_id IN $group_ids
AND n.name IN $names
RETURN
n.uuid AS uuid,
n.name AS name,
n.group_id AS group_id,
n.created_at AS created_at,
n.summary AS summary,
labels(n) AS labels,
properties(n) AS attributes`,
		},
		{
			name: "saga by name",
			got:  qSagaByName,
			want: `
MATCH (s:Saga {name: $name, group_id: $group_id})
RETURN s.uuid AS uuid, s.name AS name, s.group_id AS group_id, s.created_at AS created_at,
s.first_episode_uuid AS first_episode_uuid, s.last_episode_uuid AS last_episode_uuid`,
		},
		{
			name: "saga previous episode",
			got:  qSagaPreviousEpisode,
			want: `
MATCH (s:Saga {uuid: $saga_uuid})-[:HAS_EPISODE]->(e:Episodic)
WHERE e.uuid <> $current_episode_uuid
RETURN e.uuid AS uuid
ORDER BY e.valid_at DESC, e.created_at DESC
LIMIT 1`,
		},
		{
			name:     "mentioned nodes",
			got:      qMentionedNodes,
			required: []string{"\nRETURN DISTINCT\n"},
			want: `
MATCH (episode:Episodic)-[:MENTIONS]->(n:Entity)
WHERE episode.uuid IN $uuids
RETURN DISTINCT
n.uuid AS uuid,
n.name AS name,
n.group_id AS group_id,
n.created_at AS created_at,
n.summary AS summary,
labels(n) AS labels,
properties(n) AS attributes`,
		},
		{
			name: "node episode count",
			got:  qNodeEpisodeCount,
			want: `
MATCH (e:Episodic)-[:MENTIONS]->(n:Entity {uuid: $uuid})
RETURN count(*) AS episode_count`,
		},
		{
			name:     "episodes by node",
			got:      qEpisodesByNode,
			required: []string{"\nRETURN DISTINCT\n"},
			want: `
MATCH (e:Episodic)-[r:MENTIONS]->(n:Entity {uuid: $entity_node_uuid})
RETURN DISTINCT
e.uuid AS uuid,
e.name AS name,
e.group_id AS group_id,
e.created_at AS created_at,
e.source AS source,
e.source_description AS source_description,
e.content AS content,
e.valid_at AS valid_at,
e.entity_edges AS entity_edges`,
		},
		{
			name: "delete entity edges",
			got:  qDeleteEntityEdges,
			want: `
MATCH (n)-[e:MENTIONS|RELATES_TO|HAS_MEMBER]->(m)
WHERE e.uuid IN $uuids
DELETE e`,
		},
		{
			name:      "delete entity nodes",
			got:       qDeleteEntityNodes,
			required:  []string{":Entity"},
			forbidden: []string{":Episodic", ":Community"},
			want: `
MATCH (n:Entity)
WHERE n.uuid IN $uuids
DETACH DELETE n`,
		},
		{
			name: "delete episode",
			got:  qDeleteEpisode,
			want: `
MATCH (n {uuid: $uuid})
WHERE n:Entity OR n:Episodic OR n:Community
OPTIONAL MATCH (n)-[r]-()
WITH collect(r.uuid) AS edge_uuids, n
DETACH DELETE n
RETURN edge_uuids`,
		},
		{
			name: "retrieve episodes window",
			got:  qRetrieveEpisodesWindow,
			want: `
MATCH (e:Episodic)
WHERE e.valid_at <= $reference_time
AND e.group_id IN $group_ids%s
RETURN
e.uuid AS uuid,
e.name AS name,
e.group_id AS group_id,
e.created_at AS created_at,
e.source AS source,
e.source_description AS source_description,
e.content AS content,
e.valid_at AS valid_at,
e.entity_edges AS entity_edges
ORDER BY e.valid_at DESC, e.created_at DESC
LIMIT $num_episodes`,
		},
		{
			name: "retrieve episodes saga",
			got:  qRetrieveEpisodesSaga,
			want: `
MATCH (s:Saga {name: $saga_name, group_id: $group_id})-[:HAS_EPISODE]->(e:Episodic)
WHERE e.valid_at <= $reference_time%s
RETURN
e.uuid AS uuid,
e.name AS name,
e.group_id AS group_id,
e.created_at AS created_at,
e.source AS source,
e.source_description AS source_description,
e.content AS content,
e.valid_at AS valid_at,
e.entity_edges AS entity_edges
ORDER BY e.valid_at DESC, e.created_at DESC
LIMIT $num_episodes`,
		},
		{
			name:      "delete relates-to edges",
			got:       qDeleteRelatesToEdges,
			required:  []string{"RELATES_TO", "DELETE e"},
			forbidden: []string{"MENTIONS", "HAS_MEMBER"},
			want: `
MATCH (n:Entity)-[e:RELATES_TO]->(m:Entity)
WHERE e.uuid IN $uuids
DELETE e`,
		},
		{
			name:      "delete episodic node",
			got:       qDeleteEpisodicNode,
			required:  []string{":Episodic", "DETACH DELETE", "RETURN edge_uuids"},
			forbidden: []string{":Entity", ":Community"},
			want: `
MATCH (n:Episodic {uuid: $uuid})
OPTIONAL MATCH (n)-[r]-()
WITH collect(r.uuid) AS edge_uuids, n
DETACH DELETE n
RETURN edge_uuids`,
		},
		{
			name: "community group entities",
			got:  qCommunityGroupEntities,
			want: `
MATCH (n:Entity)
WHERE n.group_id IN $group_ids
RETURN
n.uuid AS uuid,
n.name AS name,
n.group_id AS group_id,
n.created_at AS created_at,
n.summary AS summary,
labels(n) AS labels,
properties(n) AS attributes`,
		},
		{
			name: "community neighbors",
			got:  qCommunityNeighbors,
			want: `
MATCH (n:Entity {group_id: $group_id, uuid: $uuid})-[e:RELATES_TO]-(m: Entity {group_id: $group_id})
WITH count(e) AS count, m.uuid AS uuid
RETURN
uuid,
count`,
		},
		{
			name: "community remove",
			got:  qCommunityRemove,
			want: `
MATCH (c:Community)
WHERE c.group_id IN $group_ids
DETACH DELETE c`,
		},
		{
			name: "membership community",
			got:  qMembershipCommunity,
			want: `
MATCH (c:Community)-[:HAS_MEMBER]->(n:Entity {uuid: $entity_uuid})
RETURN
c.uuid AS uuid,
c.name AS name,
c.group_id AS group_id,
c.created_at AS created_at,
c.name_embedding AS name_embedding,
c.summary AS summary`,
		},
		{
			name: "neighbor communities",
			got:  qNeighborCommunities,
			want: `
MATCH (c:Community)-[:HAS_MEMBER]->(m:Entity)-[:RELATES_TO]-(n:Entity {uuid: $entity_uuid})
RETURN
c.uuid AS uuid,
c.name AS name,
c.group_id AS group_id,
c.created_at AS created_at,
c.name_embedding AS name_embedding,
c.summary AS summary`,
		},
		{
			name: "community endpoints labeled",
			got:  qCommunityEndpointsLabeled,
			want: `
MATCH (community:Community {uuid: $community_uuid})
MATCH (node:Entity {uuid: $entity_uuid})
RETURN community.uuid AS community_uuid, node.uuid AS entity_uuid`,
		},
		{
			name: "community endpoints unlabeled",
			got:  qCommunityEndpointsUnlabeled,
			want: `
MATCH (community:Community {uuid: $community_uuid})
MATCH (node {uuid: $entity_uuid})
RETURN community.uuid AS community_uuid, node.uuid AS entity_uuid`,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			if tc.got != tc.want {
				t.Fatalf("statement text drifted from its pre-move value\n got: %q\nwant: %q", tc.got, tc.want)
			}
			for _, want := range tc.required {
				if !strings.Contains(tc.got, want) {
					t.Errorf("statement must contain %q:\n%s", want, tc.got)
				}
			}
			for _, banned := range tc.forbidden {
				if strings.Contains(tc.got, banned) {
					t.Errorf("statement must not contain %q:\n%s", banned, tc.got)
				}
			}
		})
	}
}

// TestDeleteRelatesToEdgesEmptyInputSkipsDispatch pins the contract-level
// no-op: a nil or empty UUID list dispatches no statement, so the two shapes
// never reach the server as a pointless round trip.
func TestDeleteRelatesToEdgesEmptyInputSkipsDispatch(t *testing.T) {
	t.Parallel()
	root, err := New(Config{
		Addr:            "unused-local",
		VectorDimension: 4,
		Metric:          "cosine",
		ConnectTimeout:  100 * time.Millisecond,
		ReadTimeout:     100 * time.Millisecond,
		WriteTimeout:    100 * time.Millisecond,
		QueryTimeout:    100 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("New: %v", err)
	}
	t.Cleanup(func() { _ = root.Close() })

	group := "fixturegroup"
	deletion := NewFalkorPersistence(root).Scope(&group).Deletion()
	if err := deletion.DeleteRelatesToEdges(t.Context(), nil); err != nil {
		t.Fatalf("a nil uuid list must be a no-op, got %v", err)
	}
	if err := deletion.DeleteRelatesToEdges(t.Context(), []string{}); err != nil {
		t.Fatalf("an empty uuid list must be a no-op, got %v", err)
	}
	if err := deletion.DeleteRelatesToEdges(t.Context(), []string{"uuid-1"}); err == nil {
		t.Fatal("a non-empty list must reach dispatch and fail against the unreachable address")
	} else {
		var gErr *grapherr.Error
		if !errors.As(err, &gErr) {
			t.Fatalf("dispatch against an unreachable address must surface a classified error, got %v", err)
		}
	}
}
