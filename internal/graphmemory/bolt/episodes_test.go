package bolt

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

// windowRow scripts one episode row of a window read with an explicit validity
// timestamp, which is what the statement orders on.
func windowRow(uuid, validAt string) map[string]any {
	row := episodeRow(uuid, "g1")
	row["valid_at"] = validAt
	return row
}

// scriptedRows answers every dispatch with the same row set.
func scriptedRows(rows ...map[string]any) func(string, map[string]any) ([]map[string]any, error) {
	return func(string, map[string]any) ([]map[string]any, error) {
		return rows, nil
	}
}

// episodeUUIDsOf projects the UUIDs of an episode slice.
func episodeUUIDsOf(episodes []models.EpisodicNode) []string {
	out := make([]string, len(episodes))
	for i, episode := range episodes {
		out[i] = episode.UUID
	}
	return out
}

func TestEpisodeWindowOrder(t *testing.T) {
	ctx := context.Background()
	source := models.SourceMessage

	t.Run("group window reverses newest-first rows into chronological order", func(t *testing.T) {
		h := newNodeHarness(t)
		h.fake.respond = scriptedRows(
			windowRow("u3", "2026-01-01T12:00:00+00:00"),
			windowRow("u2", "2026-01-01T11:00:00+00:00"),
			windowRow("u1", "2026-01-01T10:00:00+00:00"),
		)
		episodes, err := h.store.RetrieveEpisodeWindow(ctx, "g1", testTime(), 3, &source)
		if err != nil {
			t.Fatalf("RetrieveEpisodeWindow: %v", err)
		}
		if got := episodeUUIDsOf(episodes); !slices.Equal(got, []string{"u1", "u2", "u3"}) {
			t.Fatalf("returned %v, want the statement order reversed into u1, u2, u3", got)
		}
		statement := h.fake.statements()[0]
		for _, fragment := range []string{
			"MATCH (e:Episodic {group_id: $group_id})",
			"WHERE e.valid_at <= $reference_time",
			"AND e.source = $source",
			"ORDER BY e.valid_at DESC, e.created_at DESC",
			"LIMIT $num_episodes",
		} {
			if !strings.Contains(statement.query, fragment) {
				t.Fatalf("window statement lacks %q: %s", fragment, statement.query)
			}
		}
		if got := statement.params["reference_time"]; got != utils.FormatPythonISO(testTime()) {
			t.Fatalf("reference_time param = %v, want the ISO string", got)
		}
		if got := statement.params["num_episodes"]; got != 3 {
			t.Fatalf("num_episodes param = %v, want 3", got)
		}
		if got := statement.params["source"]; got != string(source) {
			t.Fatalf("source param = %v, want %q", got, source)
		}
		if got := statement.params["group_id"]; got != "g1" {
			t.Fatalf("group_id param = %v, want g1", got)
		}
	})

	t.Run("no source filter leaves the clause out", func(t *testing.T) {
		h := newNodeHarness(t)
		h.fake.respond = scriptedRows(windowRow("u1", "2026-01-01T10:00:00+00:00"))
		if _, err := h.store.RetrieveEpisodeWindow(ctx, "g1", testTime(), 1, nil); err != nil {
			t.Fatalf("RetrieveEpisodeWindow: %v", err)
		}
		statement := h.fake.statements()[0]
		if strings.Contains(statement.query, "$source") {
			t.Fatalf("unfiltered window carries a source predicate: %s", statement.query)
		}
		if _, present := statement.params["source"]; present {
			t.Fatalf("unfiltered window carries a source parameter: %v", statement.params)
		}
	})

	t.Run("saga window keeps the partition on every matched element", func(t *testing.T) {
		h := newNodeHarness(t)
		h.fake.respond = scriptedRows(
			windowRow("u2", "2026-01-01T11:00:00+00:00"),
			windowRow("u1", "2026-01-01T10:00:00+00:00"),
		)
		episodes, err := h.store.RetrieveEpisodeWindowSaga(ctx, "g1", "chain", testTime(), 2, nil)
		if err != nil {
			t.Fatalf("RetrieveEpisodeWindowSaga: %v", err)
		}
		if got := episodeUUIDsOf(episodes); !slices.Equal(got, []string{"u1", "u2"}) {
			t.Fatalf("returned %v, want the statement order reversed", got)
		}
		statement := h.fake.statements()[0]
		for _, fragment := range []string{
			"MATCH (s:Saga {name: $saga_name, group_id: $group_id})",
			"-[:HAS_EPISODE {group_id: $group_id}]->",
			"(e:Episodic {group_id: $group_id})",
			"ORDER BY e.valid_at DESC, e.created_at DESC",
			"LIMIT $num_episodes",
		} {
			if !strings.Contains(statement.query, fragment) {
				t.Fatalf("saga window statement lacks %q: %s", fragment, statement.query)
			}
		}
		if got := statement.params["saga_name"]; got != "chain" {
			t.Fatalf("saga_name param = %v, want chain", got)
		}
	})
}

func TestMentionedNodesDistinct(t *testing.T) {
	ctx := context.Background()

	t.Run("empty episode list dispatches nothing", func(t *testing.T) {
		h := newNodeHarness(t)
		nodes, err := h.store.MentionedNodes(ctx, "g1", nil)
		if err != nil {
			t.Fatalf("MentionedNodes: %v", err)
		}
		if nodes != nil {
			t.Fatalf("empty list returned %v, want nil", nodes)
		}
		if got := h.fake.statements(); len(got) != 0 {
			t.Fatalf("empty list dispatched %d statements", len(got))
		}
	})

	t.Run("replayed mentions collapse to one node per entity", func(t *testing.T) {
		h := newNodeHarness(t)
		// Two MENTIONS rows pointing at one entity collapse to a single row
		// because the statement is DISTINCT; the fake answers per that shape.
		h.fake.respond = scriptedRows(entityRow("n1", "g1"))
		nodes, err := h.store.MentionedNodes(ctx, "g1", []string{"e1", "e1"})
		if err != nil {
			t.Fatalf("MentionedNodes: %v", err)
		}
		if len(nodes) != 1 {
			t.Fatalf("returned %d nodes, want one", len(nodes))
		}
		statement := h.fake.statements()[0]
		// The positive control proves the text really is inspected.
		if !strings.Contains(statement.query, "MATCH") {
			t.Fatalf("positive control failed: %s is not a read", statement.query)
		}
		for _, fragment := range []string{
			"MATCH (episode:Episodic {group_id: $group_id})-[:MENTIONS {group_id: $group_id}]->(n:Entity {group_id: $group_id})",
			"WHERE episode.uuid IN $uuids",
			"RETURN DISTINCT",
		} {
			if !strings.Contains(statement.query, fragment) {
				t.Fatalf("mentions traversal lacks %q: %s", fragment, statement.query)
			}
		}
	})
}

func TestEpisodesByNode(t *testing.T) {
	ctx := context.Background()
	h := newNodeHarness(t)
	h.fake.respond = scriptedRows(episodeRow("e1", "g1"))
	episodes, err := h.store.EpisodesByNode(ctx, "g1", "n1")
	if err != nil {
		t.Fatalf("EpisodesByNode: %v", err)
	}
	if len(episodes) != 1 {
		t.Fatalf("returned %d episodes, want one", len(episodes))
	}
	statement := h.fake.statements()[0]
	for _, fragment := range []string{
		"MATCH (e:Episodic {group_id: $group_id})-[:MENTIONS {group_id: $group_id}]->(n:Entity {uuid: $entity_node_uuid, group_id: $group_id})",
		"RETURN DISTINCT",
	} {
		if !strings.Contains(statement.query, fragment) {
			t.Fatalf("episodes-by-node statement lacks %q: %s", fragment, statement.query)
		}
	}
	if got := statement.params["entity_node_uuid"]; got != "n1" {
		t.Fatalf("entity_node_uuid param = %v, want n1", got)
	}

	h.fake.reset()
	if _, err := h.store.EpisodesByNode(ctx, "g1", ""); err == nil {
		t.Fatal("an empty node UUID was accepted")
	}
	if got := h.fake.statements(); len(got) != 0 {
		t.Fatalf("the rejected call dispatched %d statements", len(got))
	}
}

func TestNodeEpisodeCount(t *testing.T) {
	ctx := context.Background()

	t.Run("counts the mentions of one entity", func(t *testing.T) {
		h := newNodeHarness(t)
		h.fake.respond = scriptedRows(map[string]any{"episode_count": int64(3)})
		count, err := h.store.NodeEpisodeCount(ctx, "g1", "n1")
		if err != nil {
			t.Fatalf("NodeEpisodeCount: %v", err)
		}
		if count != 3 {
			t.Fatalf("count = %d, want 3", count)
		}
		statement := h.fake.statements()[0]
		for _, fragment := range []string{
			"MATCH (e:Episodic {group_id: $group_id})-[:MENTIONS {group_id: $group_id}]->(n:Entity {uuid: $uuid, group_id: $group_id})",
			"RETURN count(*) AS episode_count",
		} {
			if !strings.Contains(statement.query, fragment) {
				t.Fatalf("count statement lacks %q: %s", fragment, statement.query)
			}
		}
	})

	t.Run("no rows is an inconsistency error naming the node", func(t *testing.T) {
		h := newNodeHarness(t)
		_, err := h.store.NodeEpisodeCount(ctx, "g1", "n1")
		if err == nil {
			t.Fatal("a lost count row was read as zero")
		}
		typed, ok := errors.AsType[*grapherr.Error](err)
		if !ok || typed.Kind != grapherr.KindQuery {
			t.Fatalf("error kind = %v, want query: %v", typed, err)
		}
		for _, fragment := range []string{"n1", `"g1"`, "Entity"} {
			if !strings.Contains(err.Error(), fragment) {
				t.Fatalf("error lacks %q: %v", fragment, err)
			}
		}
	})

	t.Run("a non-integer count column is a decode error", func(t *testing.T) {
		h := newNodeHarness(t)
		h.fake.respond = scriptedRows(map[string]any{"episode_count": "three"})
		if _, err := h.store.NodeEpisodeCount(ctx, "g1", "n1"); err == nil {
			t.Fatal("a string count column decoded as a count")
		}
	})

	t.Run("empty uuid dispatches nothing", func(t *testing.T) {
		h := newNodeHarness(t)
		if _, err := h.store.NodeEpisodeCount(ctx, "g1", ""); err == nil {
			t.Fatal("an empty node UUID was accepted")
		}
		if got := h.fake.statements(); len(got) != 0 {
			t.Fatalf("the rejected call dispatched %d statements", len(got))
		}
	})
}

func TestSaveEpisodeGetOrUpdate(t *testing.T) {
	ctx := context.Background()
	stored := models.EpisodicNode{
		UUID:        "e1",
		GroupID:     "g1",
		Name:        "stored name",
		Content:     "stored content",
		Source:      models.SourceText,
		ValidAt:     testTime(),
		CreatedAt:   testTime(),
		EntityEdges: []string{"old"},
	}

	t.Run("existing identity keeps the stored content and replaces the edges", func(t *testing.T) {
		state := newGraphState()
		h := newNodeHarness(t)
		h.fake.respond = state.respond
		if err := h.store.SaveEpisodeBatch(ctx, []models.EpisodicNode{stored}); err != nil {
			t.Fatalf("seeding the stored episode: %v", err)
		}

		caller := stored
		caller.Name = "caller name"
		caller.Content = "caller content"
		caller.EntityEdges = []string{"new"}
		effective, err := h.store.SaveEpisodeGetOrUpdate(ctx, caller)
		if err != nil {
			t.Fatalf("SaveEpisodeGetOrUpdate: %v", err)
		}
		if effective.Content != stored.Content || effective.Name != stored.Name {
			t.Fatalf("effective episode = %+v, want the stored content to win", effective)
		}
		if !slices.Equal(effective.EntityEdges, []string{"new"}) {
			t.Fatalf("effective entity_edges = %v, want the caller's list", effective.EntityEdges)
		}
		writes := h.fake.writes()
		last := writes[len(writes)-1]
		rows, _ := last.params["episodes"].([]any)
		row, ok := rows[0].(map[string]any)
		if !ok {
			t.Fatalf("episode row is %T, want a property map", rows[0])
		}
		if row["content"] != stored.Content {
			t.Fatalf("persisted content = %v, want the stored content", row["content"])
		}
		persisted, ok := row["entity_edges"].([]string)
		if !ok || !slices.Equal(persisted, []string{"new"}) {
			t.Fatalf("persisted entity_edges = %#v, want the caller's list replacing the stored one", row["entity_edges"])
		}
	})

	t.Run("new identity stores the caller's episode as given", func(t *testing.T) {
		state := newGraphState()
		h := newNodeHarness(t)
		h.fake.respond = state.respond

		fresh := stored
		fresh.UUID = "e2"
		fresh.Content = "fresh content"
		fresh.EntityEdges = []string{"a", "b"}
		effective, err := h.store.SaveEpisodeGetOrUpdate(ctx, fresh)
		if err != nil {
			t.Fatalf("SaveEpisodeGetOrUpdate: %v", err)
		}
		if effective.Content != fresh.Content || !slices.Equal(effective.EntityEdges, fresh.EntityEdges) {
			t.Fatalf("effective episode = %+v, want the caller's episode", effective)
		}
		writes := h.fake.writes()
		rows, _ := writes[len(writes)-1].params["episodes"].([]any)
		row, _ := rows[0].(map[string]any)
		if row["content"] != fresh.Content {
			t.Fatalf("persisted content = %v, want the caller's content", row["content"])
		}
	})

	rejections := []struct {
		name string
		roll func(*models.EpisodicNode)
	}{
		{name: "empty uuid", roll: func(episode *models.EpisodicNode) { episode.UUID = "" }},
		{name: "empty entity edge uuid", roll: func(episode *models.EpisodicNode) { episode.EntityEdges = []string{"a", ""} }},
	}
	for _, tc := range rejections {
		t.Run(tc.name+" is rejected before dispatch", func(t *testing.T) {
			h := newNodeHarness(t)
			episode := stored
			tc.roll(&episode)
			err := func() error {
				_, err := h.store.SaveEpisodeGetOrUpdate(ctx, episode)
				return err
			}()
			mustValidation(t, err)
			if got := h.fake.statements(); len(got) != 0 {
				t.Fatalf("the rejection dispatched %d statements", len(got))
			}
		})
	}
}

func TestPriorEpisodes(t *testing.T) {
	ctx := context.Background()
	h := newNodeHarness(t)
	h.fake.respond = scriptedRows(
		windowRow("u2", "2026-01-01T11:00:00+00:00"),
		windowRow("u1", "2026-01-01T10:00:00+00:00"),
	)
	episodes, err := h.store.PriorEpisodes(ctx, "g1", testTime(), models.SourceMessage, 2)
	if err != nil {
		t.Fatalf("PriorEpisodes: %v", err)
	}
	if got := episodeUUIDsOf(episodes); !slices.Equal(got, []string{"u1", "u2"}) {
		t.Fatalf("returned %v, want the statement order reversed", got)
	}
	statement := h.fake.statements()[0]
	for _, fragment := range []string{
		"MATCH (e:Episodic {group_id: $group_id})",
		"WHERE e.valid_at <= $reference_time AND e.source = $source",
		"ORDER BY e.valid_at DESC, e.created_at DESC",
		"LIMIT $num_episodes",
	} {
		if !strings.Contains(statement.query, fragment) {
			t.Fatalf("prior-episodes statement lacks %q: %s", fragment, statement.query)
		}
	}
	for key, want := range map[string]any{
		"group_id":       "g1",
		"source":         string(models.SourceMessage),
		"reference_time": utils.FormatPythonISO(testTime()),
		"num_episodes":   2,
	} {
		if got := statement.params[key]; got != want {
			t.Fatalf("%s param = %v, want %v", key, got, want)
		}
	}
}

func TestSagaPreviousEpisode(t *testing.T) {
	ctx := context.Background()

	t.Run("absent chain predecessor reports not found without failing", func(t *testing.T) {
		h := newNodeHarness(t)
		uuid, found, err := h.store.SagaPreviousEpisode(ctx, "g1", "s1", "e2")
		if err != nil {
			t.Fatalf("SagaPreviousEpisode: %v", err)
		}
		if found || uuid != "" {
			t.Fatalf("absent predecessor returned (%q, %t), want (\"\", false)", uuid, found)
		}
	})

	t.Run("predecessor carries the complete saga identity", func(t *testing.T) {
		h := newNodeHarness(t)
		h.fake.respond = scriptedRows(map[string]any{"uuid": "e1"})
		uuid, found, err := h.store.SagaPreviousEpisode(ctx, "g1", "s1", "e2")
		if err != nil {
			t.Fatalf("SagaPreviousEpisode: %v", err)
		}
		if !found || uuid != "e1" {
			t.Fatalf("predecessor = (%q, %t), want (e1, true)", uuid, found)
		}
		statement := h.fake.statements()[0]
		for _, fragment := range []string{
			"MATCH (s:Saga {uuid: $saga_uuid, group_id: $group_id})",
			"-[:HAS_EPISODE {group_id: $group_id}]->(e:Episodic {group_id: $group_id})",
			"WHERE e.uuid <> $current_episode_uuid",
			"ORDER BY e.valid_at DESC, e.created_at DESC",
			"LIMIT 1",
		} {
			if !strings.Contains(statement.query, fragment) {
				t.Fatalf("saga-previous statement lacks %q: %s", fragment, statement.query)
			}
		}
	})

	t.Run("empty current episode asks for the chain head", func(t *testing.T) {
		h := newNodeHarness(t)
		h.fake.respond = scriptedRows(map[string]any{"uuid": "e9"})
		if _, _, err := h.store.SagaPreviousEpisode(ctx, "g1", "s1", ""); err != nil {
			t.Fatalf("SagaPreviousEpisode: %v", err)
		}
		if got := h.fake.statements()[0].params["current_episode_uuid"]; got != "" {
			t.Fatalf("current_episode_uuid param = %v, want the empty chain head", got)
		}
	})

	t.Run("empty saga uuid is rejected before dispatch", func(t *testing.T) {
		h := newNodeHarness(t)
		if _, _, err := h.store.SagaPreviousEpisode(ctx, "g1", "", "e1"); err == nil {
			t.Fatal("an empty saga UUID was accepted")
		}
		if got := h.fake.statements(); len(got) != 0 {
			t.Fatalf("the rejection dispatched %d statements", len(got))
		}
	})
}

func TestVectorColumnDecodesThroughCodec(t *testing.T) {
	// Every vector column this adapter reads goes through the codec, which
	// narrows the driver's float list back to the model's float32 vector.
	row := map[string]any{"name_embedding": []any{float64(0.5), float64(-2)}}
	vec, err := rowVector(row, "name_embedding", recordCommunityNode)
	if err != nil {
		t.Fatalf("rowVector: %v", err)
	}
	if !slices.Equal(vec, []float32{0.5, -2}) {
		t.Fatalf("decoded vector = %v, want [0.5 -2]", vec)
	}
}
