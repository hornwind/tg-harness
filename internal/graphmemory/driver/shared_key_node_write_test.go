package driver

import (
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

func sharedKeyEpisode(uuid, groupID string) models.EpisodicNode {
	return models.EpisodicNode{
		UUID:              uuid,
		GroupID:           groupID,
		Name:              "episode",
		Content:           "body",
		Source:            models.SourceMessage,
		SourceDescription: "test",
		CreatedAt:         time.Date(2026, 10, 31, 9, 0, 0, 0, time.UTC),
		ValidAt:           time.Date(2026, 10, 31, 9, 0, 0, 0, time.UTC),
	}
}

func sharedKeyCommunity(uuid, groupID string) models.CommunityNode {
	return models.CommunityNode{
		UUID:          uuid,
		GroupID:       groupID,
		Name:          "community",
		NameEmbedding: repoVec(),
		CreatedAt:     time.Date(2026, 10, 31, 9, 0, 0, 0, time.UTC),
	}
}

func sharedKeySaga(uuid, groupID string) models.SagaNode {
	return models.SagaNode{
		UUID:      uuid,
		GroupID:   groupID,
		Name:      "saga",
		CreatedAt: time.Date(2026, 10, 31, 9, 0, 0, 0, time.UTC),
	}
}

// On the shared default_db key, every node write entry point must reject a
// row carrying another logical group before any read or write is dispatched.
func TestSharedKeyNodeWritesRejectForeignGroupBeforeDispatch(t *testing.T) {
	t.Parallel()
	_, view := sharedGraphView(t, nil)

	entity := validNode("n1")
	entity.GroupID = "foreign"
	episode := sharedKeyEpisode("ep1", "foreign")
	community := sharedKeyCommunity("c1", "foreign")
	saga := sharedKeySaga("s1", "foreign")

	cases := []struct {
		name string
		run  func(*repoRecordingExecutor) error
	}{
		{"entity batch", func(exec *repoRecordingExecutor) error {
			return (&EntityNodeRepo{view: view, exec: exec}).SaveBatch(t.Context(), []models.EntityNode{entity})
		}},
		{"entity merge", func(exec *repoRecordingExecutor) error {
			return (&EntityNodeRepo{view: view, exec: exec}).MergeAttributesAdditive(t.Context(), entity)
		}},
		{"episode batch", func(exec *repoRecordingExecutor) error {
			return (&EpisodicNodeRepo{view: view, exec: exec}).SaveBatch(t.Context(), []models.EpisodicNode{episode})
		}},
		{"community batch", func(exec *repoRecordingExecutor) error {
			return (&CommunityNodeRepo{view: view, exec: exec}).SaveBatch(t.Context(), []models.CommunityNode{community})
		}},
		{"saga batch", func(exec *repoRecordingExecutor) error {
			return (&SagaNodeRepo{view: view, exec: exec}).SaveBatch(t.Context(), []models.SagaNode{saga})
		}},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			exec := newRecordingExecutor()
			exec.respond = respondEntityReads(nil)
			if err := tc.run(exec); err == nil {
				t.Fatal("foreign group row must be rejected")
			} else {
				wantValidationError(t, err)
			}
			if exec.statementCount() != 0 {
				t.Fatalf("rejection must precede any read or write, got %d statements", exec.statementCount())
			}
		})
	}

	t.Run("literal default_db view rejects reserved row", func(t *testing.T) {
		literal := defaultGraphKey
		_, literalView := sharedGraphView(t, &literal)
		exec := newRecordingExecutor()
		exec.respond = respondEntityReads(nil)
		reserved := validNode("n1")
		reserved.GroupID = unsetGroupID
		err := (&EntityNodeRepo{view: literalView, exec: exec}).Save(t.Context(), reserved)
		wantValidationError(t, err)
		if exec.statementCount() != 0 {
			t.Fatalf("rejection must precede any read or write, got %d statements", exec.statementCount())
		}
	})
}

// Rows matching the shared view's logical group keep writing to that
// partition, including the literal default_db group distinct from the
// reserved "_" partition.
func TestSharedKeyNodeWritesAcceptMatchingGroup(t *testing.T) {
	t.Parallel()
	for _, tc := range []struct {
		name    string
		group   *string
		groupID string
	}{
		{"unset group", nil, unsetGroupID},
		{"literal default_db group", new(defaultGraphKey), defaultGraphKey},
	} {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			_, view := sharedGraphView(t, tc.group)

			entity := validNode("n1")
			entity.GroupID = tc.groupID
			entityExec := newRecordingExecutor()
			entityExec.respond = respondEntityReads(nil)
			repo := &EntityNodeRepo{view: view, exec: entityExec}
			if err := repo.SaveBatch(t.Context(), []models.EntityNode{entity}); err != nil {
				t.Fatalf("entity SaveBatch: %v", err)
			}
			assertSingleWriteRowGroup(t, entityExec, "nodes", tc.groupID)

			mergeExec := newRecordingExecutor()
			mergeExec.respond = respondEntityReads(nil)
			mergeRepo := &EntityNodeRepo{view: view, exec: mergeExec}
			if err := mergeRepo.MergeAttributesAdditive(t.Context(), entity); err != nil {
				t.Fatalf("MergeAttributesAdditive: %v", err)
			}
			assertSingleWriteRowGroup(t, mergeExec, "nodes", tc.groupID)

			episodeExec := newRecordingExecutor()
			if err := (&EpisodicNodeRepo{view: view, exec: episodeExec}).SaveBatch(
				t.Context(), []models.EpisodicNode{sharedKeyEpisode("ep1", tc.groupID)},
			); err != nil {
				t.Fatalf("episode SaveBatch: %v", err)
			}
			assertSingleWriteRowGroup(t, episodeExec, "episodes", tc.groupID)

			communityExec := newRecordingExecutor()
			if err := (&CommunityNodeRepo{view: view, exec: communityExec}).SaveBatch(
				t.Context(), []models.CommunityNode{sharedKeyCommunity("c1", tc.groupID)},
			); err != nil {
				t.Fatalf("community SaveBatch: %v", err)
			}
			assertFlatWriteGroup(t, communityExec, tc.groupID)

			sagaExec := newRecordingExecutor()
			if err := (&SagaNodeRepo{view: view, exec: sagaExec}).SaveBatch(
				t.Context(), []models.SagaNode{sharedKeySaga("s1", tc.groupID)},
			); err != nil {
				t.Fatalf("saga SaveBatch: %v", err)
			}
			assertFlatWriteGroup(t, sagaExec, tc.groupID)
		})
	}
}

func assertSingleWriteRowGroup(t *testing.T, exec *repoRecordingExecutor, listKey, want string) {
	t.Helper()
	writes := exec.writes()
	if len(writes) != 1 {
		t.Fatalf("expected exactly one write, got %d", len(writes))
	}
	row := writes[0].params[listKey].([]any)[0].(map[string]any)
	if got := row["group_id"]; got != want {
		t.Fatalf("row group_id = %v, want %q", got, want)
	}
}

func assertFlatWriteGroup(t *testing.T, exec *repoRecordingExecutor, want string) {
	t.Helper()
	writes := exec.writes()
	if len(writes) != 1 {
		t.Fatalf("expected exactly one write, got %d", len(writes))
	}
	if got := writes[0].params["group_id"]; got != want {
		t.Fatalf("row group_id = %v, want %q", got, want)
	}
}

// Dedicated keys hold one logical group and keep their previous behavior.
func TestDedicatedKeyNodeWriteKeepsGroupMismatchAllowed(t *testing.T) {
	t.Parallel()
	exec := newRecordingExecutor()
	exec.respond = respondEntityReads(nil)
	node := validNode("n1")
	node.GroupID = "other-group"
	if err := repoWith(t, exec).EntityNodes().Save(t.Context(), node); err != nil {
		t.Fatalf("dedicated-key Save: %v", err)
	}
	if writes := exec.writes(); len(writes) != 1 {
		t.Fatalf("dedicated-key Save dispatched %d writes, want 1", len(writes))
	}
}
