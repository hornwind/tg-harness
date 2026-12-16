package driver

import (
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// On the shared default_db key, every edge write entry point must reject a
// foreign-group row in the batch before any read or write is dispatched.
func TestSharedKeyEdgeWritesRejectForeignGroupBeforeDispatch(t *testing.T) {
	t.Parallel()
	_, view := sharedGraphView(t, nil)

	const (
		matching = "_"
		foreign  = "foreign"
	)
	created := time.Date(2026, 10, 31, 9, 0, 0, 0, time.UTC)

	cases := []struct {
		name       string
		wantMarker bool
		run        func(*repoRecordingExecutor) error
	}{
		{
			name:       "entity batch",
			wantMarker: true,
			run: func(exec *repoRecordingExecutor) error {
				first := validEdge("e-ok")
				first.GroupID = matching
				second := validEdge("e-foreign")
				second.GroupID = foreign
				return (&EdgeRepo{view: view, exec: exec}).SaveEntityEdgeBatch(t.Context(), []models.EntityEdge{first, second})
			},
		},
		{
			name: "mentions batch",
			run: func(exec *repoRecordingExecutor) error {
				return (&EdgeRepo{view: view, exec: exec}).SaveMentionsBatch(t.Context(), []models.MentionsEdge{
					{UUID: "m-ok", GroupID: matching, SourceNodeUUID: "ep-ok", TargetNodeUUID: "n-ok", CreatedAt: created},
					{UUID: "m-foreign", GroupID: foreign, SourceNodeUUID: "ep-foreign", TargetNodeUUID: "n-foreign", CreatedAt: created},
				})
			},
		},
		{
			name: "membership batch",
			run: func(exec *repoRecordingExecutor) error {
				return (&EdgeRepo{view: view, exec: exec}).SaveMembershipBatch(t.Context(), []models.CommunityMembershipEdge{
					{UUID: "cm-ok", GroupID: matching, SourceNodeUUID: "c-ok", TargetNodeUUID: "n-ok", CreatedAt: created},
					{UUID: "cm-foreign", GroupID: foreign, SourceNodeUUID: "c-foreign", TargetNodeUUID: "n-foreign", CreatedAt: created},
				})
			},
		},
		{
			name: "has-episode batch",
			run: func(exec *repoRecordingExecutor) error {
				return (&EdgeRepo{view: view, exec: exec}).SaveHasEpisodeBatch(t.Context(), []models.HasEpisodeEdge{
					{UUID: "he-ok", GroupID: matching, SourceNodeUUID: "s-ok", TargetNodeUUID: "ep-ok", CreatedAt: created},
					{UUID: "he-foreign", GroupID: foreign, SourceNodeUUID: "s-foreign", TargetNodeUUID: "ep-foreign", CreatedAt: created},
				})
			},
		},
		{
			name: "next-episode batch",
			run: func(exec *repoRecordingExecutor) error {
				return (&EdgeRepo{view: view, exec: exec}).SaveNextEpisodeBatch(t.Context(), []models.NextEpisodeEdge{
					{UUID: "ne-ok", GroupID: matching, SourceNodeUUID: "ep-ok", TargetNodeUUID: "ep-next-ok", CreatedAt: created},
					{UUID: "ne-foreign", GroupID: foreign, SourceNodeUUID: "ep-foreign", TargetNodeUUID: "ep-next-foreign", CreatedAt: created},
				})
			},
		},
		{
			name: "episode get or update",
			run: func(exec *repoRecordingExecutor) error {
				episode := sharedKeyEpisode("ep-foreign", foreign)
				_, err := (&EdgeRepo{view: view, exec: exec}).SaveEpisodeGetOrUpdate(t.Context(), episode)
				return err
			},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			exec := newRecordingExecutor()
			exec.respond = respondEntityEdgeReads(nil)
			err := tc.run(exec)
			if err == nil {
				t.Fatal("foreign group row must be rejected")
			}
			wantValidationError(t, err)
			if tc.wantMarker && !markedKnownNoMutation(err) {
				t.Fatalf("rejection must carry the no-mutation proof: %v", err)
			}
			if exec.statementCount() != 0 {
				t.Fatalf("rejection must precede any read or write, got %d statements", exec.statementCount())
			}
		})
	}
}
