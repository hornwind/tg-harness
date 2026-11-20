package memory

import (
	"reflect"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// The port is the one operation contract shared by the adapter and every
// scripted fake; this pin fails if a seam is renamed or dropped.
func TestEnginePortOperationSet(t *testing.T) {
	pt := reflect.TypeFor[EnginePort]()
	got := map[string]bool{}
	for i := range pt.NumMethod() {
		got[pt.Method(i).Name] = true
	}
	want := []string{
		"AddEpisode", "Search", "RetrieveEpisodes", "DeleteEntityEdge", "DeleteEntityNode",
		"GetNodesByUUIDs", "GetEpisodeEntities", "DeleteEpisode", "AddTriplet",
	}
	for _, name := range want {
		assert.Truef(t, got[name], "EnginePort must declare %s", name)
	}
	assert.Len(t, got, len(want), "EnginePort declares exactly nine operations")
}

func TestFakeSearchPortGetEpisodeEntities(t *testing.T) {
	scripted := graphmemory.EpisodeContents{
		Nodes: []models.EntityNode{{UUID: "node-1"}},
		Edges: []models.EntityEdge{{UUID: "edge-1"}},
	}
	f := &fakeSearchPort{episodeContents: scripted}

	uuids := []string{"ep-1", "ep-2"}
	got, err := f.GetEpisodeEntities(t.Context(), "42", uuids)
	require.NoError(t, err)
	assert.Equal(t, scripted, got)

	// The recorder copies its input: mutating the caller's slice after
	// the call must not rewrite the record.
	uuids[0] = "mutated"
	require.Len(t, f.episodeEntityCalls, 1)
	assert.Equal(t, "42", f.episodeEntityCalls[0].Group)
	assert.Equal(t, []string{"ep-1", "ep-2"}, f.episodeEntityCalls[0].UUIDs)

	f.episodeEntitiesErr = assert.AnError
	_, err = f.GetEpisodeEntities(t.Context(), "42", nil)
	assert.ErrorIs(t, err, assert.AnError)
}

func TestFakeSearchPortRejectsNewMutations(t *testing.T) {
	f := &fakeSearchPort{}
	_, err := f.DeleteEpisode(t.Context(), new("42"), "ep-1")
	assert.ErrorContains(t, err, "unexpected DeleteEpisode call")
	_, err = f.AddTriplet(t.Context(), graphmemory.ScopedTripletInput{GroupID: "42"})
	assert.ErrorContains(t, err, "unexpected AddTriplet call")
}
