package graphmemory

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/stretchr/testify/require"
)

func TestEntityDocumentEmbeddingWrites(t *testing.T) {
	for _, path := range []string{"episode", "bulk"} {
		t.Run(path, func(t *testing.T) {
			env := newScriptedEnv(t)
			var nodes []models.EntityNode
			if path == "episode" {
				result, err := env.add()
				require.NoError(t, err)
				nodes = result.Nodes
			} else {
				env.llm.responses["CombinedExtraction"] = bulkCombinedSimple
				env.llm.responses["BatchEdgeTimestamps"] = bulkTimestamps(1)
				env.llm.responses["SummarizedEntities"] = `{"summaries":[{"name":"Lin Zhao","summary":"A cyclist"},{"name":"Vondelpark","summary":"A park in Amsterdam"}]}`
				result, err := env.g.BulkAddEpisodes(t.Context(), nil, bulkInputs("Lin visits Vondelpark"))
				require.NoError(t, err)
				nodes = result.Nodes
			}
			require.NotEmpty(t, nodes)
			for _, node := range nodes {
				require.NotEmpty(t, node.Summary)
				expected := vectorFor(strings.ReplaceAll(node.Name+"\n"+node.Summary, "\n", " "))
				require.Equal(t, expected, node.NameEmbedding, "entity %s", node.Name)
				stored, ok := helperStoredNode(env.store, node.UUID)
				require.True(t, ok)
				require.Equal(t, expected, stored.NameEmbedding)
			}
		})
	}
}

func TestEntityDocumentMissingVectorPreparation(t *testing.T) {
	env := newScriptedEnv(t)
	nodes := []models.EntityNode{
		{Name: "Aur\nelia", Summary: "server\nbot"},
		{Name: "Saturn"},
		{Name: "Telescope", Summary: " \n "},
	}
	require.NoError(t, env.g.ensureNodeEmbeddings(t.Context(), "test-entity-document", nodes))
	for i, text := range []string{"Aur elia server bot", "Saturn", "Telescope"} {
		require.Equal(t, vectorFor(text), nodes[i].NameEmbedding)
	}
}

func TestEntityDocumentResolutionQuery(t *testing.T) {
	for _, tc := range []struct{ summary, expected string }{
		{summary: "server\nbot", expected: "Alias server bot"},
		{expected: "Alias"},
	} {
		t.Run(tc.expected, func(t *testing.T) {
			env := newScriptedEnv(t)
			canonical := models.EntityNode{UUID: "canonical", Name: "Agent", Summary: "server bot"}
			env.queries.similarity = func(vector []float32) []models.EntityNode {
				if slices.Equal(vector, vectorFor(tc.expected)) {
					return []models.EntityNode{canonical}
				}
				return nil
			}
			candidates, err := env.g.collectNodeCandidates(t.Context(), boundFor(t, env, testGroupID), []models.EntityNode{{Name: "Alias", Summary: tc.summary}})
			require.NoError(t, err)
			require.Equal(t, [][]models.EntityNode{{canonical}}, candidates)
		})
	}
}

func TestTripletEntityDocumentRefresh(t *testing.T) {
	env := newHelpersEnv(t)
	source := helperSeedNode(env.store, "source", "Agent", "old summary")
	source.NameEmbedding = vectorFor("old vector")
	env.store.entities[source.UUID] = source
	source.Summary = "server\nbot"
	target := models.EntityNode{UUID: "target", GroupID: testGroupID, Name: "Saturn", NameEmbedding: vectorFor("provided vector")}
	edge := models.EntityEdge{UUID: "fact", GroupID: testGroupID, Name: "OBSERVES", Fact: "Agent observes Saturn"}
	result, err := env.g.AddTriplet(t.Context(), source, target, edge, nil)
	require.NoError(t, err)
	require.Equal(t, vectorFor("Agent server bot"), result.Nodes[0].NameEmbedding)
	require.Equal(t, vectorFor("Saturn"), result.Nodes[1].NameEmbedding)
	require.Equal(t, vectorFor(edge.Fact), result.Edges[0].FactEmbedding)
	stored, ok := helperStoredNode(env.store, "source")
	require.True(t, ok)
	require.Equal(t, result.Nodes[0].NameEmbedding, stored.NameEmbedding)
}

func TestRebuiltSummaryEntityDocumentRefresh(t *testing.T) {
	for _, fail := range []bool{false, true} {
		name := "success"
		if fail {
			name = "embedding failure"
		}
		t.Run(name, func(t *testing.T) {
			env := newHelpersEnv(t)
			node := seedRebuildSurvivor(env.store, "old summary", 1)
			node.NameEmbedding = vectorFor("old vector")
			env.store.entities[node.UUID] = node
			prior := node
			env.llm.respond = (&summaryBatchResponder{name: node.Name, answer: func(int) string {
				return `{"summaries":[{"name":"node-a","summary":"rebuilt summary"}]}`
			}}).respond
			if fail {
				env.emb.(*fakeEmbedder).fail = func([]string) error { return errors.New("embedding failed") }
			}
			outcome, err := env.g.rebuildSummary(t.Context(), boundFor(t, env, testGroupID), &node, "removed")
			stored, ok := helperStoredNode(env.store, node.UUID)
			require.True(t, ok)
			if fail {
				require.Error(t, err)
				require.Equal(t, summaryOutcomeIncomplete, outcome)
				require.Equal(t, prior, node)
				require.Equal(t, prior, stored)
				require.Zero(t, entityWriteCount(env.store))
				return
			}
			require.NoError(t, err)
			require.Equal(t, summaryOutcomeComplete, outcome)
			require.Equal(t, vectorFor("node-a rebuilt summary"), node.NameEmbedding)
			require.Equal(t, node, stored)
		})
	}
}

func TestIdentityAdoptionEntityDocument(t *testing.T) {
	for _, tc := range []struct{ name, summary, expected string }{
		{name: "agent", summary: "new summary", expected: "Agent new summary"},
		{name: "Agent", expected: "Agent server bot"},
		{name: "Agent", summary: "server bot", expected: "Agent server bot"},
	} {
		t.Run(tc.name+"/"+tc.summary, func(t *testing.T) {
			env := newHelpersEnv(t)
			canonical := helperSeedNode(env.store, "canonical", "Agent", "server bot")
			env.queries.nameCandidates["agent"] = []models.EntityNode{canonical}
			writer := models.EntityNode{UUID: "writer", GroupID: testGroupID, Name: tc.name, Summary: tc.summary}
			writerText := tc.name
			if tc.summary != "" {
				writerText += " " + tc.summary
			}
			writer.NameEmbedding = vectorFor(writerText)
			if writerText == tc.expected {
				env.emb.(*fakeEmbedder).fail = func([]string) error { return errors.New("identical documents must reuse their vector") }
			}
			nodes := []models.EntityNode{writer}
			bound := boundFor(t, env, testGroupID)
			remap, release, err := env.g.adoptStoredIdentities(t.Context(), bound, nodes)
			require.NoError(t, err)
			defer release()
			require.Equal(t, "canonical", remap["writer"])
			require.NoError(t, bound.ops.entities.SaveBatch(t.Context(), nodes))
			stored, ok := helperStoredNode(env.store, "canonical")
			require.True(t, ok)
			require.Equal(t, vectorFor(tc.expected), stored.NameEmbedding)
		})
	}
}

func TestIdentityAdoptionEntityEmbeddingFailureReleasesGuard(t *testing.T) {
	for _, mode := range []string{"error", "cancellation", "panic"} {
		t.Run(mode, func(t *testing.T) {
			env := newHelpersEnv(t)
			canonical := helperSeedNode(env.store, "canonical", "Agent", "server bot")
			env.queries.nameCandidates["agent"] = []models.EntityNode{canonical}
			emb := env.emb.(*fakeEmbedder)
			emb.fail = func([]string) error {
				if mode == "panic" {
					panic("embedding panic")
				}
				if mode == "cancellation" {
					return context.Canceled
				}
				return errors.New("embedding failed")
			}
			writer := models.EntityNode{UUID: "writer", Name: "agent", NameEmbedding: vectorFor("agent")}
			bound := boundFor(t, env, testGroupID)
			var err error
			var recovered any
			func() {
				defer func() { recovered = recover() }()
				var release func()
				_, release, err = env.g.adoptStoredIdentities(t.Context(), bound, []models.EntityNode{writer})
				if release != nil {
					release()
				}
			}()
			if mode == "panic" {
				require.Equal(t, "embedding panic", recovered)
			} else {
				require.Error(t, err)
			}
			require.Zero(t, entityWriteCount(env.store))
			emb.fail = nil
			next := make(chan error, 1)
			go func() {
				_, release, err := env.g.adoptStoredIdentities(t.Context(), bound, []models.EntityNode{writer})
				if release != nil {
					release()
				}
				next <- err
			}()
			select {
			case err := <-next:
				require.NoError(t, err)
			case <-time.After(time.Second):
				t.Fatal("the failed refresh kept the identity guard locked")
			}
		})
	}
}
