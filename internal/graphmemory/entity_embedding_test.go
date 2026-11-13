package graphmemory

import (
	"context"
	"errors"
	"slices"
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
				expected := vectorFor(node.Name)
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
	for i, text := range []string{"Aur elia", "Saturn", "Telescope"} {
		require.Equal(t, vectorFor(text), nodes[i].NameEmbedding)
	}
}

func TestEntityDocumentResolutionQuery(t *testing.T) {
	for _, tc := range []struct {
		name    string
		summary string
	}{
		{name: "with summary", summary: "server\nbot"},
		{name: "without summary"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			env := newScriptedEnv(t)
			canonical := models.EntityNode{UUID: "canonical", Name: "Agent", Summary: "server bot"}
			env.queries.similarity = func(vector []float32) []models.EntityNode {
				if slices.Equal(vector, vectorFor("Alias")) {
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
	t.Run("summary-only change keeps the vector", func(t *testing.T) {
		env := newHelpersEnv(t)
		source := helperSeedNode(env.store, "source", "Agent", "old summary")
		source.NameEmbedding = vectorFor("Agent")
		env.store.mu.Lock()
		env.store.entities[source.UUID] = source
		env.store.mu.Unlock()
		source.Summary = "new summary"
		target := models.EntityNode{UUID: "target", GroupID: testGroupID, Name: "Saturn"}
		edge := models.EntityEdge{UUID: "fact", GroupID: testGroupID, Name: "OBSERVES", Fact: "Agent observes Saturn"}
		env.emb.(*fakeEmbedder).fail = func(texts []string) error {
			for _, text := range texts {
				if text == "Agent" {
					return errors.New("a summary-only change must reuse the name document vector")
				}
			}
			return nil
		}
		result, err := env.g.AddTriplet(t.Context(), source, target, edge, nil)
		require.NoError(t, err)
		require.Equal(t, vectorFor("Agent"), result.Nodes[0].NameEmbedding)
		require.Equal(t, "new summary", result.Nodes[0].Summary)
		stored, ok := helperStoredNode(env.store, "source")
		require.True(t, ok)
		require.Equal(t, vectorFor("Agent"), stored.NameEmbedding)
		require.Equal(t, "new summary", stored.Summary)
	})

	t.Run("missing vector is generated from the name", func(t *testing.T) {
		env := newHelpersEnv(t)
		source := helperSeedNode(env.store, "source", "Agent", "summary")
		target := models.EntityNode{UUID: "target", GroupID: testGroupID, Name: "Saturn"}
		edge := models.EntityEdge{UUID: "fact", GroupID: testGroupID, Name: "OBSERVES", Fact: "Agent observes Saturn"}
		result, err := env.g.AddTriplet(t.Context(), source, target, edge, nil)
		require.NoError(t, err)
		require.Equal(t, vectorFor("Agent"), result.Nodes[0].NameEmbedding)
		require.Equal(t, vectorFor("Saturn"), result.Nodes[1].NameEmbedding)
		require.Equal(t, vectorFor(edge.Fact), result.Edges[0].FactEmbedding)
	})
}

func TestRebuiltSummaryEntityDocumentRefresh(t *testing.T) {
	t.Run("valid name vector keeps the vector and skips the embedder", func(t *testing.T) {
		env := newHelpersEnv(t)
		node := seedRebuildSurvivor(env.store, "old summary", 1)
		node.NameEmbedding = vectorFor(node.Name)
		env.store.mu.Lock()
		env.store.entities[node.UUID] = node
		env.store.mu.Unlock()
		env.llm.respond = (&summaryBatchResponder{name: node.Name, answer: func(int) string {
			return `{"summaries":[{"name":"node-a","summary":"rebuilt summary"}]}`
		}}).respond
		env.emb.(*fakeEmbedder).fail = func([]string) error {
			return errors.New("a summary-only rebuild must not embed the name document")
		}

		outcome, err := env.g.rebuildSummary(t.Context(), boundFor(t, env, testGroupID), &node, "removed")
		require.NoError(t, err)
		require.Equal(t, summaryOutcomeComplete, outcome)
		require.Equal(t, vectorFor("node-a"), node.NameEmbedding)
		require.Equal(t, "rebuilt summary", node.Summary)
		stored, ok := helperStoredNode(env.store, node.UUID)
		require.True(t, ok)
		require.Equal(t, node, stored)
	})

	t.Run("missing vector and embedder failure leave the node untouched", func(t *testing.T) {
		env := newHelpersEnv(t)
		node := seedRebuildSurvivor(env.store, "old summary", 1)
		prior := node
		env.llm.respond = (&summaryBatchResponder{name: node.Name, answer: func(int) string {
			return `{"summaries":[{"name":"node-a","summary":"rebuilt summary"}]}`
		}}).respond
		env.emb.(*fakeEmbedder).fail = func([]string) error { return errors.New("embedding failed") }

		outcome, err := env.g.rebuildSummary(t.Context(), boundFor(t, env, testGroupID), &node, "removed")
		require.Error(t, err)
		require.Equal(t, summaryOutcomeIncomplete, outcome)
		require.Equal(t, prior, node)
		stored, ok := helperStoredNode(env.store, node.UUID)
		require.True(t, ok)
		require.Equal(t, prior, stored)
		require.Zero(t, entityWriteCount(env.store))
	})
}

func TestIdentityAdoptionEntityDocument(t *testing.T) {
	t.Run("summary difference reuses the name document vector", func(t *testing.T) {
		env := newHelpersEnv(t)
		canonical := helperSeedNode(env.store, "canonical", "Agent", "server bot")
		env.queries.nameCandidates["agent"] = []models.EntityNode{canonical}
		writer := models.EntityNode{
			UUID: "writer", GroupID: testGroupID, Name: "Agent", Summary: "new summary",
			NameEmbedding: vectorFor("Agent"),
		}
		env.emb.(*fakeEmbedder).fail = func([]string) error {
			return errors.New("identical name documents must reuse their vector")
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
		require.Equal(t, vectorFor("Agent"), stored.NameEmbedding)
		require.Equal(t, "new summary", stored.Summary)
	})

	t.Run("case-different name invalidates and re-embeds", func(t *testing.T) {
		env := newHelpersEnv(t)
		canonical := helperSeedNode(env.store, "canonical", "Agent", "server bot")
		env.queries.nameCandidates["agent"] = []models.EntityNode{canonical}
		writer := models.EntityNode{
			UUID: "writer", GroupID: testGroupID, Name: "agent", Summary: "new summary",
			NameEmbedding: vectorFor("agent"),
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
		require.Equal(t, vectorFor("Agent"), stored.NameEmbedding)
	})
}

func TestFactEmbeddingFlatteningParity(t *testing.T) {
	env := newHelpersEnv(t)
	const fact = "line1\nline2"
	single := []models.EntityEdge{{Fact: fact}}
	require.NoError(t, env.g.ensureEdgeEmbeddings(t.Context(), "test-fact-parity", single))
	batch := []models.EntityEdge{{Fact: fact}}
	require.NoError(t, env.g.embedEdgeFacts(t.Context(), "test-fact-parity", batch))

	want := vectorFor("line1 line2")
	require.Equal(t, want, single[0].FactEmbedding)
	require.Equal(t, want, batch[0].FactEmbedding)
}

func TestEntityDocumentBlankNameSkipsEmbedding(t *testing.T) {
	env := newScriptedEnv(t)
	env.emb.(*fakeEmbedder).fail = func([]string) error {
		return errors.New("a blank-name node must not be embedded")
	}

	nodes := []models.EntityNode{{Summary: "a summary without a name"}}
	result, err := env.g.extractNodeAttributes(t.Context(), nodes, models.EpisodicNode{}, nil, nil)
	require.NoError(t, err)
	require.Len(t, result, 1)
	require.Nil(t, result[0].NameEmbedding)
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
