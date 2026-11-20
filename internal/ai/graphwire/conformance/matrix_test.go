package conformance

import (
	"fmt"
	"slices"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/graphwire"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	gmodels "github.com/hornwind/tg-harness/internal/graphmemory/models"
	botmodels "github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
)

// The matrix runner: one shared corpus through the real production factory per
// provider, compared only against the oracle layer. The scripted model and the
// fixture embedder are registered through the same seams production wiring
// uses, so no paid inference can occur anywhere in this package.

// registrySeq uniquifies the registry names each environment registers.
var registrySeq atomic.Int64

// matrixEnv is one provider under test: the factory-built GraphMemory, the
// fixture model and embedder servers, and a second observation-only connection
// used for reset and inventory.
type matrixEnv struct {
	target   target
	gm       *graphmemory.GraphMemory
	identity graphwire.StorageTarget
	model    *scriptedModel
	embedder *fixtureEmbedder
	observer *observationClient
}

// newMatrixEnv builds the production stack for one target. Every cleanup is
// registered before the next step so a partial construction still leaves the
// server and the pool clean; the reset runs after the GraphMemory closes,
// because the backend owns the sessions it opened.
func newMatrixEnv(t *testing.T, tgt target) *matrixEnv {
	t.Helper()

	model := newScriptedModel(t, corpusGenerationResponses())
	embedder := newFixtureEmbedder(t)
	backendName := registerScriptedBackend(t, model)
	embedderName := fmt.Sprintf("conformance-fixture-%d", registrySeq.Add(1))
	embedders := registerFixtureEmbedder(t, embedder, embedderName)

	pool := agentpool.New()
	t.Cleanup(pool.StopAndWait)

	env := &matrixEnv{
		target:   tgt,
		model:    model,
		embedder: embedder,
	}

	observer := newObservationClient(t, tgt)
	env.observer = observer
	t.Cleanup(func() {
		observer.Reset(t)
		observer.Close(t)
	})

	cfg := fixtureConfig(tgt, backendName, embedderName)
	gm, identity, err := graphwire.BuildGraphMemory(graphwire.ConstructParams{
		Config:    cfg,
		Registry:  core.GetBackendRegistry(),
		Pool:      pool,
		Embedders: embedders,
	})
	if err != nil {
		t.Fatalf("constructing the %s storage through the production factory failed: %v", tgt.provider, err)
	}
	env.gm = gm
	env.identity = identity
	t.Cleanup(func() {
		if err := gm.Close(); err != nil {
			t.Errorf("closing the %s GraphMemory failed: %v", tgt.provider, err)
		}
	})

	// The identity the durable journal binding records must name the provider
	// that was actually selected: a factory that silently substituted a
	// backend would be undetectable from behavior alone.
	if identity.Provider != tgt.provider {
		t.Fatalf("the factory reported provider %q for a %q configuration; no fallback provider may be selected", identity.Provider, tgt.provider)
	}
	if identity.Endpoint == "" || identity.Routing == "" {
		t.Fatalf("the factory returned an incomplete target identity for %s: %+v", tgt.provider, identity)
	}
	return env
}

// registerScriptedBackend registers the local scripted model in the runtime
// backend registry, exactly as production registers a real provider. The
// registry is a singleton and rejects duplicate names, so every environment
// gets its own.
func registerScriptedBackend(t *testing.T, model *scriptedModel) string {
	t.Helper()
	name := fmt.Sprintf("conformance-scripted-%d", registrySeq.Add(1))
	generator, err := openai.New(
		openai.WithToken("conformance-token"),
		openai.WithModel("conformance-scripted"),
		openai.WithBaseURL(fmt.Sprintf("%s/v1", model.URL())),
	)
	if err != nil {
		t.Fatalf("building the scripted model client failed: %v", err)
	}
	modelConfig := config.ModelConfig{
		Name:                     name,
		Url:                      model.URL(),
		JSONSchemaResponseFormat: true,
	}
	if err := core.GetBackendRegistry().RegisterBackend(name, modelConfig, true, botmodels.ModelPurposeChat, generator); err != nil {
		t.Fatalf("registering the scripted backend %q failed: %v", name, err)
	}
	return name
}

// TestMatrix runs the shared corpus for every target the environment supplies.
// Each provider is an independent subtest: one provider's failure never
// removes another provider's column from the record. The corpus case belongs
// to the core stage, so a shared-stage run starts no provider here.
func TestMatrix(t *testing.T) {
	sel, err := stageSelectionFromEnv()
	if err != nil {
		t.Fatalf("%v", err)
	}
	if !sel.includes(stageCore) {
		t.Logf("the %s stage selection does not run the corpus case, which belongs to the %s stage; no provider is started",
			sel, stageCore)
		return
	}
	for _, tgt := range matrixTargets(t) {
		t.Run(tgt.provider, func(t *testing.T) {
			env := newMatrixEnv(t, tgt)
			t.Run("corpus", func(t *testing.T) { runCorpusGate(t, env) })

			// The per-row acceptance gates land beside this runner and hang
			// off the same environment and recorder.
		})
	}
}

// runCorpusGate ingests the fixture episode through the production pipeline and
// compares the resulting graph against the hand-authored oracle. The case row
// is recorded from a cleanup, so the run record shows the failing provider
// instead of a missing row.
func runCorpusGate(t *testing.T, env *matrixEnv) {
	t.Helper()
	t.Cleanup(func() {
		outcome := outcomePassed
		switch {
		case t.Skipped():
			outcome = outcomeSkipped
		case t.Failed():
			outcome = outcomeFailed
		}
		recordCase(t, env.target, caseCorpusIngestOracle, outcome, "")
	})

	result, err := env.gm.AddEpisode(t.Context(), corpusAddEpisodeRequest(t))
	if err != nil {
		t.Fatalf("ingesting the fixture episode through the %s pipeline failed: %v", env.target.provider, err)
	}
	if result == nil {
		t.Fatalf("the %s pipeline returned no result", env.target.provider)
	}
	if result.Episode.UUID != corpusHarborEpisode.UUID {
		t.Fatalf("the %s pipeline stored episode %q, want the caller-supplied %q",
			env.target.provider, result.Episode.UUID, corpusHarborEpisode.UUID)
	}
	if result.Episode.GroupID != corpusHarborEpisode.Group {
		t.Fatalf("the %s pipeline stored the episode in group %q, want %q",
			env.target.provider, result.Episode.GroupID, corpusHarborEpisode.Group)
	}

	compareGraphToOracle(t, env.target.provider, corpusHarborEpisode.Group, result)

	// The scripted model is the only model, and it must have been asked for
	// every stage this corpus scripts; a stage silently skipped upstream
	// would otherwise pass unnoticed.
	for _, schema := range []string{"ExtractedEntities", "ExtractedEdges"} {
		if env.model.Calls(schema) == 0 {
			t.Errorf("the %s pipeline never called the %s stage", env.target.provider, schema)
		}
	}
	if len(env.embedder.Served()) == 0 {
		t.Errorf("the %s pipeline embedded nothing", env.target.provider)
	}
}

// corpusAddEpisodeRequest renders the fixture episode as a production request.
// An explicit empty previous-episode list means "no prior context", which keeps
// the run independent of whatever else the server holds.
func corpusAddEpisodeRequest(t *testing.T) graphmemory.AddEpisodeRequest {
	t.Helper()
	episode := corpusHarborEpisode
	return graphmemory.AddEpisodeRequest{
		Name:                 episode.Name,
		Content:              episode.Content,
		Source:               episode.Source,
		SourceDescription:    episode.SourceDescription,
		ReferenceTime:        &episode.ReferenceTime,
		PreviousEpisodeUUIDs: []string{},
		EpisodeUUID:          &episode.UUID,
		GroupID:              &episode.Group,
	}
}

// compareGraphToOracle compares the ingested graph against the hand-authored
// expectation. The comparison is by content — names, labels, summaries, facts,
// validity — never by engine-assigned UUIDs, which are an implementation
// detail and cannot be an oracle value.
func compareGraphToOracle(t *testing.T, provider, group string, result *graphmemory.AddEpisodeResult) {
	t.Helper()
	oracle := expectedGraphAfterFixtureEpisode()

	names := make([]string, 0, len(result.Nodes))
	nameOf := make(map[string]gmodels.EntityNode, len(result.Nodes))
	for _, node := range result.Nodes {
		names = append(names, node.Name)
		nameOf[node.Name] = node
	}
	slices.Sort(names)
	wantNames := oracle.nodeNames()
	slices.Sort(wantNames)
	if !slices.Equal(names, wantNames) {
		t.Fatalf("%s produced entities %v, want %v", provider, names, wantNames)
	}

	for _, want := range oracle.Nodes {
		got, ok := nameOf[want.Name]
		if !ok {
			t.Fatalf("%s did not produce the entity %q", provider, want.Name)
		}
		gotLabels := slices.Clone(got.Labels)
		slices.Sort(gotLabels)
		wantLabels := slices.Clone(want.Labels)
		slices.Sort(wantLabels)
		if !slices.Equal(gotLabels, wantLabels) {
			t.Errorf("%s stored labels %v on %q, want %v", provider, got.Labels, want.Name, want.Labels)
		}
		if got.Summary != want.Summary {
			t.Errorf("%s stored summary %q on %q, want %q", provider, got.Summary, want.Name, want.Summary)
		}
		if got.GroupID != group {
			t.Errorf("%s stored %q in group %q, want %q", provider, want.Name, got.GroupID, group)
		}
	}

	uuidToName := make(map[string]string, len(result.Nodes))
	for _, node := range result.Nodes {
		uuidToName[node.UUID] = node.Name
	}
	for _, want := range oracle.Edges {
		got, ok := findEdge(result.Edges, uuidToName, want)
		if !ok {
			t.Fatalf("%s produced no %s -%s-> %s relationship", provider, want.SourceName, want.RelationType, want.TargetName)
		}
		if got.Fact != want.Fact {
			t.Errorf("%s stored fact %q for %s -%s-> %s, want %q",
				provider, got.Fact, want.SourceName, want.RelationType, want.TargetName, want.Fact)
		}
		compareInstant(t, provider, "valid_at", got.ValidAt, want.ValidAt, want)
		compareInstant(t, provider, "invalid_at", got.InvalidAt, want.InvalidAt, want)
	}
}

// findEdge locates one expected relationship in the ingested edges.
func findEdge(edges []gmodels.EntityEdge, uuidToName map[string]string, want oracleEdge) (gmodels.EntityEdge, bool) {
	for _, edge := range edges {
		if edge.Name != want.RelationType {
			continue
		}
		if uuidToName[edge.SourceNodeUUID] == want.SourceName && uuidToName[edge.TargetNodeUUID] == want.TargetName {
			return edge, true
		}
	}
	return gmodels.EntityEdge{}, false
}

// compareInstant compares one optional validity instant.
func compareInstant(t *testing.T, provider, field string, got, want *time.Time, edge oracleEdge) {
	t.Helper()
	switch {
	case got == nil && want == nil:
		return
	case got == nil:
		t.Errorf("%s stored no %s for %s -%s-> %s, want %v",
			provider, field, edge.SourceName, edge.RelationType, edge.TargetName, *want)
	case want == nil:
		t.Errorf("%s stored %s %v for %s -%s-> %s, want none",
			provider, field, *got, edge.SourceName, edge.RelationType, edge.TargetName)
	case !got.Equal(*want):
		t.Errorf("%s stored %s %v for %s -%s-> %s, want %v",
			provider, field, *got, edge.SourceName, edge.RelationType, edge.TargetName, *want)
	}
}

// TestCorpusResponseCoversOracle proves the scripted answers and the oracle
// describe the same graph before any provider runs: every oracle node, summary,
// relation type and fact appears in the scripted bodies, so an oracle edit that
// forgets the fixture is caught here rather than on a live server.
func TestCorpusResponseCoversOracle(t *testing.T) {
	oracle := expectedGraphAfterFixtureEpisode()
	responses := corpusGenerationResponses()

	entities := responses["ExtractedEntities"]
	edges := responses["ExtractedEdges"]
	for _, node := range oracle.Nodes {
		if !strings.Contains(entities, node.Name) {
			t.Fatalf("the scripted extraction never names the oracle entity %q", node.Name)
		}
		// Every corpus node carries new facts, so the append rule decides
		// its summary and the summarizer is never asked: each expected
		// summary line must be one of the scripted facts.
		for _, line := range strings.Split(node.Summary, "\n") {
			if !strings.Contains(edges, line) {
				t.Fatalf("the scripted edges do not carry the summary line %q of %q; add the fact to the fixture", line, node.Name)
			}
		}
	}
	for _, edge := range oracle.Edges {
		if !strings.Contains(edges, edge.Fact) {
			t.Fatalf("the scripted edges do not carry the oracle fact %q", edge.Fact)
		}
		if !strings.Contains(edges, edge.RelationType) {
			t.Fatalf("the scripted edges do not carry the oracle relation type %q", edge.RelationType)
		}
	}
}
