package memory

// Pinned-server integration gate for the composite service flow: Submit
// to a real bbolt journal, scheduler claim with the mutation-marker
// commit before the engine's first server write, completed-cleanup row
// delete, and the episode present on the real server under the canonical
// chat group. The guard repeats the hardening suite's mechanism (same
// env names, same pinned digest, provenance in
// features/graph-pkg/evidence/capability-gate.md) because the original
// is file-scoped to another package's test files. Generation is scripted
// from the committed parity corpus and embeddings are deterministic, so
// no API key is read anywhere. The gate is inert by default and shares
// one container with the engine gate, so no t.Parallel.

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	falkordb "github.com/FalkorDB/falkordb-go/v2"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
)

// liveDigest pins the server image this gate's assertions were verified
// against; the value and its provenance are shared with the hardening
// suite's pin recorded in features/graph-pkg/evidence/capability-gate.md.
const liveDigest = "sha256:725b74d400124862c9e0f318c56bfb3c55b97cd7f301d9dfe8685980fb3c8195"

// liveCorpusPath reaches the committed parity corpus from this package's
// test working directory.
const liveCorpusPath = "../../graphmemory/testdata/parity/extraction/response_models.json"

func liveGuard(t *testing.T) string {
	t.Helper()
	addr := os.Getenv("GRAPHMEMORY_TEST_ADDR")
	digest := os.Getenv("GRAPHMEMORY_TEST_DIGEST")
	if addr == "" || digest == "" {
		t.Skipf("skipping pinned-image integration test: set GRAPHMEMORY_TEST_ADDR and GRAPHMEMORY_TEST_DIGEST (the address of a falkordb/falkordb:v4.22.3 container and its image digest) to run it; got addr=%q digest=%q", addr, digest)
	}
	if digest != liveDigest {
		t.Fatalf("GRAPHMEMORY_TEST_DIGEST %q does not match the pinned digest %s from features/graph-pkg/evidence/capability-gate.md; run the suite against the pinned image", digest, liveDigest)
	}
	return addr
}

// corpusLLM serves the extraction schemas from the parity corpus with
// the same case IDs the hardening harness uses; no model, no key, no
// network beyond the graph server itself.
type corpusLLM struct{ responses map[string]string }

func (c corpusLLM) Generate(_ context.Context, _ llm.Tier, _ []llm.Message, schema *llm.Schema) (string, error) {
	if resp, ok := c.responses[schema.Name]; ok {
		return resp, nil
	}
	return "", fmt.Errorf("no scripted response for schema %q in %s; the corpus case contract was not met", schema.Name, liveCorpusPath)
}

// liveEmbedder returns a deterministic 4-float unit vector per text so
// the driver's vector dimension (4) matches; identical inputs embed
// identically.
type liveEmbedder struct{}

func (liveEmbedder) EmbedBatch(_ context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	for i, text := range texts {
		out[i] = liveVectorFor(text)
	}
	return out, nil
}

// liveVectorFor derives a deterministic 4-float unit vector from the
// text (hash-based, mirroring the engine package's test vector helper).
func liveVectorFor(text string) []float32 {
	var hash uint64
	for _, b := range []byte(text) {
		hash = hash*131 + uint64(b)
	}
	vec := make([]float32, 4)
	var norm float64
	for i := range vec {
		hash = hash*6364136223846793005 + 1442695040888963407
		vec[i] = float32(int64(hash>>33)%1000) / 1000
		norm += float64(vec[i]) * float64(vec[i])
	}
	if norm == 0 {
		vec[0] = 1
		return vec
	}
	for i := range vec {
		vec[i] = float32(float64(vec[i]) / norm)
	}
	return vec
}

// liveCorpusResponse loads one committed corpus case and returns its
// input (or response) serialized back to JSON, the scripted response
// text. A missing case fails setup with the corpus path in the message.
func liveCorpusResponse(t *testing.T, caseID string) string {
	t.Helper()
	data, err := os.ReadFile(liveCorpusPath)
	if err != nil {
		t.Fatalf("read corpus %s: %v", liveCorpusPath, err)
	}
	var parsed struct {
		Cases []struct {
			ID       string          `json:"id"`
			Input    json.RawMessage `json:"input"`
			Response json.RawMessage `json:"response"`
		} `json:"cases"`
	}
	if err := json.Unmarshal(data, &parsed); err != nil {
		t.Fatalf("parse corpus %s: %v", liveCorpusPath, err)
	}
	for _, c := range parsed.Cases {
		if c.ID != caseID {
			continue
		}
		if len(c.Input) > 0 {
			return string(c.Input)
		}
		if len(c.Response) > 0 {
			return string(c.Response)
		}
		t.Fatalf("corpus case %q in %s carries neither input nor response", caseID, liveCorpusPath)
	}
	t.Fatalf("corpus case %q not found in %s", caseID, liveCorpusPath)
	return ""
}

var _ embedder.Embedder = liveEmbedder{}
var _ llm.LLMClient = corpusLLM{}

// The composite choreography survives real dispatch timing: Submit
// commits a durable pending row, the scheduler claims it and commits
// mutation_started before the real AddEpisode's first server write, the
// completed-cleanup deletes the local row, and the episode is present on
// the server under the canonical chat group with the submitted UUID.
func TestIntegration_GraphToolsServiceEndToEndReal(t *testing.T) {
	addr := liveGuard(t)
	chatID := int64(100200300)
	group := fmt.Sprintf("%d", chatID)

	root, err := driver.New(driver.Config{
		Addr: addr, VectorDimension: 4, Metric: "cosine",
		ConnectTimeout: 5 * time.Second, ReadTimeout: 5 * time.Second,
		WriteTimeout: 5 * time.Second, QueryTimeout: 10 * time.Second,
	})
	if err != nil {
		t.Fatalf("driver.New: %v", err)
	}
	client, err := falkordb.FalkorDBNew(&falkordb.ConnectionOption{
		Addr:        addr,
		DialTimeout: 5 * time.Second,
		ReadTimeout: 5 * time.Second,
		PoolTimeout: 6 * time.Second,
	})
	if err != nil {
		_ = root.Close()
		t.Fatalf("teardown client: %v", err)
	}

	storage, err := graphmemory.NewFalkorStorage(root)
	if err != nil {
		_ = root.Close()
		t.Fatalf("graphmemory.NewFalkorStorage: %v", err)
	}
	g, err := graphmemory.New(storage, corpusLLM{responses: map[string]string{
		"ExtractedEntities":  liveCorpusResponse(t, "nodes_valid"),
		"ExtractedEdges":     liveCorpusResponse(t, "edges_valid"),
		"EdgeTimestamps":     liveCorpusResponse(t, "ts_naive"),
		"NodeResolutions":    liveCorpusResponse(t, "dedupe_nodes_no_duplicates"),
		"EdgeDuplicate":      liveCorpusResponse(t, "dedupe_edges_none"),
		"SummarizedEntities": liveCorpusResponse(t, "summaries_valid"),
	}}, liveEmbedder{}, nil, graphmemory.Config{
		GroupID:                group,
		StoreRawEpisodeContent: true,
	})
	if err != nil {
		t.Fatalf("graphmemory.New: %v", err)
	}

	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "live.db"), "")
	if err != nil {
		t.Fatalf("open journal repository: %v", err)
	}
	svc, err := NewService(NewEngineAdapter(g), repo, testLimits(), fastCfg(1), ServiceOptions{
		Repo:         repo,
		EngineCloser: root,
		DrainGrace:   5 * time.Second,
		Target:       testTargetIdentity(),
	})
	if err != nil {
		t.Fatalf("NewService: %v", err)
	}
	// LIFO execution order: close the service (drains jobs, closes the
	// engine root, releases ownership), close the root again (idempotent),
	// drop every graph key the server lists and verify emptiness, then
	// close the journal repository.
	t.Cleanup(func() { repo.Close() })
	t.Cleanup(func() {
		graphs, err := client.ListGraphs()
		if err != nil {
			t.Errorf("cleanup GRAPH.LIST: %v", err)
		}
		for _, key := range graphs {
			_ = client.SelectGraph(key).Delete()
		}
		if graphs, err = client.ListGraphs(); err != nil {
			t.Errorf("cleanup GRAPH.LIST (verify): %v", err)
		} else if len(graphs) != 0 {
			t.Errorf("cleanup must leave no graph keys behind, found %v", graphs)
		}
		if client.Conn != nil {
			_ = client.Conn.Close()
		}
	})
	t.Cleanup(func() { _ = root.Close() })
	t.Cleanup(func() { _ = svc.Close() })

	if err := svc.Start(t.Context()); err != nil {
		t.Fatalf("service start: %v", err)
	}

	episodeUUID := fmt.Sprintf("livegate%d", time.Now().UnixNano())
	res := svc.Submit(t.Context(), SubmitRequest{
		ChatID:            chatID,
		UUID:              episodeUUID,
		Name:              "live-gate-service-episode",
		Content:           "Lin: I parked my bicycle at Vondelpark last Tuesday.",
		SourceDescription: "fixture conversation",
		Actor:             bboltstor.JournalActor{Kind: "character", ID: fmt.Sprintf("%d", chatID)},
	})
	if res.Outcome != SubmitAccepted {
		t.Fatalf("submit outcome = %d (err = %v), want SubmitAccepted", res.Outcome, res.Err)
	}
	if res.UUID != episodeUUID || res.Sequence == 0 {
		t.Fatalf("accepted submit = %q/%d, want the submitted UUID and a nonzero sequence", res.UUID, res.Sequence)
	}

	// The completed-cleanup delete removes the journal row; generous
	// real-time deadline, tiny configured retry/job-timeout durations.
	require.Eventually(t, func() bool {
		_, err := repo.GetJournalRow(chatID, episodeUUID)
		return err != nil && strings.Contains(err.Error(), "not found")
	}, 30*time.Second, 50*time.Millisecond, "the completed job must delete its journal row")

	view := root.View(&group)
	if err := view.EnsureReady(t.Context()); err != nil {
		t.Fatalf("readiness for the raw read: %v", err)
	}
	rows, err := root.Execute(t.Context(), view.GraphKey(),
		fmt.Sprintf("MATCH (e:Episodic {uuid: '%s'}) RETURN e.uuid AS uuid", episodeUUID), nil)
	if err != nil {
		t.Fatalf("raw episode read: %v", err)
	}
	if len(rows) != 1 || rows[0]["uuid"] != episodeUUID {
		t.Fatalf("episode rows on the server = %v, want exactly the submitted UUID %q", rows, episodeUUID)
	}
}
