package conformance

import (
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	falkordb "github.com/FalkorDB/falkordb-go/v2"
	"github.com/neo4j/neo4j-go-driver/v5/neo4j"

	"github.com/hornwind/tg-harness/internal/ai/embedders"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/pkg/config"
)

// Corpus provenance: every fixture in this file was authored from the episode
// text below on 2026-11-06, by hand, independently of any adapter, query
// builder, codec or provider output. The episode, the scripted model answers,
// the vectors and the expected graph in oracles_test.go are one shared corpus
// consumed identically by all three providers; nothing here was captured from
// a running implementation, and nothing here may be regenerated from one.

const (
	// corpusDimension is the hand-checkable vector width: four coordinates
	// make every cosine derivable on paper, and it is small enough that a
	// misaligned write shows up immediately in a comparison.
	corpusDimension = 4

	// The group set is fixed for every leg: two nonempty groups, the
	// reserved default partition, one group that stays empty, and one
	// partition holding only filter-failing distractor rows.
	corpusGroupAlpha      = "conformancealpha"
	corpusGroupBeta       = "conformancebeta"
	corpusGroupEmpty      = "conformanceempty"
	corpusGroupDistractor = "conformancedistract"

	// corpusReservedPartition is the reserved default partition value: the
	// Bolt adapters store it as a literal "_" group_id, and the FalkorDB
	// adapter routes the unset group to its default graph key.
	corpusReservedPartition = "_"

	corpusEpisodeAlphaUUID = "a11c0000-0000-4000-8000-000000000001"
	corpusEpisodeBetaUUID  = "b22c0000-0000-4000-8000-000000000002"

	// corpusSharedUUID is one identity value used once in each nonempty
	// group. Two records carrying it must stay distinct records in distinct
	// groups; an implementation that folds them together fails isolation.
	corpusSharedUUID = "c33c0000-0000-4000-8000-000000000003"

	// corpusCandidateCap is the candidate limit the pinned Bolt lexical
	// engines apply before any downstream predicate, measured on the pin:
	// the default procedure limit yielded exactly 1000 of 1101 matching
	// documents.
	corpusCandidateCap = 1000

	// corpusDistractorCount keeps strictly more eligible-shaped rows than
	// that cap, so a filter applied after truncation loses the target.
	corpusDistractorCount = 1100
)

// corpusEpisodeGroups are the partitions the fixture episodes are written to.
var corpusEpisodeGroups = []string{corpusGroupAlpha, corpusGroupBeta}

// corpusGroups is the partition set every live leg resets and inspects.
var corpusGroups = []string{
	corpusGroupAlpha,
	corpusGroupBeta,
	corpusReservedPartition,
	corpusGroupEmpty,
	corpusGroupDistractor,
}

// corpusEpisode is one fixture episode: caller-owned identity, fixed content
// and a fixed reference time so validity intervals are deterministic.
type corpusEpisode struct {
	UUID              string
	Group             string
	Name              string
	Source            models.SourceKind
	SourceDescription string
	Content           string
	ReferenceTime     time.Time
}

// The fixture corpus is a small harbor scene: one person, one vessel and one
// landmark, connected by two dated facts. Both facts share one validity
// instant so a single-timestamp reply can never contradict an inline one.
var (
	corpusHarborReferenceTime = time.Date(2026, time.March, 4, 12, 0, 0, 0, time.UTC)

	corpusHarborEpisode = corpusEpisode{
		UUID:              corpusEpisodeAlphaUUID,
		Group:             corpusGroupAlpha,
		Name:              "harbor night log",
		Source:            models.SourceMessage,
		SourceDescription: "night watch logbook entry",
		Content:           "Ada Liggett rowed the copper launch out to Beacon Rock and logged the night tide before the harbor closed.",
		ReferenceTime:     corpusHarborReferenceTime,
	}

	corpusSecondEpisode = corpusEpisode{
		UUID:              corpusEpisodeBetaUUID,
		Group:             corpusGroupBeta,
		Name:              "jetty report",
		Source:            models.SourceMessage,
		SourceDescription: "harbor office note",
		Content:           "The harbor office logged Beacon Rock again from the north jetty.",
		ReferenceTime:     corpusHarborReferenceTime,
	}
)

// corpusHarborSummaries are the summaries the fixture model returns for the
// harbor episode; they are the oracle's expected summaries verbatim.
var corpusHarborSummaries = map[string]string{
	"Ada Liggett":   "Ada Liggett rowed the copper launch to Beacon Rock and logged the night tide.",
	"Copper Launch": "The copper launch was rowed to Beacon Rock and moored there overnight.",
	"Beacon Rock":   "Beacon Rock is the outcrop the copper launch moored beside.",
}

// corpusGenerationResponses builds the scripted model answers keyed by the
// generation the extraction pipeline requests. Every body is authored JSON
// matching the requested schema: three entities (one carrying the configured
// vessel type), two dated relationships, no duplicate and no contradicted
// facts, three summaries.
func corpusGenerationResponses() map[string]string {
	return map[string]string{
		"ExtractedEntities": `{"extracted_entities":[
			{"name":"Ada Liggett","entity_type_id":0,"episode_indices":[0]},
			{"name":"Copper Launch","entity_type_id":1,"episode_indices":[0]},
			{"name":"Beacon Rock","entity_type_id":0,"episode_indices":[0]}]}`,
		"ExtractedEdges": `{"edges":[
			{"source_entity_name":"Ada Liggett","target_entity_name":"Copper Launch","relation_type":"ROWED",
			 "fact":"Ada Liggett rowed the copper launch out to Beacon Rock","valid_at":"2026-03-04T09:15:00Z",
			 "invalid_at":null,"episode_indices":[0]},
			{"source_entity_name":"Copper Launch","target_entity_name":"Beacon Rock","relation_type":"MOORED_AT",
			 "fact":"The copper launch moored at Beacon Rock for the night","valid_at":"2026-03-04T09:15:00Z",
			 "invalid_at":null,"episode_indices":[0]}]}`,
		"EdgeTimestamps": `{"valid_at":"2026-03-04T09:15:00Z","invalid_at":null}`,
		"NodeResolutions": `{"entity_resolutions":[
			{"id":0,"name":"Ada Liggett","duplicate_candidate_id":-1},
			{"id":1,"name":"Copper Launch","duplicate_candidate_id":-1},
			{"id":2,"name":"Beacon Rock","duplicate_candidate_id":-1}]}`,
		"EdgeDuplicate":      `{"duplicate_facts":[],"contradicted_facts":[]}`,
		"SummarizedEntities": corpusHarborSummaryResponse(),
		// The batch entry point extracts nodes and edges in one answer; the
		// body carries the same three entities and two facts so both paths
		// are compared against one oracle.
		"CombinedExtraction": `{"extracted_entities":[
			{"name":"Ada Liggett","entity_type_id":0},
			{"name":"Copper Launch","entity_type_id":1},
			{"name":"Beacon Rock","entity_type_id":0}],
			"edges":[
			{"source_entity_name":"Ada Liggett","target_entity_name":"Copper Launch","relation_type":"ROWED",
			 "fact":"Ada Liggett rowed the copper launch out to Beacon Rock","valid_at":"2026-03-04T09:15:00Z",
			 "invalid_at":null,"episode_indices":[0]},
			{"source_entity_name":"Copper Launch","target_entity_name":"Beacon Rock","relation_type":"MOORED_AT",
			 "fact":"The copper launch moored at Beacon Rock for the night","valid_at":"2026-03-04T09:15:00Z",
			 "invalid_at":null,"episode_indices":[0]}]}`,
		"BatchEdgeTimestamps": `{"timestamps":[
			{"valid_at":"2026-03-04T09:15:00Z","invalid_at":null},
			{"valid_at":"2026-03-04T09:15:00Z","invalid_at":null}]}`,
		// Community construction summarizes a cluster and then names it.
		"Summary":            `{"summary":"Ada Liggett and the copper launch keep the Beacon Rock night watch."}`,
		"SummaryDescription": `{"description":"the Beacon Rock night watch"}`,
	}
}

// corpusHarborSummaryResponse renders the summary map as the schema body, in
// sorted name order so the fixture bytes are stable.
func corpusHarborSummaryResponse() string {
	names := make([]string, 0, len(corpusHarborSummaries))
	for name := range corpusHarborSummaries {
		names = append(names, name)
	}
	slices.Sort(names)
	summaries := make([]map[string]string, 0, len(names))
	for _, name := range names {
		summaries = append(summaries, map[string]string{"name": name, "summary": corpusHarborSummaries[name]})
	}
	body, err := json.Marshal(map[string]any{"summaries": summaries})
	if err != nil {
		panic(fmt.Sprintf("marshal the fixture summaries: %v", err))
	}
	return string(body)
}

// corpusVesselType is the one configured custom entity type. It carries no
// field descriptors, so attribute extraction stays out of this corpus while
// the typed-label path is exercised.
func corpusVesselType() config.GraphMemoryEntityTypeConfig {
	return config.GraphMemoryEntityTypeConfig{
		Name:        "Vessel",
		Description: "A named watercraft.",
	}
}

// fixtureVectors is the deterministic embedding table: basis vectors and one
// small integer combination, so every pairwise cosine is hand-derivable.
// "night tide" points the opposite way from "ada liggett", which is what makes
// the 0.0 end of the canonical score triple reachable.
var fixtureVectors = map[string][]float32{
	"ada liggett":   {1, 0, 0, 0},
	"copper launch": {0, 1, 0, 0},
	"beacon rock":   {0, 0, 1, 0},
	"harbor log":    {1, 1, 0, 0},
	"night tide":    {-1, 0, 0, 0},
	"null phrase":   {0, 0, 0, 0},
}

// fixtureVector maps a text onto its fixture vector. Text outside the table
// falls back to the last basis vector so an unmatched string is still a
// valid, nonzero embedding rather than a silent zero-norm operand.
func fixtureVector(text string) []float32 {
	key := strings.ToLower(strings.TrimSpace(text))
	if vec, ok := fixtureVectors[key]; ok {
		return slices.Clone(vec)
	}
	return []float32{0, 0, 0, 1}
}

// scriptedModel is a local chat-completions server serving the authored
// answers. It is the only model in this package: no request leaves the host,
// and the per-schema call counter is the inference-count record.
type scriptedModel struct {
	server    *httptest.Server
	mu        sync.Mutex
	responses map[string]string
	calls     map[string]int
	order     []string // schema names, longest first so a prefix never wins
}

// newScriptedModel starts the server for one test and closes it at cleanup.
func newScriptedModel(t *testing.T, responses map[string]string) *scriptedModel {
	t.Helper()
	names := make([]string, 0, len(responses))
	for name := range responses {
		names = append(names, name)
	}
	slices.SortFunc(names, func(a, b string) int {
		if diff := len(b) - len(a); diff != 0 {
			return diff
		}
		return strings.Compare(a, b)
	})
	model := &scriptedModel{
		responses: responses,
		calls:     make(map[string]int, len(responses)),
		order:     names,
	}
	model.server = httptest.NewServer(http.HandlerFunc(model.serve))
	t.Cleanup(model.server.Close)
	return model
}

// URL is the base URL the registered backend points at.
func (m *scriptedModel) URL() string { return m.server.URL }

// Calls reports how many generation requests named the schema.
func (m *scriptedModel) Calls(schema string) int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls[schema]
}

// TotalCalls reports the number of generation requests served so far.
func (m *scriptedModel) TotalCalls() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	var total int
	for _, count := range m.calls {
		total += count
	}
	return total
}

// serve answers one generation request. The requested schema is identified
// from the request body rather than from a call order: the pipeline is free to
// schedule its calls in any order, and a fixture keyed on order would encode
// scheduling as semantics.
func (m *scriptedModel) serve(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, "conformance fixture could not read the generation request", http.StatusInternalServerError)
		return
	}
	schema := m.schemaOf(body)
	if schema == "" {
		http.Error(w, "conformance fixture received a generation request for a schema it does not script", http.StatusInternalServerError)
		return
	}
	m.mu.Lock()
	m.calls[schema]++
	content := m.responses[schema]
	m.mu.Unlock()

	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(chatCompletion{
		ID:      "chatcmpl-conformance",
		Object:  "chat.completion",
		Created: 1,
		Model:   "conformance-scripted",
		Choices: []chatChoice{{
			Index:        0,
			FinishReason: "stop",
			Message:      chatMessage{Role: "assistant", Content: content},
		}},
	}); err != nil {
		http.Error(w, "conformance fixture could not encode its scripted reply", http.StatusInternalServerError)
	}
}

// chatCompletion, chatChoice and chatMessage mirror the chat-completions
// response shape the vendored client decodes.
type chatCompletion struct {
	ID      string       `json:"id"`
	Object  string       `json:"object"`
	Created int64        `json:"created"`
	Model   string       `json:"model"`
	Choices []chatChoice `json:"choices"`
}

type chatChoice struct {
	Index        int         `json:"index"`
	FinishReason string      `json:"finish_reason"`
	Message      chatMessage `json:"message"`
}

type chatMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// schemaOf finds the scripted schema a request names. Longest name first, so
// a schema whose name is a prefix of another can never shadow it.
func (m *scriptedModel) schemaOf(body []byte) string {
	for _, name := range m.order {
		if strings.Contains(string(body), name) {
			return name
		}
	}
	return ""
}

// fixtureEmbedder is a local embeddings server serving the fixture vectors. It
// records every batch it serves so a leg can assert what was embedded.
type fixtureEmbedder struct {
	server  *httptest.Server
	mu      sync.Mutex
	batches [][]string
}

// newFixtureEmbedder starts the server for one test and closes it at cleanup.
func newFixtureEmbedder(t *testing.T) *fixtureEmbedder {
	t.Helper()
	emb := &fixtureEmbedder{}
	emb.server = httptest.NewServer(http.HandlerFunc(emb.serve))
	t.Cleanup(emb.server.Close)
	return emb
}

// URL is the base URL the registered embedder entry points at.
func (e *fixtureEmbedder) URL() string { return e.server.URL }

// Served returns every text batch the server answered.
func (e *fixtureEmbedder) Served() [][]string {
	e.mu.Lock()
	defer e.mu.Unlock()
	return slices.Clone(e.batches)
}

// registerFixtureEmbedder builds a dedicated embedder registry holding one
// entry for this server, the same seam production wiring uses.
func registerFixtureEmbedder(t *testing.T, emb *fixtureEmbedder, name string) *embedders.Registry {
	t.Helper()
	registry := embedders.NewRegistry()
	if err := registry.Register(embedders.Entry{
		Name:       name,
		BaseURL:    emb.URL(),
		APIKey:     "conformance-key",
		Model:      "conformance-fixture-embedding",
		Dimensions: corpusDimension,
		Timeout:    30 * time.Second,
	}); err != nil {
		t.Fatalf("registering the fixture embedder %q failed: %v", name, err)
	}
	return registry
}

// serve answers one embeddings request with the fixture vectors, echoing the
// input order so the client never has to reorder.
func (e *fixtureEmbedder) serve(w http.ResponseWriter, r *http.Request) {
	var request struct {
		Input []string `json:"input"`
	}
	if err := json.NewDecoder(r.Body).Decode(&request); err != nil {
		http.Error(w, "conformance fixture could not decode the embeddings request", http.StatusInternalServerError)
		return
	}
	e.mu.Lock()
	e.batches = append(e.batches, slices.Clone(request.Input))
	e.mu.Unlock()

	data := make([]embeddingItem, 0, len(request.Input))
	for i, text := range request.Input {
		data = append(data, embeddingItem{
			Object:    "embedding",
			Embedding: fixtureVector(text),
			Index:     i,
		})
	}
	w.Header().Set("Content-Type", "application/json")
	if err := json.NewEncoder(w).Encode(embeddingsResponse{
		Object: "list",
		Data:   data,
		Model:  "conformance-fixture-embedding",
	}); err != nil {
		http.Error(w, "conformance fixture could not encode its embeddings reply", http.StatusInternalServerError)
	}
}

// embeddingsResponse and embeddingItem mirror the OpenAI embeddings response
// shape the vendored client decodes.
type embeddingsResponse struct {
	Object string          `json:"object"`
	Data   []embeddingItem `json:"data"`
	Model  string          `json:"model"`
}

type embeddingItem struct {
	Object    string    `json:"object"`
	Embedding []float32 `json:"embedding"`
	Index     int       `json:"index"`
}

// fixtureConfig builds the graphmemory section selecting one provider: the
// recorded defaults, switched on, pointed at the pinned endpoint, with the
// fixture dimension, the fixture embedder and one custom entity type.
func fixtureConfig(tgt target, backendName, embedderName string) *config.Config {
	section := config.DefaultGraphMemoryConfig()
	section.Enabled = true
	section.DatabaseBackend = tgt.provider
	section.VectorDimension = corpusDimension
	section.LLMBackends = config.GraphMemoryBackends{Default: backendName, Small: backendName}
	section.EmbedderName = embedderName
	section.EntityTypes.Custom = []config.GraphMemoryEntityTypeConfig{corpusVesselType()}
	// Exactly one provider's connection surface is populated. The section
	// defaults carry a FalkorDB address, so a Bolt leg must clear it rather
	// than rely on the provider selection to ignore it.
	section.Addr = ""
	section.Bolt = config.GraphMemoryBoltConfig{}
	if tgt.provider == providerFalkorDB {
		section.Addr = tgt.endpoint
	} else {
		section.Bolt = config.GraphMemoryBoltConfig{URI: tgt.endpoint, Database: tgt.database}
	}
	return &config.Config{GraphMemory: section}
}

// factScopeExpectation records, per provider, whether a lexical query matches
// stored fact text directly. This table is the single place the corpus encodes
// the fact-scope expectation, so a later change of mechanism is one row edit
// here and every expectation follows. Every provider matches fact text: the
// two providers that index relationships do it natively, and Memgraph reaches
// the same coverage through a derived fact projection that its text index
// covers, joined back to the canonical relationship.
type factScopeExpectation struct {
	Provider        string
	MatchesFactText bool
	DeviationID     string
	LiveCheckID     string
	Source          string
}

var factScopeExpectations = []factScopeExpectation{
	{
		Provider:        providerFalkorDB,
		MatchesFactText: true,
	},
	{
		Provider:        providerMemgraph,
		MatchesFactText: true,
		DeviationID:     "memgraph-node-side-fact-scope",
		LiveCheckID:     "L1-memgraph-node-side-fact-scope",
		Source:          "coordinator adjudication 5",
	},
	{
		Provider:        providerNeo4j,
		MatchesFactText: true,
		DeviationID:     "neo4j-true-edge-index-fact-scope",
		LiveCheckID:     "L1-neo4j-true-edge-index-fact-scope",
		Source:          "G0-06:lexical-deviations",
	},
}

// factScopeFor resolves the recorded fact-scope expectation of one provider.
func factScopeFor(t *testing.T, provider string) factScopeExpectation {
	t.Helper()
	for _, row := range factScopeExpectations {
		if row.Provider == provider {
			return row
		}
	}
	t.Fatalf("provider %q has no fact-scope expectation: every provider column needs a row, or the difference becomes a silent semantic hole", provider)
	return factScopeExpectation{}
}

// corpusDistractor is one row built to lose against a scope filter: it shares
// the corpus tokens but belongs to a group and carries a label the scope
// excludes.
type corpusDistractor struct {
	Name  string
	Group string
	Label string
}

// corpusDistractors builds the distractor set used by the filters-before-limits
// gate: more eligible-looking rows than the recorded internal candidate cap,
// all of them failing the scope filter.
func corpusDistractors(n int) []corpusDistractor {
	out := make([]corpusDistractor, 0, n)
	for i := range n {
		out = append(out, corpusDistractor{
			Name:  fmt.Sprintf("distractor beacon %04d", i),
			Group: corpusGroupDistractor,
			Label: "DistractorNote",
		})
	}
	return out
}

// observationClient is a second, observation-only connection to the pinned
// server: it resets the corpus footprint and reports what the server holds.
// Observation may bypass the production factory; the system under test never
// does.
type observationClient struct {
	provider string
	graphs   *falkordb.FalkorDB
	driver   neo4j.DriverWithContext
	database string
}

// newObservationClient opens the observation connection. It fails the test
// rather than skipping: by the time it is called the target is resolved.
func newObservationClient(t *testing.T, tgt target) *observationClient {
	t.Helper()
	client := &observationClient{provider: tgt.provider}
	if tgt.provider == providerFalkorDB {
		graphs, err := falkordb.FalkorDBNew(&falkordb.ConnectionOption{
			Addr:        tgt.endpoint,
			DialTimeout: guardDialTimeout,
			ReadTimeout: 30 * time.Second,
			PoolTimeout: 30 * time.Second,
		})
		if err != nil {
			t.Fatalf("opening the FalkorDB observation connection to %s failed: %v", tgt.endpoint, err)
		}
		client.graphs = graphs
		return client
	}
	driver, err := neo4j.NewDriverWithContext(tgt.endpoint, neo4j.NoAuth())
	if err != nil {
		t.Fatalf("building the Bolt observation driver for %s failed: %v", tgt.endpoint, err)
	}
	if err := driver.VerifyConnectivity(t.Context()); err != nil {
		t.Fatalf("the Bolt observation client cannot reach %s: %v", tgt.endpoint, err)
	}
	client.driver = driver
	client.database = tgt.database
	return client
}

// Close releases the observation connection. It runs from test cleanup, so
// it uses a fresh bounded context: the test's own context is already
// canceled by the time cleanup executes.
func (o *observationClient) Close(t *testing.T) {
	t.Helper()
	if o.driver == nil {
		return
	}
	ctx, cancel := observationContext()
	defer cancel()
	if err := o.driver.Close(ctx); err != nil {
		t.Logf("closing the Bolt observation driver reported: %v", err)
	}
}

// Reset drops every row the corpus could have created and verifies the
// footprint is gone. The servers are dedicated to the matrix, so the reserved
// partition is cleared with the corpus groups.
func (o *observationClient) Reset(t *testing.T) {
	t.Helper()
	if o.graphs != nil {
		o.resetFalkor(t)
		return
	}
	o.resetBolt(t)
}

// resetFalkor drops the graph keys the corpus routes to. Query execution
// auto-creates keys, so the reset deletes keys rather than rows.
func (o *observationClient) resetFalkor(t *testing.T) {
	t.Helper()
	keys := make(map[string]struct{}, len(corpusGroups)+1)
	keys[falkorDefaultGraphKey] = struct{}{}
	for _, group := range corpusGroups {
		if group != corpusReservedPartition {
			keys[group] = struct{}{}
		}
	}
	for key := range keys {
		_ = o.graphs.SelectGraph(key).Delete()
	}
	remaining, err := o.graphs.ListGraphs()
	if err != nil {
		t.Fatalf("listing FalkorDB graph keys after the reset failed: %v", err)
	}
	for _, key := range remaining {
		if _, mine := keys[key]; mine {
			t.Errorf("FalkorDB still holds the corpus graph key %q after the reset", key)
		}
	}
}

// falkorDefaultGraphKey is the graph key the FalkorDB adapter routes the unset
// and reserved groups to.
const falkorDefaultGraphKey = "default_db"

// resetBolt deletes every node of the corpus partitions and verifies none
// remains. Relationships follow their endpoints.
func (o *observationClient) resetBolt(t *testing.T) {
	t.Helper()
	// Cleanup-safe: the test context is canceled before cleanups run.
	ctx, cancel := observationContext()
	defer cancel()
	groups := slices.Clone(corpusGroups)
	if _, err := neo4j.ExecuteQuery[*neo4j.EagerResult](ctx, o.driver,
		"MATCH (n) WHERE coalesce(n.group_id, '') IN $groups DETACH DELETE n",
		map[string]any{"groups": groups}, neo4j.EagerResultTransformer,
		neo4j.ExecuteQueryWithDatabase(o.database)); err != nil {
		t.Fatalf("deleting the corpus partitions on the %s server failed: %v", o.provider, err)
	}
	result, err := neo4j.ExecuteQuery[*neo4j.EagerResult](ctx, o.driver,
		"MATCH (n) WHERE coalesce(n.group_id, '') IN $groups RETURN count(n) AS remaining",
		map[string]any{"groups": groups}, neo4j.EagerResultTransformer,
		neo4j.ExecuteQueryWithDatabase(o.database))
	if err != nil {
		t.Fatalf("counting the corpus partitions on the %s server failed: %v", o.provider, err)
	}
	if len(result.Records) != 1 || len(result.Records[0].Values) != 1 {
		t.Fatalf("the %s partition count returned %d records; expected one scalar", o.provider, len(result.Records))
	}
	if remaining, ok := result.Records[0].Values[0].(int64); !ok || remaining != 0 {
		t.Errorf("the %s server still holds %v corpus nodes after the reset", o.provider, result.Records[0].Values[0])
	}
}

// TestCorpusFixtureIsWellFormed proves the authored corpus is coherent before
// any provider sees it: every episode UUID is distinct and well formed, the
// group set separates the nonempty, reserved and empty partitions, and the
// scripted answers parse as JSON.
func TestCorpusFixtureIsWellFormed(t *testing.T) {
	uuids := []string{corpusHarborEpisode.UUID, corpusSecondEpisode.UUID, corpusSharedUUID}
	slices.Sort(uuids)
	if len(slices.Compact(slices.Clone(uuids))) != len(uuids) {
		t.Fatalf("corpus UUIDs repeat: %v", uuids)
	}
	for _, uuid := range uuids {
		if len(uuid) != 36 {
			t.Fatalf("corpus UUID %q is not in canonical 36-character form", uuid)
		}
	}

	if corpusHarborEpisode.Group == corpusSecondEpisode.Group {
		t.Fatalf("the two corpus episodes share the group %q; cross-group behavior would be untestable", corpusHarborEpisode.Group)
	}
	for _, group := range []string{corpusGroupEmpty, corpusGroupDistractor} {
		if !slices.Contains(corpusGroups, group) {
			t.Fatalf("the partition %q is missing from the group set", group)
		}
		if slices.Contains([]string{corpusHarborEpisode.Group, corpusSecondEpisode.Group}, group) {
			t.Fatalf("the partition %q carries a fixture episode", group)
		}
	}

	for schema, body := range corpusGenerationResponses() {
		if !json.Valid([]byte(body)) {
			t.Fatalf("the scripted answer for %s is not valid JSON: %s", schema, body)
		}
	}

	for name, vector := range fixtureVectors {
		if len(vector) != corpusDimension {
			t.Fatalf("the fixture vector for %q has %d coordinates, want %d", name, len(vector), corpusDimension)
		}
	}
}

// TestCorpusDistractorsExceedCap proves the distractor fixture actually
// exceeds the recorded candidate cap and that every row fails the scope
// filter, which is what makes the filters-before-limits assertion meaningful.
func TestCorpusDistractorsExceedCap(t *testing.T) {
	distractors := corpusDistractors(corpusDistractorCount)
	if len(distractors) <= corpusCandidateCap {
		t.Fatalf("the distractor fixture holds %d rows, which does not exceed the %d-row candidate cap", len(distractors), corpusCandidateCap)
	}
	names := make([]string, 0, len(distractors))
	for _, distractor := range distractors {
		names = append(names, distractor.Name)
		if slices.Contains(corpusEpisodeGroups, distractor.Group) {
			t.Fatalf("distractor %q sits in an episode group %q, so it would be a legitimate candidate", distractor.Name, distractor.Group)
		}
	}
	slices.Sort(names)
	if len(slices.Compact(names)) != len(names) {
		t.Fatalf("distractor names repeat")
	}
}

// TestFactScopeExpectationsCoverRoster proves the fact-scope table covers every
// provider exactly once and that a provider without direct fact-text matching
// names the deviation and live check that record it.
func TestFactScopeExpectationsCoverRoster(t *testing.T) {
	seen := make(map[string]struct{}, len(factScopeExpectations))
	for _, row := range factScopeExpectations {
		if _, dup := seen[row.Provider]; dup {
			t.Fatalf("provider %q has more than one fact-scope row", row.Provider)
		}
		seen[row.Provider] = struct{}{}
		if !row.MatchesFactText {
			if row.DeviationID == "" || row.LiveCheckID == "" || row.Source == "" {
				t.Fatalf("provider %q does not match fact text but records no deviation identifier, live check and source", row.Provider)
			}
		}
	}
	for _, provider := range providerRoster() {
		if _, ok := seen[provider]; !ok {
			t.Fatalf("provider %q has no fact-scope expectation", provider)
		}
	}
}

// TestFixtureConfigSelectsProvider proves the fixture configuration is a real
// provider selection: the FalkorDB leg gets an address, the Bolt legs get a URI
// and never both, and the dimension matches the fixture embedder.
func TestFixtureConfigSelectsProvider(t *testing.T) {
	for _, provider := range providerRoster() {
		tgt := target{provider: provider, endpoint: fmt.Sprintf("%s-endpoint", provider)}
		section := fixtureConfig(tgt, "backend", "embedder").GraphMemory
		if !section.Enabled {
			t.Fatalf("%s fixture config is disabled", provider)
		}
		if section.ResolvedDatabaseBackend() != provider {
			t.Fatalf("%s fixture config resolves to %q", provider, section.ResolvedDatabaseBackend())
		}
		if section.VectorDimension != corpusDimension {
			t.Fatalf("%s fixture config uses dimension %d, want %d", provider, section.VectorDimension, corpusDimension)
		}
		if provider == providerFalkorDB {
			if section.Addr == "" || section.Bolt.URI != "" {
				t.Fatalf("the falkordb fixture config must set only the address, got addr=%q uri=%q", section.Addr, section.Bolt.URI)
			}
			continue
		}
		if section.Bolt.URI == "" || section.Addr != "" {
			t.Fatalf("the %s fixture config must set only the bolt URI, got addr=%q uri=%q", provider, section.Addr, section.Bolt.URI)
		}
	}
}
