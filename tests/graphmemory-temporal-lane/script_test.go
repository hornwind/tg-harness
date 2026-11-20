package temporallane

import (
	"context"
	"fmt"
	"maps"
	"math"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/crossencoder"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
)

// The generation schemas the corpus is expected to trigger. A call outside
// this list is not silently ignored: the scripted client fails the run with
// the schema name, which is how a corpus change that reaches an unscripted
// prompt surfaces.
const (
	schemaExtractedEntities  = "ExtractedEntities"
	schemaExtractedEdges     = "ExtractedEdges"
	schemaEdgeTimestamps     = "EdgeTimestamps"
	schemaNodeResolutions    = "NodeResolutions"
	schemaEdgeDuplicate      = "EdgeDuplicate"
	schemaSummarizedEntities = "SummarizedEntities"
)

// scriptedLLM serves the corpus's canned extraction responses keyed by
// response schema name and counts every call, so the run report can show that
// the script covered everything the seeding triggered.
type scriptedLLM struct {
	corpus *corpus
	mu     sync.Mutex
	calls  map[string]int
}

func newScriptedLLM(source *corpus) *scriptedLLM {
	return &scriptedLLM{corpus: source, calls: map[string]int{}}
}

func (s *scriptedLLM) Generate(ctx context.Context, _ llm.Tier, messages []llm.Message, schema *llm.Schema) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	s.mu.Lock()
	s.calls[schema.Name]++
	call := s.calls[schema.Name]
	s.mu.Unlock()

	user := userText(messages)
	switch schema.Name {
	case schemaExtractedEntities:
		return s.corpus.entitiesResponse(user)
	case schemaExtractedEdges:
		return s.corpus.edgesResponse(user)
	case schemaNodeResolutions:
		// Every fixture entity is either new or an exact name match, so a
		// dedupe call that still happens resolves nothing and the extracted
		// node stands.
		return `{"entity_resolutions":[]}`, nil
	case schemaEdgeDuplicate:
		return s.corpus.duplicateResponse(user)
	case schemaEdgeTimestamps:
		// The only edges reaching the timestamp prompt are the ones whose
		// fixture pins both bounds empty; the response keeps them empty.
		return `{"valid_at":null,"invalid_at":null}`, nil
	case schemaSummarizedEntities:
		return `{"summaries":[]}`, nil
	default:
		return "", fmt.Errorf(
			"the temporal lane script has no response for the generate schema %q (call %d of that schema): the seeded corpus reached a prompt the script does not cover, so the run cannot claim its facts were deterministic. Add the response to the lane script or change the corpus; nothing was guessed",
			schema.Name, call)
	}
}

// callCounts snapshots the per-schema call tally for the report.
func (s *scriptedLLM) callCounts() map[string]int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return maps.Clone(s.calls)
}

// userText joins the user-role messages of one call.
func userText(messages []llm.Message) string {
	var b strings.Builder
	for _, message := range messages {
		if message.Role != llm.RoleUser {
			continue
		}
		if b.Len() > 0 {
			b.WriteString("\n")
		}
		b.WriteString(message.Text)
	}
	return b.String()
}

// deterministicEmbedder maps text to a stable unit vector, so identical text
// always embeds identically and the lane needs no embedding service.
type deterministicEmbedder struct{}

func (deterministicEmbedder) Dimension() int { return vectorDimension }

func (deterministicEmbedder) EmbedBatch(ctx context.Context, texts []string) ([][]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	out := make([][]float32, len(texts))
	for i, text := range texts {
		out[i] = laneVector(text)
	}
	return out, nil
}

// laneVector derives one deterministic unit vector from the text.
func laneVector(text string) []float32 {
	var hash uint64 = 1469598103934665603
	for _, b := range []byte(text) {
		hash ^= uint64(b)
		hash *= 1099511628211
	}
	vec := make([]float32, vectorDimension)
	var squares float64
	for i := range vec {
		hash ^= hash << 13
		hash ^= hash >> 7
		hash ^= hash << 17
		value := float64(int64(hash%2001)-1000) / 1000
		vec[i] = float32(value)
		squares += value * value
	}
	if squares == 0 {
		vec[0] = 1
		return vec
	}
	norm := float32(math.Sqrt(squares))
	for i := range vec {
		vec[i] /= norm
	}
	return vec
}

// deterministicCrossEncoder scores an exact text match above everything else
// and every other passage equally. The pinned recipe fuses without a
// cross-encoder pass, so this client exists to satisfy the construction
// contract and to keep the lane honest if a recipe ever starts reranking.
type deterministicCrossEncoder struct{}

func (deterministicCrossEncoder) Rerank(ctx context.Context, query string, texts []string) ([]crossencoder.ScoredIndex, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	out := make([]crossencoder.ScoredIndex, len(texts))
	for i, text := range texts {
		score := 0.5
		if text == query {
			score = 1
		}
		out[i] = crossencoder.ScoredIndex{Index: i, Score: score}
	}
	return out, nil
}

// sequenceClock hands out one strictly advancing instant per call, so the
// creation stamps of the seeded facts are distinct and a creation-time
// boundary shape can discriminate between them. It is safe for concurrent
// use because the engine stamps from several pipeline stages.
type sequenceClock struct {
	mu   sync.Mutex
	next time.Time
}

func newSequenceClock(epoch time.Time) *sequenceClock {
	return &sequenceClock{next: epoch}
}

func (c *sequenceClock) Now() time.Time {
	c.mu.Lock()
	defer c.mu.Unlock()
	now := c.next
	c.next = c.next.Add(time.Second)
	return now
}

// TestScriptedLLMRejectsUnscriptedSchema pins the script's discovery
// mechanism: a generate call the script does not cover fails with the schema
// name, instead of answering with something plausible and seeding facts the
// corpus never described.
func TestScriptedLLMRejectsUnscriptedSchema(t *testing.T) {
	client := newScriptedLLM(newCorpus())
	_, err := client.Generate(t.Context(), llm.TierDefault, nil, &llm.Schema{Name: "SomeFutureSchema"})
	if err == nil {
		t.Fatalf("a generate call for an unscripted schema returned no error; the run would seed with an unnoticed empty or guessed response")
	}
	if !strings.Contains(err.Error(), "SomeFutureSchema") {
		t.Errorf("the unscripted-schema error does not name the schema, so the caller cannot tell which script entry to add: %v", err)
	}
}

var (
	_ llm.LLMClient             = (*scriptedLLM)(nil)
	_ embedder.Embedder         = deterministicEmbedder{}
	_ crossencoder.CrossEncoder = deterministicCrossEncoder{}
	_ graphmemory.Clock         = (*sequenceClock)(nil)
)
