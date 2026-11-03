package graphmemory

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/driver"
	"github.com/hornwind/tg-harness/internal/graphmemory/fanout"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

// Partial-write failures between the persistence points: the surfaced
// error's kind and the partial state's visibility to subsequent reads are
// asserted together, because the pair is the contract - no snapshot
// isolation, no transaction illusion, and the failure still classified.
// The embedder's short/wrong-dimension/non-finite rejections before any
// graph operation are already pinned by the embedder and driver package
// tests; the batches here cover the pipeline-level pair.

// failingEntityStore wraps the entity store and fails every save with a
// query-classified error, the shape a real database failure arrives in.
type failingEntityStore struct {
	entitiesStore
	cause error
}

func (s failingEntityStore) SaveBatch(ctx context.Context, nodes []models.EntityNode) error {
	_ = ctx
	_ = nodes
	return grapherr.QueryError("entity-save", s.cause)
}

// A database failure between the episode write and the entity write
// surfaces a Query-kind error, and the episode from the first persistence
// point stays visible to later reads while nothing after the failing
// statement landed.
func TestPartialWriteDBFailureBetweenPersistencePoints(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	base := env.g.reposFor
	env.g.reposFor = func(view *driver.GraphView) repoBundle {
		bundle := base(view)
		bundle.entities = failingEntityStore{entitiesStore: bundle.entities, cause: errors.New("db unavailable")}
		return bundle
	}

	_, err := env.add()
	if err == nil {
		t.Fatal("the entity-write failure must surface")
	}
	gErr, ok := errors.AsType[*grapherr.Error](err)
	if !ok || gErr.Kind != grapherr.KindQuery {
		t.Fatalf("surfaced error = %+v, want the Query kind", err)
	}

	// Point 1 remains: the episode is readable through the store a later
	// call reads, and the writes after the failing statement never
	// happened.
	persisted := storedEpisodes(env.store)
	if len(persisted) != 1 {
		t.Fatalf("persisted episodes = %d, want exactly the first persistence point's episode", len(persisted))
	}
	for _, kind := range env.store.writeOrder() {
		if kind != "episode" {
			t.Fatalf("write order = %v, want the episode write only; nothing later may land", env.store.writeOrder())
		}
	}
	if mentions := env.store.savedMentions(); len(mentions) != 0 {
		t.Fatalf("MENTIONS after the failure = %d, want none", len(mentions))
	}

	// Visibility through the public API: a re-add with the persisted UUID
	// pins get-or-update, proving the partial state is what the next call
	// reads.
	env.g.reposFor = base
	pinned := persisted[0].UUID
	req := env.request()
	req.EpisodeUUID = &pinned
	if _, err := env.g.AddEpisode(t.Context(), req); err != nil {
		t.Fatalf("re-add over the partial state: %v", err)
	}
}

// A wrong-dimension embedder passes the pipeline's count checks at the
// name-embedding step, so the failure surfaces one persistence point
// later: the entity store's batch prevalidation (mirrored here; the
// driver's own is pinned by its package tests) rejects the vectors with
// the Validation kind after the episode was already written, and the
// episode remains visible while the rejected batch wrote nothing.
func TestPartialWriteValidationFailureAfterFirstPoint(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	env.emb = &shortDimEmbedder{dim: 3}
	env.rebuild(*env.baseConfig())
	base := env.g.reposFor
	env.g.reposFor = func(view *driver.GraphView) repoBundle {
		bundle := base(view)
		bundle.entities = dimCheckingEntityStore{entitiesStore: bundle.entities, dim: 4}
		return bundle
	}

	_, err := env.add()
	if err == nil {
		t.Fatal("the wrong-dimension embedding failure must surface")
	}
	gErr, ok := errors.AsType[*grapherr.Error](err)
	if !ok || gErr.Kind != grapherr.KindValidation {
		t.Fatalf("surfaced error = %+v, want the Validation kind", err)
	}
	if persisted := storedEpisodes(env.store); len(persisted) != 1 {
		t.Fatalf("persisted episodes = %d, want the first point's episode to remain after a later validation failure", len(persisted))
	}
	for _, kind := range env.store.writeOrder() {
		if kind != "episode" {
			t.Fatalf("write order = %v, want the episode write only; the rejected batch wrote nothing", env.store.writeOrder())
		}
	}
}

// A failure before the first persistence point leaves the store
// completely untouched: extraction fails, nothing is written.
func TestPartialWriteExtractionFailureZeroWrites(t *testing.T) {
	t.Parallel()
	env := newScriptedEnv(t)
	env.llm.fail = func(call llmCall, _ int) error {
		if call.Schema == "ExtractedEntities" {
			return errors.New("extraction model unavailable")
		}
		return nil
	}
	_, err := env.add()
	if err == nil {
		t.Fatal("the extraction failure must surface")
	}
	if order := env.store.writeOrder(); len(order) != 0 {
		t.Fatalf("write order = %v, want zero writes before the first persistence point", order)
	}
}

// shortDimEmbedder returns per-text vectors of a fixed wrong dimension;
// the batch count stays correct so only the dimension checks reject it.
type shortDimEmbedder struct {
	dim int
}

func (s *shortDimEmbedder) EmbedBatch(_ context.Context, texts []string) ([][]float32, error) {
	out := make([][]float32, len(texts))
	for i, text := range texts {
		vector := vectorFor(text)
		out[i] = vector[:min(s.dim, len(vector))]
	}
	return out, nil
}

// dimCheckingEntityStore mirrors the driver's batch prevalidation contract
// on the scripted stores: the whole batch rejects with a Validation-kind
// error before any write when a vector's dimension is wrong.
type dimCheckingEntityStore struct {
	entitiesStore
	dim int
}

func (s dimCheckingEntityStore) SaveBatch(ctx context.Context, nodes []models.EntityNode) error {
	for i, node := range nodes {
		if len(node.NameEmbedding) != s.dim {
			return grapherr.NewValidationError("entity-save", fmt.Sprintf(
				"node %d name_embedding has the wrong dimension: got %d floats, want %d; nothing was written",
				i, len(node.NameEmbedding), s.dim))
		}
	}
	return s.entitiesStore.SaveBatch(ctx, nodes)
}

// Folded review riders, fake-based hardening additions.

// A context already canceled at entry fails the bounded fan-out even when
// no work was requested: the cancellation check precedes the zero-work
// short circuit, so a caller never mistakes silence for success.
func TestRunBoundedCancelledContextWithZeroTasks(t *testing.T) {
	t.Parallel()
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	ran := false
	results, err := fanout.RunBounded(ctx, 4, 0, func(_ context.Context, _ int) (struct{}, error) {
		ran = true
		return struct{}{}, nil
	})
	if err == nil {
		t.Fatal("a canceled context must fail the fan-out even with zero tasks")
	}
	if results != nil {
		t.Fatalf("results = %v, want nil alongside the error", results)
	}
	if ran {
		t.Fatal("no task may run")
	}
	gErr, ok := errors.AsType[*grapherr.Error](err)
	if !ok || gErr.Kind != grapherr.KindCancelled {
		t.Fatalf("error = %+v, want the Canceled kind", err)
	}
	if !errors.Is(err, context.Canceled) {
		t.Fatalf("error = %v, want the cancellation cause wrapped", err)
	}
	// The live-context counterpart: zero tasks on a live context succeed
	// with an empty result and no task run.
	results, err = fanout.RunBounded(t.Context(), 4, 0, func(_ context.Context, _ int) (struct{}, error) {
		ran = true
		return struct{}{}, nil
	})
	if err != nil || len(results) != 0 || ran {
		t.Fatalf("live zero-task fan-out = %v, %v, ran=%v; want empty success with no run", results, err, ran)
	}
}

// The attribute shape check accepts a nil map by construction; the empty
// map is already pinned elsewhere.
func TestValidateAttributesNilInput(t *testing.T) {
	t.Parallel()
	if err := models.ValidateAttributes(nil); err != nil {
		t.Fatalf("nil attributes must pass the shape check, got %v", err)
	}
	if err := models.ValidateAttributes(models.Attributes{}); err != nil {
		t.Fatalf("empty attributes must pass the shape check, got %v", err)
	}
}

// The pipeline's node-similarity query check validates against the ROOT
// driver's configured dimension, not the embedder package's default width:
// a deployment on a non-default width must not have every dedup similarity
// query rejected before dispatch. Found by the pinned-image hardening run.
func TestNodeSimilarityQueryCheckFollowsRootDimension(t *testing.T) {
	t.Parallel()
	root, err := driver.New(driver.Config{
		Addr:            "localhost:1",
		VectorDimension: 4,
		Metric:          "cosine",
		ConnectTimeout:  100 * time.Millisecond,
		ReadTimeout:     100 * time.Millisecond,
		WriteTimeout:    100 * time.Millisecond,
		QueryTimeout:    100 * time.Millisecond,
	})
	if err != nil {
		t.Fatalf("driver.New: %v", err)
	}
	defer func() { _ = root.Close() }()
	queries := rootQueries{root: root}
	view := root.View(strPtr("dimcheck"))

	// A vector wider than the root's configured width fails the check
	// before any dispatch, naming the root's dimension as the authority.
	_, err = queries.nodeSimilarity(t.Context(), view, make([]float32, 1024), "dimcheck", 5, 0)
	if err == nil {
		t.Fatal("a 1024-float vector against a 4-dimension root must fail the pre-dispatch check")
	}
	gErr, ok := errors.AsType[*grapherr.Error](err)
	if !ok || gErr.Kind != grapherr.KindValidation {
		t.Fatalf("error = %+v, want the Validation kind", err)
	}
	if !strings.Contains(err.Error(), "want 4") {
		t.Fatalf("error = %v, want the root's configured dimension as the expected width", err)
	}

	// A matching-width vector passes the check: the failure that follows is
	// the unreachable-address dispatch, never the dimension check.
	_, err = queries.nodeSimilarity(t.Context(), view, make([]float32, 4), "dimcheck", 5, 0)
	if err == nil {
		t.Fatal("dispatch against an unreachable address must fail")
	}
	if strings.Contains(err.Error(), "dimension") {
		t.Fatalf("a matching-width vector must not fail the dimension check, got %v", err)
	}
}
