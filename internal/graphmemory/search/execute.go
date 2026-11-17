// Portions adapted from Graphiti; modified for this Go implementation.
// Original portions Copyright 2024, Zep Software, Inc. (Apache-2.0).
// See LICENSE and NOTICE.md in the graphmemory component.

package search

import (
	"cmp"
	"context"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/internal/graphmemory/crossencoder"
	"github.com/hornwind/tg-harness/internal/graphmemory/embedder"
	"github.com/hornwind/tg-harness/internal/graphmemory/fanout"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/utils"
)

const opScopeSearch = "scope-search"

// maxRerankRunes bounds cumulative document runes plus the query once;
// zero disables that budget. maxRerankDocuments is the hard document
// ceiling. The top candidate is always admitted even when it alone
// exceeds an enabled rune budget.
const (
	maxRerankRunes     = 0
	maxRerankDocuments = 30
)

// NodeSearcher retrieves node-scope candidates for one retrieval method.
// The contract mirrors the edge seam: limit is the per-method candidate
// budget, minScore bounds the similarity method only, and a nil filter
// means no fields set.
type NodeSearcher interface {
	NodeCandidates(ctx context.Context, method Method, q Query, limit int, minScore float64, filter *NodeSearchFilter) ([]Candidate, error)
}

// CommunitySearcher retrieves community-scope candidates. Community
// search takes no filter input: the scope's filter surface is empty by
// contract, so there is no filter parameter at all.
type CommunitySearcher interface {
	CommunityCandidates(ctx context.Context, method Method, q Query, limit int, minScore float64) ([]Candidate, error)
}

// EpisodeSearcher retrieves episode-scope candidates. Episode search runs
// fulltext only (the upstream executor dispatches no per-method tasks,
// search.py:707-714) and takes no filter input.
type EpisodeSearcher interface {
	EpisodeCandidates(ctx context.Context, q Query, limit int) ([]Candidate, error)
}

// EntityReader hydrates candidate UUIDs into their stored entities.
// Readers return the entities they hold in any order; the executors keep
// their own first-seen candidate order and only look entries up.
type EntityReader interface {
	EdgesByUUIDs(ctx context.Context, uuids []string) ([]models.EntityEdge, error)
	NodesByUUIDs(ctx context.Context, uuids []string) ([]models.EntityNode, error)
	CommunitiesByUUIDs(ctx context.Context, uuids []string) ([]models.CommunityNode, error)
	EpisodesByUUIDs(ctx context.Context, uuids []string) ([]models.EpisodicNode, error)
}

// EmbeddingReader loads the stored vectors of the MMR reranker's
// candidates, the port of the upstream per-scope embedding loaders. A
// UUID the reader omits drops out of the MMR candidate set: the upstream
// loaders skip rows without a stored embedding, so those candidates
// cannot be scored.
type EmbeddingReader interface {
	EdgeEmbeddingsByUUIDs(ctx context.Context, uuids []string) (map[string][]float64, error)
	NodeEmbeddingsByUUIDs(ctx context.Context, uuids []string) (map[string][]float64, error)
	CommunityEmbeddingsByUUIDs(ctx context.Context, uuids []string) (map[string][]float64, error)
}

// NodeDistanceRanker orders node UUIDs by graph distance from a center
// node: the center itself ranks first when it is among nodeUUIDs, direct
// RELATES_TO neighbors follow at distance 1, everything else sits at
// infinite distance (search_utils.py:1804-1863). Each survivor carries
// the score 1/distance and entries whose score falls below minScore drop
// out, exactly as the upstream reranker filters.
type NodeDistanceRanker interface {
	RankByDistance(ctx context.Context, nodeUUIDs []string, centerNodeUUID string, minScore float64) ([]utils.ScoredID, error)
}

// MentionCounter reports how many episodes mention each entity node.
// A node with no entry counts as zero mentions.
type MentionCounter interface {
	MentionCounts(ctx context.Context, nodeUUIDs []string) (map[string]int, error)
}

// ScopeSearcherSet is the per-scope candidate retrieval for one search
// call, bound to that call's group scope.
type ScopeSearcherSet struct {
	Edge      Searcher
	Node      NodeSearcher
	Community CommunitySearcher
	Episode   EpisodeSearcher
}

// ScopeSearchers builds the retrieval seams for one search call, binding
// them to the call's group scope. An empty group-ID list and the
// singleton [""] both mean the default graph; that normalization happens
// before this call, so an implementation never sees the [""] shape.
type ScopeSearchers interface {
	Searchers(groupIDs []string) (ScopeSearcherSet, error)
}

// Deps carries every collaborator a public search composes. Every seam
// may be nil; a nil seam fails with a validation error naming it, and
// only when a recipe actually needs it. The observer is the exception:
// nil disables measurement and never fails a search.
type Deps struct {
	Searchers  ScopeSearchers
	Reader     EntityReader
	Embeddings EmbeddingReader
	Distances  NodeDistanceRanker
	Mentions   MentionCounter
	Embedder   embedder.Embedder
	// EmbeddingDimension is the configured vector width the generated
	// query vector must carry. A positive width is enforced with the
	// shared vector check before any scope dispatch, so an injected
	// embedder whose answers disagree with the width its Dimension()
	// declares fails locally instead of at vector-query dispatch; the
	// composition-time Dimension() agreement stays an early check, never
	// the only one. Zero means the call declares no width and the
	// generated vector is trusted as returned.
	EmbeddingDimension int
	Reranker           crossencoder.CrossEncoder
	// MaxCoroutines bounds every fan-out one search runs (the scope
	// gather plus each scope's method gather). Zero means the shared
	// fan-out default; the worst-case in-flight retrieval calls are
	// min(active scopes, MaxCoroutines) x min(max methods, MaxCoroutines).
	MaxCoroutines int
	// Observer receives one measurement per retrieval channel of this
	// search. Copied from the call input; nil disables measurement.
	Observer ScoreObserver
}

// coroutines resolves the fan-out bound for this search.
func (d Deps) coroutines() int {
	return cmp.Or(d.MaxCoroutines, fanout.MaxCoroutinesDefault)
}

// Results is one public search's outcome: the per-scope entity lists
// with their reranker score lists. Within a scope the two lists align
// positionally, except the node-distance edge path, where the upstream
// executor truncates the entity and score lists independently and they
// may end at different points (search.py:454-470).
type Results struct {
	Edges           []models.EntityEdge
	EdgeScores      []float64
	Nodes           []models.EntityNode
	NodeScores      []float64
	Episodes        []models.EpisodicNode
	EpisodeScores   []float64
	Communities     []models.CommunityNode
	CommunityScores []float64
	// RerankTruncated is engine-set on the cross-encoder paths: true when
	// budget or cap admission dropped candidates, or when the reranker
	// floor filtered a fully admitted window; false when every candidate
	// fit and survived. Consumers use it instead of a result-count
	// comparison, which a dynamic rerank window makes meaningless.
	RerankTruncated bool
}

// fusedScored fuses per-method rank lists and drops entries below the
// reranker minimum: the upstream rrf(min_score=...) shape. Ties keep
// first-seen order.
func fusedScored(rankLists [][]string, minScore float64) []utils.ScoredID {
	fused := utils.FuseRRF(rankLists)
	out := make([]utils.ScoredID, 0, len(fused))
	for _, scored := range fused {
		if scored.Score >= minScore {
			out = append(out, scored)
		}
	}
	return out
}

// uuidsAndScores splits a scored list into its parallel slices.
func uuidsAndScores(scored []utils.ScoredID) ([]string, []float64) {
	uuids := make([]string, len(scored))
	scores := make([]float64, len(scored))
	for i, s := range scored {
		uuids[i] = s.ID
		scores[i] = s.Score
	}
	return uuids, scores
}

// mmrLambda resolves the recipe's lambda: zero means the shared default.
func mmrLambda(r Recipe) float64 {
	return cmp.Or(r.MMRLambda, utils.DefaultMMRLambda)
}

// dedupByPortion builds the passage map every cross-encoder path uses:
// passage keys keep first-seen order while later duplicates overwrite the
// mapped UUID - the upstream dict comprehension, whose UUID omission is
// the pinned quirk (two entities sharing one passage text collapse to the
// LAST one; the other's UUID is unreachable).
func dedupByPortion[T any](items []T, uuidOf func(T) string, portionOf func(T) string) ([]string, map[string]string) {
	order := make([]string, 0, len(items))
	byPortion := make(map[string]string, len(items))
	for _, item := range items {
		portion := portionOf(item)
		if _, seen := byPortion[portion]; !seen {
			order = append(order, portion)
		}
		byPortion[portion] = uuidOf(item)
	}
	return order, byPortion
}

// admitRerankDocuments admits deduplicated documents in seed order while
// the cumulative document runes, plus the query counted once, stay within
// maxRunes, stopping at the maxRerankDocuments hard cap. Zero disables
// the rune budget. Admission is PREFIX-STOP: the first document that
// would exceed the budget ends the window; later smaller documents never skip ahead. The top document
// is ALWAYS admitted, even when it alone exceeds the budget. The boolean
// reports whether any candidate was dropped by the budget or the cap.
func admitRerankDocuments(query string, documents []string, maxRunes int) ([]string, bool) {
	remaining := maxRunes - utf8.RuneCountInString(query)
	admitted := make([]string, 0, min(len(documents), maxRerankDocuments))
	used := 0
	for _, document := range documents {
		if len(admitted) == maxRerankDocuments {
			return admitted, true
		}
		runes := utf8.RuneCountInString(document)
		if maxRunes > 0 && len(admitted) > 0 && used+runes > remaining {
			return admitted, true
		}
		admitted = append(admitted, document)
		used += runes
	}
	return admitted, false
}

// nodeDocument includes the summary so the reranker can assess matches
// found through the node's lexical context as well as its name.
func nodeDocument(n models.EntityNode) string {
	if strings.TrimSpace(n.Summary) == "" {
		return n.Name
	}
	return n.Name + "\n" + n.Summary
}

// crossEncoderRank ranks passages and returns the survivors at or above
// the reranker minimum, in the reranker's order. An empty passage list
// makes no reranker call (the contract's short-circuit) and returns
// nothing.
func crossEncoderRank(ctx context.Context, d Deps, query string, passages []string, minScore float64) ([]string, []float64, error) {
	if len(passages) == 0 {
		return nil, nil, nil
	}
	ranked, err := d.Reranker.Rerank(ctx, query, passages)
	if err != nil {
		return nil, nil, classifySearchError(opScopeSearch, err)
	}
	var keys []string
	var scores []float64
	for _, entry := range ranked {
		if entry.Score >= minScore {
			keys = append(keys, passages[entry.Index])
			scores = append(scores, entry.Score)
		}
	}
	return keys, scores, nil
}

// mmrOrder scores the candidates that carry a stored vector, in the
// candidates' first-seen order, and returns the survivors at or above the
// reranker minimum. dim is the configured vector width; a nonpositive
// value falls back to the query vector's own width, so a candidate whose
// stored vector disagrees with either is rejected here rather than inside
// the scoring math.
func mmrOrder(queryVector []float32, dim int, uuidOrder []string, vectors map[string][]float64, lambda float64, minScore float64) ([]string, []float64, error) {
	want := dim
	if want <= 0 {
		want = len(queryVector)
	}
	ids := make([]string, 0, len(uuidOrder))
	candidates := make([][]float64, 0, len(uuidOrder))
	for _, uuid := range uuidOrder {
		vector, ok := vectors[uuid]
		if !ok {
			continue
		}
		if err := checkStoredVector(uuid, vector, want); err != nil {
			return nil, nil, err
		}
		ids = append(ids, uuid)
		candidates = append(candidates, vector)
	}
	if len(candidates) == 0 {
		return nil, nil, nil
	}
	scored, err := utils.MMRScore(float64s(queryVector), candidates, lambda)
	if err != nil {
		return nil, nil, classifySearchError(opScopeSearch, err)
	}
	var uuids []string
	var scores []float64
	for _, entry := range scored {
		if entry.Score < minScore {
			continue
		}
		index, err := strconv.Atoi(entry.ID)
		if err != nil {
			return nil, nil, grapherr.NewValidationError(opScopeSearch, fmt.Sprintf(
				"the MMR stage produced the candidate index %q, which is not a position: this is an internal invariant break, report it with the recipe",
				entry.ID,
			))
		}
		uuids = append(uuids, ids[index])
		scores = append(scores, entry.Score)
	}
	return uuids, scores, nil
}

// float64s widens a float32 vector; every element converts exactly.
func float64s(vector []float32) []float64 {
	out := make([]float64, len(vector))
	for i, x := range vector {
		out[i] = float64(x)
	}
	return out
}

// checkStoredVector validates one stored candidate vector before it can
// reach the MMR math: a NaN or either infinity poisons the score it
// produces (NaN bypasses the minimum-score gate and can surface inside a
// successful result), and a width that disagrees with the expected one
// means the stored value came from a different embedding model than the
// query. A vector genuinely absent from the reader's map never reaches
// this check; absent vectors drop out of the candidate set, not the call.
func checkStoredVector(uuid string, vector []float64, want int) error {
	for _, value := range vector {
		if math.IsNaN(value) || math.IsInf(value, 0) {
			return grapherr.NewValidationError(opScopeSearch, fmt.Sprintf(
				"the stored vector of candidate %q holds the non-finite value %v: a non-finite vector scores NaN and would poison the ranking; re-ingest the entity or repair its stored embedding",
				uuid, value,
			))
		}
	}
	if len(vector) != want {
		return grapherr.NewValidationError(opScopeSearch, fmt.Sprintf(
			"the stored vector of candidate %q has width %d, want %d: stored and query embeddings must come from the same model; re-ingest the entity or repair its stored embedding",
			uuid, len(vector), want,
		))
	}
	return nil
}

// firstSeenUUIDs flattens per-method candidate lists into the unique-UUID
// order the entity maps use upstream (edge_uuid_map and siblings).
func firstSeenUUIDs(results [][]Candidate) []string {
	seen := make(map[string]struct{})
	var order []string
	for _, candidates := range results {
		for _, candidate := range candidates {
			if _, ok := seen[candidate.UUID]; !ok {
				seen[candidate.UUID] = struct{}{}
				order = append(order, candidate.UUID)
			}
		}
	}
	return order
}

// rankListsFrom extracts each method's candidate UUID order.
func rankListsFrom(results [][]Candidate) [][]string {
	lists := make([][]string, len(results))
	for i, candidates := range results {
		lists[i] = make([]string, len(candidates))
		for j, candidate := range candidates {
			lists[i][j] = candidate.UUID
		}
	}
	return lists
}

// missingSeam builds the validation error for a nil dependency a recipe
// needs.
func missingSeam(what, recipe string) error {
	return grapherr.NewValidationError(opScopeSearch, fmt.Sprintf(
		"recipe %q needs %s but the search dependencies carry none: supply it in Deps or pick a recipe that does not use it",
		recipe, what,
	))
}

// missingCenter is the node-distance input contract: upstream raises a
// reranker error when no center node was supplied (search.py:422-423).
func missingCenter(r Recipe) error {
	return grapherr.NewValidationError(opScopeSearch, fmt.Sprintf(
		"recipe %q reranks by node distance but no center node was supplied: pass CenterNodeUUID, or pick a recipe whose reranker needs no center",
		r.Name,
	))
}

// runEdges executes one edge-scope recipe: per-method candidates at the
// doubled budget, the breadth-first expansion when the recipe carries the
// method and the caller supplied no origins, then the recipe's reranker
// stage over the deduplicated candidate union (search.py:259-470).
func runEdges(ctx context.Context, d Deps, s Searcher, r Recipe, q Query, filter *EdgeSearchFilter, centerNodeUUID *string) ([]models.EntityEdge, []float64, bool, error) {
	if err := filter.Validate(); err != nil {
		return nil, nil, false, err
	}
	// The center node is a hard input contract of the node-distance
	// reranker, checked before anything runs so a misconfigured call
	// fails before touching the graph.
	if r.Reranker == RerankerNodeDistance && centerNodeUUID == nil {
		return nil, nil, false, missingCenter(r)
	}
	budget := 2 * r.Limit
	results, err := fanout.RunBounded(ctx, d.coroutines(), len(r.Methods), func(ctx context.Context, i int) ([]Candidate, error) {
		method := r.Methods[i]
		return s.EdgeCandidates(ctx, method, q, budget, methodMinScore(r, method), filter)
	})
	if err != nil {
		return nil, nil, false, err
	}
	// Breadth-first expansion: with the method configured but no
	// caller-supplied origins, every source endpoint gathered so far
	// seeds one more breadth-first pass, its result appended as another
	// rank list (search.py:341-362). Duplicate sources are kept.
	if slices.Contains(r.Methods, MethodBFS) && q.BFSOriginNodeUUIDs == nil {
		var sources []string
		if len(results) > 0 {
			edges, err := lookupEdges(ctx, d, firstSeenUUIDs(results))
			if err != nil {
				return nil, nil, false, err
			}
			for _, candidates := range results {
				for _, candidate := range candidates {
					if edge, ok := edges[candidate.UUID]; ok {
						sources = append(sources, edge.SourceNodeUUID)
					}
				}
			}
		}
		expanded, err := s.EdgeCandidates(ctx, MethodBFS, Query{BFSOriginNodeUUIDs: sources}, budget, 0, filter)
		if err != nil {
			return nil, nil, false, err
		}
		results = append(results, expanded)
	}
	observeCandidates(d.Observer, r, results)
	filterBM25Candidates(r, results)
	uuidOrder := firstSeenUUIDs(results)
	if len(uuidOrder) == 0 {
		return nil, nil, false, nil
	}
	edges, err := lookupEdges(ctx, d, uuidOrder)
	if err != nil {
		return nil, nil, false, err
	}
	rankLists := rankListsFrom(results)

	var uuids []string
	var scores []float64
	var rerankTruncated bool
	switch r.Reranker {
	case RerankerRRF, RerankerEpisodeMentions:
		// Episode-mentions ranks over the RRF-fused order, so the fusion
		// runs first here exactly as on the plain RRF path
		// (search.py:377-383).
		fused, err := fuseCandidates(r, results, r.RerankerMinScore)
		if err != nil {
			return nil, nil, false, err
		}
		uuids, scores = uuidsAndScores(fused)
	case RerankerMMR:
		if d.Embeddings == nil {
			return nil, nil, false, missingSeam("an embedding reader for the stored fact vectors", r.Name)
		}
		vectors, err := d.Embeddings.EdgeEmbeddingsByUUIDs(ctx, uuidOrder)
		if err != nil {
			return nil, nil, false, err
		}
		uuids, scores, err = mmrOrder(q.Embedding, d.EmbeddingDimension, uuidOrder, vectors, mmrLambda(r), r.RerankerMinScore)
		if err != nil {
			return nil, nil, false, err
		}
	case RerankerCrossEncoder:
		// The edge shape seeds with RRF at a ZERO minimum - the reranker
		// floor belongs to reranker scores only, never to the 0..2 RRF
		// scale - collapses duplicate FACT texts, then admits a rune-
		// bounded prefix of the deduplicated seed order to the reranker.
		if d.Reranker == nil {
			return nil, nil, false, missingSeam("a cross-encoder reranker", r.Name)
		}
		seeded, err := fuseCandidates(r, results, 0)
		if err != nil {
			return nil, nil, false, err
		}
		top := make([]models.EntityEdge, 0, len(seeded))
		for _, scored := range seeded {
			if edge, ok := edges[scored.ID]; ok {
				top = append(top, edge)
			}
		}
		facts, factToUUID := dedupByPortion(top, func(e models.EntityEdge) string { return e.UUID }, func(e models.EntityEdge) string { return e.Fact })
		admitted, dropped := admitRerankDocuments(q.Text, facts, maxRerankRunes)
		factKeys, factScores, err := crossEncoderRank(ctx, d, q.Text, admitted, r.RerankerMinScore)
		if err != nil {
			return nil, nil, false, err
		}
		for _, fact := range factKeys {
			uuids = append(uuids, factToUUID[fact])
		}
		scores = factScores
		rerankTruncated = dropped || len(factKeys) < len(admitted)
	case RerankerNodeDistance:
		if d.Distances == nil {
			return nil, nil, false, missingSeam("a node-distance ranker", r.Name)
		}
		seeded := fusedScored(rankLists, r.RerankerMinScore)
		// Group the fused edges under their source endpoints, preserving
		// first-seen order inside each group and for the groups
		// themselves; the ranked node order then lays out the edges.
		groupOrder := make([]string, 0, len(seeded))
		groups := make(map[string][]string)
		for _, scored := range seeded {
			edge, ok := edges[scored.ID]
			if !ok {
				continue
			}
			if _, seen := groups[edge.SourceNodeUUID]; !seen {
				groupOrder = append(groupOrder, edge.SourceNodeUUID)
			}
			groups[edge.SourceNodeUUID] = append(groups[edge.SourceNodeUUID], edge.UUID)
		}
		ranked, err := d.Distances.RankByDistance(ctx, groupOrder, *centerNodeUUID, r.RerankerMinScore)
		if err != nil {
			return nil, nil, false, err
		}
		for _, node := range ranked {
			uuids = append(uuids, groups[node.ID]...)
			scores = append(scores, node.Score)
		}
	}
	// Node distance is the one reranker whose score list is not paired
	// per edge: one score per ranked node lays out that node's whole edge
	// group, so the two lists have different lengths by construction and
	// truncate at the limit independently, ending at different points
	// (search.py:454-470). Every other reranker pairs one edge with one
	// score, and a candidate whose hydration misses drops out TOGETHER
	// WITH its own score - survivors never inherit a dropped candidate's
	// score.
	if r.Reranker == RerankerNodeDistance {
		out := make([]models.EntityEdge, 0, len(uuids))
		for _, uuid := range uuids {
			if edge, ok := edges[uuid]; ok {
				out = append(out, edge)
			}
		}
		if len(out) > r.Limit {
			out = out[:r.Limit]
		}
		return out, scores[:min(len(scores), r.Limit)], rerankTruncated, nil
	}
	out := make([]models.EntityEdge, 0, len(uuids))
	survivingScores := make([]float64, 0, len(uuids))
	for i, uuid := range uuids {
		if edge, ok := edges[uuid]; ok {
			out = append(out, edge)
			survivingScores = append(survivingScores, scores[i])
		}
	}
	// The episode-mentions reranker sorts the WHOLE fused entity list by
	// episode attribution count, descending, stably over the fused order,
	// and the final limit is taken after the sort; edges without any
	// attribution keep flowing at count zero. The score list keeps the
	// fused order - the upstream sort touches only the entity list
	// (search.py:459-470).
	if r.Reranker == RerankerEpisodeMentions {
		slices.SortStableFunc(out, func(a, b models.EntityEdge) int {
			return cmp.Compare(len(b.Episodes), len(a.Episodes))
		})
	}
	if len(out) > r.Limit {
		out = out[:r.Limit]
	}
	return out, survivingScores[:min(len(survivingScores), r.Limit)], rerankTruncated, nil
}

// runNodes executes one node-scope recipe (search.py:473-673): the same
// method fan-out and breadth-first expansion as the edge scope (seeded
// here by the gathered nodes themselves), then the node reranker stages.
func runNodes(ctx context.Context, d Deps, s NodeSearcher, r Recipe, q Query, filter *NodeSearchFilter, centerNodeUUID *string) ([]models.EntityNode, []float64, bool, error) {
	// The center node is a hard input contract of the node-distance
	// reranker, checked before anything runs so a misconfigured call
	// fails before touching the graph.
	if r.Reranker == RerankerNodeDistance && centerNodeUUID == nil {
		return nil, nil, false, missingCenter(r)
	}
	budget := 2 * r.Limit
	results, err := fanout.RunBounded(ctx, d.coroutines(), len(r.Methods), func(ctx context.Context, i int) ([]Candidate, error) {
		method := r.Methods[i]
		return s.NodeCandidates(ctx, method, q, budget, methodMinScore(r, method), filter)
	})
	if err != nil {
		return nil, nil, false, err
	}
	if slices.Contains(r.Methods, MethodBFS) && q.BFSOriginNodeUUIDs == nil {
		expanded, err := s.NodeCandidates(ctx, MethodBFS, Query{BFSOriginNodeUUIDs: flattenedUUIDs(results)}, budget, 0, filter)
		if err != nil {
			return nil, nil, false, err
		}
		results = append(results, expanded)
	}
	observeCandidates(d.Observer, r, results)
	filterBM25Candidates(r, results)
	uuidOrder := firstSeenUUIDs(results)
	if len(uuidOrder) == 0 {
		return nil, nil, false, nil
	}
	nodes, err := lookupNodes(ctx, d, uuidOrder)
	if err != nil {
		return nil, nil, false, err
	}
	rankLists := rankListsFrom(results)

	var uuids []string
	var scores []float64
	var rerankTruncated bool
	switch r.Reranker {
	case RerankerRRF:
		fused, err := fuseCandidates(r, results, r.RerankerMinScore)
		if err != nil {
			return nil, nil, false, err
		}
		uuids, scores = uuidsAndScores(fused)
	case RerankerMMR:
		if d.Embeddings == nil {
			return nil, nil, false, missingSeam("an embedding reader for the stored name vectors", r.Name)
		}
		vectors, err := d.Embeddings.NodeEmbeddingsByUUIDs(ctx, uuidOrder)
		if err != nil {
			return nil, nil, false, err
		}
		uuids, scores, err = mmrOrder(q.Embedding, d.EmbeddingDimension, uuidOrder, vectors, mmrLambda(r), r.RerankerMinScore)
		if err != nil {
			return nil, nil, false, err
		}
	case RerankerCrossEncoder:
		// Seed with the selected fusion at a zero minimum, use each node
		// name and summary as its document, then deduplicate and admit the
		// bounded prefix to the reranker.
		if d.Reranker == nil {
			return nil, nil, false, missingSeam("a cross-encoder reranker", r.Name)
		}
		seeded, err := fuseCandidates(r, results, 0)
		if err != nil {
			return nil, nil, false, err
		}
		ordered := make([]models.EntityNode, 0, len(seeded))
		for _, scored := range seeded {
			if node, ok := nodes[scored.ID]; ok {
				ordered = append(ordered, node)
			}
		}
		documents, documentToUUID := dedupByPortion(ordered, func(n models.EntityNode) string { return n.UUID }, nodeDocument)
		admitted, dropped := admitRerankDocuments(q.Text, documents, maxRerankRunes)
		documentKeys, documentScores, err := crossEncoderRank(ctx, d, q.Text, admitted, r.RerankerMinScore)
		if err != nil {
			return nil, nil, false, err
		}
		for _, document := range documentKeys {
			uuids = append(uuids, documentToUUID[document])
		}
		scores = documentScores
		rerankTruncated = dropped || len(documentKeys) < len(admitted)
	case RerankerEpisodeMentions:
		// RRF seeds the order, then episode mention counts re-sort it:
		// descending, stable over the fused order, zero mentions flowing
		// last. The returned score list carries the mention counts, not
		// the fused scores (search_utils.py:1866-1909).
		if d.Mentions == nil {
			return nil, nil, false, missingSeam("a mention counter", r.Name)
		}
		seeded := fusedScored(rankLists, 0)
		var seededUUIDs []string
		for _, scored := range seeded {
			seededUUIDs = append(seededUUIDs, scored.ID)
		}
		counts, err := d.Mentions.MentionCounts(ctx, seededUUIDs)
		if err != nil {
			return nil, nil, false, err
		}
		type mentionScored struct {
			uuid  string
			count int
		}
		ordered := make([]mentionScored, 0, len(seeded))
		for _, scored := range seeded {
			if _, ok := nodes[scored.ID]; !ok {
				continue
			}
			ordered = append(ordered, mentionScored{uuid: scored.ID, count: counts[scored.ID]})
		}
		slices.SortStableFunc(ordered, func(a, b mentionScored) int { return cmp.Compare(b.count, a.count) })
		for _, entry := range ordered {
			if float64(entry.count) >= r.RerankerMinScore {
				uuids = append(uuids, entry.uuid)
				scores = append(scores, float64(entry.count))
			}
		}
	case RerankerNodeDistance:
		if d.Distances == nil {
			return nil, nil, false, missingSeam("a node-distance ranker", r.Name)
		}
		seeded := fusedScored(rankLists, r.RerankerMinScore)
		seededUUIDs, _ := uuidsAndScores(seeded)
		ranked, err := d.Distances.RankByDistance(ctx, seededUUIDs, *centerNodeUUID, r.RerankerMinScore)
		if err != nil {
			return nil, nil, false, err
		}
		uuids, scores = uuidsAndScores(ranked)
	}
	// A candidate whose hydration misses drops out together with its own
	// score, so survivor nodes keep positionally aligned scores.
	out := make([]models.EntityNode, 0, len(uuids))
	survivingScores := make([]float64, 0, len(uuids))
	for i, uuid := range uuids {
		if node, ok := nodes[uuid]; ok {
			out = append(out, node)
			survivingScores = append(survivingScores, scores[i])
		}
	}
	if len(out) > r.Limit {
		out = out[:r.Limit]
	}
	return out, survivingScores[:min(len(survivingScores), r.Limit)], rerankTruncated, nil
}

// runEpisodes executes one episode-scope recipe (search.py:676-775):
// fulltext alone, then RRF, or the cross-encoder stage whose seed
// truncates to the FINAL limit - not the doubled method budget, the one
// asymmetry against the edge cross-encoder shape - before reranking the
// raw episode content.
func runEpisodes(ctx context.Context, d Deps, s EpisodeSearcher, r Recipe, q Query) ([]models.EpisodicNode, []float64, error) {
	results, err := fanout.RunBounded(ctx, d.coroutines(), 1, func(ctx context.Context, _ int) ([]Candidate, error) {
		return s.EpisodeCandidates(ctx, q, 2*r.Limit)
	})
	if err != nil {
		return nil, nil, err
	}
	uuidOrder := firstSeenUUIDs(results)
	if len(uuidOrder) == 0 {
		return nil, nil, nil
	}
	episodes, err := lookupEpisodes(ctx, d, uuidOrder)
	if err != nil {
		return nil, nil, err
	}
	rankLists := rankListsFrom(results)

	var uuids []string
	var scores []float64
	switch r.Reranker {
	case RerankerRRF:
		uuids, scores = uuidsAndScores(fusedScored(rankLists, r.RerankerMinScore))
	case RerankerCrossEncoder:
		if d.Reranker == nil {
			return nil, nil, missingSeam("a cross-encoder reranker", r.Name)
		}
		seeded := fusedScored(rankLists, r.RerankerMinScore)
		var top []models.EpisodicNode
		for _, scored := range seeded {
			if len(top) == r.Limit {
				break
			}
			if episode, ok := episodes[scored.ID]; ok {
				top = append(top, episode)
			}
		}
		contents, contentToUUID := dedupByPortion(top, func(e models.EpisodicNode) string { return e.UUID }, func(e models.EpisodicNode) string { return e.Content })
		contentKeys, contentScores, err := crossEncoderRank(ctx, d, q.Text, contents, r.RerankerMinScore)
		if err != nil {
			return nil, nil, err
		}
		for _, content := range contentKeys {
			uuids = append(uuids, contentToUUID[content])
		}
		scores = contentScores
	}
	// A candidate whose hydration misses drops out together with its own
	// score, so survivor episodes keep positionally aligned scores.
	out := make([]models.EpisodicNode, 0, len(uuids))
	survivingScores := make([]float64, 0, len(uuids))
	for i, uuid := range uuids {
		if episode, ok := episodes[uuid]; ok {
			out = append(out, episode)
			survivingScores = append(survivingScores, scores[i])
		}
	}
	if len(out) > r.Limit {
		out = out[:r.Limit]
	}
	return out, survivingScores[:min(len(survivingScores), r.Limit)], nil
}

// runCommunities executes one community-scope recipe (search.py:778-891).
// The method set is the scope's fixed pair - fulltext plus similarity -
// and the cross-encoder stage reranks ALL candidate names with no RRF
// seeding, the shared shape with the node scope.
func runCommunities(ctx context.Context, d Deps, s CommunitySearcher, r Recipe, q Query) ([]models.CommunityNode, []float64, error) {
	budget := 2 * r.Limit
	methods := []Method{MethodBM25, MethodCosineSimilarity}
	results, err := fanout.RunBounded(ctx, d.coroutines(), len(methods), func(ctx context.Context, i int) ([]Candidate, error) {
		return s.CommunityCandidates(ctx, methods[i], q, budget, methodMinScore(r, methods[i]))
	})
	if err != nil {
		return nil, nil, err
	}
	uuidOrder := firstSeenUUIDs(results)
	if len(uuidOrder) == 0 {
		return nil, nil, nil
	}
	communities, err := lookupCommunities(ctx, d, uuidOrder)
	if err != nil {
		return nil, nil, err
	}
	rankLists := rankListsFrom(results)

	var uuids []string
	var scores []float64
	switch r.Reranker {
	case RerankerRRF:
		uuids, scores = uuidsAndScores(fusedScored(rankLists, r.RerankerMinScore))
	case RerankerMMR:
		if d.Embeddings == nil {
			return nil, nil, missingSeam("an embedding reader for the stored name vectors", r.Name)
		}
		vectors, err := d.Embeddings.CommunityEmbeddingsByUUIDs(ctx, uuidOrder)
		if err != nil {
			return nil, nil, err
		}
		uuids, scores, err = mmrOrder(q.Embedding, d.EmbeddingDimension, uuidOrder, vectors, mmrLambda(r), r.RerankerMinScore)
		if err != nil {
			return nil, nil, err
		}
	case RerankerCrossEncoder:
		if d.Reranker == nil {
			return nil, nil, missingSeam("a cross-encoder reranker", r.Name)
		}
		ordered := make([]models.CommunityNode, 0, len(uuidOrder))
		for _, uuid := range uuidOrder {
			if community, ok := communities[uuid]; ok {
				ordered = append(ordered, community)
			}
		}
		names, nameToUUID := dedupByPortion(ordered, func(c models.CommunityNode) string { return c.UUID }, func(c models.CommunityNode) string { return c.Name })
		nameKeys, nameScores, err := crossEncoderRank(ctx, d, q.Text, names, r.RerankerMinScore)
		if err != nil {
			return nil, nil, err
		}
		for _, name := range nameKeys {
			uuids = append(uuids, nameToUUID[name])
		}
		scores = nameScores
	}
	// A candidate whose hydration misses drops out together with its own
	// score, so survivor communities keep positionally aligned scores.
	out := make([]models.CommunityNode, 0, len(uuids))
	survivingScores := make([]float64, 0, len(uuids))
	for i, uuid := range uuids {
		if community, ok := communities[uuid]; ok {
			out = append(out, community)
			survivingScores = append(survivingScores, scores[i])
		}
	}
	if len(out) > r.Limit {
		out = out[:r.Limit]
	}
	return out, survivingScores[:min(len(survivingScores), r.Limit)], nil
}

// flattenedUUIDs concatenates per-method candidate UUIDs with duplicates
// kept, the node expansion's origin list.
func flattenedUUIDs(results [][]Candidate) []string {
	var out []string
	for _, candidates := range results {
		for _, candidate := range candidates {
			out = append(out, candidate.UUID)
		}
	}
	return out
}

// observeCandidates delivers one measurement per scoring channel before
// the caller reduces ranks. r.Methods and results are positionally
// aligned: results holds one candidate window per entry of r.Methods, in
// submission order. A breadth-first expansion window appended after them
// has no method entry and is ignored. Breadth-first results carry order
// only, so BFS is not a scoring channel and is never reported. The
// measurement never mutates results.
func observeCandidates(observer ScoreObserver, r Recipe, results [][]Candidate) {
	if observer == nil {
		return
	}
	for i, method := range r.Methods {
		if !isScoringChannel(method) {
			continue
		}
		candidates := results[i]
		observation := ScoreObservation{
			Method:          method,
			Count:           len(candidates),
			CosineConverted: method == MethodCosineSimilarity,
			HasThreshold:    methodHasEffectiveFloor(r, method),
		}
		if len(candidates) > 0 {
			minScore, maxScore := candidates[0].Score, candidates[0].Score
			for _, candidate := range candidates[1:] {
				minScore = min(minScore, candidate.Score)
				maxScore = max(maxScore, candidate.Score)
			}
			if observation.CosineConverted {
				// The providers report similarity as (1 + cosine) / 2.
				minScore = 2*minScore - 1
				maxScore = 2*maxScore - 1
			}
			observation.Min = minScore
			observation.Max = maxScore
		}
		for _, candidate := range candidates {
			perCandidate := CandidateObservation{
				Method: method,
				UUID:   candidate.UUID,
				Score:  candidate.Score,
			}
			switch method {
			case MethodCosineSimilarity:
				// The observed window is already the provider-admitted set.
				perCandidate.CosineRaw = 2*candidate.Score - 1
				perCandidate.Admitted = true
			case MethodBM25:
				// Mirror the engine-side floor exactly: it admits only
				// candidates strictly above a positive threshold.
				perCandidate.Admitted = r.BM25MinScore <= 0 || candidate.Score > r.BM25MinScore
			}
			observation.Candidates = append(observation.Candidates, perCandidate)
		}
		observer(observation)
	}
}

// methodHasEffectiveFloor reports whether an effective admission floor
// applies to this channel. Cosine floors always apply: the floor is
// threaded into the provider query unconditionally and admission is
// strictly-greater, so even an explicit zero filters the boundary score
// (the builtin default 0.6 applies when the config omits one). The BM25
// floor is an engine-side filter that zero disables outright.
func methodHasEffectiveFloor(r Recipe, method Method) bool {
	switch method {
	case MethodCosineSimilarity:
		return r.MinScore >= 0 // every config-reachable floor filters; a negative one admits everything and is unreachable under both config contracts
	case MethodBM25:
		return r.BM25MinScore > 0
	default:
		return false
	}
}

// isScoringChannel reports whether a retrieval method produces scored
// candidates: similarity and fulltext do, breadth-first does not.
func isScoringChannel(method Method) bool {
	return method == MethodBM25 || method == MethodCosineSimilarity
}

// lookupEdges hydrates edge UUIDs into a lookup map.
func lookupEdges(ctx context.Context, d Deps, uuids []string) (map[string]models.EntityEdge, error) {
	if d.Reader == nil {
		return nil, missingSeam("an entity reader for edge hydration", "edge scope")
	}
	edges, err := d.Reader.EdgesByUUIDs(ctx, uuids)
	if err != nil {
		return nil, err
	}
	byUUID := make(map[string]models.EntityEdge, len(edges))
	for _, edge := range edges {
		byUUID[edge.UUID] = edge
	}
	return byUUID, nil
}

// lookupNodes hydrates node UUIDs into a lookup map.
func lookupNodes(ctx context.Context, d Deps, uuids []string) (map[string]models.EntityNode, error) {
	if d.Reader == nil {
		return nil, missingSeam("an entity reader for node hydration", "node scope")
	}
	nodes, err := d.Reader.NodesByUUIDs(ctx, uuids)
	if err != nil {
		return nil, err
	}
	byUUID := make(map[string]models.EntityNode, len(nodes))
	for _, node := range nodes {
		byUUID[node.UUID] = node
	}
	return byUUID, nil
}

// lookupEpisodes hydrates episode UUIDs into a lookup map.
func lookupEpisodes(ctx context.Context, d Deps, uuids []string) (map[string]models.EpisodicNode, error) {
	if d.Reader == nil {
		return nil, missingSeam("an entity reader for episode hydration", "episode scope")
	}
	episodes, err := d.Reader.EpisodesByUUIDs(ctx, uuids)
	if err != nil {
		return nil, err
	}
	byUUID := make(map[string]models.EpisodicNode, len(episodes))
	for _, episode := range episodes {
		byUUID[episode.UUID] = episode
	}
	return byUUID, nil
}

// lookupCommunities hydrates community UUIDs into a lookup map.
func lookupCommunities(ctx context.Context, d Deps, uuids []string) (map[string]models.CommunityNode, error) {
	if d.Reader == nil {
		return nil, missingSeam("an entity reader for community hydration", "community scope")
	}
	communities, err := d.Reader.CommunitiesByUUIDs(ctx, uuids)
	if err != nil {
		return nil, err
	}
	byUUID := make(map[string]models.CommunityNode, len(communities))
	for _, community := range communities {
		byUUID[community.UUID] = community
	}
	return byUUID, nil
}
