package memory

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// ScoreRecorder receives one pre-fusion channel measurement for one tool
// and trusted group. The shaper binds tool and group before handing the
// recorder to a search call, so the search layer never needs either. A
// nil recorder disables measurement.
type ScoreRecorder func(tool, group string, observation search.ScoreObservation)

// SearchShaper shapes the three graph read tools' results. It rides the
// engine port (no second search seam), clones the engine's default hybrid
// RRF recipes per call (the only recipe family the port can reach), swaps
// the clone's reranker to the cross-encoder when the derived enablement
// carrier is set, captures exactly one UTC clock reading per request,
// filters ranked facts with the half-open valid-time predicate, hydrates
// endpoint names inside the one trusted group only, and encodes every
// complete envelope under the configured encoded-byte budget. Its three
// public methods match the tool layer's read seams one for one, so a
// single shaper value binds as all three.
type SearchShaper struct {
	port   EnginePort
	cfg    config.GraphMemorySearchConfig
	now    func() time.Time // injectable so boundary tests stay deterministic
	scores ScoreRecorder    // optional: nil disables retrieval-score measurement
}

// NewSearchShaper builds a shaper over the engine port. now may be nil
// and defaults to time.Now; scores may be nil and disables measurement.
func NewSearchShaper(port EnginePort, cfg config.GraphMemorySearchConfig, now func() time.Time, scores ScoreRecorder) *SearchShaper {
	if now == nil {
		now = time.Now
	}
	return &SearchShaper{port: port, cfg: cfg, now: now, scores: scores}
}

// Tool labels carried by the retrieval-score record.
const (
	scoreToolNodes = "nodes"
	scoreToolFacts = "facts"
)

// Score-scale labels: cosine values are converted back from the provider's
// normalized scale, lexical values stay as the provider returned them.
const (
	scoreScaleRawCosine = "raw_cosine_from_normalized"
	scoreScaleProvider  = "provider_raw"
)

const scoreObservationMessage = "graph memory retrieval scores observed"

// NewScoreLogObserver builds the retrieval-score recorder the shaper hands
// to each search call. provider is the graph backend name captured at the
// composition root.
//
// The record is bounded by construction: numeric and enumerated fields
// only, never query text, entity names, fact text, episode content, or
// embeddings. It is also censored by the provider, which admits similarity
// candidates only when the normalized score is strictly above the recipe
// floor; the builtin floor of 0.6 equals raw cosine 0.2, so no value at or
// below raw cosine 0.2 reaches this seam. Counts and extrema diagnose
// admission volume and range; they cannot alone establish a relevance
// threshold, including any lexical floor, which requires a separate
// relevance evaluation.
func NewScoreLogObserver(provider string) ScoreRecorder {
	return func(tool, group string, observation search.ScoreObservation) {
		log := logging.GetLogger().
			WithString("tool", tool).
			WithString("provider", provider).
			WithString("group", group).
			WithString("method", observation.Method.String()).
			WithInt("candidate_count", observation.Count).
			WithBool("threshold", observation.HasThreshold).
			WithString("score_scale", scoreScaleLabel(observation.CosineConverted))
		if observation.Count > 0 {
			log = log.WithFloat64("score_min", observation.Min).WithFloat64("score_max", observation.Max)
		}
		log.Info(scoreObservationMessage)
	}
}

// scoreScaleLabel names the unit of an observation's extrema.
func scoreScaleLabel(cosineConverted bool) string {
	if cosineConverted {
		return scoreScaleRawCosine
	}
	return scoreScaleProvider
}

// observerFor binds the injected recorder to one tool and trusted group. A
// nil recorder disables measurement, so the search call carries no observer
// and no record is written.
func (s *SearchShaper) observerFor(tool, group string) search.ScoreObserver {
	if s.scores == nil {
		return nil
	}
	return func(observation search.ScoreObservation) {
		s.scores(tool, group, observation)
	}
}

// applyReranker swaps a cloned recipe's reranker to the cross-encoder
// when the derived enablement carrier is set, mapping the configured
// sigmoid-probability floor (omitted means zero, no floor). The floor
// comparator is INCLUSIVE (score >= floor), unlike the strict cosine and
// BM25 admission floors. Methods, limits, and those admission floors are
// untouched; with the carrier unset the recipe is unchanged.
func (s *SearchShaper) applyReranker(recipe *search.Recipe) {
	if !s.cfg.RerankerEnabled {
		return
	}
	recipe.Reranker = search.RerankerCrossEncoder
	if s.cfg.RerankerMinScore != nil {
		recipe.RerankerMinScore = *s.cfg.RerankerMinScore
	}
}

// factCurrentAsOf reports whether a fact is current at asOf under the
// half-open valid-time rule: it must have begun (valid_at unset or at or
// before asOf) and not yet ended (invalid_at unset or strictly after
// asOf). expired_at is wall-clock processing bookkeeping, never a
// validity bound, so it never alters the outcome.
func factCurrentAsOf(fact models.EntityEdge, asOf time.Time) bool {
	if fact.ValidAt != nil && fact.ValidAt.After(asOf) {
		return false
	}
	if fact.InvalidAt != nil && !asOf.Before(*fact.InvalidAt) {
		return false
	}
	return true
}

// SearchNodes shapes the search_nodes result: a clone of the default node
// hybrid RRF recipe capped at the configured node cap, run against the
// trusted group's graph only. The engine returns hydrated, rank-ordered
// nodes, so no second lookup runs here; truncation can only come from the
// byte budget.
func (s *SearchShaper) SearchNodes(ctx context.Context, group, query string) (string, error) {
	recipe := search.NodeHybridRRF.Clone()
	recipe.Limit = s.cfg.NodeCap
	if s.cfg.NodeMinCosineScore != nil {
		recipe.MinScore = *s.cfg.NodeMinCosineScore
	}
	recipe.BM25MinScore = s.cfg.NodeMinBM25Score
	recipe.Fusion = s.cfg.Fusion.Options()
	s.applyReranker(recipe)
	res, err := s.port.Search(ctx, search.SearchInput{
		Query:    query,
		GroupIDs: []string{group},
		Recipe:   recipe,
		Observer: s.observerFor(scoreToolNodes, group),
	})
	if err != nil {
		return "", fmt.Errorf(
			"graph node search failed: %s. The memory graph backend could not serve the query; retry in a moment or rephrase the query",
			err.Error())
	}
	env := envelope.NodeEnvelope{Results: make([]envelope.NodeResult, 0, len(res.Nodes))}
	for _, node := range res.Nodes {
		env.Results = append(env.Results, envelope.NodeResult{
			UUID:    node.UUID,
			Name:    node.Name,
			Type:    envelope.NodeType(node.Labels),
			Summary: node.Summary,
		})
	}
	encoded, err := envelope.EncodeUnderBudget(&env, s.cfg.ResultBudgetBytes)
	if err != nil {
		return "", err
	}
	return string(encoded), nil
}

// factAdmission is the resolved validity admission rule of one
// fact-search call. implicit=true keeps today's post-ranking
// factCurrentAsOf cut; implicit=false admits via edgeFilter pre-fusion
// with no post-ranking cut. edgeFilter is nil when no field is filtered
// (never empty-but-present: the engine's set-detection treats a non-nil
// empty group list as a set filter).
type factAdmission struct {
	implicit   bool
	edgeFilter *search.EdgeSearchFilter
}

// nullArm is the parameterless abstain alternative: a null stored date
// passes it, while every comparison against a null fails.
func nullArm() search.DateFilter { return search.DateFilter{Op: search.DateIsNull} }

// boundFilter builds one comparison against a bound instant.
func boundFilter(op search.DateOp, bound time.Time) search.DateFilter {
	return search.DateFilter{Date: new(bound), Op: op}
}

// validAtGroups builds the valid_at OR-list from the supplied bounds:
// the null-abstain alternative beside ONE conjunction over the bounds,
// so a non-null value must satisfy every bound while a null value
// abstains (unknown attribution is admitted recall-first). nil when
// neither bound is supplied.
func validAtGroups(after, before *time.Time) [][]search.DateFilter {
	if after == nil && before == nil {
		return nil
	}
	group := make([]search.DateFilter, 0, 2)
	if after != nil {
		group = append(group, boundFilter(search.DateGte, *after))
	}
	if before != nil {
		group = append(group, boundFilter(search.DateLte, *before))
	}
	return [][]search.DateFilter{{nullArm()}, group}
}

// invalidAtGroups builds the invalid_at OR-list per the split rule: a
// never-ended fact (invalid_at null, read as positive infinity) passes
// a lower bound, so the lower-bound-only shape carries the null arm; an
// upper bound must fail for never-ended, so every shape containing an
// upper bound carries none. nil when neither bound is supplied.
func invalidAtGroups(after, before *time.Time) [][]search.DateFilter {
	switch {
	case after == nil && before == nil:
		return nil
	case before == nil:
		return [][]search.DateFilter{{nullArm()}, {boundFilter(search.DateGte, *after)}}
	case after == nil:
		return [][]search.DateFilter{{boundFilter(search.DateLte, *before)}}
	default:
		return [][]search.DateFilter{{boundFilter(search.DateGte, *after), boundFilter(search.DateLte, *before)}}
	}
}

// createdAtGroups builds the created_at OR-list: created_at is always
// populated, so no null arm exists. nil when neither bound is supplied.
func createdAtGroups(after, before *time.Time) [][]search.DateFilter {
	if after == nil && before == nil {
		return nil
	}
	group := make([]search.DateFilter, 0, 2)
	if after != nil {
		group = append(group, boundFilter(search.DateGte, *after))
	}
	if before != nil {
		group = append(group, boundFilter(search.DateLte, *before))
	}
	return [][]search.DateFilter{group}
}

// asOfGroups builds the point-in-time half-open window at t: valid_at
// null or at-or-before t, and invalid_at null or strictly after t — a
// fact ending exactly at t is excluded, one beginning exactly at t is
// included.
func asOfGroups(t time.Time) (validAt, invalidAt [][]search.DateFilter) {
	validAt = [][]search.DateFilter{{nullArm()}, {boundFilter(search.DateLte, t)}}
	invalidAt = [][]search.DateFilter{{nullArm()}, {boundFilter(search.DateGt, t)}}
	return validAt, invalidAt
}

// factEdgeFilter assembles the resolved groups into one filter; nil when
// every field is unfiltered, because an unfiltered field must stay nil,
// never empty-but-present. expired_at is never filtered.
func factEdgeFilter(validAt, invalidAt, createdAt [][]search.DateFilter) *search.EdgeSearchFilter {
	if validAt == nil && invalidAt == nil && createdAt == nil {
		return nil
	}
	return &search.EdgeSearchFilter{ValidAt: validAt, InvalidAt: invalidAt, CreatedAt: createdAt}
}

// checkBoundsPair rejects a supplied pair whose lower bound exceeds its
// upper; equal bounds are legal (a single-instant range). Instants
// arrive already microsecond-truncated, so the comparison sees the same
// values every downstream consumer sees.
func checkBoundsPair(lowerKey, upperKey string, lower, upper *time.Time) error {
	if lower == nil || upper == nil || !lower.After(*upper) {
		return nil
	}
	return fmt.Errorf(
		"%s %s is later than %s %s: a lower bound must not exceed its upper bound. Swap the bounds or omit one and retry",
		lowerKey, lower.Format(time.RFC3339Nano), upperKey, upper.Format(time.RFC3339Nano))
}

// suppliedValidityBounds names the validity-bound keys the group
// supplied, in canonical order.
func suppliedValidityBounds(group *FactSearchTemporal) []string {
	var names []string
	if group.ValidAtAfter != nil {
		names = append(names, "valid_at_after")
	}
	if group.ValidAtBefore != nil {
		names = append(names, "valid_at_before")
	}
	if group.InvalidAtAfter != nil {
		names = append(names, "invalid_at_after")
	}
	if group.InvalidAtBefore != nil {
		names = append(names, "invalid_at_before")
	}
	return names
}

// ignoredValidityNames names the validity parameters supplied alongside
// include_invalidated=true, which that rule ignores for the call.
func ignoredValidityNames(group *FactSearchTemporal) []string {
	names := suppliedValidityBounds(group)
	if group.AsOf != nil {
		names = append(names, "as_of")
	}
	return names
}

// resolveFactAdmission resolves the validity admission rule of one
// fact-search call from the boundary-validated group: a self-contained
// rejection, the implicit rule (today's post-ranking current-fact cut,
// with created_at groups composing pre-fusion), or an explicit rule
// whose groups ride the engine input. A nil group and an all-zero group
// are the same not-supplied state; presence is per-field, never on the
// pointer. Branch order is the contract: the always-operative
// created_at pair check first, then the include_invalidated short
// circuit (ignored parameters warn-logged, never semantically
// validated), then the as_of-plus-bounds rejection, then the operative
// validity pair checks, then the explicit arms, else the implicit rule.
func resolveFactAdmission(temporal *FactSearchTemporal) (factAdmission, error) {
	var group FactSearchTemporal
	if temporal != nil {
		group = *temporal
	}

	if err := checkBoundsPair("created_at_after", "created_at_before", group.CreatedAtAfter, group.CreatedAtBefore); err != nil {
		return factAdmission{}, err
	}
	created := createdAtGroups(group.CreatedAtAfter, group.CreatedAtBefore)

	if group.IncludeInvalidated {
		if ignored := ignoredValidityNames(&group); len(ignored) > 0 {
			logging.GetLogger().
				WithString("component", "graphmemory-shaper").
				WithString("tool", "facts").
				WithAny("ignored_parameters", ignored).
				Warn("include_invalidated=true ignores validity parameters")
		}
		return factAdmission{implicit: false, edgeFilter: factEdgeFilter(nil, nil, created)}, nil
	}

	validityBounds := suppliedValidityBounds(&group)
	if group.AsOf != nil && len(validityBounds) > 0 {
		return factAdmission{}, fmt.Errorf(
			"as_of cannot be combined with explicit validity bounds (%s supplied): supply either as_of alone (point-in-time) or explicit validity bounds alone, or set include_invalidated=true to lift validity admission",
			strings.Join(validityBounds, ", "))
	}
	if err := checkBoundsPair("valid_at_after", "valid_at_before", group.ValidAtAfter, group.ValidAtBefore); err != nil {
		return factAdmission{}, err
	}
	if err := checkBoundsPair("invalid_at_after", "invalid_at_before", group.InvalidAtAfter, group.InvalidAtBefore); err != nil {
		return factAdmission{}, err
	}

	if group.AsOf != nil {
		validAt, invalidAt := asOfGroups(*group.AsOf)
		return factAdmission{edgeFilter: factEdgeFilter(validAt, invalidAt, created)}, nil
	}
	if len(validityBounds) > 0 {
		return factAdmission{edgeFilter: factEdgeFilter(
			validAtGroups(group.ValidAtAfter, group.ValidAtBefore),
			invalidAtGroups(group.InvalidAtAfter, group.InvalidAtBefore),
			created)}, nil
	}
	return factAdmission{implicit: true, edgeFilter: factEdgeFilter(nil, nil, created)}, nil
}

// SearchMemoryFacts shapes the search_memory_facts result: a clone of the
// default edge hybrid RRF recipe whose limit is the facts cap times the
// over-fetch factor, one captured UTC as-of reading, post-ranking
// valid-time filtering that preserves engine rank order, endpoint
// hydration through one group-scoped node lookup, and honest sample
// metadata. The factor-window sample is bounded: it is never an
// exhaustive current-fact retrieval and never a top-K guarantee, and
// scan_limited says so whenever the ranked window was full - or, under
// the cross-encoder, whenever the engine reports the rerank window was
// truncated by its budget, cap, or floor.
//
// temporal is resolved into the validity admission rule before the
// search runs; explicit-rule groups ride the engine input's EdgeFilter
// so candidates admit pre-fusion, and the post-ranking current-fact cut
// below runs only on the implicit rule (default and created_at-only
// paths) — explicit rules never take a second cut.
func (s *SearchShaper) SearchMemoryFacts(ctx context.Context, group, query string, temporal *FactSearchTemporal) (string, error) {
	admission, err := resolveFactAdmission(temporal)
	if err != nil {
		return "", err
	}
	candidateLimit := s.cfg.FactsCap * s.cfg.OverfetchFactor
	recipe := search.EdgeHybridRRF.Clone()
	recipe.Limit = candidateLimit
	if s.cfg.FactsMinCosineScore != nil {
		recipe.MinScore = *s.cfg.FactsMinCosineScore
	}
	recipe.BM25MinScore = s.cfg.FactsMinBM25Score
	recipe.Fusion = s.cfg.Fusion.Options()
	s.applyReranker(recipe)
	res, err := s.port.Search(ctx, search.SearchInput{
		Query:      query,
		GroupIDs:   []string{group},
		Recipe:     recipe,
		EdgeFilter: admission.edgeFilter,
		Observer:   s.observerFor(scoreToolFacts, group),
	})
	if err != nil {
		return "", fmt.Errorf(
			"graph fact search failed: %s. The memory graph backend could not serve the query; retry in a moment or rephrase the query",
			err.Error())
	}
	// scan_limited is decided on the full ranked window, before
	// filtering: a full window with zero survivors is still an honest
	// "sample filled, nothing current" answer. Under the cross-encoder
	// the dynamic rerank window makes the count comparison meaningless,
	// so the engine-set truncation flag decides instead; the disabled
	// path keeps the legacy count comparison unchanged.
	scanLimited := len(res.Edges) == candidateLimit
	if s.cfg.RerankerEnabled {
		scanLimited = res.RerankTruncated
	}
	asOf := s.now().UTC()
	env := envelope.FactEnvelope{
		Results:        make([]envelope.FactResult, 0, min(s.cfg.FactsCap, len(res.Edges))),
		CandidateLimit: candidateLimit,
		ScanLimited:    scanLimited,
	}
	for _, edge := range res.Edges {
		if admission.implicit && !factCurrentAsOf(edge, asOf) {
			continue
		}
		if len(env.Results) == s.cfg.FactsCap {
			env.Truncated = true
			break
		}
		env.Results = append(env.Results, envelope.FactResult{
			UUID:       edge.UUID,
			Text:       edge.Fact,
			Episodes:   slices.Clone(edge.Episodes),
			ValidAt:    formatOptionalTime(edge.ValidAt),
			InvalidAt:  formatOptionalTime(edge.InvalidAt),
			SourceUUID: edge.SourceNodeUUID,
			TargetUUID: edge.TargetNodeUUID,
		})
	}
	if err := hydrateEndpoints(ctx, s.port, &env, group); err != nil {
		return "", err
	}
	encoded, err := envelope.EncodeUnderBudget(&env, s.cfg.ResultBudgetBytes)
	if err != nil {
		return "", err
	}
	return string(encoded), nil
}

// hydrateEndpoints resolves the envelope's endpoint names through ONE
// group-scoped node lookup inside the trusted group. A lookup miss
// surfaces as the missing-name indicator, never as an unscoped retry; a
// dispatch error fails the whole call, because hiding a real backend
// failure behind fake missing-name indicators would lie about the graph's
// state.
func hydrateEndpoints(ctx context.Context, port EnginePort, env *envelope.FactEnvelope, group string) error {
	uuids := make([]string, 0, len(env.Results)*2)
	seen := make(map[string]struct{}, len(env.Results)*2)
	for i := range env.Results {
		for _, uuid := range []string{env.Results[i].SourceUUID, env.Results[i].TargetUUID} {
			if _, dup := seen[uuid]; dup {
				continue
			}
			seen[uuid] = struct{}{}
			uuids = append(uuids, uuid)
		}
	}
	if len(uuids) == 0 {
		return nil
	}
	nodes, err := port.GetNodesByUUIDs(ctx, group, uuids)
	if err != nil {
		return fmt.Errorf(
			"graph fact endpoint hydration failed: %s. The memory graph backend could not serve the node lookup; retry in a moment",
			err.Error())
	}
	names := make(map[string]string, len(nodes))
	for _, node := range nodes {
		names[node.UUID] = node.Name
	}
	for i := range env.Results {
		env.Results[i].Source = endpointFor(names, env.Results[i].SourceUUID)
		env.Results[i].Target = endpointFor(names, env.Results[i].TargetUUID)
	}
	return nil
}

// endpointFor renders one hydrated endpoint: a found node keeps its
// name; a UUID absent from a successful lookup keeps its UUID and carries
// the missing-name indicator instead.
func endpointFor(names map[string]string, uuid string) envelope.FactEndpoint {
	name, ok := names[uuid]
	if !ok {
		return envelope.FactEndpoint{UUID: uuid, NameMissing: true}
	}
	return envelope.FactEndpoint{UUID: uuid, Name: name}
}

// ListEpisodes shapes the get_episodes result. The raw requested limit
// crosses the tool seam unclamped so this layer can report truncation
// honestly: absent (or, defensively, below one) means the configured
// default; anything above the hard cap clamps with truncated set. The
// engine filter always carries an explicit EndTime and LastN (a nil
// EndTime is an engine validation error and a nil LastN silently means
// three), and the engine's chronological oldest-first order is reversed
// for newest-first presentation. The stored body crosses verbatim when the
// storage policy retained one and is omitted when blank.
//
// window bounds the listing by episode reference time: Before closes the
// engine window at its instant (replacing the shaper's now), After drops
// retrieved episodes referenced earlier than it, before the reversal.
// Both are inclusive; equal bounds are a legal single-instant window and
// After later than Before is rejected. Window filtering never sets
// truncated — that flag keeps its dual meaning of cap clamp or budget
// clip.
func (s *SearchShaper) ListEpisodes(ctx context.Context, group string, limit *int, window *EpisodeWindow) (string, error) {
	var bounds EpisodeWindow
	if window != nil {
		bounds = *window
	}
	if bounds.After != nil && bounds.Before != nil && bounds.After.After(*bounds.Before) {
		return "", fmt.Errorf(
			"after %s is later than before %s: the window's lower bound must not exceed its upper bound. Swap the bounds or omit one and retry",
			bounds.After.Format(time.RFC3339Nano), bounds.Before.Format(time.RFC3339Nano))
	}
	n := s.cfg.EpisodesDefaultLimit
	requested := n
	if limit != nil {
		requested = *limit
		if requested > 0 {
			n = min(requested, s.cfg.EpisodesMaxLimit)
		}
	}
	endTime := s.now().UTC()
	if bounds.Before != nil {
		endTime = *bounds.Before
	}
	episodes, err := s.port.RetrieveEpisodes(ctx, graphmemory.EpisodeFilter{
		LastN:    &n,
		EndTime:  &endTime,
		GroupIDs: []string{group},
	})
	if err != nil {
		return "", fmt.Errorf(
			"graph episode read failed: %s. The memory graph backend could not serve the episode window; retry in a moment",
			err.Error())
	}
	kept := episodes
	if bounds.After != nil {
		kept = make([]models.EpisodicNode, 0, len(episodes))
		for _, episode := range episodes {
			if !episode.ValidAt.Before(*bounds.After) {
				kept = append(kept, episode)
			}
		}
	}
	env := envelope.EpisodeEnvelope{
		Results:   make([]envelope.EpisodeResult, 0, len(kept)),
		Truncated: requested > n,
	}
	for i := len(kept) - 1; i >= 0; i-- {
		episode := kept[i]
		env.Results = append(env.Results, envelope.EpisodeResult{
			UUID:              episode.UUID,
			Name:              episode.Name,
			CreatedAt:         episode.CreatedAt.Format(time.RFC3339),
			SourceDescription: sourceDescription(episode.SourceDescription),
			Content:           episode.Content,
		})
	}
	encoded, err := envelope.EncodeUnderBudget(&env, s.cfg.ResultBudgetBytes)
	if err != nil {
		return "", err
	}
	return string(encoded), nil
}

// sourceDescription renders one stored provenance value for the caller:
// the bare description when the value is the recognized host envelope, an
// empty string (encoded as an omitted field) when that envelope carries no
// description, and the stored value verbatim otherwise. The two marker
// fields identify the host-envelope format, so a caller-authored value that
// carries the same markers is normalized by the same rule.
func sourceDescription(stored string) string {
	var env sourceDescriptionEnvelope
	if err := json.Unmarshal([]byte(stored), &env); err != nil {
		return stored
	}
	if env.Origin != sourceOriginCharacterAuthored || env.Via != sourceViaAddMemory {
		return stored
	}
	return env.Description
}

// formatOptionalTime renders an optional engine timestamp as RFC3339
// UTC; an unset bound encodes as the empty string, which the envelope's
// omitempty then omits entirely.
func formatOptionalTime(t *time.Time) string {
	if t == nil {
		return ""
	}
	return t.UTC().Format(time.RFC3339)
}
