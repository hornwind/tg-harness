package memory

import (
	"context"
	"fmt"
	"slices"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
	"github.com/hornwind/tg-harness/pkg/config"
)

// SearchShaper shapes the three graph read tools' results. It rides the
// engine port (no second search seam), clones the engine's default hybrid
// RRF recipes per call (the only recipe family the port can reach; the
// cross-encoder is never wired here), captures exactly one UTC clock
// reading per request, filters ranked facts with the half-open valid-time
// predicate, hydrates endpoint names inside the one trusted group only,
// and encodes every complete envelope under the configured encoded-byte
// budget. Its three public methods match the tool layer's read seams one
// for one, so a single shaper value binds as all three.
type SearchShaper struct {
	port EnginePort
	cfg  config.GraphMemorySearchConfig
	now  func() time.Time // injectable so boundary tests stay deterministic
}

// NewSearchShaper builds a shaper over the engine port. now may be nil
// and defaults to time.Now.
func NewSearchShaper(port EnginePort, cfg config.GraphMemorySearchConfig, now func() time.Time) *SearchShaper {
	if now == nil {
		now = time.Now
	}
	return &SearchShaper{port: port, cfg: cfg, now: now}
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
	res, err := s.port.Search(ctx, search.SearchInput{
		Query:    query,
		GroupIDs: []string{group},
		Recipe:   recipe,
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
			Type:    strings.Join(node.Labels, ","),
			Summary: node.Summary,
		})
	}
	encoded, err := envelope.EncodeUnderBudget(&env, s.cfg.ResultBudgetBytes)
	if err != nil {
		return "", err
	}
	return string(encoded), nil
}

// SearchMemoryFacts shapes the search_memory_facts result: a clone of the
// default edge hybrid RRF recipe whose limit is the facts cap times the
// over-fetch factor, one captured UTC as-of reading, post-ranking
// valid-time filtering that preserves engine rank order, endpoint
// hydration through one group-scoped node lookup, and honest sample
// metadata. The factor-window sample is bounded: it is never an
// exhaustive current-fact retrieval and never a top-K guarantee, and
// scan_limited says so whenever the ranked window was full.
func (s *SearchShaper) SearchMemoryFacts(ctx context.Context, group, query string) (string, error) {
	candidateLimit := s.cfg.FactsCap * s.cfg.OverfetchFactor
	recipe := search.EdgeHybridRRF.Clone()
	recipe.Limit = candidateLimit
	res, err := s.port.Search(ctx, search.SearchInput{
		Query:    query,
		GroupIDs: []string{group},
		Recipe:   recipe,
	})
	if err != nil {
		return "", fmt.Errorf(
			"graph fact search failed: %s. The memory graph backend could not serve the query; retry in a moment or rephrase the query",
			err.Error())
	}
	// scan_limited is decided on the full ranked window, before
	// filtering: a full window with zero survivors is still an honest
	// "sample filled, nothing current" answer.
	scanLimited := len(res.Edges) == candidateLimit
	asOf := s.now().UTC()
	env := envelope.FactEnvelope{
		Results:        make([]envelope.FactResult, 0, min(s.cfg.FactsCap, len(res.Edges))),
		CandidateLimit: candidateLimit,
		ScanLimited:    scanLimited,
	}
	for _, edge := range res.Edges {
		if !factCurrentAsOf(edge, asOf) {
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
// for newest-first presentation.
func (s *SearchShaper) ListEpisodes(ctx context.Context, group string, limit *int) (string, error) {
	n := s.cfg.EpisodesDefaultLimit
	requested := n
	if limit != nil {
		requested = *limit
		if requested > 0 {
			n = min(requested, s.cfg.EpisodesMaxLimit)
		}
	}
	endTime := s.now().UTC()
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
	env := envelope.EpisodeEnvelope{
		Results:   make([]envelope.EpisodeResult, 0, len(episodes)),
		Truncated: requested > n,
	}
	for i := len(episodes) - 1; i >= 0; i-- {
		episode := episodes[i]
		env.Results = append(env.Results, envelope.EpisodeResult{
			UUID:              episode.UUID,
			Name:              episode.Name,
			CreatedAt:         episode.CreatedAt.Format(time.RFC3339),
			SourceDescription: episode.SourceDescription,
		})
	}
	encoded, err := envelope.EncodeUnderBudget(&env, s.cfg.ResultBudgetBytes)
	if err != nil {
		return "", err
	}
	return string(encoded), nil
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
