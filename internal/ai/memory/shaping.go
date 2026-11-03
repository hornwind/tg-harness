package memory

import (
	"context"
	"encoding/json"
	"fmt"
	"slices"
	"strings"
	"time"
	"unicode/utf8"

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
	env := nodeEnvelope{Results: make([]nodeResult, 0, len(res.Nodes))}
	for _, node := range res.Nodes {
		env.Results = append(env.Results, nodeResult{
			UUID:    node.UUID,
			Name:    node.Name,
			Type:    strings.Join(node.Labels, ","),
			Summary: node.Summary,
		})
	}
	encoded, err := encodeUnderBudget(&env, s.cfg.ResultBudgetBytes)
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
	env := factEnvelope{
		Results:        make([]factResult, 0, min(s.cfg.FactsCap, len(res.Edges))),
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
		env.Results = append(env.Results, factResult{
			UUID:       edge.UUID,
			Text:       edge.Fact,
			Episodes:   slices.Clone(edge.Episodes),
			ValidAt:    formatOptionalTime(edge.ValidAt),
			InvalidAt:  formatOptionalTime(edge.InvalidAt),
			sourceUUID: edge.SourceNodeUUID,
			targetUUID: edge.TargetNodeUUID,
		})
	}
	if err := hydrateEndpoints(ctx, s.port, &env, group); err != nil {
		return "", err
	}
	encoded, err := encodeUnderBudget(&env, s.cfg.ResultBudgetBytes)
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
func hydrateEndpoints(ctx context.Context, port EnginePort, env *factEnvelope, group string) error {
	uuids := make([]string, 0, len(env.Results)*2)
	seen := make(map[string]struct{}, len(env.Results)*2)
	for i := range env.Results {
		for _, uuid := range []string{env.Results[i].sourceUUID, env.Results[i].targetUUID} {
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
		env.Results[i].Source = endpointFor(names, env.Results[i].sourceUUID)
		env.Results[i].Target = endpointFor(names, env.Results[i].targetUUID)
	}
	return nil
}

// endpointFor renders one hydrated endpoint: a found node keeps its
// name; a UUID absent from a successful lookup keeps its UUID and carries
// the missing-name indicator instead.
func endpointFor(names map[string]string, uuid string) factEndpoint {
	name, ok := names[uuid]
	if !ok {
		return factEndpoint{UUID: uuid, NameMissing: true}
	}
	return factEndpoint{UUID: uuid, Name: name}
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
	env := episodeEnvelope{
		Results:   make([]episodeResult, 0, len(episodes)),
		Truncated: requested > n,
	}
	for i := len(episodes) - 1; i >= 0; i-- {
		episode := episodes[i]
		env.Results = append(env.Results, episodeResult{
			UUID:              episode.UUID,
			Name:              episode.Name,
			CreatedAt:         episode.CreatedAt.Format(time.RFC3339),
			SourceDescription: episode.SourceDescription,
		})
	}
	encoded, err := encodeUnderBudget(&env, s.cfg.ResultBudgetBytes)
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

// nodeEnvelope is the search_nodes output contract: bounded node
// descriptors plus the truncation flag.
type nodeEnvelope struct {
	Results   []nodeResult `json:"results"`
	Truncated bool         `json:"truncated"`
}

type nodeResult struct {
	UUID    string `json:"uuid"`
	Name    string `json:"name"`
	Type    string `json:"type"`
	Summary string `json:"summary"`
}

// factEnvelope is the search_memory_facts output contract. Episodes carry
// supporting episode UUIDs only - correlation handles that promise no
// source-text inspection; candidate_limit and scan_limited report the
// size and fullness of the ranked sample window.
type factEnvelope struct {
	Results        []factResult `json:"results"`
	CandidateLimit int          `json:"candidate_limit"`
	ScanLimited    bool         `json:"scan_limited"`
	Truncated      bool         `json:"truncated"`
}

type factResult struct {
	UUID      string       `json:"uuid"`
	Text      string       `json:"text"`
	Source    factEndpoint `json:"source"`
	Target    factEndpoint `json:"target"`
	Episodes  []string     `json:"episodes,omitempty"`
	ValidAt   string       `json:"valid_at,omitempty"`
	InvalidAt string       `json:"invalid_at,omitempty"`

	// Pre-serialization working state, never encoded: the endpoint UUIDs
	// the hydration pass resolves into Source and Target.
	sourceUUID string
	targetUUID string
}

// factEndpoint is one hydrated edge endpoint. name_missing appears only
// on a hydration miss, with the UUID retained; the lookup is never
// retried outside the trusted group.
type factEndpoint struct {
	UUID        string `json:"uuid"`
	Name        string `json:"name,omitempty"`
	NameMissing bool   `json:"name_missing,omitempty"`
}

// episodeEnvelope is the get_episodes output contract. source_description
// is the stored serialized provenance structure emitted as a plain
// string; it records where content came from and does not establish the
// truth or speaker of any fact.
type episodeEnvelope struct {
	Results   []episodeResult `json:"results"`
	Truncated bool            `json:"truncated"`
}

type episodeResult struct {
	UUID              string `json:"uuid"`
	Name              string `json:"name"`
	CreatedAt         string `json:"created_at"`
	SourceDescription string `json:"source_description,omitempty"`
}

var (
	_ clippableEnvelope = (*nodeEnvelope)(nil)
	_ clippableEnvelope = (*factEnvelope)(nil)
	_ clippableEnvelope = (*episodeEnvelope)(nil)
)

// clippableEnvelope is the budget serializer's contract: encode the
// current state, mark truncation after any clip, and remove the least
// significant remaining content one step at a time. Trim steps only ever
// drop whole result entries, whole supporting-episode UUIDs, or trailing
// bytes of free-text fields at UTF-8 rune boundaries - UUIDs, metadata
// fields, and timestamps are never cut.
type clippableEnvelope interface {
	encode() ([]byte, error)
	markTruncated()
	trimStep() bool
}

// encodeUnderBudget serializes e and, while the ENCODED bytes (JSON
// escaping included) exceed the budget, clips and re-encodes. Measuring
// the encoded form, never the raw fields, is what makes the budget honest
// for escaping-heavy content. The returned bytes are always valid JSON at
// or under the budget, with every clip reflected in the truncated flag;
// an envelope that cannot fit even when empty is a configuration error,
// not a clipping opportunity.
func encodeUnderBudget(e clippableEnvelope, budget int) ([]byte, error) {
	encoded, err := e.encode()
	if err != nil {
		return nil, fmt.Errorf("graph memory result encoding failed: %s", err.Error())
	}
	for len(encoded) > budget {
		if !e.trimStep() {
			return nil, fmt.Errorf(
				"graph memory result encoding failed: the %d-byte result budget cannot hold even the minimal empty result envelope; raise graphmemory.search.result_budget_bytes above the minimal envelope length",
				budget)
		}
		e.markTruncated()
		if encoded, err = e.encode(); err != nil {
			return nil, fmt.Errorf("graph memory result encoding failed: %s", err.Error())
		}
	}
	return encoded, nil
}

func (e *nodeEnvelope) encode() ([]byte, error) { return json.Marshal(e) }
func (e *nodeEnvelope) markTruncated()          { e.Truncated = true }

// trimStep keeps the highest-ranked entries longest: drop trailing
// entries down to one, halve the last entry's summary, then its name,
// then drop the final entry.
func (e *nodeEnvelope) trimStep() bool {
	if len(e.Results) > 1 {
		e.Results = e.Results[:len(e.Results)-1]
		return true
	}
	if len(e.Results) == 1 {
		last := &e.Results[0]
		if trimmed := trimTextBound(last.Summary, len(last.Summary)/2); len(trimmed) < len(last.Summary) {
			last.Summary = trimmed
			return true
		}
		if trimmed := trimTextBound(last.Name, len(last.Name)/2); len(trimmed) < len(last.Name) {
			last.Name = trimmed
			return true
		}
		e.Results = e.Results[:0]
		return true
	}
	return false
}

func (e *factEnvelope) encode() ([]byte, error) { return json.Marshal(e) }
func (e *factEnvelope) markTruncated()          { e.Truncated = true }

// trimStep keeps the highest-ranked facts longest: drop trailing entries
// down to one, halve the last fact's text, drop its supporting-episode
// UUIDs one whole UUID at a time, then drop the final entry.
func (e *factEnvelope) trimStep() bool {
	if len(e.Results) > 1 {
		e.Results = e.Results[:len(e.Results)-1]
		return true
	}
	if len(e.Results) == 1 {
		last := &e.Results[0]
		if trimmed := trimTextBound(last.Text, len(last.Text)/2); len(trimmed) < len(last.Text) {
			last.Text = trimmed
			return true
		}
		if len(last.Episodes) > 0 {
			last.Episodes = last.Episodes[:len(last.Episodes)-1]
			return true
		}
		e.Results = e.Results[:0]
		return true
	}
	return false
}

func (e *episodeEnvelope) encode() ([]byte, error) { return json.Marshal(e) }
func (e *episodeEnvelope) markTruncated()          { e.Truncated = true }

// trimStep keeps the newest episodes longest: drop trailing entries down
// to one, halve the last episode's source description, then its name,
// then drop the final entry.
func (e *episodeEnvelope) trimStep() bool {
	if len(e.Results) > 1 {
		e.Results = e.Results[:len(e.Results)-1]
		return true
	}
	if len(e.Results) == 1 {
		last := &e.Results[0]
		if trimmed := trimTextBound(last.SourceDescription, len(last.SourceDescription)/2); len(trimmed) < len(last.SourceDescription) {
			last.SourceDescription = trimmed
			return true
		}
		if trimmed := trimTextBound(last.Name, len(last.Name)/2); len(trimmed) < len(last.Name) {
			last.Name = trimmed
			return true
		}
		e.Results = e.Results[:0]
		return true
	}
	return false
}

// cutAtRuneBoundary narrows n to the nearest UTF-8 rune start at or below
// it, so a byte cut can never split a multi-byte rune.
func cutAtRuneBoundary(b []byte, n int) []byte {
	if n >= len(b) {
		return b
	}
	for n > 0 && !utf8.RuneStart(b[n]) {
		n--
	}
	return b[:n]
}

// trimTextBound cuts s to at most target bytes on a rune boundary.
func trimTextBound(s string, target int) string {
	if target >= len(s) {
		return s
	}
	return string(cutAtRuneBoundary([]byte(s), target))
}
