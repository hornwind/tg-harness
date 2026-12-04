// Package envelope is the shared leaf codec for the graph tools' result
// envelopes: the envelope shapes, the budget-bounded encoder, and
// the empty-envelope floor that configuration validation derives its
// minimum budget from. It deliberately imports neither pkg/config nor
// internal/ai/memory so the runtime shaper and config validation encode
// through this one path and the empty-envelope size cannot drift between
// validation and runtime.
package envelope

import (
	"encoding/json"
	"fmt"
	"strings"
	"unicode/utf8"
)

// NodeEnvelope is the search_nodes output contract: bounded node
// descriptors plus the truncation flag.
type NodeEnvelope struct {
	Results   []NodeResult `json:"results"`
	Truncated bool         `json:"truncated"`
}

type NodeResult struct {
	UUID    string `json:"uuid"`
	Name    string `json:"name"`
	Type    string `json:"type"`
	Summary string `json:"summary"`
}

// entityTypeFallback is the type reported for a node that carries no
// custom labels. The store keeps the entity kind implicitly, so an empty
// label set still names a type instead of leaking a blank field to the
// caller.
const entityTypeFallback = "Entity"

// NodeType renders the output type for one node: the comma-joined custom
// labels when any exist, the entity fallback otherwise. Every node output
// site shares this descriptor so the field cannot diverge between tools.
func NodeType(labels []string) string {
	if len(labels) == 0 {
		return entityTypeFallback
	}
	return strings.Join(labels, ",")
}

// FactEnvelope is the search_memory_facts output contract. candidate_limit
// and scan_limited are mandatory metadata: they report the size and
// fullness of the ranked sample window and are never omitted, even when
// empty. Without the cross-encoder, scan_limited means the ranked window
// filled to candidate_limit; with the cross-encoder, it carries the
// engine's rerank-window truncation report (budget, cap, or floor dropped
// candidates), because the dynamic rerank window decouples the result
// count from the candidate window.
type FactEnvelope struct {
	ComparisonPairs []FactComparison `json:"comparison_pairs,omitempty"`
	EvaluatedAt     string           `json:"evaluated_at"`
	Basis           string           `json:"basis"`
	Results         []FactResult     `json:"results"`
	CandidateLimit  int              `json:"candidate_limit"`
	ScanLimited     bool             `json:"scan_limited"`
	Truncated       bool             `json:"truncated"`
}

// FactComparison identifies returned assertions to compare. Structural similarity
// alone establishes no contradiction or preference between their sources.
type FactComparison struct {
	FactUUIDs       [2]string `json:"fact_uuids"`
	TemporalOverlap string    `json:"temporal_overlap"`
}

type FactResult struct {
	UUID      string       `json:"uuid"`
	Name      string       `json:"name,omitempty"`
	Text      string       `json:"text"`
	Source    FactEndpoint `json:"source"`
	Target    FactEndpoint `json:"target"`
	Episodes  []string     `json:"episodes,omitempty"`
	ValidAt   string       `json:"valid_at,omitempty"`
	InvalidAt string       `json:"invalid_at,omitempty"`
	// Fact search always sets status; other tools reuse this row without evaluation.
	ValidityStatus string `json:"validity_status,omitempty"`

	// Pre-serialization working state, never encoded: the endpoint UUIDs
	// the caller's hydration pass resolves into Source and Target.
	SourceUUID string `json:"-"`
	TargetUUID string `json:"-"`
}

// FactEndpoint is one hydrated edge endpoint. name_missing appears only
// on a hydration miss, with the UUID retained.
type FactEndpoint struct {
	UUID        string `json:"uuid"`
	Name        string `json:"name,omitempty"`
	NameMissing bool   `json:"name_missing,omitempty"`
}

// EpisodeEnvelope is the get_episodes output contract. Results carry the
// stored episode body when the storage policy retained it; a blank body
// omits the content field, and the result budget still bounds the payload.
type EpisodeEnvelope struct {
	Results   []EpisodeResult `json:"results"`
	Truncated bool            `json:"truncated"`
}

type EpisodeResult struct {
	UUID              string `json:"uuid"`
	Name              string `json:"name"`
	CreatedAt         string `json:"created_at"`
	SourceDescription string `json:"source_description,omitempty"`
	Content           string `json:"content,omitempty"`
}

var (
	_ Clippable = (*NodeEnvelope)(nil)
	_ Clippable = (*FactEnvelope)(nil)
	_ Clippable = (*EpisodeEnvelope)(nil)
)

// Clippable is the budget serializer's contract: encode the current
// state, mark truncation after any clip, and remove the least significant
// remaining content one step at a time. The methods are unexported so
// only this package's envelope shapes can satisfy the contract, keeping
// the clippable set closed.
type Clippable interface {
	encode() ([]byte, error)
	markTruncated()
	trimStep() bool
}

// EncodeUnderBudget serializes e and, while the ENCODED bytes (JSON
// escaping included) exceed the budget, clips and re-encodes. Measuring
// the encoded form, never the raw fields, is what makes the budget honest
// for escaping-heavy content. The returned bytes are always valid JSON at
// or under the budget, with every clip reflected in the truncated flag;
// an envelope that cannot fit even when empty is a configuration error,
// not a clipping opportunity.
func EncodeUnderBudget(e Clippable, budget int) ([]byte, error) {
	encoded, err := e.encode()
	if err != nil {
		return nil, fmt.Errorf("graph memory result encoding failed: %s", err.Error())
	}
	for len(encoded) > budget {
		if !e.trimStep() {
			return nil, fmt.Errorf(
				"graph memory result encoding failed: the %d-byte result budget cannot hold even the minimal mandatory result envelope; raise graph_memory.search.result_budget_bytes above the minimal envelope length",
				budget)
		}
		e.markTruncated()
		if encoded, err = e.encode(); err != nil {
			return nil, fmt.Errorf("graph memory result encoding failed: %s", err.Error())
		}
	}
	return encoded, nil
}

func (e *NodeEnvelope) encode() ([]byte, error) { return json.Marshal(e) }
func (e *NodeEnvelope) markTruncated()          { e.Truncated = true }

// trimStep keeps the highest-ranked entries longest: drop trailing
// entries down to one, halve the last entry's summary, then its name,
// then drop the final entry.
func (e *NodeEnvelope) trimStep() bool {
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

func (e *FactEnvelope) encode() ([]byte, error) { return json.Marshal(e) }
func (e *FactEnvelope) markTruncated()          { e.Truncated = true }

// trimStep drops optional comparison hints first, then keeps the highest-ranked
// facts longest: drop trailing entries
// down to one, halve the last fact's text, drop its supporting-episode
// UUIDs one whole UUID at a time, then drop the final entry.
func (e *FactEnvelope) trimStep() bool {
	if len(e.ComparisonPairs) > 0 {
		e.ComparisonPairs = nil
		return true
	}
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

func (e *EpisodeEnvelope) encode() ([]byte, error) { return json.Marshal(e) }
func (e *EpisodeEnvelope) markTruncated()          { e.Truncated = true }

// trimStep keeps the newest episodes longest: drop trailing entries down
// to one, halve the last episode's source description, then its name,
// then its content, then drop the final entry.
func (e *EpisodeEnvelope) trimStep() bool {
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
		if trimmed := trimTextBound(last.Content, len(last.Content)/2); len(trimmed) < len(last.Content) {
			last.Content = trimmed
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

// emptyEncodedLen returns the encoded length of e. json.Marshal over these
// closed struct shapes cannot fail; a zero length can never win the
// maximum in MinBudgetBytes.
func emptyEncodedLen(e Clippable) int {
	encoded, err := e.encode()
	if err != nil {
		return 0
	}
	return len(encoded)
}

// MinBudgetBytes returns the encoded size of the largest mandatory minimal
// envelope across the graph tool kinds at the given fact candidate limit;
// the result budget must be at least this large or a successful minimal
// result cannot be emitted. The read envelopes contribute their empty
// forms (the empty FactEnvelope carries a non-nil empty Results slice,
// encoding as [] rather than null, and scan_limited false, the byte-wise
// larger spelling). The two mutation completion envelopes contribute their
// mandatory cores at the widest spellings: longest outcome, canonical
// 36-byte UUIDs, widest int64 counts. Both floor at the longest outcome
// spelling even where a tool cannot currently reach it, so the floor is
// immune to which outcomes each tool emits. Warnings floor as an empty
// array only: warning codes never enter the floor. The two fixed-shape
// tools are pinned against this floor by a cross-package test where their
// constant responses live.
func MinBudgetBytes(factCandidateLimit int) int {
	return max(
		emptyEncodedLen(&NodeEnvelope{Results: []NodeResult{}}),
		emptyEncodedLen(&FactEnvelope{
			Results: []FactResult{}, CandidateLimit: factCandidateLimit,
			EvaluatedAt: "9999-12-31T23:59:59.999999999Z", Basis: "server_time",
		}),
		emptyEncodedLen(&EpisodeEnvelope{Results: []EpisodeResult{}}),
		emptyEncodedLen(&EpisodeEntitiesEnvelope{
			RequestedEpisodes: floorWorstEpisodeRequests,
			Nodes:             []NodeResult{},
			Edges:             []FactResult{},
		}),
		emptyEncodedLen(&EpisodeDeletionEnvelope{
			Outcome:        floorWorstOutcome,
			UUID:           floorWorstUUID,
			Deleted:        1,
			Affected:       DeletionAffected{FactsDeleted: floorWorstCount, FactsUpdated: floorWorstCount, EntitiesDeleted: floorWorstCount},
			SummaryRefresh: floorWorstSummaryRefresh,
			Warnings:       []Warning{},
		}),
		emptyEncodedLen(&TripletEnvelope{
			Outcome:        floorWorstOutcome,
			SourceNodeUUID: floorWorstUUID,
			TargetNodeUUID: floorWorstUUID,
			EdgeUUID:       floorWorstUUID,
			Affected:       TripletAffected{NodesSaved: floorWorstCount, EdgesSaved: floorWorstCount},
			Nodes:          []NodeResult{},
			Edges:          []FactResult{},
			Warnings:       []Warning{},
		}),
	)
}
