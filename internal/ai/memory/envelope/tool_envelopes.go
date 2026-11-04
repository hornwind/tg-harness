package envelope

import "encoding/json"

// Floor worst-case spellings. The outcome and summary-refresh constants
// mirror the longest values of the engine's frozen outcome vocabulary;
// the vocabulary drift test fails if the engine lengthens them. The floor
// never reads warning codes: warnings contribute only their empty-array
// form, so future codes cannot invalidate a validated budget.
const (
	floorWorstUUID            = "123e4567-e89b-12d3-a456-426614174001" // canonical 36-byte UUID
	floorWorstOutcome         = "completed-with-warning"
	floorWorstSummaryRefresh  = "incomplete-or-unknown"
	floorWorstCount           = 9223372036854775807 // widest int64 decimal, 19 digits
	floorWorstEpisodeRequests = 50                  // the episode_uuids batch bound is fixed at 50
)

// Warning is one clippable optional warning record. The codec owns only
// the record shape; which codes exist and when entries are emitted is the
// mutation handler layer's concern.
type Warning struct {
	Code string `json:"code"`
}

// EpisodeEntitiesEnvelope is the get_episode_entities output contract.
// requested_episodes counts distinct canonical input UUIDs; nodes and
// edges are optional bounded records clipped whole under the byte budget.
type EpisodeEntitiesEnvelope struct {
	RequestedEpisodes int          `json:"requested_episodes"`
	Nodes             []NodeResult `json:"nodes"`
	Edges             []FactResult `json:"edges"`
	Truncated         bool         `json:"truncated"`
}

// EpisodeDeletionEnvelope is the delete_episode completion contract.
// Every field except warning entries is mandatory: a confirmed cleanup
// always returns this core, so trimming can only remove warnings.
type EpisodeDeletionEnvelope struct {
	Outcome        string           `json:"outcome"`
	UUID           string           `json:"uuid"`
	Deleted        int              `json:"deleted"`
	Affected       DeletionAffected `json:"affected"`
	SummaryRefresh string           `json:"summary_refresh"`
	Warnings       []Warning        `json:"warnings"`
	Truncated      bool             `json:"truncated"`
}

type DeletionAffected struct {
	FactsDeleted    int `json:"facts_deleted"`
	FactsUpdated    int `json:"facts_updated"`
	EntitiesDeleted int `json:"entities_deleted"`
}

// TripletEnvelope is the add_triplet completion contract. The principal
// UUIDs, outcome, affected counts, and truncation flag are mandatory even
// when every descriptor and warning entry is omitted; Edges[0] is the
// resolved fact, so trailing removal keeps it longest.
type TripletEnvelope struct {
	Outcome        string          `json:"outcome"`
	SourceNodeUUID string          `json:"source_node_uuid"`
	TargetNodeUUID string          `json:"target_node_uuid"`
	EdgeUUID       string          `json:"edge_uuid"`
	Affected       TripletAffected `json:"affected"`
	Nodes          []NodeResult    `json:"nodes"`
	Edges          []FactResult    `json:"edges"`
	Warnings       []Warning       `json:"warnings"`
	Truncated      bool            `json:"truncated"`
}

type TripletAffected struct {
	NodesSaved int `json:"nodes_saved"`
	EdgesSaved int `json:"edges_saved"`
}

var (
	_ Clippable = (*EpisodeEntitiesEnvelope)(nil)
	_ Clippable = (*EpisodeDeletionEnvelope)(nil)
	_ Clippable = (*TripletEnvelope)(nil)
)

func (e *EpisodeEntitiesEnvelope) encode() ([]byte, error) { return json.Marshal(e) }
func (e *EpisodeEntitiesEnvelope) markTruncated()          { e.Truncated = true }

// trimStep removes whole trailing records only, least significant first:
// edge descriptors before node descriptors. Dropping keeps the slice
// non-nil, so the array encodes as [] never null.
func (e *EpisodeEntitiesEnvelope) trimStep() bool {
	if len(e.Edges) > 0 {
		e.Edges = e.Edges[:len(e.Edges)-1]
		return true
	}
	if len(e.Nodes) > 0 {
		e.Nodes = e.Nodes[:len(e.Nodes)-1]
		return true
	}
	return false
}

func (e *EpisodeDeletionEnvelope) encode() ([]byte, error) { return json.Marshal(e) }
func (e *EpisodeDeletionEnvelope) markTruncated()          { e.Truncated = true }

// trimStep removes whole trailing warning entries only: the completion
// core is mandatory and never touched, so a confirmed cleanup can never
// be turned into a reported failure by the byte budget.
func (e *EpisodeDeletionEnvelope) trimStep() bool {
	if len(e.Warnings) > 0 {
		e.Warnings = e.Warnings[:len(e.Warnings)-1]
		return true
	}
	return false
}

func (e *TripletEnvelope) encode() ([]byte, error) { return json.Marshal(e) }
func (e *TripletEnvelope) markTruncated()          { e.Truncated = true }

// trimStep removes whole trailing records only, least significant first:
// warnings, then edge descriptors, then node descriptors. Dropping keeps
// every slice non-nil, so each array encodes as [] never null.
func (e *TripletEnvelope) trimStep() bool {
	if len(e.Warnings) > 0 {
		e.Warnings = e.Warnings[:len(e.Warnings)-1]
		return true
	}
	if len(e.Edges) > 0 {
		e.Edges = e.Edges[:len(e.Edges)-1]
		return true
	}
	if len(e.Nodes) > 0 {
		e.Nodes = e.Nodes[:len(e.Nodes)-1]
		return true
	}
	return false
}
