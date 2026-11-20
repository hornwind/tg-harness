package memory

import "time"

// FactSearchTemporal is the validated temporal argument group of one
// search_memory_facts call. Every instant is normalized UTC and
// microsecond-aligned at the tool boundary; nil means not supplied
// (absent key and explicit JSON null are the same state). The group
// crosses the FactSearcher seam as one optional parameter object.
type FactSearchTemporal struct {
	ValidAtAfter       *time.Time
	ValidAtBefore      *time.Time
	InvalidAtAfter     *time.Time
	InvalidAtBefore    *time.Time
	CreatedAtAfter     *time.Time
	CreatedAtBefore    *time.Time
	AsOf               *time.Time
	IncludeInvalidated bool
}

// EpisodeWindow is the validated reference-time window of one
// get_episodes call. Instants are normalized UTC and microsecond-aligned;
// nil means not supplied. Before closes the engine window; After
// post-filters the retrieved newest-N window.
type EpisodeWindow struct {
	Before *time.Time
	After  *time.Time
}
