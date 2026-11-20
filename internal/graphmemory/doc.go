// Package graphmemory is a synchronous, FalkorDB-backed knowledge-graph
// memory ported from the pinned graphiti baseline. Episodes are ingested
// into typed episode, entity-node and entity-edge records and retrieved
// through recipes-based hybrid search.
//
// Cross-cutting primitives:
//   - grapherr: the leaf error-taxonomy package; classify failures with
//     errors.AsType[*grapherr.Error] and a Kind switch
//   - logging: the shared pkg/logging structured logger; every package
//     logs through it directly and a nil injected logger resolves to the
//     global logger
//   - fanout: the leaf bounded fan-out package; RunBounded keeps
//     submission-order results and first-chronological-error semantics
//   - DefaultClock / DefaultUUIDSource: injectable time and UUIDv4 seams
//
// Ingestion concurrency, derived by walking one AddEpisode call: exactly
// seven bounded fan-out sites exist. Node resolution fans out once per
// extracted name (similarity candidates). Edge resolution fans out twice
// per extracted edge (one endpoint-filtered duplicate search, one
// unfiltered invalidation search) and each of those searches nests the
// two-method fan-out inside search.Run; the per-edge dedupe fan-out that
// follows is an LLM leaf, as are the per-node attribute extraction and
// the per-flight summary sites in the same pipeline. A final two-way
// fan-out re-embeds the resolved and invalidated edge sets. The phases
// are disjoint - every worker of one phase has returned before the next
// starts - so the pipeline-wide in-flight peak equals the largest single
// site, and since every LLM site is bounded by the configured maximum,
// that maximum is the per-episode LLM concurrency peak.
//
// Bulk ingestion concurrency: BulkAddEpisodes runs as a sequence of
// disjoint bounded phases, and along the deepest path an in-flight
// episode runs one nested bounded fan-out whose workers each hold one
// LLM request (batch timestamp groups inside extraction; attribute,
// summary-flight and per-edge dedupe sites inside store resolution).
// Only min(episodes, maxCoroutines) episode slots are ever active, so
// the bulk-wide worst case is
//
//	WorstCaseConcurrentLLMRequests(episodes, maxCoroutines)
//	    = min(episodes, maxCoroutines) * maxCoroutines
//
// which is 400 at the pinned default bound for twenty or more episodes.
// Callers size external rate limits from that number; the scripted
// global-peak scenario asserts an observed run against it.
//
// The package is synchronous: callers own retries and cancellation.
package graphmemory
