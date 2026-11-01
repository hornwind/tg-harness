package graphmemory

import "github.com/hornwind/tg-harness/internal/graphmemory/fanout"

// WorstCaseConcurrentLLMRequests returns the worst-case number of
// concurrent in-flight LLM requests across a bulk run of episodes at the
// given per-site bound. The number is derived from the implemented bulk
// call graph, which runs as a sequence of disjoint phases - every worker
// of one phase has returned before the next phase starts - so the global
// peak is the largest single-phase product. Each phase fans episodes out
// under the bound, and along the deepest path an in-flight episode runs
// one nested bounded fan-out whose workers each hold at most one request:
//
//   - combined extraction: episodes fan out (bounded); inside each
//     episode the batch timestamp groups fan out again (bounded), one
//     request per group;
//   - store resolution: episodes fan out (bounded); inside each episode
//     the per-node attribute calls fan out (bounded), the batch summary
//     calls fan out per flight (bounded), and the edge resolution fans
//     the per-edge dedupe calls out (bounded), one request each.
//
// The remaining LLM sites (node dedupe escalation, in-batch edge
// resolution) are single-level fans and stay under that product. Only
// min(episodes, maxCoroutines) episode slots can be active at once, so:
//
//	worst case = min(episodes, maxCoroutines) * maxCoroutines
//
// With the pinned default bound of 20 this is 400 for twenty or more
// episodes. Callers use the number to size external rate limits; the
// end-to-end global-peak scenario guards the product against silent
// fan-out additions by asserting the observed peak against it.
func WorstCaseConcurrentLLMRequests(episodes, maxCoroutines int) int {
	if episodes <= 0 {
		return 0
	}
	if maxCoroutines <= 0 {
		maxCoroutines = fanout.MaxCoroutinesDefault
	}
	return min(episodes, maxCoroutines) * maxCoroutines
}
