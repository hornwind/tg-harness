// Package memory hosts the durable graph-memory journal service: an
// add_memory write is accepted only after its full payload, actor record,
// and per-chat FIFO sequence are committed to the chat's gmjournal bucket
// in bbolt inside a single admission transaction, and graph processing
// runs afterwards on service-owned worker goroutines.
//
// # Acceptance
//
// Acceptance means the journal transaction committed; it is not graph completion, search visibility, exactly-once processing, or a promise of eventual processing.
// Outcomes are three-valued: accepted, definitely not accepted, and
// acceptance outcome unknown. The unknown outcome carries the episode UUID
// and never claims the write was rejected or that blind resubmission is
// safe: a retry uses a fresh UUID and can duplicate logical memory. Every
// admission generates a fresh UUID; there is no content deduplication.
//
// # Journal states
//
// Rows move through five states: pending, in-flight, completed-cleanup,
// failed, and needs-reconciliation.
//
//   - pending: durably admitted with an explicitly false mutation marker,
//     waiting for a worker in sequence order.
//   - in-flight: durably claimed by a worker before any engine call.
//   - completed-cleanup: the engine succeeded and the row was deleted
//     locally; no graph cleanup runs.
//   - failed: terminal engine failure with a proven no-mutation outcome;
//     retained for diagnostics and quota, it never blocks later sequences.
//   - needs-reconciliation: a semantic mutation may have occurred, or the
//     mutation marker or row state is unknown; the row is never
//     downgraded, never retried, and blocks its chat's submissions and all
//     its mutations until an operator reconciles it.
//
// A mutation marker is committed durably immediately before the engine's
// first semantic write and is never rewritten from true back to false.
// Corrupt and unknown-version rows are preserved raw, count against both
// admission quotas, and block their chat; other chats continue.
//
// # Retry behavior
//
// Engine failures are classified into five kinds: readiness, validation,
// canceled, transport, and query. Validation is terminal. Readiness,
// transport, and query retry with exponential backoff: 30 seconds base,
// 10 minute cap, at most 5 engine attempts. A shutdown cancellation with a
// proven false marker requeues the row without counting the interrupted
// attempt; any other cancellation, or the 15 minute per-job deadline, is
// terminal. Attempt exhaustion fails the row only while the marker stays
// explicitly false. The durable marker always outranks the error kind:
// after any attempt, a true, absent, or unreadable marker quarantines the
// row regardless of how the engine call reported failure. Shutdown drains
// in-flight work for the configured grace (30 seconds by default) before
// operation and job contexts are canceled, and the owned engine closes
// only after the drain settles.
//
// # Configuration
//
// The graph_memory.journal, graph_memory.tools, graph_memory.entity_types,
// and graph_memory.search key groups in pkg/config carry the scheduler,
// admission-quota, input-cap, and search-shaping settings; defaults and
// validation rules are documented in pkg/config/README.md.
//
// # Operations
//
// No model-facing reset exists. The manual reconciliation procedure for
// needs-reconciliation and corrupt rows, rollback warnings, and quota
// monitoring guidance are defined in features/graph-tools/README.md.
package memory
