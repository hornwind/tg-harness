// Package bolt is the shared transport for the graphmemory storage
// providers that speak Cypher over the Bolt protocol.
//
// # Layer boundaries
//
// The package splits into three layers, each talking only to its immediate
// neighbor:
//
//   - The shared engine (construction, admission and shutdown, readiness,
//     schema installation, session and transaction primitives) owns every
//     mechanic the providers have in common. It contains no provider
//     vocabulary and never branches on a provider: everything
//     provider-specific arrives through the schemaDialect interface, whose
//     implementations live in the per-provider dialect files.
//   - The dialect files own every provider-specific literal: index DDL,
//     introspection queries and record decoding, the documented
//     already-exists classification, capability checks and the default
//     database name.
//   - The SDK file is the only file that imports the Bolt driver. It
//     builds the real driver, verifies connectivity and adapts driver,
//     session and transaction onto the seam interfaces. Every other file,
//     tests included, talks only to the seams, so no vendor type crosses
//     the package boundary.
//
// # Laziness
//
// Construction validates and stores configuration only: no driver, no
// connection, no session, no schema work. The connection and the readiness
// attempt are established on first use, within the caller's deadline and
// the configured connection bound.
//
// # Session sharing
//
// The shared driver may serve concurrent operations; it pools connections.
// A session is never shared concurrently: every operation opens its own
// session and closes it on every exit, cancellation and shutdown included.
//
// # Single attempt
//
// The package exposes two execution primitives, both single attempt:
// withSession for auto-commit single statements and read work on a fresh
// session, and withWriteUnit for one explicit transaction that commits once
// and rolls back on error before the commit. Nothing that may already have
// been dispatched is replayed: the retrying convenience APIs of the pinned
// driver are never called, and readiness idempotence comes from
// introspection plus the documented already-exists classification, not from
// retries.
//
// # Cancellation phases
//
// A canceled or timed-out call passes through four distinct phases, and
// only the first two are client guarantees:
//
//  1. Pre-dispatch rejection: a caller whose context is already done before
//     a statement leaves the package dispatches nothing.
//  2. Caller return: the caller receives a canceled-kind error when its
//     context ends, which may happen while the server is still working.
//  3. Local cleanup: result streams, sessions and transaction handles are
//     closed on every exit within a finite bound, so the connection returns
//     to the pool.
//  4. Remote termination: what the server does with the statement is the
//     server's business. The recorded behavior of the pinned pairs is that
//     one provider runs a canceled statement to completion and the other
//     aborts it, so client cancellation is proof of neither server abort nor
//     rollback. A canceled write, or a commit whose acknowledgment is
//     lost, leaves the outcome unknown: re-read the state instead of
//     assuming it.
//
// # Group scope
//
// Readiness and schema are database-wide. Data partitions per group by a
// property, but the index inventory is shared by every group, so nothing
// here resets readiness per group and nothing may: deleting one group's
// data leaves the recorded readiness untouched. A caller that needs
// per-group scope state owns it; the readiness record is not part of it.
package bolt
