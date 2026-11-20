package bolt

import (
	"context"
	"errors"
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// cleanupBound is the finite window in which local resources (result
// streams, transactions, sessions, driver handles) are released. The
// recorded cancel-to-drain threshold for these providers is 250ms, measured
// drain times are under 10ms, and the bound exists so a canceled operation
// cannot block its caller beyond a scheduling slice.
const cleanupBound = 250 * time.Millisecond

// sessionHandle executes exactly one statement per call and never retries.
// Production forwards to the driver; fakes script it.
type sessionHandle interface {
	runStatement(ctx context.Context, cypher string, params map[string]any) ([]map[string]any, error)
	close(ctx context.Context) error
}

// txHandle is one explicit local persistence-unit transaction: statements
// run single attempt, the commit happens exactly once, and an error before
// the commit rolls the transaction back. Nothing is replayed after a
// possible dispatch.
type txHandle interface {
	sessionHandle
	commit(ctx context.Context) error
	rollback(ctx context.Context) error
}

// driverHandle is the shared connection pool behind the seam.
type driverHandle interface {
	// newSession opens a fresh session bound to the resolved database; the
	// database name travels as a session option, never in query text.
	newSession(ctx context.Context) (sessionHandle, error)
	// beginTx starts one explicit transaction. The per-statement bound
	// travels in the context deadline, which the adapter forwards as the
	// server-side transaction timeout.
	beginTx(ctx context.Context) (txHandle, error)
	close(ctx context.Context) error
}

// cleanupContext detaches from cancellation and bounds the cleanup, so a
// session, stream or handle is still released after the caller gave up.
func cleanupContext(ctx context.Context) (context.Context, context.CancelFunc) {
	return context.WithTimeout(context.WithoutCancel(ctx), cleanupBound)
}

// withSession runs fn on a fresh session: gated on readiness, admitted to
// the shutdown drain, bounded per statement and closed on every exit.
func (r *Root) withSession(ctx context.Context, op string, fn func(ctx context.Context, s sessionHandle) error) error {
	if err := r.EnsureReady(ctx); err != nil {
		return err
	}
	return r.controlSession(ctx, op, fn)
}

// controlSession is the ungated form of withSession: admitted to the shutdown
// drain, bounded per statement and closed on every exit, but never consulting
// the readiness gate. The initialization-time validation and the operator
// inventory run through it, because both must work while readiness is
// uninitialized, failed or being built; routing them through the ordinary
// session path would recurse into the gate they exist to inform.
func (r *Root) controlSession(ctx context.Context, op string, fn func(ctx context.Context, s sessionHandle) error) error {
	release, err := r.beginAdmission(op)
	if err != nil {
		return err
	}
	defer release()

	opCtx, cancel := r.opContext(ctx)
	defer cancel()

	sess, err := r.openSession(opCtx, op)
	if err != nil {
		return err
	}
	defer r.closeSession(sess)

	return classifyExecutionError(opCtx, op, fn(opCtx, r.boundedSession(sess)))
}

// withWriteUnit runs fn inside one explicit transaction with the same
// admission, bound and cleanup discipline as withSession: begin once, run
// single attempt, commit once on success, roll back on an error before the
// commit.
//
// A commit that fails after the server may have applied it, and a commit
// whose acknowledgment is lost with a dropped connection, both leave the
// outcome unknown; this function reports the failure and never claims a
// rollback it cannot prove. Callers re-read the state instead.
func (r *Root) withWriteUnit(ctx context.Context, op string, fn func(ctx context.Context, tx txHandle) error) error {
	if err := r.EnsureReady(ctx); err != nil {
		return err
	}
	release, err := r.beginAdmission(op)
	if err != nil {
		return err
	}
	defer release()

	opCtx, cancel := r.opContext(ctx)
	defer cancel()

	handle, err := r.acquire(opCtx, op)
	if err != nil {
		return err
	}
	beginCtx, beginCancel, err := statementBound(opCtx, r.cfg.QueryTimeout)
	if err != nil {
		return err
	}
	tx, err := handle.beginTx(beginCtx)
	beginCancel()
	if err != nil {
		return classifyExecutionError(opCtx, op, err)
	}
	defer r.closeTx(tx)

	bounded := r.boundedTx(tx)
	if err := fn(opCtx, bounded); err != nil {
		r.rollbackTx(tx)
		return classifyExecutionError(opCtx, op, err)
	}
	return classifyExecutionError(opCtx, op, bounded.commit(opCtx))
}

// openSession resolves the driver handle and opens one session on it.
func (r *Root) openSession(ctx context.Context, op string) (sessionHandle, error) {
	handle, err := r.acquire(ctx, op)
	if err != nil {
		return nil, err
	}
	sess, err := handle.newSession(ctx)
	if err != nil {
		switch {
		case r.closed.Load():
			return nil, r.shutdownError(op)
		case ctx.Err() != nil:
			return nil, grapherr.NewCancelledError(op, ctx.Err())
		default:
			return nil, grapherr.NewTransportError(op, fmt.Errorf(
				"opening a session on %s failed: %w; check the connection and the resolved database name, then retry", r.sanitized, err))
		}
	}
	return sess, nil
}

// rollbackTx rolls back a transaction whose statements failed before the
// commit point. The error is deliberately discarded: the caller already has
// the failure that caused the rollback, and local rollback is not proof of
// a remote one.
func (r *Root) rollbackTx(tx txHandle) {
	ctx, cancel := cleanupContext(r.shutdownCtx)
	defer cancel()
	if err := tx.rollback(ctx); err != nil {
		r.logger.WithString("target", r.sanitized).WithString("provider", r.dialect.name()).WithError(err).
			Warn("rolling back a bolt write unit failed; the transaction outcome is unknown")
	}
}

// closeTx releases a transaction and its session under the cleanup bound.
// A transaction that was neither committed nor rolled back is rolled back
// by the adapter as part of closing it.
func (r *Root) closeTx(tx txHandle) {
	ctx, cancel := cleanupContext(r.shutdownCtx)
	defer cancel()
	if err := tx.close(ctx); err != nil {
		r.logger.WithString("target", r.sanitized).WithString("provider", r.dialect.name()).WithError(err).
			Warn("closing a bolt write unit failed; its connection stays out of the pool until the driver reclaims it")
	}
}

// classifyExecutionError gives every execution failure one of this package's
// kinds: an already-classified error is returned untouched, a dead caller
// context becomes a cancellation, and anything else stays an unclassified
// query failure with the cause preserved. Vendor error types therefore
// cross the boundary only as a wrapped cause.
func classifyExecutionError(ctx context.Context, op string, err error) error {
	if err == nil {
		return nil
	}
	if _, ok := errors.AsType[*grapherr.Error](err); ok {
		return err
	}
	if ctxErr := ctx.Err(); ctxErr != nil {
		return grapherr.NewCancelledError(op, ctxErr)
	}
	return grapherr.QueryError(op, err)
}

// statementBound derives the per-statement context and bound: never more
// than the configured per-query ceiling and never more than the caller's
// remaining deadline; a caller without a deadline gets exactly the
// configured ceiling and never an invented total-operation bound.
func statementBound(ctx context.Context, ceiling time.Duration) (context.Context, context.CancelFunc, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, grapherr.NewCancelledError(opStatement, err)
	}
	derived, cancel := context.WithTimeout(ctx, ceiling)
	return derived, cancel, nil
}

// boundedSession applies the per-statement bound to every statement run
// through it. Wrapping the handle is what makes the primitive's promise true:
// a caller cannot dispatch unbounded work by running a statement on the handle
// it was given, because the bound is derived here rather than left to the
// caller.
type boundedSession struct {
	inner   sessionHandle
	ceiling time.Duration
}

// boundedSession wraps one session handle for the configured ceiling.
func (r *Root) boundedSession(session sessionHandle) boundedSession {
	return boundedSession{inner: session, ceiling: r.cfg.QueryTimeout}
}

// runStatement dispatches one statement under the per-statement bound.
func (s boundedSession) runStatement(ctx context.Context, cypher string, params map[string]any) ([]map[string]any, error) {
	boundCtx, cancel, err := statementBound(ctx, s.ceiling)
	if err != nil {
		return nil, err
	}
	defer cancel()
	return s.inner.runStatement(boundCtx, cypher, params)
}

// close releases the wrapped session.
func (s boundedSession) close(ctx context.Context) error {
	return s.inner.close(ctx)
}

// boundedTx bounds its statements, its commit and its rollback: the commit is
// the statement whose bound matters most, because a commit without one can
// block past the caller's deadline.
type boundedTx struct {
	boundedSession
	inner txHandle
}

// boundedTx wraps one transaction handle for the configured ceiling.
func (r *Root) boundedTx(tx txHandle) boundedTx {
	return boundedTx{boundedSession: r.boundedSession(tx), inner: tx}
}

// commit commits under the per-statement bound.
func (t boundedTx) commit(ctx context.Context) error {
	boundCtx, cancel, err := statementBound(ctx, t.ceiling)
	if err != nil {
		return err
	}
	defer cancel()
	return t.inner.commit(boundCtx)
}

// rollback rolls back under the per-statement bound.
func (t boundedTx) rollback(ctx context.Context) error {
	boundCtx, cancel, err := statementBound(ctx, t.ceiling)
	if err != nil {
		return err
	}
	defer cancel()
	return t.inner.rollback(boundCtx)
}
