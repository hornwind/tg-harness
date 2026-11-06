package bolt

import (
	"context"
	"fmt"
	"time"

	"github.com/neo4j/neo4j-go-driver/v5/neo4j"
	"github.com/neo4j/neo4j-go-driver/v5/neo4j/config"
)

// routingSchemePrefix is the family of routing schemes the pinned driver
// exposes in its own scheme switch. Those schemes are rejected: this adapter
// supports direct single-server connections only, and naming the family here
// keeps the shared engine free of provider vocabulary while still refusing
// routing explicitly instead of calling it unsupported in general.
const routingSchemePrefix = "neo4j"

// newConnectSDK is the production connect seam factory. The returned closure
// captures the credentials and the connection bound so neither travels
// through the sanitized target, the shared engine or its fakes.
//
// It builds the driver, verifies connectivity under the caller's bound
// (itself already bounded by connect_timeout) and adapts the driver onto the
// seam interfaces. The pinned driver's constructor performs no network I/O
// for direct schemes, and the verification is what makes first use the
// network boundary.
func newConnectSDK(cfg Config) func(ctx context.Context, target targetSpec) (driverHandle, error) {
	return func(ctx context.Context, target targetSpec) (driverHandle, error) {
		driver, err := neo4j.NewDriverWithContext(target.target(), authToken(target, cfg), sdkConfig(cfg))
		if err != nil {
			return nil, fmt.Errorf("building the bolt driver for %s failed: %w; check the URI scheme and the driver configuration", target.target(), err)
		}
		if err := driver.VerifyConnectivity(ctx); err != nil {
			closeCtx, cancel := cleanupContext(ctx)
			_ = driver.Close(closeCtx)
			cancel()
			return nil, fmt.Errorf("verifying connectivity to %s failed: %w; verify the address, the credentials and that the server is reachable", target.target(), err)
		}
		return &sdkDriver{driver: driver, database: target.database}, nil
	}
}

// authToken maps the validated authentication mode onto the driver's token.
func authToken(target targetSpec, cfg Config) neo4j.AuthToken {
	if target.basicAuth {
		return neo4j.BasicAuth(cfg.Username, cfg.Password, "")
	}
	return neo4j.NoAuth()
}

// sdkConfig applies the two connection bounds the pinned driver exposes:
// the socket connect timeout bounds the dial and the connection acquisition
// timeout bounds waiting for a pooled connection. The retry-related settings
// keep their driver defaults because no retrying API is called anywhere in
// this package.
func sdkConfig(cfg Config) func(*config.Config) {
	return func(c *config.Config) {
		c.SocketConnectTimeout = cfg.ConnectTimeout
		c.ConnectionAcquisitionTimeout = cfg.ConnectTimeout
	}
}

// txTimeout carries the per-statement bound to the server: the pinned driver
// sends the transaction timeout as server-side metadata, which is the
// per-statement boundary the deadline probes observed. The bound is the
// context deadline the session layer derived, so it never exceeds the
// configured ceiling or the caller's remaining deadline.
func txTimeout(ctx context.Context) func(*neo4j.TransactionConfig) {
	return func(c *neo4j.TransactionConfig) {
		deadline, ok := ctx.Deadline()
		if !ok {
			return
		}
		if remaining := time.Until(deadline); remaining > 0 {
			c.Timeout = remaining
		}
	}
}

// sdkDriver adapts the shared driver handle onto the seam.
type sdkDriver struct {
	driver   neo4j.DriverWithContext
	database string
}

// newSession opens one session bound to the resolved database. The driver's
// session constructor performs no I/O; connection acquisition happens on the
// first statement or transaction, under that call's context.
func (d *sdkDriver) newSession(ctx context.Context) (sessionHandle, error) {
	session := d.driver.NewSession(ctx, neo4j.SessionConfig{DatabaseName: d.database})
	return &sdkSession{session: session}, nil
}

// beginTx starts one explicit transaction on a fresh session. The session is
// closed if the transaction cannot start, so a failed begin never leaks a
// session.
func (d *sdkDriver) beginTx(ctx context.Context) (txHandle, error) {
	session := d.driver.NewSession(ctx, neo4j.SessionConfig{DatabaseName: d.database})
	tx, err := session.BeginTransaction(ctx, txTimeout(ctx))
	if err != nil {
		closeCtx, cancel := cleanupContext(ctx)
		_ = session.Close(closeCtx)
		cancel()
		return nil, err
	}
	return &sdkTx{session: session, tx: tx}, nil
}

// close closes the shared driver pool.
func (d *sdkDriver) close(ctx context.Context) error {
	return d.driver.Close(ctx)
}

// sdkSession adapts one driver session onto the seam.
type sdkSession struct {
	session neo4j.SessionWithContext
}

// runStatement sends one auto-commit statement and consumes its result. The
// pinned driver runs auto-commit statements exactly once: there is no retry
// loop behind this call.
func (s *sdkSession) runStatement(ctx context.Context, cypher string, params map[string]any) ([]map[string]any, error) {
	result, err := s.session.Run(ctx, cypher, params, txTimeout(ctx))
	if err != nil {
		return nil, err
	}
	return collectRows(ctx, result)
}

// close returns the session's connection to the pool.
func (s *sdkSession) close(ctx context.Context) error {
	return s.session.Close(ctx)
}

// sdkTx adapts one explicit transaction onto the seam.
type sdkTx struct {
	session neo4j.SessionWithContext
	tx      neo4j.ExplicitTransaction
}

// runStatement sends one statement inside the transaction. The pinned driver
// runs it exactly once: an explicit transaction has one begin, one commit and
// no replay loop.
func (t *sdkTx) runStatement(ctx context.Context, cypher string, params map[string]any) ([]map[string]any, error) {
	result, err := t.tx.Run(ctx, cypher, params)
	if err != nil {
		return nil, err
	}
	return collectRows(ctx, result)
}

// commit commits the transaction once.
func (t *sdkTx) commit(ctx context.Context) error {
	return t.tx.Commit(ctx)
}

// rollback rolls back a transaction that has not committed.
func (t *sdkTx) rollback(ctx context.Context) error {
	return t.tx.Rollback(ctx)
}

// close closes the transaction, which the driver rolls back when it is still
// open, and then the session. Both happen under the cleanup bound so a
// canceled operation still releases its connection.
func (t *sdkTx) close(ctx context.Context) error {
	err := t.tx.Close(ctx)
	if sessionErr := t.session.Close(ctx); err == nil {
		err = sessionErr
	}
	return err
}

// collectRows streams the whole result and releases it. A stream abandoned on
// cancellation is closed under the cleanup bound; the returned error is the
// statement's own failure.
func collectRows(ctx context.Context, result neo4j.ResultWithContext) ([]map[string]any, error) {
	var rows []map[string]any
	for result.Next(ctx) {
		rows = append(rows, result.Record().AsMap())
	}
	closeCtx, cancel := cleanupContext(ctx)
	defer cancel()
	if err := result.Err(); err != nil {
		_, _ = result.Consume(closeCtx)
		return nil, err
	}
	if _, err := result.Consume(closeCtx); err != nil {
		return nil, err
	}
	return rows, nil
}
