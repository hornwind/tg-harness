package bolt

import (
	"context"
	"errors"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Operation names carried into every error and log line of this package.
const (
	opNew         = "bolt-new"
	opControl     = "bolt-connect"
	opStatement   = "bolt-statement"
	opEnsureReady = "ensure-ready"
	opRetryInit   = "retry-initialization"
	opInstall     = "install-schema"
)

// Close stages in the order Close performs them. They exist so tests can
// observe the shutdown contract instead of inferring it from timing.
const (
	closeStageAdmissionStopped = "admission-stopped"
	closeStageContextCancelled = "owned-context-canceled"
	closeStageDrained          = "drained"
	closeStageDriverClosed     = "driver-closed"
)

// Root owns the shared driver handle for one configured database.
// Construction performs no network request and no schema work; the
// connection and readiness are established lazily on first use.
type Root struct {
	cfg     Config
	dialect schemaDialect
	logger  *logging.Logger

	// connect is the dial seam: production installs the SDK wiring, tests
	// install fakes. It is the only place a driver handle is built, so it
	// doubles as the network boundary. The SDK wiring captures credentials
	// and the connection bound in a closure so they never travel through
	// the sanitized target or the fake-driven engine.
	connect func(ctx context.Context, target targetSpec) (driverHandle, error)

	// target is the validated, sanitized construction input and sanitized
	// is its loggable rendering; neither carries a credential.
	target    targetSpec
	sanitized string

	// mu guards the lazily built driver handle and the readiness record, and
	// it is held across every admission decision taken together with the
	// drain waitgroup below.
	mu        sync.Mutex
	driver    driverHandle
	readiness *readinessRecord

	shutdownCtx    context.Context
	shutdownCancel context.CancelFunc

	// closed flips once under mu when Close stops admission; the atomic read
	// is the cheap fast path checked before the mutex path.
	closed atomic.Bool
	wg     sync.WaitGroup

	// closeMu serializes Close so exactly one caller performs teardown.
	closeMu   sync.Mutex
	closeDone bool
	closeErr  error

	// closeStage, when non-nil, receives each Close stage name in order.
	// Tests install it to assert the shutdown sequence; production leaves it
	// nil.
	closeStage func(stage string)
}

// targetSpec is the validated construction input: the direct address
// without userinfo or query string, the resolved database name and the
// authentication mode. It never carries a password.
type targetSpec struct {
	scheme    string
	host      string
	database  string
	basicAuth bool
}

// target renders the connection address handed to the driver: scheme and
// authority only, so no credential or query parameter can reach it.
func (t targetSpec) target() string {
	return fmt.Sprintf("%s://%s", t.scheme, t.host)
}

// newRoot validates the configuration and stores it. It performs no
// driver creation, no connectivity check, no session, no schema work: the
// disabled state of the feature never reaches this constructor and the
// enabled state must not touch the network before first use.
func newRoot(cfg Config, dialect schemaDialect) (*Root, error) {
	parts, err := validateURI(cfg.URI)
	if err != nil {
		return nil, err
	}
	if cfg.Password != "" && cfg.Username == "" {
		return nil, grapherr.NewValidationError(opNew,
			"bolt.password is set but bolt.username is empty: set the username as well, or clear both to skip authentication; no connection was attempted")
	}
	database, err := resolveDatabase(cfg.Database, dialect)
	if err != nil {
		return nil, err
	}
	if cfg.ConnectTimeout <= 0 {
		return nil, grapherr.NewValidationError(opNew, fmt.Sprintf(
			"connect_timeout must be a finite positive duration, got %v: it bounds connection establishment, and construction does not fall back to a default", cfg.ConnectTimeout))
	}
	if cfg.QueryTimeout <= 0 {
		return nil, grapherr.NewValidationError(opNew, fmt.Sprintf(
			"query_timeout must be a finite positive duration, got %v: it is the per-statement ceiling, and construction does not fall back to a default", cfg.QueryTimeout))
	}
	// The per-statement bound reaches the server as whole milliseconds; a
	// smaller configured value could not be transmitted without silently
	// rounding the bound away, so it is rejected instead.
	if cfg.QueryTimeout < time.Millisecond {
		return nil, grapherr.NewValidationError(opNew, fmt.Sprintf(
			"query_timeout must be at least 1ms, got %v: the server-side statement bound is transmitted in whole milliseconds, so a smaller duration cannot be applied; raise the timeout or rely on the caller deadline", cfg.QueryTimeout))
	}
	if cfg.VectorDimension <= 0 {
		return nil, grapherr.NewValidationError(opNew, fmt.Sprintf(
			"vector dimension must be a positive number, got %d: the index DDL and every stored embedding depend on it", cfg.VectorDimension))
	}
	if cfg.Metric != metricCosine {
		return nil, grapherr.NewValidationError(opNew, fmt.Sprintf(
			"unsupported similarity metric %q: only %q is supported, because the vector index DDL and the similarity rescaling assume cosine", cfg.Metric, metricCosine))
	}
	shutdownCtx, shutdownCancel := context.WithCancel(context.Background())
	return &Root{
		cfg:            cfg,
		dialect:        dialect,
		logger:         logging.GetLogger(),
		target:         targetSpec{scheme: parts.scheme, host: parts.host, database: database, basicAuth: cfg.Username != ""},
		sanitized:      sanitizeTarget(cfg.URI, database),
		shutdownCtx:    shutdownCtx,
		shutdownCancel: shutdownCancel,
	}, nil
}

// beginAdmission is the tracked-entry half of the shutdown contract: it
// rejects once Close has stopped admission, and otherwise registers the
// caller with the drain waitgroup BEFORE anything is dispatched, so Close
// either observes the registered work or the call never dispatches. The
// returned release function is called exactly once, however the operation
// ends.
func (r *Root) beginAdmission(op string) (func(), error) {
	if r.closed.Load() {
		return nil, r.shutdownError(op)
	}
	r.mu.Lock()
	if r.closed.Load() {
		r.mu.Unlock()
		return nil, r.shutdownError(op)
	}
	r.wg.Add(1)
	r.mu.Unlock()
	return r.wg.Done, nil
}

// shutdownError is the post-close rejection: a canceled-kind error
// carrying the shutdown sentinel, so drain logic distinguishes shutdown
// from caller cancellation through errors.Is.
func (r *Root) shutdownError(op string) error {
	return grapherr.NewCancelledError(op, grapherr.ErrShutdown)
}

// acquire resolves the shared driver handle, connecting lazily on first
// use. The dial is bounded both by the caller's deadline and the configured
// connection bound; concurrent builders race benignly and every losing
// handle is closed exactly once.
func (r *Root) acquire(ctx context.Context, op string) (driverHandle, error) {
	if r.closed.Load() {
		return nil, r.shutdownError(op)
	}
	r.mu.Lock()
	handle := r.driver
	r.mu.Unlock()
	if handle != nil {
		return handle, nil
	}
	if r.connect == nil {
		return nil, grapherr.NewTransportError(op, fmt.Errorf(
			"the transport for %s was constructed without a connection seam, so it cannot connect: construct the root through a provider constructor", r.sanitized))
	}

	dialCtx, cancel := context.WithTimeout(ctx, r.cfg.ConnectTimeout)
	built, err := r.connect(dialCtx, r.target)
	dialErr := dialCtx.Err()
	cancel()
	if err != nil {
		switch {
		case r.closed.Load():
			return nil, r.shutdownError(op)
		case ctx.Err() != nil:
			return nil, grapherr.NewCancelledError(op, ctx.Err())
		case errors.Is(dialErr, context.DeadlineExceeded):
			return nil, grapherr.NewTransportError(op, fmt.Errorf(
				"connecting to %s did not complete within connect_timeout (%v): verify the address and that the server is reachable, then retry or raise the bound; cause: %w",
				r.sanitized, r.cfg.ConnectTimeout, err))
		default:
			return nil, grapherr.NewTransportError(op, fmt.Errorf(
				"connecting to %s failed: %w; verify the address, the credentials and that the server is reachable, then retry", r.sanitized, err))
		}
	}

	r.mu.Lock()
	switch {
	case r.closed.Load():
		r.mu.Unlock()
		r.closeDriverHandle(built)
		return nil, r.shutdownError(op)
	case r.driver == nil:
		r.driver = built
		handle = built
	default:
		handle = r.driver
	}
	r.mu.Unlock()
	if handle != built {
		r.closeDriverHandle(built)
	}
	return handle, nil
}

// closeDriverHandle disposes a losing or never-installed handle under the
// cleanup bound; the error carries no meaning here.
func (r *Root) closeDriverHandle(handle driverHandle) {
	ctx, cancel := cleanupContext(r.shutdownCtx)
	defer cancel()
	if err := handle.close(ctx); err != nil {
		r.logger.WithString("target", r.sanitized).WithString("provider", r.dialect.name()).WithError(err).
			Warn("closing an unused bolt driver handle failed")
	}
}

// closeSession disposes one session under the cleanup bound, so a canceled
// or shut-down operation still releases its connection.
func (r *Root) closeSession(sess sessionHandle) {
	ctx, cancel := cleanupContext(r.shutdownCtx)
	defer cancel()
	if err := sess.close(ctx); err != nil {
		r.logger.WithString("target", r.sanitized).WithString("provider", r.dialect.name()).WithError(err).
			Warn("closing a bolt session failed; its connection stays out of the pool until the driver reclaims it")
	}
}

// Close stops admission, cancels the work it owns, drains every admitted
// operation and then closes the owned driver exactly once. It is
// idempotent: a repeated call returns the first result without touching the
// driver again.
//
// Only package-dispatched work is promised to stop at the caller: server
// work already in flight when Close begins is not revoked by the client,
// and the drain therefore waits for it.
func (r *Root) Close() error {
	r.closeMu.Lock()
	defer r.closeMu.Unlock()
	if r.closeDone {
		return r.closeErr
	}
	r.closeDone = true

	r.mu.Lock()
	r.closed.Store(true)
	handle := r.driver
	r.mu.Unlock()
	r.noteCloseStage(closeStageAdmissionStopped)

	// Owned-context cancellation second: cooperative waiters (joined
	// callers, the initializer between statements, admitted operations
	// blocked on a statement context) stop waiting and return; work already
	// dispatched to the server is never revoked.
	r.shutdownCancel()
	r.noteCloseStage(closeStageContextCancelled)

	// Drain everything registered before admission closed. A caller
	// canceling its own context stops only that caller's wait, never this
	// drain.
	r.wg.Wait()
	r.noteCloseStage(closeStageDrained)

	var err error
	if handle != nil {
		closeCtx, cancel := cleanupContext(r.shutdownCtx)
		err = handle.close(closeCtx)
		cancel()
	}
	r.noteCloseStage(closeStageDriverClosed)
	r.closeErr = err
	return err
}

// noteCloseStage reports one Close stage to the test seam when installed.
func (r *Root) noteCloseStage(stage string) {
	if r.closeStage != nil {
		r.closeStage(stage)
	}
}

// VectorDimension reports the configured width that the index DDL builds
// and every stored embedding is checked against.
func (r *Root) VectorDimension() int {
	return r.cfg.VectorDimension
}

// Database reports the resolved logical database name every session
// receives: the configured name, or the provider's own default when the
// configuration left it empty. The composition root reads it back to
// identify the storage target it constructed.
func (r *Root) Database() string {
	return r.target.database
}

// opContext derives a context that ends when the caller's context ends or
// the root shuts down, whichever comes first, and keeps the caller's
// deadline so the per-statement bound never exceeds it.
func (r *Root) opContext(ctx context.Context) (context.Context, context.CancelFunc) {
	var (
		derived context.Context
		cancel  context.CancelFunc
	)
	if deadline, ok := ctx.Deadline(); ok {
		derived, cancel = context.WithDeadline(r.shutdownCtx, deadline)
	} else {
		derived, cancel = context.WithCancel(r.shutdownCtx)
	}
	stop := context.AfterFunc(ctx, cancel)
	return derived, func() {
		stop()
		cancel()
	}
}

// logTransition emits one readiness state change. It is called without the
// root lock held.
func (r *Root) logTransition(from, to readinessState, cause error) {
	logger := r.logger.
		WithString("target", r.sanitized).
		WithString("provider", r.dialect.name()).
		WithString("from", from.String()).
		WithString("to", to.String())
	if cause != nil {
		logger = logger.WithError(cause)
	}
	if to == stateFailed {
		logger.Error("bolt readiness state changed")
		return
	}
	logger.Info("bolt readiness state changed")
}
