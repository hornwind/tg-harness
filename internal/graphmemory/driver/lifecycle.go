package driver

import (
	"context"
	"fmt"
	"slices"
	"time"

	falkordb "github.com/FalkorDB/falkordb-go/v2"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
)

const (
	opControl     = "client-connect"
	opDeleteGroup = "delete-group"
)

// serverOps is the dispatch seam the lifecycle owns. Production installs
// the pinned-client defaults; tests swap the functions to observe or block
// the boundary without a server. connect is the only place the client
// handle is built, so it doubles as the network-call boundary.
type serverOps struct {
	connect    func(ctx context.Context) (*falkordb.FalkorDB, error)
	listGraphs func(ctx context.Context, client *falkordb.FalkorDB) ([]string, error)
	dropGraph  func(ctx context.Context, client *falkordb.FalkorDB, key string) error
}

// defaultServerOps builds the pinned-client seam. Both constructors of the
// pinned client dial during construction (the sentinel probe round trip)
// and accept no context, so connect may block up to the dial timeout and
// unreachable addresses surface on the first dispatched command instead of
// here. Timeout knob mapping per features/graph-pkg/evidence/capability-gate.md
// (timeouts and client-close-behavior observations): Dial/Read/Write from
// the config, pool timeout one second past the read timeout.
func defaultServerOps(cfg Config) serverOps {
	return serverOps{
		connect: func(context.Context) (*falkordb.FalkorDB, error) {
			return falkordb.FalkorDBNew(&falkordb.ConnectionOption{
				Addr:         cfg.Addr,
				Username:     cfg.Username,
				Password:     cfg.Password,
				DialTimeout:  cfg.ConnectTimeout,
				ReadTimeout:  cfg.ReadTimeout,
				WriteTimeout: cfg.WriteTimeout,
				PoolTimeout:  cfg.ReadTimeout + time.Second,
			})
		},
		listGraphs: func(_ context.Context, client *falkordb.FalkorDB) ([]string, error) {
			return client.ListGraphs()
		},
		dropGraph: func(_ context.Context, client *falkordb.FalkorDB, key string) error {
			return client.SelectGraph(key).Delete()
		},
	}
}

// beginAdmission is the tracked-entry half of the shutdown contract: it
// rejects once Close has stopped admission, and otherwise adds to the drain
// waitgroup BEFORE the caller dispatches anything, so Close either observes
// the registered work in its drain or the call never dispatches. The
// returned release function must be called exactly once when the operation
// finishes, however it ends.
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

// shutdownError is the post-close rejection: Canceled-kind carrying the
// shutdown sentinel, so drain logic distinguishes shutdown from caller
// cancellation through errors.Is.
func (r *Root) shutdownError(op string) error {
	return grapherr.NewCancelledError(op, grapherr.ErrShutdown)
}

// checkDispatchContext observes the caller's context at a server-dispatch
// boundary: the pinned client accepts no per-call context, so a canceled
// or deadlined caller can only be honored in the window before the next
// command leaves the package. A dead context returns the Canceled kind
// carrying the actual cause. Already-dispatched blocking work is never
// revoked; it stays drain-tracked until it finishes. Shutdown rejection is
// a separate, earlier concern of beginAdmission.
func checkDispatchContext(ctx context.Context, op string) error {
	if err := ctx.Err(); err != nil {
		return grapherr.NewCancelledError(op, err)
	}
	return nil
}

// checkDispatchBoundary is the full boundary check for destructive and
// administrative dispatch sequences: those issue several server commands
// per admission, and a blocking round trip (a list, a DROP statement) can
// straddle Close, so every next command re-observes shutdown admission and
// not only the caller's context. Shutdown wins over a dead caller context:
// drain logic reads KindCancelled to tell the two apart, and only the
// shutdown sentinel identifies admission closure. Single-dispatch query
// paths keep using checkDispatchContext; their admission already covers
// shutdown.
func (r *Root) checkDispatchBoundary(ctx context.Context, op string) error {
	if r.closed.Load() {
		return r.shutdownError(op)
	}
	return checkDispatchContext(ctx, op)
}

// control resolves the low-level client handle, building it lazily on
// first use. This is the control path: initialization DDL and
// administrative operations dispatch through it BECAUSE it performs no
// readiness gating, which is what keeps initialization from recursing into
// the gate. Callers must already hold drain admission from beginAdmission;
// concurrent builders race benignly and the losing handle is discarded.
func (r *Root) control(ctx context.Context) (*falkordb.FalkorDB, error) {
	if r.closed.Load() {
		return nil, r.shutdownError(opControl)
	}
	r.mu.Lock()
	client := r.client
	r.mu.Unlock()
	if client != nil {
		return client, nil
	}
	built, err := r.ops.connect(ctx)
	if err != nil {
		return nil, grapherr.NewTransportError(opControl, fmt.Errorf(
			"connecting to FalkorDB at %s failed: %w; verify the address and that the server is reachable, then retry the operation", r.cfg.Addr, err))
	}
	r.mu.Lock()
	switch {
	case r.closed.Load():
		r.mu.Unlock()
		closeClient(built)
		return nil, r.shutdownError(opControl)
	case r.client == nil:
		r.client = built
		client = built
	default:
		client = r.client
		closeClient(built)
	}
	r.mu.Unlock()
	return client, nil
}

// Close is idempotent. After it stops admission, new dispatching calls
// fail fast with a Canceled-kind error wrapping the shutdown sentinel. It
// then cancels the contexts the root owns, waits for every tracked active
// operation and in-flight initialization or query work, and finally closes
// the owned client. Borrowed HTTP transports and clients are NOT closed.
// Only package-dispatched commands are promised to stop: server work
// already dispatched when Close began cannot be revoked by the pinned
// client, and no goroutine the package started outlives a completed Close
// (the package starts none). Close before any first use finds no client
// handle built and succeeds without one.
func (r *Root) Close() error {
	r.closeMu.Lock()
	defer r.closeMu.Unlock()
	if r.closeDone {
		return r.closeErr
	}
	r.closeDone = true

	r.mu.Lock()
	r.closed.Store(true)
	client := r.client
	r.mu.Unlock()

	// Owned-context cancellation first: cooperative waiters (joined
	// callers, the initializer between dispatches) stop waiting and
	// return; already-dispatched server commands are never revoked.
	r.shutdownCancel()

	// Drain everything registered before admission closed. A caller
	// canceling its own context stops only that caller's wait, never
	// this drain.
	r.wg.Wait()

	var err error
	if client != nil && client.Conn != nil {
		err = client.Conn.Close()
	}
	r.closeErr = err
	return err
}

// DeleteGroup administratively drops one group's graph. Caller-sequential:
// the caller guarantees no concurrent operations for the group, and this
// method does not add locks beyond correctness for that contract. The
// group ID is validated before anything else; missing graph succeeds.
// Post-condition: the resolved graph key returns to uninitialized state,
// so the next first use re-runs readiness initialization. A failed drop
// leaves the recorded state untouched (server state is then unknown); the
// operation is covered by the shutdown drain like every dispatch. The
// caller's context AND shutdown admission are checked before the connect,
// list and drop boundaries: a canceled or deadlined caller is rejected
// before the next command is dispatched, and a Close that stopped
// admission while the blocking list was in flight stops the drop, while
// already-dispatched work runs to completion under the drain.
func (r *Root) DeleteGroup(ctx context.Context, groupID string) error {
	if err := models.ValidateGroupID(groupID); err != nil {
		return err
	}
	key := newView(r, &groupID).graphKey
	if key == defaultGraphKey {
		return grapherr.NewValidationError(opDeleteGroup, fmt.Sprintf(
			"group %q resolves to the shared graph key %q, which holds both the reserved %q partition and the literal %q group: dropping the physical key would delete both logical groups, and selective deletion is not implemented. No graph was dropped; delete the group's records selectively once that operation is available",
			groupID, key, unsetGroupID, defaultGraphKey))
	}
	release, err := r.beginAdmission(opDeleteGroup)
	if err != nil {
		return err
	}
	defer release()

	if err := r.checkDispatchBoundary(ctx, opDeleteGroup); err != nil {
		return err
	}
	client, err := r.control(ctx)
	if err != nil {
		return err
	}
	// control may block on the first dial, so the boundary is checked again
	// before the next command leaves the package.
	if err := r.checkDispatchBoundary(ctx, opDeleteGroup); err != nil {
		return err
	}
	graphs, err := r.ops.listGraphs(ctx, client)
	if err != nil {
		return dispatchError(opDeleteGroup, fmt.Sprintf("listing graphs to locate graph key %q", key), err)
	}
	if !slices.Contains(graphs, key) {
		r.resetReadiness(key)
		return nil
	}
	// The drop is irreversible: a caller that gave up, or a shutdown that
	// closed admission, between the list and this boundary must not have
	// the graph destroyed afterwards.
	if err := r.checkDispatchBoundary(ctx, opDeleteGroup); err != nil {
		return err
	}
	if err := r.ops.dropGraph(ctx, client, key); err != nil {
		return dispatchError(opDeleteGroup, fmt.Sprintf("dropping graph key %q", key), err)
	}
	r.resetReadiness(key)
	return nil
}

// resetReadiness returns one key to uninitialized. The previous record is
// dropped rather than mutated: joiners of a still-running attempt hold the
// record by pointer through its done channel and are unaffected. The
// previous state is sampled under the lock because a concurrent attempt
// finishing into the same record writes it there.
func (r *Root) resetReadiness(key string) {
	from := StateUninitialized
	r.mu.Lock()
	if previous, ok := r.readiness[key]; ok {
		from = previous.state
		delete(r.readiness, key)
	}
	r.mu.Unlock()
	r.logTransition(key, from, StateUninitialized, nil)
}

// dispatchError classifies a failed server dispatch: connection failures
// and timeout-class server replies are Transport-kind and retry-eligible;
// everything else keeps the default Query kind with the wrapped cause
// preserved for logging. Classification is structural except for the
// pinned server's timeout reply, which arrives as a bare string with no
// typed representation (see isTransportCause).
func dispatchError(op, detail string, cause error) error {
	if isTransportCause(cause) {
		return &grapherr.Error{Kind: grapherr.KindTransport, Op: op, Detail: detail, Cause: cause}
	}
	return &grapherr.Error{Kind: grapherr.KindQuery, Op: op, Detail: detail, Cause: cause}
}

// closeClient disposes a losing or never-installed client handle. The
// pinned pool returns an error on a repeated close; this helper is for
// best-effort disposal where that error carries no meaning.
func closeClient(client *falkordb.FalkorDB) {
	if client == nil || client.Conn == nil {
		return
	}
	_ = client.Conn.Close()
}
