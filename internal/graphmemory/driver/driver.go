package driver

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	falkordb "github.com/FalkorDB/falkordb-go/v2"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// metricCosine is the only supported vector similarity metric: the frozen
// similarity rescaling and the vector index DDL both assume cosine.
const metricCosine = "cosine"

const opNew = "driver-new"

// Config carries connection and vector settings. All timeouts are finite;
// zero values are construction errors, not silent defaults.
type Config struct {
	Addr            string
	Username        string
	Password        string
	VectorDimension int    // required before first index initialization
	Metric          string // "cosine"
	ConnectTimeout  time.Duration
	ReadTimeout     time.Duration
	WriteTimeout    time.Duration
	QueryTimeout    time.Duration // server-side per-query bound; at least 1ms, the wire unit is whole milliseconds
}

// Root owns the client connection. Construction performs no network
// request, schedules no DDL and starts no goroutines.
//
// This forces LAZY client creation: both pinned v2.1.0 constructors
// (FalkorDBNew at falkordb.go:38 and FromURL at :79) perform a live
// InfoMap round trip during construction and BLOCK until dial timeout on
// an unreachable address. New therefore validates and stores the Config
// only; the readiness and shutdown lifecycle in this package builds the
// client handle lazily on first use, keeping pure construction honest.
type Root struct {
	cfg Config

	// Lifecycle wiring. The logger defaults to the global structured
	// logger; the index initializer is attached by the index layer and the
	// server seam is swapped only by tests.
	logger      *logging.Logger
	initializer IndexInitializer
	ops         serverOps

	// relVectorKnown/relVectorSupported record whether an initialization
	// observed relationship-side vector indexing on the server; guarded by
	// mu. Unknown reports false, which routes relationship similarity
	// through the exact-similarity fallback.
	relVectorKnown     bool
	relVectorSupported bool

	// mu guards the readiness map, the lazily built client and every
	// admission decision taken together with the drain waitgroup below.
	mu        sync.Mutex
	readiness map[string]*graphReadiness
	client    *falkordb.FalkorDB

	// shutdownCtx is the one context the root owns; Close cancels it.
	shutdownCtx    context.Context
	shutdownCancel context.CancelFunc

	// closed flips once under mu when Close stops admission; the atomic
	// read is the cheap fast path checked before the mutex path.
	closed atomic.Bool
	wg     sync.WaitGroup

	// closeMu serializes Close so exactly one caller performs teardown.
	closeMu   sync.Mutex
	closeDone bool
	closeErr  error
}

func New(cfg Config) (*Root, error) {
	if cfg.Addr == "" {
		return nil, validationErrorf("address is empty: set Config.Addr to the FalkorDB host and port (for example localhost:6379); no connection was attempted")
	}
	for _, timeout := range []struct {
		name  string
		value time.Duration
	}{
		{"ConnectTimeout", cfg.ConnectTimeout},
		{"ReadTimeout", cfg.ReadTimeout},
		{"WriteTimeout", cfg.WriteTimeout},
		{"QueryTimeout", cfg.QueryTimeout},
	} {
		if timeout.value <= 0 {
			return nil, validationErrorf("%s must be a finite positive duration, got %v: set every timeout explicitly; construction does not fall back to a default", timeout.name, timeout.value)
		}
	}
	// The per-query timeout reaches the server as a whole-millisecond
	// argument; a smaller configured bound could not be transmitted without
	// silently rounding it away, so it is rejected at construction instead.
	if cfg.QueryTimeout < time.Millisecond {
		return nil, validationErrorf("QueryTimeout must be at least 1ms, got %v: the server-side per-query timeout is transmitted in whole milliseconds, so a smaller duration cannot be applied; raise the timeout or rely on the socket timeouts", cfg.QueryTimeout)
	}
	if cfg.VectorDimension <= 0 {
		return nil, validationErrorf("vector dimension must be a positive number, got %d: the index DDL and every stored embedding depend on it (the shared default is 1024)", cfg.VectorDimension)
	}
	if cfg.Metric != metricCosine {
		return nil, validationErrorf("unsupported similarity metric %q: only %q is supported, because the similarity rescaling and the vector index DDL assume cosine", cfg.Metric, metricCosine)
	}
	shutdownCtx, shutdownCancel := context.WithCancel(context.Background())
	root := &Root{
		cfg:            cfg,
		logger:         logging.GetLogger(),
		ops:            defaultServerOps(cfg),
		readiness:      map[string]*graphReadiness{},
		shutdownCtx:    shutdownCtx,
		shutdownCancel: shutdownCancel,
	}
	root.initializer = newFalkorIndexInitializer(root)
	return root, nil
}

// View returns a borrowed group-scoped handle. Pure: no DDL, no I/O,
// no independent connection; views share the root's everything.
// groupID nil means unset. Explicit "" is preserved verbatim.
//
// View is deliberately permissive: it only routes. Validation of the group
// ID charset happens at every server-dispatching public operation, which
// must run models.ValidateGroupID (empty-string bypass preserved) before
// graph-key selection or dispatch.
func (r *Root) View(groupID *string) *GraphView {
	return newView(r, groupID)
}

// VectorDimension reports the configured vector width: the dimension the
// index DDL builds and the authority stored and query vectors are checked
// against. Callers validating vectors before dispatch must use this, not
// any embedder-side default: a deployment may configure a different width.
func (r *Root) VectorDimension() int {
	return r.cfg.VectorDimension
}

func validationErrorf(format string, args ...any) error {
	return grapherr.NewValidationError(opNew, fmt.Sprintf(format, args...))
}
