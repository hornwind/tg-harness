package bolt

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
)

// TestBoltURIRules pins the boundary validation: which direct addresses are
// accepted, which are rejected, and that no rejected message ever echoes a
// credential.
func TestBoltURIRules(t *testing.T) {
	t.Parallel()

	redactedURI := "bolt://service:hunter2@db.internal:7687"

	tests := []struct {
		name         string
		uri          string
		database     string
		username     string
		password     string
		wantErr      bool
		wantContains []string
		wantNotIn    []string
		wantScheme   string
		wantHost     string
		wantDatabase string
	}{
		{
			name:       "plain bolt address",
			uri:        "bolt://localhost:7687",
			wantScheme: "bolt", wantHost: "localhost:7687", wantDatabase: "fakedb",
		},
		{
			name:       "verified TLS address",
			uri:        "bolt+s://graph.example",
			wantScheme: "bolt+s", wantHost: "graph.example", wantDatabase: "fakedb",
		},
		{
			name:       "self-signed TLS address",
			uri:        "bolt+ssc://graph.example:7688",
			wantScheme: "bolt+ssc", wantHost: "graph.example:7688", wantDatabase: "fakedb",
		},
		{
			name:       "address without a port",
			uri:        "bolt://graph.example",
			wantScheme: "bolt", wantHost: "graph.example", wantDatabase: "fakedb",
		},
		{
			name:         "routing scheme",
			uri:          "neo4j://graph.example:7687",
			wantErr:      true,
			wantContains: []string{"routing"},
		},
		{
			name:         "routing scheme with TLS",
			uri:          "neo4j+s://graph.example:7687",
			wantErr:      true,
			wantContains: []string{"routing"},
		},
		{
			name:         "routing scheme with self-signed trust",
			uri:          "neo4j+ssc://graph.example:7687",
			wantErr:      true,
			wantContains: []string{"routing"},
		},
		{
			name:         "unrelated scheme",
			uri:          "http://graph.example:7474",
			wantErr:      true,
			wantContains: []string{"unsupported scheme"},
		},
		{
			name:         "scheme-less address",
			uri:          "localhost:7687",
			wantErr:      true,
			wantContains: []string{"unsupported scheme"},
		},
		{
			name:         "address without a host",
			uri:          "bolt://",
			wantErr:      true,
			wantContains: []string{"no host"},
		},
		{
			name:         "embedded credentials",
			uri:          redactedURI,
			wantErr:      true,
			wantContains: []string{"embedded credentials"},
			wantNotIn:    []string{"hunter2", redactedURI, "db.internal"},
		},
		{
			name:         "password without a username",
			uri:          "bolt://localhost:7687",
			password:     "hunter2",
			wantErr:      true,
			wantContains: []string{"bolt.username is empty"},
			wantNotIn:    []string{"hunter2"},
		},
		{
			name:       "basic authentication",
			uri:        "bolt://localhost:7687",
			username:   "svc",
			password:   "hunter2",
			wantScheme: "bolt", wantHost: "localhost:7687", wantDatabase: "fakedb",
		},
		{
			name:         "explicit database name",
			uri:          "bolt://localhost:7687",
			database:     "custom",
			wantScheme:   "bolt",
			wantHost:     "localhost:7687",
			wantDatabase: "custom",
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()
			cfg := testConfig()
			cfg.URI = tc.uri
			cfg.Database = tc.database
			cfg.Username = tc.username
			cfg.Password = tc.password
			root, err := newRoot(cfg, readyDialect())
			if tc.wantErr {
				if err == nil {
					t.Fatalf("newRoot(%q) succeeded, want a rejection", tc.uri)
				}
				ge, ok := errors.AsType[*grapherr.Error](err)
				if !ok || ge.Kind != grapherr.KindValidation {
					t.Fatalf("rejection kind = %v, want validation: %v", err, err)
				}
				message := err.Error()
				for _, want := range tc.wantContains {
					if !strings.Contains(message, want) {
						t.Fatalf("rejection message %q does not mention %q", message, want)
					}
				}
				for _, forbidden := range tc.wantNotIn {
					if strings.Contains(message, forbidden) {
						t.Fatalf("rejection message leaks %q: %s", forbidden, message)
					}
				}
				return
			}
			if err != nil {
				t.Fatalf("newRoot(%q): %v", tc.uri, err)
			}
			if root.target.scheme != tc.wantScheme {
				t.Fatalf("scheme = %q, want %q", root.target.scheme, tc.wantScheme)
			}
			if root.target.host != tc.wantHost {
				t.Fatalf("host = %q, want %q", root.target.host, tc.wantHost)
			}
			if root.target.database != tc.wantDatabase {
				t.Fatalf("database = %q, want %q", root.target.database, tc.wantDatabase)
			}
			if root.target.basicAuth != (tc.username != "") {
				t.Fatalf("basicAuth = %v for username %q", root.target.basicAuth, tc.username)
			}
		})
	}
}

// TestBoltShutdownOrdering asserts the shutdown contract as an ordered event
// log: admission stops before the owned context is canceled, admitted work
// drains before the driver closes, and the driver closes exactly once.
func TestBoltShutdownOrdering(t *testing.T) {
	t.Parallel()
	h := newTestHarness(t, readyDialect())
	if err := h.root.EnsureReady(t.Context()); err != nil {
		t.Fatalf("EnsureReady: %v", err)
	}

	release := make(chan struct{})
	var releaseOnce sync.Once
	releaseNow := func() { releaseOnce.Do(func() { close(release) }) }
	// A failing assertion must not leave the admitted operation parked, or the
	// harness cleanup would block on the drain.
	defer releaseNow()

	entered := make(chan struct{})
	var enteredOnce sync.Once
	h.driver.script = func(context.Context, string) ([]map[string]any, error) {
		enteredOnce.Do(func() { close(entered) })
		h.log.add(evStatementBlocked)
		<-release
		h.log.add(evOpReleased)
		return nil, nil
	}

	opDone := make(chan error, 1)
	go func() {
		opDone <- h.root.withSession(t.Context(), "blocking-op", func(ctx context.Context, s sessionHandle) error {
			_, err := s.runStatement(ctx, "RETURN 1", nil)
			return err
		})
	}()
	<-entered

	h.driver.closeErr = errors.New("pool close reported a failure")
	closeDone := make(chan error, 1)
	go func() { closeDone <- h.root.Close() }()

	// The owned-context cancellation is the deterministic signal that Close
	// has stopped admission and canceled its context.
	<-h.root.shutdownCtx.Done()

	select {
	case err := <-closeDone:
		t.Fatalf("Close returned %v while an admitted operation still holds the drain", err)
	default:
	}
	if got := h.driver.closeCalls.Load(); got != 0 {
		t.Fatalf("driver close calls = %d while admitted work is in flight, want 0", got)
	}

	openedBeforeRejection := h.driver.sessionsOpened.Load()
	err := h.root.withSession(t.Context(), "rejected-op", func(context.Context, sessionHandle) error { return nil })
	h.log.add(evRejected)
	if err == nil {
		t.Fatal("a public call after Close stopped admission succeeded, want a rejection")
	}
	ge, ok := errors.AsType[*grapherr.Error](err)
	if !ok || ge.Kind != grapherr.KindCancelled || !errors.Is(err, grapherr.ErrShutdown) {
		t.Fatalf("post-close rejection = %v, want a canceled-kind error carrying the shutdown sentinel", err)
	}
	if got := h.driver.sessionsOpened.Load(); got != openedBeforeRejection {
		t.Fatalf("sessions opened after the rejection = %d, want %d: a rejected call must not open a session", got, openedBeforeRejection)
	}

	releaseNow()
	if err := <-opDone; err != nil {
		t.Fatalf("the admitted operation returned %v after release, want nil", err)
	}
	firstCloseErr := <-closeDone
	if !errors.Is(firstCloseErr, h.driver.closeErr) {
		t.Fatalf("Close returned %v, want the driver-close failure %v", firstCloseErr, h.driver.closeErr)
	}

	order := []string{
		evStatementBlocked,
		closeStageAdmissionStopped,
		closeStageContextCancelled,
		evRejected,
		evOpReleased,
		evSessionClosed,
		closeStageDrained,
		closeStageDriverClosed,
	}
	previous := -1
	for _, event := range order {
		at := h.log.position(event)
		if event == evSessionClosed {
			// The installation opened and closed its own session before this
			// operation began; the drained operation's session is the last one.
			at = h.log.lastPosition(event)
		}
		if at < 0 {
			t.Fatalf("event %q missing from the shutdown log %v", event, h.log.order())
		}
		if at <= previous {
			t.Fatalf("event %q at %d does not follow the previous event at %d: %v", event, at, previous, h.log.order())
		}
		previous = at
	}
	if got := h.driver.closeCalls.Load(); got != 1 {
		t.Fatalf("driver close calls = %d, want exactly 1", got)
	}

	if second := h.root.Close(); second != firstCloseErr {
		t.Fatalf("second Close = %v, want the stored first result %v", second, firstCloseErr)
	}
	if got := h.driver.closeCalls.Load(); got != 1 {
		t.Fatalf("driver close calls after the second Close = %d, want 1", got)
	}
}

// TestBoltStatementBound pins the per-statement bound through the session
// primitive: every statement a caller runs on the handle it was given is
// bounded by the smaller of the configured ceiling and the caller's remaining
// deadline, statements inside a write unit carry the same bound, a dead caller
// context is rejected before dispatch, and the dial gets its own bound.
func TestBoltStatementBound(t *testing.T) {
	t.Parallel()
	ceiling := testConfig().QueryTimeout

	// statementDeadline runs one statement through withSession and reports the
	// deadline the transport observed and how many statements reached it.
	statementDeadline := func(t *testing.T, caller context.Context) (time.Time, int) {
		t.Helper()
		h := newTestHarness(t, readyDialect())
		var (
			observed time.Time
			seen     int
		)
		h.driver.script = func(ctx context.Context, _ string) ([]map[string]any, error) {
			seen++
			deadline, ok := ctx.Deadline()
			if !ok {
				return nil, errors.New("the statement context carries no deadline")
			}
			observed = deadline
			return nil, nil
		}
		err := h.root.withSession(caller, "bounded-statement", func(ctx context.Context, s sessionHandle) error {
			_, err := s.runStatement(ctx, "RETURN 1", nil)
			return err
		})
		if err != nil {
			t.Fatalf("withSession: %v", err)
		}
		return observed, seen
	}

	t.Run("caller deadline shorter than the ceiling", func(t *testing.T) {
		t.Parallel()
		parent, cancel := context.WithTimeout(t.Context(), 2*time.Second)
		defer cancel()
		parentDeadline, ok := parent.Deadline()
		if !ok {
			t.Fatal("the test parent carries no deadline")
		}
		observed, seen := statementDeadline(t, parent)
		if seen != 1 {
			t.Fatalf("statements reaching the transport = %d, want 1", seen)
		}
		if !observed.Equal(parentDeadline) {
			t.Fatalf("statement deadline = %v, want the caller deadline %v", observed, parentDeadline)
		}
	})

	t.Run("caller without a deadline", func(t *testing.T) {
		t.Parallel()
		parent := t.Context()
		if _, ok := parent.Deadline(); ok {
			t.Fatal("the test parent must not carry a deadline")
		}
		observed, seen := statementDeadline(t, parent)
		if seen != 1 {
			t.Fatalf("statements reaching the transport = %d, want 1", seen)
		}
		remaining := time.Until(observed)
		if remaining > ceiling || remaining < ceiling-time.Second {
			t.Fatalf("statement bound = %v, want exactly the configured ceiling %v", remaining, ceiling)
		}
	})

	t.Run("caller with more remaining than the ceiling", func(t *testing.T) {
		t.Parallel()
		parent, cancel := context.WithTimeout(t.Context(), time.Hour)
		defer cancel()
		observed, seen := statementDeadline(t, parent)
		if seen != 1 {
			t.Fatalf("statements reaching the transport = %d, want 1", seen)
		}
		remaining := time.Until(observed)
		if remaining > ceiling || remaining < ceiling-time.Second {
			t.Fatalf("statement bound = %v, want the configured ceiling %v", remaining, ceiling)
		}
	})

	t.Run("write unit statements carry the ceiling", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, readyDialect())
		var (
			observed time.Time
			seen     int
		)
		h.driver.script = func(ctx context.Context, _ string) ([]map[string]any, error) {
			seen++
			deadline, ok := ctx.Deadline()
			if !ok {
				return nil, errors.New("the statement context carries no deadline")
			}
			observed = deadline
			return nil, nil
		}
		err := h.root.withWriteUnit(t.Context(), "bounded-write", func(ctx context.Context, tx txHandle) error {
			_, err := tx.runStatement(ctx, "CREATE (n:Entity)", nil)
			return err
		})
		if err != nil {
			t.Fatalf("withWriteUnit: %v", err)
		}
		if seen != 1 {
			t.Fatalf("statements reaching the transport = %d, want 1", seen)
		}
		remaining := time.Until(observed)
		if remaining > ceiling || remaining < ceiling-time.Second {
			t.Fatalf("write-unit statement bound = %v, want the configured ceiling %v", remaining, ceiling)
		}
	})

	t.Run("dead caller context rejects before dispatch", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, readyDialect())
		dead, cancel := context.WithCancel(t.Context())
		cancel()
		err := h.root.withSession(t.Context(), "pre-dispatch", func(context.Context, sessionHandle) error {
			return nil
		})
		if err != nil {
			t.Fatalf("withSession setup: %v", err)
		}
		err = h.root.withSession(t.Context(), "pre-dispatch-statement", func(_ context.Context, s sessionHandle) error {
			_, err := s.runStatement(dead, "RETURN 1", nil)
			return err
		})
		ge, ok := errors.AsType[*grapherr.Error](err)
		if !ok || ge.Kind != grapherr.KindCancelled {
			t.Fatalf("error = %v, want a canceled-kind rejection", err)
		}
		if got := h.driver.dispatches.Load(); got != 0 {
			t.Fatalf("statements dispatched = %d, want 0: a dead context is rejected before dispatch", got)
		}
	})

	t.Run("caller deadline bounds the dial", func(t *testing.T) {
		t.Parallel()
		h := newTestHarness(t, readyDialect())
		boundSeen := make(chan time.Duration, 1)
		h.root.connect = func(ctx context.Context, _ targetSpec) (driverHandle, error) {
			deadline, ok := ctx.Deadline()
			if !ok {
				boundSeen <- 0
			} else {
				boundSeen <- time.Until(deadline)
			}
			<-ctx.Done()
			return nil, ctx.Err()
		}

		// A caller deadline far shorter than connect_timeout but long enough to
		// survive goroutine scheduling: the dial must stop at the caller's bound.
		ctx, cancel := context.WithTimeout(t.Context(), 50*time.Millisecond)
		defer cancel()
		err := h.root.EnsureReady(ctx)
		ge, ok := errors.AsType[*grapherr.Error](err)
		if !ok || ge.Kind != grapherr.KindCancelled {
			t.Fatalf("error = %v, want a canceled-kind rejection at the caller bound", err)
		}
		if got := h.driver.sessionsOpened.Load(); got != 0 {
			t.Fatalf("sessions opened = %d, want 0: the dial failed before any session", got)
		}
		seen := <-boundSeen
		if seen <= 0 || seen > h.root.cfg.ConnectTimeout {
			t.Fatalf("dial bound = %v, want a positive bound no larger than connect_timeout %v", seen, h.root.cfg.ConnectTimeout)
		}
	})
}

// dialFake is the dial seam of the laziness test: it counts every invocation
// and always fails, so any connection attempt before the assertion point shows
// up as a counter change and a failed attempt never installs a handle.
type dialFake struct {
	calls atomic.Int32
}

func (d *dialFake) connect(context.Context, targetSpec) (driverHandle, error) {
	d.calls.Add(1)
	return nil, fmt.Errorf("the dial seam of this test always fails")
}

// sessionDatabaseDriver tracks the database each session it opens carries. A
// handle is bound to one database when the transport connects, and the
// production adapter hands that binding to the driver as the session's
// database option, so this is where a fake observes that option.
type sessionDatabaseDriver struct {
	*fakeDriver
	database string
	mu       sync.Mutex
	opened   []string
}

func (d *sessionDatabaseDriver) newSession(ctx context.Context) (sessionHandle, error) {
	session, err := d.fakeDriver.newSession(ctx)
	if err != nil {
		return nil, err
	}
	d.record()
	return session, nil
}

func (d *sessionDatabaseDriver) beginTx(ctx context.Context) (txHandle, error) {
	tx, err := d.fakeDriver.beginTx(ctx)
	if err != nil {
		return nil, err
	}
	d.record()
	return tx, nil
}

func (d *sessionDatabaseDriver) record() {
	d.mu.Lock()
	d.opened = append(d.opened, d.database)
	d.mu.Unlock()
}

// sessionDatabases returns the database recorded for every session opened.
func (d *sessionDatabaseDriver) sessionDatabases() []string {
	d.mu.Lock()
	defer d.mu.Unlock()
	return append([]string(nil), d.opened...)
}

// TestBoltConstructionIsLazy pins the negative control behind every
// construction claim: the provider constructors return without touching the
// network, the dial seam stays untouched until first use, first use reaches it
// exactly once, and an already-canceled caller is rejected before dispatch.
// The counter is the assertion.
func TestBoltConstructionIsLazy(t *testing.T) {
	t.Parallel()

	providers := []struct {
		name      string
		construct func(Config) (*Root, error)
	}{
		{name: "memgraph", construct: NewMemgraph},
		{name: "neo4j", construct: NewNeo4j},
	}

	for _, provider := range providers {
		t.Run(provider.name, func(t *testing.T) {
			t.Parallel()

			dial := &dialFake{}
			root, err := provider.construct(testConfig())
			if err != nil {
				t.Fatalf("construction: %v", err)
			}
			t.Cleanup(func() { _ = root.Close() })
			if root.driver != nil {
				t.Fatal("construction produced a driver handle: nothing may connect before first use")
			}
			if root.connect == nil {
				t.Fatal("construction installed no connection seam, so first use could never connect")
			}
			root.connect = dial.connect
			if got := dial.calls.Load(); got != 0 {
				t.Fatalf("dial seam invocations = %d before first use, want 0", got)
			}

			err = root.EnsureReady(t.Context())
			ge, ok := errors.AsType[*grapherr.Error](err)
			if !ok || ge.Kind != grapherr.KindReadiness {
				t.Fatalf("first use = %v, want the readiness failure a failed dial is recorded as", err)
			}
			if !strings.Contains(err.Error(), "connecting to") {
				t.Fatalf("first-use failure %q does not carry the dial failure", err)
			}
			if got := dial.calls.Load(); got != 1 {
				t.Fatalf("dial seam invocations = %d after first use, want exactly 1", got)
			}
			if root.driver != nil {
				t.Fatal("a failed dial installed a driver handle")
			}

			canceledDial := &dialFake{}
			canceledRoot, err := provider.construct(testConfig())
			if err != nil {
				t.Fatalf("construction: %v", err)
			}
			t.Cleanup(func() { _ = canceledRoot.Close() })
			canceledRoot.connect = canceledDial.connect

			ctx, cancel := context.WithCancel(t.Context())
			cancel()
			err = canceledRoot.EnsureReady(ctx)
			ge, ok = errors.AsType[*grapherr.Error](err)
			if !ok || ge.Kind != grapherr.KindCancelled {
				t.Fatalf("first use with a dead caller context = %v, want a canceled-kind rejection", err)
			}
			if got := canceledDial.calls.Load(); got != 0 {
				t.Fatalf("dial seam invocations = %d for a pre-canceled caller, want 0: nothing may be dispatched", got)
			}
			if got := canceledRoot.driver; got != nil {
				t.Fatal("a pre-canceled caller installed a driver handle")
			}
		})
	}
}

// TestBoltDatabaseResolution pins the resolved database name: an empty
// configuration resolves to the provider's own default, an explicit name is
// preserved, a control rune is rejected at construction, every connection
// attempt carries the resolved name, and no statement text carries it.
func TestBoltDatabaseResolution(t *testing.T) {
	t.Parallel()

	providers := []struct {
		name        string
		construct   func(Config) (*Root, error)
		dialect     schemaDialect
		wantDefault string
		catalog     func() statementScript
	}{
		{name: "memgraph", construct: NewMemgraph, dialect: memgraphDialect{}, wantDefault: "memgraph", catalog: memgraphCatalogServer},
		{name: "neo4j", construct: NewNeo4j, dialect: neo4jDialect{}, wantDefault: "neo4j", catalog: neo4jCatalogServer},
	}

	for _, provider := range providers {
		t.Run(provider.name, func(t *testing.T) {
			t.Parallel()

			if got := provider.dialect.defaultDatabase(); got != provider.wantDefault {
				t.Fatalf("default database = %q, want %q", got, provider.wantDefault)
			}

			resolutions := []struct {
				name       string
				configured string
				want       string
			}{
				{name: "empty name resolves to the provider default", configured: "", want: provider.wantDefault},
				{name: "explicit name is preserved", configured: "analytics", want: "analytics"},
			}
			for _, resolution := range resolutions {
				t.Run(resolution.name, func(t *testing.T) {
					t.Parallel()

					cfg := testConfig()
					cfg.Database = resolution.configured
					root, err := provider.construct(cfg)
					if err != nil {
						t.Fatalf("construction: %v", err)
					}
					t.Cleanup(func() { _ = root.Close() })
					if got := root.target.database; got != resolution.want {
						t.Fatalf("resolved database = %q, want %q", got, resolution.want)
					}

					driver := &fakeDriver{log: newEventLog()}
					driver.script = provider.catalog()
					var (
						seenMu   sync.Mutex
						received []string
						sessions *sessionDatabaseDriver
					)
					root.connect = func(_ context.Context, target targetSpec) (driverHandle, error) {
						seenMu.Lock()
						received = append(received, target.database)
						sessions = &sessionDatabaseDriver{fakeDriver: driver, database: target.database}
						seenMu.Unlock()
						return sessions, nil
					}

					if err := root.EnsureReady(t.Context()); err != nil {
						t.Fatalf("EnsureReady: %v", err)
					}
					if err := root.withSession(t.Context(), "database-probe", func(context.Context, sessionHandle) error {
						return nil
					}); err != nil {
						t.Fatalf("withSession: %v", err)
					}

					seenMu.Lock()
					defer seenMu.Unlock()
					if len(received) == 0 {
						t.Fatal("no connection attempt was made, so the resolved name never reached the transport")
					}
					for _, database := range received {
						if database != resolution.want {
							t.Fatalf("the connection received database %q, want the resolved %q", database, resolution.want)
						}
					}
					if sessions == nil {
						t.Fatal("no session-tracking handle was installed")
					}
					opened := sessions.sessionDatabases()
					if len(opened) == 0 {
						t.Fatal("no session was opened, so the session option is unproven")
					}
					for _, database := range opened {
						if database != resolution.want {
							t.Fatalf("a session was opened against database %q, want the resolved %q", database, resolution.want)
						}
					}
				})
			}

			t.Run("control rune is rejected at construction", func(t *testing.T) {
				t.Parallel()
				cfg := testConfig()
				cfg.Database = "analytics\x00shadow"
				root, err := provider.construct(cfg)
				if root != nil || err == nil {
					t.Fatalf("construction accepted a database name with a control rune: root=%v err=%v", root, err)
				}
				ge, ok := errors.AsType[*grapherr.Error](err)
				if !ok || ge.Kind != grapherr.KindValidation {
					t.Fatalf("rejection = %v, want a validation-kind failure", err)
				}
				if strings.Contains(err.Error(), "analytics\x00shadow") {
					t.Fatalf("rejection echoes the raw name: %q", err)
				}
			})

			t.Run("no statement text carries a database name", func(t *testing.T) {
				t.Parallel()
				for _, database := range []string{provider.wantDefault, "analytics"} {
					for _, statement := range provider.dialect.plan(VectorSettings{Dimension: 1024, Metric: metricCosine}) {
						if strings.Contains(statement.Cypher, database) {
							t.Fatalf("statement %q carries the database name %q: names travel as session options only", statement.Cypher, database)
						}
					}
				}
			})
		})
	}
}
