package bolt

import (
	"context"
	"fmt"
	"maps"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// Event names shared by the fake transport, the Close stage seam and the
// tests that assert ordering between them.
const (
	evConnect          = "connect"
	evStatementBlocked = "statement-blocked"
	evOpReleased       = "operation-released"
	evRejected         = "rejected-after-close"
	evSessionClosed    = "session-closed"
)

// eventLog records observations in the order they happen.
type eventLog struct {
	mu     sync.Mutex
	events []string
}

func newEventLog() *eventLog { return &eventLog{} }

func (l *eventLog) add(event string) {
	l.mu.Lock()
	l.events = append(l.events, event)
	l.mu.Unlock()
}

func (l *eventLog) order() []string {
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([]string(nil), l.events...)
}

// position reports the index of the first occurrence of event, or -1.
func (l *eventLog) position(event string) int {
	l.mu.Lock()
	defer l.mu.Unlock()
	for i, got := range l.events {
		if got == event {
			return i
		}
	}
	return -1
}

// lastPosition reports the index of the most recent occurrence of event, or -1.
func (l *eventLog) lastPosition(event string) int {
	l.mu.Lock()
	defer l.mu.Unlock()
	for i := len(l.events) - 1; i >= 0; i-- {
		if l.events[i] == event {
			return i
		}
	}
	return -1
}

// installProbe detects overlapping schema-install attempts and counts them.
type installProbe struct {
	mu        sync.Mutex
	installs  int
	active    int
	maxActive int
}

func (p *installProbe) start() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	p.installs++
	p.active++
	if p.active > p.maxActive {
		p.maxActive = p.active
	}
	return p.installs
}

func (p *installProbe) finish() {
	p.mu.Lock()
	p.active--
	p.mu.Unlock()
}

func (p *installProbe) snapshot() (installs, maxActive int) {
	p.mu.Lock()
	defer p.mu.Unlock()
	return p.installs, p.maxActive
}

// fakeDialect is a scripted schemaDialect: it owns no server vocabulary, so
// the shared engine is exercised without any provider literal.
type fakeDialect struct {
	database string

	// statements is the DDL plan handed to the engine.
	statements []ddlStatement
	// before is the introspection result of the first call, after of the
	// following ones, so a test can script "installed then visible".
	before []indexRecord
	after  []indexRecord
	// existsText holds the error substrings this dialect treats as its
	// documented already-exists condition.
	existsText []string
	// capabilityErr fails the capability stage of every attempt.
	capabilityErr error
	// onInstall runs inside every attempt right after it was recorded.
	onInstall func(ctx context.Context, install int)

	probe           installProbe
	introspectCalls atomic.Int32
}

func (d *fakeDialect) name() string                       { return "fake" }
func (d *fakeDialect) defaultDatabase() string            { return d.database }
func (d *fakeDialect) plan(VectorSettings) []ddlStatement { return d.statements }

// factProjection reports the baseline policy: the shared engine is exercised
// without any provider's derived records unless a test asks for them.
func (d *fakeDialect) factProjection() factProjection { return factProjection{} }

// validateConsistency has nothing to check for the scripted dialect.
func (d *fakeDialect) validateConsistency(context.Context, sessionHandle) error { return nil }

// postInstall is a no-op: the shared engine's barrier stage is provider-owned,
// and this dialect has no server to wait for.
func (d *fakeDialect) postInstall(context.Context, sessionHandle) error { return nil }

func (d *fakeDialect) alreadyExists(err error) bool {
	for _, text := range d.existsText {
		if strings.Contains(err.Error(), text) {
			return true
		}
	}
	return false
}

func (d *fakeDialect) checkCapabilities(ctx context.Context, _ sessionHandle) error {
	install := d.probe.start()
	defer d.probe.finish()
	if d.onInstall != nil {
		d.onInstall(ctx, install)
	}
	return d.capabilityErr
}

func (d *fakeDialect) introspect(ctx context.Context, _ sessionHandle) ([]indexRecord, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if d.introspectCalls.Add(1) == 1 {
		return d.before, nil
	}
	return d.after, nil
}

// statementScript answers one statement dispatch.
type statementScript func(ctx context.Context, cypher string) ([]map[string]any, error)

// fakeDriver is a session-tracking, scripted driver seam.
type fakeDriver struct {
	log    *eventLog
	script statementScript

	closeErr error

	sessionsOpened atomic.Int32
	sessionsClosed atomic.Int32
	dispatches     atomic.Int32
	violations     atomic.Int32
	closeCalls     atomic.Int32

	mu       sync.Mutex
	handles  []*fakeSession
	recorded []string
}

func (d *fakeDriver) open(ctx context.Context) (*fakeSession, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	sess := &fakeSession{driver: d}
	d.sessionsOpened.Add(1)
	d.mu.Lock()
	d.handles = append(d.handles, sess)
	d.mu.Unlock()
	return sess, nil
}

func (d *fakeDriver) newSession(ctx context.Context) (sessionHandle, error) {
	return d.open(ctx)
}

func (d *fakeDriver) beginTx(ctx context.Context) (txHandle, error) {
	sess, err := d.open(ctx)
	if err != nil {
		return nil, err
	}
	return &fakeTx{session: sess}, nil
}

func (d *fakeDriver) close(context.Context) error {
	d.closeCalls.Add(1)
	d.log.add(closeStageDriverClosed)
	return d.closeErr
}

// dispatchedStatements returns every statement text sent through any session,
// in dispatch order.
func (d *fakeDriver) dispatchedStatements() []string {
	d.mu.Lock()
	defer d.mu.Unlock()
	return append([]string(nil), d.recorded...)
}

// fakeSession flags concurrent use of one handle and enforces the never-drop
// rule the readiness path must uphold.
type fakeSession struct {
	driver *fakeDriver
	inUse  atomic.Bool
	closed atomic.Bool
}

func (s *fakeSession) runStatement(ctx context.Context, cypher string, _ map[string]any) ([]map[string]any, error) {
	if !s.inUse.CompareAndSwap(false, true) {
		s.driver.violations.Add(1)
		return nil, fmt.Errorf("fake session handle used concurrently")
	}
	defer s.inUse.Store(false)
	if s.closed.Load() {
		s.driver.violations.Add(1)
		return nil, fmt.Errorf("statement dispatched on a closed session")
	}
	if strings.Contains(strings.ToUpper(cypher), "DROP") {
		s.driver.violations.Add(1)
		return nil, fmt.Errorf("refusing a DROP statement: the readiness path never drops an index")
	}
	s.driver.dispatches.Add(1)
	s.driver.mu.Lock()
	s.driver.recorded = append(s.driver.recorded, cypher)
	s.driver.mu.Unlock()
	if s.driver.script == nil {
		return nil, nil
	}
	return s.driver.script(ctx, cypher)
}

func (s *fakeSession) close(context.Context) error {
	if s.closed.Swap(true) {
		s.driver.violations.Add(1)
		return fmt.Errorf("session closed twice")
	}
	s.driver.sessionsClosed.Add(1)
	s.driver.log.add(evSessionClosed)
	return nil
}

// fakeTx is one explicit transaction over a fake session.
type fakeTx struct {
	session   *fakeSession
	commits   atomic.Int32
	rollbacks atomic.Int32
	commitErr error
}

func (t *fakeTx) runStatement(ctx context.Context, cypher string, params map[string]any) ([]map[string]any, error) {
	return t.session.runStatement(ctx, cypher, params)
}

func (t *fakeTx) commit(context.Context) error {
	t.commits.Add(1)
	return t.commitErr
}

func (t *fakeTx) rollback(context.Context) error {
	t.rollbacks.Add(1)
	return nil
}

func (t *fakeTx) close(ctx context.Context) error {
	return t.session.close(ctx)
}

// testConfig is a valid transport configuration wired to no real server.
func testConfig() Config {
	return Config{
		URI:             "bolt://localhost:7687",
		VectorDimension: 1024,
		Metric:          metricCosine,
		ConnectTimeout:  2 * time.Second,
		QueryTimeout:    5 * time.Second,
	}
}

// readyDialect succeeds immediately with an empty index plan.
func readyDialect() *fakeDialect {
	return &fakeDialect{database: "fakedb"}
}

// mustRoot builds a root from config and dialect, failing the test on a
// construction error.
func mustRoot(t *testing.T, cfg Config, dialect schemaDialect) *Root {
	t.Helper()
	root, err := newRoot(cfg, dialect)
	if err != nil {
		t.Fatalf("newRoot: %v", err)
	}
	return root
}

// testHarness wires a root to the fake transport and logs every Close stage.
type testHarness struct {
	root    *Root
	dialect *fakeDialect
	driver  *fakeDriver
	log     *eventLog

	connectMu     sync.Mutex
	connectCalls  int
	connectTarget targetSpec
}

func newTestHarness(t *testing.T, dialect *fakeDialect) *testHarness {
	t.Helper()
	log := newEventLog()
	driver := &fakeDriver{log: log}
	h := &testHarness{
		root:    mustRoot(t, testConfig(), dialect),
		dialect: dialect,
		driver:  driver,
		log:     log,
	}
	h.root.connect = func(ctx context.Context, target targetSpec) (driverHandle, error) {
		h.connectMu.Lock()
		h.connectCalls++
		h.connectTarget = target
		h.connectMu.Unlock()
		log.add(evConnect)
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		return driver, nil
	}
	h.root.closeStage = log.add
	t.Cleanup(func() { _ = h.root.Close() })
	return h
}

// connects reports how often the dial seam ran.
func (h *testHarness) connects() int {
	h.connectMu.Lock()
	defer h.connectMu.Unlock()
	return h.connectCalls
}

// recordedState reads the readiness state under the root lock.
func recordedState(t *testing.T, root *Root) readinessState {
	t.Helper()
	root.mu.Lock()
	defer root.mu.Unlock()
	if root.readiness == nil {
		return stateUninitialized
	}
	return root.readiness.state
}

// recordedIndexes copies the per-index outcomes of the readiness record.
func recordedIndexes(t *testing.T, root *Root) map[string]indexState {
	t.Helper()
	root.mu.Lock()
	defer root.mu.Unlock()
	if root.readiness == nil {
		return nil
	}
	out := make(map[string]indexState, len(root.readiness.indexes))
	maps.Copy(out, root.readiness.indexes)
	return out
}

// coveredRecord builds one introspection row for the named index on the
// scripted label, whose attributes carry the given kinds.
func coveredRecord(name string, kinds map[string]indexKind, attrs ...string) indexRecord {
	record := indexRecord{
		name:       name,
		label:      scriptedLabel,
		entityType: scriptedEntityType,
		types:      map[string][]string{},
	}
	for _, attr := range attrs {
		record.types[attr] = []string{kinds[attr].String()}
	}
	return record
}
