package conformance

import (
	"context"
	"crypto/sha256"
	"errors"
	"fmt"
	"net"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/neo4j/neo4j-go-driver/v5/neo4j"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/embedders"
	"github.com/hornwind/tg-harness/internal/ai/graphwire"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
)

// Shared plumbing for the per-gate matrix files: the target loop that
// records one outcome row per provider, a scripted runtime for tests that
// need their own configuration, group naming and cleanup, and the
// observation-client counters the failure and isolation gates rely on.

// runTargetGate runs body for every provider the case's stage and scope select
// and records exactly one row per provider from the case key. The stage check
// happens before the targets are resolved, so an unselected stage costs no
// server work and no skip. The first case of a (provider, stage) pair recreates
// the fixture footprint before the body runs.
func runTargetGate(t *testing.T, key string, body func(t *testing.T, tgt target)) {
	t.Helper()
	entry, ok := caseByKey(key)
	if !ok {
		t.Fatalf("case key %q has no manifest entry; every recorded row must name a case key from the manifest", key)
	}
	sel, err := stageSelectionFromEnv()
	if err != nil {
		t.Fatalf("%v", err)
	}
	if !sel.includes(entry.Stage) {
		t.Logf("case %s belongs to the %s stage, which the %s stage selection does not run; nothing is recorded",
			key, entry.Stage, sel)
		return
	}
	representative, err := representativeProvider()
	if err != nil {
		t.Fatalf("%v", err)
	}
	for _, tgt := range matrixTargets(t) {
		if !scopeCovers(entry.Scope, tgt.provider, representative) {
			t.Logf("case %s has scope %s, which does not cover provider %s with the Bolt representative %s; it records no row",
				key, entry.Scope, tgt.provider, representative)
			continue
		}
		t.Run(tgt.provider, func(t *testing.T) {
			ticket := gateTicket{target: tgt, entry: entry}
			t.Cleanup(func() { ticket.close(t) })
			prepareProviderRun(t, tgt, entry.Stage)
			body(t, tgt)
		})
	}
}

// runEnvGate is runTargetGate for gates that need the production stack
// constructed for every provider.
func runEnvGate(t *testing.T, key string, body func(t *testing.T, env *matrixEnv)) {
	t.Helper()
	runTargetGate(t, key, func(t *testing.T, tgt target) {
		body(t, newMatrixEnv(t, tgt))
	})
}

// gateTicket records one provider's outcome for one manifest case.
type gateTicket struct {
	target target
	entry  caseEntry
	detail string
}

// close writes the ticket's row. It runs from a cleanup, so the test's final
// state is what gets recorded: a cleanup registered later by the body, such as
// the environment teardown, still reaches the row.
func (g gateTicket) close(t *testing.T) {
	t.Helper()
	outcome := outcomePassed
	switch {
	case t.Skipped():
		// A skipped case ran, so it must not be recorded as a pass: the
		// accounting distinguishes "ran and skipped" from "never ran".
		outcome = outcomeSkipped
	case t.Failed():
		outcome = outcomeFailed
	}
	recordCase(t, g.target, g.entry.Key, outcome, g.detail)
}

// runtimeParts is the model, embedder and pool a test needs when it builds
// the production stack with its own configuration. The registry names are
// unique per runtime because the backend registry is a singleton.
type runtimeParts struct {
	model        *scriptedModel
	backendName  string
	embedderName string
	embedders    *embedders.Registry
	pool         *agentpool.AgentPool
}

// newScriptedRuntime builds a fresh set of factory dependencies. The
// scripted model serves the shared corpus answers, so no inference leaves
// the host.
func newScriptedRuntime(t *testing.T) *runtimeParts {
	t.Helper()
	model := newScriptedModel(t, corpusGenerationResponses())
	fixture := newFixtureEmbedder(t)
	backendName := registerScriptedBackend(t, model)
	embedderName := fmt.Sprintf("conformance-fixture-%d", registrySeq.Add(1))
	pool := agentpool.New()
	t.Cleanup(pool.StopAndWait)
	return &runtimeParts{
		model:        model,
		backendName:  backendName,
		embedderName: embedderName,
		embedders:    registerFixtureEmbedder(t, fixture, embedderName),
		pool:         pool,
	}
}

// build constructs the production stack through the factory with this
// runtime's dependencies.
func (rt *runtimeParts) build(t *testing.T, cfg *config.Config) (*graphmemory.GraphMemory, graphwire.StorageTarget, error) {
	t.Helper()
	return graphwire.BuildGraphMemory(graphwire.ConstructParams{
		Config:    cfg,
		Registry:  core.GetBackendRegistry(),
		Pool:      rt.pool,
		Embedders: rt.embedders,
	})
}

// configForTarget renders the fixture configuration for one provider
// pointed at an arbitrary endpoint. Tests use it to aim the selected
// provider at a dead address, a stalled listener or a fault proxy.
func configForTarget(tgt target, rt *runtimeParts, endpoint string) *config.Config {
	cfg := fixtureConfig(tgt, rt.backendName, rt.embedderName)
	if tgt.provider == providerFalkorDB {
		cfg.GraphMemory.Addr = endpoint
		return cfg
	}
	cfg.GraphMemory.Bolt.URI = endpoint
	return cfg
}

// deadEndpoint is an address nothing listens on: the connection is refused
// immediately, which is what proves the selected provider is the one that
// answers and that no fallback provider exists.
func deadEndpoint(tgt target) string {
	if tgt.provider == providerFalkorDB {
		return "127.0.0.1:1"
	}
	return "bolt://127.0.0.1:1"
}

// testGroup derives a valid, per-test group ID from the test name, so two
// tests never share a partition even when they run against the same server.
func testGroup(t *testing.T, suffix string) string {
	t.Helper()
	builder := strings.Builder{}
	for _, r := range strings.ToLower(t.Name()) {
		if (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9') {
			builder.WriteRune(r)
		}
	}
	name := builder.String()
	if len(name) > 32 {
		name = name[:32]
	}
	return fmt.Sprintf("%s%s", name, suffix)
}

// falkorGroupKey renders the graph key a group routes to on FalkorDB: the
// unset and reserved groups share the default key, every other value is
// its own key.
func falkorGroupKey(group string) string {
	if group == "" || group == corpusReservedPartition {
		return falkorDefaultGraphKey
	}
	return group
}

// queryValues runs one read on the observation connection and returns the
// first value of every returned row.
func (o *observationClient) queryValues(t *testing.T, group, query string, params map[string]any) []any {
	t.Helper()
	if o.graphs != nil {
		result, err := o.graphs.SelectGraph(falkorGroupKey(group)).Query(query, params, nil)
		if err != nil {
			t.Fatalf("the FalkorDB observation query on %q failed: %v", group, err)
		}
		values := make([]any, 0, 4)
		for result.Next() {
			record := result.Record()
			if len(record.Values()) > 0 {
				values = append(values, record.Values()[0])
			}
		}
		return values
	}
	result, err := o.runCypher(t, query, params)
	if err != nil {
		t.Fatalf("the %s observation query on %q failed: %v", o.provider, group, err)
	}
	values := make([]any, 0, len(result.Records))
	for _, record := range result.Records {
		if len(record.Values) > 0 {
			values = append(values, record.Values[0])
		}
	}
	return values
}

// nodeUUID derives a stable UUID from an endpoint name. AddTriplet resolves
// an endpoint by looking its UUID up first, and the adapters reject an empty
// UUID element before any write, so every caller must supply a real identity.
// Deriving it from the name keeps one name on one identity across calls,
// groups and tests without a shared counter.
func nodeUUID(name string) string {
	sum := sha256.Sum256([]byte(name))
	sum[6] = (sum[6] & 0x0f) | 0x40
	sum[8] = (sum[8] & 0x3f) | 0x80
	return fmt.Sprintf("%x-%x-%x-%x-%x", sum[0:4], sum[4:6], sum[6:8], sum[8:10], sum[10:16])
}

// observationContext is the context every observation statement uses. It
// must never be the test's own context: cleanup functions run after that
// context is canceled, so a reset or purge that reused it would fail with
// "context canceled" and fail an otherwise green test.
func observationContext() (context.Context, context.CancelFunc) {
	return context.WithTimeout(context.Background(), 30*time.Second)
}

// runCypher executes one statement on the Bolt observation connection.
func (o *observationClient) runCypher(t *testing.T, query string, params map[string]any) (*neo4j.EagerResult, error) {
	t.Helper()
	ctx, cancel := observationContext()
	defer cancel()
	return neo4j.ExecuteQuery[*neo4j.EagerResult](ctx, o.driver, query, params,
		neo4j.EagerResultTransformer, neo4j.ExecuteQueryWithDatabase(o.database))
}

// countNodesInGroup reports how many nodes the server holds in one
// partition, observed on the second connection.
func (o *observationClient) countNodesInGroup(t *testing.T, group string) int64 {
	t.Helper()
	return o.countScalar(t, group, "MATCH (n) WHERE n.group_id = $group RETURN count(n)", map[string]any{"group": group})
}

// countEdgesInGroup reports how many relationships the server holds in one
// partition.
func (o *observationClient) countEdgesInGroup(t *testing.T, group string) int64 {
	t.Helper()
	return o.countScalar(t, group, "MATCH ()-[r]->() WHERE r.group_id = $group RETURN count(r)", map[string]any{"group": group})
}

// countNodesNamed reports how many nodes in one partition carry a name.
func (o *observationClient) countNodesNamed(t *testing.T, group, name string) int64 {
	t.Helper()
	return o.countScalar(t, group,
		"MATCH (n) WHERE n.group_id = $group AND n.name = $name RETURN count(n)",
		map[string]any{"group": group, "name": name})
}

// derivedFactRecordLabel is the single label of the derived node a provider
// uses as the substrate for fact-text search. It is private to the adapter,
// so the harness names it once here and the seeding path uses the same value.
const derivedFactRecordLabel = "GraphMemoryFact"

// domainNodeLabels are the reserved domain node kinds. A derived record
// carries only its own label, so counting these kinds excludes it by
// construction instead of by subtraction.
var domainNodeLabels = []string{"Entity", "Episodic", "Community", "Saga"}

// countDomainNodesInGroup reports how many domain nodes one partition holds.
// Derived fact records are not domain nodes: they are native-index substrates
// and must never be counted as entities, episodes, communities or sagas.
func (o *observationClient) countDomainNodesInGroup(t *testing.T, group string) int64 {
	t.Helper()
	predicate := make([]string, len(domainNodeLabels))
	for i, label := range domainNodeLabels {
		predicate[i] = fmt.Sprintf("n:%s", label)
	}
	query := fmt.Sprintf("MATCH (n) WHERE n.group_id = $group AND (%s) RETURN count(n)", strings.Join(predicate, " OR "))
	return o.countScalar(t, group, query, map[string]any{"group": group})
}

// countScalar runs one read-only aggregate on the observation connection
// and returns its single integer value. Observation bypasses the system
// under test; it never produces an expectation, only a measurement.
func (o *observationClient) countScalar(t *testing.T, group, query string, params map[string]any) int64 {
	t.Helper()
	values := o.queryValues(t, group, query, params)
	if len(values) != 1 {
		t.Fatalf("the observation query on %s returned %d rows, want one scalar: %s", o.provider, len(values), query)
	}
	switch v := values[0].(type) {
	case int64:
		return v
	case int:
		return int64(v)
	case float64:
		return int64(v)
	default:
		t.Fatalf("the observation query on %s returned %T, want an integer count", o.provider, values[0])
		return 0
	}
}

// execWrite runs one operator-shaped mutation on the observation
// connection. Tests use it to stand in for the operator-owned restore and
// backfill steps the runbook assigns to human tooling.
func (o *observationClient) execWrite(t *testing.T, group, query string, params map[string]any) {
	t.Helper()
	if o.graphs != nil {
		if _, err := o.graphs.SelectGraph(falkorGroupKey(group)).Query(query, params, nil); err != nil {
			t.Fatalf("the FalkorDB operator statement on %q failed: %v", group, err)
		}
		return
	}
	if _, err := o.runCypher(t, query, params); err != nil {
		t.Fatalf("the %s operator statement on %q failed: %v", o.provider, group, err)
	}
}

// purgeGroup removes every row this test could have created in one
// partition and verifies the partition is empty.
func (o *observationClient) purgeGroup(t *testing.T, groups ...string) {
	t.Helper()
	if o.graphs != nil {
		for _, group := range groups {
			_ = o.graphs.SelectGraph(falkorGroupKey(group)).Delete()
		}
		return
	}
	for _, group := range groups {
		if _, err := o.runCypher(t,
			"MATCH (n) WHERE n.group_id = $group DETACH DELETE n",
			map[string]any{"group": group}); err != nil {
			t.Fatalf("purging the %q partition on the %s server failed: %v", group, o.provider, err)
		}
		if remaining := o.countNodesInGroup(t, group); remaining != 0 {
			t.Errorf("the %q partition on the %s server still holds %d nodes after the purge", group, o.provider, remaining)
		}
	}
}

// purgeGroupOnCleanup schedules a partition purge. The environment's own
// cleanup was registered first, so this purge runs while the stack and the
// observation connection are still open.
func (o *observationClient) purgeGroupOnCleanup(t *testing.T, groups ...string) {
	t.Helper()
	t.Cleanup(func() { o.purgeGroup(t, groups...) })
}

// indexCatalogStatement returns the catalog statement a provider exposes and
// whether the provider has a comparable cross-partition inventory at all.
// FalkorDB keeps one index set per graph key, so no cross-group comparison is
// meaningful there.
func indexCatalogStatement(provider string) (string, bool) {
	switch provider {
	case providerMemgraph:
		return "SHOW INDEX INFO", true
	case providerNeo4j:
		return "SHOW INDEXES YIELD name RETURN name", true
	default:
		return "", false
	}
}

// indexCatalogRows reads the provider's index catalog on a session statement
// and returns its raw rows. The managed-transaction helper cannot be used
// because one provider refuses storage-information queries inside an explicit
// transaction. The result is drained fully, and the session is always closed
// under a context that is still live.
func (o *observationClient) indexCatalogRows(t *testing.T) []*neo4j.Record {
	t.Helper()
	query, ok := indexCatalogStatement(o.provider)
	if !ok {
		t.Fatalf("the %s provider exposes no comparable index catalog", o.provider)
	}
	ctx, cancel := observationContext()
	defer cancel()
	closeCtx, closeCancel := observationContext()
	defer closeCancel()
	session := o.driver.NewSession(ctx, neo4j.SessionConfig{DatabaseName: o.database})
	defer func() {
		if err := session.Close(closeCtx); err != nil {
			t.Errorf("closing the %s index-catalog session failed: %v", o.provider, err)
		}
	}()
	result, err := session.Run(ctx, query, nil)
	if err != nil {
		t.Fatalf("reading the %s index inventory failed: %v", o.provider, err)
	}
	var rows []*neo4j.Record
	for result.Next(ctx) {
		rows = append(rows, result.Record())
	}
	if err := result.Err(); err != nil {
		t.Fatalf("draining the %s index inventory failed: %v", o.provider, err)
	}
	if _, err := result.Consume(closeCtx); err != nil {
		t.Fatalf("consuming the %s index inventory failed: %v", o.provider, err)
	}
	return rows
}

// indexCatalogNames returns the rendered catalog type text of every row that
// carries one. On Memgraph the type text names the index in the form
// "label_text (name: <index>)"; rows without a string index-type value are
// skipped because they cannot satisfy any plan entry.
func (o *observationClient) indexCatalogNames(t *testing.T) []string {
	t.Helper()
	rows := o.indexCatalogRows(t)
	names := make([]string, 0, len(rows))
	for _, row := range rows {
		text, ok := row.AsMap()["index type"].(string)
		if !ok {
			continue
		}
		names = append(names, text)
	}
	return names
}

// indexCount reports the number of indexes the Bolt server exposes, or -1
// when the provider has no comparable inventory (FalkorDB keeps one index
// set per graph key, so a cross-group comparison is not meaningful).
func (o *observationClient) indexCount(t *testing.T) int {
	t.Helper()
	if o.graphs != nil {
		return -1
	}
	return len(o.indexCatalogRows(t))
}

// countingListener accepts connections and counts them, so a test can prove
// that construction performed no network work.
type countingListener struct {
	listener net.Listener
	hits     atomic.Int64
	done     chan struct{}
}

func startCountingListener(t *testing.T) *countingListener {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("starting the counting listener failed: %v", err)
	}
	counter := &countingListener{listener: listener, done: make(chan struct{})}
	go func() {
		defer close(counter.done)
		for {
			conn, acceptErr := listener.Accept()
			if acceptErr != nil {
				return
			}
			counter.hits.Add(1)
			_ = conn.Close()
		}
	}()
	t.Cleanup(func() {
		_ = listener.Close()
		<-counter.done
	})
	return counter
}

// Addr is the loopback address a configuration should point at.
func (c *countingListener) Addr() string { return c.listener.Addr().String() }

// Accepted reports how many connections arrived.
func (c *countingListener) Accepted() int { return int(c.hits.Load()) }

// stalledListener accepts connections and never answers, so a client that
// relies on its configured connection timeout must give up on its own.
type stalledListener struct {
	listener net.Listener
	mu       sync.Mutex
	conns    []net.Conn
	done     chan struct{}
}

func startStalledListener(t *testing.T) *stalledListener {
	t.Helper()
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("starting the stalled listener failed: %v", err)
	}
	stalled := &stalledListener{listener: listener, done: make(chan struct{})}
	go func() {
		defer close(stalled.done)
		for {
			conn, acceptErr := listener.Accept()
			if acceptErr != nil {
				return
			}
			stalled.mu.Lock()
			stalled.conns = append(stalled.conns, conn)
			stalled.mu.Unlock()
		}
	}()
	t.Cleanup(func() {
		_ = listener.Close()
		<-stalled.done
		stalled.mu.Lock()
		for _, conn := range stalled.conns {
			_ = conn.Close()
		}
		stalled.mu.Unlock()
	})
	return stalled
}

// Addr is the loopback address a configuration should point at.
func (s *stalledListener) Addr() string { return s.listener.Addr().String() }

// endpointForListener renders a listener address in the provider's
// endpoint form.
func endpointForListener(tgt target, addr string) string {
	if tgt.provider == providerFalkorDB {
		return addr
	}
	return fmt.Sprintf("bolt://%s", addr)
}

// emptyFilter is a read that touches the selected backend without writing.
func emptyFilter(group string) graphmemory.EpisodeFilter {
	end := corpusHarborReferenceTime
	return graphmemory.EpisodeFilter{EndTime: &end, GroupIDs: []string{group}}
}

// firstRead is the readiness-forcing read every construction gate uses.
func firstRead(t *testing.T, gm *graphmemory.GraphMemory, group string) []models.EpisodicNode {
	t.Helper()
	episodes, err := gm.RetrieveEpisodes(t.Context(), emptyFilter(group))
	if err != nil {
		t.Fatalf("the first read on %q failed, so the selected backend never became ready: %v", group, err)
	}
	return episodes
}

// TestAC01_ConstructionPerProvider proves every provider constructs through
// the production factory and answers a real request on the partition the
// fixture configuration selects.
func TestAC01_ConstructionPerProvider(t *testing.T) {
	runEnvGate(t, caseAC01ConstructionPerProvider, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "c")
		env.observer.purgeGroupOnCleanup(t, group)

		episodes := firstRead(t, env.gm, group)
		if len(episodes) != 0 {
			t.Fatalf("a partition with no ingested episode returned %d episodes", len(episodes))
		}
	})
}

// TestAC01_NoFallbackOnUnavailable proves an unavailable selected backend
// fails explicitly and never degrades into another provider, and that an
// unsupported provider name is rejected before any construction.
func TestAC01_NoFallbackOnUnavailable(t *testing.T) {
	runTargetGate(t, caseAC01NoFallbackOnUnavailable, func(t *testing.T, tgt target) {
		rt := newScriptedRuntime(t)
		cfg := configForTarget(tgt, rt, deadEndpoint(tgt))
		cfg.GraphMemory.ConnectTimeout = "500ms"
		cfg.GraphMemory.QueryTimeout = "500ms"

		gm, identity, err := rt.build(t, cfg)
		if err == nil {
			t.Cleanup(func() {
				if closeErr := gm.Close(); closeErr != nil {
					t.Errorf("closing the failed-backend stack reported: %v", closeErr)
				}
			})
			if identity.Provider != tgt.provider {
				t.Fatalf("the factory reported provider %q for a %q configuration; no fallback provider may be selected", identity.Provider, tgt.provider)
			}
			_, readErr := gm.RetrieveEpisodes(t.Context(), emptyFilter(testGroup(t, "d")))
			if readErr == nil {
				t.Fatalf("the %s stack read through an address nothing listens on; construction or readiness silently reached another endpoint", tgt.provider)
			}
			kind, classified := graphErrorKind(readErr)
			if !classified {
				t.Errorf("the dead-endpoint failure on %s is not classified: %v", tgt.provider, readErr)
			} else if kind != grapherr.KindTransport && kind != grapherr.KindQuery && kind != grapherr.KindReadiness {
				t.Errorf("the dead-endpoint failure on %s is classified %v, want a connection-facing kind: %v", tgt.provider, kind, readErr)
			}
		} else {
			if gm != nil || identity != (graphwire.StorageTarget{}) {
				t.Fatalf("a failed construction returned a partial stack: gm=%v identity=%+v", gm != nil, identity)
			}
			if !strings.Contains(err.Error(), tgt.provider) {
				t.Errorf("the construction failure does not name the selected provider %q: %v", tgt.provider, err)
			}
		}

		unknown := configForTarget(tgt, rt, tgt.endpoint)
		unknown.GraphMemory.DatabaseBackend = "inmemory"
		unsupported, _, err := rt.build(t, unknown)
		if err == nil {
			_ = unsupported.Close()
			t.Fatalf("the factory accepted the unsupported provider name %q", "inmemory")
		}
		if !strings.Contains(err.Error(), "not a supported provider") {
			t.Errorf("the unsupported-provider failure is not actionable: %v", err)
		}
	})
}

// TestAC01_DisabledCreatesNothing proves a disabled section constructs
// nothing and performs no network work, whatever address it carries.
func TestAC01_DisabledCreatesNothing(t *testing.T) {
	runTargetGate(t, caseAC01DisabledCreatesNothing, func(t *testing.T, tgt target) {
		rt := newScriptedRuntime(t)
		listener := startCountingListener(t)

		for _, endpoint := range []string{endpointForListener(tgt, listener.Addr()), deadEndpoint(tgt)} {
			cfg := configForTarget(tgt, rt, endpoint)
			cfg.GraphMemory.Enabled = false

			gm, identity, err := rt.build(t, cfg)
			if err == nil {
				_ = gm.Close()
				t.Fatalf("a disabled configuration constructed a %s stack; a disabled section must create nothing", tgt.provider)
			}
			if gm != nil || identity != (graphwire.StorageTarget{}) {
				t.Fatalf("a disabled construction returned a partial stack: gm=%v identity=%+v", gm != nil, identity)
			}
			if !strings.Contains(err.Error(), "enabled") {
				t.Errorf("the disabled-configuration failure does not name the enabling requirement: %v", err)
			}
		}

		if accepted := listener.Accepted(); accepted != 0 {
			t.Fatalf("a disabled configuration opened %d connection(s) to the configured endpoint; construction must perform no network work before the enabled gate", accepted)
		}
	})
}

// TestAC01_DeadlineBoundariesLive proves caller cancellation and an expired
// caller deadline stop a request, and that a server which accepts a socket
// and never answers cannot hold an operation forever.
func TestAC01_DeadlineBoundariesLive(t *testing.T) {
	runEnvGate(t, caseAC01DeadlineCallerCancel, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "dl")
		env.observer.purgeGroupOnCleanup(t, group)

		canceled, cancel := context.WithCancel(t.Context())
		cancel()
		if _, err := env.gm.RetrieveEpisodes(canceled, emptyFilter(group)); !errIs(err, context.Canceled) {
			t.Errorf("a canceled caller context was not honored on %s: %v", env.target.provider, err)
		}

		expired, cancelExpired := context.WithDeadline(t.Context(), time.Now().Add(-time.Second))
		defer cancelExpired()
		if _, err := env.gm.RetrieveEpisodes(expired, emptyFilter(group)); !errIs(err, context.DeadlineExceeded) {
			t.Errorf("an already-expired caller deadline was not honored on %s: %v", env.target.provider, err)
		}
	})

	runTargetGate(t, caseAC01DeadlineConnectBound, func(t *testing.T, tgt target) {
		rt := newScriptedRuntime(t)
		stalled := startStalledListener(t)
		cfg := configForTarget(tgt, rt, endpointForListener(tgt, stalled.Addr()))
		cfg.GraphMemory.ConnectTimeout = "500ms"
		cfg.GraphMemory.ReadTimeout = "500ms"
		cfg.GraphMemory.WriteTimeout = "500ms"
		cfg.GraphMemory.QueryTimeout = "500ms"

		buildStarted := time.Now()
		gm, _, err := rt.build(t, cfg)
		buildElapsed := time.Since(buildStarted)
		if buildElapsed > 10*time.Second {
			t.Fatalf("constructing the %s stack against a stalled endpoint took %v; a configured connect timeout must bound the attempt whether it succeeds or fails", tgt.provider, buildElapsed)
		}
		if err != nil {
			// A factory that dials eagerly may fail here; that is still a
			// bounded connection attempt, which is the property under test.
			return
		}
		t.Cleanup(func() { _ = gm.Close() })

		started := time.Now()
		_, err = gm.RetrieveEpisodes(t.Context(), emptyFilter(testGroup(t, "st")))
		elapsed := time.Since(started)
		if err == nil {
			t.Fatalf("the %s stack completed a read against a listener that never answers", tgt.provider)
		}
		if elapsed > 10*time.Second {
			t.Fatalf("the %s connection attempt against a stalled endpoint took %v; a configured connect timeout must bound it", tgt.provider, elapsed)
		}
	})
}

// TestAC02_ConcurrentFirstUse proves a burst of concurrent first calls
// converges on one readiness path and all of them succeed.
func TestAC02_ConcurrentFirstUse(t *testing.T) {
	runEnvGate(t, caseAC02ConcurrentFirstUse, func(t *testing.T, env *matrixEnv) {
		const callers = 8
		group := testGroup(t, "burst")
		env.observer.purgeGroupOnCleanup(t, group)

		var wg sync.WaitGroup
		errs := make([]error, callers)
		start := make(chan struct{})
		for i := range callers {
			wg.Go(func() {
				<-start
				_, errs[i] = env.gm.RetrieveEpisodes(t.Context(), emptyFilter(group))
			})
		}
		close(start)
		wg.Wait()

		for i, err := range errs {
			if err != nil {
				t.Errorf("concurrent first call %d on %s failed: %v", i, env.target.provider, err)
			}
		}
	})
}

// TestAC02_RestartCancelClose proves a clean close refuses later calls as a
// shutdown rather than hanging, close is idempotent, and a fresh
// construction over the same target works afterwards.
func TestAC02_RestartCancelClose(t *testing.T) {
	runEnvGate(t, caseAC02RestartCancelClose, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "life")
		env.observer.purgeGroupOnCleanup(t, group)
		firstRead(t, env.gm, group)

		if err := env.gm.Close(); err != nil {
			t.Fatalf("closing the %s stack failed: %v", env.target.provider, err)
		}
		if err := env.gm.Close(); err != nil {
			t.Errorf("closing the %s stack twice reported %v; close must be idempotent", env.target.provider, err)
		}
		_, err := env.gm.RetrieveEpisodes(t.Context(), emptyFilter(group))
		if err == nil {
			t.Fatalf("a closed %s stack served a read", env.target.provider)
		}
		if !errors.Is(err, grapherr.ErrShutdown) && !errors.Is(err, context.Canceled) {
			t.Errorf("the closed-stack refusal on %s does not identify shutdown: %v", env.target.provider, err)
		}

		restarted := newMatrixEnv(t, env.target)
		firstRead(t, restarted.gm, group)
	})
}

// TestAC02_WrongDimensionSchemaLive proves a dimension that disagrees with
// the configured embedder is rejected before anything is constructed, a
// malformed entity-type configuration is rejected, a wrong-width caller
// vector is refused on a live server, and none of those attempts drops
// existing data.
func TestAC02_WrongDimensionSchemaLive(t *testing.T) {
	runEnvGate(t, caseAC02WrongDimensionSchema, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "dim")
		env.observer.purgeGroupOnCleanup(t, group)
		before := env.observer.countNodesInGroup(t, group)

		writeTriplet(t, env, group, "dimension anchor", "stable keeper", "DIM_ANCHOR")
		if env.observer.countNodesInGroup(t, group) <= before {
			t.Fatalf("the anchor triplet did not reach the %s server", env.target.provider)
		}

		rt := newScriptedRuntime(t)
		mismatched := configForTarget(env.target, rt, env.target.endpoint)
		mismatched.GraphMemory.VectorDimension = corpusDimension + 1
		if gm, _, err := rt.build(t, mismatched); err == nil {
			_ = gm.Close()
			t.Fatalf("a configuration whose dimension disagrees with the embedder constructed a %s stack", env.target.provider)
		} else if !strings.Contains(err.Error(), "dimension mismatch") {
			t.Errorf("the dimension-mismatch failure is not actionable: %v", err)
		}

		duplicated := configForTarget(env.target, rt, env.target.endpoint)
		duplicated.GraphMemory.EntityTypes.Custom = []config.GraphMemoryEntityTypeConfig{corpusVesselType(), corpusVesselType()}
		if gm, _, err := rt.build(t, duplicated); err == nil {
			_ = gm.Close()
			t.Fatalf("a configuration naming one custom entity type twice constructed a %s stack", env.target.provider)
		} else if !strings.Contains(err.Error(), "more than once") {
			t.Errorf("the duplicate-entity-type failure is not actionable: %v", err)
		}

		// A caller-supplied vector of the wrong width must be refused before
		// it is stored; the anchor written above must survive the attempt.
		short := []float32{1, 0, 0}
		_, err := env.gm.AddTriplet(t.Context(),
			models.EntityNode{UUID: nodeUUID("wide source"), Name: "wide source", GroupID: group, NameEmbedding: short},
			models.EntityNode{UUID: nodeUUID("wide target"), Name: "wide target", GroupID: group},
			models.EntityEdge{GroupID: group, Name: "WIDE", Fact: "a vector of the wrong width",
				ValidAt: new(corpusHarborReferenceTime), FactEmbedding: short},
			nil)
		if err == nil {
			t.Fatalf("the %s adapter accepted a three-coordinate vector under a four-coordinate configuration", env.target.provider)
		}

		if kept := env.observer.countNodesNamed(t, group, "stable keeper"); kept != 1 {
			t.Fatalf("the anchor written before the rejected attempts is gone from the %s server: %d copies remain", env.target.provider, kept)
		}
	})
}

// TestAC02_SharedDDLPreservesGroups proves a second partition's first use
// neither removes nor duplicates the shared schema: on a Bolt provider the
// index inventory is unchanged and data in the first partition survives;
// on FalkorDB the per-key graph sets stay distinct.
func TestAC02_SharedDDLPreservesGroups(t *testing.T) {
	runEnvGate(t, caseAC02SharedDDLPreservesGroups, func(t *testing.T, env *matrixEnv) {
		alpha := testGroup(t, "ga")
		beta := testGroup(t, "gb")
		env.observer.purgeGroupOnCleanup(t, alpha, beta)

		writeTriplet(t, env, alpha, "shared ddl source", "shared ddl target", "SHARED_DDL")
		firstRead(t, env.gm, alpha)

		indexesBefore := env.observer.indexCount(t)
		firstRead(t, env.gm, beta)
		indexesAfter := env.observer.indexCount(t)

		if env.target.provider != providerFalkorDB {
			if indexesBefore <= 0 {
				t.Fatalf("the %s index inventory is empty before the second partition's first use; an empty inventory makes the shared-schema assertion vacuous", env.target.provider)
			}
			if indexesAfter != indexesBefore {
				t.Fatalf("the index inventory on %s changed from %d to %d when a second partition first used the store; shared schema must install once",
					env.target.provider, indexesBefore, indexesAfter)
			}
			if env.target.provider == providerMemgraph {
				names := env.observer.indexCatalogNames(t)
				for _, want := range []string{"ent_ft", "epi_ft", "com_ft", "fact_ft"} {
					if !slices.ContainsFunc(names, func(text string) bool { return strings.Contains(text, want) }) {
						t.Fatalf("the memgraph catalog does not name the %q text index: %v", want, names)
					}
				}
			}
		}
		if nodes := env.observer.countNodesNamed(t, alpha, "shared ddl target"); nodes != 1 {
			t.Fatalf("the first partition holds %d copies of its target on %s after the second partition's first use", nodes, env.target.provider)
		}
		if nodes := env.observer.countNodesInGroup(t, beta); nodes != 0 {
			t.Fatalf("the second partition holds %d nodes on %s after a read-only first use", nodes, env.target.provider)
		}
	})
}

// TestAC02_SeparateSessionVisibility proves a committed write is visible
// from a separate session on the same pinned server.
func TestAC02_SeparateSessionVisibility(t *testing.T) {
	runEnvGate(t, caseAC02SeparateSessionVisibility, func(t *testing.T, env *matrixEnv) {
		group := testGroup(t, "vis")
		env.observer.purgeGroupOnCleanup(t, group)

		writeTriplet(t, env, group, "visible source", "visible target", "VISIBLE")
		if nodes := env.observer.countDomainNodesInGroup(t, group); nodes != 2 {
			t.Fatalf("the observation session on %s sees %d domain nodes after one triplet, want exactly 2", env.target.provider, nodes)
		}
		// The derived record must still exist: the domain count excludes it,
		// and the total count proves the exclusion is not an absent write.
		if env.target.provider == providerMemgraph {
			if total := env.observer.countNodesInGroup(t, group); total != 3 {
				t.Fatalf("the memgraph server holds %d nodes after one triplet, want 3 including the derived fact record", total)
			}
		}
		// A real extra entity must still be counted: the exclusion is the
		// derived record's label, not a blanket decrement.
		env.observer.execWrite(t, group,
			"CREATE (:Entity {uuid: $uuid, group_id: $group, name: $name})",
			map[string]any{"uuid": nodeUUID("observer counter fixture"), "group": group, "name": "observer counter fixture"})
		if nodes := env.observer.countDomainNodesInGroup(t, group); nodes != 3 {
			t.Fatalf("the observer on %s counted %d domain nodes after a third entity was inserted, want 3", env.target.provider, nodes)
		}
		if edges := env.observer.countEdgesInGroup(t, group); edges < 1 {
			t.Fatalf("the observation session on %s sees %d relationships after one triplet, want at least 1", env.target.provider, edges)
		}
	})
}

// TestAC02_PerStatementTimeout proves the per-statement ceiling contract: a
// sub-millisecond ceiling is rejected because the wire carries whole
// milliseconds, a minimum ceiling is accepted, and a read under it either
// completes or fails as a classified error, never as a panic.
func TestAC02_PerStatementTimeout(t *testing.T) {
	runTargetGate(t, caseAC02PerStatementTimeout, func(t *testing.T, tgt target) {
		rt := newScriptedRuntime(t)

		tiny := configForTarget(tgt, rt, tgt.endpoint)
		tiny.GraphMemory.QueryTimeout = "500us"
		if gm, _, err := rt.build(t, tiny); err == nil {
			_ = gm.Close()
			t.Fatalf("a sub-millisecond query_timeout constructed a %s stack; the wire unit is whole milliseconds", tgt.provider)
		} else if !strings.Contains(err.Error(), "1ms") {
			t.Errorf("the sub-millisecond rejection on %s does not name the 1ms floor: %v", tgt.provider, err)
		}

		minimum := configForTarget(tgt, rt, tgt.endpoint)
		minimum.GraphMemory.QueryTimeout = "1ms"
		gm, _, err := rt.build(t, minimum)
		if err != nil {
			t.Fatalf("the minimum query_timeout was rejected on %s: %v", tgt.provider, err)
		}
		t.Cleanup(func() { _ = gm.Close() })

		group := testGroup(t, "ceil")
		if _, readErr := gm.RetrieveEpisodes(t.Context(), emptyFilter(group)); readErr != nil {
			if _, classified := graphErrorKind(readErr); !classified {
				t.Fatalf("a failed read under a minimum statement ceiling on %s is unclassified: %v", tgt.provider, readErr)
			}
		}
	})
}

// TestIndexCatalogStatementSelectsPerProvider proves the catalog read picks
// the statement each provider exposes and reports no comparable inventory for
// FalkorDB.
func TestIndexCatalogStatementSelectsPerProvider(t *testing.T) {
	tests := []struct {
		provider string
		want     string
		wantOK   bool
	}{
		{provider: providerMemgraph, want: "SHOW INDEX INFO", wantOK: true},
		{provider: providerNeo4j, want: "SHOW INDEXES YIELD name RETURN name", wantOK: true},
		{provider: providerFalkorDB, wantOK: false},
	}
	for _, tc := range tests {
		t.Run(tc.provider, func(t *testing.T) {
			got, ok := indexCatalogStatement(tc.provider)
			if ok != tc.wantOK || got != tc.want {
				t.Fatalf("indexCatalogStatement(%q) = (%q, %v), want (%q, %v)", tc.provider, got, ok, tc.want, tc.wantOK)
			}
		})
	}
}

// graphErrorKind reports the taxonomy kind of an engine failure.
func graphErrorKind(err error) (grapherr.Kind, bool) {
	if err == nil {
		return grapherr.KindQuery, false
	}
	classified, ok := errors.AsType[*grapherr.Error](err)
	if !ok {
		return grapherr.KindQuery, false
	}
	return classified.Kind, true
}

// errIs reports whether the failure chain carries target, including the
// classified wrappers the engine and the adapters apply.
func errIs(err, target error) bool {
	return err != nil && errors.Is(err, target)
}
