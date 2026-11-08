package conformance

import (
	"encoding/json"
	"fmt"
	"net"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
)

// The live protocol has two obligations this file makes executable: at most
// one database server runs at any moment, and a provider run starts from a
// recreated fixture footprint whose generation instant reaches the stage
// summary.

// preflightDialTimeout bounds one isolation probe. A running server accepts
// within milliseconds; the timeout only decides how long a filtered address
// may stall the preflight.
const preflightDialTimeout = 2 * time.Second

// providerProbe is one server the run must not find running.
type providerProbe struct {
	provider string
	endpoint string
}

// providerProbes lists the endpoints of every provider outside the run's
// selection. A selected provider is never probed: its own server is expected.
// Each unselected provider contributes its configured endpoint and the
// default endpoint its compose profile publishes; the two collapse into one
// probe when they dial the same address.
func providerProbes(selected []string, getenv func(string) string) []providerProbe {
	probes := make([]providerProbe, 0, 2*len(providerGuards))
	seen := make(map[string]struct{}, cap(probes))
	for _, guard := range providerGuards {
		if slices.Contains(selected, guard.provider) {
			continue
		}
		for _, endpoint := range []string{getenv(guard.endpointVar), guard.defaultEndpoint} {
			if endpoint == "" {
				continue
			}
			probeTarget := target{endpoint: endpoint}
			addr, err := probeTarget.dialAddress()
			if err != nil {
				// An unaddressable configured endpoint cannot hide a server
				// on the default address; probing it verbatim fails the dial
				// and so passes the check.
				addr = endpoint
			}
			if _, duplicate := seen[addr]; duplicate {
				continue
			}
			seen[addr] = struct{}{}
			probes = append(probes, providerProbe{provider: guard.provider, endpoint: addr})
		}
	}
	return probes
}

// preflightEnabled reports whether this run has a live leg to protect. A
// plain go test with nothing configured must not fail because an unrelated
// server happens to be up; acceptance mode always has such a leg, and so does
// any selected provider with an endpoint configured.
func preflightEnabled(selected []string, getenv func(string) string, acceptance bool) bool {
	if acceptance {
		return true
	}
	for _, guard := range providerGuards {
		if slices.Contains(selected, guard.provider) && getenv(guard.endpointVar) != "" {
			return true
		}
	}
	return false
}

// preflightProviderIsolation dials every probe and returns a self-contained
// error for the first reachable one. dial returns nil when something accepted
// the connection.
func preflightProviderIsolation(dial func(addr string) error, probes []providerProbe) error {
	for _, probe := range probes {
		if err := dial(probe.endpoint); err != nil {
			continue
		}
		return fmt.Errorf(
			"provider %s has a server listening at %s, but the acceptance protocol allows only one database server at a time: stop the %s server and every other provider's server before starting this run; the preflight refuses to start while another provider is reachable",
			probe.provider, probe.endpoint, probe.provider)
	}
	return nil
}

// dialProviderProbe is the real probe: a completed TCP connection means a
// server is up.
func dialProviderProbe(addr string) error {
	conn, err := net.DialTimeout("tcp", addr, preflightDialTimeout)
	if err != nil {
		return err
	}
	_ = conn.Close()
	return nil
}

// runPreflight performs the real check against the process environment. A
// probe that is reachable fails the process before any test starts.
func runPreflight() error {
	selected, err := matrixProviders()
	if err != nil {
		return err
	}
	if !preflightEnabled(selected, os.Getenv, acceptanceMode()) {
		return nil
	}
	return preflightProviderIsolation(dialProviderProbe, providerProbes(selected, os.Getenv))
}

// fixtureRunKey identifies one provider run: the fixture footprint is
// recreated once per provider and stage.
type fixtureRunKey struct {
	provider string
	stage    caseStage
}

// The preparations and their generation instants are package-level and per
// process: two stages in one shell invocation are two go test processes, each
// recreating its own footprint once. Do not add a cross-process cache.
var (
	fixtureMu           sync.Mutex
	fixturePreparations = make(map[fixtureRunKey]time.Time)
)

// resetFixturePreparations clears the once-per-run bookkeeping. Tests call it
// to run the bookkeeping from a known state; a live run never does.
func resetFixturePreparations() {
	fixtureMu.Lock()
	defer fixtureMu.Unlock()
	fixturePreparations = make(map[fixtureRunKey]time.Time)
}

// recreateFootprint rebuilds the fixture footprint for one target and returns
// the generation instant. It is a variable so the once-per-run bookkeeping can
// be tested without a server.
var recreateFootprint = func(t *testing.T, tgt target) time.Time {
	t.Helper()
	client := newObservationClient(t, tgt)
	defer client.Close(t)
	client.Reset(t)
	return time.Now().UTC()
}

// prepareProviderRun recreates the footprint once per (provider, stage) and
// records the generation timestamp for the stage summary. A later call for the
// same pair returns the stored timestamp and does nothing. The lock is held
// across the recreation so two cases of one pair cannot both reset it; a
// failed recreation releases it when the test goroutine exits through the
// deferred unlock.
func prepareProviderRun(t *testing.T, tgt target, stage caseStage) time.Time {
	t.Helper()
	key := fixtureRunKey{provider: tgt.provider, stage: stage}
	fixtureMu.Lock()
	defer fixtureMu.Unlock()
	if at, ok := fixturePreparations[key]; ok {
		return at
	}
	at := recreateFootprint(t, tgt)
	fixturePreparations[key] = at
	gateLog.setFixtureGeneration(tgt.provider, at)
	return at
}

// TestProviderIsolationPreflight pins the one-server gate: a reachable
// unselected provider fails the run before any work, an unreachable one does
// not, a selected provider is never probed, both endpoint sources contribute,
// and a run with nothing configured is not gated at all.
func TestProviderIsolationPreflight(t *testing.T) {
	t.Run("reachable_other_provider_fails_before_startup", func(t *testing.T) {
		listener, err := net.Listen("tcp", "127.0.0.1:0")
		if err != nil {
			t.Fatalf("starting the probe listener failed: %v", err)
		}
		t.Cleanup(func() { _ = listener.Close() })
		addr := listener.Addr().String()

		probes := []providerProbe{{provider: providerMemgraph, endpoint: addr}}
		err = preflightProviderIsolation(dialProviderProbe, probes)
		if err == nil {
			t.Fatalf("a reachable %s server at %s did not fail the preflight", providerMemgraph, addr)
		}
		for _, want := range []string{providerMemgraph, addr, "only one database server at a time"} {
			if !strings.Contains(err.Error(), want) {
				t.Fatalf("the preflight error does not name %q: %v", want, err)
			}
		}
	})

	t.Run("unreachable_other_provider_passes", func(t *testing.T) {
		probes := []providerProbe{{provider: providerMemgraph, endpoint: "127.0.0.1:1"}}
		if err := preflightProviderIsolation(dialProviderProbe, probes); err != nil {
			t.Fatalf("an unreachable other provider failed the preflight: %v", err)
		}
	})

	t.Run("the_selected_provider_is_not_probed", func(t *testing.T) {
		configured := map[string]string{
			"GRAPHMEMORY_TEST_ADDR":    "127.0.0.1:6390",
			"GRAPHMEMORY_MEMGRAPH_URI": "bolt://127.0.0.1:7687",
			"GRAPHMEMORY_NEO4J_URI":    "bolt://127.0.0.1:7688",
		}
		probes := providerProbes([]string{providerFalkorDB}, func(key string) string { return configured[key] })
		for _, probe := range probes {
			if probe.provider == providerFalkorDB {
				t.Fatalf("the selected provider %s is probed at %s", providerFalkorDB, probe.endpoint)
			}
		}
		if len(probes) != 2 {
			t.Fatalf("the two unselected providers produced %d probes, want one per provider: %v", len(probes), probes)
		}
	})

	t.Run("configured_and_default_endpoints_are_both_probed", func(t *testing.T) {
		countFor := func(probes []providerProbe, provider string) int {
			count := 0
			for _, probe := range probes {
				if probe.provider == provider {
					count++
				}
			}
			return count
		}
		distinct := providerProbes([]string{providerFalkorDB}, func(key string) string {
			if key == "GRAPHMEMORY_MEMGRAPH_URI" {
				return "bolt://127.0.0.1:7699"
			}
			return ""
		})
		if got := countFor(distinct, providerMemgraph); got != 2 {
			t.Fatalf("a configured endpoint distinct from the default produced %d probes for %s, want 2", got, providerMemgraph)
		}

		coinciding := providerProbes([]string{providerFalkorDB}, func(key string) string {
			if key == "GRAPHMEMORY_MEMGRAPH_URI" {
				return "bolt://127.0.0.1:7687"
			}
			return ""
		})
		if got := countFor(coinciding, providerMemgraph); got != 1 {
			t.Fatalf("a configured endpoint equal to the default produced %d probes for %s, want 1", got, providerMemgraph)
		}
	})

	t.Run("preflight_is_skipped_when_nothing_is_configured", func(t *testing.T) {
		unset := func(string) string { return "" }
		if preflightEnabled(providerRoster(), unset, false) {
			t.Fatalf("a run with no acceptance mode and no endpoint enabled the preflight")
		}
		if !preflightEnabled(providerRoster(), unset, true) {
			t.Fatalf("acceptance mode did not enable the preflight")
		}
		oneSet := func(key string) string {
			if key == "GRAPHMEMORY_NEO4J_URI" {
				return "bolt://127.0.0.1:7688"
			}
			return ""
		}
		if !preflightEnabled(providerRoster(), oneSet, false) {
			t.Fatalf("a configured selected endpoint did not enable the preflight")
		}
		if preflightEnabled([]string{providerFalkorDB}, oneSet, false) {
			t.Fatalf("an endpoint configured for an unselected provider enabled the preflight")
		}
	})
}

// TestFixtureGeneration pins the once-per-(provider, stage) recreation and the
// generation instant's path into the summary: the aggregate carries every
// provider, and a per-provider document carries only its own entry.
func TestFixtureGeneration(t *testing.T) {
	savedLog := gateLog
	t.Cleanup(func() { gateLog = savedLog })

	t.Run("recreated_once_per_provider_and_stage", func(t *testing.T) {
		gateLog = newGateRecorder()
		resetFixturePreparations()
		t.Cleanup(resetFixturePreparations)

		instant := time.Date(2026, 11, 8, 12, 0, 0, 0, time.UTC)
		saved := recreateFootprint
		t.Cleanup(func() { recreateFootprint = saved })
		calls := 0
		recreateFootprint = func(t *testing.T, tgt target) time.Time {
			calls++
			return instant
		}

		tgt := target{provider: providerFalkorDB}
		first := prepareProviderRun(t, tgt, stageCore)
		second := prepareProviderRun(t, tgt, stageCore)
		if !first.Equal(instant) || !second.Equal(instant) {
			t.Fatalf("the core stage reported the generations %v and %v, want the fixed instant %v", first, second, instant)
		}
		if calls != 1 {
			t.Fatalf("two calls for the same provider and stage recreated the fixture %d times, want 1", calls)
		}
		if got := prepareProviderRun(t, tgt, stageShared); !got.Equal(instant) {
			t.Fatalf("the shared stage reported the generation %v, want the fixed instant %v", got, instant)
		}
		if calls != 2 {
			t.Fatalf("a call for the shared stage brought the recreation count to %d, want 2", calls)
		}
	})

	t.Run("summary_records_the_generation", func(t *testing.T) {
		gateLog = newGateRecorder()
		falkorAt := time.Date(2026, 11, 8, 12, 0, 0, 0, time.UTC)
		neo4jAt := time.Date(2026, 11, 8, 12, 5, 0, 0, time.UTC)
		gateLog.setFixtureGeneration(providerFalkorDB, falkorAt)
		gateLog.setFixtureGeneration(providerNeo4j, neo4jAt)

		dir := t.TempDir()
		providers := []string{providerFalkorDB, providerNeo4j}
		if err := gateLog.write(dir, providers, providerMemgraph, stageSelection{core: true}, 0); err != nil {
			t.Fatalf("writing the summary under %q failed: %v", dir, err)
		}

		type fixtureSummary struct {
			FixtureGeneration map[string]string `json:"fixture_generation"`
		}
		readSummary := func(t *testing.T, path string) fixtureSummary {
			t.Helper()
			body, err := os.ReadFile(path)
			if err != nil {
				t.Fatalf("reading the summary %q failed: %v", path, err)
			}
			var document fixtureSummary
			if err := json.Unmarshal(body, &document); err != nil {
				t.Fatalf("decoding the summary %q failed: %v", path, err)
			}
			return document
		}

		aggregate := readSummary(t, filepath.Join(dir, "summary.json"))
		want := map[string]string{
			providerFalkorDB: falkorAt.Format(time.RFC3339),
			providerNeo4j:    neo4jAt.Format(time.RFC3339),
		}
		if len(aggregate.FixtureGeneration) != len(want) {
			t.Fatalf("the aggregate summary holds the fixture generations %v, want %v", aggregate.FixtureGeneration, want)
		}
		for provider, wantAt := range want {
			got, ok := aggregate.FixtureGeneration[provider]
			if !ok {
				t.Fatalf("the aggregate summary holds no fixture generation for %s: %v", provider, aggregate.FixtureGeneration)
			}
			if _, err := time.Parse(time.RFC3339, got); err != nil {
				t.Fatalf("the %s fixture generation %q is not RFC 3339: %v", provider, got, err)
			}
			if got != wantAt {
				t.Fatalf("the %s fixture generation %q does not record %q", provider, got, wantAt)
			}
		}

		perProvider := readSummary(t, filepath.Join(dir, providerFalkorDB, "summary.json"))
		if len(perProvider.FixtureGeneration) != 1 {
			t.Fatalf("the %s summary holds %v, want only its own entry", providerFalkorDB, perProvider.FixtureGeneration)
		}
		if got := perProvider.FixtureGeneration[providerFalkorDB]; got != want[providerFalkorDB] {
			t.Fatalf("the %s summary records the fixture generation %q, want %q", providerFalkorDB, got, want[providerFalkorDB])
		}
	})
}
