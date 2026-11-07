package conformance

import (
	"fmt"
	"net"
	"net/url"
	"os"
	"strings"
	"testing"
	"time"
)

// The environment contract of the live matrix. The FalkorDB pair keeps the
// incumbent names and their meaning; the Bolt pair per provider extends the
// same shape. A server cannot report its image digest over the protocol, so
// the endpoint/digest pair IS the identity check of the server under test.
const (
	envAcceptance  = "GRAPHMEMORY_ACCEPTANCE"
	envEvidenceDir = "GRAPHMEMORY_EVIDENCE_DIR"

	providerFalkorDB = "falkordb"
	providerMemgraph = "memgraph"
	providerNeo4j    = "neo4j"
)

// Pinned server identities, copied verbatim from the recorded pin manifest.
// A supplied digest that differs hard-fails in both postures: the matrix's
// assertions are only valid against the pinned images.
const (
	pinnedFalkorDigest   = "sha256:725b74d400124862c9e0f318c56bfb3c55b97cd7f301d9dfe8685980fb3c8195"
	pinnedMemgraphDigest = "sha256:a732421217951066e42f5749111bc3d0c7b51b12c756be04850d4dafa84cc05e"
	pinnedNeo4jDigest    = "sha256:7dbd307cc8f35d6a061cf71659d3d8f783c3db9e8c2f5bb9d54f77921931952a"
)

// guardDialTimeout bounds the acceptance-mode reachability probe only. It is
// deliberately short: it proves the server accepts a TCP connection and must
// never stand in for a provider's own connect_timeout behavior.
const guardDialTimeout = 5 * time.Second

// target is one pinned provider under test: the configured endpoint, the
// pinned identity, and the logical database the fixture config selects.
// An empty database means "let the transport resolve the provider default".
type target struct {
	provider string
	endpoint string
	database string
	digest   string
}

// providerGuard is the environment and endpoint contract of one provider in
// roster order. The table is the single place a provider's variables and
// pinned digest are named, so a change of pin has exactly one edit site.
type providerGuard struct {
	provider     string
	endpointVar  string
	digestVar    string
	pinnedDigest string
	database     string
}

var providerGuards = []providerGuard{
	{
		provider:     providerFalkorDB,
		endpointVar:  "GRAPHMEMORY_TEST_ADDR",
		digestVar:    "GRAPHMEMORY_TEST_DIGEST",
		pinnedDigest: pinnedFalkorDigest,
		database:     "",
	},
	{
		provider:     providerMemgraph,
		endpointVar:  "GRAPHMEMORY_MEMGRAPH_URI",
		digestVar:    "GRAPHMEMORY_MEMGRAPH_DIGEST",
		pinnedDigest: pinnedMemgraphDigest,
		database:     "",
	},
	{
		provider:     providerNeo4j,
		endpointVar:  "GRAPHMEMORY_NEO4J_URI",
		digestVar:    "GRAPHMEMORY_NEO4J_DIGEST",
		pinnedDigest: pinnedNeo4jDigest,
		database:     "",
	},
}

// acceptanceMode reports whether the run is a live acceptance gate. In that
// posture every provider is required and no gap may degrade to a skip.
func acceptanceMode() bool { return os.Getenv(envAcceptance) == "1" }

// matrixProviders lists the provider roster in a stable order. The roster is
// never shortened: a provider the environment does not supply is a recorded
// gap, not a dropped column.
func matrixProviders() []string {
	out := make([]string, 0, len(providerGuards))
	for _, guard := range providerGuards {
		out = append(out, guard.provider)
	}
	return out
}

// guardFor resolves the environment contract of one provider.
func guardFor(t *testing.T, provider string) providerGuard {
	t.Helper()
	for _, guard := range providerGuards {
		if guard.provider == provider {
			return guard
		}
	}
	t.Fatalf("provider %q is not part of the conformance roster %v: every provider column must be named in the roster table", provider, matrixProviders())
	return providerGuard{}
}

// resolveTarget returns the pinned target of one provider or skips/fails per
// posture. A missing endpoint/digest pair skips in the baseline posture with
// the exact variables named, and fails in the acceptance posture, because a
// green command whose live cases skipped never passes a live gate. A digest
// that differs from the pinned constant always fails: running against an
// unknown image would make every assertion below unfounded.
func resolveTarget(t *testing.T, provider string) target {
	t.Helper()
	guard := guardFor(t, provider)
	endpoint := os.Getenv(guard.endpointVar)
	digest := os.Getenv(guard.digestVar)

	if endpoint == "" || digest == "" {
		reason := fmt.Sprintf(
			"provider %s is not configured: set %s to its endpoint and %s to the pinned image digest (%s)",
			provider, guard.endpointVar, guard.digestVar, guard.pinnedDigest)
		if acceptanceMode() {
			t.Fatalf("acceptance mode requires every provider; %s", reason)
		}
		t.Skipf("skipping the live %s leg; %s; got %s=%q %s=%q",
			provider, reason, guard.endpointVar, endpoint, guard.digestVar, digest)
	}
	if digest != guard.pinnedDigest {
		t.Fatalf("%s is %q but the pinned digest is %s; run the matrix against the pinned image only",
			guard.digestVar, digest, guard.pinnedDigest)
	}

	tgt := target{
		provider: provider,
		endpoint: endpoint,
		database: guard.database,
		digest:   digest,
	}
	if acceptanceMode() {
		requireReachable(t, tgt)
	}
	return tgt
}

// matrixTargets returns every provider target the environment supplies. In
// the baseline posture an unconfigured provider is left out and reported; in
// the acceptance posture a missing provider fails inside resolveTarget. An
// empty baseline result skips the caller with every variable named.
func matrixTargets(t *testing.T) []target {
	t.Helper()
	targets := make([]target, 0, len(providerGuards))
	for _, provider := range matrixProviders() {
		guard := guardFor(t, provider)
		endpointSet := os.Getenv(guard.endpointVar) != ""
		digestSet := os.Getenv(guard.digestVar) != ""
		if !endpointSet && !digestSet && !acceptanceMode() {
			t.Logf("provider %s is not supplied by the environment (%s/%s are empty); its live leg does not run in this posture",
				provider, guard.endpointVar, guard.digestVar)
			continue
		}
		targets = append(targets, resolveTarget(t, provider))
	}
	if len(targets) == 0 {
		required := make([]string, 0, 2*len(providerGuards))
		for _, guard := range providerGuards {
			required = append(required, guard.endpointVar, guard.digestVar)
		}
		t.Skipf("skipping the live conformance matrix: no provider endpoint is configured; set %s (with the matching pinned digests) or run with %s=1 to require them",
			strings.Join(required, ", "), envAcceptance)
	}
	return targets
}

// requireReachable proves the pinned server accepts a connection before the
// matrix spends work on it. An unreachable server is a failed gate, never a
// skip.
func requireReachable(t *testing.T, tgt target) {
	t.Helper()
	addr, err := tgt.dialAddress()
	if err != nil {
		t.Fatalf("provider %s endpoint %q is not addressable: %v; set the provider's endpoint variable to a host:port or a bolt:// URI", tgt.provider, tgt.endpoint, err)
	}
	conn, err := net.DialTimeout("tcp", addr, guardDialTimeout)
	if err != nil {
		t.Fatalf("provider %s server at %s (%s) is unreachable: %v; start the pinned server and re-run",
			tgt.provider, addr, tgt.digest, err)
	}
	_ = conn.Close()
}

// dialAddress renders the host:port form of the configured endpoint: a bare
// host:port is used as is, a URI contributes its host and port.
func (tgt target) dialAddress() (string, error) {
	if !strings.Contains(tgt.endpoint, "://") {
		if _, _, err := net.SplitHostPort(tgt.endpoint); err != nil {
			return "", err
		}
		return tgt.endpoint, nil
	}
	parsed, err := url.Parse(tgt.endpoint)
	if err != nil {
		return "", err
	}
	host := parsed.Hostname()
	if host == "" {
		return "", fmt.Errorf("the URI %q carries no host", tgt.endpoint)
	}
	port := parsed.Port()
	if port == "" {
		port = "7687"
	}
	return net.JoinHostPort(host, port), nil
}
