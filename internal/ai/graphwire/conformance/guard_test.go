package conformance

import (
	"fmt"
	"net"
	"net/url"
	"os"
	"slices"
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
	envProviders   = "GRAPHMEMORY_PROVIDERS"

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

// providerRoster lists every provider the matrix knows, in a stable order.
func providerRoster() []string {
	out := make([]string, 0, len(providerGuards))
	for _, guard := range providerGuards {
		out = append(out, guard.provider)
	}
	return out
}

// matrixProviders returns the providers this run may touch. An empty selection
// variable means the whole roster; otherwise the selection is kept in roster
// order so accounting and summaries stay stable. A name outside the roster is
// a configuration error rather than a silent drop, because a run that quietly
// covers fewer providers than asked reads exactly like a pass.
func matrixProviders() ([]string, error) {
	raw := strings.TrimSpace(os.Getenv(envProviders))
	if raw == "" {
		return providerRoster(), nil
	}
	selected := make(map[string]struct{}, len(providerGuards))
	for _, name := range strings.Split(raw, ",") {
		name = strings.TrimSpace(name)
		if name == "" {
			continue
		}
		if !slices.Contains(providerRoster(), name) {
			return nil, fmt.Errorf(
				"%s names %q, which is not a conformance provider; accepted values are %s",
				envProviders, name, strings.Join(providerRoster(), ", "))
		}
		selected[name] = struct{}{}
	}
	if len(selected) == 0 {
		return providerRoster(), nil
	}
	out := make([]string, 0, len(selected))
	for _, provider := range providerRoster() {
		if _, ok := selected[provider]; ok {
			out = append(out, provider)
		}
	}
	return out, nil
}

// selectedProviders returns the run's provider selection or fails the test: a
// bad selection is a configuration error the whole run inherits.
func selectedProviders(t *testing.T) []string {
	t.Helper()
	providers, err := matrixProviders()
	if err != nil {
		t.Fatalf("%v", err)
	}
	return providers
}

// guardFor resolves the environment contract of one provider.
func guardFor(t *testing.T, provider string) providerGuard {
	t.Helper()
	for _, guard := range providerGuards {
		if guard.provider == provider {
			return guard
		}
	}
	t.Fatalf("provider %q is not part of the conformance roster %v: every provider column must be named in the roster table", provider, providerRoster())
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

// matrixTargets returns every selected provider target the environment
// supplies. In the baseline posture an unconfigured provider is left out and
// reported; in the acceptance posture a missing provider fails inside
// resolveTarget. A provider outside the selection is never resolved, so it is
// never required and never reaches gate accounting.
func matrixTargets(t *testing.T) []target {
	t.Helper()
	providers := selectedProviders(t)
	targets := make([]target, 0, len(providers))
	for _, provider := range providers {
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
		required := make([]string, 0, 2*len(providers))
		for _, provider := range providers {
			guard := guardFor(t, provider)
			required = append(required, guard.endpointVar, guard.digestVar)
		}
		t.Skipf("skipping the live conformance matrix: none of the selected providers is configured; set %s (with the matching pinned digests) or run with %s=1 to require them",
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

// TestProviderSelection pins the selection contract the per-provider targets
// rely on: an unset selection is the whole roster, a subset is kept in roster
// order, and an unknown name fails the configuration instead of silently
// shrinking the run.
func TestProviderSelection(t *testing.T) {
	cases := []struct {
		name        string
		value       string
		want        []string
		wantErrName string
	}{
		{name: "unset means the whole roster", value: "", want: providerRoster()},
		{name: "single provider", value: "memgraph", want: []string{providerMemgraph}},
		{name: "subset follows roster order", value: " neo4j , falkordb ", want: []string{providerFalkorDB, providerNeo4j}},
		{name: "duplicates collapse", value: "neo4j,neo4j", want: []string{providerNeo4j}},
		{name: "unknown name", value: "falkordb,dgraph", wantErrName: "dgraph"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			t.Setenv(envProviders, tc.value)
			got, err := matrixProviders()
			if tc.wantErrName != "" {
				if err == nil {
					t.Fatalf("%s=%q was accepted and selected %v", envProviders, tc.value, got)
				}
				if !strings.Contains(err.Error(), tc.wantErrName) || !strings.Contains(err.Error(), providerFalkorDB) {
					t.Fatalf("the selection error names neither the offending value nor the accepted values: %v", err)
				}
				return
			}
			if err != nil {
				t.Fatalf("%s=%q failed: %v", envProviders, tc.value, err)
			}
			if !slices.Equal(got, tc.want) {
				t.Fatalf("%s=%q selected %v, want %v", envProviders, tc.value, got, tc.want)
			}
		})
	}
}
