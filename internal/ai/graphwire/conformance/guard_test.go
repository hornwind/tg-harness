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
	envAcceptance     = "GRAPHMEMORY_ACCEPTANCE"
	envEvidenceDir    = "GRAPHMEMORY_EVIDENCE_DIR"
	envProviders      = "GRAPHMEMORY_PROVIDERS"
	envStage          = "GRAPHMEMORY_STAGE"
	envRepresentative = "GRAPHMEMORY_REPRESENTATIVE"

	providerFalkorDB = "falkordb"
	providerMemgraph = "memgraph"
	providerNeo4j    = "neo4j"

	representativeNone = "none"

	stageNameAll    = "all"
	stageNameCore   = "core"
	stageNameShared = "shared"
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
	// defaultEndpoint is the loopback address the pinned compose profile
	// publishes. It is the address the isolation preflight probes when a
	// provider is configured without an explicit endpoint.
	defaultEndpoint string
}

var providerGuards = []providerGuard{
	{
		provider:        providerFalkorDB,
		endpointVar:     "GRAPHMEMORY_TEST_ADDR",
		digestVar:       "GRAPHMEMORY_TEST_DIGEST",
		pinnedDigest:    pinnedFalkorDigest,
		database:        "",
		defaultEndpoint: "127.0.0.1:6390",
	},
	{
		provider:        providerMemgraph,
		endpointVar:     "GRAPHMEMORY_MEMGRAPH_URI",
		digestVar:       "GRAPHMEMORY_MEMGRAPH_DIGEST",
		pinnedDigest:    pinnedMemgraphDigest,
		database:        "",
		defaultEndpoint: "bolt://127.0.0.1:7687",
	},
	{
		provider:        providerNeo4j,
		endpointVar:     "GRAPHMEMORY_NEO4J_URI",
		digestVar:       "GRAPHMEMORY_NEO4J_DIGEST",
		pinnedDigest:    pinnedNeo4jDigest,
		database:        "",
		defaultEndpoint: "bolt://127.0.0.1:7688",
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

// A stage selection names the live command a run executes. The stages are
// disjoint and split the manifest, so a run records only the cases its stage
// selects; the recorded row set is the run's own statement of what it covered.
type stageSelection struct {
	all    bool
	core   bool
	shared bool
}

// stageSelectionFromEnv parses the stage selector. An unset value means every
// stage in the baseline posture and is a configuration error in the acceptance
// posture, because a live command must name the stage it runs: a mistyped
// variable would otherwise turn a partial run into a full rerun.
func stageSelectionFromEnv() (stageSelection, error) {
	raw := strings.TrimSpace(os.Getenv(envStage))
	switch raw {
	case "":
		if acceptanceMode() {
			return stageSelection{}, fmt.Errorf(
				"%s is unset; a live acceptance run must name the stage it executes, and the accepted values are %s, %s, %s",
				envStage, stageNameCore, stageNameShared, stageNameAll)
		}
		return stageSelection{all: true}, nil
	case stageNameAll:
		return stageSelection{all: true}, nil
	case stageNameCore:
		return stageSelection{core: true}, nil
	case stageNameShared:
		return stageSelection{shared: true}, nil
	default:
		return stageSelection{}, fmt.Errorf(
			"%s names %q, which is not a conformance stage; the accepted values are %s, %s, %s",
			envStage, raw, stageNameCore, stageNameShared, stageNameAll)
	}
}

// includes reports whether the selection runs one stage.
func (s stageSelection) includes(stage caseStage) bool {
	switch stage {
	case stageCore:
		return s.all || s.core
	case stageShared:
		return s.all || s.shared
	}
	return false
}

// String renders the selector for the summary document ("all", "core",
// "shared"). A selection that names no stage runs nothing.
func (s stageSelection) String() string {
	switch {
	case s.all:
		return stageNameAll
	case s.core:
		return stageNameCore
	case s.shared:
		return stageNameShared
	default:
		return "none"
	}
}

// representativeProvider names the Bolt provider that carries the family-shared
// rows for this run. "none" means no Bolt representative exists, so those rows
// are required on FalkorDB only; the value is recorded verbatim, because the
// summary states which provider carried the shared rows. FalkorDB is the
// incumbent and is never a Bolt representative.
func representativeProvider() (string, error) {
	raw := strings.TrimSpace(os.Getenv(envRepresentative))
	switch raw {
	case "":
		return providerMemgraph, nil
	case providerMemgraph, providerNeo4j, representativeNone:
		return raw, nil
	case providerFalkorDB:
		return "", fmt.Errorf(
			"%s names %q; FalkorDB is the incumbent and not a Bolt representative, so the accepted values are %s, %s, %s",
			envRepresentative, raw, providerMemgraph, providerNeo4j, representativeNone)
	default:
		return "", fmt.Errorf(
			"%s names %q, which is not a Bolt provider; the accepted values are %s, %s, %s",
			envRepresentative, raw, providerMemgraph, providerNeo4j, representativeNone)
	}
}

// scopeCovers reports whether a provider owes an outcome for a case. With no
// Bolt representative the family-shared scope covers FalkorDB only, so the
// restore rows stay required everywhere while the family-shared rows do not.
func scopeCovers(scope caseScope, provider, representative string) bool {
	switch scope {
	case scopeAllProviders:
		return slices.Contains(providerRoster(), provider)
	case scopeFamilyShared:
		return provider == providerFalkorDB || provider == representative
	}
	return false
}

// TestStageSelection pins the selector contract the stage accounting relies on:
// an unset stage is every stage in the baseline posture and a configuration
// error in the acceptance posture, the three named stages select disjoint case
// sets, and the representative defaults to Memgraph and accepts only a Bolt
// provider or the literal "none".
func TestStageSelection(t *testing.T) {
	t.Run("unset_is_every_stage_in_the_baseline_posture", func(t *testing.T) {
		t.Setenv(envAcceptance, "")
		t.Setenv(envStage, "")
		sel, err := stageSelectionFromEnv()
		if err != nil {
			t.Fatalf("an unset %s failed in the baseline posture: %v", envStage, err)
		}
		if !sel.includes(stageCore) || !sel.includes(stageShared) || sel.String() != stageNameAll {
			t.Fatalf("an unset %s selected %s, want every stage", envStage, sel)
		}
	})

	t.Run("unset_is_a_configuration_error_in_the_acceptance_posture", func(t *testing.T) {
		t.Setenv(envAcceptance, "1")
		t.Setenv(envStage, "")
		_, err := stageSelectionFromEnv()
		if err == nil {
			t.Fatalf("an unset %s was accepted in the acceptance posture", envStage)
		}
		for _, want := range []string{envStage, stageNameCore, stageNameShared, stageNameAll} {
			if !strings.Contains(err.Error(), want) {
				t.Fatalf("the stage configuration error does not name %q: %v", want, err)
			}
		}
	})

	t.Run("core_selects_only_core", func(t *testing.T) {
		t.Setenv(envAcceptance, "")
		t.Setenv(envStage, stageNameCore)
		sel, err := stageSelectionFromEnv()
		if err != nil {
			t.Fatalf("%s=%s failed: %v", envStage, stageNameCore, err)
		}
		if !sel.includes(stageCore) || sel.includes(stageShared) || sel.String() != stageNameCore {
			t.Fatalf("%s=%s selected %s", envStage, stageNameCore, sel)
		}
	})

	t.Run("shared_selects_only_shared", func(t *testing.T) {
		t.Setenv(envAcceptance, "")
		t.Setenv(envStage, stageNameShared)
		sel, err := stageSelectionFromEnv()
		if err != nil {
			t.Fatalf("%s=%s failed: %v", envStage, stageNameShared, err)
		}
		if sel.includes(stageCore) || !sel.includes(stageShared) || sel.String() != stageNameShared {
			t.Fatalf("%s=%s selected %s", envStage, stageNameShared, sel)
		}
	})

	t.Run("all_selects_both_stages", func(t *testing.T) {
		t.Setenv(envAcceptance, "")
		t.Setenv(envStage, stageNameAll)
		sel, err := stageSelectionFromEnv()
		if err != nil {
			t.Fatalf("%s=%s failed: %v", envStage, stageNameAll, err)
		}
		if !sel.includes(stageCore) || !sel.includes(stageShared) || sel.String() != stageNameAll {
			t.Fatalf("%s=%s selected %s, want every stage", envStage, stageNameAll, sel)
		}
	})

	t.Run("unknown_stage_is_a_configuration_error", func(t *testing.T) {
		t.Setenv(envAcceptance, "")
		t.Setenv(envStage, "restore")
		_, err := stageSelectionFromEnv()
		if err == nil {
			t.Fatalf("%s=restore was accepted", envStage)
		}
		for _, want := range []string{"restore", stageNameCore, stageNameShared, stageNameAll} {
			if !strings.Contains(err.Error(), want) {
				t.Fatalf("the stage configuration error does not name %q: %v", want, err)
			}
		}
	})

	t.Run("representative_defaults_to_memgraph", func(t *testing.T) {
		t.Setenv(envRepresentative, "")
		got, err := representativeProvider()
		if err != nil || got != providerMemgraph {
			t.Fatalf("an unset %s resolved to %q (err %v), want %q", envRepresentative, got, err, providerMemgraph)
		}
	})

	t.Run("representative_accepts_none", func(t *testing.T) {
		t.Setenv(envRepresentative, representativeNone)
		got, err := representativeProvider()
		if err != nil {
			t.Fatalf("%s=%s failed: %v", envRepresentative, representativeNone, err)
		}
		if got != representativeNone {
			t.Fatalf("%s=%s recorded %q, want the literal %q", envRepresentative, representativeNone, got, representativeNone)
		}
		if !scopeCovers(scopeFamilyShared, providerFalkorDB, got) {
			t.Fatalf("with no Bolt representative the family-shared scope does not cover %s", providerFalkorDB)
		}
		for _, provider := range []string{providerMemgraph, providerNeo4j} {
			if scopeCovers(scopeFamilyShared, provider, got) {
				t.Fatalf("with no Bolt representative the family-shared scope covers %s", provider)
			}
		}
	})

	t.Run("representative_must_be_a_bolt_provider", func(t *testing.T) {
		t.Setenv(envRepresentative, providerFalkorDB)
		if _, err := representativeProvider(); err == nil || !strings.Contains(err.Error(), "not a Bolt representative") {
			t.Fatalf("%s=%s was accepted or its error does not state that FalkorDB is not a Bolt representative: %v",
				envRepresentative, providerFalkorDB, err)
		}
		t.Setenv(envRepresentative, "dgraph")
		_, err := representativeProvider()
		if err == nil {
			t.Fatalf("%s=dgraph was accepted", envRepresentative)
		}
		for _, want := range []string{providerMemgraph, providerNeo4j, representativeNone} {
			if !strings.Contains(err.Error(), want) {
				t.Fatalf("the representative configuration error does not name the accepted value %q: %v", want, err)
			}
		}
	})

	t.Run("family_shared_scope_covers_falkordb_and_the_representative_only", func(t *testing.T) {
		cases := []struct {
			provider       string
			representative string
			want           bool
		}{
			{provider: providerFalkorDB, representative: providerMemgraph, want: true},
			{provider: providerMemgraph, representative: providerMemgraph, want: true},
			{provider: providerNeo4j, representative: providerMemgraph, want: false},
			{provider: providerMemgraph, representative: providerNeo4j, want: false},
			{provider: providerNeo4j, representative: providerNeo4j, want: true},
		}
		for _, tc := range cases {
			if got := scopeCovers(scopeFamilyShared, tc.provider, tc.representative); got != tc.want {
				t.Fatalf("the family-shared scope covers %s with representative %s: got %t, want %t",
					tc.provider, tc.representative, got, tc.want)
			}
		}
	})

	t.Run("all_provider_scope_covers_every_provider", func(t *testing.T) {
		for _, provider := range providerRoster() {
			for _, representative := range []string{providerMemgraph, providerNeo4j, representativeNone} {
				if !scopeCovers(scopeAllProviders, provider, representative) {
					t.Fatalf("the all-providers scope does not cover %s with representative %s", provider, representative)
				}
			}
		}
	})
}
