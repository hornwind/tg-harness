package conformance

import (
	"maps"
	"reflect"
	"regexp"
	"strings"
	"testing"
)

// A case entry is the identity of one recorded row: the key the recorder
// stores, the gate and stage it belongs to, the providers required to run it,
// the test that executes it, the comparison it is judged against, and the
// evidence directory its outcome is written to. Keys are stable: a recorded
// key is how a stage summary row is found later.

type caseStage string

const (
	stageCore   caseStage = "core"
	stageShared caseStage = "shared"
)

type caseScope string

const (
	scopeAllProviders caseScope = "all-providers"
	scopeFamilyShared caseScope = "family-shared"
)

type caseEntry struct {
	Key         string
	Gate        string
	Stage       caseStage
	Scope       caseScope
	TestPath    string
	Oracle      string
	EvidenceKey string
}

// Case keys, one constant per manifest entry. The key, not the test path, is
// the row identity: one test may record twice when each recording carries its
// own key, which is why the two AC-01 deadline postures share a test path but
// never a key. Keys are ASCII and kebab-cased because they appear in JSON, in
// markdown evidence tables and in shell greps.
const (
	caseCorpusIngestOracle = "corpus/ingest-oracle"

	caseAC01ConstructionPerProvider = "AC-01/construction-per-provider"
	caseAC01NoFallbackOnUnavailable = "AC-01/no-fallback-on-unavailable"
	caseAC01DisabledCreatesNothing  = "AC-01/disabled-creates-nothing"
	caseAC01DeadlineCallerCancel    = "AC-01/deadline-caller-cancel"
	caseAC01DeadlineConnectBound    = "AC-01/deadline-connect-bound"

	caseAC02ConcurrentFirstUse        = "AC-02/concurrent-first-use"
	caseAC02RestartCancelClose        = "AC-02/restart-cancel-close"
	caseAC02WrongDimensionSchema      = "AC-02/wrong-dimension-schema"
	caseAC02SharedDDLPreservesGroups  = "AC-02/shared-ddl-preserves-groups"
	caseAC02SeparateSessionVisibility = "AC-02/separate-session-visibility"
	caseAC02PerStatementTimeout       = "AC-02/per-statement-timeout"

	caseAC03ModelRoundTripAllKinds  = "AC-03/model-round-trip-all-kinds"
	caseAC03NumericBoundaries       = "AC-03/numeric-boundaries"
	caseAC03RejectionsZeroMutations = "AC-03/rejections-zero-mutations"
	caseAC03LegacyAndUnionFixtures  = "AC-03/legacy-and-union-fixtures"

	caseAC04UUIDReuseAcrossGroups     = "AC-04/uuid-reuse-across-groups-and-kinds"
	caseAC04ConcurrentSameKeyAtomic   = "AC-04/concurrent-same-key-atomic"
	caseAC04EndpointConflictRejection = "AC-04/endpoint-conflict-rejection"
	caseAC04ForeignIncidentEdge       = "AC-04/foreign-incident-edge-fails-before-mutation"
	caseAC04ScopedDeletionIdempotent  = "AC-04/scoped-deletion-idempotent"
	caseAC04FalkorLegacyAliasFixtures = "AC-04/falkor-legacy-alias-fixtures"

	caseAC05VectorOracleTriples              = "AC-05/vector-oracle-triples"
	caseAC05ThresholdStrictExclusion         = "AC-05/threshold-strict-exclusion"
	caseAC05FiltersBeforeLimitsBeyondCap     = "AC-05/filters-before-limits-beyond-cap"
	caseAC05LexicalScopesAndDeviations       = "AC-05/lexical-scopes-and-deviations"
	caseAC05TraversalStatements              = "AC-05/traversal-statements"
	caseAC05PostCommitVisibilityScorePairing = "AC-05/post-commit-visibility-score-pairing"
	caseAC05CandidateSnapshotBarrier         = "AC-05/candidate-snapshot-barrier"
	caseAC05MultiGroupMirror                 = "AC-05/multi-group-mirror"
	caseAC05CommunityExactFallback           = "AC-05/community-exact-fallback"

	caseG3GroupIndependence = "G3/metamorphic-group-independence"
	caseG3UUIDReuse         = "G3/metamorphic-uuid-reuse"
	caseG3InsertionOrder    = "G3/metamorphic-insertion-order"

	caseAC06AddEpisodeGraphFixture   = "AC-06/add-episode-graph-fixture"
	caseAC06BulkParity               = "AC-06/bulk-parity"
	caseAC06DedupeTemporalProvenance = "AC-06/dedupe-temporal-provenance"
	caseAC06ReAddRemovalSaga         = "AC-06/re-add-removal-triplet-saga-community"
	caseAC06ProductionRRFRecipes     = "AC-06/production-rrf-recipes"
	caseAC06InferenceCallCounts      = "AC-06/inference-call-counts"

	caseAC07MarkerBeforeWrites = "AC-07/marker-before-writes-mutation-counts"
	caseAC07InterleavedRMW     = "AC-07/interleaved-rmw-and-endpoint-checks"
	caseAC07PartialBatches     = "AC-07/partial-batches"
	caseAC07CancellationPhases = "AC-07/cancellation-phases"
	caseAC07RestartRecovery    = "AC-07/restart-recovery-blocks-only-own-chat"

	caseAC08BindingRules           = "AC-08/binding-rules-live"
	caseAC08OfflineCutover         = "AC-08/offline-cutover-empty-bind"
	caseAC08PairedRestoreDrill     = "AC-08/paired-restore-drill"
	caseAC08StaleGraphNewerJournal = "AC-08/stale-graph-newer-journal"
)

// caseManifest is the frozen set of recordable rows. Stage names the live
// command that runs a case; scope names which providers are required to run a
// shared-stage case. A provider outside a case's scope is not merely optional:
// it owes no outcome for that key. Oracle is free text naming the comparison,
// and EvidenceKey names the stage's evidence directory token, so a reader can
// follow a manifest entry to its summary row.
var caseManifest = []caseEntry{
	// Stage 1: every selected provider runs and records every core case.
	{Key: caseCorpusIngestOracle, Gate: gateCorpus, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestMatrix/corpus", Oracle: "hand-authored corpus graph", EvidenceKey: "stage1"},
	{Key: caseAC01ConstructionPerProvider, Gate: gateAC01, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC01_ConstructionPerProvider", Oracle: "construction and error outcome", EvidenceKey: "stage1"},
	{Key: caseAC01NoFallbackOnUnavailable, Gate: gateAC01, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC01_NoFallbackOnUnavailable", Oracle: "construction and error outcome", EvidenceKey: "stage1"},
	{Key: caseAC01DisabledCreatesNothing, Gate: gateAC01, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC01_DisabledCreatesNothing", Oracle: "construction and error outcome", EvidenceKey: "stage1"},
	{Key: caseAC01DeadlineCallerCancel, Gate: gateAC01, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC01_DeadlineBoundariesLive", Oracle: "construction and error outcome", EvidenceKey: "stage1"},
	{Key: caseAC01DeadlineConnectBound, Gate: gateAC01, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC01_DeadlineBoundariesLive", Oracle: "construction and error outcome", EvidenceKey: "stage1"},
	{Key: caseAC02ConcurrentFirstUse, Gate: gateAC02, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC02_ConcurrentFirstUse", Oracle: "readiness and server inventory", EvidenceKey: "stage1"},
	{Key: caseAC02RestartCancelClose, Gate: gateAC02, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC02_RestartCancelClose", Oracle: "readiness and server inventory", EvidenceKey: "stage1"},
	{Key: caseAC02WrongDimensionSchema, Gate: gateAC02, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC02_WrongDimensionSchemaLive", Oracle: "readiness and server inventory", EvidenceKey: "stage1"},
	{Key: caseAC02SharedDDLPreservesGroups, Gate: gateAC02, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC02_SharedDDLPreservesGroups", Oracle: "readiness and server inventory", EvidenceKey: "stage1"},
	{Key: caseAC02SeparateSessionVisibility, Gate: gateAC02, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC02_SeparateSessionVisibility", Oracle: "readiness and server inventory", EvidenceKey: "stage1"},
	{Key: caseAC02PerStatementTimeout, Gate: gateAC02, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC02_PerStatementTimeout", Oracle: "readiness and server inventory", EvidenceKey: "stage1"},
	{Key: caseAC03ModelRoundTripAllKinds, Gate: gateAC03, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC03_ModelRoundTripAllKinds", Oracle: "canonical value round trip", EvidenceKey: "stage1"},
	{Key: caseAC03NumericBoundaries, Gate: gateAC03, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC03_NumericBoundaries", Oracle: "canonical value round trip", EvidenceKey: "stage1"},
	{Key: caseAC03RejectionsZeroMutations, Gate: gateAC03, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC03_RejectionsZeroMutations", Oracle: "canonical value round trip", EvidenceKey: "stage1"},
	{Key: caseAC03LegacyAndUnionFixtures, Gate: gateAC03, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC03_LegacyAndUnionFixtures", Oracle: "canonical value round trip", EvidenceKey: "stage1"},
	{Key: caseAC04UUIDReuseAcrossGroups, Gate: gateAC04, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC04_UUIDReuseAcrossGroupsAndKinds", Oracle: "scoped identity and deletion result", EvidenceKey: "stage1"},
	{Key: caseAC04ConcurrentSameKeyAtomic, Gate: gateAC04, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC04_ConcurrentSameKeyAtomic", Oracle: "scoped identity and deletion result", EvidenceKey: "stage1"},
	{Key: caseAC04EndpointConflictRejection, Gate: gateAC04, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC04_EndpointConflictRejection", Oracle: "scoped identity and deletion result", EvidenceKey: "stage1"},
	{Key: caseAC04ForeignIncidentEdge, Gate: gateAC04, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC04_ForeignIncidentEdgeFailBeforeMutation", Oracle: "scoped identity and deletion result", EvidenceKey: "stage1"},
	{Key: caseAC04ScopedDeletionIdempotent, Gate: gateAC04, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC04_ScopedDeletionIdempotent", Oracle: "scoped identity and deletion result", EvidenceKey: "stage1"},
	{Key: caseAC04FalkorLegacyAliasFixtures, Gate: gateAC04, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC04_FalkorLegacyAliasFixtures", Oracle: "scoped identity and deletion result", EvidenceKey: "stage1"},
	{Key: caseAC05VectorOracleTriples, Gate: gateAC05, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC05_VectorOracleTriples", Oracle: "in-process search result and score pairing", EvidenceKey: "stage1"},
	{Key: caseAC05ThresholdStrictExclusion, Gate: gateAC05, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC05_ThresholdStrictExclusion", Oracle: "in-process search result and score pairing", EvidenceKey: "stage1"},
	{Key: caseAC05FiltersBeforeLimitsBeyondCap, Gate: gateAC05, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC05_FiltersBeforeLimitsBeyondCap", Oracle: "in-process search result and score pairing", EvidenceKey: "stage1"},
	{Key: caseAC05LexicalScopesAndDeviations, Gate: gateAC05, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC05_LexicalScopesAndDeviations", Oracle: "in-process search result and score pairing", EvidenceKey: "stage1"},
	{Key: caseAC05TraversalStatements, Gate: gateAC05, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC05_TraversalStatements", Oracle: "in-process search result and score pairing", EvidenceKey: "stage1"},
	{Key: caseAC05PostCommitVisibilityScorePairing, Gate: gateAC05, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC05_PostCommitVisibilityScorePairing", Oracle: "in-process search result and score pairing", EvidenceKey: "stage1"},
	{Key: caseAC05CandidateSnapshotBarrier, Gate: gateAC05, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC05_CandidateSnapshotBarrier", Oracle: "in-process search result and score pairing", EvidenceKey: "stage1"},
	{Key: caseAC05MultiGroupMirror, Gate: gateAC05, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC05_MultiGroupMirror", Oracle: "in-process search result and score pairing", EvidenceKey: "stage1"},
	{Key: caseAC05CommunityExactFallback, Gate: gateAC05, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestAC05_CommunityExactFallback", Oracle: "in-process search result and score pairing", EvidenceKey: "stage1"},
	{Key: caseG3GroupIndependence, Gate: gateG3, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestMetamorphic_GroupIndependence", Oracle: "invariance between two answers", EvidenceKey: "stage1"},
	{Key: caseG3UUIDReuse, Gate: gateG3, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestMetamorphic_UUIDReuse", Oracle: "invariance between two answers", EvidenceKey: "stage1"},
	{Key: caseG3InsertionOrder, Gate: gateG3, Stage: stageCore, Scope: scopeAllProviders,
		TestPath: "TestMetamorphic_InsertionOrder", Oracle: "invariance between two answers", EvidenceKey: "stage1"},

	// Stage 2: the family-shared rows run on FalkorDB and the Bolt
	// representative of the run.
	{Key: caseAC06AddEpisodeGraphFixture, Gate: gateAC06, Stage: stageShared, Scope: scopeFamilyShared,
		TestPath: "TestAC06_AddEpisodeGraphFixture", Oracle: "authored episode graph and call counts", EvidenceKey: "stage2"},
	{Key: caseAC06BulkParity, Gate: gateAC06, Stage: stageShared, Scope: scopeFamilyShared,
		TestPath: "TestAC06_BulkParity", Oracle: "authored episode graph and call counts", EvidenceKey: "stage2"},
	{Key: caseAC06DedupeTemporalProvenance, Gate: gateAC06, Stage: stageShared, Scope: scopeFamilyShared,
		TestPath: "TestAC06_DedupeTemporalProvenance", Oracle: "authored episode graph and call counts", EvidenceKey: "stage2"},
	{Key: caseAC06ReAddRemovalSaga, Gate: gateAC06, Stage: stageShared, Scope: scopeFamilyShared,
		TestPath: "TestAC06_ReAddRemovalTripletSagaCommunity", Oracle: "authored episode graph and call counts", EvidenceKey: "stage2"},
	{Key: caseAC06ProductionRRFRecipes, Gate: gateAC06, Stage: stageShared, Scope: scopeFamilyShared,
		TestPath: "TestAC06_ProductionRRFRecipes", Oracle: "authored episode graph and call counts", EvidenceKey: "stage2"},
	{Key: caseAC06InferenceCallCounts, Gate: gateAC06, Stage: stageShared, Scope: scopeFamilyShared,
		TestPath: "TestAC06_InferenceCallCounts", Oracle: "authored episode graph and call counts", EvidenceKey: "stage2"},
	{Key: caseAC07MarkerBeforeWrites, Gate: gateAC07, Stage: stageShared, Scope: scopeFamilyShared,
		TestPath: "TestAC07_MarkerBeforeWritesMutationCounts", Oracle: "durable journal rows and mutation counts", EvidenceKey: "stage2"},
	{Key: caseAC07InterleavedRMW, Gate: gateAC07, Stage: stageShared, Scope: scopeFamilyShared,
		TestPath: "TestAC07_InterleavedRMWAndEndpointChecks", Oracle: "durable journal rows and mutation counts", EvidenceKey: "stage2"},
	{Key: caseAC07PartialBatches, Gate: gateAC07, Stage: stageShared, Scope: scopeFamilyShared,
		TestPath: "TestAC07_PartialBatches", Oracle: "durable journal rows and mutation counts", EvidenceKey: "stage2"},
	{Key: caseAC07CancellationPhases, Gate: gateAC07, Stage: stageShared, Scope: scopeFamilyShared,
		TestPath: "TestAC07_CancellationPhases", Oracle: "durable journal rows and mutation counts", EvidenceKey: "stage2"},
	{Key: caseAC07RestartRecovery, Gate: gateAC07, Stage: stageShared, Scope: scopeFamilyShared,
		TestPath: "TestAC07_RestartRecoveryBlocksOnlyOwnChat", Oracle: "durable journal rows and mutation counts", EvidenceKey: "stage2"},
	{Key: caseAC08BindingRules, Gate: gateAC08, Stage: stageShared, Scope: scopeFamilyShared,
		TestPath: "TestAC08_BindingRulesLive", Oracle: "journal rows and server state after restore", EvidenceKey: "stage2"},
	{Key: caseAC08OfflineCutover, Gate: gateAC08, Stage: stageShared, Scope: scopeFamilyShared,
		TestPath: "TestAC08_OfflineCutoverEmptyBind", Oracle: "journal rows and server state after restore", EvidenceKey: "stage2"},

	// Stage 2 restore rows: the backup and restore commands differ per
	// database, so every selected provider must run them.
	{Key: caseAC08PairedRestoreDrill, Gate: gateAC08, Stage: stageShared, Scope: scopeAllProviders,
		TestPath: "TestAC08_PairedRestoreDrill", Oracle: "journal rows and server state after restore", EvidenceKey: "stage2"},
	{Key: caseAC08StaleGraphNewerJournal, Gate: gateAC08, Stage: stageShared, Scope: scopeAllProviders,
		TestPath: "TestAC08_StaleGraphNewerJournal", Oracle: "journal rows and server state after restore", EvidenceKey: "stage2"},
}

// caseByKey resolves one manifest entry. A missing key is a harness defect,
// not a caller mistake, so the lookup reports presence rather than failing:
// the recorder needs to reject an unknown key without panicking.
func caseByKey(key string) (caseEntry, bool) {
	for _, entry := range caseManifest {
		if entry.Key == key {
			return entry, true
		}
	}
	return caseEntry{}, false
}

// manifestKeys returns the keys in manifest order; the recorder and the
// accounting compare against this set, never against a hand-written list.
func manifestKeys() []string {
	keys := make([]string, 0, len(caseManifest))
	for _, entry := range caseManifest {
		keys = append(keys, entry.Key)
	}
	return keys
}

// manifestCounts returns how many entries carry each stage and scope
// combination, so the three acceptance counts are asserted from the table
// rather than from a literal.
func manifestCounts() map[caseStage]map[caseScope]int {
	counts := make(map[caseStage]map[caseScope]int)
	for _, entry := range caseManifest {
		byScope, ok := counts[entry.Stage]
		if !ok {
			byScope = make(map[caseScope]int)
			counts[entry.Stage] = byScope
		}
		byScope[entry.Scope]++
	}
	return counts
}

// TestCaseManifest pins the frozen manifest against the acceptance split and
// the post-exclusion per-gate counts. Every count is derived by walking the
// table: a second hand-written entry list would let the table drift while the
// test stayed green.
func TestCaseManifest(t *testing.T) {
	t.Run("keys_are_unique_and_well_formed", func(t *testing.T) {
		pattern := regexp.MustCompile(`^(corpus|AC-0[1-8]|G3)/[a-z0-9-]+$`)
		seen := make(map[string]bool, len(caseManifest))
		for _, entry := range caseManifest {
			if !pattern.MatchString(entry.Key) {
				t.Errorf("the case key %q does not match the <gate>/<kebab-slug> form", entry.Key)
			}
			if seen[entry.Key] {
				t.Errorf("the case key %q appears more than once", entry.Key)
			}
			seen[entry.Key] = true
		}
	})

	t.Run("stage_and_scope_counts", func(t *testing.T) {
		want := map[caseStage]map[caseScope]int{
			stageCore:   {scopeAllProviders: 34},
			stageShared: {scopeFamilyShared: 13, scopeAllProviders: 2},
		}
		counts := manifestCounts()
		if !reflect.DeepEqual(counts, want) {
			t.Fatalf("the manifest splits into %v, want %v", counts, want)
		}
		total := 0
		for _, byScope := range counts {
			for _, count := range byScope {
				total += count
			}
		}
		if total != len(caseManifest) || total != 49 {
			t.Fatalf("the manifest counts sum to %d for %d entries, want 49 for 49", total, len(caseManifest))
		}
	})

	t.Run("every_gate_keeps_its_row_count", func(t *testing.T) {
		// The expected counts are the post-exclusion tally: the proxy
		// diagnostic and the fuzz seed units no longer record gate rows.
		want := map[string]int{
			gateCorpus: 1,
			gateAC01:   5,
			gateAC02:   6,
			gateAC03:   4,
			gateAC04:   6,
			gateAC05:   9,
			gateAC06:   6,
			gateAC07:   5,
			gateAC08:   4,
			gateG3:     3,
		}
		got := make(map[string]int, len(want))
		for _, entry := range caseManifest {
			got[entry.Gate]++
		}
		if !maps.Equal(got, want) {
			t.Fatalf("the manifest records %v per gate, want %v", got, want)
		}
	})

	t.Run("entries_are_complete", func(t *testing.T) {
		for _, entry := range caseManifest {
			if entry.TestPath == "" {
				t.Errorf("the case %q names no test path", entry.Key)
			}
			if entry.Oracle == "" {
				t.Errorf("the case %q names no oracle", entry.Key)
			}
			wantEvidence := "stage1"
			if entry.Stage == stageShared {
				wantEvidence = "stage2"
			}
			if entry.EvidenceKey != wantEvidence {
				t.Errorf("the case %q writes to evidence key %q, want %q for stage %q",
					entry.Key, entry.EvidenceKey, wantEvidence, entry.Stage)
			}
		}
	})

	t.Run("technique_exclusions_are_absent", func(t *testing.T) {
		// Proxy fault injection and property fuzzing stay runnable as
		// ordinary tests, but neither may appear as a recorded case.
		excluded := []string{
			"FuzzValueRoundTrip",
			"FuzzIntegerBoundaryRoundTrip",
			"FuzzArrayRoundTrip",
			"TestAC07_AckLossProxyFaults",
		}
		for _, entry := range caseManifest {
			for _, unit := range excluded {
				if strings.Contains(entry.TestPath, unit) {
					t.Errorf("the case %q names the excluded unit %q; it records no gate row", entry.Key, unit)
				}
			}
		}
	})

	t.Run("lookup_resolves_every_key", func(t *testing.T) {
		for _, key := range manifestKeys() {
			entry, ok := caseByKey(key)
			if !ok {
				t.Errorf("the manifest key %q does not resolve", key)
				continue
			}
			if entry.Key != key {
				t.Errorf("the manifest key %q resolved to the entry %q", key, entry.Key)
			}
		}
		if entry, ok := caseByKey("AC-01/does-not-exist"); ok {
			t.Errorf("a key outside the manifest resolved to %+v", entry)
		}
	})
}
