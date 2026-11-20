package main

// Offline unit tests for the pure verdict layer. Standard library testing
// only (spec Technology Recommendations); fixtures are synthetic JSON files
// under testdata/envelopes, loaded with os.ReadFile (go test runs with the
// package directory as cwd). No container, credentials, model, or network.

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
)

// testCaps are synthetic, independent of deployed configuration. The fact
// candidate_limit they imply is FactsCap(3) * OverfetchFactor(2) = 6.
var testCaps = EnvelopeCaps{NodeCap: 3, FactsCap: 3, OverfetchFactor: 2, ResultBudgetBytes: 4096}

// testAnchors mirror the corpus fixture's anchor vocabulary as plain data.
var testAnchors = map[string][]string{
	"passwords": {"password", "пароль"},
	"aquarium":  {"aquarium", "аквариум"},
	"bike":      {"bike", "велосипед", "chain", "цепь"},
	"sourdough": {"sourdough", "закваска"},
	"telescope": {"telescope", "телескоп"},
	"chess":     {"chess", "шахмат"},
}

// testProvenance is the ingestion-map view (episode UUID -> topic key).
var testProvenance = map[string]string{
	"ep-uuid-1": "bike",
	"ep-uuid-2": "chess",
}

// loadEnvelopeFixture reads one synthetic envelope fixture.
func loadEnvelopeFixture(t *testing.T, name string) string {
	t.Helper()
	raw, err := os.ReadFile(filepath.Join("testdata", "envelopes", name))
	if err != nil {
		t.Fatalf("reading envelope fixture %s failed: %v", name, err)
	}
	return string(raw)
}

func TestCheckAndDecodeNodes(t *testing.T) {
	tests := []struct {
		name         string
		fixture      string
		wantErr      bool
		wantErrText  string
		wantRowCount int
	}{
		{name: "valid two-row envelope", fixture: "valid_nodes.json", wantRowCount: 2},
		{name: "empty envelope still carries truncated", fixture: "empty_nodes.json", wantRowCount: 0},
		{name: "anchor in name decodes", fixture: "nodes_anchor_name.json", wantRowCount: 1},
		{name: "anchor in summary decodes", fixture: "nodes_anchor_summary.json", wantRowCount: 1},
		{name: "unclusterable row decodes", fixture: "nodes_unclusterable.json", wantRowCount: 1},
		{name: "invalid JSON", fixture: "malformed.json", wantErr: true, wantErrText: "does not decode as a JSON object"},
		{name: "missing truncated flag", fixture: "nodes_missing_truncated.json", wantErr: true, wantErrText: "truncated"},
		{
			name:        "fact-only scan_limited on a node envelope",
			fixture:     "nodes_extra_scan_limited.json",
			wantErr:     true,
			wantErrText: "scan_limited",
		},
		{name: "over the node cap", fixture: "nodes_over_cap.json", wantErr: true, wantErrText: "cap"},
		{name: "over the serialized budget", fixture: "nodes_over_budget.json", wantErr: true, wantErrText: "budget"},
		{name: "unknown row key", fixture: "nodes_unknown_row_key.json", wantErr: true, wantErrText: "rank"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rows, err := CheckAndDecodeNodes(loadEnvelopeFixture(t, tt.fixture), testCaps)
			if !tt.wantErr {
				if err != nil {
					t.Fatalf("CheckAndDecodeNodes(%s) failed: %v", tt.fixture, err)
				}
				if len(rows) != tt.wantRowCount {
					t.Fatalf("CheckAndDecodeNodes(%s) decoded %d rows, want %d", tt.fixture, len(rows), tt.wantRowCount)
				}
				return
			}
			if err == nil {
				t.Fatalf("CheckAndDecodeNodes(%s) succeeded, want a contract error", tt.fixture)
			}
			if !strings.Contains(err.Error(), tt.wantErrText) {
				t.Fatalf("CheckAndDecodeNodes(%s) error %q does not name %q", tt.fixture, err.Error(), tt.wantErrText)
			}
			if !strings.Contains(err.Error(), "search_nodes") {
				t.Fatalf("CheckAndDecodeNodes(%s) error %q does not name the operation", tt.fixture, err.Error())
			}
		})
	}
}

func TestCheckAndDecodeFacts(t *testing.T) {
	tests := []struct {
		name         string
		fixture      string
		wantErr      bool
		wantErrText  string
		wantRowCount int
	}{
		{name: "valid two-row envelope with provenance", fixture: "valid_facts.json", wantRowCount: 2},
		{
			name:         "empty envelope keeps mandatory metadata",
			fixture:      "empty_facts.json",
			wantRowCount: 0,
		},
		{name: "no provenance decodes", fixture: "facts_no_provenance.json", wantRowCount: 1},
		{name: "clipped provenance decodes", fixture: "facts_clipped_provenance.json", wantRowCount: 1},
		{
			name:         "multi-topic provenance decodes",
			fixture:      "facts_multi_topic_provenance.json",
			wantRowCount: 1,
		},
		{name: "unclusterable row decodes", fixture: "facts_unclusterable.json", wantRowCount: 1},
		{name: "invalid JSON", fixture: "malformed.json", wantErr: true, wantErrText: "does not decode as a JSON object"},
		{
			name:        "missing candidate_limit",
			fixture:     "facts_missing_candidate_limit.json",
			wantErr:     true,
			wantErrText: "candidate_limit",
		},
		{name: "missing scan_limited", fixture: "facts_missing_scan_limited.json", wantErr: true, wantErrText: "scan_limited"},
		{
			name:        "wrong candidate_limit value",
			fixture:     "facts_wrong_candidate_limit.json",
			wantErr:     true,
			wantErrText: "candidate_limit is 5",
		},
		{name: "over the fact cap", fixture: "facts_over_cap.json", wantErr: true, wantErrText: "cap"},
		{name: "over the serialized budget", fixture: "facts_over_budget.json", wantErr: true, wantErrText: "budget"},
		{name: "unknown row key", fixture: "facts_unknown_row_key.json", wantErr: true, wantErrText: "rank"},
		{
			name:        "endpoint missing uuid",
			fixture:     "facts_endpoint_missing_uuid.json",
			wantErr:     true,
			wantErrText: "source endpoint is missing mandatory field \"uuid\"",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			rows, err := CheckAndDecodeFacts(loadEnvelopeFixture(t, tt.fixture), testCaps)
			if !tt.wantErr {
				if err != nil {
					t.Fatalf("CheckAndDecodeFacts(%s) failed: %v", tt.fixture, err)
				}
				if len(rows) != tt.wantRowCount {
					t.Fatalf("CheckAndDecodeFacts(%s) decoded %d rows, want %d", tt.fixture, len(rows), tt.wantRowCount)
				}
				return
			}
			if err == nil {
				t.Fatalf("CheckAndDecodeFacts(%s) succeeded, want a contract error", tt.fixture)
			}
			if !strings.Contains(err.Error(), tt.wantErrText) {
				t.Fatalf("CheckAndDecodeFacts(%s) error %q does not name %q", tt.fixture, err.Error(), tt.wantErrText)
			}
			if !strings.Contains(err.Error(), "search_memory_facts") {
				t.Fatalf("CheckAndDecodeFacts(%s) error %q does not name the operation", tt.fixture, err.Error())
			}
		})
	}
}

func TestCheckAndDecodeFactsComparisonPairs(t *testing.T) {
	const rows = `[{"validity_status":"unknown","uuid":"one","text":"Mira likes tea","source":{"uuid":"mira"},"target":{"uuid":"tea"}},{"validity_status":"unknown","uuid":"two","text":"Mira likes coffee","source":{"uuid":"mira"},"target":{"uuid":"coffee"}}]`
	for _, tc := range []struct {
		name    string
		pairs   string
		wantErr string
	}{
		{"valid unknown overlap", `[{"fact_uuids":["one","two"],"temporal_overlap":"unknown"}]`, ""},
		{"valid overlap", `[{"fact_uuids":["one","two"],"temporal_overlap":"overlap"}]`, ""},
		{"missing returned fact", `[{"fact_uuids":["one","absent"],"temporal_overlap":"unknown"}]`, "returned fact"},
		{"same fact twice", `[{"fact_uuids":["one","one"],"temporal_overlap":"unknown"}]`, "distinct"},
		{"three identifiers", `[{"fact_uuids":["one","two","one"],"temporal_overlap":"unknown"}]`, "two"},
		{"one identifier", `[{"fact_uuids":["one"],"temporal_overlap":"unknown"}]`, "two"},
		{"unrecognized overlap", `[{"fact_uuids":["one","two"],"temporal_overlap":"certain"}]`, "temporal_overlap"},
		{"extra pair key", `[{"fact_uuids":["one","two"],"temporal_overlap":"unknown","conflict":true}]`, "conflict"},
		{"missing overlap", `[{"fact_uuids":["one","two"]}]`, "temporal_overlap"},
		{"null pairs", `null`, "array"},
		{"too many pairs", `[{"fact_uuids":["one","two"],"temporal_overlap":"unknown"},{"fact_uuids":["two","one"],"temporal_overlap":"unknown"}]`, "count"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			raw := fmt.Sprintf(`{"evaluated_at":"2026-11-18T00:00:00Z","basis":"server_time","results":%s,"candidate_limit":6,"scan_limited":false,"truncated":false,"comparison_pairs":%s}`, rows, tc.pairs)
			facts, err := CheckAndDecodeFacts(raw, testCaps)
			if tc.wantErr == "" {
				if err != nil || len(facts) != 2 {
					t.Fatalf("comparison envelope decoded %d facts with error %v", len(facts), err)
				}
				return
			}
			if err == nil || !strings.Contains(err.Error(), tc.wantErr) || !strings.Contains(err.Error(), "search_memory_facts") {
				t.Fatalf("error = %v, want operation and %q", err, tc.wantErr)
			}
		})
	}
}

// factRow builds one synthetic fact row; an empty episodes variadic models
// a row whose provenance the clipping ladder dropped entirely.
func factRow(text, sourceName, targetName string, episodes ...string) envelope.FactResult {
	return envelope.FactResult{
		UUID:     "fact-x",
		Text:     text,
		Source:   envelope.FactEndpoint{UUID: "node-s", Name: sourceName},
		Target:   envelope.FactEndpoint{UUID: "node-t", Name: targetName},
		Episodes: episodes,
	}
}

func TestKeyFactRow(t *testing.T) {
	tests := []struct {
		name    string
		fixture string // when set, key the fixture's first decoded row
		row     envelope.FactResult
		want    ClusterAssignment
	}{
		{
			name: "provenance hit",
			row:  factRow("Replaced the rear wheel last spring", "Maintenance log", "Wheel", "ep-uuid-1"),
			want: ClusterAssignment{Topic: "bike", Key: KeyProvenance},
		},
		{
			name: "duplicate episodes resolve to one topic",
			row:  factRow("Replaced the rear wheel last spring", "Maintenance log", "Wheel", "ep-uuid-1", "ep-uuid-1"),
			want: ClusterAssignment{Topic: "bike", Key: KeyProvenance},
		},
		{
			name: "clipped to exactly one known episode still keys by provenance",
			row:  factRow("Replaced the rear wheel last spring", "Maintenance log", "Wheel", "ep-uuid-1", "ep-unknown-9"),
			want: ClusterAssignment{Topic: "bike", Key: KeyProvenance},
		},
		{
			name:    "absent provenance falls back to anchor in text",
			fixture: "facts_no_provenance.json",
			want:    ClusterAssignment{Topic: "passwords", Key: KeyAnchors},
		},
		{
			name:    "unknown provenance falls back to anchor in source name",
			fixture: "facts_clipped_provenance.json",
			want:    ClusterAssignment{Topic: "aquarium", Key: KeyAnchors},
		},
		{
			name:    "multi-topic provenance falls back to single-topic anchor",
			fixture: "facts_multi_topic_provenance.json",
			want:    ClusterAssignment{Topic: "sourdough", Key: KeyAnchors},
		},
		{
			name: "multi-topic provenance with no anchor is unclusterable",
			row:  factRow("Opened the greenhouse at dawn", "Greenhouse", "Dawn routine", "ep-uuid-1", "ep-uuid-2"),
			want: ClusterAssignment{Topic: "", Key: KeyNone},
		},
		{
			name: "no episodes and no anchor is unclusterable",
			row:  factRow("Opened the greenhouse at dawn", "Greenhouse", "Dawn routine"),
			want: ClusterAssignment{Topic: "", Key: KeyNone},
		},
		{
			name: "case-insensitive latin anchor match",
			row:  factRow("CHAIN wear noted", "Drivetrain log", "Cog"),
			want: ClusterAssignment{Topic: "bike", Key: KeyAnchors},
		},
		{
			name: "case-insensitive cyrillic anchor match",
			row:  factRow("ВЕЛОСИПЕД сломался", "Дневник", "Ремонт"),
			want: ClusterAssignment{Topic: "bike", Key: KeyAnchors},
		},
		{
			name: "anchor in target name",
			row:  factRow("Observing session notes", "Night log", "Телескоп"),
			want: ClusterAssignment{Topic: "telescope", Key: KeyAnchors},
		},
		{
			name: "ambiguous anchors hitting two topics are unclusterable",
			row:  factRow("bike chess tournament", "Club", "Calendar"),
			want: ClusterAssignment{Topic: "", Key: KeyNone},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			row := tt.row
			if tt.fixture != "" {
				rows, err := CheckAndDecodeFacts(loadEnvelopeFixture(t, tt.fixture), testCaps)
				if err != nil {
					t.Fatalf("CheckAndDecodeFacts(%s) failed: %v", tt.fixture, err)
				}
				if len(rows) == 0 {
					t.Fatalf("fixture %s decoded zero rows", tt.fixture)
				}
				row = rows[0]
			}
			got := KeyFactRow(row, testProvenance, testAnchors)
			if got != tt.want {
				t.Fatalf("KeyFactRow(%s) = {Topic: %q, Key: %d}, want {Topic: %q, Key: %d}", tt.name, got.Topic, got.Key, tt.want.Topic, tt.want.Key)
			}
		})
	}
}

func TestKeyNodeRow(t *testing.T) {
	tests := []struct {
		name string
		row  envelope.NodeResult
		want ClusterAssignment
	}{
		{
			name: "anchor in name",
			row:  envelope.NodeResult{UUID: "node-1", Name: "Telescope control room", Type: "Entity", Summary: "observing deck notes"},
			want: ClusterAssignment{Topic: "telescope", Key: KeyAnchors},
		},
		{
			name: "anchor in summary only",
			row:  envelope.NodeResult{UUID: "node-2", Name: "Kitchen shelf", Type: "Entity", Summary: "the sourdough starter doubles here"},
			want: ClusterAssignment{Topic: "sourdough", Key: KeyAnchors},
		},
		{
			name: "case-insensitive match",
			row:  envelope.NodeResult{UUID: "node-3", Name: "ROAD BIKE", Type: "Entity", Summary: "winter storage"},
			want: ClusterAssignment{Topic: "bike", Key: KeyAnchors},
		},
		{
			name: "cyrillic anchor in name",
			row:  envelope.NodeResult{UUID: "node-4", Name: "Аквариум", Type: "Entity", Summary: "заметки"},
			want: ClusterAssignment{Topic: "aquarium", Key: KeyAnchors},
		},
		{
			name: "no anchor is unclusterable",
			row:  envelope.NodeResult{UUID: "node-5", Name: "Ledger", Type: "Entity", Summary: "daily totals"},
			want: ClusterAssignment{Topic: "", Key: KeyNone},
		},
		{
			name: "anchors hitting two topics are unclusterable",
			row:  envelope.NodeResult{UUID: "node-6", Name: "Bike", Type: "Entity", Summary: "chess club meets here"},
			want: ClusterAssignment{Topic: "", Key: KeyNone},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := KeyNodeRow(tt.row, testAnchors)
			if got != tt.want {
				t.Fatalf("KeyNodeRow(%s) = {Topic: %q, Key: %d}, want {Topic: %q, Key: %d}", tt.name, got.Topic, got.Key, tt.want.Topic, tt.want.Key)
			}
		})
	}
}

func TestClassifyRowAndEmptiness(t *testing.T) {
	classify := []struct {
		name       string
		assignment ClusterAssignment
		expected   string
		want       RowVerdict
	}{
		{name: "anchor keying matches expectation", assignment: ClusterAssignment{Topic: "bike", Key: KeyAnchors}, expected: "bike", want: RowExpected},
		{name: "provenance keying matches expectation", assignment: ClusterAssignment{Topic: "bike", Key: KeyProvenance}, expected: "bike", want: RowExpected},
		{name: "wrong cluster", assignment: ClusterAssignment{Topic: "bike", Key: KeyAnchors}, expected: "chess", want: RowWrong},
		{name: "any assignment against a NONE expectation is wrong", assignment: ClusterAssignment{Topic: "bike", Key: KeyAnchors}, expected: "NONE", want: RowWrong},
		{name: "unclusterable stays unclusterable", assignment: ClusterAssignment{Topic: "", Key: KeyNone}, expected: "bike", want: RowUnclusterable},
		{name: "unclusterable against NONE stays unclusterable", assignment: ClusterAssignment{Topic: "", Key: KeyNone}, expected: "NONE", want: RowUnclusterable},
	}
	for _, tt := range classify {
		t.Run(tt.name, func(t *testing.T) {
			if got := ClassifyRow(tt.assignment, tt.expected); got != tt.want {
				t.Fatalf("ClassifyRow(%s) = %d, want %d", tt.name, got, tt.want)
			}
		})
	}

	emptiness := []struct {
		name   string
		pool   PoolKind
		stored PoolStored
		want   EmptinessClass
	}{
		{name: "facts pool with zero cluster facts is extraction-missing", pool: PoolFacts, stored: PoolStored{Nodes: 3, Facts: 0}, want: EmptinessExtractionMissing},
		{name: "nodes pool with zero cluster nodes is extraction-missing", pool: PoolNodes, stored: PoolStored{Nodes: 0, Facts: 4}, want: EmptinessExtractionMissing},
		{name: "facts pool with stored facts and an empty return is retrieval-empty", pool: PoolFacts, stored: PoolStored{Nodes: 0, Facts: 2}, want: EmptinessRetrievalEmpty},
		{name: "nodes pool with stored nodes and an empty return is retrieval-empty", pool: PoolNodes, stored: PoolStored{Nodes: 1, Facts: 0}, want: EmptinessRetrievalEmpty},
		{name: "both kinds zero in the nodes pool is extraction-missing", pool: PoolNodes, stored: PoolStored{}, want: EmptinessExtractionMissing},
		{name: "missing topic key reads as zero stored and is extraction-missing", pool: PoolFacts, stored: PoolStored{}, want: EmptinessExtractionMissing},
		{name: "partial loss: queried fact absent while other facts are stored is retrieval-empty (documented limit)", pool: PoolFacts, stored: PoolStored{Nodes: 1, Facts: 3}, want: EmptinessRetrievalEmpty},
		{name: "chain-wear equivalence: zero stored bike facts is extraction-missing", pool: PoolFacts, stored: PoolStored{Nodes: 2, Facts: 0}, want: EmptinessExtractionMissing},
	}
	for _, tt := range emptiness {
		t.Run(tt.name, func(t *testing.T) {
			if got := ClassifyEmptiness(tt.pool, tt.stored); got != tt.want {
				t.Fatalf("ClassifyEmptiness(%d, %+v) = %d, want %d", tt.pool, tt.stored, got, tt.want)
			}
		})
	}
}

func TestNewIngestionViewStoredCounts(t *testing.T) {
	t.Run("sums per-episode counts per topic", func(t *testing.T) {
		ingest := &ingestionState{
			episodes: map[string]episodeRef{
				"ep-bike-1":  {Topic: "bike"},
				"ep-bike-2":  {Topic: "bike"},
				"ep-chess-1": {Topic: "chess"},
				"ep-chess-2": {Topic: "chess"},
			},
			extraction: map[string]extractionCounts{
				"ep-bike-1":  {Nodes: 2, Facts: 5},
				"ep-bike-2":  {Missing: true},
				"ep-chess-1": {Nodes: 3, Facts: 1},
				"ep-chess-2": {Nodes: 4, Facts: 2},
			},
		}

		view := newIngestionView(ingest)
		if !view.gateRan {
			t.Fatal("newIngestionView(...).gateRan = false, want true")
		}
		want := map[string]PoolStored{
			"bike":  {Nodes: 2, Facts: 5},
			"chess": {Nodes: 7, Facts: 3},
		}
		if len(view.topicStored) != len(want) {
			t.Fatalf("newIngestionView(...).topicStored has %d topics, want %d: %+v", len(view.topicStored), len(want), view.topicStored)
		}
		for topic, wantStored := range want {
			if got := view.topicStored[topic]; got != wantStored {
				t.Fatalf("newIngestionView(...).topicStored[%q] = %+v, want %+v", topic, got, wantStored)
			}
		}
	})

	t.Run("nil ingest yields an empty stored map and no gate", func(t *testing.T) {
		view := newIngestionView(nil)
		if view.gateRan {
			t.Fatal("newIngestionView(nil).gateRan = true, want false")
		}
		if len(view.topicStored) != 0 {
			t.Fatalf("newIngestionView(nil).topicStored = %+v, want empty", view.topicStored)
		}
	})

	t.Run("empty extraction map never claims the gate ran", func(t *testing.T) {
		ingest := &ingestionState{
			episodes:   map[string]episodeRef{"ep-bike-1": {Topic: "bike"}},
			extraction: map[string]extractionCounts{},
		}
		view := newIngestionView(ingest)
		if view.gateRan {
			t.Fatal("newIngestionView(empty extraction).gateRan = true, want false")
		}
		if len(view.topicStored) != 0 {
			t.Fatalf("newIngestionView(empty extraction).topicStored = %+v, want empty", view.topicStored)
		}
	})
}

func TestEmptinessPoolKind(t *testing.T) {
	cases := []struct {
		name string
		tool string
		want PoolKind
	}{
		{name: "nodes tool reads the nodes pool", tool: graphtools.ToolNameSearchNodes, want: PoolNodes},
		{name: "facts tool reads the facts pool", tool: graphtools.ToolNameSearchMemoryFacts, want: PoolFacts},
	}
	for _, tt := range cases {
		t.Run(tt.name, func(t *testing.T) {
			if got := emptinessPoolKind(tt.tool); got != tt.want {
				t.Fatalf("emptinessPoolKind(%q) = %d, want %d", tt.tool, got, tt.want)
			}
		})
	}
}

func TestTierPolicy(t *testing.T) {
	tier := []struct {
		name string
		kind CheckKind
		want Tier
	}{
		{name: "envelope contract gates", kind: CheckEnvelopeContract, want: TierContract},
		{name: "per-tool non-emptiness gates", kind: CheckNonEmptyPerTool, want: TierContract},
		{name: "union non-emptiness gates", kind: CheckNonEmptyUnion, want: TierContract},
		{name: "query divergence gates", kind: CheckQueryDivergenceKind, want: TierContract},
		{name: "top rank flags", kind: CheckTopRank, want: TierRelevance},
		{name: "off-topic emptiness flags", kind: CheckOffTopicEmpty, want: TierRelevance},
		{name: "cross-language rescue flags", kind: CheckCrossLangRescue, want: TierRelevance},
		{name: "row cluster flags", kind: CheckRowCluster, want: TierRelevance},
		{name: "query emptiness flags", kind: CheckQueryEmptiness, want: TierRelevance},
	}
	for _, tt := range tier {
		t.Run(tt.name, func(t *testing.T) {
			if got := TierOf(tt.kind); got != tt.want {
				t.Fatalf("TierOf(%d) = %q, want %q", tt.kind, got, tt.want)
			}
		})
	}

	affects := []struct {
		tier   Tier
		strict bool
		want   bool
	}{
		{TierContract, false, true},
		{TierContract, true, true},
		{TierRelevance, false, false},
		{TierRelevance, true, true},
	}
	for _, tt := range affects {
		name := fmt.Sprintf("%s/strict=%v", tt.tier, tt.strict)
		t.Run(name, func(t *testing.T) {
			if got := AffectsExit(tt.tier, tt.strict); got != tt.want {
				t.Fatalf("AffectsExit(%s, %v) = %v, want %v", tt.tier, tt.strict, got, tt.want)
			}
		})
	}

	t.Run("unknown check kind stays in the non-gating tier", func(t *testing.T) {
		if got := TierOf(CheckKind(99)); got != TierRelevance {
			t.Fatalf("TierOf(unknown kind) = %q, want %q", got, TierRelevance)
		}
	})
	t.Run("unknown tier never affects the exit", func(t *testing.T) {
		if AffectsExit(Tier("unknown"), true) {
			t.Fatal("AffectsExit(unknown tier, strict) = true, want false")
		}
	})
}

func TestComputeRankGapAndPredicates(t *testing.T) {
	gap := []struct {
		name     string
		verdicts []RowVerdict
		want     RankGap
	}{
		{name: "expected on top", verdicts: []RowVerdict{RowExpected, RowWrong, RowWrong}, want: RankGap{BestExpectedRank: 1, BestWrongRank: 2, Gap: 1, Defined: true}},
		{name: "wrong on top gives a negative gap", verdicts: []RowVerdict{RowWrong, RowExpected}, want: RankGap{BestExpectedRank: 2, BestWrongRank: 1, Gap: -1, Defined: true}},
		{name: "only expected rows leaves the gap undefined", verdicts: []RowVerdict{RowExpected}, want: RankGap{BestExpectedRank: 1, BestWrongRank: 0, Gap: 0, Defined: false}},
		{name: "only wrong rows leaves the gap undefined", verdicts: []RowVerdict{RowWrong}, want: RankGap{BestExpectedRank: 0, BestWrongRank: 1, Gap: 0, Defined: false}},
		{name: "empty pool is the zero value", verdicts: nil, want: RankGap{}},
		{
			name:     "unclusterable rows occupy ranks but join neither side",
			verdicts: []RowVerdict{RowUnclusterable, RowExpected},
			want:     RankGap{BestExpectedRank: 2, BestWrongRank: 0, Gap: 0, Defined: false},
		},
		{
			name:     "unclusterable rows mid-pool keep ranks 1-based",
			verdicts: []RowVerdict{RowWrong, RowUnclusterable, RowExpected, RowWrong},
			want:     RankGap{BestExpectedRank: 3, BestWrongRank: 1, Gap: -2, Defined: true},
		},
	}
	for _, tt := range gap {
		t.Run(tt.name, func(t *testing.T) {
			if got := ComputeRankGap(tt.verdicts); got != tt.want {
				t.Fatalf("ComputeRankGap(%s) = %+v, want %+v", tt.name, got, tt.want)
			}
		})
	}

	topRank := []struct {
		name     string
		verdicts []RowVerdict
		want     bool
	}{
		{name: "expected on top", verdicts: []RowVerdict{RowExpected, RowWrong}, want: true},
		{name: "expected lower", verdicts: []RowVerdict{RowWrong, RowExpected}, want: false},
		{name: "empty pool", verdicts: nil, want: false},
		{name: "unclusterable on top", verdicts: []RowVerdict{RowUnclusterable, RowExpected}, want: false},
	}
	for _, tt := range topRank {
		t.Run(tt.name, func(t *testing.T) {
			if got := TopRankExpected(tt.verdicts); got != tt.want {
				t.Fatalf("TopRankExpected(%s) = %v, want %v", tt.name, got, tt.want)
			}
		})
	}

	anyExpected := []struct {
		name     string
		verdicts []RowVerdict
		want     bool
	}{
		{name: "expected anywhere", verdicts: []RowVerdict{RowWrong, RowExpected}, want: true},
		{name: "no expected row", verdicts: []RowVerdict{RowWrong, RowUnclusterable}, want: false},
		{name: "empty pool", verdicts: nil, want: false},
	}
	for _, tt := range anyExpected {
		t.Run(tt.name, func(t *testing.T) {
			if got := AnyExpectedRow(tt.verdicts); got != tt.want {
				t.Fatalf("AnyExpectedRow(%s) = %v, want %v", tt.name, got, tt.want)
			}
		})
	}
}

func TestCheckNonEmptiness(t *testing.T) {
	tests := []struct {
		name   string
		counts RoundCounts
		want   NonEmptinessResult
	}{
		{name: "all-empty round fails all three", counts: RoundCounts{NodeRows: 0, FactRows: 0}, want: NonEmptinessResult{NodesNonEmpty: false, FactsNonEmpty: false, UnionNonEmpty: false}},
		{name: "one fact row keeps facts and union alive", counts: RoundCounts{NodeRows: 0, FactRows: 1}, want: NonEmptinessResult{NodesNonEmpty: false, FactsNonEmpty: true, UnionNonEmpty: true}},
		{name: "one node row keeps nodes and union alive", counts: RoundCounts{NodeRows: 1, FactRows: 0}, want: NonEmptinessResult{NodesNonEmpty: true, FactsNonEmpty: false, UnionNonEmpty: true}},
		{name: "both tools non-empty passes all three", counts: RoundCounts{NodeRows: 2, FactRows: 3}, want: NonEmptinessResult{NodesNonEmpty: true, FactsNonEmpty: true, UnionNonEmpty: true}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := CheckNonEmptiness(tt.counts); got != tt.want {
				t.Fatalf("CheckNonEmptiness(%s) = %+v, want %+v", tt.name, got, tt.want)
			}
		})
	}
}

// uuidSet builds one query's row-UUID identity.
func uuidSet(uuids ...string) map[string]struct{} {
	set := make(map[string]struct{}, len(uuids))
	for _, uuid := range uuids {
		set[uuid] = struct{}{}
	}
	return set
}

func TestCheckQueryDivergence(t *testing.T) {
	tests := []struct {
		name string
		sets []QueryRowSet
		want DivergenceOutcome
	}{
		{
			name: "identical non-empty sets for a differing-cluster pair fail",
			sets: []QueryRowSet{
				{QueryID: "q1", ExpectedTopic: "bike", UUIDs: uuidSet("node-1", "fact-1")},
				{QueryID: "q2", ExpectedTopic: "chess", UUIDs: uuidSet("node-1", "fact-1")},
			},
			want: DivergenceFail,
		},
		{
			name: "differing sets for a differing-cluster pair pass",
			sets: []QueryRowSet{
				{QueryID: "q1", ExpectedTopic: "bike", UUIDs: uuidSet("node-1")},
				{QueryID: "q2", ExpectedTopic: "chess", UUIDs: uuidSet("node-1", "node-2")},
			},
			want: DivergencePass,
		},
		{
			name: "one empty and one non-empty set carry divergence evidence",
			sets: []QueryRowSet{
				{QueryID: "q1", ExpectedTopic: "bike", UUIDs: uuidSet()},
				{QueryID: "q2", ExpectedTopic: "chess", UUIDs: uuidSet("node-1")},
			},
			want: DivergencePass,
		},
		{
			name: "same-cluster identical pairs are ignored when one differing pair differs",
			sets: []QueryRowSet{
				{QueryID: "q1", ExpectedTopic: "bike", UUIDs: uuidSet("node-1")},
				{QueryID: "q2", ExpectedTopic: "bike", UUIDs: uuidSet("node-1")},
				{QueryID: "q3", ExpectedTopic: "chess", UUIDs: uuidSet("node-1", "node-2")},
			},
			want: DivergencePass,
		},
		{
			name: "only same-cluster pairs are not applicable",
			sets: []QueryRowSet{
				{QueryID: "q1", ExpectedTopic: "bike", UUIDs: uuidSet("node-1")},
				{QueryID: "q2", ExpectedTopic: "bike", UUIDs: uuidSet("node-1")},
			},
			want: DivergenceNotApplicable,
		},
		{
			name: "a single query has no pair",
			sets: []QueryRowSet{
				{QueryID: "q1", ExpectedTopic: "bike", UUIDs: uuidSet("node-1")},
			},
			want: DivergenceNotApplicable,
		},
		{
			name: "all-empty sets carry no divergence evidence (E19)",
			sets: []QueryRowSet{
				{QueryID: "q1", ExpectedTopic: "bike", UUIDs: uuidSet()},
				{QueryID: "q2", ExpectedTopic: "chess", UUIDs: uuidSet()},
			},
			want: DivergenceNotApplicable,
		},
		{
			name: "every qualifying pair identical fails",
			sets: []QueryRowSet{
				{QueryID: "q1", ExpectedTopic: "bike", UUIDs: uuidSet("node-1")},
				{QueryID: "q2", ExpectedTopic: "chess", UUIDs: uuidSet("node-1")},
				{QueryID: "q3", ExpectedTopic: "sourdough", UUIDs: uuidSet("node-1")},
			},
			want: DivergenceFail,
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			if got := CheckQueryDivergence(tt.sets); got != tt.want {
				t.Fatalf("CheckQueryDivergence(%s) = %d, want %d", tt.name, got, tt.want)
			}
		})
	}
}

func TestCheckAndDecodeFactsValidityMetadata(t *testing.T) {
	const row = `{"uuid":"fact","text":"assertion","source":{"uuid":"s"},"target":{"uuid":"t"},"validity_status":%q}`
	for _, status := range []string{"ended", "not_started", "within_stored_bounds", "unknown"} {
		t.Run(status, func(t *testing.T) {
			raw := fmt.Sprintf(`{"evaluated_at":"2026-11-18T00:00:00.123456789Z","basis":"as_of","results":[%s],"candidate_limit":6,"scan_limited":false,"truncated":true}`, fmt.Sprintf(row, status))
			facts, err := CheckAndDecodeFacts(raw, testCaps)
			if err != nil || len(facts) != 1 || facts[0].ValidityStatus != status {
				t.Fatalf("validity envelope decoded %v with error %v", facts, err)
			}
		})
	}
	const valid = `{"evaluated_at":"2026-11-18T00:00:00Z","basis":"server_time","results":[{"uuid":"fact","text":"assertion","source":{"uuid":"s"},"target":{"uuid":"t"},"validity_status":"unknown"}],"candidate_limit":6,"scan_limited":false,"truncated":false}`
	for _, tc := range []struct {
		name, from, to, field string
	}{
		{"missing evaluation", `"evaluated_at":"2026-11-18T00:00:00Z",`, "", "evaluated_at"},
		{"bad evaluation", "2026-11-18T00:00:00Z", "yesterday", "evaluated_at"},
		{"missing basis", `"basis":"server_time",`, "", "basis"},
		{"bad basis", "server_time", "processing", "basis"},
		{"missing status", `,"validity_status":"unknown"`, "", "validity_status"},
		{"bad status", "unknown", "current", "validity_status"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			_, err := CheckAndDecodeFacts(strings.Replace(valid, tc.from, tc.to, 1), testCaps)
			if err == nil || !strings.Contains(err.Error(), tc.field) {
				t.Fatalf("error = %v, want contract failure naming %s", err, tc.field)
			}
		})
	}
}
