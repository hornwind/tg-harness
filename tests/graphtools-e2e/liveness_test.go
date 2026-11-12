// TASK-019 offline tests (erratum E25): the runbook roster parser, the roster
// comparison, the injection override, and the injection-copy rule. No network,
// credentials, model, or container.
//
// These cover exactly the logic that could silently turn a run vacuously green:
// a parser that returns an empty roster, a comparison that passes on empty, and
// an injection that no-ops instead of failing. Chat selection is the landed
// (*fixture).chatID (TASK-003), tested there; this file adds no resolver test.
package main

import (
	"fmt"
	"os"
	"slices"
	"strings"
	"testing"
)

// indexRoster is the integrated scenario roster from the task index, in table
// order. It is the independent expectation the committed runbook literal is
// checked against, name by name.
var indexRoster = []string{
	"contract-scope-guard",
	"contract-arg-validation",
	"contract-schema-presence",
	"contract-no-model-call",
	"ingest-submit",
	"ingest-drain",
	"ingest-extraction-gate",
	"ingest-episodes-listing",
	"ingest-db-verify",
	"ingest-cross-scope",
	"search-retrieval",
	"search-non-emptiness",
	"search-query-divergence",
	"mutate-triplet",
	"mutate-edge-delete",
	"mutate-node-delete",
	"mutate-episode-delete",
	"mutate-episode-limits",
	"mutate-post-delete-search",
	"roster-pin",
}

// TestParseRunbookRoster pins the parser against the REAL committed literal. A
// synthetic contiguous table is not sufficient: the real one has a blank line
// and a multi-line HTML comment between the heading and the table (a parser
// stopping at the first blank line reads nothing), and its first column is the
// row number (a positional read returns "1", "2", ...).
func TestParseRunbookRoster(t *testing.T) {
	content, err := os.ReadFile("README.md")
	if err != nil {
		t.Fatalf("cannot read the committed runbook README.md from the package directory: %v", err)
	}

	got, err := parseRunbookRoster(content)
	if err != nil {
		t.Fatalf("parseRunbookRoster rejected the committed runbook: %v", err)
	}
	if !slices.Equal(got, indexRoster) {
		t.Fatalf("parsed roster is not the integrated 20-name roster in order:\n got: %v\nwant: %v", got, indexRoster)
	}

	// The same comparison the runtime pin performs, checked offline so a drifted
	// literal fails at test time instead of only on a live unfiltered run.
	if err := compareRoster(got, scenarioNames(scenarioTable(&run{}))); err != nil {
		t.Fatalf("the committed roster literal does not match the scenario table: %v", err)
	}
}

func TestParseRunbookRosterDefects(t *testing.T) {
	tests := []struct {
		name    string
		content string
		want    string
	}{
		{
			name:    "missing heading",
			content: "# Runbook\n\n## Commands\n\n    make graphtools-e2e\n",
			want:    "has no",
		},
		{
			name:    "heading without a table",
			content: "## Scenario roster\n\nProse instead of a table.\n",
			want:    "not followed by a markdown table",
		},
		{
			name:    "missing Scenario column",
			content: "## Scenario roster\n\n| # | Purpose |\n|---|---------|\n| 1 | a thing |\n",
			want:    "no Scenario column",
		},
		{
			name:    "empty table",
			content: "## Scenario roster\n\n| # | Scenario | Purpose |\n|---|----------|---------|\n\n## Next\n",
			want:    "no scenario rows",
		},
		{
			name:    "row shorter than the Scenario column",
			content: "## Scenario roster\n\n| # | Scenario | Purpose |\n|---|----------|---------|\n| 1 |\n",
			want:    "no value in the Scenario column",
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			names, err := parseRunbookRoster([]byte(tt.content))
			if err == nil {
				t.Fatalf("parseRunbookRoster accepted a defective runbook and returned %v; a silent empty roster would make the pin vacuous", names)
			}
			if !strings.Contains(err.Error(), tt.want) {
				t.Errorf("error %q does not name the defect %q", err.Error(), tt.want)
			}
			if !strings.Contains(err.Error(), "## Scenario roster") {
				t.Errorf("error %q carries no recovery clause naming the roster table", err.Error())
			}
		})
	}
}

// TestParseRunbookRosterShape covers the parser's success shape on synthetic
// bytes: the multi-line HTML comment and blank line before the table are
// skipped, the separator row is skipped, the Scenario column is read by header
// name, and a later section's table is ignored.
func TestParseRunbookRosterShape(t *testing.T) {
	content := `## Scenario roster

<!-- comment line
     spanning two lines -->

| # | Scenario | Purpose |
|---|----------|---------|
| 1 | alpha | first |
| 2 | beta | second |

## Next

| x | Scenario |
|---|---|
| 3 | gamma |
`

	got, err := parseRunbookRoster([]byte(content))
	if err != nil {
		t.Fatalf("parseRunbookRoster rejected a well-formed roster: %v", err)
	}
	if want := []string{"alpha", "beta"}; !slices.Equal(got, want) {
		t.Fatalf("parsed roster is %v, want %v (the row number column must be ignored and the trailing section's table must not be read)", got, want)
	}
}

// TestCompareRoster proves the pin can go red. A comparison that only ever
// passes is the failure mode the whole liveness proof exists to exclude, so
// every drift class is exercised: missing, extra, reordered, and empty.
func TestCompareRoster(t *testing.T) {
	equal := []string{"a", "b", "c"}

	tests := []struct {
		name     string
		expected []string
		observed []string
		want     string
	}{
		{name: "identical rosters pass", expected: equal, observed: []string{"a", "b", "c"}},
		{name: "missing name", expected: equal, observed: []string{"a", "b"}, want: "not in the table: [c]"},
		{name: "extra name", expected: equal, observed: []string{"a", "b", "c", "d"}, want: "not in the literal: [d]"},
		{name: "reordered names", expected: equal, observed: []string{"b", "a", "c"}, want: "first order difference at position 0"},
		{name: "empty literal", expected: nil, observed: equal, want: "empty roster"},
		{name: "empty table", expected: equal, observed: nil, want: "empty roster"},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			err := compareRoster(tt.expected, tt.observed)
			if tt.want == "" {
				if err != nil {
					t.Fatalf("identical rosters were reported as drift: %v", err)
				}
				return
			}
			if err == nil {
				t.Fatalf("compareRoster accepted the %s drift and reported no failure", tt.name)
			}
			if !strings.Contains(err.Error(), tt.want) {
				t.Errorf("error %q does not report %q", err.Error(), tt.want)
			}
		})
	}
}

// TestRosterPinGoesRedOnRenamedScenario is the offline twin of the live
// mutation proof: renaming one literal row (the scratch-copy rename the live
// gate performs) must fail against the real scenario table. A pin that survived
// a rename would be exactly the vacuous check it exists to rule out.
func TestRosterPinGoesRedOnRenamedScenario(t *testing.T) {
	literal := slices.Clone(indexRoster)
	literal[10] = "search-retrieval-renamed"

	err := compareRoster(literal, scenarioNames(scenarioTable(&run{})))
	if err == nil {
		t.Fatal("a renamed literal row passed the roster comparison; the pin cannot detect roster drift")
	}
	for _, want := range []string{"search-retrieval-renamed", "search-retrieval"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q does not list %q", err.Error(), want)
		}
	}
}

// TestResolveInjectedExpectation covers the override contract: an empty option
// is a no-op, an eligible target returns the impossible cluster, a non-target is
// left alone, and every ineligible value is a loud error rather than a silent
// no-op. The eligible-set construction is pinned separately because a fixture
// shape change must be visible here, not discovered on a live run.
func TestResolveInjectedExpectation(t *testing.T) {
	eligible := []string{"q01", "q02", "q03"}

	tests := []struct {
		name         string
		queryID      string
		labeled      string
		inject       string
		eligibleIDs  []string
		wantCluster  string
		wantErrParts []string
	}{
		{
			name:        "no injection leaves the label alone",
			queryID:     "q01",
			labeled:     "passwords",
			wantCluster: "passwords",
		},
		{
			name:        "injection on the targeted topical query",
			queryID:     "q01",
			labeled:     "passwords",
			inject:      "q01",
			eligibleIDs: eligible,
			wantCluster: impossibleCluster,
		},
		{
			name:        "injection targets another query",
			queryID:     "q02",
			labeled:     "aquarium",
			inject:      "q01",
			eligibleIDs: eligible,
			wantCluster: "aquarium",
		},
		{
			name:         "unknown query id is rejected",
			queryID:      "q01",
			labeled:      "passwords",
			inject:       "q99",
			eligibleIDs:  eligible,
			wantErrParts: []string{"--inject-failure", "q99", "q01,q02,q03"},
		},
		{
			name:         "off-topic control is rejected",
			queryID:      "q01",
			labeled:      "passwords",
			inject:       "c1",
			eligibleIDs:  eligible,
			wantErrParts: []string{"--inject-failure", "c1"},
		},
		{
			name:         "probe is rejected",
			queryID:      "q01",
			labeled:      "passwords",
			inject:       "p1",
			eligibleIDs:  eligible,
			wantErrParts: []string{"--inject-failure", "p1"},
		},
		{
			name:         "exempt-active query is rejected",
			queryID:      "q01",
			labeled:      "passwords",
			inject:       "q05",
			eligibleIDs:  eligible,
			wantErrParts: []string{"--inject-failure", "q05"},
		},
		{
			name:         "empty eligible set is reported, not silently accepted",
			queryID:      "q01",
			labeled:      "passwords",
			inject:       "q01",
			wantErrParts: []string{"--inject-failure", "none are eligible"},
		},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got, err := resolveInjectedExpectation(tt.queryID, tt.labeled, tt.inject, tt.eligibleIDs)
			if len(tt.wantErrParts) > 0 {
				if err == nil {
					t.Fatalf("resolveInjectedExpectation accepted the ineligible target %q and returned %q", tt.inject, got)
				}
				for _, part := range tt.wantErrParts {
					if !strings.Contains(err.Error(), part) {
						t.Errorf("error %q does not name %q", err.Error(), part)
					}
				}
				return
			}
			if err != nil {
				t.Fatalf("resolveInjectedExpectation returned an unexpected error: %v", err)
			}
			if got != tt.wantCluster {
				t.Errorf("expected cluster is %q, want %q", got, tt.wantCluster)
			}
		})
	}
}

// TestEligibleInjectionIDs pins the constructor the caller feeds
// resolveInjectedExpectation with. The fixture-shape rows mirror the committed
// corpus: the c1/c2 controls expect NONE, the probes expect real topics, and
// q05/q11 carry the conditional chain-wear exemption.
func TestEligibleInjectionIDs(t *testing.T) {
	queries := syntheticQueries()

	topical := make([]string, 0, 12)
	for i := range 12 {
		topical = append(topical, fmt.Sprintf("q%02d", i+1))
	}
	withoutExempt := slices.DeleteFunc(slices.Clone(topical), func(id string) bool {
		return id == "q05" || id == "q11"
	})

	tests := []struct {
		name             string
		chainWearPresent bool
		want             []string
	}{
		{name: "anchor absent excludes the actively exempt queries", chainWearPresent: false, want: withoutExempt},
		{name: "anchor present makes them eligible again", chainWearPresent: true, want: topical},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			got := eligibleInjectionIDs(queries, tt.chainWearPresent)
			if !slices.Equal(got, tt.want) {
				t.Fatalf("eligible ids are %v, want %v", got, tt.want)
			}
		})
	}
}

// TestResolveRoundQueryCopiesRow pins the injection-copy rule: the override
// lands on the returned copy and the loaded fixture stays byte-identical, so the
// corpus fingerprint of an injected run equals the baseline run's.
func TestResolveRoundQueryCopiesRow(t *testing.T) {
	queries := syntheticQueries()
	before := slices.Clone(queries)
	f := &fixture{Queries: queries}
	r := &run{fixture: f, opts: options{InjectFailure: "q01"}}

	got, err := resolveRoundQuery(r, f.Queries[0])
	if err != nil {
		t.Fatalf("resolveRoundQuery rejected the eligible injection q01: %v", err)
	}
	if got.Expect != impossibleCluster {
		t.Errorf("resolved expectation is %q, want the injected impossible cluster %q", got.Expect, impossibleCluster)
	}
	if !slices.Equal(f.Queries, before) {
		t.Errorf("the loaded fixture was mutated: before %v, after %v", before, f.Queries)
	}

	// A second query keeps its own label: only the targeted row is overridden.
	got, err = resolveRoundQuery(r, f.Queries[1])
	if err != nil {
		t.Fatalf("resolveRoundQuery failed on an untargeted row: %v", err)
	}
	if got.Expect != before[1].Expect {
		t.Errorf("untargeted row expectation is %q, want the fixture label %q", got.Expect, before[1].Expect)
	}
}

// TestResolveRoundQueryRejectsUnknownInjection checks the round's entry point
// aborts loudly instead of running a demonstration that exercises nothing.
func TestResolveRoundQueryRejectsUnknownInjection(t *testing.T) {
	f := &fixture{Queries: syntheticQueries()}
	r := &run{fixture: f, opts: options{InjectFailure: "nope"}}

	if _, err := resolveRoundQuery(r, f.Queries[0]); err == nil {
		t.Fatal("resolveRoundQuery accepted an unknown injection target; a silently ignored injection makes the demonstration vacuous")
	}
}

// TestScenarioRosterPinFilteredRun pins the filter exemption: a filtered run
// records not-applicable instead of comparing. The observed side stays the full
// scenario table, never the selected subset.
func TestScenarioRosterPinFilteredRun(t *testing.T) {
	r := &run{filtered: true}
	if err := scenarioRosterPin(t.Context(), r); err != nil {
		t.Fatalf("scenarioRosterPin failed on a filtered run: %v", err)
	}
	if len(r.observations) != 1 {
		t.Fatalf("filtered run recorded %d observation(s), want exactly the exemption record", len(r.observations))
	}
	obs := r.observations[0]
	if obs.Verdict != VerdictNotApplicable {
		t.Errorf("filtered-run verdict is %q, want %q", obs.Verdict, VerdictNotApplicable)
	}
	if obs.Scenario != scenarioNameRosterPin {
		t.Errorf("observation scenario is %q, want %q", obs.Scenario, scenarioNameRosterPin)
	}
	if !strings.Contains(obs.Reason, "filtered run") {
		t.Errorf("reason %q does not state the filter exemption", obs.Reason)
	}
}

// syntheticQueries mirrors the committed fixture's query shape: twelve topical
// rows q01..q12, two NONE off-topic controls, and two single-token probes.
func syntheticQueries() []queryRow {
	queries := make([]queryRow, 0, 16)
	for i := range 12 {
		n := i + 1
		queries = append(queries, queryRow{
			ID:              fmt.Sprintf("q%02d", n),
			Expect:          "topic",
			ChainWearExempt: n == 5 || n == 11,
		})
	}
	for _, id := range []string{"c1", "c2"} {
		queries = append(queries, queryRow{ID: id, Expect: clusterNone})
	}
	for _, id := range []string{"p1", "p2"} {
		queries = append(queries, queryRow{ID: id, Expect: "topic"})
	}
	return queries
}

// scenarioNames projects a scenario table onto its ordered names.
func scenarioNames(table []scenario) []string {
	names := make([]string, 0, len(table))
	for _, sc := range table {
		names = append(names, sc.name)
	}
	return names
}
