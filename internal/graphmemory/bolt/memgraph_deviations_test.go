package bolt

import (
	"strings"
	"testing"
)

// memgraphDeviationFixtures covers every unit-classified row of the register:
// each entry executes the deviation's expectation, so a row without one fails
// the register test.
var memgraphDeviationFixtures = map[string]func(t *testing.T){
	"memgraph-all-field": func(t *testing.T) {
		t.Helper()
		body := RenderTantivyBody(SurvivingTokens("alpha delta"))
		if !strings.HasPrefix(body, "all:(") {
			t.Fatalf("the body %q is not catch-all qualified", body)
		}
	},
	"memgraph-or-body": func(t *testing.T) {
		t.Helper()
		if got := RenderTantivyBody([]string{"alpha", "delta"}); got != "all:(alpha OR delta)" {
			t.Fatalf("the OR body rendered as %q", got)
		}
	},
	"memgraph-property-documents": func(t *testing.T) {
		t.Helper()
		statement, _, err := MemgraphEntityFulltextStatement("all:(alpha)", 10, nil, memgraphFixturePartition)
		if err != nil {
			t.Fatalf("MemgraphEntityFulltextStatement: %v", err)
		}
		if !strings.Contains(statement, "max(row.score) AS score") {
			t.Fatalf("the statement does not collapse duplicate documents:\n%s", statement)
		}
	},
	"shared-token-budget": func(t *testing.T) {
		t.Helper()
		groups := []string{"g1", "g2", "g3"}
		if QueryIsEmptyMirrored(numberedWords(62), groups) {
			t.Fatal("a 126-token composition was treated as empty")
		}
		if !QueryIsEmptyMirrored(numberedWords(63), groups) {
			t.Fatal("a 128-token composition was dispatched")
		}
	},
}

// TestMemgraphDeviationRegisterIsComplete pins the register against the
// accepted rows of the decision record for this provider: the identifiers
// below are hand-transcribed from that record, and the register must hold
// exactly them.
func TestMemgraphDeviationRegisterIsComplete(t *testing.T) {
	t.Parallel()
	wantIDs := []string{
		"memgraph-all-field",
		"memgraph-or-body",
		"memgraph-default-limit",
		"memgraph-property-documents",
		"shared-tokenization",
		"shared-token-budget",
	}
	if err := validateRegister("memgraph", MemgraphLexicalDeviations); err != nil {
		t.Fatalf("validateRegister: %v", err)
	}
	if err := checkRegisterAgainstRecord("memgraph", MemgraphLexicalDeviations, wantIDs); err != nil {
		t.Fatalf("the register does not match the accepted rows plus the adjudication derivation: %v", err)
	}
	if len(MemgraphLexicalDeviations) != len(wantIDs)+1 {
		t.Fatalf("the register holds %d rows, the accepted set plus the derivation holds %d", len(MemgraphLexicalDeviations), len(wantIDs)+1)
	}
}

// TestMemgraphDeviationRowsAreVerifiable proves every row carries usable
// evidence: a unit row executes its fixture, and a live row names its check.
func TestMemgraphDeviationRowsAreVerifiable(t *testing.T) {
	t.Parallel()
	for _, row := range MemgraphLexicalDeviations {
		switch row.Verification {
		case VerifUnit:
			fixture, present := memgraphDeviationFixtures[row.ID]
			if !present {
				t.Fatalf("the unit row %q has no covering fixture", row.ID)
			}
			fixture(t)
		case VerifLive:
			if row.LiveCheckID == "" {
				t.Fatalf("the live row %q names no live check", row.ID)
			}
			if _, present := memgraphDeviationFixtures[row.ID]; present {
				t.Fatalf("the live row %q also claims a unit fixture", row.ID)
			}
		default:
			t.Fatalf("the row %q carries the verification %q", row.ID, row.Verification)
		}
		if row.Example == "" || row.Downstream == "" {
			t.Fatalf("the row %q carries no example or no downstream effect", row.ID)
		}
	}
}

// TestMemgraphDeviationRegisterRejectsUnverifiableRows pins the register's own
// guard: an unclassified row, a duplicate and a live row without a check are
// all rejected, so a semantic hole cannot ship silently.
func TestMemgraphDeviationRegisterRejectsUnverifiableRows(t *testing.T) {
	t.Parallel()
	base := Deviation{ID: "row", Source: sourceDecisionRecord, Scope: "shared", Kind: "operator", Example: "e", Downstream: "d", Verification: VerifUnit}
	cases := map[string][]Deviation{
		"empty register":           {},
		"missing identifier":       {{Scope: "shared", Kind: "operator", Verification: VerifUnit}},
		"unclassified row":         {{ID: "row", Verification: "maybe"}},
		"duplicate identifier":     {base, base},
		"live row without check":   {{ID: "row", Verification: VerifLive}},
		"unit row with live check": {{ID: "row", Source: sourceDecisionRecord, Verification: VerifUnit, LiveCheckID: "L1"}},
		"unsourced row":            {{ID: "row", Verification: VerifUnit}},
	}
	for name, rows := range cases {
		t.Run(name, func(t *testing.T) {
			t.Parallel()
			if err := validateRegister("memgraph", rows); err == nil {
				t.Fatalf("validateRegister accepted %s", name)
			}
		})
	}
	if err := validateRegister("memgraph", []Deviation{base}); err != nil {
		t.Fatalf("validateRegister rejected a valid register: %v", err)
	}
}
