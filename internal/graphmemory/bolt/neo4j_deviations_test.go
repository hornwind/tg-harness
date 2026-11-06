package bolt

import (
	"strings"
	"testing"
)

// neo4jDeviationFixtures covers every unit-classified row of the register:
// each entry executes the deviation's expectation, so a row without one fails
// the register test.
var neo4jDeviationFixtures = map[string]func(t *testing.T){
	"neo4j-operator-word": func(t *testing.T) {
		t.Helper()
		for _, query := range []string{"AND", "OR", "NOT"} {
			if !QueryIsEmptyMirrored(query, nil) {
				t.Fatalf("the operator word %q would reach the parser", query)
			}
		}
	},
	"neo4j-group-field": func(t *testing.T) {
		t.Helper()
		statement, params, err := Neo4jEntityFulltextStatement("(alpha)", 10, nil, neo4jFixturePartition)
		if err != nil {
			t.Fatalf("Neo4jEntityFulltextStatement: %v", err)
		}
		if strings.Contains(statement, "group_id:") {
			t.Fatalf("the statement scopes the group with an in-query field query:\n%s", statement)
		}
		if !strings.Contains(statement, "WHERE n.group_id = $group_id") || params["group_id"] != "g1" {
			t.Fatalf("the group scope is not a post-yield predicate:\n%s", statement)
		}
	},
	"neo4j-procedure-limit": func(t *testing.T) {
		t.Helper()
		statement, _, err := Neo4jFactFulltextStatement("(alpha)", 10, nil, neo4jFixturePartition)
		if err != nil {
			t.Fatalf("Neo4jFactFulltextStatement: %v", err)
		}
		if strings.Contains(statement, "{limit:") {
			t.Fatalf("the procedure carries an options limit:\n%s", statement)
		}
		if strings.Index(statement, "WHERE") > strings.Index(statement, "LIMIT $limit") {
			t.Fatalf("the Cypher limit does not follow the predicates:\n%s", statement)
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

// TestNeo4jDeviationRegisterIsComplete pins the register against the accepted
// rows of the decision record for this provider.
func TestNeo4jDeviationRegisterIsComplete(t *testing.T) {
	t.Parallel()
	wantIDs := []string{
		"neo4j-operator-word",
		"neo4j-group-field",
		"neo4j-procedure-limit",
		"shared-tokenization",
		"shared-token-budget",
	}
	if err := validateRegister("neo4j", Neo4jLexicalDeviations); err != nil {
		t.Fatalf("validateRegister: %v", err)
	}
	if err := checkRegisterAgainstRecord("neo4j", Neo4jLexicalDeviations, wantIDs); err != nil {
		t.Fatalf("the register does not match the accepted rows plus the adjudication derivation: %v", err)
	}
	if len(Neo4jLexicalDeviations) != len(wantIDs)+1 {
		t.Fatalf("the register holds %d rows, the accepted set plus the derivation holds %d", len(Neo4jLexicalDeviations), len(wantIDs)+1)
	}
}

// TestNeo4jDeviationRowsAreVerifiable proves every row carries usable evidence.
func TestNeo4jDeviationRowsAreVerifiable(t *testing.T) {
	t.Parallel()
	for _, row := range Neo4jLexicalDeviations {
		switch row.Verification {
		case VerifUnit:
			fixture, present := neo4jDeviationFixtures[row.ID]
			if !present {
				t.Fatalf("the unit row %q has no covering fixture", row.ID)
			}
			fixture(t)
		case VerifLive:
			if row.LiveCheckID == "" {
				t.Fatalf("the live row %q names no live check", row.ID)
			}
			if _, present := neo4jDeviationFixtures[row.ID]; present {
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
