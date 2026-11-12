// TASK-011 offline tests (INDEX erratum E33): the database-assertion helpers
// driven through a fake verification seam. They close the gap a review of the
// live-only assertions found: a countQuery whose error branch returns 0, nil
// compiles and leaves the offline suite green, while a live run would read a
// failed query as "nothing is there" and green a false isolation pass.
//
// No network, credentials, model, or container: records are constructed in
// memory, and the seam is the same recordQuery type production fills with
// TASK-008's queryRecords.
package main

import (
	"context"
	"errors"
	"strings"
	"testing"

	"github.com/neo4j/neo4j-go-driver/v5/neo4j"
)

// errDBQueryInjected is the failure the fake seam returns.
var errDBQueryInjected = errors.New("injected driver failure: connection refused")

// fakeDBAssertRun carries the two fields countQuery reads off the run. The
// driver stays nil: the fake seam never forwards it.
func fakeDBAssertRun() *run {
	return &run{stack: &stack{verifyDatabase: "memgraph"}}
}

// failingDBQuery is the erroring seam.
func failingDBQuery(context.Context, neo4j.DriverWithContext, string, string, map[string]any) ([]*neo4j.Record, error) {
	return nil, errDBQueryInjected
}

// dbQueryReturning is the fixed-result seam.
func dbQueryReturning(recs ...*neo4j.Record) recordQuery {
	return func(context.Context, neo4j.DriverWithContext, string, string, map[string]any) ([]*neo4j.Record, error) {
		return recs, nil
	}
}

// countRecord is one count row as the driver delivers it: an int64 under the
// "n" key countQuery reads.
func countRecord(n int64) *neo4j.Record {
	return &neo4j.Record{Keys: []string{"n"}, Values: []any{n}}
}

// TestCountQueryPropagatesQueryFailure pins the load-bearing property: a
// failed read is an error, never a zero count. Without it a dead container
// reads as an empty graph on every isolation assertion.
func TestCountQueryPropagatesQueryFailure(t *testing.T) {
	got, err := countQuery(context.TODO(), fakeDBAssertRun(), failingDBQuery, "entity-node", entityCountCypher, map[string]any{"group": "999000000001"})
	if err == nil {
		t.Fatalf("countQuery returned (count %d, nil) for a failed query; a failed read reported as zero makes every live isolation assertion pass over data it never saw — the error must propagate", got)
	}
	if got != 0 {
		t.Fatalf("countQuery returned count %d alongside its error; a caller that ignores the error must not receive a usable count", got)
	}
	for _, want := range []string{"entity-node", "memgraph", errDBQueryInjected.Error(), "rerun"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("countQuery's failure %q does not name %q; the message must name the statement, the endpoint, the cause, and the recovery", err.Error(), want)
		}
	}
}

// TestCountQueryRejectsNonSingleRowResults pins the row-count guard: a count
// aggregate that returns zero or many rows is a broken statement, not a zero
// count.
func TestCountQueryRejectsNonSingleRowResults(t *testing.T) {
	cases := []struct {
		name string
		recs []*neo4j.Record
		rows string
	}{
		{name: "zero rows", recs: nil, rows: "0 rows"},
		{name: "two rows", recs: []*neo4j.Record{countRecord(1), countRecord(2)}, rows: "2 rows"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got, err := countQuery(context.TODO(), fakeDBAssertRun(), dbQueryReturning(tc.recs...), "MENTIONS-edge", mentionsCountCypher, map[string]any{"group": "999000000001"})
			if err == nil {
				t.Fatalf("countQuery accepted a result of %s and returned (count %d, nil); only a single-row aggregate is a count, and a silent zero greens an assertion the statement never answered", tc.name, got)
			}
			for _, want := range []string{"MENTIONS-edge", tc.rows} {
				if !strings.Contains(err.Error(), want) {
					t.Errorf("countQuery's failure %q does not name %q; the message must name the statement and the observed row count", err.Error(), want)
				}
			}
		})
	}
}

// requireShapeError asserts an accessor rejected the record and that its
// message names the offending column.
func requireShapeError(t *testing.T, err error, column string) {
	t.Helper()
	if err == nil {
		t.Fatalf("the accessor accepted a record whose %q column does not match the statement's shape; a silent zero would let a live assertion pass on a statement it never answered", column)
	}
	if !strings.Contains(err.Error(), column) {
		t.Errorf("the shape error %q does not name the %q column; a failure must name the column the statement was expected to return", err.Error(), column)
	}
}

func TestRecordInt64ShapeErrors(t *testing.T) {
	t.Run("missing column", func(t *testing.T) {
		_, err := recordInt64(&neo4j.Record{Keys: []string{"other"}, Values: []any{int64(1)}}, "n")
		requireShapeError(t, err, "n")
	})
	t.Run("wrong type names the observed type", func(t *testing.T) {
		_, err := recordInt64(&neo4j.Record{Keys: []string{"n"}, Values: []any{"not-a-count"}}, "n")
		requireShapeError(t, err, "n")
		if err != nil && !strings.Contains(err.Error(), "string") {
			t.Errorf("the shape error %q does not name the observed type %q; the operator needs the type the statement actually returned", err.Error(), "string")
		}
	})
	t.Run("count read", func(t *testing.T) {
		got, err := recordInt64(countRecord(7), "n")
		if err != nil {
			t.Fatalf("recordInt64 rejected a well-shaped count row: %v", err)
		}
		if got != 7 {
			t.Fatalf("recordInt64 returned %d, want 7", got)
		}
	})
}

func TestRecordStringShapeErrors(t *testing.T) {
	t.Run("missing column", func(t *testing.T) {
		_, err := recordString(&neo4j.Record{Keys: []string{"other"}, Values: []any{"x"}}, "uuid")
		requireShapeError(t, err, "uuid")
	})
	t.Run("wrong type names the observed type", func(t *testing.T) {
		_, err := recordString(&neo4j.Record{Keys: []string{"uuid"}, Values: []any{int64(1)}}, "uuid")
		requireShapeError(t, err, "uuid")
		if err != nil && !strings.Contains(err.Error(), "int64") {
			t.Errorf("the shape error %q does not name the observed type %q; the operator needs the type the statement actually returned", err.Error(), "int64")
		}
	})
	t.Run("uuid read", func(t *testing.T) {
		const id = "11111111-1111-1111-1111-111111111111"
		got, err := recordString(&neo4j.Record{Keys: []string{"uuid"}, Values: []any{id}}, "uuid")
		if err != nil {
			t.Fatalf("recordString rejected a well-shaped uuid row: %v", err)
		}
		if got != id {
			t.Fatalf("recordString returned %q, want %q", got, id)
		}
	})
}
