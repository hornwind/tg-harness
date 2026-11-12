// TASK-010 offline tests: the drain predicate against a fake journal store
// that encodes rows with the REAL bboltstor codec, reuses one raw buffer
// across visits, and scribbles it after each visit (simulating bbolt mmap
// byte reuse), plus the extraction-gate decision boundary and the
// no-submitted-UUIDs scenario guards. No network, credentials, model, or
// container.
package main

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
)

// drainTestChatID is the fake chat every test drains; the canonical group
// comes from the production spelling helper, never a hand-typed literal.
const drainTestChatID int64 = 4242

// drainTestBase is the fake clock's epoch and every row's AcceptedAt.
func drainTestBase() time.Time {
	return time.Date(2026, 11, 12, 12, 0, 0, 0, time.UTC)
}

const (
	drainUUIDA = "11111111-1111-1111-1111-111111111111"
	drainUUIDB = "22222222-2222-2222-2222-222222222222"
)

// fakeJournalStore scripts one snapshot per poll (the last repeats). It
// encodes rows with the REAL bboltstor.EncodeJournalRow, hands visit a
// SHARED buffer, and scribbles the buffer after each visit returns —
// simulating bbolt mmap reuse so retained raw bytes would corrupt.
type fakeJournalStore struct {
	snapshots   [][]bboltstor.JournalRow
	poll        int
	err         error           // enumeration error injection
	corruptKeys map[string]bool // emit invalid JSON for these keys
	buf         []byte
	visits      int
}

func (f *fakeJournalStore) ForEachChatJournalRow(chatID int64, visit func(key string, raw []byte) error) error {
	if f.err != nil {
		return f.err
	}
	snap := f.snapshots[min(f.poll, len(f.snapshots)-1)]
	f.poll++
	for _, row := range snap {
		raw, err := bboltstor.EncodeJournalRow(row)
		if err != nil {
			return fmt.Errorf("fakeJournalStore: building row %s failed: %w", row.UUID, err)
		}
		if f.corruptKeys[row.UUID] {
			raw = []byte("{invalid")
		}
		f.buf = append(f.buf[:0], raw...)
		f.visits++
		verr := visit(row.UUID, f.buf)
		for i := range f.buf {
			f.buf[i] = 0xFF
		}
		if verr != nil {
			return verr
		}
	}
	return nil
}

// fakeClock advances only through pause, so a 65m deadline or a 6m span
// costs microseconds. The drain is synchronous; no background loop touches
// the clock, so -race is clean.
type fakeClock struct{ t time.Time }

func (c *fakeClock) now() time.Time { return c.t }

func (c *fakeClock) pause(_ context.Context, d time.Duration) error {
	c.t = c.t.Add(d)
	return nil
}

// drainTestRow builds a valid wire row: Version 1, canonical group from the
// chat ID, nonzero Sequence, Name/Content non-empty, Actor.Kind set,
// MutationStarted explicit, ReferenceTime/CreatedAt/UpdatedAt nonzero.
func drainTestRow(id, state string, attempt int) bboltstor.JournalRow {
	started := true
	return bboltstor.JournalRow{
		Version:         bboltstor.JournalEntryVersion,
		UUID:            id,
		Group:           groupKey(drainTestChatID),
		Sequence:        1,
		Name:            fmt.Sprintf("episode-%s", id),
		Content:         "synthetic drain test body",
		Actor:           bboltstor.JournalActor{Kind: "character", ID: groupKey(drainTestChatID)},
		State:           state,
		MutationStarted: &started,
		AttemptCount:    attempt,
		ReferenceTime:   drainTestBase(),
		CreatedAt:       drainTestBase(),
		UpdatedAt:       drainTestBase(),
	}
}

func drainTestSubmitted(ids ...string) map[string]episodeRef {
	m := make(map[string]episodeRef, len(ids))
	for _, id := range ids {
		m[id] = episodeRef{Topic: "bike", AcceptedAt: drainTestBase()}
	}
	return m
}

func drainTestOpts(clk *fakeClock, deadline, pollInterval, jobTimeout time.Duration) drainOptions {
	return drainOptions{
		deadline:     deadline,
		pollInterval: pollInterval,
		jobTimeout:   jobTimeout,
		now:          clk.now,
		pause:        clk.pause,
	}
}

// stdDrainOpts is the production-shaped timing: 65m round, 2s polls, 5m
// per-attempt ceiling.
func stdDrainOpts(clk *fakeClock) drainOptions {
	return drainTestOpts(clk, 65*time.Minute, 2*time.Second, 5*time.Minute)
}

func TestDrainFirstPollZeroVisitsIsHarnessError(t *testing.T) {
	store := &fakeJournalStore{snapshots: [][]bboltstor.JournalRow{{}}}
	clk := &fakeClock{t: drainTestBase()}
	_, err := drainJournal(context.Background(), store, drainTestChatID, drainTestSubmitted(drainUUIDA), stdDrainOpts(clk))
	if err == nil {
		t.Fatal("an empty first scan completed the drain; zero visits on the first poll is a harness error even though acceptance succeeded")
	}
	if !strings.Contains(err.Error(), "harness") || !strings.Contains(err.Error(), "zero rows") {
		t.Errorf("the harness error does not distinguish a zero-visit first scan: %v", err)
	}
	if !strings.Contains(err.Error(), groupKey(drainTestChatID)) {
		t.Errorf("the harness error does not name the chat's exact decimal ID: %v", err)
	}
	if store.poll != 1 {
		t.Errorf("the drain took %d polls on a first-scan harness error, want exactly 1", store.poll)
	}
}

func TestDrainFirstPollUnrelatedRowsIsHarnessError(t *testing.T) {
	unrelated := drainTestRow("99999999-9999-9999-9999-999999999999", bboltstor.JournalStatePending, 0)
	store := &fakeJournalStore{snapshots: [][]bboltstor.JournalRow{{unrelated}}}
	clk := &fakeClock{t: drainTestBase()}
	_, err := drainJournal(context.Background(), store, drainTestChatID, drainTestSubmitted(drainUUIDA), stdDrainOpts(clk))
	if err == nil {
		t.Fatal("a first scan visiting only non-submitted UUIDs completed the drain; that is the same harness error as an empty scan")
	}
	if !strings.Contains(err.Error(), "harness") || !strings.Contains(err.Error(), "none carried a submitted episode UUID") {
		t.Errorf("the harness error does not distinguish visits-without-submitted-UUIDs: %v", err)
	}
	if store.visits != 1 || store.poll != 1 {
		t.Errorf("store saw %d visits over %d polls, want 1 visit over 1 poll", store.visits, store.poll)
	}
}

func TestDrainLaterPollZeroVisitsIsCompletion(t *testing.T) {
	store := &fakeJournalStore{snapshots: [][]bboltstor.JournalRow{
		{drainTestRow(drainUUIDA, bboltstor.JournalStatePending, 0)},
		{},
	}}
	clk := &fakeClock{t: drainTestBase()}
	res, err := drainJournal(context.Background(), store, drainTestChatID, drainTestSubmitted(drainUUIDA), stdDrainOpts(clk))
	if err != nil {
		t.Fatalf("a later empty scan must complete the drain after positive presence, got: %v", err)
	}
	if len(res.records) != 1 || res.records[0].TerminalState != drainTerminalAbsent {
		t.Fatalf("records are %+v, want one record terminal %q", res.records, drainTerminalAbsent)
	}
	if store.poll != 2 {
		t.Errorf("the drain took %d polls, want 2 (presence then absence)", store.poll)
	}
}

func TestDrainPendingAndInFlightAreNotTerminal(t *testing.T) {
	store := &fakeJournalStore{snapshots: [][]bboltstor.JournalRow{
		{drainTestRow(drainUUIDA, bboltstor.JournalStatePending, 0)},
		{drainTestRow(drainUUIDA, bboltstor.JournalStateInFlight, 1)},
		{drainTestRow(drainUUIDA, bboltstor.JournalStateInFlight, 1)},
		{},
	}}
	clk := &fakeClock{t: drainTestBase()}
	res, err := drainJournal(context.Background(), store, drainTestChatID, drainTestSubmitted(drainUUIDA), stdDrainOpts(clk))
	if err != nil {
		t.Fatalf("pending and in-flight rows must keep the drain polling, got: %v", err)
	}
	if store.poll != 4 {
		t.Errorf("the drain took %d polls, want 4 (it must not exit on pending or in-flight)", store.poll)
	}
	if res.records[0].TerminalState != drainTerminalAbsent {
		t.Errorf("terminal state is %q, want %q after disappearance", res.records[0].TerminalState, drainTerminalAbsent)
	}
}

func TestDrainCompletedCleanupIsNotTerminal(t *testing.T) {
	store := &fakeJournalStore{snapshots: [][]bboltstor.JournalRow{
		{drainTestRow(drainUUIDA, bboltstor.JournalStateCompletedCleanup, 1)},
		{drainTestRow(drainUUIDA, bboltstor.JournalStateCompletedCleanup, 1)},
		{},
	}}
	clk := &fakeClock{t: drainTestBase()}
	res, err := drainJournal(context.Background(), store, drainTestChatID, drainTestSubmitted(drainUUIDA), stdDrainOpts(clk))
	if err != nil {
		t.Fatalf("a transient completed-cleanup row must keep the drain polling, got: %v", err)
	}
	if store.poll != 3 {
		t.Errorf("the drain took %d polls, want 3 (completed-cleanup is not terminal)", store.poll)
	}
	if res.records[0].TerminalState != drainTerminalAbsent {
		t.Errorf("terminal state is %q, want %q after the cleanup row is deleted", res.records[0].TerminalState, drainTerminalAbsent)
	}
}

func TestDrainFailedRowExitsImmediatelyCarryingState(t *testing.T) {
	failed := drainTestRow(drainUUIDA, bboltstor.JournalStateFailed, 2)
	failed.LastErrorKind = "model-error"
	failed.LastErrorMessage = "model call exceeded the ceiling"
	store := &fakeJournalStore{snapshots: [][]bboltstor.JournalRow{
		{drainTestRow(drainUUIDA, bboltstor.JournalStatePending, 0)},
		{failed},
	}}
	clk := &fakeClock{t: drainTestBase()}
	res, err := drainJournal(context.Background(), store, drainTestChatID, drainTestSubmitted(drainUUIDA), stdDrainOpts(clk))
	if err == nil {
		t.Fatal("a failed row must end the drain with a contract failure, never success")
	}
	for _, token := range []string{drainUUIDA, bboltstor.JournalStateFailed, "model-error", "inspect the journal row"} {
		if !strings.Contains(err.Error(), token) {
			t.Errorf("the failure does not carry %q: %v", token, err)
		}
	}
	if store.poll != 2 {
		t.Errorf("the drain took %d polls, want 2 (immediate exit on the observing poll, not the deadline)", store.poll)
	}
	if elapsed := clk.t.Sub(drainTestBase()); elapsed != 2*time.Second {
		t.Errorf("the fake clock advanced %s, want 2s — the exit is far before the 65m deadline", elapsed)
	}
	if len(res.records) != 1 {
		t.Fatalf("records are %+v, want the failed episode's record", res.records)
	}
	rec := res.records[0]
	if rec.TerminalState != bboltstor.JournalStateFailed || rec.LastErrorKind != "model-error" || rec.AttemptCount != 2 {
		t.Errorf("the failed record is %+v, want state %q, kind %q, attempts 2", rec, bboltstor.JournalStateFailed, "model-error")
	}
}

func TestDrainQuarantinedRowExitsImmediatelyCarryingState(t *testing.T) {
	quarantined := drainTestRow(drainUUIDA, bboltstor.JournalStateNeedsReconciliation, 1)
	quarantined.LastErrorKind = "engine-error"
	store := &fakeJournalStore{snapshots: [][]bboltstor.JournalRow{
		{drainTestRow(drainUUIDA, bboltstor.JournalStatePending, 0)},
		{quarantined},
	}}
	clk := &fakeClock{t: drainTestBase()}
	res, err := drainJournal(context.Background(), store, drainTestChatID, drainTestSubmitted(drainUUIDA), stdDrainOpts(clk))
	if err == nil {
		t.Fatal("a quarantined row must end the drain with a contract failure, never success")
	}
	for _, token := range []string{drainUUIDA, bboltstor.JournalStateNeedsReconciliation, "blocks the chat"} {
		if !strings.Contains(err.Error(), token) {
			t.Errorf("the failure does not carry %q: %v", token, err)
		}
	}
	if store.poll != 2 {
		t.Errorf("the drain took %d polls, want 2 (immediate exit, not a deadline timeout)", store.poll)
	}
	if len(res.records) != 1 || res.records[0].TerminalState != bboltstor.JournalStateNeedsReconciliation {
		t.Fatalf("records are %+v, want one record terminal %q", res.records, bboltstor.JournalStateNeedsReconciliation)
	}
}

func TestDrainRetainedRowBytesAreCopied(t *testing.T) {
	store := &fakeJournalStore{snapshots: [][]bboltstor.JournalRow{
		{
			drainTestRow(drainUUIDA, bboltstor.JournalStatePending, 0),
			drainTestRow(drainUUIDB, bboltstor.JournalStatePending, 0),
		},
		{
			drainTestRow(drainUUIDA, bboltstor.JournalStateInFlight, 1),
			drainTestRow(drainUUIDB, bboltstor.JournalStateInFlight, 1),
		},
		{},
	}}
	clk := &fakeClock{t: drainTestBase()}
	res, err := drainJournal(context.Background(), store, drainTestChatID, drainTestSubmitted(drainUUIDA, drainUUIDB), stdDrainOpts(clk))
	if err != nil {
		t.Fatalf("the drain failed against the scribbling store: %v", err)
	}
	if store.visits != 4 {
		t.Errorf("the store recorded %d visits, want 4 (2 rows x 2 non-empty polls)", store.visits)
	}
	if len(res.records) != 2 {
		t.Fatalf("records are %+v, want one per submitted UUID", res.records)
	}
	// Records are UUID-sorted; both must carry their own UUID and the
	// terminal absent state despite the shared, scribbled raw buffer.
	if res.records[0].UUID != drainUUIDA || res.records[1].UUID != drainUUIDB {
		t.Errorf("records keyed by visit position or corrupted: %+v", res.records)
	}
	for _, rec := range res.records {
		if rec.TerminalState != drainTerminalAbsent {
			t.Errorf("record %s has terminal state %q, want %q", rec.UUID, rec.TerminalState, drainTerminalAbsent)
		}
	}
}

func TestDrainDeadlineCarriesLastObservedState(t *testing.T) {
	store := &fakeJournalStore{snapshots: [][]bboltstor.JournalRow{
		{drainTestRow(drainUUIDA, bboltstor.JournalStatePending, 0)},
	}} // the last snapshot repeats: the row never completes
	clk := &fakeClock{t: drainTestBase()}
	res, err := drainJournal(context.Background(), store, drainTestChatID, drainTestSubmitted(drainUUIDA),
		drainTestOpts(clk, 6*time.Second, 2*time.Second, 5*time.Minute))
	if err == nil {
		t.Fatal("an always-pending row must exhaust the deadline as a contract failure")
	}
	for _, token := range []string{drainUUIDA, bboltstor.JournalStatePending, "6s"} {
		if !strings.Contains(err.Error(), token) {
			t.Errorf("the deadline failure does not carry %q: %v", token, err)
		}
	}
	if len(res.records) != 1 {
		t.Fatalf("records are %+v, want the stuck episode's record", res.records)
	}
	rec := res.records[0]
	if rec.TerminalState != bboltstor.JournalStatePending {
		t.Errorf("terminal state is %q, want the last observed %q", rec.TerminalState, bboltstor.JournalStatePending)
	}
	if rec.TotalDurationMS != 6000 {
		t.Errorf("total duration is %dms, want 6000 (acceptance to the deadline poll)", rec.TotalDurationMS)
	}
}

func TestDrainRecordsJobDurationsAndTimeout(t *testing.T) {
	t.Run("span at the job ceiling", func(t *testing.T) {
		snaps := make([][]bboltstor.JournalRow, 0, 7)
		for range 6 {
			snaps = append(snaps, []bboltstor.JournalRow{drainTestRow(drainUUIDA, bboltstor.JournalStateInFlight, 1)})
		}
		snaps = append(snaps, []bboltstor.JournalRow{drainTestRow(drainUUIDA, bboltstor.JournalStateFailed, 1)})
		store := &fakeJournalStore{snapshots: snaps}
		clk := &fakeClock{t: drainTestBase()}
		res, err := drainJournal(context.Background(), store, drainTestChatID, drainTestSubmitted(drainUUIDA),
			drainTestOpts(clk, 65*time.Minute, time.Minute, 5*time.Minute))
		if err == nil {
			t.Fatal("the terminal failed row must end the drain with a failure")
		}
		rec := res.records[0]
		if !rec.TimedOut {
			t.Errorf("an observed span of %dms against the 5m ceiling must set TimedOut: %+v", rec.JobDurationMS, rec)
		}
		if rec.JobDurationMS < 300000 {
			t.Errorf("job duration is %dms, want at least the 300000ms ceiling span", rec.JobDurationMS)
		}
	})
	t.Run("near-ceiling span within the one-poll tolerance", func(t *testing.T) {
		// 150 in-flight polls at 2s: span = 298s = jobTimeout - pollInterval.
		// An exact-ceiling comparison (>= 5m) would miss this lower bound.
		snaps := make([][]bboltstor.JournalRow, 0, 151)
		for range 150 {
			snaps = append(snaps, []bboltstor.JournalRow{drainTestRow(drainUUIDA, bboltstor.JournalStateInFlight, 1)})
		}
		snaps = append(snaps, []bboltstor.JournalRow{drainTestRow(drainUUIDA, bboltstor.JournalStateFailed, 1)})
		store := &fakeJournalStore{snapshots: snaps}
		clk := &fakeClock{t: drainTestBase()}
		res, err := drainJournal(context.Background(), store, drainTestChatID, drainTestSubmitted(drainUUIDA),
			drainTestOpts(clk, 65*time.Minute, 2*time.Second, 5*time.Minute))
		if err == nil {
			t.Fatal("the terminal failed row must end the drain with a failure")
		}
		rec := res.records[0]
		if rec.JobDurationMS != 298000 {
			t.Fatalf("job duration is %dms, want the 298000ms observed span", rec.JobDurationMS)
		}
		if !rec.TimedOut {
			t.Error("a 298s span against the 300s ceiling with a 2s poll must set TimedOut via the tolerance")
		}
	})
	t.Run("fast episode does not time out", func(t *testing.T) {
		store := &fakeJournalStore{snapshots: [][]bboltstor.JournalRow{
			{drainTestRow(drainUUIDA, bboltstor.JournalStateInFlight, 1)},
			{},
		}}
		clk := &fakeClock{t: drainTestBase()}
		res, err := drainJournal(context.Background(), store, drainTestChatID, drainTestSubmitted(drainUUIDA), stdDrainOpts(clk))
		if err != nil {
			t.Fatalf("the fast episode must complete, got: %v", err)
		}
		rec := res.records[0]
		if rec.TimedOut {
			t.Errorf("a fast episode must not be classified as timed out: %+v", rec)
		}
		if rec.JobDurationMS != 0 {
			t.Errorf("a single in-flight poll observes a zero-length span, got %dms", rec.JobDurationMS)
		}
	})
}

func TestDrainDecodeFailureIsContractFailure(t *testing.T) {
	store := &fakeJournalStore{
		snapshots:   [][]bboltstor.JournalRow{{drainTestRow(drainUUIDA, bboltstor.JournalStatePending, 0)}},
		corruptKeys: map[string]bool{drainUUIDA: true},
	}
	clk := &fakeClock{t: drainTestBase()}
	_, err := drainJournal(context.Background(), store, drainTestChatID, drainTestSubmitted(drainUUIDA), stdDrainOpts(clk))
	if err == nil {
		t.Fatal("a corrupt row must surface as a contract failure, never completion")
	}
	if _, ok := errors.AsType[*bboltstor.CorruptJournalRowError](err); !ok {
		t.Errorf("the failure does not carry the typed decode error: %v", err)
	}
	if !strings.Contains(err.Error(), groupKey(drainTestChatID)) {
		t.Errorf("the failure does not name the chat: %v", err)
	}
}

func TestDrainEnumerationErrorPropagates(t *testing.T) {
	cause := errors.New("bolt handle closed mid-scan")
	store := &fakeJournalStore{err: cause}
	clk := &fakeClock{t: drainTestBase()}
	_, err := drainJournal(context.Background(), store, drainTestChatID, drainTestSubmitted(drainUUIDA), stdDrainOpts(clk))
	if err == nil {
		t.Fatal("a store enumeration error must propagate as a failure")
	}
	if !errors.Is(err, cause) {
		t.Errorf("the enumeration error does not wrap the injected cause: %v", err)
	}
	for _, token := range []string{"journal enumeration", groupKey(drainTestChatID), cause.Error()} {
		if !strings.Contains(err.Error(), token) {
			t.Errorf("the failure does not name %q: %v", token, err)
		}
	}
}

func TestDrainVisitOrderIsUUIDKeyed(t *testing.T) {
	ab := &fakeJournalStore{snapshots: [][]bboltstor.JournalRow{
		{
			drainTestRow(drainUUIDA, bboltstor.JournalStatePending, 0),
			drainTestRow(drainUUIDB, bboltstor.JournalStatePending, 0),
		},
		{},
	}}
	ba := &fakeJournalStore{snapshots: [][]bboltstor.JournalRow{
		{
			drainTestRow(drainUUIDB, bboltstor.JournalStatePending, 0),
			drainTestRow(drainUUIDA, bboltstor.JournalStatePending, 0),
		},
		{},
	}}
	submitted := drainTestSubmitted(drainUUIDA, drainUUIDB)
	clkAB := &fakeClock{t: drainTestBase()}
	clkBA := &fakeClock{t: drainTestBase()}
	resAB, err := drainJournal(context.Background(), ab, drainTestChatID, submitted, stdDrainOpts(clkAB))
	if err != nil {
		t.Fatalf("the A-first drain failed: %v", err)
	}
	resBA, err := drainJournal(context.Background(), ba, drainTestChatID, submitted, stdDrainOpts(clkBA))
	if err != nil {
		t.Fatalf("the B-first drain failed: %v", err)
	}
	if !reflect.DeepEqual(resAB.records, resBA.records) {
		t.Errorf("records depend on visit order: A-first %+v, B-first %+v", resAB.records, resBA.records)
	}
	if len(resAB.records) != 2 || resAB.records[0].UUID != drainUUIDA || resAB.records[1].UUID != drainUUIDB {
		t.Errorf("records are not UUID-keyed: %+v", resAB.records)
	}
}

func TestExtractionGateDecisionBoundary(t *testing.T) {
	build := func(missing int) []extractionCounts {
		counts := make([]extractionCounts, 0, 6)
		for i := range 6 {
			counts = append(counts, extractionCounts{Nodes: 1, Facts: 1, Missing: i < missing})
		}
		return counts
	}
	for _, tc := range []struct {
		missing   int
		wantMiss  int
		wantAbort bool
	}{
		{0, 0, false},
		{2, 2, false}, // exactly two does not abort
		{3, 3, true},  // three does
	} {
		gotMiss, gotAbort := extractionGateDecision(build(tc.missing))
		if gotMiss != tc.wantMiss || gotAbort != tc.wantAbort {
			t.Errorf("%d of 6 missing: got (%d, %t), want (%d, %t)",
				tc.missing, gotMiss, gotAbort, tc.wantMiss, tc.wantAbort)
		}
	}
}

// TestIngestScenariosGuardWithoutSubmit pins the filtered-run edge case: a
// --scenarios filter that excluded ingest-submit leaves r.ingest nil, and
// each consuming scenario must fail with the actionable guard error instead
// of nil-dereferencing the stack.
func TestIngestScenariosGuardWithoutSubmit(t *testing.T) {
	r := &run{}
	for _, sc := range []struct {
		name string
		run  func(context.Context, *run) error
	}{
		{"ingest-drain", runIngestDrain},
		{"ingest-extraction-gate", runIngestExtractionGate},
		{"ingest-episodes-listing", runIngestEpisodesListing},
	} {
		err := sc.run(context.Background(), r)
		if err == nil {
			t.Fatalf("%s returned nil without ingest-submit; a filtered run must fail with the guard error", sc.name)
		}
		if !strings.Contains(err.Error(), "ingest-submit") || !strings.Contains(err.Error(), "rerun with ingestion included") {
			t.Errorf("%s guard error is not actionable: %v", sc.name, err)
		}
	}
}
