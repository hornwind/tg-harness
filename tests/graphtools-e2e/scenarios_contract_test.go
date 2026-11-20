// TASK-009 offline tests (erratum E29): the E26 envelope sink's verbatim
// capture, copy semantics, and concurrency, plus the record's frozen field
// set. No network, credentials, model, or container.
package main

import (
	"errors"
	"reflect"
	"strings"
	"sync"
	"testing"
	"time"
)

func TestEnvelopeSinkRecordsVerbatim(t *testing.T) {
	s := &envelopeSink{}
	s.record("add_memory", `{"name":"n","text":"t"}`, `{"accepted":true,"uuid":"u"}`, nil, 3*time.Millisecond)
	s.record("search_nodes", `{"query":"q"}`, "", errors.New("seam text"), 5*time.Millisecond)

	got := s.snapshot()
	if len(got) != 2 {
		t.Fatalf("snapshot returned %d records, want 2", len(got))
	}
	if got[0].Seq != 1 || got[1].Seq != 2 {
		t.Errorf("sequence numbers are %d and %d, want 1-based contiguous 1 and 2", got[0].Seq, got[1].Seq)
	}
	if got[0].Tool != "add_memory" || got[1].Tool != "search_nodes" {
		t.Errorf("tool names are %q and %q, want the recorded ones", got[0].Tool, got[1].Tool)
	}
	if got[0].Args != `{"name":"n","text":"t"}` || got[0].Raw != `{"accepted":true,"uuid":"u"}` || got[0].Err != "" {
		t.Errorf("success record is not verbatim: args=%q raw=%q err=%q", got[0].Args, got[0].Raw, got[0].Err)
	}
	if got[1].Raw != "" || got[1].Err != "seam text" {
		t.Errorf("failure record lost its shape: raw=%q err=%q, want empty raw and the error text", got[1].Raw, got[1].Err)
	}
	if got[0].Duration != 3*time.Millisecond || got[1].Duration != 5*time.Millisecond {
		t.Errorf("durations are %v and %v, want the recorded values", got[0].Duration, got[1].Duration)
	}

	// Copy semantics: mutating one snapshot must not affect a later one.
	got[0].Raw = "mutated"
	if again := s.snapshot(); again[0].Raw != `{"accepted":true,"uuid":"u"}` {
		t.Errorf("snapshot is not a copy: mutating it changed the sink record to %q", again[0].Raw)
	}

	// Concurrency: parallel record calls must preserve every row with unique
	// contiguous sequence numbers; the -race detector guards the mutex.
	const goroutines = 8
	const perGoroutine = 25
	var wg sync.WaitGroup
	for range goroutines {
		wg.Go(func() {
			for range perGoroutine {
				s.record("get_episodes", `{"limit":0}`, "", errors.New("recorded"), time.Millisecond)
			}
		})
	}
	wg.Wait()

	final := s.snapshot()
	want := 2 + goroutines*perGoroutine
	if len(final) != want {
		t.Fatalf("snapshot holds %d records after concurrent recording, want %d", len(final), want)
	}
	seen := make(map[int]bool, len(final))
	for _, rec := range final {
		if rec.Seq < 1 || rec.Seq > len(final) {
			t.Fatalf("sequence number %d is outside 1..%d", rec.Seq, len(final))
		}
		if seen[rec.Seq] {
			t.Fatalf("sequence number %d appears twice; the sink must assign unique contiguous numbers", rec.Seq)
		}
		seen[rec.Seq] = true
	}
}

func TestEnvelopeRecordHasNoHeaderField(t *testing.T) {
	want := []string{"Seq", "Tool", "Args", "Raw", "Err", "Duration"}
	typ := reflect.TypeFor[envelopeRecord]()
	names := make(map[string]bool, len(want))
	for f := range typ.Fields() {
		names[f.Name] = true
	}
	if len(names) != len(want) {
		t.Fatalf("envelopeRecord has %d fields %v, want exactly the %d frozen ones", len(names), names, len(want))
	}
	for _, name := range want {
		if !names[name] {
			t.Errorf("envelopeRecord is missing its %s field; the frozen field set is %v", name, want)
		}
	}
}

// TestAssertErrorPartsRejectsEmptyToken pins the vacuous-green guard: an
// empty token satisfies strings.Contains against every text, so the helper
// must reject it instead of asserting it. Reused by TASK-010/013/016, where
// a uniform call with an unpinned token would silently pass.
func TestAssertErrorPartsRejectsEmptyToken(t *testing.T) {
	err := assertErrorParts(
		errors.New("add_memory rejected: the request context carries no usable chat ID. Retry from an active chat session"),
		"add_memory", "", "Retry from an active chat session")
	if err == nil {
		t.Fatal("assertErrorParts accepted an empty parameter token; an empty token matches every rejection text and greens vacuously")
	}
	if !strings.Contains(err.Error(), "parameter or resource") {
		t.Errorf("the rejection does not name the empty part kind: %v", err)
	}
}
