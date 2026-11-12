// TASK-006 offline tests: the LIFO teardown sequencer and the six-step
// order. Everything here is offline — a zero-value stack is enough, because
// teardownSteps only CAPTURES handles inside closures and never dereferences
// them at build time. No container, no credentials, no model, no network.
package main

import (
	"context"
	"errors"
	"slices"
	"strings"
	"testing"
)

// teardownOrder is the verified LIFO order from the spec Teardown section,
// spelled once for the tests below.
var teardownOrder = []string{
	"service-close",
	"graph-wipe",
	"post-wipe-emptiness",
	"verification-close",
	"repository-close",
	"tmpbolt-remove",
}

// recordingStep builds a step that records its own execution and returns err.
func recordingStep(ran *[]string, name string, err error) teardownStep {
	return teardownStep{name: name, run: func() error {
		*ran = append(*ran, name)
		return err
	}}
}

// TestRunTeardownContinuesAfterFailure proves the continue-on-failure
// contract: a failing step in the middle neither stops nor truncates the
// sequence. The repository close and the directory removal still run, which
// is what FR-17 requires of a failing wipe.
func TestRunTeardownContinuesAfterFailure(t *testing.T) {
	var ran []string
	steps := []teardownStep{
		recordingStep(&ran, "service-close", nil),
		recordingStep(&ran, "graph-wipe", errors.New("wipe failed")),
		recordingStep(&ran, "post-wipe-emptiness", nil),
		recordingStep(&ran, "verification-close", nil),
		recordingStep(&ran, "repository-close", nil),
		recordingStep(&ran, "tmpbolt-remove", nil),
	}

	report := runTeardown(steps)

	if !slices.Equal(ran, teardownOrder) {
		t.Fatalf("executed steps = %v, want every step in this order: %v", ran, teardownOrder)
	}
	if !slices.Equal(report.sequence, teardownOrder) {
		t.Fatalf("recorded sequence = %v, want %v", report.sequence, teardownOrder)
	}
	if len(report.failures) != 1 {
		t.Fatalf("failures = %d (%v), want exactly 1 for the failing graph-wipe step",
			len(report.failures), report.failures)
	}
	if !strings.Contains(report.failures[0].Error(), "graph-wipe") {
		t.Fatalf("failure %q does not name its step %q; a failure must be attributable to its position",
			report.failures[0], "graph-wipe")
	}
}

// TestStackTeardownStepOrder proves the observable the evidence writer
// records: the six steps exist in the verified LIFO order. It never invokes
// a step, so a zero-value stack — whose handles are all nil — is safe: the
// builders only capture receivers inside closures.
func TestStackTeardownStepOrder(t *testing.T) {
	steps := (&stack{}).teardownSteps(context.Background())

	got := make([]string, 0, len(steps))
	for _, step := range steps {
		got = append(got, step.name)
	}
	if !slices.Equal(got, teardownOrder) {
		t.Fatalf("teardown step order = %v, want %v", got, teardownOrder)
	}

	// The two orderings a reordered teardown would break: the wipe must run
	// over the verification connection BEFORE that connection closes, and the
	// repository must be closed LAST of the closes — after its data is gone
	// and before the directory holding its file is removed.
	wipe := slices.Index(got, "graph-wipe")
	assertion := slices.Index(got, "post-wipe-emptiness")
	verifyClose := slices.Index(got, "verification-close")
	repoClose := slices.Index(got, "repository-close")
	dirRemove := slices.Index(got, "tmpbolt-remove")

	if !(wipe < assertion && assertion < verifyClose) {
		t.Fatalf("wipe/assertion/verification-close order = %d/%d/%d, want the wipe and the post-wipe assertion to run over the verification connection before it closes",
			wipe, assertion, verifyClose)
	}
	if !(verifyClose < repoClose && repoClose < dirRemove) {
		t.Fatalf("close order = verification-close %d, repository-close %d, tmpbolt-remove %d; want the repository closed last of the closes and the directory removed after it",
			verifyClose, repoClose, dirRemove)
	}
}

// TestRunTeardownRecordsAllFailures proves failures are accumulated rather
// than short-circuited: two failing steps yield two errors, each naming its
// own step, and the steps between and after them still run.
func TestRunTeardownRecordsAllFailures(t *testing.T) {
	var ran []string
	steps := []teardownStep{
		recordingStep(&ran, "service-close", nil),
		recordingStep(&ran, "graph-wipe", errors.New("wipe failed")),
		recordingStep(&ran, "post-wipe-emptiness", errors.New("assertion failed")),
		recordingStep(&ran, "verification-close", nil),
		recordingStep(&ran, "repository-close", nil),
		recordingStep(&ran, "tmpbolt-remove", nil),
	}

	report := runTeardown(steps)

	if !slices.Equal(ran, teardownOrder) {
		t.Fatalf("executed steps = %v, want every step in this order: %v", ran, teardownOrder)
	}
	if len(report.failures) != 2 {
		t.Fatalf("failures = %d (%v), want exactly 2 for the two failing steps",
			len(report.failures), report.failures)
	}
	for _, want := range []string{"graph-wipe", "post-wipe-emptiness"} {
		if !slices.ContainsFunc(report.failures, func(err error) bool {
			return strings.Contains(err.Error(), want)
		}) {
			t.Fatalf("no failure names step %q; failures = %v", want, report.failures)
		}
	}
}
