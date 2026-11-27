package dreaming

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

// newWindowBuffer returns a real buffer on a temp dir with an empty chat
// folder, so tests can plant final files under explicit capture timestamps.
func newWindowBuffer(t *testing.T) *Buffer {
	t.Helper()
	b := NewBuffer(t.TempDir())
	require.NoError(t, os.MkdirAll(b.chatDir(testChatID), 0o755))
	return b
}

// writeInput writes one final buffer file with explicit content straight
// into the chat folder.
func writeInput(t *testing.T, b *Buffer, name, content string) {
	t.Helper()
	require.NoError(t, os.WriteFile(filepath.Join(b.chatDir(testChatID), name), []byte(content), 0o644))
}

// writeUnreadable plants a present-but-unreadable snapshot member: a
// symbolic link to a directory. Reading it fails the way a permission-denied
// file does, but unlike a chmod'd file it stays unreadable for every user,
// root included, so no test has to skip.
func writeUnreadable(t *testing.T, b *Buffer, name string) {
	t.Helper()
	require.NoError(t, os.Symlink(b.root, filepath.Join(b.chatDir(testChatID), name)))
}

// wordContent returns content of exactly n whitespace-separated words.
func wordContent(n int) string {
	return strings.Repeat("word ", n)
}

// input is one planted file of a table-driven window scenario.
type input struct {
	name  string
	count int
}

func plant(t *testing.T, b *Buffer, inputs []input) {
	t.Helper()
	for _, in := range inputs {
		writeInput(t, b, in.name, wordContent(in.count))
	}
}

// listedNames returns the final names the buffer lists now, oldest first.
func listedNames(t *testing.T, b *Buffer) []string {
	t.Helper()
	files, err := b.ListFinal(testChatID)
	require.NoError(t, err)
	return fileNames(files)
}

func feedNames(feed []windowFile) []string {
	names := make([]string, 0, len(feed))
	for _, f := range feed {
		names = append(names, f.Name)
	}
	return names
}

// selectionProbe is the selection stage run in isolation: on a real buffer,
// with the live tail and the agent phases left out of the picture.
type selectionProbe struct {
	coord *Coordinator
	sel   *selection
	logs  *observer.ObservedLogs
}

func selectForTest(t *testing.T, b BufferStore, budget int, currentTail string) selectionProbe {
	t.Helper()
	logs := captureLogs(t)
	coord := NewCoordinator(CoordinatorDeps{
		Config: &config.DreamingConfig{WordBudget: budget},
		Buffer: b,
		Gate:   &fakeGate{},
	})
	sel, err := coord.selectWindow(testChatID, coord.log, currentTail)
	require.NoError(t, err)
	return selectionProbe{coord: coord, sel: sel, logs: logs}
}

// hookBuffer wraps a real buffer with two optional fault hooks, for the
// tests that need an event to land in the middle of a run.
type hookBuffer struct {
	*Buffer
	// beforeClassify runs once the snapshot is frozen and before it is
	// classified: the moment to plant a capture that arrives during the
	// run, or to remove a file the host's retention cleanup took.
	beforeClassify func()
	// failDelete gives, per final name, how many of its next deletions fail
	// without touching the disk.
	failDelete map[string]int
}

func (b *hookBuffer) Classify(chatID int64, filenames []string) []Validity {
	if b.beforeClassify != nil {
		b.beforeClassify()
	}
	return b.Buffer.Classify(chatID, filenames)
}

func (b *hookBuffer) Delete(chatID int64, filenames []string) []DeleteOutcome {
	outcomes := make([]DeleteOutcome, 0, len(filenames))
	for _, name := range filenames {
		if b.failDelete[name] > 0 {
			b.failDelete[name]--
			outcomes = append(outcomes, DeleteOutcome{Filename: name, Err: errors.New("injected deletion failure")})
			continue
		}
		outcomes = append(outcomes, b.Buffer.Delete(chatID, []string{name})...)
	}
	return outcomes
}

// visibleLogs keeps the entries logged at info level or above: what an
// operator sees at the default log level.
func visibleLogs(logs *observer.ObservedLogs) *observer.ObservedLogs {
	return logs.Filter(func(entry observer.LoggedEntry) bool {
		return entry.Level >= zapcore.InfoLevel
	})
}

// fieldValues returns the named field of every logged entry whose message
// contains substr.
func fieldValues(t *testing.T, logs *observer.ObservedLogs, substr, field string) []any {
	t.Helper()
	var values []any
	for _, entry := range logs.All() {
		if strings.Contains(entry.Message, substr) {
			value, ok := entry.ContextMap()[field]
			require.True(t, ok, "entry %q must log the field %q", substr, field)
			values = append(values, value)
		}
	}
	return values
}

func TestWindowCrossingFileWholeNextOlderExcluded(t *testing.T) {
	b := newWindowBuffer(t)
	plant(t, b, []input{
		{name: "400-compaction.md", count: 30},
		{name: "300-compaction.md", count: 30},
		{name: "200-compaction.md", count: 30},
		{name: "100-compaction.md", count: 30},
	})

	p := selectForTest(t, b, 70, "")

	// Counted newest first the total runs 30, 60, then 200 crosses to 90 and
	// is kept whole; 100 is the next older file and stays out.
	assert.Equal(t, []string{"200-compaction.md", "300-compaction.md", "400-compaction.md"}, feedNames(p.sel.feed))
	assert.Equal(t, []any{int64(90)}, fieldValues(t, p.logs, "dreaming window selected", "window_words"),
		"the crossing file is kept whole, so the window exceeds the budget")
	assert.Equal(t, []string{"200-compaction.md", "300-compaction.md", "400-compaction.md"}, listedNames(t, b),
		"the next older file is deleted at selection")
	assert.Equal(t, []string{"200-compaction.md", "300-compaction.md", "400-compaction.md"}, p.sel.remaining,
		"the purge set is the snapshot minus the discarded file")
}

func TestWindowSingleOverBudgetAlone(t *testing.T) {
	b := newWindowBuffer(t)
	plant(t, b, []input{
		{name: "300-compaction.md", count: 100},
		{name: "200-compaction.md", count: 10},
		{name: "100-compaction.md", count: 10},
	})

	p := selectForTest(t, b, 50, "")

	assert.Equal(t, []string{"300-compaction.md"}, feedNames(p.sel.feed), "a single file over the budget sits alone")
	assert.Equal(t, []string{"300-compaction.md"}, listedNames(t, b), "the older files are excluded and discarded")
}

func TestWindowWithinBudgetSelectsAll(t *testing.T) {
	// Newest first the files count 30, 20, 10 words.
	cases := []struct {
		name   string
		budget int
	}{
		{name: "total equals the budget", budget: 60},
		{name: "total below the budget", budget: 61},
		{
			// The two newest files reach the budget exactly; only the total
			// crossing it counts, so the older file is the crossing file and
			// is kept whole rather than dropped.
			name:   "budget reached exactly before the last file",
			budget: 50,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			b := newWindowBuffer(t)
			plant(t, b, []input{
				{name: "300-compaction.md", count: 30},
				{name: "200-compaction.md", count: 20},
				{name: "100-compaction.md", count: 10},
			})

			p := selectForTest(t, b, tc.budget, "")

			assert.Equal(t, []string{"100-compaction.md", "200-compaction.md", "300-compaction.md"}, feedNames(p.sel.feed))
			assert.Equal(t, []string{"100-compaction.md", "200-compaction.md", "300-compaction.md"}, listedNames(t, b),
				"nothing is discarded within the budget")
			assert.Empty(t, findMessages(p.logs, "discarded at selection"))
		})
	}
}

func TestWindowCountsCurrentTailFirstRetainedTailsByTimestamp(t *testing.T) {
	cases := []struct {
		name        string
		inputs      []input
		currentTail string
		budget      int
		wantFeed    []string
	}{
		{
			// Counted by timestamp alone, the two captures would cross the
			// budget before the tail is reached and the tail would be
			// discarded; counted first, it is in the window.
			name: "current tail counted first even when newer captures exist",
			inputs: []input{
				{name: "100-compaction.md", count: 10},
				{name: "400-tail.md", count: 10},
				{name: "500-compaction.md", count: 40},
				{name: "600-compaction.md", count: 40},
			},
			currentTail: "400-tail.md",
			budget:      50,
			wantFeed:    []string{"500-compaction.md", "600-compaction.md", "400-tail.md"},
		},
		{
			// Promoted by kind, the retained tail would be counted second
			// and kept; by timestamp it follows the newer compaction, which
			// already crosses the budget.
			name: "retained prior-run tail not promoted over a newer compaction",
			inputs: []input{
				{name: "100-compaction.md", count: 10},
				{name: "200-tail.md", count: 20},
				{name: "300-compaction.md", count: 60},
				{name: "400-tail.md", count: 10},
			},
			currentTail: "400-tail.md",
			budget:      50,
			wantFeed:    []string{"300-compaction.md", "400-tail.md"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			b := newWindowBuffer(t)
			plant(t, b, tc.inputs)

			p := selectForTest(t, b, tc.budget, tc.currentTail)

			assert.Equal(t, tc.wantFeed, feedNames(p.sel.feed))
			assert.ElementsMatch(t, tc.wantFeed, listedNames(t, b),
				"every file outside the window is discarded at selection")
		})
	}
}

func TestWindowFailedRunNewerCompactionRetryOrdering(t *testing.T) {
	// A failed run leaves its tail behind and a compaction captured
	// afterwards is newer: the retry counts the two by timestamp alone.
	cases := []struct {
		name        string
		inputs      []input
		currentTail string
		budget      int
		wantFeed    []string
	}{
		{
			name: "retry generates its own tail",
			inputs: []input{
				{name: "200-tail.md", count: 40},
				{name: "300-compaction.md", count: 40},
				{name: "400-tail.md", count: 10},
			},
			currentTail: "400-tail.md",
			budget:      45,
			wantFeed:    []string{"300-compaction.md", "400-tail.md"},
		},
		{
			name: "retry finds an empty live tail",
			inputs: []input{
				{name: "200-tail.md", count: 40},
				{name: "300-compaction.md", count: 40},
			},
			budget:   30,
			wantFeed: []string{"300-compaction.md"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			b := newWindowBuffer(t)
			plant(t, b, tc.inputs)

			p := selectForTest(t, b, tc.budget, tc.currentTail)

			assert.Equal(t, tc.wantFeed, feedNames(p.sel.feed))
			assert.Equal(t, tc.wantFeed, listedNames(t, b),
				"the retained tail is the older over-budget file: it is discarded, never the newer compaction")
		})
	}
}

func TestWindowFeedsOldestFirstCurrentTailLast(t *testing.T) {
	cases := []struct {
		name        string
		inputs      []input
		currentTail string
		wantFeed    []string
	}{
		{
			name: "current tail is the newest file",
			inputs: []input{
				{name: "100-compaction.md", count: 10},
				{name: "200-tail.md", count: 10},
				{name: "300-compaction.md", count: 10},
				{name: "400-tail.md", count: 10},
			},
			currentTail: "400-tail.md",
			wantFeed:    []string{"100-compaction.md", "200-tail.md", "300-compaction.md", "400-tail.md"},
		},
		{
			// A compaction can be captured while the tail is summarized.
			name: "current tail is not the newest file",
			inputs: []input{
				{name: "100-compaction.md", count: 10},
				{name: "400-tail.md", count: 10},
				{name: "500-compaction.md", count: 10},
			},
			currentTail: "400-tail.md",
			wantFeed:    []string{"100-compaction.md", "500-compaction.md", "400-tail.md"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			b := newWindowBuffer(t)
			plant(t, b, tc.inputs)

			p := selectForTest(t, b, 100000, tc.currentTail)

			assert.Equal(t, tc.wantFeed, feedNames(p.sel.feed), "oldest first, the current tail last")
		})
	}
}

func TestWindowWhitespaceFieldCount(t *testing.T) {
	// Every case would select a different window if words were counted by
	// anything other than whitespace-separated fields.
	cases := []struct {
		name     string
		newest   string
		older    string
		budget   int
		wantFeed []string
	}{
		{
			// Three words already cross. Counted on spaces only the newest
			// file is one word, both files fit, and both are selected.
			name:     "line breaks separate words",
			newest:   "alpha\nbeta\ngamma",
			older:    "one two",
			budget:   2,
			wantFeed: []string{"200-compaction.md"},
		},
		{
			// Four words fill the budget exactly, so the older file crosses
			// and is kept. Counted in bytes the newest file crosses alone.
			name:     "any run of whitespace is one separator",
			newest:   "one \t two   three\n four ",
			older:    "x",
			budget:   4,
			wantFeed: []string{"100-compaction.md", "200-compaction.md"},
		},
		{
			// Two words cross. Counted per line the newest file fits, both
			// files fit, and both are selected.
			name:     "words on one line count separately",
			newest:   "alpha beta",
			older:    "gamma",
			budget:   1,
			wantFeed: []string{"200-compaction.md"},
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			b := newWindowBuffer(t)
			writeInput(t, b, "200-compaction.md", tc.newest)
			writeInput(t, b, "100-compaction.md", tc.older)

			p := selectForTest(t, b, tc.budget, "")

			assert.Equal(t, tc.wantFeed, feedNames(p.sel.feed))
		})
	}
}

func TestWindowDiscardsOverBudgetAtSelectionDespiteLaterFailure(t *testing.T) {
	b := newWindowBuffer(t)
	plant(t, b, []input{
		{name: "300-compaction.md", count: 30},
		{name: "200-compaction.md", count: 30},
		{name: "100-compaction.md", count: 30},
	})
	h := newHarness(t, harnessOptions{agentPasses: true, buffer: b, wordBudget: 50})

	// The window holds the two newest files. The consolidator then fails.
	status := driveRun(t, h, errorResult(errors.New("model unavailable")))

	assert.Equal(t, models.StatusFailed, status)
	assert.Equal(t, []any{"100-compaction.md"},
		fieldValues(t, visibleLogs(h.logs), "discarded at selection", "file"),
		"the discard is logged per file, visible at the default log level")
	assert.Equal(t, []string{"200-compaction.md", "300-compaction.md"}, listedNames(t, b),
		"the over-budget file stays discarded after the later failure, while the selected files are retained")
	assert.Empty(t, findMessages(h.logs, "purged after the successful run"), "a failed run performs no purge")
}

func TestWindowDiscardFailureLoggedStaysExcluded(t *testing.T) {
	b := newWindowBuffer(t)
	plant(t, b, []input{
		{name: "300-compaction.md", count: 30},
		{name: "200-compaction.md", count: 30},
		{name: "100-compaction.md", count: 30},
	})
	store := &hookBuffer{Buffer: b, failDelete: map[string]int{"100-compaction.md": 1}}

	p := selectForTest(t, store, 50, "")

	assert.Equal(t, []string{"200-compaction.md", "300-compaction.md"}, feedNames(p.sel.feed),
		"a failed discard does not bring the file back into the window")
	assert.Equal(t, []string{"100-compaction.md", "200-compaction.md", "300-compaction.md"}, listedNames(t, b),
		"the failed deletion leaves the file on disk")
	assert.Equal(t, []string{"100-compaction.md", "200-compaction.md", "300-compaction.md"}, p.sel.remaining,
		"the file stays in the success-purge set")
	assert.Equal(t, []any{int64(1)}, fieldValues(t, p.logs, "dreaming window selected", "discard_failures"))

	var warned bool
	for _, entry := range p.logs.FilterLevelExact(zapcore.WarnLevel).All() {
		fields := entry.ContextMap()
		if strings.Contains(entry.Message, "discard failed") && fields["file"] == "100-compaction.md" {
			assert.Contains(t, fmt.Sprint(fields["error"]), "injected deletion failure")
			warned = true
		}
	}
	assert.True(t, warned, "the failed discard must be logged at warn level with the file name and the error")
}

func TestPurgeSuccessDeletesAllIncludingUnreadable(t *testing.T) {
	b := newWindowBuffer(t)
	plant(t, b, []input{
		{name: "300-compaction.md", count: 30},
		{name: "200-compaction.md", count: 30},
		{name: "100-compaction.md", count: 30},
	})
	writeInput(t, b, "250-compaction.md", "")                   // defective: empty
	writeInput(t, b, "150-compaction.md", "text \xff\xfe more") // defective: invalid UTF-8
	writeUnreadable(t, b, "50-compaction.md")                   // defective: present but unreadable
	// The two newest files are selected and 200 crosses the budget; the
	// discard of the over-budget 100 fails and leaves it in the buffer.
	store := &hookBuffer{Buffer: b, failDelete: map[string]int{"100-compaction.md": 1}}

	p := selectForTest(t, store, 50, "")
	require.Len(t, p.sel.feed, 2, "the two newest files are the window")
	require.Len(t, listedNames(t, b), 6, "nothing is removed before the purge")

	// The success purge is driven directly: this coordinator has neither a
	// pool nor agent sources, so the run is not carried through the agent
	// passes that precede the purge.
	p.coord.purgeSnapshot(testChatID, p.sel.remaining, p.coord.log)

	assert.Empty(t, listedNames(t, b),
		"the success purge removes selected, defective, unreadable, and failed-discard files alike")
	assert.Equal(t, []any{int64(6)}, fieldValues(t, p.logs, "dreaming snapshot purge finished", "purged_files"))
}

func TestPurgeFailureRetainsSelectedDefective(t *testing.T) {
	b := newWindowBuffer(t)
	plant(t, b, []input{
		{name: "400-compaction.md", count: 30},
		{name: "200-compaction.md", count: 30},
		{name: "100-compaction.md", count: 30},
	})
	writeInput(t, b, "300-compaction.md", "") // defective: empty
	h := newHarness(t, harnessOptions{buffer: b, wordBudget: 50})

	status := h.coord.RunDreaming(t.Context(), testChatID, testJobName)

	assert.Equal(t, models.StatusFailed, status)
	assert.Equal(t, []string{"200-compaction.md", "300-compaction.md", "400-compaction.md"}, listedNames(t, b),
		"a failed run retains the selected and the defective files and never restores the discarded one")
	assert.Empty(t, findMessages(h.logs, "purged after the successful run"), "a failed run performs no purge")
}

func TestPurgeArrivalsSurvive(t *testing.T) {
	b := newWindowBuffer(t)
	// An all-defective buffer: the run is zero-work and purges everything.
	writeInput(t, b, "100-compaction.md", "")
	writeInput(t, b, "200-compaction.md", " \n")
	var arrival string
	store := &hookBuffer{Buffer: b, beforeClassify: func() {
		// The snapshot is frozen by now: a compaction committing here
		// arrives during the run.
		name, err := b.Publish(testChatID, KindCompaction, wordContent(5))
		require.NoError(t, err)
		arrival = name
	}}
	h := newHarness(t, harnessOptions{buffer: store})

	status := h.coord.RunDreaming(t.Context(), testChatID, testJobName)

	assert.Equal(t, models.StatusCompleted, status)
	assert.Equal(t, []string{arrival}, listedNames(t, b), "the file captured after the freeze survives the purge")

	// The next occurrence lists the arrival: its window is no longer empty,
	// which carries the run into the agent passes. This harness loads no
	// agent definitions, so the run fails at the consolidator.
	next := h.coord.RunDreaming(t.Context(), testChatID, testJobName)

	assert.Equal(t, models.StatusFailed, next)
	assert.Equal(t, []any{int64(0), int64(1)}, fieldValues(t, h.logs, "dreaming window selected", "window_files"),
		"the arrival is outside this run's window and is the whole window of the next run")
}

func TestPurgeMissingOk(t *testing.T) {
	b := newWindowBuffer(t)
	writeInput(t, b, "200-compaction.md", "")
	writeInput(t, b, "100-compaction.md", " \n")
	// The host's retention cleanup takes a snapshot member between the
	// freeze and the classification: it is excluded as missing, and the
	// purge still names it.
	store := &hookBuffer{Buffer: b, beforeClassify: func() {
		require.NoError(t, os.Remove(filepath.Join(b.chatDir(testChatID), "100-compaction.md")))
	}}
	h := newHarness(t, harnessOptions{buffer: store})

	status := h.coord.RunDreaming(t.Context(), testChatID, testJobName)

	assert.Equal(t, models.StatusCompleted, status)
	assert.Empty(t, listedNames(t, b))
	assert.Empty(t, findMessages(h.logs, "purge failed"), "a snapshot member that is already absent is not a purge failure")
	assert.Equal(t, []any{int64(2)}, fieldValues(t, h.logs, "dreaming snapshot purge finished", "purged_files"),
		"an absent file counts as purged")
}

func TestPurgeFailureLoggedNonFatal(t *testing.T) {
	b := newWindowBuffer(t)
	// An all-defective buffer is zero work, so nothing is discarded at
	// selection and the injected failure lands on the purge itself.
	writeInput(t, b, "200-compaction.md", "")
	writeInput(t, b, "100-compaction.md", " \n")
	store := &hookBuffer{Buffer: b, failDelete: map[string]int{"100-compaction.md": 1}}
	h := newHarness(t, harnessOptions{buffer: store})

	status := h.coord.RunDreaming(t.Context(), testChatID, testJobName)

	assert.Equal(t, models.StatusCompleted, status, "a purge failure is non-fatal: the run still succeeds")
	assert.Equal(t, []string{"100-compaction.md"}, listedNames(t, b), "the file whose purge failed stays in the buffer")
	assert.Equal(t, []any{int64(1)}, fieldValues(t, h.logs, "dreaming snapshot purge finished", "failed_files"))

	var warned bool
	for _, entry := range h.logs.FilterLevelExact(zapcore.WarnLevel).All() {
		fields := entry.ContextMap()
		if strings.Contains(entry.Message, "purge failed") && fields["file"] == "100-compaction.md" {
			assert.Contains(t, fmt.Sprint(fields["error"]), "injected deletion failure")
			warned = true
		}
	}
	assert.True(t, warned, "the failed purge must be logged at warn level with the file name and the error")
}

func TestZeroWorkAllDefectivePurgesAll(t *testing.T) {
	b := newWindowBuffer(t)
	writeInput(t, b, "100-compaction.md", "")                   // empty
	writeInput(t, b, "200-compaction.md", " \n\t")              // whitespace only
	writeInput(t, b, "300-compaction.md", "text \xff\xfe more") // invalid UTF-8
	writeUnreadable(t, b, "400-compaction.md")                  // present but unreadable
	h := newHarness(t, harnessOptions{buffer: b})

	status := h.coord.RunDreaming(t.Context(), testChatID, testJobName)

	assert.Equal(t, models.StatusCompleted, status, "an all-defective window is a zero-work success")
	assert.Zero(t, h.pool.count(), "zero work submits no agent task")
	assert.Empty(t, listedNames(t, b), "the zero-work success purges every snapshot file, the unreadable one included")
	assert.False(t, h.guardHeld(), "ownership releases on the zero-work terminal path")
	assert.NotEmpty(t, findMessages(h.logs, "zero work"), "the zero-work outcome must be logged truthfully")
	assert.ElementsMatch(t, []string{
		"100-compaction.md", "200-compaction.md", "300-compaction.md", "400-compaction.md",
	}, fieldValues(t, visibleLogs(h.logs), "purged after the successful run", "file"),
		"the purge is logged per file, visible at the default log level")
	assert.ElementsMatch(t, []string{DefectEmpty, DefectEmpty, DefectInvalidUTF8, DefectUnreadable},
		fieldValues(t, h.logs.FilterLevelExact(zapcore.WarnLevel), "excluded as defective", "reason"),
		"each defect is excluded with a warn-level log carrying its truthful reason")
}
