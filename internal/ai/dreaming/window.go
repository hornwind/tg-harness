package dreaming

import (
	"slices"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// windowFile is one selected input in feed order: the final file name for
// its source marker and the content the defect classification read from it.
type windowFile struct {
	Name    string
	Content string
}

// selection is the outcome of one run's selection stage.
type selection struct {
	// feed is the selected window in consolidator feed order: oldest first,
	// the current run's tail last. An empty window means zero work.
	feed []windowFile

	// remaining is the success-purge set: every frozen snapshot file that
	// selection did not delete — selected, defective, and failed
	// selection-time discards alike.
	remaining []string
}

// selectWindow freezes the run-start snapshot and selects the word-budget
// window from it. It is pure bookkeeping — files are read, counted, ordered,
// and deleted, never interpreted by a model — and must run once the current
// tail is published or known absent, because the freeze fixes both the
// selection universe and the success-purge set for the rest of the run: a
// file captured afterwards is outside both and survives the purge.
//
// The over-budget files are deleted here, at selection, whatever the run's
// later outcome is: freshness is preferred over complete coverage, so a
// failed run never brings them back.
func (c *Coordinator) selectWindow(chatID int64, log *logging.Logger, currentTail string) (*selection, error) {
	// The freeze is a fresh listing, not the run's earlier input census:
	// the census predates the tail publication, and the current tail has to
	// be a snapshot member.
	files, err := c.buffer.ListFinal(chatID)
	if err != nil {
		return nil, err
	}
	snapshot := make([]string, len(files))
	for i, file := range files {
		snapshot[i] = file.Name
	}
	sel := &selection{remaining: snapshot}

	// Classifying in snapshot order (oldest first) keeps the valid files in
	// that order for the counting pass below. A defective file leaves the
	// window but stays in the purge set.
	valid := make([]Validity, 0, len(files))
	for _, v := range c.buffer.Classify(chatID, snapshot) {
		if !v.Valid {
			log.WithString("file", v.Filename).
				WithString("reason", v.Reason).
				Warn("dreaming buffer file excluded as defective; it is skipped this run and purged only after a successful one")
			continue
		}
		valid = append(valid, v)
	}

	// Count order: the current run's tail first, then every other file
	// newest to oldest. A retained prior-run tail is an ordinary file here;
	// only the identity of this run's tail matters, never the kind.
	countOrder := make([]Validity, 0, len(valid))
	for _, v := range valid {
		if v.Filename == currentTail {
			countOrder = append(countOrder, v)
		}
	}
	for _, v := range slices.Backward(valid) {
		if v.Filename != currentTail {
			countOrder = append(countOrder, v)
		}
	}

	budget := c.wordBudget()
	feed := make([]windowFile, 0, len(countOrder))
	var overBudget []string
	words := 0
	for i, v := range countOrder {
		words += WordCount(v.Content)
		feed = append(feed, windowFile{Name: v.Filename, Content: v.Content})
		if words > budget {
			// This file crossed the budget and is kept whole; nothing older
			// enters the window.
			for _, older := range countOrder[i+1:] {
				overBudget = append(overBudget, older.Filename)
			}
			break
		}
	}
	// Feed order is the reverse of the count order: oldest first, with the
	// current tail — counted first — last.
	slices.Reverse(feed)
	sel.feed = feed

	discarded := 0
	if len(overBudget) > 0 {
		deleted := c.discard(chatID, overBudget, log)
		discarded = len(deleted)
		// The purge set is the frozen snapshot minus what selection already
		// deleted; a file whose discard failed stays in it.
		sel.remaining = slices.DeleteFunc(sel.remaining, func(name string) bool {
			return slices.Contains(deleted, name)
		})
	}

	log.WithInt("word_budget", budget).
		WithInt("snapshot_files", len(snapshot)).
		WithInt("defective_files", len(snapshot)-len(valid)).
		WithInt("window_files", len(feed)).
		WithInt("window_words", words).
		WithInt("discarded_files", discarded).
		WithInt("discard_failures", len(overBudget)-discarded).
		Info("dreaming window selected")
	return sel, nil
}

// discard deletes the over-budget files now and returns the names it
// removed; an already absent file counts as removed. A deletion failure is
// logged and non-fatal: the file stays out of this run's window and remains
// in the success-purge set.
func (c *Coordinator) discard(chatID int64, overBudget []string, log *logging.Logger) []string {
	deleted := make([]string, 0, len(overBudget))
	for _, outcome := range c.buffer.Delete(chatID, overBudget) {
		entry := log.WithString("file", outcome.Filename)
		if outcome.Err != nil {
			entry.WithError(outcome.Err).
				Warn("dreaming over-budget discard failed; the file stays out of this run's window and remains in the success-purge set")
			continue
		}
		deleted = append(deleted, outcome.Filename)
		entry.Info("dreaming over-budget buffer file discarded at selection")
	}
	return deleted
}

// purgeSnapshot deletes every remaining run-start snapshot file after a
// successful run: processed and defective files alike, plus over-budget
// files whose deletion failed at selection. It receives the frozen snapshot
// minus what selection already deleted — never a fresh listing — so files
// captured during the run stay untouched and remain eligible next run. A
// missing file counts as purged, since the host's retention cleanup may
// have removed it; a per-file failure is logged and non-fatal, leaving the
// file eligible for the next run with no separate recovery.
func (c *Coordinator) purgeSnapshot(chatID int64, remaining []string, log *logging.Logger) {
	if len(remaining) == 0 {
		return
	}
	purged := 0
	for _, outcome := range c.buffer.Delete(chatID, remaining) {
		entry := log.WithString("file", outcome.Filename)
		if outcome.Err != nil {
			entry.WithError(outcome.Err).
				Warn("dreaming purge failed; the file stays in the buffer and remains eligible for the next run")
			continue
		}
		purged++
		entry.Info("dreaming snapshot file purged after the successful run")
	}
	log.WithInt("snapshot_files", len(remaining)).
		WithInt("purged_files", purged).
		WithInt("failed_files", len(remaining)-purged).
		Info("dreaming snapshot purge finished")
}

// wordBudget returns the word budget of one run's window. An unset budget
// selects the configured default, the same value the config loader assumes:
// taken literally, a zero budget would keep one file per run and discard
// every older one.
func (c *Coordinator) wordBudget() int {
	if c.cfg.WordBudget > 0 {
		return c.cfg.WordBudget
	}
	return config.DefaultDreamingConfig().WordBudget
}
