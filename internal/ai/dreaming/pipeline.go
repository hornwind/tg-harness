package dreaming

import (
	"context"
	"errors"
	"fmt"

	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// The three pooled tasks of a run, named as every per-task log line labels
// them.
const (
	stageTail         = "tail"
	stageConsolidator = "consolidator"
	stageGraph        = "graph"
)

// agentPhases runs the two agent passes that follow window selection. The
// consolidator merges the selected window, the blocked-chat precondition is
// checked again, and the graph agent applies the consolidated statements to
// the chat's graph memory.
//
// A pass that does not complete fails the run and leaves every input in the
// buffer for the next occurrence. A run whose both passes completed purges
// the run-start snapshot whatever its outcome summary says: a finished task
// is a successful pass, skipped statements and unknown outcomes included.
//
// The run is silent. Nothing here reaches the chat: no message is sent, no
// scheduled run is created, and nothing is written to the chat's model
// history. The outcome reaches the operator through the logs alone, and the
// caller persists the returned status.
func (c *Coordinator) agentPhases(runCtx context.Context, run *runState, log *logging.Logger, sel *selection) models.RunStatus {
	src := agentSources{Defs: c.agentDefs, Backends: c.agentBackends}

	consolidated, err := c.runConsolidator(runCtx, run, log, src, sel.feed)
	if err != nil {
		taskFailure(log, stageConsolidator, err).
			Error("dreaming run failed: the consolidator task did not complete; the selected and defective files are retained")
		return models.StatusFailed
	}
	logUsage(log, stageConsolidator, consolidated.GenerationInfo)

	// The admission check can be stale by now: the consolidator may have run
	// for a long time, and a chat whose mutations were blocked in the
	// meantime must not be written to. A refusal keeps every input for the
	// next occurrence, so it never purges.
	if c.MutationsBlocked(run.chatID) {
		log.Warn("dreaming run refused before the graph pass: chat mutations are blocked; the selected and defective files are retained and nothing is purged")
		return models.StatusFailed
	}

	outcome, err := c.runGraphAgent(runCtx, run, log, src, consolidated.Text)
	if err != nil {
		taskFailure(log, stageGraph, err).
			Error("dreaming run failed: the graph task did not complete; the selected and defective files are retained")
		return models.StatusFailed
	}
	logUsage(log, stageGraph, outcome.GenerationInfo)
	// The summary is the agent's final answer exactly as it came back. The
	// operation counts in it are what the model reports, not a measurement:
	// they are never parsed or corrected here.
	log.WithString("outcome_summary", outcome.Text).
		Info("dreaming outcome summary logged verbatim; the operation counts in it are model-reported, not measured")

	c.purgeSnapshot(run.chatID, sel.remaining, log)
	// The purge is non-fatal: a file whose deletion failed stays in the
	// buffer, so this line states what finished, never what was removed.
	log.WithInt("window_files", len(sel.feed)).
		Info("dreaming run completed: both agent passes finished; purge results are logged per file")
	return models.StatusCompleted
}

// taskFailure adds the fields of a pooled task that did not complete: its
// stage, whether the shared pool refused it for lack of capacity (the event
// behind an operator's pool-size decision), and the error.
func taskFailure(log *logging.Logger, stage string, err error) *logging.Logger {
	return log.WithString("stage", stage).
		WithBool("pool_at_capacity", errors.Is(err, agentpool.ErrPoolFull)).
		WithError(err)
}

// logUsage logs the usage of one finished agent task: every token counter
// the model client reported, as a typed field named after its kind. A task
// whose client reported nothing still gets the line, marked as unreported,
// so a missing counter is never mistaken for a zero.
func logUsage(log *logging.Logger, stage string, generationInfo map[string]any) {
	entry := log.WithString("stage", stage)
	reported := 0
	for key, kind := range metrics.GenerationInfoKind {
		tokens, ok := reportedTokens(generationInfo[key])
		if !ok {
			continue
		}
		reported++
		entry = entry.WithInt64(fmt.Sprintf("%s_tokens", kind), tokens)
	}
	entry.WithBool("usage_reported", reported > 0).
		Info("dreaming agent task completed; token counts are as the model client reported them")
}

// reportedTokens reads one token counter out of a model client's generation
// info. The clients fill the counters with Go integers or, when a provider
// decodes its usage as JSON numbers, with float64; any other type counts as
// not reported.
func reportedTokens(raw any) (int64, bool) {
	switch v := raw.(type) {
	case int:
		return int64(v), true
	case int32:
		return int64(v), true
	case int64:
		return v, true
	case float64:
		return int64(v), true
	default:
		return 0, false
	}
}
