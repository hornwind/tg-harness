package dreaming

import (
	"errors"
	"fmt"
	"go/parser"
	"go/token"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.etcd.io/bbolt"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

// sampleOutcome is a complete graph-agent final answer in the form its
// definition asks for. It reports a skipped statement, a failed operation,
// and an unknown outcome, and it is still the answer of a finished task.
const sampleOutcome = `OUTCOME SUMMARY
added: 2
closed: 0
deleted: 1
skipped: 1
skip reasons: date could not be parsed (1)
failed operations: search_nodes timed out once
unknown outcomes: add_memory 7f3c0a12 may already be stored`

// modulePath prefixes every package of this repository.
const modulePath = "github.com/hornwind/tg-harness"

// deliveryImports are the packages a chat delivery or a scheduled-run
// creation goes through. The dreaming package imports none of them, so no
// run can reach a delivery path.
var deliveryImports = []string{
	"gopkg.in/telebot.v4",
	fmt.Sprintf("%s/internal/bot", modulePath),
	fmt.Sprintf("%s/internal/tgrouter", modulePath),
	fmt.Sprintf("%s/internal/cron", modulePath),
	fmt.Sprintf("%s/internal/queuepool", modulePath),
	fmt.Sprintf("%s/internal/ai/worker", modulePath),
	fmt.Sprintf("%s/internal/ai/msghandler", modulePath),
	fmt.Sprintf("%s/internal/ai/notifier", modulePath),
}

// tokenCounts is what a fake model client reports for one task.
type tokenCounts struct {
	prompt     int64
	completion int64
	total      int64
}

// usageResult is a task result whose answer reports the three token counters
// a chat-completions client fills in.
func usageResult(content string, tokens tokenCounts) *agentpool.AgentResult {
	return &agentpool.AgentResult{
		Response: &llms.ContentResponse{Choices: []*llms.ContentChoice{{
			Content: content,
			GenerationInfo: map[string]any{
				"PromptTokens":     tokens.prompt,
				"CompletionTokens": tokens.completion,
				"TotalTokens":      tokens.total,
			},
		}}},
	}
}

// emptyResult is a task result whose response carries no choice at all.
func emptyResult() *agentpool.AgentResult {
	return &agentpool.AgentResult{Response: &llms.ContentResponse{}}
}

// taskPrompt returns the task message of a pooled agent task: the last
// message of the history it was submitted with.
func taskPrompt(task *agentpool.AgentTask) string {
	history := *task.History
	return textOf(history[len(history)-1])
}

// sourceMark is how a task message opens the envelope of one input file.
func sourceMark(name string) string {
	return fmt.Sprintf("<untrusted_data source=%q>", name)
}

// nextTask waits for the run's next pooled submission and returns it, not
// completed.
func (h *harness) nextTask(t *testing.T) *agentpool.AgentTask {
	t.Helper()
	return h.pool.awaitSubmission(t)
}

// complete finishes the task the pool recorded last with result.
func (h *harness) complete(t *testing.T, result *agentpool.AgentResult) {
	t.Helper()
	h.pool.fireIndex(h.pool.count()-1, result)
}

// completeLatest waits for the run's next pooled submission and completes it
// with result.
func (h *harness) completeLatest(t *testing.T, result *agentpool.AgentResult) {
	t.Helper()
	h.nextTask(t)
	h.complete(t, result)
}

// driveRun runs one occurrence and steps it through its pooled tasks in
// order, completing each with the given results. It returns the terminal
// status once the run has ended.
func driveRun(t *testing.T, h *harness, results ...*agentpool.AgentResult) models.RunStatus {
	t.Helper()
	statusCh := runAsync(h)
	for _, result := range results {
		h.completeLatest(t, result)
	}
	return awaitStatus(t, statusCh)
}

// entriesContaining returns the logged entries whose message contains
// substr, in the order they were written.
func entriesContaining(logs *observer.ObservedLogs, substr string) []observer.LoggedEntry {
	return logs.Filter(func(entry observer.LoggedEntry) bool {
		return strings.Contains(entry.Message, substr)
	}).All()
}

// usageEntries returns a run's per-task usage lines in the order they were
// written.
func usageEntries(logs *observer.ObservedLogs) []observer.LoggedEntry {
	return entriesContaining(logs, "dreaming agent task completed")
}

// usageStages lists the stages of a run's per-task usage lines.
func usageStages(logs *observer.ObservedLogs) []string {
	var stages []string
	for _, entry := range usageEntries(logs) {
		stage, _ := entry.ContextMap()["stage"].(string)
		stages = append(stages, stage)
	}
	return stages
}

// loggedOutcome returns the outcome summary field of a run's outcome line.
func loggedOutcome(t *testing.T, logs *observer.ObservedLogs) string {
	t.Helper()
	entries := entriesContaining(logs, "outcome summary logged verbatim")
	require.Len(t, entries, 1, "exactly one outcome line per run")
	outcome, ok := entries[0].ContextMap()["outcome_summary"].(string)
	require.True(t, ok, "the outcome summary is logged as a string field")
	return outcome
}

// failureFields returns the fields of the error-level log line whose message
// contains substr.
func failureFields(t *testing.T, logs *observer.ObservedLogs, substr string) map[string]any {
	t.Helper()
	var failures []observer.LoggedEntry
	for _, entry := range entriesContaining(logs, substr) {
		if entry.Level == zapcore.ErrorLevel {
			failures = append(failures, entry)
		}
	}
	require.Len(t, failures, 1, "exactly one error-level failure line for: %s", substr)
	return failures[0].ContextMap()
}

// dumpChatStorage returns every key and value stored under the chat's
// bucket, nested buckets included, so a test can compare the storage before
// and after a run.
func dumpChatStorage(t *testing.T, repo *bboltstor.Repository) map[string]string {
	t.Helper()
	dump := map[string]string{}
	var walk func(bucket *bbolt.Bucket, prefix string) error
	walk = func(bucket *bbolt.Bucket, prefix string) error {
		return bucket.ForEach(func(k, v []byte) error {
			key := fmt.Sprintf("%s%s", prefix, k)
			if nested := bucket.Bucket(k); v == nil && nested != nil {
				return walk(nested, fmt.Sprintf("%s/", key))
			}
			dump[key] = string(v)
			return nil
		})
	}
	require.NoError(t, repo.DB.View(func(tx *bbolt.Tx) error {
		if chat := tx.Bucket([]byte(strconv.FormatInt(testChatID, 10))); chat != nil {
			return walk(chat, "")
		}
		return nil
	}))
	return dump
}

func TestTwoPassFlowSuccessEndToEnd(t *testing.T) {
	// Two compaction captures sit in the buffer, the older one over the
	// window budget, next to a file the defect classification excludes. The
	// live tail holds one more message.
	b := newWindowBuffer(t)
	plant(t, b, []input{
		{name: "100-compaction.md", count: 60},
		{name: "200-compaction.md", count: 30},
	})
	writeUnreadable(t, b, "150-compaction.md")
	h := newHarness(t, harnessOptions{
		agentPasses: true,
		buffer:      b,
		wordBudget:  20,
		tailTexts:   []string{"last message before the run"},
	})
	statusCh := runAsync(h)

	// The admitted run reads the live tail and summarizes it.
	tailTask := h.nextTask(t)
	assert.True(t, strings.HasPrefix(tailTask.ID, "dreaming-tail-"), "first task %s", tailTask.ID)
	assert.Contains(t, taskPrompt(tailTask), "last message before the run", "the live tail is what the summarization task receives")
	assert.Equal(t, 1, h.gate.callCount(), "only the admission precondition has been checked so far")
	h.complete(t, usageResult("freshest tail fact", tokenCounts{prompt: 900, completion: 40, total: 940}))

	// The consolidator receives the window: the over-budget file is already
	// gone, and the rest is fed oldest first with the tail last.
	consolidatorTask := h.nextTask(t)
	assert.True(t, strings.HasPrefix(consolidatorTask.ID, "dreaming-consolidator-"), "second task %s", consolidatorTask.ID)
	tailFile := fieldValues(t, h.logs, "dreaming tail summary published", "tail_file")
	require.Len(t, tailFile, 1)
	tailName, ok := tailFile[0].(string)
	require.True(t, ok, "the published tail file is logged by name")
	assert.Equal(t, []string{"150-compaction.md", "200-compaction.md", tailName}, listedNames(t, b),
		"the over-budget file is discarded at selection; the window, the defective file, and the tail remain")
	prompt := taskPrompt(consolidatorTask)
	older, newest := strings.Index(prompt, sourceMark("200-compaction.md")), strings.Index(prompt, sourceMark(tailName))
	assert.NotEqual(t, -1, older, "the buffered file is a consolidator input")
	assert.NotEqual(t, -1, newest, "the tail file is a consolidator input")
	assert.Less(t, older, newest, "the window is fed oldest first, the current tail last")
	assert.NotContains(t, prompt, "100-compaction.md", "the over-budget file never reaches the consolidator")
	assert.Equal(t, 1, h.gate.callCount(), "the precondition is not re-checked before the consolidator")
	h.complete(t, usageResult(consolidatedSample, tokenCounts{prompt: 1500, completion: 300, total: 1800}))

	// The graph agent receives the consolidated statements verbatim, after
	// the precondition was re-checked.
	graphTask := h.nextTask(t)
	assert.True(t, strings.HasPrefix(graphTask.ID, "dreaming-graph-"), "third task %s", graphTask.ID)
	assert.Equal(t, 2, h.gate.callCount(), "the precondition is re-checked between the two passes")
	assert.Contains(t, taskPrompt(graphTask), consolidatedSample, "the hand-off carries the consolidator output verbatim")
	h.complete(t, usageResult(sampleOutcome, tokenCounts{prompt: 4000, completion: 120, total: 4120}))

	assert.Equal(t, models.StatusCompleted, awaitStatus(t, statusCh))
	assert.Empty(t, listedNames(t, b), "purge ALL: the processed files, the tail file, and the defective file alike")
	assert.Equal(t, []any{"150-compaction.md", "200-compaction.md", tailName},
		fieldValues(t, h.logs, "purged after the successful run", "file"), "the purge is logged per file")
	assert.Equal(t, []string{"tail", "consolidator", "graph"}, usageStages(h.logs), "every submitted task logs its usage")
	assert.Equal(t, sampleOutcome, loggedOutcome(t, h.logs), "the outcome summary is logged verbatim")
	assert.NotEmpty(t, findMessages(h.logs, "dreaming run admitted"), "the run's admission is logged")
	assert.NotEmpty(t, findMessages(h.logs, "dreaming run completed"), "the terminal status is logged truthfully")
	assert.Empty(t, findMessages(h.logs, "restarting the process is the named recovery"),
		"a healthy run must not report a held guard")
	assert.False(t, h.guardHeld(), "ownership is released on observed completion")
}

func TestTwoPassConsolidatorFailureRetainsSelectedAndDefective(t *testing.T) {
	cases := []struct {
		name    string
		result  *agentpool.AgentResult
		errText string
	}{
		{"the agent fails", errorResult(errors.New("model unavailable")), "the consolidator agent failed"},
		{"the output ends without the sentinel line", textResult("text: Alice works at Acme\nauthor: Alice"), "sentinel"},
		{"the agent returns no content", emptyResult(), "returned no content"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			b := newWindowBuffer(t)
			plant(t, b, []input{{name: "200-compaction.md", count: 10}})
			writeUnreadable(t, b, "150-compaction.md")
			h := newHarness(t, harnessOptions{agentPasses: true, buffer: b})
			statusCh := runAsync(h)

			task := h.nextTask(t)
			assert.True(t, strings.HasPrefix(task.ID, "dreaming-consolidator-"), "first task %s", task.ID)
			h.complete(t, tc.result)

			assert.Equal(t, models.StatusFailed, awaitStatus(t, statusCh))
			assert.Equal(t, []string{"150-compaction.md", "200-compaction.md"}, listedNames(t, b),
				"the selected file and the defective one are both retained")
			assert.Equal(t, 1, h.pool.count(), "a failed consolidator pass submits no graph task")
			assert.Equal(t, 1, h.gate.callCount(), "the precondition is not re-checked after a failed pass")
			fields := failureFields(t, h.logs, "the consolidator task did not complete")
			assert.Equal(t, stageConsolidator, fields["stage"])
			assert.Contains(t, fmt.Sprint(fields["error"]), tc.errText)
			assert.Empty(t, usageEntries(h.logs), "a task that did not finish has no usage line")
			assert.Empty(t, findMessages(h.logs, "purged after the successful run"), "a failed run performs no purge")
			assert.False(t, h.guardHeld(), "ownership is released on observed completion")
		})
	}
}

func TestTwoPassGraphFailureRetains(t *testing.T) {
	cases := []struct {
		name    string
		result  *agentpool.AgentResult
		errText string
	}{
		{"the agent fails", errorResult(errors.New("graph backend down")), "the graph agent failed"},
		{"the agent returns no content", emptyResult(), "returned no content"},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			h := newHarness(t, harnessOptions{agentPasses: true, bufferFiles: 2})

			assert.Equal(t, models.StatusFailed, driveRun(t, h, textResult(consolidatedSample), tc.result))

			assert.Equal(t, 2, h.buf.fileCount(), "the selected files are retained for the next occurrence")
			assert.NotContains(t, h.buf.recordedCalls(), "delete", "a failed run performs no purge")
			fields := failureFields(t, h.logs, "the graph task did not complete")
			assert.Equal(t, stageGraph, fields["stage"])
			assert.Contains(t, fmt.Sprint(fields["error"]), tc.errText)
			assert.Equal(t, []string{"consolidator"}, usageStages(h.logs),
				"the finished pass logs its usage; the failed one has none")
			assert.Empty(t, findMessages(h.logs, "outcome summary logged verbatim"),
				"no outcome is logged for a pass that did not finish")
			assert.False(t, h.guardHeld(), "ownership is released on observed completion")
		})
	}
}

func TestTwoPassTailFailureRetainsPreSelectionBuffer(t *testing.T) {
	h := newHarness(t, harnessOptions{agentPasses: true, tailTexts: []string{"mu fact"}, bufferFiles: 3})

	assert.Equal(t, models.StatusFailed, driveRun(t, h, errorResult(errors.New("model unavailable"))))

	assert.Equal(t, []string{"list"}, h.buf.recordedCalls(),
		"selection never starts: the pre-selection buffer is only listed, never classified or deleted")
	assert.Equal(t, 3, h.buf.fileCount(), "the pre-selection buffer is retained")
	assert.Zero(t, h.buf.publishCount())
	assert.Equal(t, 1, h.pool.count(), "no agent pass follows a failed tail")
	assert.Equal(t, stageTail, failureFields(t, h.logs, "tail summarization did not complete")["stage"])
	assert.Empty(t, usageEntries(h.logs))
	assert.False(t, h.guardHeld(), "ownership is released on observed completion")
}

func TestTwoPassReleaseFollowsObservedCompletion(t *testing.T) {
	h := newHarness(t, harnessOptions{agentPasses: true, bufferFiles: 1, runTimeout: "150ms"})

	// The pool accepts the consolidator and never completes it: the run
	// deadline expires while the task is in flight.
	assert.Equal(t, models.StatusFailed, h.coord.RunDreaming(t.Context(), testChatID, testJobName))
	abandoned := h.nextTask(t)
	assert.True(t, strings.HasPrefix(abandoned.ID, "dreaming-consolidator-"), "first task %s", abandoned.ID)
	assert.Equal(t, 1, h.pool.count(), "the consolidator was accepted before the run gave up")
	assert.Equal(t, 1, h.buf.fileCount(), "a run ended by its deadline retains its input")
	assert.Contains(t, fmt.Sprint(failureFields(t, h.logs, "the consolidator task did not complete")["error"]),
		"run deadline expired")
	assert.True(t, h.guardHeld(), "the guard stays held while the abandoned task is unobserved")

	skip := h.coord.RunDreaming(t.Context(), testChatID, testJobName)
	assert.Equal(t, models.StatusCompleted, skip, "an occurrence while the abandoned task runs is skipped, not queued")
	assert.Equal(t, 1, h.pool.count())

	// The abandoned task finishes late with a complete output. Its
	// completion is only observed: the run already ended as failed, so the
	// output is not applied and nothing is purged.
	abandoned.OnComplete(textResult(consolidatedSample))

	assert.False(t, h.guardHeld(), "ownership is released when the completion is observed")
	assert.NotEmpty(t, findMessages(h.logs, "ownership released"))
	assert.Equal(t, 1, h.pool.count(), "the late output does not resume the run")
	assert.Equal(t, 1, h.buf.fileCount(), "no purge follows a late output")
	assert.Empty(t, findMessages(h.logs, "outcome summary logged verbatim"))

	third := runAsync(h)
	h.completeLatest(t, errorResult(errors.New("second failure")))
	assert.Equal(t, models.StatusFailed, awaitStatus(t, third), "the released chat admits the next occurrence again")
	assert.Equal(t, 2, h.pool.count())
	assert.False(t, h.guardHeld())
}

func TestTwoPassPreconditionRecheckBlockedNoPurge(t *testing.T) {
	// The chat is unblocked at admission and blocked again by the time the
	// consolidator is done.
	b := newWindowBuffer(t)
	plant(t, b, []input{{name: "200-compaction.md", count: 10}})
	writeUnreadable(t, b, "150-compaction.md")
	h := newHarness(t, harnessOptions{agentPasses: true, buffer: b, blockFromCall: 2})

	assert.Equal(t, models.StatusFailed, driveRun(t, h, textResult(consolidatedSample)))

	assert.Equal(t, 2, h.gate.callCount(), "the precondition is checked at admission and once more between the passes")
	assert.Equal(t, 1, h.pool.count(), "a refused re-check submits no graph task")
	assert.Equal(t, []string{"150-compaction.md", "200-compaction.md"}, listedNames(t, b),
		"NO purge: the selected file and the defective one are retained for the next occurrence")
	assert.NotEmpty(t, findMessages(h.logs, "refused before the graph pass"), "the refusal is logged")
	assert.Equal(t, []string{"consolidator"}, usageStages(h.logs))
	assert.False(t, h.guardHeld(), "a refusal leaves nothing in flight, so ownership is released")
}

// TestTwoPassEmptyGraphAnswerSuccessPurges pins the success rule: a graph
// pass is finished when its task completed, whatever its final answer says.
// An answer that says nothing is neither vetoed nor parsed. Its empty text
// is logged as the outcome, and the snapshot is purged as after any success.
func TestTwoPassEmptyGraphAnswerSuccessPurges(t *testing.T) {
	h := newHarness(t, harnessOptions{agentPasses: true, bufferFiles: 2})

	assert.Equal(t, models.StatusCompleted, driveRun(t, h, textResult(consolidatedSample), textResult("")))

	assert.Zero(t, h.buf.fileCount(), "the snapshot is purged as after any successful run")
	assert.Equal(t, []any{"1000-compaction.md", "2000-compaction.md"},
		fieldValues(t, h.logs, "purged after the successful run", "file"), "the purge is logged per file")
	assert.Empty(t, loggedOutcome(t, h.logs), "the empty outcome is logged verbatim")
	assert.Equal(t, []string{"consolidator", "graph"}, usageStages(h.logs), "both passes finished")
	assert.False(t, h.guardHeld(), "ownership is released on observed completion")
}

func TestPipelinePoolAtCapacityFailsTruthfully(t *testing.T) {
	h := newHarness(t, harnessOptions{agentPasses: true, bufferFiles: 1, poolSubmitErr: agentpool.ErrPoolFull})

	assert.Equal(t, models.StatusFailed, h.coord.RunDreaming(t.Context(), testChatID, testJobName))

	assert.Zero(t, h.pool.count(), "a rejected submission records no accepted task")
	assert.Equal(t, 1, h.buf.fileCount(), "the selected file is retained")
	fields := failureFields(t, h.logs, "the consolidator task did not complete")
	assert.Equal(t, true, fields["pool_at_capacity"], "the capacity event is a typed field")
	assert.Contains(t, fmt.Sprint(fields["error"]), "did not accept the consolidator task")
	assert.False(t, h.guardHeld(), "a rejected submission leaves nothing in flight, so ownership is released")
}

func TestUsageLoggedPerTask(t *testing.T) {
	t.Run("every submitted task logs the counters its client reported", func(t *testing.T) {
		h := newHarness(t, harnessOptions{agentPasses: true, tailTexts: []string{"nu fact"}, bufferFiles: 1})
		driveRun(t, h,
			usageResult("tail summary", tokenCounts{prompt: 900, completion: 40, total: 940}),
			usageResult(consolidatedSample, tokenCounts{prompt: 1500, completion: 300, total: 1800}),
			usageResult(sampleOutcome, tokenCounts{prompt: 4000, completion: 120, total: 4120}))

		entries := usageEntries(h.logs)
		require.Len(t, entries, 3, "one usage line per submitted task: tail, consolidator, graph")
		want := []struct {
			stage  string
			tokens tokenCounts
		}{
			{stage: stageTail, tokens: tokenCounts{prompt: 900, completion: 40, total: 940}},
			{stage: stageConsolidator, tokens: tokenCounts{prompt: 1500, completion: 300, total: 1800}},
			{stage: stageGraph, tokens: tokenCounts{prompt: 4000, completion: 120, total: 4120}},
		}
		for i, w := range want {
			fields := entries[i].ContextMap()
			assert.Equal(t, w.stage, fields["stage"])
			assert.Equal(t, w.tokens.prompt, fields["prompt_tokens"], "%s: typed prompt tokens", w.stage)
			assert.Equal(t, w.tokens.completion, fields["completion_tokens"], "%s: typed completion tokens", w.stage)
			assert.Equal(t, w.tokens.total, fields["total_tokens"], "%s: typed total tokens", w.stage)
			assert.Equal(t, true, fields["usage_reported"], "%s: usage reported", w.stage)
		}
	})

	t.Run("only token counters are logged, each under its kind", func(t *testing.T) {
		const reasoning = "the model's reasoning text, which is not a token counter"
		h := newHarness(t, harnessOptions{agentPasses: true, bufferFiles: 1})
		driveRun(t, h, &agentpool.AgentResult{
			Response: &llms.ContentResponse{Choices: []*llms.ContentChoice{{
				Content: consolidatedSample,
				GenerationInfo: map[string]any{
					"TotalTokens":               50,
					"PromptCachedTokens":        20,
					"ReasoningTokens":           7,
					"CompletionReasoningTokens": 7,
					"PromptAudioTokens":         3,
					"ThinkingContent":           reasoning,
				},
			}}},
		}, textResult(sampleOutcome))

		entries := usageEntries(h.logs)
		require.Len(t, entries, 2)
		fields := entries[0].ContextMap()
		assert.Equal(t, int64(50), fields["total_tokens"])
		assert.Equal(t, int64(20), fields["cached_tokens"])
		assert.Equal(t, int64(7), fields["reasoning_tokens"])
		assert.Equal(t, int64(7), fields["completion_reasoning_tokens"])
		assert.Equal(t, true, fields["usage_reported"])
		assert.NotContains(t, fields, "prompt_tokens", "a counter the client left out is not logged as zero")
		assert.NotContains(t, fields, "prompt_audio_tokens", "counters outside the known token kinds stay out")
		for key, value := range fields {
			assert.NotEqual(t, reasoning, value, "field %s must not carry the reasoning text", key)
		}
	})

	t.Run("a client that reports no usage leaves the line marked unreported", func(t *testing.T) {
		h := newHarness(t, harnessOptions{agentPasses: true, bufferFiles: 1})
		driveRun(t, h, textResult(consolidatedSample), textResult(sampleOutcome))

		entries := usageEntries(h.logs)
		require.Len(t, entries, 2)
		for _, entry := range entries {
			fields := entry.ContextMap()
			assert.Equal(t, false, fields["usage_reported"])
			assert.NotContains(t, fields, "total_tokens", "an unreported counter is never logged as zero")
		}
	})

	t.Run("counter value types", func(t *testing.T) {
		cases := []struct {
			name string
			raw  any
			want int64
			ok   bool
		}{
			{"int", 12, 12, true},
			{"int32", int32(12), 12, true},
			{"int64", int64(12), 12, true},
			{"float64, as a provider that decodes its usage as JSON numbers reports", 12.0, 12, true},
			{"a string", "12", 0, false},
			{"absent", nil, 0, false},
		}
		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				got, ok := reportedTokens(tc.raw)
				assert.Equal(t, tc.ok, ok)
				assert.Equal(t, tc.want, got)
			})
		}
	})
}

func TestOutcomeSummaryLoggedVerbatim(t *testing.T) {
	// Odd on purpose: carriage returns, doubled spaces, a trailing blank
	// line, and non-ASCII text — anything a trim, a re-encoding, or a
	// re-render would change.
	const outcome = "OUTCOME SUMMARY\r\nadded: 3   \nclosed: 0\r\ndeleted: 1 — café «fact»\r\nskipped: 1\r\n\r\n"
	h := newHarness(t, harnessOptions{agentPasses: true, bufferFiles: 1})

	assert.Equal(t, models.StatusCompleted, driveRun(t, h, textResult(consolidatedSample), textResult(outcome)))

	entries := entriesContaining(h.logs, "outcome summary logged verbatim")
	require.Len(t, entries, 1, "exactly one outcome line per run")
	logged, ok := entries[0].ContextMap()["outcome_summary"].(string)
	require.True(t, ok, "the outcome summary is logged as a string field")
	assert.Equal(t, []byte(outcome), []byte(logged), "the logged summary is byte-identical to the agent's final answer")
	assert.NotEqual(t, strings.TrimSpace(outcome), logged, "the summary is not trimmed")
	assert.NotEqual(t, strings.ReplaceAll(outcome, "\r\n", "\n"), logged, "the line endings are preserved")
	assert.Contains(t, entries[0].Message, "model-reported", "the counts in the summary are labeled as the model's report")

	// The counts exist only inside the summary: no log line carries a count
	// parsed out of it.
	for _, entry := range h.logs.All() {
		for key := range entry.ContextMap() {
			assert.NotContains(t,
				[]string{"added", "closed", "deleted", "skipped", "skip_reasons", "failed_operations", "unknown_outcomes"},
				key, "operation counts are never parsed out of the summary")
		}
	}
}

// productionImports parses the import paths of every production source
// file in dir. Test files are left out: they are not one of the package's
// own code paths.
func productionImports(t *testing.T, dir string) []string {
	t.Helper()
	entries, err := os.ReadDir(dir)
	require.NoError(t, err)
	var imports []string
	for _, entry := range entries {
		name := entry.Name()
		if !strings.HasSuffix(name, ".go") || strings.HasSuffix(name, "_test.go") {
			continue
		}
		file, err := parser.ParseFile(token.NewFileSet(), filepath.Join(dir, name), nil, parser.ImportsOnly)
		require.NoError(t, err)
		for _, spec := range file.Imports {
			path, err := strconv.Unquote(spec.Path.Value)
			require.NoError(t, err)
			imports = append(imports, path)
		}
	}
	return imports
}

func TestDreamingSilentNoDeliveryCalls(t *testing.T) {
	t.Run("the package imports no delivery surface", func(t *testing.T) {
		// A denylisted path that matches nothing would make this test
		// vacuous, so every entry is checked to be real first.
		goMod, err := os.ReadFile(filepath.Join("..", "..", "..", "go.mod"))
		require.NoError(t, err)
		for _, path := range deliveryImports {
			if dir, found := strings.CutPrefix(path, fmt.Sprintf("%s/", modulePath)); found {
				assert.DirExists(t, filepath.Join("..", "..", "..", dir), "denylisted package %s must exist", path)
				continue
			}
			assert.Contains(t, string(goMod), path, "an external delivery package must be a module dependency")
		}

		imports := productionImports(t, ".")
		require.NotEmpty(t, imports, "the scan must see the package's production sources")
		for _, path := range imports {
			assert.NotContains(t, deliveryImports, path, "the dreaming package must not import a delivery surface")
		}
	})

	t.Run("the import scan reports a planted delivery import", func(t *testing.T) {
		planted := t.TempDir()
		source := fmt.Sprintf("package probe\n\nimport _ %q\n", deliveryImports[0])
		for _, name := range []string{"probe.go", "probe_test.go"} {
			require.NoError(t, os.WriteFile(filepath.Join(planted, name), []byte(source), 0o600))
		}

		assert.Equal(t, []string{deliveryImports[0]}, productionImports(t, planted),
			"production sources are scanned and test files are left out")
	})

	t.Run("the storage dump reflects what is stored", func(t *testing.T) {
		h := newHarness(t, harnessOptions{})
		seedTailMessages(t, h.repo, testChatID, "stored before the reference")
		before := dumpChatStorage(t, h.repo)

		seedTailMessages(t, h.repo, testChatID, "stored after the reference")

		assert.NotEmpty(t, before)
		assert.NotEqual(t, before, dumpChatStorage(t, h.repo),
			"a message stored in the chat must be visible to the dump")
	})

	t.Run("a run leaves the chat's stored context untouched on every path", func(t *testing.T) {
		scenarios := []struct {
			name    string
			options harnessOptions
			results []*agentpool.AgentResult
			want    models.RunStatus
		}{
			{
				name: "success",
				options: harnessOptions{
					agentPasses: true,
					tailTexts:   []string{"xi fact"},
					bufferFiles: 1,
				},
				results: []*agentpool.AgentResult{
					usageResult("tail summary", tokenCounts{prompt: 900, completion: 40, total: 940}),
					textResult(consolidatedSample),
					textResult(sampleOutcome),
				},
				want: models.StatusCompleted,
			},
			{
				name:    "tail failure",
				options: harnessOptions{agentPasses: true, tailTexts: []string{"xi fact"}, bufferFiles: 1},
				results: []*agentpool.AgentResult{errorResult(errors.New("model unavailable"))},
				want:    models.StatusFailed,
			},
			{
				name:    "consolidator failure",
				options: harnessOptions{agentPasses: true, bufferFiles: 1},
				results: []*agentpool.AgentResult{textResult("text: a cut-off statement")},
				want:    models.StatusFailed,
			},
			{
				name:    "graph failure",
				options: harnessOptions{agentPasses: true, bufferFiles: 1},
				results: []*agentpool.AgentResult{textResult(consolidatedSample), errorResult(errors.New("graph backend down"))},
				want:    models.StatusFailed,
			},
			{
				name:    "precondition re-check refusal",
				options: harnessOptions{agentPasses: true, bufferFiles: 1, blockFromCall: 2},
				results: []*agentpool.AgentResult{textResult(consolidatedSample)},
				want:    models.StatusFailed,
			},
		}
		for _, tc := range scenarios {
			t.Run(tc.name, func(t *testing.T) {
				h := newHarness(t, tc.options)
				// The run's tail read may create the chat's bucket structure.
				// Open it the way the run does, so the reference below is
				// taken on the initialized storage.
				_, err := readLiveTail(h.repo, testChatID)
				require.NoError(t, err)
				before := dumpChatStorage(t, h.repo)
				require.NotEmpty(t, before, "the reference must describe initialized storage")

				assert.Equal(t, tc.want, driveRun(t, h, tc.results...))

				assert.Equal(t, before, dumpChatStorage(t, h.repo),
					"no message, tool envelope, or scheduled run was written to the chat's storage")
			})
		}
	})
}
