package toolsearch

import (
	"context"
	"fmt"
	"strings"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

// Per-step Debug messages of the synchronous pass, the shared
// generate-and-cache sequence, and the background continuation. Mirrored
// here so the log-capture test fails loudly if a step line drifts.
const (
	debugCandidateStarted    = "summary candidate started"
	debugCacheHit            = "summary cache hit"
	debugGenerationStarted   = "summary generation started"
	debugOverlongRetry       = "summary overlong retry"
	debugGenerationFailed    = "summary generation attempt failed"
	debugDeterministicFall   = "summary deterministic fallback"
	debugDeadlineSkipped     = "summary deadline skipped"
	debugBackgroundContinued = "summary background continued"
	debugBackgroundDone      = "summary background done"
)

// expiredCtx returns a context whose deadline has already passed, so every
// candidate lands in the Skipped class.
func expiredCtx(t *testing.T) context.Context {
	t.Helper()
	ctx, cancel := context.WithTimeout(t.Context(), 0)
	t.Cleanup(cancel)
	return ctx
}

// skippedFromExpiredDeadline resolves candidates under an already-expired
// deadline and returns the surfaced skipped list: every candidate skipped in
// queue order, each carrying its precomputed hash.
func skippedFromExpiredDeadline(t *testing.T, store SummaryStore, gen *SummaryGenerator, cands []CandidateMeta) []SkippedCandidate {
	t.Helper()
	_, stats, skipped := ResolveSummaries(expiredCtx(t), store, gen, cands)
	require.Len(t, skipped, len(cands))
	require.Equal(t, ResolveStats{Skipped: len(cands)}, stats)
	return skipped
}

// countStep returns how many Debug entries with the exact message carry the
// given tool field.
func countStep(logs *observer.ObservedLogs, msg, tool string) int {
	n := 0
	for _, entry := range logs.FilterMessage(msg).FilterLevelExact(zapcore.DebugLevel).All() {
		if entry.ContextMap()["tool"] == tool {
			n++
		}
	}
	return n
}

func TestContinueSkippedSummaries(t *testing.T) {
	t.Run("persists one record per candidate with the precomputed hash", func(t *testing.T) {
		store := newMemStore()
		cands := []CandidateMeta{
			resolveCandidate("mcp__a__one", "First background line. Tail."),
			resolveCandidate("mcp__b__two", "Second background line. Tail."),
			resolveCandidate("mcp__c__three", "Third background line. Tail."),
		}
		model := newNameScriptedModel(successScript(candidateNames(cands)...))
		gen := NewSummaryGenerator(model)
		skipped := skippedFromExpiredDeadline(t, store, gen, cands)

		ContinueSkippedSummaries(t.Context(), store, gen, skipped)

		assert.Equal(t, 3, model.calls)
		assert.Equal(t, 3, store.putCount())
		hashByCand := make(map[string]string, len(skipped))
		for _, e := range skipped {
			hashByCand[e.Cand.Name] = e.Hash
		}
		for _, cand := range cands {
			rec, found := store.get(cand.Name)
			require.True(t, found, fmt.Sprintf("expected a stored record for %s", cand.Name))
			assert.Equal(t, fmt.Sprintf("summary for %s", cand.Name), rec.Summary)
			assert.Equal(t, hashByCand[cand.Name], rec.SourceHash,
				"the persisted hash must be the sync pass's precomputed value")
		}
	})

	t.Run("sentinel hash proves no fingerprint recomputation", func(t *testing.T) {
		store := newMemStore()
		cand := resolveCandidate("mcp__z__sentinel", "Sentinel line. Tail.")
		model := newNameScriptedModel(successScript(cand.Name))
		// A hand-built entry whose hash cannot be the real fingerprint: if
		// the continuation recomputed it, the stored record would differ.
		skipped := []SkippedCandidate{{Cand: cand, Hash: "precomputed-sentinel-hash"}}

		ContinueSkippedSummaries(t.Context(), store, NewSummaryGenerator(model), skipped)

		rec, found := store.get(cand.Name)
		require.True(t, found)
		assert.Equal(t, "precomputed-sentinel-hash", rec.SourceHash)
	})

	t.Run("concurrency capped at the generation bound", func(t *testing.T) {
		store := newMemStore()
		var cands []CandidateMeta
		for i := range 8 {
			cands = append(cands, resolveCandidate(
				fmt.Sprintf("mcp__x__tool%d", i),
				fmt.Sprintf("Background thing %d.", i),
			))
		}
		skipped := make([]SkippedCandidate, 0, len(cands))
		for _, cand := range cands {
			skipped = append(skipped, SkippedCandidate{Cand: cand, Hash: fmt.Sprintf("hash-%s", cand.Name)})
		}
		model := &gatedModel{release: make(chan struct{})}
		gen := NewSummaryGenerator(model)
		done := make(chan struct{})
		go func() {
			ContinueSkippedSummaries(t.Context(), store, gen, skipped)
			close(done)
		}()

		require.Eventually(t, func() bool {
			return model.callCount() == generationConcurrency
		}, 2*time.Second, 2*time.Millisecond)
		require.Never(t, func() bool {
			return model.callCount() > generationConcurrency
		}, 150*time.Millisecond, 10*time.Millisecond)

		close(model.release)
		select {
		case <-done:
		case <-time.After(5 * time.Second):
			t.Fatal("background continuation did not finish after release")
		}

		assert.Equal(t, 8, model.callCount())
		assert.LessOrEqual(t, model.maxInFlight(), generationConcurrency)
		assert.Equal(t, 8, store.putCount())
	})

	t.Run("failure logs per candidate and moves on", func(t *testing.T) {
		logs := captureToolSearchLogs(t)
		store := newMemStore()
		goodOne := resolveCandidate("mcp__g__goodone", "Good one line. Tail.")
		bad := resolveCandidate("mcp__g__bad", "Bad line. Tail.")
		goodTwo := resolveCandidate("mcp__g__goodtwo", "Good two line. Tail.")
		model := newNameScriptedModel(map[string]genResponse{
			goodOne.Name: {text: "first survivor"},
			bad.Name:     {err: fmt.Errorf("backend died mid-generation")},
			goodTwo.Name: {text: "second survivor"},
		})
		gen := NewSummaryGenerator(model)
		skipped := []SkippedCandidate{{Cand: goodOne}, {Cand: bad}, {Cand: goodTwo}}

		ContinueSkippedSummaries(t.Context(), store, gen, skipped)

		assert.Equal(t, 3, model.calls, "a failing candidate must not stop the others")
		assert.Equal(t, 2, store.putCount())
		_, found := store.get(bad.Name)
		assert.False(t, found, "a failed background attempt persists nothing")
		assert.Equal(t, 1, countStep(logs, debugGenerationFailed, bad.Name))
		assert.Equal(t, 1, countStep(logs, debugBackgroundContinued, goodTwo.Name))
		doneEntries := logs.FilterMessage(debugBackgroundDone).FilterLevelExact(zapcore.DebugLevel).All()
		require.Len(t, doneEntries, 1)
		assert.Equal(t, int64(2), doneEntries[0].ContextMap()["persisted"],
			"only the two candidates whose records were actually written count as persisted")
	})

	t.Run("put failure still generates but counts nothing persisted", func(t *testing.T) {
		logs := captureToolSearchLogs(t)
		store := newMemStore()
		store.putErr = fmt.Errorf("database is read-only")
		cand := resolveCandidate("mcp__p__putfail", "Put fail line. Tail.")
		model := newNameScriptedModel(successScript(cand.Name))
		gen := NewSummaryGenerator(model)

		ContinueSkippedSummaries(t.Context(), store, gen, []SkippedCandidate{{Cand: cand}})

		assert.Equal(t, 1, model.calls, "a failed cache write must not discard the generated summary")
		assert.Equal(t, 1, store.putCount(), "the failed write was still attempted")
		doneEntries := logs.FilterMessage(debugBackgroundDone).FilterLevelExact(zapcore.DebugLevel).All()
		require.Len(t, doneEntries, 1)
		assert.Equal(t, int64(0), doneEntries[0].ContextMap()["persisted"],
			"a failed cache write must not count as a persisted record")
	})

	t.Run("nil generator makes no calls and writes nothing", func(t *testing.T) {
		store := newMemStore()
		cand := resolveCandidate("mcp__n__nilgen", "Nil gen line. Tail.")
		model := newNameScriptedModel(nil)
		skipped := []SkippedCandidate{{Cand: cand}}

		ContinueSkippedSummaries(t.Context(), store, nil, skipped)
		ContinueSkippedSummaries(t.Context(), store, NewSummaryGenerator(model), nil)

		assert.Equal(t, 0, model.calls)
		assert.Equal(t, 0, store.putCount())
	})

	t.Run("nil store still generates and persists nothing", func(t *testing.T) {
		logs := captureToolSearchLogs(t)
		cands := []CandidateMeta{
			resolveCandidate("mcp__s__storeless", "No store line. Tail."),
			resolveCandidate("mcp__s__storeless2", "No store line two. Tail."),
		}
		model := newNameScriptedModel(successScript(candidateNames(cands)...))
		gen := NewSummaryGenerator(model)
		skipped := skippedFromExpiredDeadline(t, nil, gen, cands)

		ContinueSkippedSummaries(t.Context(), nil, gen, skipped)

		assert.Equal(t, len(cands), model.calls,
			"without a store the continuation still runs, it just persists nothing")
		doneEntries := logs.FilterMessage(debugBackgroundDone).FilterLevelExact(zapcore.DebugLevel).All()
		require.Len(t, doneEntries, 1)
		assert.Equal(t, int64(0), doneEntries[0].ContextMap()["persisted"],
			"a nil store persists nothing, so the done line must count zero records")
	})
}

func TestContinueSkippedSummaries_FrozenCatalogUnchanged(t *testing.T) {
	view := newFakeRegistryView(
		ftool("mcp__f__one", "Frozen one description. Tail.", map[string]any{"type": "object"}),
		ftool("mcp__f__two", "Frozen two description. Tail.", map[string]any{"type": "object"}),
	)
	cfg := enabledCfg()
	cands := DeriveCandidates(view, cfg)
	require.Len(t, cands, 2)
	store := newMemStore()
	model := newNameScriptedModel(successScript(candidateNames(cands)...))
	gen := NewSummaryGenerator(model)
	resolved, stats, skipped := ResolveSummaries(expiredCtx(t), store, gen, cands)
	require.Len(t, skipped, 2)
	set := Finalize(cfg, cands, resolved, nil)
	require.NotNil(t, set)

	beforeCatalogMain := set.Catalog(requeststate.ScopeMain)
	beforeCatalogWiki := set.Catalog(requeststate.ScopeWiki)
	beforeSchemas := string(mustMarshalEntry(t, view.GetOpenAISchemas()))
	beforeEligible := set.Eligible(requeststate.ScopeMain)
	beforeSummaries := make(map[string]string, len(cands))
	beforeDocs := make(map[string]string, len(cands))
	for _, cand := range cands {
		beforeSummaries[cand.Name] = set.Summary(cand.Name)
		doc, ok := set.SnapshotDoc(cand.Name)
		require.True(t, ok)
		beforeDocs[cand.Name] = string(mustMarshalEntry(t, doc))
	}

	ContinueSkippedSummaries(t.Context(), store, gen, skipped)

	assert.Equal(t, beforeCatalogMain, set.Catalog(requeststate.ScopeMain),
		"the published catalog must stay frozen after the background pass")
	assert.Equal(t, beforeCatalogWiki, set.Catalog(requeststate.ScopeWiki))
	assert.Equal(t, beforeSchemas, string(mustMarshalEntry(t, view.GetOpenAISchemas())),
		"the registry schema output must stay frozen after the background pass")
	assert.Equal(t, beforeEligible, set.Eligible(requeststate.ScopeMain))
	for _, cand := range cands {
		assert.Equal(t, beforeSummaries[cand.Name], set.Summary(cand.Name),
			"generated records take effect on the next restart only")
		doc, ok := set.SnapshotDoc(cand.Name)
		require.True(t, ok)
		assert.Equal(t, beforeDocs[cand.Name], string(mustMarshalEntry(t, doc)))
	}
	// The sync pass's own results are untouched by the continuation.
	assert.Equal(t, ResolveStats{Skipped: 2}, stats)
	for _, cand := range cands {
		assert.Equal(t, DeterministicSummary(cand.Description), resolved[cand.Name])
	}
}

func TestContinueSkippedSummaries_NextRestartAdoptsCache(t *testing.T) {
	store := newMemStore()
	cands := []CandidateMeta{
		resolveCandidate("mcp__r__one", "Restart one line. Tail."),
		resolveCandidate("mcp__r__two", "Restart two line. Tail."),
	}
	warmModel := newNameScriptedModel(successScript(candidateNames(cands)...))
	gen := NewSummaryGenerator(warmModel)
	skipped := skippedFromExpiredDeadline(t, store, gen, cands)

	ContinueSkippedSummaries(t.Context(), store, gen, skipped)
	assert.Equal(t, 2, warmModel.calls)

	// Next restart: an empty-script model makes any call fail loudly, so
	// cache hits prove adoption without generation.
	coldModel := newNameScriptedModel(nil)
	got, stats, skippedAgain := ResolveSummaries(t.Context(), store, NewSummaryGenerator(coldModel), cands)

	assert.Equal(t, ResolveStats{CacheHit: 2}, stats)
	assert.Equal(t, 0, coldModel.calls)
	assert.Empty(t, skippedAgain)
	for _, cand := range cands {
		assert.Equal(t, fmt.Sprintf("summary for %s", cand.Name), got[cand.Name])
	}
}

// TestBackgroundDebugStepsLogged pins every enumerated per-step Debug line
// in its own pass: sync steps (candidate started, cache hit, generation
// started, overlong retry, failure, deterministic fallback, deadline skip)
// and background steps (per-candidate continued, pass-end done). No
// t.Parallel: the observer swaps the logging singleton.
func TestBackgroundDebugStepsLogged(t *testing.T) {
	logs := captureToolSearchLogs(t)

	// Sync pass, deadline already expired: the skip step fires per candidate.
	skipCands := []CandidateMeta{
		resolveCandidate("mcp__s__skipone", "Skip one line. Tail."),
		resolveCandidate("mcp__s__skiptwo", "Skip two line. Tail."),
	}
	skipModel := newNameScriptedModel(successScript(candidateNames(skipCands)...))
	skipGen := NewSummaryGenerator(skipModel)
	_, _, skipped := ResolveSummaries(expiredCtx(t), newMemStore(), skipGen, skipCands)
	require.Len(t, skipped, 2)
	require.Equal(t, 0, skipModel.calls)

	// Sync pass, cache hit: a pre-populated store resolves without a model call.
	hitCand := resolveCandidate("mcp__s__hit", "Cache hit line. Tail.")
	hitStore := newMemStore()
	seedValidRecord(t, hitStore, hitCand, "cached hit summary")
	_, _, _ = ResolveSummaries(t.Context(), hitStore, NewSummaryGenerator(newNameScriptedModel(nil)), []CandidateMeta{hitCand})

	// Sync pass, overlong then short: the retry step fires between attempts.
	overCand := resolveCandidate("mcp__s__overlong", "Overlong line. Tail.")
	overModel := &fakeGenModel{responses: []genResponse{
		{text: strings.Repeat("x", summaryMaxCodePoints+1)},
		{text: "short retry summary"},
	}}
	_, _, _ = ResolveSummaries(t.Context(), newMemStore(), NewSummaryGenerator(overModel), []CandidateMeta{overCand})

	// Sync pass, failure: the failure and deterministic-fallback steps fire.
	failCand := resolveCandidate("mcp__s__fail", "Failure line. Tail.")
	failModel := newNameScriptedModel(map[string]genResponse{
		failCand.Name: {err: fmt.Errorf("backend down")},
	})
	_, _, _ = ResolveSummaries(t.Context(), newMemStore(), NewSummaryGenerator(failModel), []CandidateMeta{failCand})

	// Background pass over the skipped list: the shared generation step
	// fires again, the sync-only steps never do.
	ContinueSkippedSummaries(t.Context(), newMemStore(), skipGen, skipped)

	assert.Equal(t, 1, countStep(logs, debugCandidateStarted, overCand.Name))
	assert.Equal(t, 1, countStep(logs, debugCacheHit, hitCand.Name))
	assert.Equal(t, 1, countStep(logs, debugGenerationStarted, overCand.Name))
	assert.Equal(t, 1, countStep(logs, debugOverlongRetry, overCand.Name))
	assert.Equal(t, 1, countStep(logs, debugGenerationFailed, failCand.Name))
	assert.Equal(t, 1, countStep(logs, debugDeterministicFall, failCand.Name))
	assert.Equal(t, len(skipCands), logs.FilterMessage(debugDeadlineSkipped).FilterLevelExact(zapcore.DebugLevel).Len())
	for _, e := range skipped {
		assert.Equal(t, 1, countStep(logs, debugBackgroundContinued, e.Cand.Name))
		assert.Equal(t, 1, countStep(logs, debugGenerationStarted, e.Cand.Name),
			"the background pass reuses the shared generation step")
		assert.Zero(t, countStep(logs, debugCandidateStarted, e.Cand.Name),
			"the candidate-started step belongs to the sync pass only")
		assert.Equal(t, 1, countStep(logs, debugDeadlineSkipped, e.Cand.Name),
			"each skipped candidate logs the deadline step exactly once, in the sync pass")
	}
	assert.Equal(t, 1, logs.FilterMessage(debugBackgroundDone).FilterLevelExact(zapcore.DebugLevel).Len())
	// A cache read never happens in the background pass.
	assert.Equal(t, 1, logs.FilterMessage(debugCacheHit).FilterLevelExact(zapcore.DebugLevel).Len())
}
