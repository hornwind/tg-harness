package toolsearch

import (
	"context"
	"sync"
	"unicode"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/pkg/logging"
)

// deterministicSummaryCap bounds the deterministic fallback summary,
// measured in Unicode code points (never UTF-8 byte indexes).
const deterministicSummaryCap = 120

// sentenceTerminators lists the code points that can end the first sentence
// of a normalized description.
var sentenceTerminators = map[rune]bool{
	'.': true,
	'!': true,
	'?': true,
	'。': true,
	'！': true,
	'？': true,
}

// ResolvedSummaries maps exact registry name -> resolved summary. Immutable
// after ResolveSummaries returns.
type ResolvedSummaries map[string]string

// ResolveStats reports how resolved summaries were produced. The four
// counts partition the candidate set exactly: every candidate lands in
// exactly one of CacheHit/Generated/Fallback/Skipped, so their sum always
// equals the candidate count. Fallback counts generation failures only;
// Skipped counts candidates never started because the startup deadline
// passed (they serve deterministic text like Fallback, but no generation
// was attempted). Background-pass outcomes are logged separately and never
// edit these counts.
type ResolveStats struct {
	CacheHit  int
	Generated int
	Fallback  int
	Skipped   int
}

// SkippedCandidate pairs a deadline-skipped candidate's owned metadata copy
// with the source hash the sync pass already computed for it. The background
// continuation persists records with this hash: the metadata snapshot is
// frozen, so the hash must never be recomputed.
type SkippedCandidate struct {
	Cand CandidateMeta
	Hash string
}

// ResolveSummaries resolves every candidate exactly once: a cache hit with a
// matching fingerprint and valid content, else generation with a cache
// write, else deterministic extraction (never persisted). Duplicate names
// resolve once and the first occurrence wins. A nil store disables the cache
// entirely (every candidate misses; nothing is written) so a startup without
// a database still resolves, all-fallback or through generation. Cache reads
// run sequentially; generation runs bounded-parallel under ctx, which
// carries the overall startup deadline: candidates not started or
// unfinished when the deadline passes serve deterministic text for this
// process. The third return value lists those never-started candidates in
// queue order (owned metadata copies plus their precomputed hashes) for the
// post-startup background continuation; in-flight deadline casualties are
// not on it, they already failed inside generation. cands is never mutated.
func ResolveSummaries(ctx context.Context, store SummaryStore, gen *SummaryGenerator, cands []CandidateMeta) (ResolvedSummaries, ResolveStats, []SkippedCandidate) {
	resolved := make(ResolvedSummaries)
	var stats ResolveStats
	var skipped []SkippedCandidate

	type pending struct {
		cand CandidateMeta
		hash string
	}
	queue := make([]pending, 0, len(cands))
	seen := make(map[string]bool, len(cands))
	for _, cand := range cands {
		if seen[cand.Name] {
			continue
		}
		seen[cand.Name] = true

		hash, ferr := SourceFingerprint(cand.Name, cand.Description, cand.Parameters)
		if ferr != nil {
			// A fingerprint failure is a plain cache miss: the candidate
			// proceeds to generation, which fails at prompt build on the
			// same parameters and falls back deterministically without a
			// model call.
			logging.GetLogger().
				WithString("component", "toolsearch").
				WithString("tool", cand.Name).
				WithError(ferr).
				Warn("summary fingerprint failed; treating the candidate as a cache miss")
			hash = ""
		}
		var rec SummaryRecord
		found := false
		readOK := false
		if store != nil {
			var err error
			rec, found, err = store.Get(cand.Name)
			readOK = err == nil
			if err != nil {
				// A failing read must not abort startup: treat it as a miss.
				logging.GetLogger().
					WithString("component", "toolsearch").
					WithString("tool", cand.Name).
					WithError(err).
					Warn("summary cache read failed; treating the record as missing and regenerating")
			}
		}
		normalized := NormalizeSummaryText(rec.Summary)
		if readOK && found && rec.SourceHash == hash && normalized != "" && utf8.RuneCountInString(normalized) <= summaryMaxCodePoints {
			// The served value is the validated value: normalization happens
			// once on adoption so sizing, catalog rendering, and summary-mode
			// search all see the same text. The stored record itself is never
			// rewritten.
			resolved[cand.Name] = normalized
			stats.CacheHit++
			summaryStepLogger(cand.Name).Debug("summary cache hit")
			continue
		}
		queue = append(queue, pending{cand: cand, hash: hash})
	}

	var mu sync.Mutex
	skip := func(p pending) {
		mu.Lock()
		defer mu.Unlock()
		resolved[p.cand.Name] = DeterministicSummary(p.cand.Description)
		// A deadline skip is not a generation failure: only Skipped grows,
		// keeping the four counts a partition of the candidate set.
		stats.Skipped++
		skipped = append(skipped, SkippedCandidate{Cand: p.cand, Hash: p.hash})
		summaryStepLogger(p.cand.Name).Debug("summary deadline skipped")
	}

	// Generation slots are capped so at most generationConcurrency model
	// requests are in flight at once; ctx carries the overall deadline.
	sem := make(chan struct{}, generationConcurrency)
	var wg sync.WaitGroup
	for _, p := range queue {
		if ctx.Err() != nil {
			skip(p)
			continue
		}
		wg.Add(1)
		go func(p pending) {
			defer wg.Done()
			select {
			case sem <- struct{}{}:
				defer func() { <-sem }()
			case <-ctx.Done():
				skip(p)
				return
			}
			// A slot can free at the same moment the deadline passes;
			// taking it must not turn an unstarted candidate into a call.
			if ctx.Err() != nil {
				skip(p)
				return
			}
			summaryStepLogger(p.cand.Name).Debug("summary candidate started")
			text, ok, _ := generateAndCache(ctx, store, gen, p.cand, p.hash)
			mu.Lock()
			defer mu.Unlock()
			if !ok {
				resolved[p.cand.Name] = DeterministicSummary(p.cand.Description)
				summaryStepLogger(p.cand.Name).Debug("summary deterministic fallback")
				stats.Fallback++
				return
			}
			resolved[p.cand.Name] = text
			stats.Generated++
		}(p)
	}
	wg.Wait()
	return resolved, stats, skipped
}

// DeterministicSummary extracts the fallback summary from a description:
// normalize whitespace, take the first sentence (through the first sentence
// terminator followed by whitespace or end-of-string), or the whole
// normalized description when no such boundary exists, capped at
// deterministicSummaryCap code points. With generation disabled or failed,
// the resolved output is byte-identical to this function.
func DeterministicSummary(description string) string {
	normalized := NormalizeSummaryText(description)
	if end, ok := firstSentenceEnd(normalized); ok {
		normalized = normalized[:end]
	}
	runes := []rune(normalized)
	if len(runes) > deterministicSummaryCap {
		runes = runes[:deterministicSummaryCap]
	}
	return string(runes)
}

// firstSentenceEnd returns the byte index just past the first sentence
// terminator that is followed by whitespace or end-of-string. A terminator
// glued to a following word (as in "v1.5" or "Dr.Smith") is not a boundary.
func firstSentenceEnd(s string) (int, bool) {
	for i, r := range s {
		if !sentenceTerminators[r] {
			continue
		}
		next := i + utf8.RuneLen(r)
		if next == len(s) {
			return next, true
		}
		if nr, size := utf8.DecodeRuneInString(s[next:]); size > 0 && unicode.IsSpace(nr) {
			return next, true
		}
	}
	return 0, false
}
