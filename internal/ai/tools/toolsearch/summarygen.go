package toolsearch

import (
	"context"
	"encoding/json"
	"fmt"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
	"unicode"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Generation and scheduling bounds are fixed constants, not configuration.
const (
	summaryMaxCodePoints       = 640 // acceptance bound; the prompt requests a lower cap
	summaryRequestedCodePoints = 320 // requested cap for initial and retry prompts
	summaryOutputTokenCap      = 1024
	generationConcurrency      = 4 // candidates summarized in parallel at startup
	generationCallTimeout      = 120 * time.Second

	// GenerationStartupDeadline bounds the whole startup summary-resolution
	// pass. Exported so the tools-package wiring that launches the pass
	// references this constant instead of duplicating the value.
	GenerationStartupDeadline = 5 * time.Minute

	// GenerationBackgroundDeadline bounds the post-startup continuation pass
	// over deadline-skipped candidates. Same value as the startup deadline
	// under a distinct name: the background pass gets a fresh window after
	// the synchronous one is spent.
	GenerationBackgroundDeadline = 5 * time.Minute
)

// generationStartupDeadline is the internal spelling of the exported bound.
const generationStartupDeadline = GenerationStartupDeadline

// summaryRetryInstruction is the single corrective instruction appended when
// a response exceeded the acceptance bound and the request is re-run once.
var summaryRetryInstruction = fmt.Sprintf(
	"Your previous response was longer than %d Unicode code points and was discarded. Write the one-line summary again, at most %d Unicode code points.",
	summaryMaxCodePoints,
	summaryRequestedCodePoints,
)

// CandidateMeta carries the frozen metadata of one deferred candidate.
type CandidateMeta struct {
	Name        string
	Description string
	Parameters  map[string]any
}

// SummaryGenerator performs one validated generation attempt-chain per
// candidate. A nil LLM (backend unavailable) makes every call fail fast.
type SummaryGenerator struct {
	llm         llms.Model
	callTimeout time.Duration
}

// NewSummaryGenerator returns a generator bound to one LLM. llm may be nil
// when backend resolution failed; every Generate call then returns false.
func NewSummaryGenerator(llm llms.Model) *SummaryGenerator {
	return &SummaryGenerator{llm: llm, callTimeout: generationCallTimeout}
}

// Generate runs the summarizer request (plus at most one corrective re-run)
// for one candidate. It returns the accepted normalized response and true;
// ("", false) means generation failed: the caller applies the deterministic
// fallback and persists nothing.
func (g *SummaryGenerator) Generate(ctx context.Context, cand CandidateMeta) (string, bool) {
	if g == nil || g.llm == nil {
		return "", false
	}
	if ctx.Err() != nil {
		return "", false
	}
	prompt, err := buildSummaryPrompt(cand)
	if err != nil {
		warnGenerationFailure(cand.Name, "parameter schema is not JSON-serializable", err)
		return "", false
	}
	messages := []llms.MessageContent{summaryRequestMessage(prompt)}

	raw, ok := g.attempt(ctx, cand.Name, messages)
	if !ok {
		return "", false
	}
	normalized, verdict := judgeSummary(raw)
	if verdict == summaryAccepted {
		return normalized, true
	}
	if verdict == summaryInvalid {
		warnGenerationFailure(cand.Name, "response was empty or whitespace-only", nil)
		return "", false
	}

	// Overlong: discard the response and re-run the same request with one
	// corrective instruction appended; the retry must itself be valid.
	summaryStepLogger(cand.Name).Debug("summary overlong retry")
	messages = append(messages, summaryRequestMessage(summaryRetryInstruction))
	raw, ok = g.attempt(ctx, cand.Name, messages)
	if !ok {
		return "", false
	}
	normalized, verdict = judgeSummary(raw)
	switch verdict {
	case summaryAccepted:
		return normalized, true
	case summaryInvalid:
		warnGenerationFailure(cand.Name, "retry response was empty or whitespace-only", nil)
	default:
		warnGenerationFailure(cand.Name, "retry response still exceeded the code-point limit", nil)
	}
	return "", false
}

// summaryVerdict classifies one raw model response after normalization.
type summaryVerdict int

const (
	summaryAccepted summaryVerdict = iota
	summaryOverlong
	summaryInvalid
)

// judgeSummary normalizes one raw response and classifies it against the
// acceptance bound, measured in Unicode code points (never bytes).
func judgeSummary(raw string) (string, summaryVerdict) {
	normalized := NormalizeSummaryText(raw)
	switch {
	case normalized == "":
		return "", summaryInvalid
	case utf8.RuneCountInString(normalized) > summaryMaxCodePoints:
		return normalized, summaryOverlong
	default:
		return normalized, summaryAccepted
	}
}

// NormalizeSummaryText collapses every whitespace run to a single space and
// trims the ends. Generated summaries and the deterministic fallback are
// normalized identically so the catalog and search surfaces show one value.
func NormalizeSummaryText(s string) string {
	var b strings.Builder
	b.Grow(len(s))
	inSpace := false
	for _, r := range s {
		if unicode.IsSpace(r) {
			inSpace = true
			continue
		}
		if inSpace && b.Len() > 0 {
			b.WriteByte(' ')
		}
		inSpace = false
		b.WriteRune(r)
	}
	return b.String()
}

// attempt performs exactly one model round trip under the per-call timeout.
// Any error, missing choice, or tool call in the response is a failure.
func (g *SummaryGenerator) attempt(ctx context.Context, name string, messages []llms.MessageContent) (string, bool) {
	attemptCtx, cancel := context.WithTimeout(ctx, g.callTimeout)
	defer cancel()
	resp, err := g.llm.GenerateContent(attemptCtx, messages, llms.WithMaxTokens(summaryOutputTokenCap))
	if err != nil {
		warnGenerationFailure(name, "model call failed", err)
		return "", false
	}
	if resp == nil || len(resp.Choices) == 0 {
		warnGenerationFailure(name, "model returned no choices", nil)
		return "", false
	}
	choice := resp.Choices[0]
	if len(choice.ToolCalls) > 0 {
		warnGenerationFailure(name, "model returned a tool call instead of plain text", nil)
		return "", false
	}
	return choice.Content, true
}

// buildSummaryPrompt substitutes the candidate's metadata into the fixed
// summarizer prompt. The replacer is single-pass, so metadata containing
// placeholder or instruction-like text can never extend the instructions.
func buildSummaryPrompt(cand CandidateMeta) (string, error) {
	schema, err := json.Marshal(cand.Parameters)
	if err != nil {
		return "", fmt.Errorf("toolsearch: cannot render the parameter schema of tool %q as compact JSON: %w", cand.Name, err)
	}
	// Name and description are untrusted tool metadata. Encoding them as
	// JSON string literals rewrites every tag-delimiter character (<, >, &)
	// into a backslash-u escape, so a hostile value cannot close its prompt
	// field or forge prompt structure. json.Marshal of a string cannot
	// fail; the errors are impossible and deliberately discarded.
	name, nameErr := json.Marshal(cand.Name)
	description, descErr := json.Marshal(cand.Description)
	_ = nameErr
	_ = descErr
	return strings.NewReplacer(
		"SUMMARY_REQUESTED_CODE_POINTS", strconv.Itoa(summaryRequestedCodePoints),
		"TOOL_NAME", string(name),
		"TOOL_DESCRIPTION", string(description),
		"TOOL_SCHEMA", string(schema),
	).Replace(summaryGenerationPrompt), nil
}

func summaryRequestMessage(text string) llms.MessageContent {
	return llms.MessageContent{
		Role:  llms.ChatMessageTypeHuman,
		Parts: []llms.ContentPart{llms.TextContent{Text: text}},
	}
}

// ResolveSummaryBackend returns the LLM used for summary generation: the
// "default" backend, matching the main and cron paths. Unavailability is
// not an error: it warns once and reports false so the caller can skip all
// generation while startup continues.
func ResolveSummaryBackend() (llms.Model, bool) {
	backend, err := core.GetBackendRegistry().GetBackend("default")
	if err != nil {
		logging.GetLogger().
			WithString("component", "toolsearch").
			WithString("backend", "default").
			WithError(err).
			Warn("summary generation backend unavailable; skipping LLM summary generation")
		return nil, false
	}
	llm := backend.GetLLM()
	if llm == nil {
		logging.GetLogger().
			WithString("component", "toolsearch").
			WithString("backend", "default").
			Warn("summary generation backend has no LLM; skipping LLM summary generation")
		return nil, false
	}
	return llm, true
}

func warnGenerationFailure(tool, reason string, err error) {
	logger := logging.GetLogger().
		WithString("component", "toolsearch").
		WithString("tool", tool).
		WithString("reason", reason)
	if err != nil {
		logger = logger.WithError(err)
	}
	logger.Warn("summary generation failed")
}

// summaryStepLogger tags one per-step Debug line with the toolsearch
// component and the candidate's tool name. Step content stays bounded to
// names, outcomes, durations, and byte sizes - never prompts, generated
// summaries, or schema bodies.
func summaryStepLogger(tool string) *logging.Logger {
	return logging.GetLogger().WithString("component", "toolsearch").WithString("tool", tool)
}

// generateAndCache runs the per-candidate generate-validate-persist sequence
// shared by the synchronous startup pass and the background continuation:
// one attempt chain (attempt plus at most one overlong retry, validated
// inside Generate) followed by the per-record cache write keyed by the
// caller's precomputed hash. The hash is never recomputed here: the metadata
// snapshot is frozen and the sync pass's value is the only trusted one. The
// third return value reports whether the record was actually written: a nil
// store or a failed Put leaves it false while the generated text is still
// returned.
func generateAndCache(ctx context.Context, store SummaryStore, gen *SummaryGenerator, cand CandidateMeta, hash string) (string, bool, bool) {
	summaryStepLogger(cand.Name).Debug("summary generation started")
	text, ok := gen.Generate(ctx, cand)
	if !ok {
		summaryStepLogger(cand.Name).Debug("summary generation attempt failed")
		return "", false, false
	}
	persisted := false
	if store != nil {
		if err := store.Put(cand.Name, SummaryRecord{Summary: text, SourceHash: hash}); err != nil {
			logging.GetLogger().
				WithString("component", "toolsearch").
				WithString("tool", cand.Name).
				WithError(err).
				Warn("summary cache write failed; the record is not persisted")
		} else {
			persisted = true
		}
	}
	return text, true, persisted
}

// ContinueSkippedSummaries finishes generation for candidates the startup
// deadline skipped, writing per-record cache entries that take effect on the
// next restart. It runs under the same bounds as the synchronous pass
// (parallelism, the per-call timeout carried by gen, and the caller's fresh
// deadline) and never touches resolved summaries, the catalog, the corpus,
// FINAL membership, or the registry: the live feature views are frozen for
// the process lifetime. A per-candidate failure logs and moves on; nothing
// is retried in-process. Tests call it synchronously; only the production
// wrapper in runToolSearchStartup spawns it as a goroutine.
func ContinueSkippedSummaries(ctx context.Context, store SummaryStore, gen *SummaryGenerator, skipped []SkippedCandidate) {
	if gen == nil || len(skipped) == 0 {
		return
	}
	start := time.Now()
	var persisted atomic.Int64
	sem := make(chan struct{}, generationConcurrency)
	var wg sync.WaitGroup
	for _, e := range skipped {
		// Once the background deadline passes, remaining candidates stay
		// ungenerated; the next startup retries them, exactly as today.
		if ctx.Err() != nil {
			break
		}
		wg.Add(1)
		go func(e SkippedCandidate) {
			defer wg.Done()
			select {
			case sem <- struct{}{}:
				defer func() { <-sem }()
			case <-ctx.Done():
				return
			}
			if ctx.Err() != nil {
				return
			}
			summaryStepLogger(e.Cand.Name).Debug("summary background continued")
			// Only records actually written count: generation success with a
			// nil store or a failed Put persisted nothing.
			_, _, wrote := generateAndCache(ctx, store, gen, e.Cand, e.Hash)
			if wrote {
				persisted.Add(1)
			}
		}(e)
	}
	wg.Wait()
	logging.GetLogger().
		WithString("component", "toolsearch").
		WithInt("candidates", len(skipped)).
		WithInt("persisted", int(persisted.Load())).
		WithInt64("duration_ms", time.Since(start).Milliseconds()).
		Debug("summary background done")
}
