package toolsearch

import (
	"context"
	"fmt"
	"math"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// memSummaryStore is an in-memory SummaryStore fake with injectable read
// and write failures.
type memSummaryStore struct {
	mu      sync.Mutex
	records map[string]SummaryRecord
	getErr  map[string]error
	putErr  error
	puts    int
}

func newMemStore() *memSummaryStore {
	return &memSummaryStore{
		records: make(map[string]SummaryRecord),
		getErr:  make(map[string]error),
	}
}

func (s *memSummaryStore) Get(name string) (SummaryRecord, bool, error) {
	s.mu.Lock()
	defer s.mu.Unlock()
	if err, ok := s.getErr[name]; ok {
		return SummaryRecord{}, false, err
	}
	rec, ok := s.records[name]
	return rec, ok, nil
}

func (s *memSummaryStore) Put(name string, rec SummaryRecord) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	s.puts++
	if s.putErr != nil {
		return s.putErr
	}
	s.records[name] = rec
	return nil
}

func (s *memSummaryStore) putCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.puts
}

func (s *memSummaryStore) get(name string) (SummaryRecord, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	rec, ok := s.records[name]
	return rec, ok
}

// nameScriptedModel scripts one response per candidate name, matched through
// the <tool_name> tag inside the request prompt, so expectations stay
// deterministic while generation runs in parallel. A non-nil release channel
// parks every call until the test sends a token (or ctx is done), which
// makes admission and completion counts exact; err simulates a transport
// failure.
type nameScriptedModel struct {
	mu      sync.Mutex
	script  map[string]genResponse
	calls   int
	called  map[string]int
	done    int
	release chan struct{}
}

func newNameScriptedModel(script map[string]genResponse) *nameScriptedModel {
	return &nameScriptedModel{script: script, called: make(map[string]int)}
}

func (m *nameScriptedModel) GenerateContent(
	ctx context.Context,
	msgs []llms.MessageContent,
	opts ...llms.CallOption,
) (*llms.ContentResponse, error) {
	prompt := messageText(msgs)
	m.mu.Lock()
	var name string
	for cand := range m.script {
		// The prompt carries candidate names as JSON string literals, so
		// the probe must match the encoded form.
		encoded := string(mustJSONMarshal(cand))
		if strings.Contains(prompt, fmt.Sprintf("<tool_name>%s</tool_name>", encoded)) {
			name = cand
			break
		}
	}
	m.calls++
	m.called[name]++
	scripted := m.script[name]
	m.mu.Unlock()
	if name == "" {
		return nil, fmt.Errorf("name-scripted model: no script matches the request prompt")
	}
	if m.release != nil {
		select {
		case <-m.release:
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	}
	m.mu.Lock()
	m.done++
	m.mu.Unlock()
	if scripted.err != nil {
		return nil, scripted.err
	}
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{Content: scripted.text}},
	}, nil
}

func (m *nameScriptedModel) completed() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.done
}

func (m *nameScriptedModel) callCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls
}

// Call satisfies the deprecated half of llms.Model; resolution never uses it.
func (m *nameScriptedModel) Call(ctx context.Context, prompt string, opts ...llms.CallOption) (string, error) {
	resp, err := m.GenerateContent(ctx, []llms.MessageContent{summaryRequestMessage(prompt)}, opts...)
	if err != nil {
		return "", err
	}
	return resp.Choices[0].Content, nil
}

// gatedModel blocks every call on a shared release channel while counting
// in-flight calls, exposing the observed maximum for the concurrency cap.
type gatedModel struct {
	mu       sync.Mutex
	inFlight int
	maxSeen  int
	calls    int
	release  chan struct{}
}

func (m *gatedModel) GenerateContent(
	ctx context.Context,
	msgs []llms.MessageContent,
	opts ...llms.CallOption,
) (*llms.ContentResponse, error) {
	m.mu.Lock()
	m.calls++
	m.inFlight++
	if m.inFlight > m.maxSeen {
		m.maxSeen = m.inFlight
	}
	m.mu.Unlock()
	select {
	case <-m.release:
	case <-ctx.Done():
		m.mu.Lock()
		m.inFlight--
		m.mu.Unlock()
		return nil, ctx.Err()
	}
	m.mu.Lock()
	m.inFlight--
	m.mu.Unlock()
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{Content: "gated summary"}},
	}, nil
}

// Call satisfies the deprecated half of llms.Model; resolution never uses it.
func (m *gatedModel) Call(ctx context.Context, prompt string, opts ...llms.CallOption) (string, error) {
	resp, err := m.GenerateContent(ctx, []llms.MessageContent{summaryRequestMessage(prompt)}, opts...)
	if err != nil {
		return "", err
	}
	return resp.Choices[0].Content, nil
}

func (m *gatedModel) callCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls
}

func (m *gatedModel) maxInFlight() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.maxSeen
}

// resolveCandidate builds one candidate with a fixed minimal schema.
func resolveCandidate(name, description string) CandidateMeta {
	return CandidateMeta{
		Name:        name,
		Description: description,
		Parameters:  map[string]any{"type": "object"},
	}
}

// seedValidRecord stores a record whose fingerprint matches the candidate.
func seedValidRecord(t *testing.T, store *memSummaryStore, cand CandidateMeta, summary string) {
	t.Helper()
	hash, err := SourceFingerprint(cand.Name, cand.Description, cand.Parameters)
	require.NoError(t, err)
	require.NoError(t, store.Put(cand.Name, SummaryRecord{
		Summary:    summary,
		SourceHash: hash,
	}))
}

// successScript builds per-name responses echoing the candidate name.
func successScript(names ...string) map[string]genResponse {
	script := make(map[string]genResponse, len(names))
	for _, name := range names {
		script[name] = genResponse{text: fmt.Sprintf("summary for %s", name)}
	}
	return script
}

func TestResolveSummariesColdStartGeneratesAll(t *testing.T) {
	store := newMemStore()
	cands := []CandidateMeta{
		resolveCandidate("mcp__a__one", "Does the first thing."),
		resolveCandidate("mcp__b__two", "Does the second thing."),
		resolveCandidate("mcp__c__three", "Does the third thing."),
	}
	model := newNameScriptedModel(successScript("mcp__a__one", "mcp__b__two", "mcp__c__three"))

	got, stats, _ := ResolveSummaries(t.Context(), store, NewSummaryGenerator(model), cands)

	assert.Equal(t, ResolveStats{Generated: 3}, stats)
	assert.Equal(t, 3, model.calls)
	for _, cand := range cands {
		want := fmt.Sprintf("summary for %s", cand.Name)
		assert.Equal(t, want, got[cand.Name])
		rec, found := store.get(cand.Name)
		assert.True(t, found, fmt.Sprintf("expected a stored record for %s", cand.Name))
		assert.Equal(t, want, rec.Summary)
		wantHash, err := SourceFingerprint(cand.Name, cand.Description, cand.Parameters)
		require.NoError(t, err)
		assert.Equal(t, wantHash, rec.SourceHash)
	}
}

func TestResolveSummariesWarmStartZeroModelCalls(t *testing.T) {
	store := newMemStore()
	cands := []CandidateMeta{
		resolveCandidate("mcp__a__one", "Does the first thing."),
		resolveCandidate("mcp__b__two", "Does the second thing."),
	}
	seedValidRecord(t, store, cands[0], "cached line one")
	// Noncanonical whitespace: the record is stored raw but must be served
	// normalized, and the stored bytes are never rewritten.
	seedValidRecord(t, store, cands[1], "  cached   line  ")
	// An empty script makes any model call fail loudly; the call count pins
	// that a warm cache never reaches the model at all.
	model := newNameScriptedModel(nil)

	got, stats, _ := ResolveSummaries(t.Context(), store, NewSummaryGenerator(model), cands)

	assert.Equal(t, 0, model.calls)
	assert.Equal(t, ResolveStats{CacheHit: 2}, stats)
	assert.Equal(t, "cached line one", got["mcp__a__one"])
	assert.Equal(t, "cached line", got["mcp__b__two"])
	rec, found := store.get("mcp__b__two")
	assert.True(t, found)
	assert.Equal(t, "  cached   line  ", rec.Summary, "the stored record is never rewritten")
}

func TestResolveSummariesServesBoundHitNormalized(t *testing.T) {
	store := newMemStore()
	cand := resolveCandidate("mcp__a__one", "Does the first thing.")
	// One space plus summaryMaxCodePoints-1 other code points land the
	// normalized value exactly on the acceptance bound; doubling that space
	// pushes the raw record one code point over it, so only a hit that
	// validates and serves the normalized value can satisfy this test.
	gap := summaryMaxCodePoints - 1
	normalized := fmt.Sprintf("%s %s", strings.Repeat("x", gap/2), strings.Repeat("x", gap-gap/2))
	raw := strings.Replace(normalized, " ", "  ", 1)
	seedValidRecord(t, store, cand, raw)
	model := newNameScriptedModel(nil)

	got, stats, _ := ResolveSummaries(t.Context(), store, NewSummaryGenerator(model), []CandidateMeta{cand})

	assert.Equal(t, ResolveStats{CacheHit: 1}, stats)
	assert.Equal(t, 0, model.calls)
	assert.Equal(t, normalized, got[cand.Name])
	rec, found := store.get(cand.Name)
	assert.True(t, found)
	assert.Equal(t, raw, rec.Summary, "the stored record is served normalized but never rewritten")
}

func TestResolveSummariesMixedHitMiss(t *testing.T) {
	store := newMemStore()
	cands := []CandidateMeta{
		resolveCandidate("mcp__a__one", "Does the first thing."),
		resolveCandidate("mcp__b__two", "Does the second thing."),
		resolveCandidate("mcp__c__three", "Does the third thing."),
		resolveCandidate("mcp__d__four", "Does the fourth thing."),
	}
	seedValidRecord(t, store, cands[0], "cached line one")
	seedValidRecord(t, store, cands[2], "cached line three")
	model := newNameScriptedModel(successScript("mcp__b__two", "mcp__d__four"))

	got, stats, _ := ResolveSummaries(t.Context(), store, NewSummaryGenerator(model), cands)

	assert.Equal(t, ResolveStats{CacheHit: 2, Generated: 2}, stats)
	assert.Equal(t, 2, model.calls)
	assert.Equal(t, 1, model.called["mcp__b__two"])
	assert.Equal(t, 1, model.called["mcp__d__four"])
	assert.Equal(t, 0, model.called["mcp__a__one"])
	assert.Equal(t, 0, model.called["mcp__c__three"])
	assert.Equal(t, "cached line one", got["mcp__a__one"])
	assert.Equal(t, "cached line three", got["mcp__c__three"])
	assert.Equal(t, "summary for mcp__b__two", got["mcp__b__two"])
	assert.Equal(t, "summary for mcp__d__four", got["mcp__d__four"])
}

func TestResolveSummariesFingerprintMismatchRegeneratesAndOverwrites(t *testing.T) {
	store := newMemStore()
	cand := resolveCandidate("mcp__a__one", "Current description of the tool.")
	staleHash, err := SourceFingerprint(cand.Name, "Old description of the tool.", cand.Parameters)
	require.NoError(t, err)
	require.NoError(t, store.Put(cand.Name, SummaryRecord{
		Summary:    "stale summary",
		SourceHash: staleHash,
	}))
	model := newNameScriptedModel(successScript(cand.Name))

	got, stats, _ := ResolveSummaries(t.Context(), store, NewSummaryGenerator(model), []CandidateMeta{cand})

	assert.Equal(t, ResolveStats{Generated: 1}, stats)
	assert.Equal(t, 1, model.calls)
	want := fmt.Sprintf("summary for %s", cand.Name)
	assert.Equal(t, want, got[cand.Name])
	rec, found := store.get(cand.Name)
	assert.True(t, found)
	assert.Equal(t, want, rec.Summary)
	currentHash, err := SourceFingerprint(cand.Name, cand.Description, cand.Parameters)
	require.NoError(t, err)
	assert.Equal(t, currentHash, rec.SourceHash)
}

func TestResolveSummariesCacheContentValidation(t *testing.T) {
	t.Run("empty after normalization is missing and regenerated", func(t *testing.T) {
		store := newMemStore()
		cand := resolveCandidate("mcp__a__one", "Does the first thing.")
		hash, err := SourceFingerprint(cand.Name, cand.Description, cand.Parameters)
		require.NoError(t, err)
		require.NoError(t, store.Put(cand.Name, SummaryRecord{
			Summary:    " \t\n ",
			SourceHash: hash,
		}))
		model := newNameScriptedModel(successScript(cand.Name))

		got, stats, _ := ResolveSummaries(t.Context(), store, NewSummaryGenerator(model), []CandidateMeta{cand})

		assert.Equal(t, ResolveStats{Generated: 1}, stats)
		want := fmt.Sprintf("summary for %s", cand.Name)
		assert.Equal(t, want, got[cand.Name])
		rec, found := store.get(cand.Name)
		assert.True(t, found)
		assert.Equal(t, want, rec.Summary)
	})

	t.Run("641 code points is missing and never truncated", func(t *testing.T) {
		store := newMemStore()
		cand := resolveCandidate("mcp__a__one", "Does the first thing.")
		overlong := strings.Repeat("x", summaryMaxCodePoints+1)
		hash, err := SourceFingerprint(cand.Name, cand.Description, cand.Parameters)
		require.NoError(t, err)
		require.NoError(t, store.Put(cand.Name, SummaryRecord{
			Summary:    overlong,
			SourceHash: hash,
		}))
		model := newNameScriptedModel(successScript(cand.Name))

		got, stats, _ := ResolveSummaries(t.Context(), store, NewSummaryGenerator(model), []CandidateMeta{cand})

		assert.Equal(t, ResolveStats{Generated: 1}, stats)
		want := fmt.Sprintf("summary for %s", cand.Name)
		assert.Equal(t, want, got[cand.Name])
		rec, found := store.get(cand.Name)
		assert.True(t, found)
		assert.Equal(t, want, rec.Summary)
	})

	t.Run("640 code points is served verbatim as a hit", func(t *testing.T) {
		store := newMemStore()
		cand := resolveCandidate("mcp__a__one", "Does the first thing.")
		bound := strings.Repeat("x", summaryMaxCodePoints)
		seedValidRecord(t, store, cand, bound)
		model := newNameScriptedModel(nil)

		got, stats, _ := ResolveSummaries(t.Context(), store, NewSummaryGenerator(model), []CandidateMeta{cand})

		assert.Equal(t, ResolveStats{CacheHit: 1}, stats)
		assert.Equal(t, 0, model.calls)
		assert.Equal(t, bound, got[cand.Name])
	})
}

func TestResolveSummariesFallbackNeverWrittenToCache(t *testing.T) {
	store := newMemStore()
	cand := resolveCandidate("mcp__a__one", "Falls back to this line. More text follows.")
	model := newNameScriptedModel(map[string]genResponse{
		cand.Name: {err: fmt.Errorf("backend is down")},
	})

	got, stats, _ := ResolveSummaries(t.Context(), store, NewSummaryGenerator(model), []CandidateMeta{cand})

	assert.Equal(t, ResolveStats{Fallback: 1}, stats)
	assert.Equal(t, DeterministicSummary(cand.Description), got[cand.Name])
	rec, found := store.get(cand.Name)
	assert.False(t, found, fmt.Sprintf("fallback text must not be cached, got record %+v", rec))
}

// fatalOnCallModel fails the test if summary resolution ever reaches the
// model: a non-serializable candidate must die at prompt build, before any
// request. Errorf (not Fatal) because GenerateContent may run on a
// resolution goroutine.
type fatalOnCallModel struct{ t *testing.T }

func (m fatalOnCallModel) GenerateContent(
	ctx context.Context,
	msgs []llms.MessageContent,
	opts ...llms.CallOption,
) (*llms.ContentResponse, error) {
	m.t.Errorf("summary generation must not reach the model for non-serializable parameters, got prompt: %s", messageText(msgs))
	return nil, fmt.Errorf("model must not be called")
}

// Call satisfies the deprecated half of llms.Model; resolution never uses it.
func (m fatalOnCallModel) Call(ctx context.Context, prompt string, opts ...llms.CallOption) (string, error) {
	m.t.Errorf("summary generation must not reach the model for non-serializable parameters, got prompt: %s", prompt)
	return "", fmt.Errorf("model must not be called")
}

func TestResolveSummariesNonSerializableParametersSurviveBoot(t *testing.T) {
	store := newMemStore()
	cand := CandidateMeta{
		Name:        "mcp_bad_nan",
		Description: "Hand-built builtin with a non-serializable schema. Tail text.",
		Parameters: map[string]any{
			"type": "object",
			"properties": map[string]any{
				"bad": math.NaN(),
			},
		},
	}
	model := fatalOnCallModel{t: t}

	resolved, stats, _ := ResolveSummaries(t.Context(), store, NewSummaryGenerator(model), []CandidateMeta{cand})

	assert.Equal(t, DeterministicSummary(cand.Description), resolved[cand.Name])
	assert.Equal(t, ResolveStats{Fallback: 1}, stats)
	assert.Equal(t, 0, store.putCount(), "the fallback text must never be written to the cache")

	// Finalize consequence: the fitsBudgets serialization fallback fires on
	// the same parameters, so a solo candidate finalizes to an empty set and
	// stays natively eager instead of crashing startup.
	view := newFakeRegistryView(ftool(cand.Name, cand.Description, cand.Parameters))
	set := Finalize(enabledCfg(), DeriveCandidates(view, enabledCfg()), resolved, nil)
	assert.Nil(t, set, "a candidate whose disclosure cannot be serialized must stay eager")
}

func TestResolveSummariesCacheWriteFailureStillUsesValue(t *testing.T) {
	store := newMemStore()
	store.putErr = fmt.Errorf("disk full")
	cand := resolveCandidate("mcp__a__one", "Does the first thing.")
	model := newNameScriptedModel(successScript(cand.Name))

	got, stats, _ := ResolveSummaries(t.Context(), store, NewSummaryGenerator(model), []CandidateMeta{cand})

	assert.Equal(t, ResolveStats{Generated: 1}, stats)
	want := fmt.Sprintf("summary for %s", cand.Name)
	assert.Equal(t, want, got[cand.Name])
	_, found := store.get(cand.Name)
	assert.False(t, found)
}

func TestResolveSummariesConcurrencyCappedAtFour(t *testing.T) {
	store := newMemStore()
	var cands []CandidateMeta
	for i := range 8 {
		cands = append(cands, resolveCandidate(
			fmt.Sprintf("mcp__x__tool%d", i),
			fmt.Sprintf("Does thing number %d.", i),
		))
	}
	model := &gatedModel{release: make(chan struct{})}
	ctx := t.Context()

	var got ResolvedSummaries
	var stats ResolveStats
	done := make(chan struct{})
	go func() {
		got, stats, _ = ResolveSummaries(ctx, store, NewSummaryGenerator(model), cands)
		close(done)
	}()

	require.Eventually(t, func() bool {
		return model.callCount() == generationConcurrency
	}, 2*time.Second, 2*time.Millisecond)
	// With all four slots busy no fifth request may start.
	require.Never(t, func() bool {
		return model.callCount() > generationConcurrency
	}, 150*time.Millisecond, 10*time.Millisecond)

	close(model.release)
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("resolution did not finish after release")
	}

	assert.Equal(t, 8, model.callCount())
	assert.Equal(t, generationConcurrency, model.maxInFlight())
	assert.Equal(t, ResolveStats{Generated: 8}, stats)
	assert.Len(t, got, 8)
}

func TestResolveSummariesDeadlineLeavesUnstartedSkipped(t *testing.T) {
	t.Run("already expired", func(t *testing.T) {
		store := newMemStore()
		cands := []CandidateMeta{
			resolveCandidate("mcp__a__one", "First fallback line. More."),
			resolveCandidate("mcp__b__two", "Second fallback line."),
			resolveCandidate("mcp__c__three", "Third fallback line."),
		}
		model := newNameScriptedModel(successScript("mcp__a__one", "mcp__b__two", "mcp__c__three"))
		ctx, cancel := context.WithTimeout(t.Context(), 0)
		defer cancel()

		got, stats, _ := ResolveSummaries(ctx, store, NewSummaryGenerator(model), cands)

		assert.Equal(t, 0, model.calls)
		assert.Equal(t, ResolveStats{Skipped: 3}, stats)
		for _, cand := range cands {
			assert.Equal(t, DeterministicSummary(cand.Description), got[cand.Name])
		}
	})

	t.Run("expires mid-run", func(t *testing.T) {
		store := newMemStore()
		var cands []CandidateMeta
		for i := range 8 {
			cands = append(cands, resolveCandidate(
				fmt.Sprintf("mcp__x__tool%d", i),
				fmt.Sprintf("Falls back %d. More text.", i),
			))
		}
		script := make(map[string]genResponse, len(cands))
		for _, cand := range cands {
			script[cand.Name] = genResponse{text: "would be generated"}
		}
		model := newNameScriptedModel(script)
		model.release = make(chan struct{})
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()

		var got ResolvedSummaries
		var stats ResolveStats
		done := make(chan struct{})
		go func() {
			got, stats, _ = ResolveSummaries(ctx, store, NewSummaryGenerator(model), cands)
			close(done)
		}()

		// All four request slots fill and park on release; then the deadline
		// passes: the four in-flight calls die unfinished, the four queued
		// candidates are never started.
		require.Eventually(t, func() bool {
			return model.callCount() == generationConcurrency
		}, 2*time.Second, 2*time.Millisecond)
		cancel()
		select {
		case <-done:
		case <-time.After(5 * time.Second):
			t.Fatal("resolution did not finish after the deadline passed")
		}

		assert.Equal(t, generationConcurrency, model.callCount())
		// The four in-flight calls die inside generation (Fallback); the four
		// queued ones never start (Skipped) - the two classes stay disjoint.
		assert.Equal(t, ResolveStats{Fallback: 4, Skipped: 4}, stats)
		for _, cand := range cands {
			assert.Equal(t, DeterministicSummary(cand.Description), got[cand.Name])
		}
	})
}

// TestResolveSummariesDeadlineSkipsAreDisjointFromFallback pins the
// partition semantics of the four counts: with an already-expired deadline
// every queued candidate lands in Skipped alone - a deadline skip never
// counts as a generation failure - and the four counts sum to the candidate
// count without any model call.
func TestResolveSummariesDeadlineSkipsAreDisjointFromFallback(t *testing.T) {
	store := newMemStore()
	cands := []CandidateMeta{
		resolveCandidate("mcp__a__one", "First fallback line. More."),
		resolveCandidate("mcp__b__two", "Second fallback line."),
		resolveCandidate("mcp__c__three", "Third fallback line."),
	}
	model := newNameScriptedModel(successScript("mcp__a__one", "mcp__b__two", "mcp__c__three"))
	ctx, cancel := context.WithTimeout(t.Context(), 0)
	defer cancel()

	got, stats, _ := ResolveSummaries(ctx, store, NewSummaryGenerator(model), cands)

	assert.Equal(t, 0, model.callCount(), "a deadline skip must never reach the model")
	assert.Equal(t, 0, stats.Fallback, "a deadline skip is not a generation failure")
	assert.Equal(t, 3, stats.Skipped)
	assert.Equal(t, len(cands), stats.CacheHit+stats.Generated+stats.Fallback+stats.Skipped,
		"the four counts must partition the candidate set exactly")
	for _, cand := range cands {
		assert.Equal(t, DeterministicSummary(cand.Description), got[cand.Name])
	}
}

func TestResolveSummariesBackendUnavailableAllFallback(t *testing.T) {
	store := newMemStore()
	cands := []CandidateMeta{
		resolveCandidate("mcp__a__one", "First line only. More."),
		resolveCandidate("mcp__b__two", "No boundary at all"),
	}

	got, stats, _ := ResolveSummaries(t.Context(), store, nil, cands)

	assert.Equal(t, ResolveStats{Fallback: 2}, stats)
	assert.Equal(t, "First line only.", got["mcp__a__one"])
	assert.Equal(t, "No boundary at all", got["mcp__b__two"])
	for _, cand := range cands {
		_, found := store.get(cand.Name)
		assert.False(t, found, fmt.Sprintf("expected no cache record for %s", cand.Name))
	}
}

func TestResolveSummariesCounts(t *testing.T) {
	store := newMemStore()
	var cands []CandidateMeta
	hitSet := make(map[string]bool)
	script := make(map[string]genResponse)
	for i := range 2 {
		name := fmt.Sprintf("mcp__h__hit%d", i)
		cand := resolveCandidate(name, fmt.Sprintf("Hit candidate %s.", name))
		cands = append(cands, cand)
		hitSet[name] = true
		seedValidRecord(t, store, cand, fmt.Sprintf("cached %s", name))
	}
	for i := range 24 {
		name := fmt.Sprintf("mcp__g__gen%d", i)
		cands = append(cands, resolveCandidate(name, fmt.Sprintf("Generation candidate %s. Tail.", name)))
		script[name] = genResponse{text: fmt.Sprintf("gen %s", name)}
	}
	model := newNameScriptedModel(script)
	model.release = make(chan struct{}, 32)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	var got ResolvedSummaries
	var stats ResolveStats
	done := make(chan struct{})
	go func() {
		got, stats, _ = ResolveSummaries(ctx, store, NewSummaryGenerator(model), cands)
		close(done)
	}()

	// The four slots fill and park. Sixteen release tokens let exactly
	// sixteen calls finish (each completion admits one more, so twenty
	// candidates enter); the deadline then passes with four calls in flight
	// and four candidates still queued.
	require.Eventually(t, func() bool {
		return model.callCount() == generationConcurrency
	}, 2*time.Second, 2*time.Millisecond)
	for range 16 {
		model.release <- struct{}{}
	}
	require.Eventually(t, func() bool {
		return model.completed() == 16
	}, 2*time.Second, 2*time.Millisecond)
	cancel()
	select {
	case <-done:
	case <-time.After(5 * time.Second):
		t.Fatal("resolution did not finish after the deadline passed")
	}

	assert.Equal(t, ResolveStats{CacheHit: 2, Generated: 16, Fallback: 4, Skipped: 4}, stats)
	assert.Equal(t, len(cands), stats.CacheHit+stats.Generated+stats.Fallback+stats.Skipped)
	assert.Equal(t, 16+generationConcurrency, model.callCount())

	generated, fallback := 0, 0
	for _, cand := range cands {
		val := got[cand.Name]
		switch {
		case hitSet[cand.Name]:
			assert.Equal(t, fmt.Sprintf("cached %s", cand.Name), val)
		case val == fmt.Sprintf("gen %s", cand.Name):
			generated++
		case val == DeterministicSummary(cand.Description):
			fallback++
		default:
			t.Fatalf("unexpected summary for %s: %q", cand.Name, val)
		}
	}
	assert.Equal(t, 16, generated)
	assert.Equal(t, 8, fallback)
}

func TestResolveSummariesDuplicateNamesResolvedOnce(t *testing.T) {
	store := newMemStore()
	first := resolveCandidate("mcp__a__dup", "First description of the tool.")
	dup := resolveCandidate("mcp__a__dup", "Second conflicting description.")
	other := resolveCandidate("mcp__b__other", "Unrelated candidate.")
	// The first occurrence already hits the cache, so the conflicting
	// duplicate must not trigger regeneration for the same name.
	seedValidRecord(t, store, first, "cached first")
	model := newNameScriptedModel(successScript(other.Name))

	got, stats, _ := ResolveSummaries(t.Context(), store, NewSummaryGenerator(model), []CandidateMeta{first, dup, other})

	assert.Equal(t, ResolveStats{CacheHit: 1, Generated: 1}, stats)
	assert.Equal(t, 1, model.calls)
	assert.Len(t, got, 2)
	assert.Equal(t, "cached first", got["mcp__a__dup"])
	assert.Equal(t, fmt.Sprintf("summary for %s", other.Name), got[other.Name])
}

func TestResolveSummariesEmptyCandidates(t *testing.T) {
	store := newMemStore()
	model := newNameScriptedModel(nil)

	got, stats, _ := ResolveSummaries(t.Context(), store, NewSummaryGenerator(model), nil)

	assert.Len(t, got, 0)
	assert.Equal(t, ResolveStats{}, stats)
	assert.Equal(t, 0, model.calls)

	got, stats, _ = ResolveSummaries(t.Context(), store, NewSummaryGenerator(model), []CandidateMeta{})
	assert.Len(t, got, 0)
	assert.Equal(t, ResolveStats{}, stats)
}

func TestResolveSummariesStoreGetErrorTreatedAsMiss(t *testing.T) {
	store := newMemStore()
	cand := resolveCandidate("mcp__a__one", "Does the first thing.")
	seedValidRecord(t, store, cand, "valid but unreadable")
	store.getErr[cand.Name] = fmt.Errorf("bucket unavailable")
	model := newNameScriptedModel(successScript(cand.Name))

	got, stats, _ := ResolveSummaries(t.Context(), store, NewSummaryGenerator(model), []CandidateMeta{cand})

	assert.Equal(t, ResolveStats{Generated: 1}, stats)
	assert.Equal(t, 1, model.calls)
	assert.Equal(t, fmt.Sprintf("summary for %s", cand.Name), got[cand.Name])
}

func TestDeterministicSummaryFirstSentence(t *testing.T) {
	cases := []struct {
		name string
		in   string
		want string
	}{
		{"period then space", "Fetches the data. Also does more.", "Fetches the data."},
		{"exclamation then space", "Stops right now! Then continues", "Stops right now!"},
		{"question then space", "Is it ready? Yes it is.", "Is it ready?"},
		{"ideographic full stop then space", "获取远程文件。 其余内容", "获取远程文件。"},
		{"fullwidth exclamation then space", "立刻停止！ 然后继续", "立刻停止！"},
		{"fullwidth question then space", "准备好了吗？ 是的", "准备好了吗？"},
		{"ideographic stop at end", "获取远程文件。", "获取远程文件。"},
		// A terminator glued to the next word is not a boundary, even when
		// the next word is CJK text: whitespace or end is required.
		{"glued ideographic stop retained", "获取文件。其余内容没有空格", "获取文件。其余内容没有空格"},
		{"terminator at end", "Just one sentence.", "Just one sentence."},
		{"terminator at end no space variant", "Single! ", "Single!"},
		// A period glued to a following word is not a boundary: the
		// boundary requires whitespace or end after the terminator.
		{"glued abbreviation retained", "Dr.Smith greets users here.", "Dr.Smith greets users here."},
		{"version number retained", "Supports v2.5 exports. Also imports.", "Supports v2.5 exports."},
		{"consecutive terminators end at last", "Wow!! Amazing.", "Wow!!"},
		{"whitespace collapsed before extraction", "  Extra   spacing\tin\nhere.  Tail.  ", "Extra spacing in here."},
		// Any terminator followed by whitespace is a boundary, so an
		// abbreviation like "Dr." ends the first sentence.
		{"spaced abbreviation is a boundary", "Greets Dr. Smith daily. Extra.", "Greets Dr."},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, DeterministicSummary(tc.in))
		})
	}
}

func TestDeterministicSummaryNoBoundaryUsesWhole(t *testing.T) {
	assert.Equal(t, "no terminator anywhere in this text", DeterministicSummary("no terminator anywhere in this text"))
	assert.Equal(t, "v1.2.3 style periods stay", DeterministicSummary("v1.2.3 style periods stay"))
	assert.Equal(t, "", DeterministicSummary("   \t\n  "))
}

func TestDeterministicSummaryCap120CodePoints(t *testing.T) {
	t.Run("ascii capped", func(t *testing.T) {
		in := fmt.Sprintf("%s. Tail.", strings.Repeat("a", 300))
		got := DeterministicSummary(in)
		assert.Equal(t, deterministicSummaryCap, len([]rune(got)))
		assert.Equal(t, strings.Repeat("a", deterministicSummaryCap), got)
	})

	t.Run("multibyte capped by code points not bytes", func(t *testing.T) {
		in := strings.Repeat("写", 200)
		got := DeterministicSummary(in)
		assert.Equal(t, deterministicSummaryCap, len([]rune(got)))
		assert.Equal(t, strings.Repeat("写", deterministicSummaryCap), got)
		assert.NotEqual(t, deterministicSummaryCap, len(got))
	})

	t.Run("at and just over the cap", func(t *testing.T) {
		exact := strings.Repeat("b", deterministicSummaryCap)
		assert.Equal(t, exact, DeterministicSummary(exact))
		over := strings.Repeat("c", deterministicSummaryCap+1)
		assert.Equal(t, strings.Repeat("c", deterministicSummaryCap), DeterministicSummary(over))
	})
}
