package aletheia_test

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"regexp"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/aletheia"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/graph"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

type runIDKey struct{}

func withRunID(ctx context.Context, runID string) context.Context {
	return context.WithValue(ctx, runIDKey{}, runID)
}

func runIDFromContext(ctx context.Context) string {
	id, _ := ctx.Value(runIDKey{}).(string)
	return id
}

type routeEntry struct {
	reply       *scriptedResponse
	started     chan struct{}
	release     chan struct{}
	finished    chan struct{}
	arrive      func()
	startOnce   sync.Once
	releaseOnce sync.Once
	finishOnce  sync.Once
}

func newRouteEntry(reply *scriptedResponse) *routeEntry {
	return &routeEntry{reply: reply}
}

func (e *routeEntry) withStarted(started chan struct{}) *routeEntry {
	e.started = started
	return e
}

func (e *routeEntry) withRelease(release chan struct{}) *routeEntry {
	e.release = release
	return e
}

func (e *routeEntry) withFinished(finished chan struct{}) *routeEntry {
	e.finished = finished
	return e
}

func (e *routeEntry) withArrive(arrive func()) *routeEntry {
	e.arrive = arrive
	return e
}

func (e *routeEntry) signalStarted() {
	if e.started != nil {
		e.startOnce.Do(func() { close(e.started) })
	}
}

func (e *routeEntry) unblock() {
	if e.release != nil {
		e.releaseOnce.Do(func() { close(e.release) })
	}
}

func (e *routeEntry) signalFinished() {
	if e.finished != nil {
		e.finishOnce.Do(func() { close(e.finished) })
	}
}

// routeServer scripts responses per request body marker so concurrent runs can
// share one local backend without depending on global arrival order.
type routeServer struct {
	t        *testing.T
	mu       sync.Mutex
	markers  []string
	scripts  map[string][]*routeEntry
	next     map[string]int
	received map[string][]recordedRequest
	unexpect []recordedRequest
	http     *httptest.Server
}

func newRouteServer(t *testing.T) *routeServer {
	t.Helper()
	server := &routeServer{
		t:        t,
		scripts:  make(map[string][]*routeEntry),
		next:     make(map[string]int),
		received: make(map[string][]recordedRequest),
	}
	server.http = httptest.NewServer(http.HandlerFunc(server.serve))
	t.Cleanup(server.http.Close)
	return server
}

func (s *routeServer) route(marker string, entries ...*routeEntry) {
	s.mu.Lock()
	s.markers = append(s.markers, marker)
	s.scripts[marker] = append(s.scripts[marker], entries...)
	s.mu.Unlock()
	for _, entry := range entries {
		if entry.release != nil {
			s.t.Cleanup(entry.unblock)
		}
	}
}

func (s *routeServer) URL() string { return s.http.URL }

func (s *routeServer) serve(w http.ResponseWriter, r *http.Request) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		http.Error(w, "read failed", http.StatusInternalServerError)
		return
	}
	req := parseRecordedRequest(body)
	text := string(body)
	s.mu.Lock()
	marker := ""
	for _, candidate := range s.markers {
		if strings.Contains(text, candidate) {
			marker = candidate
			break
		}
	}
	if marker == "" {
		s.unexpect = append(s.unexpect, req)
		s.mu.Unlock()
		http.Error(w, "unexpected request", http.StatusInternalServerError)
		return
	}
	entries := s.scripts[marker]
	index := s.next[marker]
	s.next[marker] = index + 1
	s.received[marker] = append(s.received[marker], req)
	var entry *routeEntry
	if index < len(entries) {
		entry = entries[index]
	}
	s.mu.Unlock()
	if entry == nil {
		http.Error(w, "unexpected scripted request", http.StatusInternalServerError)
		return
	}
	entry.signalStarted()
	if entry.arrive != nil {
		entry.arrive()
	}
	if entry.release != nil {
		<-entry.release
	}
	defer entry.signalFinished()
	if entry.reply == nil || (entry.reply.status != 0 && entry.reply.status != http.StatusOK) {
		if entry.reply != nil && entry.reply.status != 0 {
			w.WriteHeader(entry.reply.status)
		} else {
			w.WriteHeader(http.StatusInternalServerError)
		}
		_, _ = io.WriteString(w, `{"error":{"message":"scripted provider failure"}}`)
		return
	}
	encoded, err := harnessChatBody(req.Model, entry.reply)
	if err != nil {
		http.Error(w, "encode failed", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/json")
	_, _ = io.WriteString(w, encoded)
}

func (s *routeServer) requests(marker string) []recordedRequest {
	s.mu.Lock()
	defer s.mu.Unlock()
	return slices.Clone(s.received[marker])
}

func (s *routeServer) count(marker string) int {
	return len(s.requests(marker))
}

func (s *routeServer) unexpectedCount() int {
	s.mu.Lock()
	defer s.mu.Unlock()
	return len(s.unexpect)
}

func registerURLBackend(
	t *testing.T,
	registry *core.BackendRegistry,
	name, serverURL, model string,
	mutate func(*config.ModelConfig),
) *core.Backend {
	t.Helper()
	return registerURLBackendWithTransport(t, registry, name, serverURL, model, mutate, nil)
}

func registerURLBackendWithTransport(
	t *testing.T,
	registry *core.BackendRegistry,
	name, serverURL, model string,
	mutate func(*config.ModelConfig),
	transport http.RoundTripper,
) *core.Backend {
	t.Helper()
	cfg := defaultModelConfig(name, serverURL, model)
	if mutate != nil {
		mutate(&cfg)
	}
	client, err := openai.New(
		openai.WithModel(cfg.Model),
		openai.WithBaseURL(cfg.URL),
		openai.WithToken(cfg.APIKey),
		openai.WithHTTPClient(&http.Client{Timeout: 10 * time.Second, Transport: transport}),
	)
	require.NoError(t, err)
	require.NoError(t, registry.RegisterBackend(name, cfg, true, cfg.Purpose, client))
	backend, err := registry.GetBackend(name)
	require.NoError(t, err)
	return backend
}

// detachedTransport keeps a working model call waiting for its local scripted
// response after the caller cancels, modeling a worker that completes late.
type detachedTransport struct {
	base http.RoundTripper
}

func (t detachedTransport) RoundTrip(req *http.Request) (*http.Response, error) {
	base := t.base
	if base == nil {
		base = http.DefaultTransport
	}
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	return base.RoundTrip(req.Clone(ctx))
}

func cloneResult(result aletheia.Result) aletheia.Result {
	out := result
	if result.Candidate != nil {
		candidate := *result.Candidate
		out.Candidate = &candidate
	}
	if result.Verification != nil {
		verification := *result.Verification
		out.Verification = &verification
	}
	if result.ObserverErrors != nil {
		out.ObserverErrors = slices.Clone(result.ObserverErrors)
	}
	return out
}

type solveOutcome struct {
	result aletheia.Result
	err    error
}

func awaitOutcome(t *testing.T, ch <-chan solveOutcome, label string) solveOutcome {
	t.Helper()
	select {
	case out := <-ch:
		return out
	case <-time.After(10 * time.Second):
		t.Fatalf("%s did not finish in time", label)
		return solveOutcome{}
	}
}

func waitSignal(t *testing.T, ch <-chan struct{}, label string) {
	t.Helper()
	select {
	case <-ch:
	case <-time.After(10 * time.Second):
		t.Fatalf("timed out waiting for %s", label)
	}
}

func TestReuse_OverlapCancellationLateWorker(t *testing.T) {
	const (
		markerA = "SECRET-RUN-A-MARKER-7731"
		markerB = "SECRET-RUN-B-MARKER-9917"
	)
	archiveDir := t.TempDir()
	working := newRouteServer(t)
	verifier := newRouteServer(t)
	registry := &core.BackendRegistry{}
	genBackend := registerURLBackendWithTransport(t, registry, "overlap-gen", working.URL(), "gen-model", nil, detachedTransport{})
	verBackend := registerURLBackend(t, registry, "overlap-ver", verifier.URL(), "ver-model", nil)
	pool := newTestPool(t, 2)
	compaction := compactionTestPolicy(archiveDir)
	deps := aletheia.Dependencies{
		Backend:    genBackend,
		Registry:   registry,
		Pool:       pool,
		Compaction: compaction,
	}
	executor := &scriptedExecutor{process: func(context.Context, llms.ToolCall) (any, error) {
		return []byte("A-TOOL-OUTPUT-MARKER"), nil
	}}
	solver := newTestSolver(t, deps,
		aletheia.WithVerifierBackend(verBackend),
		aletheia.WithGeneratorTools(aletheia.Toolset{Tools: testTools("probe"), Executor: executor}),
	)

	enteredA := make(chan struct{})
	releaseA := make(chan struct{})
	finishedA := make(chan struct{})
	blockedA := newRouteEntry(roleResponse(t, "propose", "LATE-CANDIDATE-A", usageMap(50, 50, 100))).
		withStarted(enteredA).
		withRelease(releaseA).
		withFinished(finishedA)
	working.route(markerA,
		newRouteEntry(toolResponse(usageMap(7, 3, 10), harnessCall("a-call-1", "probe", `{"q":"A"}`))),
		blockedA,
	)
	working.route(markerB,
		newRouteEntry(roleResponse(t, "propose", "CANDIDATE-B", usageMap(5, 3, 8))),
	)
	verifier.route(markerB,
		newRouteEntry(roleResponse(t, "approve", "APPROVAL-B", usageMap(10, 5, 15))),
	)

	ctxA, cancelA := context.WithTimeout(withRunID(t.Context(), "run-a"), 15*time.Second)
	defer cancelA()
	obsA := &eventRecorder{}
	obsB := &eventRecorder{}
	doneA := make(chan solveOutcome, 1)
	go func() {
		result, err := solver.Solve(ctxA, aletheia.Request{
			Problem:  fmt.Sprintf("%s problem", markerA),
			Context:  fmt.Sprintf("%s context", markerA),
			Criteria: fmt.Sprintf("%s criteria", markerA),
		}, graph.WithObserver(obsA.observer("A")))
		doneA <- solveOutcome{result: result, err: err}
	}()
	waitSignal(t, enteredA, "run A generator request")

	ctxB, cancelB := context.WithTimeout(withRunID(t.Context(), "run-b"), 15*time.Second)
	defer cancelB()
	doneB := make(chan solveOutcome, 1)
	go func() {
		result, err := solver.Solve(ctxB, aletheia.Request{
			Problem:  fmt.Sprintf("%s problem", markerB),
			Context:  fmt.Sprintf("%s context", markerB),
			Criteria: fmt.Sprintf("%s criteria", markerB),
		}, graph.WithObserver(obsB.observer("B")))
		doneB <- solveOutcome{result: result, err: err}
	}()
	outB := awaitOutcome(t, doneB, "run B")
	require.NoError(t, outB.err)
	assert.Equal(t, aletheia.Approved, outB.result.Status)
	assert.Equal(t, 2, outB.result.Steps)
	require.NotNil(t, outB.result.Candidate)
	assert.Equal(t, "CANDIDATE-B", outB.result.Candidate.Content)
	assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: "APPROVAL-B"}, outB.result.Verification)
	assert.Empty(t, outB.result.ObserverErrors)

	cancelA()
	outA := awaitOutcome(t, doneA, "run A")
	require.Error(t, outA.err)
	assert.ErrorIs(t, outA.err, context.Canceled)
	assert.Empty(t, outA.result.Status)
	assert.Equal(t, 1, outA.result.Steps)
	assert.Nil(t, outA.result.Candidate)
	assert.Nil(t, outA.result.Verification)
	assert.Empty(t, outA.result.Explanation)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 7, CompletionTokens: 3, TotalTokens: 10}, outA.result.Usage.Generator)
	assert.Zero(t, outA.result.Usage.Verifier)
	assert.Zero(t, outA.result.Usage.Reviser)
	assert.Zero(t, outA.result.Usage.Compaction)
	assert.Nil(t, outA.result.ObserverErrors)
	assert.Equal(t, []string{"generator"}, obsA.nodeEvents())
	kinds := make([]graph.EventKind, 0, 5)
	for _, record := range obsA.snapshot() {
		kinds = append(kinds, record.Kind)
	}
	assert.Equal(t, []graph.EventKind{graph.RunStarted, graph.Transition, graph.NodeStarted, graph.NodeFinished, graph.RunFinished}, kinds)
	firstTransition := obsA.snapshot()[1]
	assert.Equal(t, graph.Start, firstTransition.Node)
	assert.Equal(t, graph.NodeID("generator"), firstTransition.Next)
	assert.Equal(t, "start_generator", firstTransition.Label)
	assert.ErrorIs(t, obsA.lastEvent().Err, context.Canceled)
	assert.Equal(t, []string{"generator", "verifier"}, obsB.nodeEvents())
	assertEventSequence(t, obsB.snapshot(), successRunEvents())
	assertNoSensitiveMarkers(t, obsA.eventText(), markerA, markerB, "A-TOOL-OUTPUT-MARKER")
	assertNoSensitiveMarkers(t, obsB.eventText(), markerA, markerB, "A-TOOL-OUTPUT-MARKER")

	snapshot := cloneResult(outA.result)
	eventsBefore := obsA.eventText()
	genCountBefore := working.count(markerA)
	verCountBefore := verifier.count(markerB)
	archivesBefore := archiveDirs(t, archiveDir)
	assert.Equal(t, 2, genCountBefore)
	assert.Equal(t, 1, verCountBefore)
	assert.Empty(t, archivesBefore)
	assert.Equal(t, 1, executor.count())
	assert.Equal(t, []string{"a-call-1"}, executor.callIDs())
	for _, req := range working.requests(markerA) {
		assert.Contains(t, req.allContent(), markerA)
		assert.NotContains(t, req.allContent(), markerB)
	}
	for _, req := range working.requests(markerB) {
		assert.Contains(t, req.allContent(), markerB)
		assert.NotContains(t, req.allContent(), markerA)
	}

	assert.Equal(t, uint64(2), pool.Stats().CompletedTasks, "run A worker must still be blocked before release")
	blockedA.unblock()
	waitSignal(t, finishedA, "run A blocked handler completion")
	pool.StopAndWait()
	assert.Equal(t, uint64(3), pool.Stats().CompletedTasks)

	assert.Equal(t, snapshot, outA.result)
	assert.Equal(t, eventsBefore, obsA.eventText())
	assert.Equal(t, genCountBefore, working.count(markerA))
	assert.Equal(t, verCountBefore, verifier.count(markerB))
	assert.Equal(t, archivesBefore, archiveDirs(t, archiveDir))
	assert.Equal(t, 2, working.count(markerA))
	assert.Equal(t, uint64(3), pool.Stats().SubmittedTasks)
	assert.Zero(t, working.unexpectedCount())
	assert.Zero(t, verifier.unexpectedCount())
}

func TestReuse_ConcurrentRunsIsolateEverything(t *testing.T) {
	const (
		alphaProblem  = "ALPHA-PROBLEM-MARKER"
		alphaContext  = "ALPHA-CONTEXT-MARKER"
		alphaCriteria = "ALPHA-CRITERIA-MARKER"
		alphaProposal = "ALPHA-PROPOSAL-MARKER"
		alphaApproval = "ALPHA-APPROVAL-MARKER"
		alphaRemoved  = "ALPHA-REMOVED-MARKER"
		alphaSmall    = "ALPHA-SMALL-MARKER"
		alphaSummary  = "ALPHA-SUMMARY-TEXT"
		betaProblem   = "BETA-PROBLEM-MARKER"
		betaContext   = "BETA-CONTEXT-MARKER"
		betaCriteria  = "BETA-CRITERIA-MARKER"
		betaCandidate = "BETA-CANDIDATE-MARKER"
		betaApproval  = "BETA-APPROVAL-MARKER"
		betaRemoved   = "BETA-REMOVED-MARKER"
		betaSmall     = "BETA-SMALL-MARKER"
		betaSummary   = "BETA-SUMMARY-TEXT"
	)
	archiveDir := t.TempDir()
	policy := compactionTestPolicy(archiveDir)
	working := newRouteServer(t)
	summaries := newRouteServer(t)
	registry := &core.BackendRegistry{}
	workBackend := registerURLBackend(t, registry, "isolation-work", working.URL(), "work-model", func(cfg *config.ModelConfig) {
		cfg.ContextLength = 3000
	})
	registerURLBackend(t, registry, "isolation-summary", summaries.URL(), "summary-model", func(cfg *config.ModelConfig) {
		cfg.Purpose = models.ModelPurposeSummarization
		cfg.ContextLength = 8000
	})
	pool := newTestPool(t, 4)
	deps := aletheia.Dependencies{
		Backend:    workBackend,
		Registry:   registry,
		Pool:       pool,
		Compaction: policy,
	}
	executor := &scriptedExecutor{process: func(_ context.Context, call llms.ToolCall) (any, error) {
		switch call.ID {
		case "alpha-tool-1":
			return []byte(fixedWidth(alphaRemoved, 1200)), nil
		case "alpha-tool-2":
			return []byte(fixedWidth(alphaSmall, 100)), nil
		case "beta-tool-1":
			return []byte(fixedWidth(betaRemoved, 1200)), nil
		default:
			return []byte(fixedWidth(betaSmall, 100)), nil
		}
	}}
	toolset := aletheia.Toolset{Tools: testTools("probe"), Executor: executor}
	solver := newTestSolver(t, deps,
		aletheia.WithGeneratorTools(toolset),
		aletheia.WithVerifierTools(toolset),
	)

	var both sync.WaitGroup
	both.Add(2)
	arrive := func() {
		both.Done()
		both.Wait()
	}
	working.route(alphaProblem,
		newRouteEntry(toolResponse(usageMap(6, 4, 10), harnessCall("alpha-tool-1", "probe", `{"q":"ALPHA-TOOL-ARGS-MARKER"}`))).withArrive(arrive),
		newRouteEntry(toolResponse(usageMap(9, 6, 15), harnessCall("alpha-tool-2", "probe", `{"q":"second"}`))),
		newRouteEntry(roleResponse(t, "propose", alphaProposal, usageMap(5, 3, 8))),
		newRouteEntry(roleResponse(t, "approve", alphaApproval, usageMap(10, 5, 15))),
	)
	working.route(betaProblem,
		newRouteEntry(toolResponse(usageMap(6, 4, 10), harnessCall("beta-tool-1", "probe", `{"q":"BETA-TOOL-ARGS-MARKER"}`))).withArrive(arrive),
		newRouteEntry(toolResponse(usageMap(9, 6, 15), harnessCall("beta-tool-2", "probe", `{"q":"second"}`))),
		newRouteEntry(roleResponse(t, "approve", betaApproval, usageMap(5, 3, 8))),
	)
	summaries.route(alphaRemoved,
		newRouteEntry(textResponse(alphaSummary, usageMap(3, 4, 7))),
	)
	summaries.route(betaRemoved,
		newRouteEntry(textResponse(betaSummary, usageMap(2, 2, 4))),
	)

	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
	defer cancel()
	recAlpha := &eventRecorder{}
	recBeta := &eventRecorder{}
	alphaCh := make(chan solveOutcome, 1)
	betaCh := make(chan solveOutcome, 1)
	start := make(chan struct{})
	go func() {
		<-start
		result, err := solver.Solve(ctx, aletheia.Request{
			Problem:  fmt.Sprintf("%s problem", alphaProblem),
			Context:  alphaContext,
			Criteria: alphaCriteria,
		}, graph.WithObserver(recAlpha.observer("alpha")))
		alphaCh <- solveOutcome{result: result, err: err}
	}()
	go func() {
		<-start
		result, err := solver.Verify(ctx, aletheia.Request{
			Problem:   fmt.Sprintf("%s problem", betaProblem),
			Context:   betaContext,
			Criteria:  betaCriteria,
			Candidate: &aletheia.Candidate{Content: betaCandidate},
		}, graph.WithObserver(recBeta.observer("beta")))
		betaCh <- solveOutcome{result: result, err: err}
	}()
	close(start)
	outAlpha := awaitOutcome(t, alphaCh, "alpha run")
	outBeta := awaitOutcome(t, betaCh, "beta run")
	require.NoError(t, outAlpha.err)
	require.NoError(t, outBeta.err)
	assert.Equal(t, aletheia.Approved, outAlpha.result.Status)
	assert.Equal(t, 2, outAlpha.result.Steps)
	require.NotNil(t, outAlpha.result.Candidate)
	assert.Equal(t, alphaProposal, outAlpha.result.Candidate.Content)
	assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: alphaApproval}, outAlpha.result.Verification)
	assert.Equal(t, aletheia.Approved, outBeta.result.Status)
	assert.Equal(t, 1, outBeta.result.Steps)
	require.NotNil(t, outBeta.result.Candidate)
	assert.Equal(t, betaCandidate, outBeta.result.Candidate.Content)
	assert.Equal(t, &aletheia.Verification{Verdict: aletheia.Approve, Feedback: betaApproval}, outBeta.result.Verification)

	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 14, CompletionTokens: 9, TotalTokens: 23}, outAlpha.result.Usage.Generator)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 10, CompletionTokens: 5, TotalTokens: 15}, outAlpha.result.Usage.Verifier)
	assert.Zero(t, outAlpha.result.Usage.Reviser)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 3, CompletionTokens: 4, TotalTokens: 7}, outAlpha.result.Usage.Compaction)
	assert.Zero(t, outBeta.result.Usage.Generator)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 14, CompletionTokens: 9, TotalTokens: 23}, outBeta.result.Usage.Verifier)
	assert.Zero(t, outBeta.result.Usage.Reviser)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 2, CompletionTokens: 2, TotalTokens: 4}, outBeta.result.Usage.Compaction)
	assert.Nil(t, outAlpha.result.ObserverErrors)
	assert.Nil(t, outBeta.result.ObserverErrors)

	alphaReqCount := working.count(alphaProblem)
	betaReqCount := working.count(betaProblem)
	assert.Equal(t, 4, alphaReqCount)
	assert.Equal(t, 3, betaReqCount)
	assert.Equal(t, 1, summaries.count(alphaRemoved))
	assert.Equal(t, 1, summaries.count(betaRemoved))
	assert.Equal(t, 4, executor.count())
	assert.ElementsMatch(t, []string{"alpha-tool-1", "alpha-tool-2", "beta-tool-1", "beta-tool-2"}, executor.callIDs())

	allMarkers := []string{
		alphaProblem, alphaContext, alphaCriteria, alphaProposal, alphaApproval,
		"ALPHA-TOOL-ARGS-MARKER", alphaRemoved, alphaSmall, alphaSummary,
		betaProblem, betaContext, betaCriteria, betaCandidate, betaApproval,
		"BETA-TOOL-ARGS-MARKER", betaRemoved, betaSmall, betaSummary,
	}
	alphaOwn := []string{alphaProblem, alphaContext, alphaCriteria, alphaProposal, alphaApproval, "ALPHA-TOOL-ARGS-MARKER", alphaRemoved, alphaSmall, alphaSummary}
	betaOwn := []string{betaProblem, betaContext, betaCriteria, betaCandidate, betaApproval, "BETA-TOOL-ARGS-MARKER", betaRemoved, betaSmall, betaSummary}
	others := func(own []string) []string {
		var out []string
		for _, marker := range allMarkers {
			if !slices.Contains(own, marker) {
				out = append(out, marker)
			}
		}
		return out
	}

	alphaRequests := working.requests(alphaProblem)
	require.Len(t, alphaRequests, 4)
	assert.Contains(t, alphaRequests[0].allContent(), alphaProblem)
	assert.Contains(t, alphaRequests[0].allContent(), alphaContext)
	assert.Contains(t, alphaRequests[0].allContent(), alphaCriteria)
	assert.NotContains(t, alphaRequests[0].allContent(), alphaSummary)
	assert.Equal(t, []string{"alpha-tool-1"}, toolMessageIDs(alphaRequests[1]))
	assert.Contains(t, alphaRequests[1].allContent(), alphaRemoved)
	assert.NotContains(t, alphaRequests[1].allContent(), alphaSummary)
	assert.Equal(t, []string{"alpha-tool-2"}, toolMessageIDs(alphaRequests[2]))
	assert.Contains(t, alphaRequests[2].allContent(), alphaSummary)
	assert.Contains(t, alphaRequests[2].allContent(), alphaSmall)
	assert.NotContains(t, alphaRequests[2].allContent(), alphaRemoved)
	assert.Contains(t, alphaRequests[3].allContent(), alphaProposal)
	assert.NotContains(t, alphaRequests[3].allContent(), alphaSummary)
	assert.NotContains(t, alphaRequests[3].allContent(), alphaRemoved)
	for i, req := range alphaRequests {
		assertNoSensitiveMarkers(t, req.allContent(), others(alphaOwn)...)
		assert.Contains(t, req.allContent(), alphaProblem, "alpha request %d", i)
	}

	betaRequests := working.requests(betaProblem)
	require.Len(t, betaRequests, 3)
	assert.Contains(t, betaRequests[0].allContent(), betaProblem)
	assert.Contains(t, betaRequests[0].allContent(), betaCandidate)
	assert.Equal(t, []string{"beta-tool-1"}, toolMessageIDs(betaRequests[1]))
	assert.Contains(t, betaRequests[1].allContent(), betaRemoved)
	assert.Equal(t, []string{"beta-tool-2"}, toolMessageIDs(betaRequests[2]))
	assert.Contains(t, betaRequests[2].allContent(), betaSummary)
	assert.Contains(t, betaRequests[2].allContent(), betaSmall)
	assert.NotContains(t, betaRequests[2].allContent(), betaRemoved)
	for i, req := range betaRequests {
		assertNoSensitiveMarkers(t, req.allContent(), others(betaOwn)...)
		assert.Contains(t, req.allContent(), betaProblem, "beta request %d", i)
	}
	for _, req := range summaries.requests(alphaRemoved) {
		assert.Contains(t, req.allContent(), alphaRemoved)
		assertNoSensitiveMarkers(t, req.allContent(), others(alphaOwn)...)
	}
	for _, req := range summaries.requests(betaRemoved) {
		assert.Contains(t, req.allContent(), betaRemoved)
		assertNoSensitiveMarkers(t, req.allContent(), others(betaOwn)...)
	}

	assertEventSequence(t, recAlpha.snapshot(), successRunEvents())
	assert.Equal(t, []string{"generator", "verifier"}, recAlpha.nodeEvents())
	assertEventSequence(t, recBeta.snapshot(), verifySuccessEvents())
	assert.Equal(t, []string{"verifier"}, recBeta.nodeEvents())
	assertNoSensitiveMarkers(t, recAlpha.eventText(), allMarkers...)
	assertNoSensitiveMarkers(t, recBeta.eventText(), allMarkers...)

	dirs := archiveDirs(t, archiveDir)
	require.Len(t, dirs, 2)
	assert.NotEqual(t, dirs[0], dirs[1])
	identities := map[string]bool{}
	for _, dir := range dirs {
		for _, marker := range allMarkers {
			assert.NotContains(t, dir, marker)
		}
		if generatorIdentityPattern.MatchString(dir) {
			identities["generator"] = true
		}
		if verifierIdentityPattern.MatchString(dir) {
			identities["verifier"] = true
		}
	}
	assert.Equal(t, map[string]bool{"generator": true, "verifier": true}, identities)
	contents := []string{
		archiveContents(t, filepath.Join(archiveDir, dirs[0])),
		archiveContents(t, filepath.Join(archiveDir, dirs[1])),
	}
	alphaIndex, betaIndex := 0, 1
	if strings.Contains(contents[1], alphaRemoved) {
		alphaIndex, betaIndex = 1, 0
	}
	assert.Contains(t, contents[alphaIndex], alphaRemoved)
	assert.NotContains(t, contents[alphaIndex], betaRemoved)
	assertNoSensitiveMarkers(t, contents[alphaIndex], others(alphaOwn)...)
	assert.Contains(t, contents[betaIndex], betaRemoved)
	assert.NotContains(t, contents[betaIndex], alphaRemoved)
	assertNoSensitiveMarkers(t, contents[betaIndex], others(betaOwn)...)
	assert.Zero(t, working.unexpectedCount())
	assert.Zero(t, summaries.unexpectedCount())
}

func verifySuccessEvents() []expectedEvent {
	return []expectedEvent{
		{kind: graph.RunStarted},
		{kind: graph.Transition, node: graph.Start, nodeLabel: "start", next: graph.NodeID("verifier"), label: "start_verifier"},
		{kind: graph.NodeStarted, node: graph.NodeID("verifier"), nodeLabel: "verifier", step: 1},
		{kind: graph.NodeFinished, node: graph.NodeID("verifier"), nodeLabel: "verifier", step: 1},
		{kind: graph.Transition, node: graph.NodeID("verifier"), nodeLabel: "verifier", next: graph.End, label: "approve", step: 1},
		{kind: graph.RunFinished, node: graph.NodeID("verifier"), nodeLabel: "verifier", step: 1},
	}
}

func assertEventSequence(t *testing.T, records []recordedEvent, want []expectedEvent) {
	t.Helper()
	require.Len(t, records, len(want))
	for i, expected := range want {
		assertEventRecord(t, records[i], expected)
	}
}

var verifierIdentityPattern = regexp.MustCompile(`^verifier_[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)

func toolMessageIDs(req recordedRequest) []string {
	var ids []string
	for _, message := range req.Messages {
		if message.Role == "tool" {
			ids = append(ids, message.ToolCallID)
		}
	}
	return ids
}

type runEventLog struct {
	mu    sync.Mutex
	byRun map[string][]recordedEvent
}

func newRunEventLog() *runEventLog {
	return &runEventLog{byRun: make(map[string][]recordedEvent)}
}

func (l *runEventLog) add(ctx context.Context, observer string, event graph.Event) {
	runID := runIDFromContext(ctx)
	l.mu.Lock()
	l.byRun[runID] = append(l.byRun[runID], recordedEvent{
		Observer:  observer,
		Kind:      event.Kind,
		GraphName: event.GraphName,
		Node:      event.Node,
		NodeLabel: event.NodeLabel,
		Next:      event.Next,
		Label:     event.Label,
		Step:      event.Step,
		Err:       event.Err,
	})
	l.mu.Unlock()
}

func (l *runEventLog) snapshot(runID string) []recordedEvent {
	l.mu.Lock()
	defer l.mu.Unlock()
	return slices.Clone(l.byRun[runID])
}

type identityExecutor struct {
	mu    sync.Mutex
	calls []identityCall
}

type identityCall struct {
	runID  string
	callID string
	tool   string
}

func (e *identityExecutor) ProcessToolCall(ctx context.Context, call llms.ToolCall) (any, error) {
	name := ""
	if call.FunctionCall != nil {
		name = call.FunctionCall.Name
	}
	runID := runIDFromContext(ctx)
	e.mu.Lock()
	e.calls = append(e.calls, identityCall{runID: runID, callID: call.ID, tool: name})
	e.mu.Unlock()
	return map[string]any{
		"run":  runID,
		"tool": name,
		"call": call.ID,
	}, nil
}

func (e *identityExecutor) snapshot() []identityCall {
	e.mu.Lock()
	defer e.mu.Unlock()
	return slices.Clone(e.calls)
}

type toolSpec struct {
	genName    string
	verName    string
	genCatalog string
	verCatalog string
}

func newCatalogSolver(t *testing.T, deps aletheia.Dependencies, spec toolSpec, executor lightweight.ToolExecutor, defaults ...graph.CompileOption) *aletheia.Solver {
	t.Helper()
	genTools := []llms.Tool{testTool(spec.genName), testTool("search_tools")}
	verTools := []llms.Tool{testTool(spec.verName), testTool("search_tools")}
	opts := []aletheia.Option{
		aletheia.WithGeneratorTools(aletheia.Toolset{Tools: genTools, Executor: executor, Catalog: spec.genCatalog}),
		aletheia.WithVerifierTools(aletheia.Toolset{Tools: verTools, Executor: executor, Catalog: spec.verCatalog}),
	}
	if len(defaults) > 0 {
		opts = append(opts, aletheia.WithGraphOptions(defaults...))
	}
	return newTestSolver(t, deps, opts...)
}

func TestConcurrency_SolveVerifyEventOrderAndPanicIsolation(t *testing.T) {
	const runCount = 6
	archiveDir := t.TempDir()
	working := newRouteServer(t)
	registry := &core.BackendRegistry{}
	workBackend := registerURLBackend(t, registry, "concurrency-work", working.URL(), "work-model", nil)
	pool := newTestPool(t, runCount+2)
	deps := aletheia.Dependencies{
		Backend:    workBackend,
		Registry:   registry,
		Pool:       pool,
		Compaction: compactionTestPolicy(archiveDir),
	}
	specs := [2]toolSpec{
		{genName: "gen_a", verName: "ver_a", genCatalog: "CATALOG-A-GEN", verCatalog: "CATALOG-A-VER"},
		{genName: "gen_b", verName: "ver_b", genCatalog: "CATALOG-B-GEN", verCatalog: "CATALOG-B-VER"},
	}
	events := newRunEventLog()
	panicRunID := fmt.Sprintf("RUN-%02d", runCount-1)
	d1 := func(ctx context.Context, event graph.Event) {
		events.add(ctx, "D1", event)
	}
	d2 := func(ctx context.Context, event graph.Event) {
		if runIDFromContext(ctx) == panicRunID {
			panic("observer failure in dedicated run")
		}
		events.add(ctx, "D2", event)
	}
	executor := &identityExecutor{}
	solvers := [2]*aletheia.Solver{
		newCatalogSolver(t, deps, specs[0], executor, graph.WithDefaultObserver(d1), graph.WithDefaultObserver(d2)),
		newCatalogSolver(t, deps, specs[1], executor, graph.WithDefaultObserver(d1), graph.WithDefaultObserver(d2)),
	}

	type runExpectation struct {
		runID     string
		marker    string
		solver    int
		verify    bool
		callID    string
		toolName  string
		usage     aletheia.Usage
		candidate *aletheia.Candidate
		verif     *aletheia.Verification
	}
	var expected []runExpectation
	for i := range runCount {
		solverIndex := i % 2
		verify := i%2 == 1
		runID := fmt.Sprintf("RUN-%02d", i)
		marker := fmt.Sprintf("RUN-%02d-MARKER", i)
		spec := specs[solverIndex]
		expectation := runExpectation{
			runID:  runID,
			marker: marker,
			solver: solverIndex,
			verify: verify,
		}
		genUsage := usageMap(20+i, 10+i, 30+2*i)
		verUsage := usageMap(40+i, 20+i, 60+2*i)
		if verify {
			expectation.callID = fmt.Sprintf("%s-ver-call", runID)
			expectation.toolName = spec.verName
			expectation.candidate = &aletheia.Candidate{Content: fmt.Sprintf("%s-candidate", marker)}
			expectation.verif = &aletheia.Verification{Verdict: aletheia.Approve, Feedback: fmt.Sprintf("%s-approval", marker)}
			expectation.usage = aletheia.Usage{
				Verifier: lightweight.TokenUsage{PromptTokens: int64(40 + i), CompletionTokens: int64(20 + i), TotalTokens: int64(60 + 2*i)},
			}
			working.route(marker,
				newRouteEntry(toolResponse(usageMap(30+i, 15+i, 45+2*i), harnessCall(expectation.callID, expectation.toolName, fmt.Sprintf(`{"run":%q}`, marker)))),
				newRouteEntry(roleResponse(t, "approve", fmt.Sprintf("%s-approval", marker), verUsage)),
			)
		} else {
			expectation.callID = fmt.Sprintf("%s-gen-call", runID)
			expectation.toolName = spec.genName
			expectation.candidate = &aletheia.Candidate{Content: fmt.Sprintf("%s-candidate", marker)}
			expectation.verif = &aletheia.Verification{Verdict: aletheia.Approve, Feedback: fmt.Sprintf("%s-approval", marker)}
			expectation.usage = aletheia.Usage{
				Generator: lightweight.TokenUsage{PromptTokens: int64(20 + i), CompletionTokens: int64(10 + i), TotalTokens: int64(30 + 2*i)},
				Verifier:  lightweight.TokenUsage{PromptTokens: int64(40 + i), CompletionTokens: int64(20 + i), TotalTokens: int64(60 + 2*i)},
			}
			working.route(marker,
				newRouteEntry(toolResponse(usageMap(10+i, 5+i, 15+2*i), harnessCall(expectation.callID, expectation.toolName, fmt.Sprintf(`{"run":%q}`, marker)))),
				newRouteEntry(roleResponse(t, "propose", fmt.Sprintf("%s-candidate", marker), genUsage)),
				newRouteEntry(roleResponse(t, "approve", fmt.Sprintf("%s-approval", marker), verUsage)),
			)
		}
		expected = append(expected, expectation)
	}

	ctx, cancel := context.WithTimeout(t.Context(), 20*time.Second)
	defer cancel()
	start := make(chan struct{})
	channels := make([]chan solveOutcome, runCount)
	for i, expectation := range expected {
		channels[i] = make(chan solveOutcome, 1)
		go func(i int, expectation runExpectation) {
			<-start
			runCtx := withRunID(ctx, expectation.runID)
			req := aletheia.Request{
				Problem:  fmt.Sprintf("%s problem", expectation.marker),
				Context:  fmt.Sprintf("%s context", expectation.marker),
				Criteria: fmt.Sprintf("%s criteria", expectation.marker),
			}
			call := func(ctx context.Context, event graph.Event) {
				events.add(ctx, "C1", event)
			}
			var result aletheia.Result
			var err error
			if expectation.verify {
				req.Candidate = expectation.candidate
				result, err = solvers[expectation.solver].Verify(runCtx, req, graph.WithObserver(call))
			} else {
				result, err = solvers[expectation.solver].Solve(runCtx, req, graph.WithObserver(call))
			}
			channels[i] <- solveOutcome{result: result, err: err}
		}(i, expectation)
	}
	close(start)
	results := make([]aletheia.Result, runCount)
	for i, expectation := range expected {
		out := awaitOutcome(t, channels[i], expectation.runID)
		require.NoError(t, out.err, expectation.runID)
		results[i] = out.result
		assert.Equal(t, aletheia.Approved, out.result.Status, expectation.runID)
		require.NotNil(t, out.result.Candidate, expectation.runID)
		assert.Equal(t, expectation.candidate.Content, out.result.Candidate.Content, expectation.runID)
		assert.Equal(t, expectation.verif, out.result.Verification, expectation.runID)
		if expectation.verify {
			assert.Equal(t, 1, out.result.Steps, expectation.runID)
		} else {
			assert.Equal(t, 2, out.result.Steps, expectation.runID)
		}
		assert.Equal(t, expectation.usage, out.result.Usage, expectation.runID)
	}

	for i, expectation := range expected {
		t.Run(expectation.runID, func(t *testing.T) {
			result := results[i]
			if expectation.runID == panicRunID {
				require.Len(t, result.ObserverErrors, 1)
				observerErr, ok := errors.AsType[*graph.ObserverError](result.ObserverErrors[0])
				require.True(t, ok, "observer error is %T", result.ObserverErrors[0])
				assert.Equal(t, 1, observerErr.Index)
				assert.Equal(t, graph.RunStarted, observerErr.Kind)
				panicErr, ok := errors.AsType[*graph.PanicError](observerErr.Err)
				require.True(t, ok, "observer cause is %T", observerErr.Err)
				assert.Equal(t, "graph callback panicked", panicErr.Error())
			} else {
				assert.Nil(t, result.ObserverErrors)
			}

			rec := events.snapshot(expectation.runID)
			var wantEvents []expectedEvent
			if expectation.verify {
				wantEvents = verifySuccessEvents()
			} else {
				wantEvents = successRunEvents()
			}
			observers := []string{"D1", "D2", "C1"}
			if expectation.runID == panicRunID {
				observers = []string{"D1", "C1"}
			}
			require.Len(t, rec, len(wantEvents)*len(observers))
			for j, want := range wantEvents {
				for k, observer := range observers {
					record := rec[j*len(observers)+k]
					assert.Equal(t, observer, record.Observer)
					assertEventRecord(t, record, want)
				}
			}
			var eventText strings.Builder
			for _, record := range rec {
				fmt.Fprintf(&eventText, "%s %s %s %s %s %s\n", record.Observer, record.Kind, record.GraphName, record.Node, record.NodeLabel, record.Label)
			}
			assertNoSensitiveMarkers(t, eventText.String(), expectation.marker)

			spec := specs[expectation.solver]
			reqs := working.requests(expectation.marker)
			if expectation.verify {
				require.Len(t, reqs, 2)
			} else {
				require.Len(t, reqs, 3)
			}
			for r, req := range reqs {
				ownCatalog := spec.verCatalog
				if !expectation.verify && r < 2 {
					ownCatalog = spec.genCatalog
				}
				assert.Contains(t, req.systemTexts(), ownCatalog)
				for _, catalog := range []string{specs[0].genCatalog, specs[0].verCatalog, specs[1].genCatalog, specs[1].verCatalog} {
					if catalog == ownCatalog {
						continue
					}
					for _, system := range req.systemTexts() {
						assert.NotContains(t, system, catalog)
					}
				}
				for _, other := range expected {
					if other.runID != expectation.runID {
						assert.NotContains(t, req.allContent(), other.marker)
					}
				}
			}
			firstReq := reqs[0]
			if expectation.verify {
				assert.Equal(t, []string{spec.verName, "search_tools"}, firstReq.toolNames())
			} else {
				assert.Equal(t, []string{spec.genName, "search_tools"}, firstReq.toolNames())
				assert.Equal(t, []string{spec.verName, "search_tools"}, reqs[2].toolNames())
			}
			continuation := reqs[1]
			toolMessages := toolResultMessages(continuation)
			require.Len(t, toolMessages, 1)
			assert.Equal(t, expectation.callID, toolMessages[0].ToolCallID)
			var payload map[string]any
			require.NoError(t, json.Unmarshal([]byte(toolMessages[0].Content), &payload))
			assert.Equal(t, expectation.runID, payload["run"])
			assert.Equal(t, expectation.toolName, payload["tool"])
			assert.Equal(t, expectation.callID, payload["call"])
		})
	}

	calls := executor.snapshot()
	require.Len(t, calls, runCount)
	for _, call := range calls {
		matched := false
		for _, expectation := range expected {
			if call.runID == expectation.runID {
				matched = true
				assert.Equal(t, expectation.callID, call.callID)
				assert.Equal(t, expectation.toolName, call.tool)
			}
		}
		assert.True(t, matched, "unexpected executor call %+v", call)
	}
	assert.Zero(t, working.unexpectedCount())

	snapshot := cloneResult(results[0])
	firstUsage := expected[0].usage
	results[0].Usage.Generator.TotalTokens = 999999
	assert.Equal(t, firstUsage, snapshot.Usage)
	assert.NotEqual(t, firstUsage, results[0].Usage)

	const lateRunID = "LATE-RUN"
	const lateMarker = "LATE-RUN-MARKER"
	working.route(lateMarker,
		newRouteEntry(roleResponse(t, "propose", "LATE-CANDIDATE", usageMap(3, 2, 5))),
		newRouteEntry(roleResponse(t, "approve", "LATE-APPROVAL", usageMap(4, 1, 5))),
	)
	lateResult, err := solvers[1].Solve(withRunID(ctx, lateRunID), aletheia.Request{
		Problem: fmt.Sprintf("%s problem", lateMarker),
	}, graph.WithObserver(func(ctx context.Context, event graph.Event) {
		events.add(ctx, "C1", event)
	}))
	require.NoError(t, err)
	assert.Equal(t, aletheia.Approved, lateResult.Status)
	assert.Nil(t, lateResult.ObserverErrors)
	lateRecords := events.snapshot(lateRunID)
	require.Len(t, lateRecords, len(successRunEvents())*3)
	for j, want := range successRunEvents() {
		for k, observer := range []string{"D1", "D2", "C1"} {
			record := lateRecords[j*3+k]
			assert.Equal(t, observer, record.Observer)
			assertEventRecord(t, record, want)
		}
	}

	allMarkers := make([]string, 0, runCount+2)
	for _, expectation := range expected {
		allMarkers = append(allMarkers, expectation.marker)
	}
	allMarkers = append(allMarkers, lateMarker, "CATALOG-A-GEN", "CATALOG-A-VER", "CATALOG-B-GEN", "CATALOG-B-VER")
	for _, expectation := range expected {
		for _, record := range events.snapshot(expectation.runID) {
			assertNoSensitiveMarkers(t, fmt.Sprintf("%s %s %s %s", record.Kind, record.GraphName, record.Node, record.Label), allMarkers...)
		}
	}
}

func toolResultMessages(req recordedRequest) []wireMessage {
	var out []wireMessage
	for _, message := range req.Messages {
		if message.Role == "tool" {
			out = append(out, message)
		}
	}
	return out
}

func TestConcurrency_UsageSnapshotImmutableAfterCancellation(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	blocked := roleResponse(t, "propose", "LATE-CANDIDATE", usageMap(100, 200, 300))
	blocked.started = started
	blocked.release = release
	generator := newScriptedServer(t,
		toolResponse(usageMap(10, 20, 30), harnessCall("usage-call-1", "probe", `{"q":"x"}`)),
		blocked,
		roleResponse(t, "propose", "CANDIDATE-B", usageMap(40, 50, 90)),
		roleResponse(t, "propose", "CANDIDATE-C", usageMap(1, 2, 3)),
	)
	verifier := newScriptedServer(t,
		roleResponse(t, "approve", "APPROVAL-B", usageMap(7, 8, 15)),
		roleResponse(t, "approve", "APPROVAL-C", usageMap(4, 5, 9)),
	)
	registry := &core.BackendRegistry{}
	genBackend := registerURLBackendWithTransport(t, registry, "usage-gen", generator.URL(), "gen-model", nil, detachedTransport{})
	verBackend := registerURLBackend(t, registry, "usage-ver", verifier.URL(), "ver-model", nil)
	pool := newTestPool(t, 2)
	deps := aletheia.Dependencies{
		Backend:    genBackend,
		Registry:   registry,
		Pool:       pool,
		Compaction: compactionTestPolicy(t.TempDir()),
	}
	executor := &scriptedExecutor{process: func(context.Context, llms.ToolCall) (any, error) {
		return []byte("ok"), nil
	}}
	solver := newTestSolver(t, deps,
		aletheia.WithVerifierBackend(verBackend),
		aletheia.WithGeneratorTools(aletheia.Toolset{Tools: testTools("probe"), Executor: executor}),
	)

	ctxA, cancelA := context.WithTimeout(t.Context(), 15*time.Second)
	defer cancelA()
	doneA := make(chan solveOutcome, 1)
	go func() {
		result, err := solver.Solve(ctxA, aletheia.Request{
			Problem: "USAGE-CANCEL-RUN-A",
			Context: "USAGE-CANCEL-CONTEXT-A",
		})
		doneA <- solveOutcome{result: result, err: err}
	}()
	waitSignal(t, started, "run A blocked request")

	ctxB, cancelB := context.WithTimeout(t.Context(), 15*time.Second)
	defer cancelB()
	resultB, errB := solver.Solve(ctxB, aletheia.Request{Problem: "USAGE-RUN-B"})
	require.NoError(t, errB)
	assert.Equal(t, aletheia.Approved, resultB.Status)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 40, CompletionTokens: 50, TotalTokens: 90}, resultB.Usage.Generator)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 7, CompletionTokens: 8, TotalTokens: 15}, resultB.Usage.Verifier)
	assert.Zero(t, resultB.Usage.Compaction)
	snapshotB := resultB
	resultB.Usage.Generator.TotalTokens = 999999
	resultB.Usage.Verifier.PromptTokens = 999999
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 40, CompletionTokens: 50, TotalTokens: 90}, snapshotB.Usage.Generator)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 7, CompletionTokens: 8, TotalTokens: 15}, snapshotB.Usage.Verifier)

	ctxC, cancelC := context.WithTimeout(t.Context(), 15*time.Second)
	defer cancelC()
	resultC, errC := solver.Solve(ctxC, aletheia.Request{Problem: "USAGE-RUN-C"})
	require.NoError(t, errC)
	assert.Equal(t, aletheia.Approved, resultC.Status)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 1, CompletionTokens: 2, TotalTokens: 3}, resultC.Usage.Generator)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 4, CompletionTokens: 5, TotalTokens: 9}, resultC.Usage.Verifier)
	assert.Equal(t, snapshotB.Usage.Generator, lightweight.TokenUsage{PromptTokens: 40, CompletionTokens: 50, TotalTokens: 90})

	cancelA()
	outA := awaitOutcome(t, doneA, "run A")
	require.Error(t, outA.err)
	assert.ErrorIs(t, outA.err, context.Canceled)
	assert.Empty(t, outA.result.Status)
	assert.Equal(t, 1, outA.result.Steps)
	assert.Nil(t, outA.result.Candidate)
	assert.Nil(t, outA.result.Verification)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 10, CompletionTokens: 20, TotalTokens: 30}, outA.result.Usage.Generator)
	assert.Zero(t, outA.result.Usage.Verifier)
	assert.Zero(t, outA.result.Usage.Reviser)
	assert.Zero(t, outA.result.Usage.Compaction)
	snapshotA := cloneResult(outA.result)
	genReqsBefore := generator.count()
	verReqsBefore := verifier.count()
	assert.Equal(t, 4, genReqsBefore)
	assert.Equal(t, 2, verReqsBefore)
	assert.Equal(t, uint64(4), pool.Stats().CompletedTasks, "run A worker must still be blocked before release")

	blocked.unblock()
	pool.StopAndWait()
	assert.Equal(t, snapshotA, outA.result)
	assert.Equal(t, lightweight.TokenUsage{PromptTokens: 10, CompletionTokens: 20, TotalTokens: 30}, outA.result.Usage.Generator)
	assert.Zero(t, outA.result.Usage.Verifier)
	assert.Equal(t, genReqsBefore, generator.count())
	assert.Equal(t, verReqsBefore, verifier.count())
	assert.Equal(t, uint64(5), pool.Stats().SubmittedTasks)
	assert.Equal(t, uint64(5), pool.Stats().CompletedTasks)
}
