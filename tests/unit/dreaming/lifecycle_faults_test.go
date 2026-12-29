package dreaming_test

import (
	"bytes"
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/google/uuid"
	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/dreaming"
	"github.com/hornwind/tg-harness/internal/ai/memory"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/internal/graphmemory"
	graphmodels "github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

// This file holds the suite's run harness beside the lifecycle tests, so
// that the suite stays within its seven owned files.
//
// The harness runs real dreaming occurrences: the production coordinator,
// the production agent pool, the production tool executor carrying the nine
// real graph tools, a real bbolt repository, and a real filesystem buffer.
// Only the two ends a test must control are fakes: the model clients, which
// answer in-process from a script, and the memory service behind the graph
// tools. No model is ever dialed.

const (
	// runChatID is the chat every harness run belongs to.
	runChatID = int64(424242)
	// runJobName is that chat's job name as the config layer composes it.
	runJobName = "dreaming:424242"
	// consolidatorSentinel is the exact line a complete consolidator output
	// ends with.
	consolidatorSentinel = "=== END CONSOLIDATED STATEMENTS ==="
	// waitCeiling bounds every wait a test places on a running occurrence,
	// so a run that never comes back fails its test with a diagnosis instead
	// of the package timeout.
	waitCeiling = 30 * time.Second
	// pollInterval is how often a test re-reads an observation it waits for.
	pollInterval = 5 * time.Millisecond
)

// errCrashBeforePurge is the value a run dies with when a test simulates a
// process crash between the graph pass and the purge.
var errCrashBeforePurge = errors.New("simulated process crash before the purge")

// diskInput is one final buffer file present before a run starts.
type diskInput struct {
	name    string
	content string
}

// consolidatedSample is a complete consolidator answer carrying the one fact
// the scripts refer to.
var consolidatedSample = fmt.Sprintf("text: Alice works at Acme\nauthor: Alice\n%s", consolidatorSentinel)

var (
	defaultSummarizerTurns = []modelTurn{{Content: consolidatedSample}}
	defaultGraphTurns      = []modelTurn{{Content: "OUTCOME SUMMARY\nadded: 0"}}
)

// Process-wide state

// captureLogs routes the shared logging singleton to an observer for the
// test. It must run before anything derives a logger from the singleton,
// and it restores the singleton last.
func captureLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	observedCore, logs := observer.New(zapcore.DebugLevel)
	global := logging.GetLogger()
	previous := global.SugaredLogger
	global.SugaredLogger = zap.New(observedCore).Sugar()
	t.Cleanup(func() { global.SugaredLogger = previous })
	return logs
}

// installTestConfig installs the minimal process configuration the tool
// executor and the context manager read, with a dreaming job for each
// listed chat, and restores the previous configuration on cleanup.
func installTestConfig(t *testing.T, dreamingChats ...int64) {
	t.Helper()
	previous := config.GetConfig()
	t.Cleanup(func() { config.SetConfig(previous) })
	jobs := make([]config.DreamingJobConfig, 0, len(dreamingChats))
	for _, chatID := range dreamingChats {
		jobs = append(jobs, config.DreamingJobConfig{
			ChatID:   strconv.FormatInt(chatID, 10),
			Schedule: "TZ=UTC 0 3 * * *",
		})
	}
	config.SetConfig(&config.Config{
		CharacterName: "TestBot",
		AgentsDir:     t.TempDir(),
		TgToken:       "test_token",
		DBPath:        filepath.Join(t.TempDir(), "unused.db"),
		Models:        []config.ModelConfig{},
		OpenAIAPIKey:  "test_api_key",
		LogLevel:      "error",
		ImageGeneration: config.ImageGenerationConfig{
			Endpoint: "https://127.0.0.1:8080",
			Model:    "qwen-image-3.0",
		},
		ImagesDir: t.TempDir(),
		Dreaming:  config.DreamingConfig{Jobs: jobs},
	})
}

// Log readers

// entriesWith returns the logged entries whose message contains substr, in
// the order they were written.
func entriesWith(logs *observer.ObservedLogs, substr string) []observer.LoggedEntry {
	return logs.Filter(func(entry observer.LoggedEntry) bool {
		return strings.Contains(entry.Message, substr)
	}).All()
}

// countWith returns how many logged entries have a message containing substr.
func countWith(logs *observer.ObservedLogs, substr string) int {
	return len(entriesWith(logs, substr))
}

// loggedFields returns the typed fields of the one entry logged at level
// whose message contains substr. Anything but exactly one match fails the
// test, because the run must log such an event exactly once.
func loggedFields(t *testing.T, logs *observer.ObservedLogs, level zapcore.Level, substr string) map[string]any {
	t.Helper()
	var matches []string
	var fields map[string]any
	for _, entry := range entriesWith(logs, substr) {
		if entry.Level != level {
			continue
		}
		matches = append(matches, entry.Message)
		fields = entry.ContextMap()
	}
	require.Len(t, matches, 1, "entries logged at %s whose message contains %q", level, substr)
	return fields
}

// loggedErrorText returns the rendered text of a logged entry's error field.
// The production code adds the error through the typed WithError field; the
// zap observer renders that field as its message text, so the assertion reads
// the string the typed field carried rather than an error value.
func loggedErrorText(t *testing.T, fields map[string]any) string {
	t.Helper()
	raw, ok := fields["error"]
	require.True(t, ok, "the entry must carry its error in the typed error field")
	return fmt.Sprint(raw)
}

// purgeCount returns how many per-file purge lines a run wrote: one per
// snapshot file the success purge removed or failed to remove.
func purgeCount(logs *observer.ObservedLogs) int {
	return countWith(logs, "dreaming snapshot file purged after the successful run")
}

// Holds

// hold is a gate a test closes around one in-flight step. The step signals
// that it entered and then waits, whatever its context says, until the test
// releases it. That is what a model call or a mutation that does not honor
// cancellation looks like to a run.
type hold struct {
	entered chan struct{}
	release chan struct{}
	// unblock opens the gate. Safe to call more than once.
	unblock func()
}

func newHold() *hold {
	h := &hold{entered: make(chan struct{}, 16), release: make(chan struct{})}
	h.unblock = sync.OnceFunc(func() { close(h.release) })
	return h
}

func (h *hold) wait() {
	h.entered <- struct{}{}
	<-h.release
}

// awaitEntered fails the test instead of hanging when the step never
// reaches its hold.
func (h *hold) awaitEntered(t *testing.T) {
	t.Helper()
	select {
	case <-h.entered:
	case <-time.After(waitCeiling):
		t.Fatal("the step never reached its hold")
	}
}

// Fake model

// modelCall is one tool call a scripted model answer asks for.
type modelCall struct {
	Name string
	Args string
}

// modelTurn is one answer of a fake model: a final text, tool calls that
// keep an agent looping, or a function deriving the answer from the request.
type modelTurn struct {
	Content   string
	ToolCalls []modelCall
	// Answer, when set, derives this turn's answer from the request that
	// asks for it, which lets an answer quote what a tool returned.
	Answer func(wireRequest) modelTurn
}

// wireRequest is the chat-completions request a fake model received.
type wireRequest struct {
	Messages []wireMessage `json:"messages"`
	Tools    []wireTool    `json:"tools"`
}

type wireMessage struct {
	Role       string     `json:"role"`
	Content    string     `json:"content"`
	ToolCallID string     `json:"tool_call_id"`
	ToolCalls  []wireCall `json:"tool_calls"`
}

type wireCall struct {
	ID       string `json:"id"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type wireTool struct {
	Function struct {
		Name string `json:"name"`
	} `json:"function"`
}

// toolResponses returns the tool answers the request carries: what the
// agent fed back to the model after the previous round.
func (r wireRequest) toolResponses() []string {
	var responses []string
	for _, message := range r.Messages {
		if message.Role == "tool" {
			responses = append(responses, message.Content)
		}
	}
	return responses
}

// taskPrompt returns the last message of the request: the task the agent
// was handed.
func (r wireRequest) taskPrompt() string {
	if len(r.Messages) == 0 {
		return ""
	}
	return r.Messages[len(r.Messages)-1].Content
}

// taskPrompts returns the task prompt of every received request.
func taskPrompts(requests []wireRequest) []string {
	prompts := make([]string, len(requests))
	for i, request := range requests {
		prompts[i] = request.taskPrompt()
	}
	return prompts
}

// fakeModel answers chat-completions requests from its script without
// leaving the process, and records every request it receives. While a gate
// is set the model lets no answer through until the test opens it, and it
// ignores the request context on purpose.
type fakeModel struct {
	name  string
	turns []modelTurn
	// gate holds answers back while it is closed. A test sets it before
	// the model can be called.
	gate     *hold
	mu       sync.Mutex
	requests []wireRequest
}

func newFakeModel(t *testing.T, name string, held bool, turns ...modelTurn) *fakeModel {
	t.Helper()
	require.NotEmpty(t, turns, "a fake model needs a script")
	m := &fakeModel{name: name, turns: turns}
	if held {
		m.gate = newHold()
	}
	// A forgotten release must still let the pool drain at cleanup.
	t.Cleanup(m.unblock)
	return m
}

// unblock lets every held answer of the model through. Safe more than once.
func (m *fakeModel) unblock() {
	if m.gate != nil {
		m.gate.unblock()
	}
}

// RoundTrip serves one request. The request is recorded when it arrives,
// so a test can see that a model was asked while its answer is still held.
func (m *fakeModel) RoundTrip(req *http.Request) (*http.Response, error) {
	body, err := io.ReadAll(req.Body)
	if err != nil {
		return nil, err
	}
	var parsed wireRequest
	if err := json.Unmarshal(body, &parsed); err != nil {
		return nil, fmt.Errorf("the fake model received a request it cannot decode: %w", err)
	}
	m.mu.Lock()
	index := min(len(m.requests), len(m.turns)-1)
	m.requests = append(m.requests, parsed)
	m.mu.Unlock()

	if gate := m.gate; gate != nil {
		gate.wait()
	}

	turn := m.turns[index]
	if turn.Answer != nil {
		turn = turn.Answer(parsed)
	}
	encoded, err := json.Marshal(chatCompletion(index, turn))
	if err != nil {
		return nil, err
	}
	return &http.Response{
		StatusCode:    http.StatusOK,
		Status:        "200 OK",
		Header:        http.Header{"Content-Type": []string{"application/json"}},
		Body:          io.NopCloser(bytes.NewReader(encoded)),
		ContentLength: int64(len(encoded)),
		Request:       req,
	}, nil
}

func (m *fakeModel) requestCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return len(m.requests)
}

func (m *fakeModel) received() []wireRequest {
	m.mu.Lock()
	defer m.mu.Unlock()
	return slices.Clone(m.requests)
}

// backend returns the backend this model serves. A backend can only be
// minted through the process-wide registry, so the model is registered,
// fetched, and withdrawn at once: no later purpose lookup can pick it up.
func (m *fakeModel) backend(t *testing.T) *core.Backend {
	t.Helper()
	llm, err := openai.New(
		openai.WithToken("test-token"),
		openai.WithModel("test-model"),
		openai.WithBaseURL("http://dreaming-test.invalid/v1"),
		openai.WithHTTPClient(&http.Client{Transport: m}),
	)
	require.NoError(t, err)
	registry := core.GetBackendRegistry()
	require.NoError(t, registry.RegisterBackend(m.name, config.ModelConfig{Name: m.name}, true, models.ModelPurposeChat, llm))
	backend, err := registry.GetBackend(m.name)
	require.NoError(t, err)
	require.NoError(t, registry.RemoveBackend(m.name))
	return backend
}

// chatCompletion is the chat-completions body carrying one scripted answer.
func chatCompletion(index int, turn modelTurn) map[string]any {
	message := map[string]any{"role": "assistant", "content": turn.Content}
	finish := "stop"
	if len(turn.ToolCalls) > 0 {
		finish = "tool_calls"
		calls := make([]map[string]any, 0, len(turn.ToolCalls))
		for i, call := range turn.ToolCalls {
			calls = append(calls, map[string]any{
				"id":       fmt.Sprintf("call_%d_%d", index+1, i+1),
				"type":     "function",
				"function": map[string]any{"name": call.Name, "arguments": call.Args},
			})
		}
		message["tool_calls"] = calls
	}
	return map[string]any{
		"id":      "chatcmpl-dreaming-verify",
		"object":  "chat.completion",
		"created": 1,
		"model":   "test-model",
		"choices": []any{map[string]any{"index": 0, "finish_reason": finish, "message": message}},
		"usage": map[string]any{
			"prompt_tokens":     10,
			"completion_tokens": 5,
			"total_tokens":      15,
		},
	}
}

// awaitRequests waits until the model has received at least n requests.
func awaitRequests(t *testing.T, m *fakeModel, n int) {
	t.Helper()
	require.Eventually(t, func() bool { return m.requestCount() >= n }, waitCeiling, pollInterval,
		"the model never received request %d", n)
}

// Backends

// backends answers a coordinator's and an adapter's backend lookups from
// registered fake backends only, so no run depends on the order the
// process-wide registry happens to iterate its map.
type backends struct {
	byName    map[string]*core.Backend
	byPurpose map[models.ModelPurpose]*core.Backend
}

func newBackends() *backends {
	return &backends{
		byName:    map[string]*core.Backend{},
		byPurpose: map[models.ModelPurpose]*core.Backend{},
	}
}

// add registers a model's backend under its name and as the only backend
// of the purpose.
func (b *backends) add(t *testing.T, m *fakeModel, purpose models.ModelPurpose) {
	t.Helper()
	backend := m.backend(t)
	b.byName[m.name] = backend
	b.byPurpose[purpose] = backend
}

func (b *backends) ResolveAgentBackend(opts core.AgentBackendOptions) (*core.Backend, error) {
	if backend, ok := b.byName[opts.ConfiguredName]; ok {
		return backend, nil
	}
	return b.GetBackendByPurpose(opts.FallbackPurpose)
}

func (b *backends) GetBackendByPurpose(purpose models.ModelPurpose) (*core.Backend, error) {
	if backend, ok := b.byPurpose[purpose]; ok {
		return backend, nil
	}
	return nil, fmt.Errorf("backend with purpose %s not found", purpose)
}

// Gate

// gateStub answers the blocked-chat precondition from a flag the test
// flips, and counts how often it was asked.
type gateStub struct {
	blocked atomic.Bool
	calls   atomic.Int64
}

func (g *gateStub) MutationsBlocked(int64) bool {
	g.calls.Add(1)
	return g.blocked.Load()
}

// Fake memory service

// seamCall is one call that reached the fake memory service.
type seamCall struct {
	seam    string
	chat    string
	detail  string
	outcome string
}

// tripletFunc is the engine front of add_triplet as a test supplies it.
type tripletFunc func(ctx context.Context, chatID int64, req memory.TripletRequest) (graphmemory.ScopedTripletResult, error)

// fakeMemory stands in for the memory service behind the graph tools: one
// object carrying every seam the nine tools consume, as the real service
// does. It records each seam call and models the dreaming mutations on
// state rather than on a script: an edge store that deletes idempotently
// and can report an unknown outcome, and an admission that accepts every
// episode unless armed to report an unknown commit outcome.
type fakeMemory struct {
	opCtx context.Context
	// tripletFn, when set, is the engine front add_triplet calls.
	tripletFn tripletFunc
	// admission, when set, holds every add_memory admission inside the seam.
	admission *hold
	// admissionFn, when set, is a synchronous downstream call the add_memory
	// admission makes before answering, modeling the generation call the
	// ingestion path submits to the shared pool. A non-nil error makes the
	// admission report a not-accepted result carrying that error.
	admissionFn func(ctx context.Context) error

	mu               sync.Mutex
	calls            []seamCall
	events           []string
	inside           map[string]int
	peak             map[string]int
	edges            map[string]bool
	unknownDeletes   map[string]bool
	submits          []memory.SubmitRequest
	unknownAdmission bool
}

func newFakeMemory() *fakeMemory {
	return &fakeMemory{
		opCtx:          context.Background(),
		inside:         map[string]int{},
		peak:           map[string]int{},
		edges:          map[string]bool{},
		unknownDeletes: map[string]bool{},
	}
}

// seedEdges makes the edges present in the store.
func (m *fakeMemory) seedEdges(edges ...string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	for _, edge := range edges {
		m.edges[edge] = true
	}
}

// armUnknownDelete makes the store apply the next deletion of the edge but
// report its result as unknown.
func (m *fakeMemory) armUnknownDelete(edge string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.unknownDeletes[edge] = true
}

// armUnknownAdmission makes the next add_memory admission report an
// unknown commit outcome.
func (m *fakeMemory) armUnknownAdmission() {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.unknownAdmission = true
}

// enter records that a seam was reached, with the trusted chat and the
// operation's key detail, and returns the call's index together with the
// function that records its exit.
func (m *fakeMemory) enter(seam, chat, detail string) (int, func()) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls = append(m.calls, seamCall{seam: seam, chat: chat, detail: detail})
	m.events = append(m.events, fmt.Sprintf("%s enter", seam))
	m.inside[seam]++
	m.peak[seam] = max(m.peak[seam], m.inside[seam])
	index := len(m.calls) - 1
	return index, func() {
		m.mu.Lock()
		defer m.mu.Unlock()
		m.events = append(m.events, fmt.Sprintf("%s exit", seam))
		m.inside[seam]--
	}
}

// callsNamed returns the recorded calls of one seam, in arrival order.
func (m *fakeMemory) callsNamed(seam string) []seamCall {
	m.mu.Lock()
	defer m.mu.Unlock()
	var calls []seamCall
	for _, call := range m.calls {
		if call.seam == seam {
			calls = append(calls, call)
		}
	}
	return calls
}

// eventsOf returns, in order, every entry and exit of one seam.
func (m *fakeMemory) eventsOf(seam string) []string {
	m.mu.Lock()
	defer m.mu.Unlock()
	var events []string
	for _, event := range m.events {
		if name, step, found := strings.Cut(event, " "); found && name == seam {
			events = append(events, step)
		}
	}
	return events
}

// peakOf returns the largest number of calls of one seam that were inside
// the service at the same time.
func (m *fakeMemory) peakOf(seam string) int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.peak[seam]
}

// submissions returns every add_memory admission the service received.
func (m *fakeMemory) submissions() []memory.SubmitRequest {
	m.mu.Lock()
	defer m.mu.Unlock()
	return slices.Clone(m.submits)
}

// mutationCount returns how many dreaming mutations reached the service.
func (m *fakeMemory) mutationCount() int {
	return len(m.callsNamed("add_memory")) + len(m.callsNamed("delete_entity_edge"))
}

// EpisodeSubmitter: the add_memory admission.
func (m *fakeMemory) Submit(ctx context.Context, req memory.SubmitRequest) memory.SubmitResult {
	index, exit := m.enter("add_memory", strconv.FormatInt(req.ChatID, 10), req.UUID)
	defer exit()
	m.mu.Lock()
	m.submits = append(m.submits, req)
	sequence := uint64(len(m.submits))
	unknown := m.unknownAdmission
	m.unknownAdmission = false
	m.mu.Unlock()
	if m.admission != nil {
		m.admission.wait()
	}
	if m.admissionFn != nil {
		if err := m.admissionFn(ctx); err != nil {
			m.setOutcome(index, "not accepted")
			return memory.SubmitResult{Outcome: memory.SubmitNotAccepted, UUID: req.UUID, Err: err}
		}
	}
	if unknown {
		m.setOutcome(index, "outcome unknown")
		return memory.SubmitResult{
			Outcome: memory.SubmitOutcomeUnknown,
			UUID:    req.UUID,
			Err:     errors.New("the journal transaction result could not be established"),
		}
	}
	m.setOutcome(index, "accepted")
	return memory.SubmitResult{Outcome: memory.SubmitAccepted, UUID: req.UUID, Sequence: sequence}
}

func (m *fakeMemory) setOutcome(index int, outcome string) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.calls[index].outcome = outcome
}

// EdgeDeleter: the delete_entity_edge seam. The answer comes from the edge
// store: a deletion that reaches the store is applied when the edge is
// present, and one armed to report an unknown outcome is applied as well,
// only its result cannot be established. A later deletion of the same edge
// therefore finds it gone.
func (m *fakeMemory) DeleteEntityEdge(_ context.Context, chatID int64, edgeUUID string) (int, error) {
	index, exit := m.enter("delete_entity_edge", strconv.FormatInt(chatID, 10), edgeUUID)
	defer exit()
	m.mu.Lock()
	present := m.edges[edgeUUID]
	unknown := m.unknownDeletes[edgeUUID]
	delete(m.unknownDeletes, edgeUUID)
	delete(m.edges, edgeUUID)
	m.calls[index].outcome = "deleted=0"
	if present {
		m.calls[index].outcome = "deleted=1"
	}
	if unknown {
		m.calls[index].outcome = "unknown outcome"
	}
	m.mu.Unlock()
	switch {
	case unknown:
		return 0, fmt.Errorf("%w: the delete statement was entered but its result could not be established", memory.ErrDeleteUnknownOutcome)
	case present:
		return 1, nil
	}
	return 0, nil
}

// TripletAdder: the add_triplet seam.
func (m *fakeMemory) AddTriplet(ctx context.Context, chatID int64, req memory.TripletRequest) (graphmemory.ScopedTripletResult, error) {
	_, exit := m.enter("add_triplet", strconv.FormatInt(chatID, 10), req.Fact)
	defer exit()
	if m.tripletFn != nil {
		return m.tripletFn(ctx, chatID, req)
	}
	edgeUUID := uuid.NewString()
	return graphmemory.ScopedTripletResult{
		Outcome:  graphmemory.OutcomeCompleted,
		EdgeUUID: edgeUUID,
		Edges:    []graphmodels.EntityEdge{{UUID: edgeUUID}},
	}, nil
}

// The read seams answer an empty result envelope.

const emptyResults = `{"results":[]}`

func (m *fakeMemory) SearchNodes(_ context.Context, group, query string) (string, error) {
	_, exit := m.enter("search_nodes", group, query)
	defer exit()
	return emptyResults, nil
}

func (m *fakeMemory) SearchMemoryFacts(_ context.Context, group, query string, _ *memory.FactSearchTemporal) (string, error) {
	_, exit := m.enter("search_memory_facts", group, query)
	defer exit()
	return emptyResults, nil
}

func (m *fakeMemory) ListEpisodes(_ context.Context, group string, _ *int, _ *memory.EpisodeWindow) (string, error) {
	_, exit := m.enter("get_episodes", group, "")
	defer exit()
	return emptyResults, nil
}

func (m *fakeMemory) GetEpisodeEntities(_ context.Context, chatID int64, episodeUUIDs []string) (graphmemory.EpisodeContents, error) {
	_, exit := m.enter("get_episode_entities", strconv.FormatInt(chatID, 10), strings.Join(episodeUUIDs, ","))
	defer exit()
	return graphmemory.EpisodeContents{}, nil
}

// The remaining mutation seams answer an applied no-op.

func (m *fakeMemory) DeleteEpisode(_ context.Context, chatID int64, episodeUUID string) (graphmemory.ScopedEpisodeRemovalResult, error) {
	_, exit := m.enter("delete_episode", strconv.FormatInt(chatID, 10), episodeUUID)
	defer exit()
	return graphmemory.ScopedEpisodeRemovalResult{SummaryRefresh: graphmemory.SummaryRefreshComplete}, nil
}

func (m *fakeMemory) DeleteEntityNode(_ context.Context, chatID int64, nodeUUID string) (int, error) {
	_, exit := m.enter("delete_entity_node", strconv.FormatInt(chatID, 10), nodeUUID)
	defer exit()
	return 0, nil
}

// ToolLifecycle: the read calls' drain admission.

func (m *fakeMemory) BeginCall() error { return nil }

func (m *fakeMemory) EndCall() {}

func (m *fakeMemory) OpContext() context.Context { return m.opCtx }

// Storage

func openChatRepo(t *testing.T) *bboltstor.Repository {
	t.Helper()
	repo, err := bboltstor.OpenOrCreateRepository(filepath.Join(t.TempDir(), "dreaming.db"), "contexts")
	require.NoError(t, err)
	t.Cleanup(repo.Close)
	return repo
}

// seedLiveTail stores messages in the chat's active context, so a run finds
// a live tail to summarize.
func seedLiveTail(t *testing.T, repo *bboltstor.Repository, texts ...string) {
	t.Helper()
	bucket, err := bboltstor.GetContextBucket(repo, strconv.FormatInt(runChatID, 10))
	require.NoError(t, err)
	messages := make([]models.Message, len(texts))
	for i, text := range texts {
		messages[i] = models.Message{
			Role:      "user",
			Username:  "speaker",
			Text:      text,
			Timestamp: "Mon, 23 Nov 2026 03:00:00 UTC",
		}
	}
	require.NoError(t, bucket.StoreMessages("", messages))
}

// plantInput writes one final buffer file with explicit content straight
// into the chat folder.
func plantInput(t *testing.T, chatDir, name, content string) {
	t.Helper()
	require.NoError(t, os.WriteFile(filepath.Join(chatDir, name), []byte(content), 0o644))
}

// diskState returns every entry of the chat folder with its bytes, so a
// test can compare the folder before and after a run. An entry that cannot
// be read is recorded with the reason instead of its bytes.
func diskState(t *testing.T, dir string) map[string]string {
	t.Helper()
	entries, err := os.ReadDir(dir)
	require.NoError(t, err)
	state := make(map[string]string, len(entries))
	for _, entry := range entries {
		data, err := os.ReadFile(filepath.Join(dir, entry.Name()))
		if err != nil {
			state[entry.Name()] = fmt.Sprintf("<unreadable: %v>", err)
			continue
		}
		state[entry.Name()] = string(data)
	}
	return state
}

// commitCompaction commits one compaction of the chat on storage of its
// own. It is the production path a buffer capture arrives through: the
// manager hands the committed summary to the capture callback between its
// merkle write and its archive step.
func commitCompaction(t *testing.T, capture ctxbuild.CaptureFunc, summary string) {
	t.Helper()
	repo := openChatRepo(t)
	seedLiveTail(t, repo, "a message the summary digest covers")
	manager := ctxbuild.New(repo,
		ctxbuild.WithCharacterName("TestBot"),
		ctxbuild.WithArchiveDir(t.TempDir()),
		ctxbuild.WithCompactionCapture(capture),
	)
	plan, err := manager.PrepareCompaction(t.Context(), runChatID, 75)
	require.NoError(t, err)
	require.NoError(t, manager.CommitCompaction(t.Context(), runChatID, summary, plan))
}

// Run environment

// runOptions tunes one harness environment; zero values select the defaults.
type runOptions struct {
	// runTimeout is the dreaming run_timeout; empty selects the 2h default.
	runTimeout string
	// poolWorkers and poolQueue size the real pool; zero selects 2 and 2.
	poolWorkers int
	poolQueue   int
	// inputs are the final buffer files present before the run.
	inputs []diskInput
	// tailTexts are the live tail messages; none leaves the tail empty.
	tailTexts []string
	// summarizer and graph replace the models' default scripts.
	summarizer []modelTurn
	graph      []modelTurn
	// holdSummarizer and holdGraph keep the model's answers back until the
	// test releases them.
	holdSummarizer bool
	holdGraph      bool
	// dreamingJob configures a dreaming job for the chat, which is what
	// lets a compaction capture for it.
	dreamingJob bool
}

type runEnv struct {
	logs       *observer.ObservedLogs
	pool       *agentpool.AgentPool
	repo       *bboltstor.Repository
	buffer     *dreaming.Buffer
	chatDir    string
	seams      *fakeMemory
	gate       *gateStub
	summarizer *fakeModel
	graph      *fakeModel
	backends   *backends
	executor   *tools.ToolExecutor
	defs       *agents.AgentLoader
	runTimeout string
	coord      *dreaming.Coordinator
}

func newRunEnv(t *testing.T, o runOptions) *runEnv {
	t.Helper()
	logs := captureLogs(t)
	chats := []int64(nil)
	if o.dreamingJob {
		chats = []int64{runChatID}
	}
	installTestConfig(t, chats...)

	// Created before anything that can hold one of its tasks, so the pool
	// drains last: every holder is released by an earlier cleanup.
	pool := agentpool.New(
		agentpool.WithNonBlocking(true),
		agentpool.WithMaxWorkers(cmp.Or(o.poolWorkers, 2)),
		agentpool.WithQueueSize(cmp.Or(o.poolQueue, 2)),
	)
	t.Cleanup(pool.StopAndWait)

	repo := openChatRepo(t)
	if len(o.tailTexts) > 0 {
		seedLiveTail(t, repo, o.tailTexts...)
	}
	root := t.TempDir()
	chatDir := filepath.Join(root, strconv.FormatInt(runChatID, 10))
	require.NoError(t, os.MkdirAll(chatDir, 0o755))
	for _, input := range o.inputs {
		plantInput(t, chatDir, input.name, input.content)
	}

	summarizerTurns, graphTurns := defaultSummarizerTurns, defaultGraphTurns
	if o.summarizer != nil {
		summarizerTurns = o.summarizer
	}
	if o.graph != nil {
		graphTurns = o.graph
	}
	summarizer := newFakeModel(t, "dreaming-verify-summarization", o.holdSummarizer, summarizerTurns...)
	graph := newFakeModel(t, "dreaming-verify-graph", o.holdGraph, graphTurns...)
	backends := newBackends()
	backends.add(t, summarizer, models.ModelPurposeSummarization)
	backends.add(t, graph, models.ModelPurposeChat)

	seams := newFakeMemory()
	e := &runEnv{
		logs:       logs,
		pool:       pool,
		repo:       repo,
		buffer:     dreaming.NewBuffer(root),
		chatDir:    chatDir,
		seams:      seams,
		gate:       &gateStub{},
		summarizer: summarizer,
		graph:      graph,
		backends:   backends,
		executor:   newGraphExecutor(t, seams),
		defs:       shippedDefinitions(t),
		runTimeout: cmp.Or(o.runTimeout, "2h"),
	}
	e.coord = e.coordinator(e.buffer, e.gate)
	return e
}

// coordinator builds a run coordinator over the environment's pool,
// repository, models, and tool executor. A test passes a replaced buffer or
// gate, or calls this again to stand for a restarted process.
func (e *runEnv) coordinator(buffer dreaming.BufferStore, gate dreaming.MutationGate) *dreaming.Coordinator {
	return dreaming.NewCoordinator(dreaming.CoordinatorDeps{
		Config: &config.DreamingConfig{
			RunTimeout: e.runTimeout,
			Model:      e.graph.name,
			Jobs:       []config.DreamingJobConfig{{ChatID: strconv.FormatInt(runChatID, 10)}},
		},
		Buffer:           buffer,
		Pool:             e.pool,
		Gate:             gate,
		Registry:         e.backends,
		AgentDefinitions: e.defs,
		AgentBackends:    e.backends,
		Repo:             e.repo,
		Executor:         e.executor,
		Lifecycle:        context.Background(),
		PoolTaskTimeout:  30 * time.Minute,
	})
}

// shippedDefinitions loads the two shipped dreaming agent definitions
// through an independent loader bound to the repository's agents directory.
func shippedDefinitions(t *testing.T) *agents.AgentLoader {
	t.Helper()
	loader := agents.NewAgentLoader(filepath.Join("..", "..", "..", "agents"))
	require.NoError(t, loader.Scan())
	return loader
}

// newGraphExecutor builds the real tool executor and registers the nine
// real graph tools over the fake memory service. sequentialthinking is one
// of the executor's own tools, so the dreaming allowlist composes completely.
func newGraphExecutor(t *testing.T, seams *fakeMemory) *tools.ToolExecutor {
	t.Helper()
	executor, err := tools.NewToolExecutor(openChatRepo(t))
	require.NoError(t, err)
	// The executor construction started the orchestrator sweeper; stop it
	// so the test leaves no goroutine behind.
	agentTool, err := tools.GetLangChainToolRegistry().GetTool("agent")
	require.NoError(t, err)
	stoppable, ok := agentTool.(interface{ Stop() })
	require.True(t, ok, "the agent tool must expose the sweeper's Stop")
	t.Cleanup(stoppable.Stop)

	deps := graphtools.Deps{
		Submitter:           seams,
		Lifecycle:           seams,
		NodeSearcher:        seams,
		FactSearcher:        seams,
		EpisodeLister:       seams,
		EdgeDeleter:         seams,
		NodeDeleter:         seams,
		EpisodeEntityReader: seams,
		EpisodeDeleter:      seams,
		TripletAdder:        seams,
		ResultCaps:          graphtools.ResultCaps{NodeCap: 10, FactsCap: 10, ResultBudgetBytes: 65536},
		Limits: config.GraphMemoryToolLimitsConfig{
			MaxRawArgsBytes:           65536,
			MaxNameBytes:              256,
			MaxTextBytes:              32768,
			MaxSourceDescriptionBytes: 2048,
			MaxQueryBytes:             1024,
		},
		EpisodeLimits: graphtools.EpisodeLimits{Default: 10, Max: 50},
	}
	require.NoError(t, graphtools.RegisterTools(func(tool graphtools.Tool) error { return executor.RegisterTool(tool) }, deps))
	t.Cleanup(func() {
		for _, name := range graphtools.ToolNames() {
			_ = executor.RemoveTool(name)
		}
	})
	return executor
}

// Occurrences

// occurrence is what one RunDreaming call did.
type occurrence struct {
	status   models.RunStatus
	admitted bool
}

// start runs one occurrence on its own goroutine and delivers its terminal
// status.
func (e *runEnv) start(t *testing.T, coord *dreaming.Coordinator) chan models.RunStatus {
	t.Helper()
	done := make(chan models.RunStatus, 1)
	go func() { done <- coord.RunDreaming(t.Context(), runChatID, runJobName) }()
	return done
}

// awaitStatus returns the status of a started occurrence, failing the test
// instead of hanging when the run does not return.
func awaitStatus(t *testing.T, done chan models.RunStatus) models.RunStatus {
	t.Helper()
	select {
	case status := <-done:
		return status
	case <-time.After(waitCeiling):
		t.Fatal("the dreaming run did not return")
		return models.StatusFailed
	}
}

// run drives one occurrence of the coordinator to its terminal status and
// reports whether the guard admitted it.
func (e *runEnv) run(t *testing.T, coord *dreaming.Coordinator) occurrence {
	t.Helper()
	before := countWith(e.logs, "dreaming run admitted")
	status := awaitStatus(t, e.start(t, coord))
	return occurrence{status: status, admitted: countWith(e.logs, "dreaming run admitted") > before}
}

// awaitReleased waits until the guard of the chat was released.
func (e *runEnv) awaitReleased(t *testing.T) {
	t.Helper()
	require.Eventually(t, func() bool { return countWith(e.logs, "ownership released") > 0 },
		waitCeiling, pollInterval, "the guard was never released")
}

// The replay case

// crashBuffer stands for a process that dies between its last graph write
// and the purge: the first deletion it is asked for panics, which unwinds
// the whole run the way a crash discards it, while everything on disk stays
// as it was.
type crashBuffer struct {
	dreaming.BufferStore
}

func (b *crashBuffer) Delete(int64, []string) []dreaming.DeleteOutcome {
	panic(errCrashBeforePurge)
}

// crashOutcome is what a run delivered to its caller, together with the
// value it panicked with when it did.
type crashOutcome struct {
	status   models.RunStatus
	panicked any
}

// runRecovering drives one occurrence and reports the value it panicked
// with, standing for a process that died inside the run.
func runRecovering(t *testing.T, coord *dreaming.Coordinator) crashOutcome {
	t.Helper()
	done := make(chan crashOutcome, 1)
	go func() {
		var outcome crashOutcome
		defer func() {
			outcome.panicked = recover()
			done <- outcome
		}()
		outcome.status = coord.RunDreaming(t.Context(), runChatID, runJobName)
	}()
	select {
	case outcome := <-done:
		return outcome
	case <-time.After(waitCeiling):
		t.Fatal("the dreaming run did not return")
		return crashOutcome{}
	}
}

// TestAtLeastOnceReplayNoBlindMutationReplay simulates a process that dies
// after its graph writes and before its purge, and checks what a restarted
// process does with the buffer it finds. It reprocesses the same inputs
// through the normal agent flow, and nothing below the agent replays a
// mutation on its own: every mutation call is one the graph agent's own
// model issued.
func TestAtLeastOnceReplayNoBlindMutationReplay(t *testing.T) {
	const (
		edge    = "123e4567-e89b-12d3-a456-426614174000"
		addFact = `{"name":"Alice at Acme","text":"Alice works at Acme"}`
	)
	// The graph agent deletes one edge and adds one fact, then reports. The
	// restarted run's agent is handed the same statements and does the same
	// again.
	apply := modelTurn{ToolCalls: []modelCall{
		{Name: "delete_entity_edge", Args: fmt.Sprintf(`{"edge_uuid":%q}`, edge)},
		{Name: "add_memory", Args: addFact},
	}}
	report := modelTurn{Content: "OUTCOME SUMMARY\nadded: 1\ndeleted: 1"}
	env := newRunEnv(t, runOptions{
		inputs: []diskInput{{name: "100-compaction.md", content: "Alice works at Acme"}},
		graph:  []modelTurn{apply, report, apply, report},
	})
	env.seams.seedEdges(edge)
	retained := diskState(t, env.chatDir)
	modelIssued := 2 * len(apply.ToolCalls)

	// The first process dies at its first purge step, after its graph pass.
	crashing := env.coordinator(&crashBuffer{BufferStore: env.buffer}, env.gate)
	outcome := runRecovering(t, crashing)

	recovered, ok := outcome.panicked.(error)
	require.True(t, ok, "the run must die inside the purge, got panic value %#v", outcome.panicked)
	require.ErrorIs(t, recovered, errCrashBeforePurge)
	deletes := env.seams.callsNamed("delete_entity_edge")
	require.Len(t, deletes, 1, "the graph writes happened before the crash")
	assert.Equal(t, "deleted=1", deletes[0].outcome)
	require.Len(t, env.seams.submissions(), 1)
	assert.Equal(t, 1, countWith(env.logs, "outcome summary logged verbatim"), "the graph pass had finished when the process died")
	assert.Zero(t, purgeCount(env.logs), "the crash came before any purge")
	assert.Equal(t, retained, diskState(t, env.chatDir), "the buffer is retained byte for byte")
	assert.Equal(t, modelIssued/2, env.seams.mutationCount(), "nothing below the agent replays a mutation after the crash")

	// The restarted process: a new coordinator with a free guard, over the
	// same buffer, pool, and memory service.
	restarted := env.coordinator(env.buffer, env.gate)
	// The restarted run's graph agent is held at its first model call: by
	// then the coordinator has read, selected, and consolidated, and the
	// graph task is running without a tool call issued yet.
	env.graph.gate = newHold()
	t.Cleanup(env.graph.unblock)
	admittedBefore := countWith(env.logs, "dreaming run admitted")
	second := env.start(t, restarted)
	awaitRequests(t, env.graph, 3)
	assert.Equal(t, 1, countWith(env.logs, "dreaming run admitted")-admittedBefore,
		"a restarted process starts with a free guard")
	assert.Equal(t, modelIssued/2, env.seams.mutationCount(),
		"no coordinator-initiated mutation replay: the restarted run reaches its graph agent without replaying the crashed run's writes")

	awaitRequests(t, env.summarizer, 2)
	prompts := taskPrompts(env.summarizer.received())
	require.Len(t, prompts, 2)
	assert.Equal(t, prompts[0], prompts[1], "the re-run is handed the same inputs as the crashed run")

	env.graph.unblock()
	assert.Equal(t, models.StatusCompleted, awaitStatus(t, second), "the restarted run completes")
	deletes = env.seams.callsNamed("delete_entity_edge")
	require.Len(t, deletes, 2, "the re-run deletes once more and never beyond that")
	assert.Equal(t, []string{"deleted=1", "deleted=0"}, outcomesOf(deletes),
		"the repeated deletion is idempotent: the edge is already gone")
	submits := env.seams.submissions()
	require.Len(t, submits, 2)
	assert.NotEqual(t, submits[0].UUID, submits[1].UUID,
		"a resubmission uses a fresh UUID; the engine's dedupe may absorb the duplicate, which is not guaranteed and is not claimed here")
	assert.Equal(t, modelIssued, env.seams.mutationCount(),
		"every mutation call is one the graph agent's own model issued: the coordinator replayed nothing")
	assert.Empty(t, diskState(t, env.chatDir), "the completed re-run purges the reprocessed input")
}

// outcomesOf returns the recorded outcome of each call.
func outcomesOf(calls []seamCall) []string {
	outcomes := make([]string, len(calls))
	for i, call := range calls {
		outcomes[i] = call.outcome
	}
	return outcomes
}

// failingBuffer fails the deletion of a named file a set number of times
// without touching the disk, the way a storage error does. One run uses it
// at a time.
type failingBuffer struct {
	dreaming.BufferStore
	failures map[string]int
}

func (b *failingBuffer) Delete(chatID int64, filenames []string) []dreaming.DeleteOutcome {
	outcomes := make([]dreaming.DeleteOutcome, 0, len(filenames))
	for _, name := range filenames {
		if b.failures[name] > 0 {
			b.failures[name]--
			outcomes = append(outcomes, dreaming.DeleteOutcome{Filename: name, Err: errors.New("injected storage error")})
			continue
		}
		outcomes = append(outcomes, b.BufferStore.Delete(chatID, []string{name})...)
	}
	return outcomes
}

// TestLifecycleFaultsCapturePurgeArrivalDeadline injects the lifecycle
// faults the edge-case table names and checks the invariant each one must
// keep: a capture failure is non-fatal, a purge failure leaves its file for
// the next run, an arrival during a run survives the purge, and the run
// deadline fails every in-flight task cooperatively while the guard stays
// held until the orphan finishes.
func TestLifecycleFaultsCapturePurgeArrivalDeadline(t *testing.T) {
	input := diskInput{name: "100-compaction.md", content: "Alice works at Acme"}

	t.Run("a capture that fails mid-run is non-fatal", func(t *testing.T) {
		const absent = "a summary whose capture must leave nothing behind"
		env := newRunEnv(t, runOptions{
			dreamingJob: true,
			holdGraph:   true,
			inputs:      []diskInput{input},
		})
		done := env.start(t, env.coord)
		awaitRequests(t, env.graph, 1) // the run is inside its graph pass

		// The chat folder becomes a symlink to its real directory, so the
		// test can make the folder unreachable for one capture without
		// touching the run's files. Publication then fails before it creates
		// anything, for every user alike.
		realDir := filepath.Join(t.TempDir(), "chat")
		movedDir := fmt.Sprintf("%s-moved", realDir)
		require.NoError(t, os.Rename(env.chatDir, realDir))
		require.NoError(t, os.Symlink(realDir, env.chatDir))
		restore := func() { _ = os.Rename(movedDir, realDir) }
		t.Cleanup(restore)

		require.NoError(t, os.Rename(realDir, movedDir))
		commitCompaction(t, env.buffer.CaptureFunc(), absent)
		restore()

		fields := loggedFields(t, env.logs, zapcore.WarnLevel, "dreaming buffer publication failed")
		assert.Equal(t, int64(runChatID), fields["chatID"], "the capture failure is logged as a typed-field warning")
		assert.Equal(t, "compaction", fields["kind"])
		assert.Equal(t, 1, countWith(env.logs, "coverage loss"), "the compaction side reports the capture as a coverage loss")

		env.graph.unblock()
		assert.Equal(t, models.StatusCompleted, awaitStatus(t, done), "a failed capture never fails the run in flight")
		assert.Empty(t, diskState(t, env.chatDir),
			"the run purged its input, and the failed capture left nothing behind: no final file and no temporary")
	})

	t.Run("a purge failure is logged and the file stays for the next run", func(t *testing.T) {
		const older, newer = "100-compaction.md", "200-compaction.md"
		env := newRunEnv(t, runOptions{
			inputs:     []diskInput{{name: older, content: "first fact"}, {name: newer, content: "second fact"}},
			summarizer: []modelTurn{{Content: consolidatedSample}, {Content: consolidatedSample}},
		})
		// Storage fails the deletion of the newer file once.
		coordinator := env.coordinator(&failingBuffer{
			BufferStore: env.buffer,
			failures:    map[string]int{newer: 1},
		}, env.gate)

		first := env.run(t, coordinator)
		assert.Equal(t, models.StatusCompleted, first.status, "a purge failure is never fatal to the run")

		fields := loggedFields(t, env.logs, zapcore.WarnLevel, "dreaming purge failed")
		assert.Equal(t, newer, fields["file"])
		assert.Contains(t, loggedErrorText(t, fields), "injected storage error")
		summary := loggedFields(t, env.logs, zapcore.InfoLevel, "dreaming snapshot purge finished")
		assert.Equal(t, int64(2), summary["snapshot_files"])
		assert.Equal(t, int64(1), summary["purged_files"])
		assert.Equal(t, int64(1), summary["failed_files"])
		assert.Equal(t, map[string]string{newer: "second fact"}, diskState(t, env.chatDir),
			"the file whose deletion failed stays, byte for byte")

		// The next run recomputes from what is still there: there is no
		// separate recovery.
		second := env.run(t, env.coordinator(env.buffer, env.gate))
		assert.True(t, second.admitted, "a run that completed releases the chat")
		assert.Equal(t, models.StatusCompleted, second.status)
		prompts := taskPrompts(env.summarizer.received())
		require.Len(t, prompts, 2)
		assert.Contains(t, prompts[1], "second fact", "the file the failed purge left is processed by the next run")
		assert.NotContains(t, prompts[1], "first fact", "the file the first run purged is not processed twice")
		assert.Empty(t, diskState(t, env.chatDir))
	})

	t.Run("a capture during the run survives the purge", func(t *testing.T) {
		const arrival = "a summary captured while the run was in flight"
		env := newRunEnv(t, runOptions{
			dreamingJob: true,
			holdGraph:   true,
			inputs:      []diskInput{input},
		})
		done := env.start(t, env.coord)
		awaitRequests(t, env.graph, 1) // the run is inside its graph pass, after its snapshot was frozen

		commitCompaction(t, env.buffer.CaptureFunc(), arrival)

		env.graph.unblock()
		assert.Equal(t, models.StatusCompleted, awaitStatus(t, done))
		assert.Equal(t, []string{arrival}, slices.Sorted(maps.Values(diskState(t, env.chatDir))),
			"the purge removed the snapshot and nothing else: the arrival is the only file left, untouched")

		// The arrival is eligible for the next run, which processes it and
		// purges it.
		second := env.run(t, env.coord)
		assert.Equal(t, models.StatusCompleted, second.status)
		prompts := taskPrompts(env.summarizer.received())
		require.Len(t, prompts, 2)
		assert.Contains(t, prompts[1], arrival)
		assert.Empty(t, diskState(t, env.chatDir))
	})

	t.Run("the deadline fails each in-flight task and holds the guard", func(t *testing.T) {
		const (
			tailSummary = "the live tail, summarized"
			finalAnswer = "OUTCOME SUMMARY\nadded: 0"
		)
		states := []struct {
			name    string
			options runOptions
			// model is the model that holds the state's in-flight task.
			model func(*runEnv) *fakeModel
			// failed is the run's failure line and stage the task logs.
			failed string
			stage  string
		}{
			{
				name: "the tail summarization",
				options: runOptions{
					tailTexts:      []string{"a live message"},
					holdSummarizer: true,
					summarizer: []modelTurn{
						{Content: tailSummary},
						{Content: tailSummary},
						{Content: consolidatedSample},
					},
				},
				model:  func(e *runEnv) *fakeModel { return e.summarizer },
				failed: "tail summarization did not complete",
				stage:  "tail",
			},
			{
				name: "the consolidator",
				options: runOptions{
					holdSummarizer: true,
					summarizer:     []modelTurn{{Content: consolidatedSample}, {Content: consolidatedSample}},
				},
				model:  func(e *runEnv) *fakeModel { return e.summarizer },
				failed: "the consolidator task did not complete",
				stage:  "consolidator",
			},
			{
				name: "the graph agent",
				options: runOptions{
					holdGraph: true,
					graph:     []modelTurn{{Content: finalAnswer}, {Content: finalAnswer}},
				},
				model:  func(e *runEnv) *fakeModel { return e.graph },
				failed: "the graph task did not complete",
				stage:  "graph",
			},
		}
		for _, state := range states {
			t.Run(state.name, func(t *testing.T) {
				state.options.runTimeout = "2s"
				state.options.inputs = []diskInput{input}
				env := newRunEnv(t, state.options)
				retained := diskState(t, env.chatDir)

				started := time.Now()
				first := env.run(t, env.coord)
				elapsed := time.Since(started)

				assert.True(t, first.admitted)
				assert.Equal(t, models.StatusFailed, first.status)
				assert.GreaterOrEqual(t, elapsed, 2*time.Second)
				assert.Less(t, elapsed, 10*time.Second,
					"the deadline is cooperative: the run gives up waiting instead of following its task")
				awaitRequests(t, state.model(env), 1) // the task was in flight when the deadline fired

				fields := loggedFields(t, env.logs, zapcore.ErrorLevel, state.failed)
				assert.Equal(t, state.stage, fields["stage"])
				assert.Contains(t, loggedErrorText(t, fields), "run deadline expired")
				assert.Equal(t, retained, diskState(t, env.chatDir), "a run ended by its deadline retains its input")
				assert.Zero(t, purgeCount(env.logs), "no purge follows a failed run")

				// The deadline alone does not release the guard, and the run
				// says so. The hold is unbounded while the orphan ignores
				// cancellation: process restart is the named recovery, and
				// the retained buffer is exactly what a restarted process
				// finds.
				held := loggedFields(t, env.logs, zapcore.WarnLevel, "restarting the process is the named recovery")
				assert.Equal(t, int64(1), held["in_flight_tasks"], "the orphaned task is still in flight when the run reports")
				assert.Equal(t, int64(runChatID), held["chat_id"])
				assert.Zero(t, countWith(env.logs, "ownership released"), "the deadline alone does not release the guard")

				// In this process the orphan is allowed to finish, and only its
				// observed completion releases the guard.
				state.model(env).unblock()
				env.awaitReleased(t)
				released := loggedFields(t, env.logs, zapcore.InfoLevel, "ownership released")
				assert.Equal(t, int64(runChatID), released["chat_id"])
				assert.Equal(t, runJobName, released["job_name"])

				next := env.run(t, env.coord)
				assert.True(t, next.admitted, "after the release the next occurrence is admitted again")
				assert.Equal(t, models.StatusCompleted, next.status)
				assert.Empty(t, diskState(t, env.chatDir))
			})
		}
	})
}
