package dreaming

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.etcd.io/bbolt"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

const (
	testChatID  = int64(424242)
	testJobName = "dreaming:424242"
)

// fakePool records submissions and lets the test fire each task's
// completion callback on demand; no agent ever executes. A non-nil
// submitErr simulates the pool rejecting the task (queue full, stopped).
type fakePool struct {
	mu        sync.Mutex
	tasks     []*agentpool.AgentTask
	submitted chan struct{}
	submitErr error
}

func newFakePool(submitErr error) *fakePool {
	return &fakePool{submitted: make(chan struct{}, 32), submitErr: submitErr}
}

func (p *fakePool) Submit(_ context.Context, task *agentpool.AgentTask) error {
	p.mu.Lock()
	if p.submitErr != nil {
		err := p.submitErr
		p.mu.Unlock()
		return err
	}
	p.tasks = append(p.tasks, task)
	p.mu.Unlock()
	p.submitted <- struct{}{}
	return nil
}

func (p *fakePool) count() int {
	p.mu.Lock()
	defer p.mu.Unlock()
	return len(p.tasks)
}

func (p *fakePool) awaitSubmission(t *testing.T) *agentpool.AgentTask {
	t.Helper()
	select {
	case <-p.submitted:
	case <-time.After(10 * time.Second):
		t.Fatal("timed out waiting for a pool submission")
	}
	p.mu.Lock()
	defer p.mu.Unlock()
	if len(p.tasks) == 0 {
		t.Fatal("submission signal arrived without a recorded task")
	}
	return p.tasks[len(p.tasks)-1]
}

func (p *fakePool) fireIndex(i int, result *agentpool.AgentResult) {
	p.mu.Lock()
	task := p.tasks[i]
	p.mu.Unlock()
	task.OnComplete(result)
}

type publishedFile struct {
	kind    Kind
	content string
}

// fakeBuffer records every interaction so tests can prove the buffer was
// listed, published to, or left completely untouched. Every listed file
// classifies as one valid input, and a deleted file leaves the listing. A
// non-nil publishErr simulates the tail write failing on disk.
type fakeBuffer struct {
	mu         sync.Mutex
	files      []File
	published  []publishedFile
	calls      []string
	publishErr error
}

func (b *fakeBuffer) ListFinal(_ int64) ([]File, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.calls = append(b.calls, "list")
	return slices.Clone(b.files), nil
}

func (b *fakeBuffer) Publish(_ int64, kind Kind, content string) (string, error) {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.calls = append(b.calls, fmt.Sprintf("publish:%s", kind))
	if b.publishErr != nil {
		return "", b.publishErr
	}
	b.published = append(b.published, publishedFile{kind: kind, content: content})
	capturedAt := time.Now().UnixNano()
	name := fmt.Sprintf("%d-%s.md", capturedAt, kind)
	b.files = append(b.files, File{Name: name, CapturedAt: capturedAt, Kind: kind})
	return name, nil
}

func (b *fakeBuffer) Classify(_ int64, filenames []string) []Validity {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.calls = append(b.calls, "classify")
	results := make([]Validity, 0, len(filenames))
	for _, name := range filenames {
		results = append(results, Validity{Filename: name, Valid: true, Content: "buffered fact"})
	}
	return results
}

func (b *fakeBuffer) Delete(_ int64, filenames []string) []DeleteOutcome {
	b.mu.Lock()
	defer b.mu.Unlock()
	b.calls = append(b.calls, "delete")
	outcomes := make([]DeleteOutcome, 0, len(filenames))
	for _, name := range filenames {
		b.files = slices.DeleteFunc(b.files, func(f File) bool { return f.Name == name })
		outcomes = append(outcomes, DeleteOutcome{Filename: name})
	}
	return outcomes
}

func (b *fakeBuffer) publishCount() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return len(b.published)
}

func (b *fakeBuffer) fileCount() int {
	b.mu.Lock()
	defer b.mu.Unlock()
	return len(b.files)
}

func (b *fakeBuffer) recordedCalls() []string {
	b.mu.Lock()
	defer b.mu.Unlock()
	return slices.Clone(b.calls)
}

type fakeGate struct {
	mu      sync.Mutex
	blocked bool
	calls   int
	// blockFromCall, when positive, is the first call that reports the chat
	// blocked; every call before it reports the chat unblocked.
	blockFromCall int
}

func (g *fakeGate) MutationsBlocked(_ int64) bool {
	g.mu.Lock()
	defer g.mu.Unlock()
	g.calls++
	return g.blocked || (g.blockFromCall > 0 && g.calls >= g.blockFromCall)
}

func (g *fakeGate) callCount() int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return g.calls
}

// captureLogs swaps the shared logging singleton's underlying zap logger
// for an observer-backed one; restored on cleanup. It must run before the
// coordinator is constructed, because the coordinator derives its logger
// from the singleton at construction time.
func captureLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	obsCore, logs := observer.New(zapcore.DebugLevel)
	global := logging.GetLogger()
	orig := global.SugaredLogger
	global.SugaredLogger = zap.New(obsCore).Sugar()
	t.Cleanup(func() { global.SugaredLogger = orig })
	return logs
}

func findMessages(logs *observer.ObservedLogs, substr string) []string {
	var found []string
	for _, entry := range logs.All() {
		if strings.Contains(entry.Message, substr) {
			found = append(found, entry.Message)
		}
	}
	return found
}

func newTestRepo(t *testing.T) *bboltstor.Repository {
	t.Helper()
	db, err := bbolt.Open(filepath.Join(t.TempDir(), "data.db"), 0o600, nil)
	require.NoError(t, err)
	repo := bboltstor.NewRepository(db)
	t.Cleanup(repo.Close)
	return repo
}

func seedTailMessages(t *testing.T, repo *bboltstor.Repository, chatID int64, texts ...string) {
	t.Helper()
	bucket, err := bboltstor.GetContextBucket(repo, strconv.FormatInt(chatID, 10))
	require.NoError(t, err)
	msgs := make([]models.Message, len(texts))
	for i, text := range texts {
		msgs[i] = models.Message{
			Role:      "user",
			Username:  fmt.Sprintf("speaker%d", i+1),
			Text:      text,
			Timestamp: "Mon, 23 Nov 2026 03:00:00 UTC",
		}
	}
	require.NoError(t, bucket.StoreMessages("", msgs))
}

// newTestBackendRegistry installs one summarization-purpose backend whose
// LLM client is never dialed: the fake pool records the constructed task
// instead of executing it, so no real model call can happen.
func newTestBackendRegistry(t *testing.T) *core.BackendRegistry {
	t.Helper()
	llm, err := openai.New(
		openai.WithModel("test-model"),
		openai.WithToken("test-key"),
		openai.WithBaseURL("http://127.0.0.1:1"),
	)
	require.NoError(t, err)
	registry := core.GetBackendRegistry()
	require.NoError(t, registry.RegisterBackend(
		"dreaming-test-summarization",
		config.ModelConfig{Name: "dreaming-test-summarization"},
		true,
		models.ModelPurposeSummarization,
		llm,
	))
	// The registry is process-global and shared with later tests in this
	// package; leaving this dead-URL backend behind would win their
	// purpose lookups nondeterministically. One test may build several
	// harnesses, so the removal tolerates an already-removed name.
	t.Cleanup(func() {
		if _, getErr := registry.GetBackend("dreaming-test-summarization"); getErr == nil {
			assert.NoError(t, registry.RemoveBackend("dreaming-test-summarization"))
		}
	})
	return registry
}

type harnessOptions struct {
	runTimeout string
	blocked    bool
	// blockFromCall hands the gate a first blocked call; see fakeGate.
	blockFromCall int
	bufferFiles   int
	// buffer replaces the recording fake with a real store, for the tests
	// that need files on disk.
	buffer          BufferStore
	wordBudget      int
	tailTexts       []string
	poolTaskTimeout time.Duration
	publishErr      error
	poolSubmitErr   error
	nilGate         bool
	// agentPasses lets a run cross the two agent passes after window
	// selection: it loads the shipped agent definitions, advertises the
	// allowlisted tools from the envelope executor, and runs the graph agent
	// on the package's test backend. Without it a run fails at the
	// consolidator, where no definition can be loaded.
	agentPasses bool
}

type harness struct {
	logs  *observer.ObservedLogs
	pool  *fakePool
	buf   *fakeBuffer
	gate  *fakeGate
	repo  *bboltstor.Repository
	coord *Coordinator
}

func newHarness(t *testing.T, o harnessOptions) *harness {
	t.Helper()
	if o.runTimeout == "" {
		o.runTimeout = "2h"
	}
	if o.poolTaskTimeout == 0 {
		o.poolTaskTimeout = 30 * time.Minute
	}
	logs := captureLogs(t)
	repo := newTestRepo(t)
	if len(o.tailTexts) > 0 {
		seedTailMessages(t, repo, testChatID, o.tailTexts...)
	}
	buf := &fakeBuffer{publishErr: o.publishErr}
	for i := range o.bufferFiles {
		capturedAt := int64(i+1) * 1000
		buf.files = append(buf.files, File{
			Name:       fmt.Sprintf("%d-compaction.md", capturedAt),
			CapturedAt: capturedAt,
			Kind:       KindCompaction,
		})
	}
	pool := newFakePool(o.poolSubmitErr)
	var store BufferStore = buf
	if o.buffer != nil {
		store = o.buffer
	}
	// gateImpl stays typed so tests can read the gate's call count; the
	// dependency itself is the interface, and a nil-gate harness leaves
	// both nil (never a typed-nil inside the interface).
	var gateImpl *fakeGate
	if !o.nilGate {
		gateImpl = &fakeGate{blocked: o.blocked, blockFromCall: o.blockFromCall}
	}
	var gate MutationGate
	if gateImpl != nil {
		gate = gateImpl
	}
	executor := &tools.ToolExecutor{}
	cfg := &config.DreamingConfig{
		RunTimeout: o.runTimeout,
		WordBudget: o.wordBudget,
		Jobs:       []config.DreamingJobConfig{{ChatID: strconv.FormatInt(testChatID, 10)}},
	}
	var defs agentDefinitions
	if o.agentPasses {
		// The envelope executor also installs the global configuration the
		// agent passes read through their context manager.
		executor = newEnvelopeExecutor(t)
		defs = shippedDefinitions(t)
		cfg.Model = fakePoolBackend
	}
	coord := NewCoordinator(CoordinatorDeps{
		Config:           cfg,
		Buffer:           store,
		Pool:             pool,
		Gate:             gate,
		Registry:         newTestBackendRegistry(t),
		AgentDefinitions: defs,
		Repo:             repo,
		Executor:         executor,
		Lifecycle:        context.Background(),
		PoolTaskTimeout:  o.poolTaskTimeout,
	})
	return &harness{logs: logs, pool: pool, buf: buf, gate: gateImpl, repo: repo, coord: coord}
}

func (h *harness) guardHeld() bool {
	h.coord.guard.mu.Lock()
	defer h.coord.guard.mu.Unlock()
	_, held := h.coord.guard.runs[testChatID]
	return held
}

func runAsync(h *harness) chan models.RunStatus {
	statusCh := make(chan models.RunStatus, 1)
	go func() {
		statusCh <- h.coord.RunDreaming(context.Background(), testChatID, testJobName)
	}()
	return statusCh
}

func awaitStatus(t *testing.T, statusCh chan models.RunStatus) models.RunStatus {
	t.Helper()
	select {
	case status := <-statusCh:
		return status
	case <-time.After(10 * time.Second):
		t.Fatal("timed out waiting for RunDreaming to return")
		return models.StatusFailed
	}
}

func textResult(content string) *agentpool.AgentResult {
	return &agentpool.AgentResult{
		Response: &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: content}}},
	}
}

func errorResult(err error) *agentpool.AgentResult {
	return &agentpool.AgentResult{Error: err}
}

func TestCoordinatorNoInputSuccess(t *testing.T) {
	h := newHarness(t, harnessOptions{})

	status := h.coord.RunDreaming(context.Background(), testChatID, testJobName)

	assert.Equal(t, models.StatusCompleted, status)
	assert.Zero(t, h.pool.count(), "no agent task may be submitted without input")
	assert.Zero(t, h.buf.publishCount(), "nothing may be published without input")
	assert.False(t, h.guardHeld(), "ownership must be released on the no-input terminal path")
	assert.NotEmpty(t, findMessages(h.logs, "no input"), "the no-input outcome must be logged truthfully")
}

func TestCoordinatorEmptyTailNonEmptyBufferSkipsSummarization(t *testing.T) {
	h := newHarness(t, harnessOptions{agentPasses: true, bufferFiles: 2})
	statusCh := runAsync(h)

	// An empty tail is never summarized, even with a non-empty buffer: the
	// first pooled task of the run is the consolidator.
	task := h.nextTask(t)
	assert.Equal(t, 1, h.pool.count())
	assert.True(t, strings.HasPrefix(task.ID, "dreaming-consolidator-"),
		"no summarization task precedes the consolidator; first task %s", task.ID)
	assert.Zero(t, h.buf.publishCount())
	assert.Equal(t, 2, h.buf.fileCount(), "the buffered files within the word budget are all selected")
	assert.NotEmpty(t, findMessages(h.logs, "no summarization task is submitted"))

	h.complete(t, textResult(consolidatedSample))
	h.completeLatest(t, textResult("OUTCOME SUMMARY\nadded: 0"))

	assert.Equal(t, models.StatusCompleted, awaitStatus(t, statusCh), "the buffered files are consolidated and applied")
	assert.Zero(t, h.buf.fileCount(), "the successful run purges the processed files")
	assert.False(t, h.guardHeld())
}

func TestCoordinatorTailEmptyResultNoFile(t *testing.T) {
	h := newHarness(t, harnessOptions{tailTexts: []string{"alpha fact", "beta fact"}})
	statusCh := runAsync(h)

	task := h.pool.awaitSubmission(t)
	assert.Equal(t, 1, h.pool.count(), "a non-empty tail submits exactly one summarization task")
	task.OnComplete(textResult("   \n\t "))

	status := awaitStatus(t, statusCh)
	assert.Equal(t, models.StatusCompleted, status, "no tail file and no buffered file leave an empty window: a zero-work success")
	assert.Zero(t, h.buf.publishCount(), "an empty summarization result must not be published")
	assert.NotEmpty(t, findMessages(h.logs, "came back empty"))
	assert.NotEmpty(t, findMessages(h.logs, "zero work"), "the zero-work outcome must be logged truthfully")
	// Completion is observed before the result is delivered, so the run
	// ends with no task in flight and must never emit the restart-recovery
	// warning that is reserved for a guard still held with an orphan.
	assert.Empty(t, findMessages(h.logs, "restarting the process is the named recovery"),
		"a healthy run must not report a held guard")
	assert.False(t, h.guardHeld())
}

func TestCoordinatorTailFailureFailsRunRetains(t *testing.T) {
	h := newHarness(t, harnessOptions{tailTexts: []string{"gamma fact"}, bufferFiles: 1})
	statusCh := runAsync(h)

	task := h.pool.awaitSubmission(t)
	task.OnComplete(errorResult(errors.New("model unavailable")))

	status := awaitStatus(t, statusCh)
	assert.Equal(t, models.StatusFailed, status)
	assert.Zero(t, h.buf.publishCount(), "a failed summarization publishes nothing")
	assert.Equal(t, 1, h.buf.fileCount(), "the buffered input must be retained for the next occurrence")
	assert.False(t, h.guardHeld())
}

func TestCoordinatorBlockedChatAdmissionRefused(t *testing.T) {
	h := newHarness(t, harnessOptions{blocked: true, tailTexts: []string{"delta fact"}})

	status := h.coord.RunDreaming(context.Background(), testChatID, testJobName)

	assert.Equal(t, models.StatusFailed, status)
	assert.NotZero(t, h.gate.callCount(), "the admission precondition must be consulted")
	assert.Zero(t, h.pool.count(), "a blocked chat submits no agent task")
	assert.NotEmpty(t, findMessages(h.logs, "refused"))
	assert.False(t, h.guardHeld(), "ownership releases per the completion invariant after refusal")
}

func TestCoordinatorBlockedChatNoPurge(t *testing.T) {
	h := newHarness(t, harnessOptions{blocked: true, bufferFiles: 3})

	status := h.coord.RunDreaming(context.Background(), testChatID, testJobName)

	assert.Equal(t, models.StatusFailed, status)
	assert.Empty(t, h.buf.recordedCalls(), "a blocked chat must leave the buffer completely untouched: no listing, no publication, no deletion")
	assert.Equal(t, 3, h.buf.fileCount(), "all buffered files stay in place")
}

func TestCoordinatorOverlapSkips(t *testing.T) {
	h := newHarness(t, harnessOptions{agentPasses: true, tailTexts: []string{"epsilon fact"}})
	first := runAsync(h)
	h.nextTask(t)

	second := h.coord.RunDreaming(context.Background(), testChatID, testJobName)

	assert.Equal(t, models.StatusCompleted, second, "an occurrence while a run is active reports the existing completed status")
	assert.Equal(t, 1, h.pool.count(), "the skipped occurrence queues nothing")

	h.complete(t, textResult("tail summary"))
	h.completeLatest(t, textResult(consolidatedSample))
	h.completeLatest(t, textResult("OUTCOME SUMMARY\nadded: 0"))
	assert.Equal(t, models.StatusCompleted, awaitStatus(t, first), "the active run finishes both agent passes")
	assert.False(t, h.guardHeld())
}

func TestCoordinatorGuardHeldUntilObservedCompletion(t *testing.T) {
	h := newHarness(t, harnessOptions{tailTexts: []string{"zeta fact"}})
	first := runAsync(h)
	task := h.pool.awaitSubmission(t)

	skip := h.coord.RunDreaming(context.Background(), testChatID, testJobName)
	assert.Equal(t, models.StatusCompleted, skip)
	assert.True(t, h.guardHeld(), "the guard stays held while the accepted task is unobserved")

	task.OnComplete(errorResult(errors.New("late failure")))
	assert.Equal(t, models.StatusFailed, awaitStatus(t, first))
	assert.False(t, h.guardHeld(), "ownership releases only after observed completion")

	third := runAsync(h)
	taskThree := h.pool.awaitSubmission(t)
	assert.Equal(t, 2, h.pool.count(), "the released chat admits the next occurrence again")
	taskThree.OnComplete(errorResult(errors.New("late failure two")))
	awaitStatus(t, third)
	assert.False(t, h.guardHeld())
}

func TestCoordinatorGuardHeldPastDeadlineWarns(t *testing.T) {
	h := newHarness(t, harnessOptions{runTimeout: "150ms", tailTexts: []string{"eta fact"}})

	status := h.coord.RunDreaming(context.Background(), testChatID, testJobName)

	assert.Equal(t, models.StatusFailed, status)
	assert.NotEmpty(t, findMessages(h.logs, "restarting the process is the named recovery"),
		"the held-past-deadline state must emit an observable warning")
	assert.True(t, h.guardHeld(), "deadline expiry alone must not release the guard")

	skip := h.coord.RunDreaming(context.Background(), testChatID, testJobName)
	assert.Equal(t, models.StatusCompleted, skip)
	assert.Equal(t, 1, h.pool.count(), "occurrences while the orphan runs are skipped, not queued")

	h.pool.fireIndex(0, errorResult(errors.New("orphan finally observed")))
	assert.False(t, h.guardHeld(), "the orphaned task's completion callback is what releases the guard")
	assert.NotEmpty(t, findMessages(h.logs, "ownership released"))
}

func TestCoordinatorRunDeadlineMinTaskTimeout(t *testing.T) {
	h := newHarness(t, harnessOptions{
		runTimeout:      "2h",
		poolTaskTimeout: 30 * time.Minute,
		tailTexts:       []string{"theta fact"},
	})
	first := runAsync(h)
	task := h.pool.awaitSubmission(t)
	assert.Equal(t, 30*time.Minute, task.Timeout,
		"the pool task timeout wins when it is smaller than the remaining run deadline")
	task.OnComplete(errorResult(errors.New("done")))
	awaitStatus(t, first)

	hLate := newHarness(t, harnessOptions{
		runTimeout:      "1h",
		poolTaskTimeout: 90 * time.Minute,
		tailTexts:       []string{"iota fact"},
	})
	second := runAsync(hLate)
	taskLate := hLate.pool.awaitSubmission(t)
	assert.Less(t, taskLate.Timeout, time.Hour,
		"the remaining run deadline wins when it is smaller than the pool task timeout")
	assert.Greater(t, taskLate.Timeout, 55*time.Minute)
	taskLate.OnComplete(errorResult(errors.New("done")))
	awaitStatus(t, second)
}

func TestCoordinatorConstructionStoresExecutor(t *testing.T) {
	executor := &tools.ToolExecutor{}
	buf := &fakeBuffer{}
	pool := newFakePool(nil)

	coord := NewCoordinator(CoordinatorDeps{
		Config:          &config.DreamingConfig{RunTimeout: "2h"},
		Buffer:          buf,
		Pool:            pool,
		Gate:            &fakeGate{},
		Registry:        newTestBackendRegistry(t),
		Repo:            newTestRepo(t),
		Executor:        executor,
		Lifecycle:       context.Background(),
		PoolTaskTimeout: 30 * time.Minute,
	})

	assert.True(t, coord.executor == executor,
		"the coordinator must hold the executor injected at wiring as the envelope receptacle")
	assert.True(t, coord.buffer == buf,
		"the coordinator must share the single buffer instance wired at construction")
	assert.True(t, coord.pool == pool,
		"the coordinator must borrow exactly the pool handle wired at construction")
}

// TestCoordinatorTailPublishFailureFailsRunRetains pins the tail-write
// contract: a failed tail publication is a run error, never a
// coverage-loss warning on a run that could later succeed and purge its
// freshest input.
func TestCoordinatorTailPublishFailureFailsRunRetains(t *testing.T) {
	h := newHarness(t, harnessOptions{
		tailTexts:   []string{"kappa fact"},
		bufferFiles: 1,
		publishErr:  errors.New("disk full"),
	})
	statusCh := runAsync(h)

	task := h.pool.awaitSubmission(t)
	task.OnComplete(textResult("tail summary"))

	status := awaitStatus(t, statusCh)
	assert.Equal(t, models.StatusFailed, status)
	assert.Zero(t, h.buf.publishCount(), "a failed publication records no file")
	assert.Equal(t, 1, h.buf.fileCount(), "the buffered input must be retained")
	assert.False(t, h.guardHeld(), "the summarization task was observed, so ownership releases")

	var failedLog bool
	for _, entry := range h.logs.FilterLevelExact(zapcore.ErrorLevel).All() {
		if strings.Contains(entry.Message, "tail file could not be published") {
			failedLog = true
		}
	}
	assert.True(t, failedLog, "the run error must be logged at error level")
}

// TestCoordinatorPoolFullFailsTruthfully pins the admission-rejection arm:
// a pool that refuses the task fails the run truthfully without leaking
// the pending count or stranding the ownership guard.
func TestCoordinatorPoolFullFailsTruthfully(t *testing.T) {
	h := newHarness(t, harnessOptions{
		tailTexts:     []string{"lambda fact"},
		poolSubmitErr: agentpool.ErrPoolFull,
	})

	status := h.coord.RunDreaming(context.Background(), testChatID, testJobName)

	assert.Equal(t, models.StatusFailed, status)
	assert.Zero(t, h.pool.count(), "a rejected submission records no accepted task")
	assert.NotEmpty(t, findMessages(h.logs, "tail summarization did not complete"))
	var rejectedLog bool
	for _, entry := range h.logs.All() {
		if errText, ok := entry.ContextMap()["error"]; ok && strings.Contains(fmt.Sprint(errText), "did not accept the tail summarization task") {
			rejectedLog = true
		}
	}
	assert.True(t, rejectedLog, "the rejection reason must be logged as the error field")
	assert.False(t, h.guardHeld(), "the rejected submission must not leave the guard held")
}

// TestCoordinatorNilGateRefused pins the missing-precondition arm: with no
// memory service the coordinator refuses truthfully and leaves the buffer
// completely untouched.
func TestCoordinatorNilGateRefused(t *testing.T) {
	h := newHarness(t, harnessOptions{
		nilGate:     true,
		tailTexts:   []string{"mu fact"},
		bufferFiles: 2,
	})

	status := h.coord.RunDreaming(context.Background(), testChatID, testJobName)

	assert.Equal(t, models.StatusFailed, status)
	assert.Empty(t, h.buf.recordedCalls(), "a refused run must not list, publish, or delete anything")
	assert.Equal(t, 2, h.buf.fileCount(), "all buffered files stay in place")
	assert.NotEmpty(t, findMessages(h.logs, "mutations are blocked"))
	assert.False(t, h.guardHeld(), "refusal releases per the completion invariant")
}

// TestCoordinatorPerTaskTimeoutClamp pins the timeout derivation: the
// smaller of the remaining run deadline and the pool task timeout, and a
// positive clamp so an exhausted deadline cannot re-enable the pool-wide
// default.
func TestCoordinatorPerTaskTimeoutClamp(t *testing.T) {
	h := newHarness(t, harnessOptions{poolTaskTimeout: 30 * time.Minute})

	expired := &runState{chatID: testChatID, deadline: time.Now().Add(-time.Second)}
	assert.Equal(t, time.Millisecond, h.coord.perTaskTimeout(expired),
		"an exhausted run deadline must clamp positive instead of re-enabling the pool default")

	fresh := &runState{chatID: testChatID, deadline: time.Now().Add(5 * time.Minute)}
	got := h.coord.perTaskTimeout(fresh)
	assert.LessOrEqual(t, got, 5*time.Minute)
	assert.Greater(t, got, 4*time.Minute,
		"the remaining run deadline wins when it is smaller than the pool task timeout")
}

// TestReadLiveTailEmptyTailNoError pins that an empty active context is an
// empty tail, never a read failure: the coordinator's no-input branch
// depends on it.
func TestReadLiveTailEmptyTailNoError(t *testing.T) {
	repo := newTestRepo(t)

	messages, err := readLiveTail(repo, testChatID)
	require.NoError(t, err, "an empty active context is an empty tail, not a read failure")
	assert.Empty(t, messages)

	seedTailMessages(t, repo, testChatID, "one fact", "two fact")
	messages, err = readLiveTail(repo, testChatID)
	require.NoError(t, err)
	require.Len(t, messages, 2)
	assert.Equal(t, "one fact", messages[0].Text)
	assert.Equal(t, "two fact", messages[1].Text)
}

// TestReadLiveTailAfterSwitchReadsActiveContext pins the single-view tail
// read against the switch: after a compaction switch the tail is the
// active context's rows, and pre-switch rows never leak into it.
func TestReadLiveTailAfterSwitchReadsActiveContext(t *testing.T) {
	repo := newTestRepo(t)
	bucket, err := bboltstor.GetContextBucket(repo, strconv.FormatInt(testChatID, 10))
	require.NoError(t, err)
	seedTailMessages(t, repo, testChatID, "stale fact")

	require.NoError(t, bucket.StoreAndSwitchContext("", []*models.Message{
		{Role: "user", Text: "carried fact"},
	}))
	require.NoError(t, bucket.StoreMessages("", []models.Message{
		{Role: "user", Text: "fresh fact"},
	}))

	messages, err := readLiveTail(repo, testChatID)
	require.NoError(t, err)
	require.Len(t, messages, 2)
	assert.Equal(t, "carried fact", messages[0].Text)
	assert.Equal(t, "fresh fact", messages[1].Text)
	for _, msg := range messages {
		assert.NotEqual(t, "stale fact", msg.Text, "pre-switch rows must not appear in the tail")
	}
}
