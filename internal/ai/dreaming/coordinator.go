package dreaming

import (
	"context"
	"slices"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// defaultPoolTaskTimeout backs per-task timeouts when no positive pool
// task timeout is wired; it mirrors the agent pool's own default.
const defaultPoolTaskTimeout = 60 * time.Minute

// TaskPool is the shared agent-pool surface dreaming submits through. The
// pool is borrowed for the process lifetime and never stopped by dreaming.
// Submit's contract carries the ownership invariant below: a synchronous
// error means the task was never accepted and its completion callback will
// never fire, while a nil error means the callback fires exactly once,
// after execution, regardless of caller cancellation.
type TaskPool interface {
	Submit(ctx context.Context, task *agentpool.AgentTask) error
}

// BufferStore is the buffer surface the run consumes: the final-file
// listing behind the no-input decision, the atomic publication of the
// freshly summarized tail, and the classification and deletion behind
// window selection, over-budget discard, and the success purge.
type BufferStore interface {
	ListFinal(chatID int64) ([]File, error)
	Publish(chatID int64, kind Kind, content string) (string, error)
	Classify(chatID int64, filenames []string) []Validity
	Delete(chatID int64, filenames []string) []DeleteOutcome
}

// MutationGate is the memory-service surface behind the blocked-chat
// precondition, checked at run admission and again immediately before the
// graph phase. MutationsBlocked on the memory service satisfies it.
type MutationGate interface {
	MutationsBlocked(chatID int64) bool
}

// BackendResolver resolves the configured LLM backend for a model
// purpose; the backend registry satisfies it.
type BackendResolver interface {
	GetBackendByPurpose(purpose models.ModelPurpose) (*core.Backend, error)
}

var (
	_ TaskPool        = (*agentpool.AgentPool)(nil)
	_ BufferStore     = (*Buffer)(nil)
	_ BackendResolver = (*core.BackendRegistry)(nil)
)

// CoordinatorDeps are the wired dependencies of the run coordinator.
// Every field except Gate, AgentDefinitions, and AgentBackends is required
// for runs to execute; a nil Gate refuses runs truthfully because dreaming
// cannot operate without the memory service behind the mutation gate, and
// the two agent sources fall back to the application's singletons.
type CoordinatorDeps struct {
	// Config is the dreaming configuration section.
	Config *config.DreamingConfig
	// Buffer is the single shared dreaming buffer.
	Buffer BufferStore
	// Pool is the shared agent pool, borrowed and never stopped.
	Pool TaskPool
	// Gate is the blocked-chat precondition surface; may be nil.
	Gate MutationGate
	// Registry resolves the summarization-purpose backend.
	Registry BackendResolver
	// AgentDefinitions loads the two dreaming agent definitions by name; nil
	// selects the application's agents loader.
	AgentDefinitions agentDefinitions
	// AgentBackends resolves the backends the two agent passes run on; nil
	// selects the shared backend registry.
	AgentBackends agentBackends
	// Repo is the chat storage repository used for the tail read; opening
	// the chat's context bucket may idempotently initialize bucket
	// structure, but the tail read never touches raw archives and never
	// reads, modifies, or deletes the live compacted_context key.
	Repo models.Repository
	// Executor is the tool executor receptacle the dreaming envelope is
	// composed from in later phases; it is injected here at wiring so the
	// dreaming package never reaches into the message handler itself.
	Executor *tools.ToolExecutor
	// Lifecycle is the app-lifecycle context, canceled on graceful
	// shutdown; it is the parent of every run-deadline context.
	Lifecycle context.Context
	// PoolTaskTimeout is the configured per-task pool timeout used in the
	// min(remaining run deadline, pool timeout) per-task computation.
	PoolTaskTimeout time.Duration
	// Log is the component logger; nil selects the shared logger with the
	// dreaming component field.
	Log *logging.Logger
}

// Coordinator owns the dreaming run lifecycle for every configured chat:
// the per-chat ownership guard with hold-until-completion release, the
// run-deadline context, the blocked-chat admission precondition, the
// uncompacted-tail read with its pooled zero-tool summarization, the
// no-input and empty-tail terminal paths, the run-start snapshot with its
// word-budget window and over-budget discard, the two agent passes that
// follow it, and the success purge.
type Coordinator struct {
	cfg             *config.DreamingConfig
	buffer          BufferStore
	pool            TaskPool
	gate            MutationGate
	registry        BackendResolver
	agentDefs       agentDefinitions
	agentBackends   agentBackends
	repo            models.Repository
	executor        *tools.ToolExecutor
	lifecycle       context.Context
	poolTaskTimeout time.Duration
	log             *logging.Logger
	guard           ownershipGuard
}

// NewCoordinator builds the run coordinator. It is constructed
// post-startup at router wiring, after tool registration is finalized, so
// the executor handle it holds sees the frozen tool catalogs.
func NewCoordinator(deps CoordinatorDeps) *Coordinator {
	log := deps.Log
	if log == nil {
		log = logging.GetLogger().WithString("component", "dreaming")
	}
	cfg := deps.Config
	if cfg == nil {
		defaults := config.DefaultDreamingConfig()
		cfg = &defaults
	}
	lifecycle := deps.Lifecycle
	if lifecycle == nil {
		lifecycle = context.TODO()
	}
	poolTaskTimeout := deps.PoolTaskTimeout
	if poolTaskTimeout <= 0 {
		poolTaskTimeout = defaultPoolTaskTimeout
	}
	agentDefs := deps.AgentDefinitions
	if agentDefs == nil {
		agentDefs = agents.GetLoader()
	}
	agentBackends := deps.AgentBackends
	if agentBackends == nil {
		agentBackends = core.GetBackendRegistry()
	}
	c := &Coordinator{
		cfg:             cfg,
		buffer:          deps.Buffer,
		pool:            deps.Pool,
		gate:            deps.Gate,
		registry:        deps.Registry,
		agentDefs:       agentDefs,
		agentBackends:   agentBackends,
		repo:            deps.Repo,
		executor:        deps.Executor,
		lifecycle:       lifecycle,
		poolTaskTimeout: poolTaskTimeout,
		log:             log,
		guard: ownershipGuard{
			log:  log,
			runs: make(map[int64]*runState),
		},
	}
	if deps.Gate == nil {
		log.Warn("dreaming coordinator constructed without the memory service; dreaming runs will be refused until graph memory is enabled")
	}
	return c
}

// MutationsBlocked reports the blocked-chat precondition for a chat. The
// admission check and the reusable pre-graph-phase re-check consume this
// one gate so both phases refuse on the same state.
func (c *Coordinator) MutationsBlocked(chatID int64) bool {
	if c.gate == nil {
		// Without the memory service the precondition cannot be evaluated;
		// refusing is the only truthful answer.
		return true
	}
	return c.gate.MutationsBlocked(chatID)
}

// RunDreaming executes one dreaming run for the chat and returns the
// terminal status for the caller to persist: completed for success, skip,
// and no-input outcomes; failed for errors and admission refusals. The
// method satisfies the cron-side dreaming dispatch interface structurally;
// this package never imports the cron package.
//
// The ctx parameter is the caller's context. It is deliberately not the
// run deadline's parent: the run deadline derives from the coordinator's
// app-lifecycle context, so graceful shutdown is the named cancellation
// signal rather than any change in the calling controller's internals.
func (c *Coordinator) RunDreaming(ctx context.Context, chatID int64, jobName string) models.RunStatus {
	log := c.log.WithInt64("chat_id", chatID).WithString("job_name", jobName)
	chat := strconv.FormatInt(chatID, 10)
	if !slices.ContainsFunc(c.cfg.Jobs, func(job config.DreamingJobConfig) bool { return job.ChatID == chat }) {
		log.Info("dreaming occurrence skipped: no dreaming job is configured for the chat; the buffer is untouched")
		return models.StatusCompleted
	}

	runTimeout, err := c.cfg.GetRunTimeout()
	if err != nil {
		log.WithError(err).Error("dreaming run failed: the configured run timeout is unparsable")
		return models.StatusFailed
	}

	run, admitted := c.guard.acquire(chatID, jobName, time.Now().Add(runTimeout))
	if !admitted {
		log.Info("dreaming occurrence skipped: a run is still active for the chat; nothing was queued")
		return models.StatusCompleted
	}
	// Deferred so even a panic inside the run records the terminal
	// decision; the release itself still waits for observed completion of
	// any accepted pool task.
	defer c.guard.finish(run)
	log.Info("dreaming run admitted")
	runCtx, cancel := context.WithTimeout(c.lifecycle, runTimeout)
	defer cancel()

	status := c.executeRun(runCtx, run, log)

	if inFlight := c.guard.inFlight(run); inFlight > 0 {
		log.WithInt("in_flight_tasks", inFlight).
			Warn("dreaming run ended with pool task(s) still in flight; the per-chat guard stays held until their completion is observed and later occurrences are skipped; restarting the process is the named recovery")
	}
	return status
}

// executeRun walks the phases up to window selection: the admission
// precondition, the uncompacted-tail read, the no-input and empty-tail
// branches, the pooled tail summarization, and the selection stage. A
// selected window continues into the two agent passes.
func (c *Coordinator) executeRun(runCtx context.Context, run *runState, log *logging.Logger) models.RunStatus {
	if c.MutationsBlocked(run.chatID) {
		log.Warn("dreaming run refused: chat mutations are blocked; the buffer is retained and nothing is purged")
		return models.StatusFailed
	}

	tail, err := readLiveTail(c.repo, run.chatID)
	if err != nil {
		log.WithError(err).Error("dreaming run failed: the uncompacted live tail could not be read")
		return models.StatusFailed
	}

	// The census only decides between no input and selection; the selection
	// stage freezes its own listing once the tail is published or known
	// absent.
	bufferFiles, err := c.buffer.ListFinal(run.chatID)
	if err != nil {
		log.WithError(err).Error("dreaming run failed: the dreaming buffer could not be listed")
		return models.StatusFailed
	}
	log.WithInt("tail_messages", len(tail)).
		WithInt("buffer_files", len(bufferFiles)).
		Debug("dreaming run input census")

	if len(tail) == 0 {
		if len(bufferFiles) == 0 {
			log.Info("dreaming run completed with no input: the tail and the buffer are both empty")
			return models.StatusCompleted
		}
		// An empty tail is never summarized, even with a non-empty buffer:
		// the run proceeds on the buffered files alone.
		log.Info("dreaming tail is empty with a non-empty buffer; no summarization task is submitted")
		return c.selectionPhase(runCtx, run, log, "")
	}

	summary, err := c.summarizeTail(runCtx, run, tail, log)
	if err != nil {
		taskFailure(log, stageTail, err).
			Error("dreaming run failed: tail summarization did not complete; the buffer is retained")
		return models.StatusFailed
	}
	currentTail := ""
	if strings.TrimSpace(summary) == "" {
		log.Info("dreaming tail summary came back empty; no tail file was written")
	} else {
		name, pubErr := c.buffer.Publish(run.chatID, KindTail, summary)
		if pubErr != nil {
			// The buffer already logged the failed publication. Unlike a
			// compaction capture, a failed tail write is a run error: a
			// run that continued could later succeed and purge the buffer
			// while its freshest input was never written.
			log.WithError(pubErr).Error("dreaming run failed: the tail file could not be published; the buffer is retained")
			return models.StatusFailed
		}
		currentTail = name
		log.WithString("tail_file", name).
			WithInt("summary_words", WordCount(summary)).
			Info("dreaming tail summary published")
	}
	return c.selectionPhase(runCtx, run, log, currentTail)
}

// selectionPhase runs the selection stage — snapshot freeze, defect
// classification, window selection, and over-budget discard — and applies
// its terminal outcome. An empty window ends the run here as a zero-work
// success; a non-empty one continues into the two agent passes.
func (c *Coordinator) selectionPhase(runCtx context.Context, run *runState, log *logging.Logger, currentTail string) models.RunStatus {
	sel, err := c.selectWindow(run.chatID, log, currentTail)
	if err != nil {
		log.WithError(err).Error("dreaming run failed: the run-start snapshot could not be frozen; the buffer is retained")
		return models.StatusFailed
	}
	if len(sel.feed) == 0 {
		// Zero work is a success like any other: it purges the whole
		// remaining snapshot, defective files included.
		log.Info("dreaming run completed with zero work: the selection window is empty; purging every remaining snapshot file")
		c.purgeSnapshot(run.chatID, sel.remaining, log)
		return models.StatusCompleted
	}
	return c.agentPhases(runCtx, run, log, sel)
}

// perTaskTimeout derives one task's cancellation timeout as the smaller of
// the configured pool task timeout and the run deadline's remaining time,
// so a task can never outlive the run deadline through the pool default.
// A non-positive timeout would silently re-enable the pool-wide default,
// so it is clamped to immediate expiry.
func (c *Coordinator) perTaskTimeout(run *runState) time.Duration {
	timeout := min(time.Until(run.deadline), c.poolTaskTimeout)
	if timeout <= 0 {
		return time.Millisecond
	}
	return timeout
}

// runState is the per-run bookkeeping the ownership guard tracks.
type runState struct {
	chatID   int64
	jobName  string
	deadline time.Time
	// pending counts accepted pool tasks whose completion callback has not
	// fired yet.
	pending int
	// finished records that the run flow reached its terminal decision.
	finished bool
}

// ownershipGuard is the in-process per-chat single-run guard. A chat's
// ownership is acquired at admission and released only after the run flow
// reached its terminal decision AND every accepted pool task reached
// observed completion — the pool completion callback, which fires after
// execution regardless of caller cancellation, is the release authority
// for tasks abandoned by a deadline. There is deliberately no
// force-release backstop: it would reintroduce the overlapping runs the
// hold-until-completion contract exists to prevent. A stuck task holds
// the guard unbounded and skips later occurrences; the run flow warns
// when that happens and process restart is the named recovery.
type ownershipGuard struct {
	log  *logging.Logger
	mu   sync.Mutex
	runs map[int64]*runState
}

// acquire takes the chat's ownership unless a run already holds it.
func (g *ownershipGuard) acquire(chatID int64, jobName string, deadline time.Time) (*runState, bool) {
	g.mu.Lock()
	defer g.mu.Unlock()
	if _, held := g.runs[chatID]; held {
		return nil, false
	}
	run := &runState{chatID: chatID, jobName: jobName, deadline: deadline}
	g.runs[chatID] = run
	return run, true
}

// taskAccepted records an accepted pool task. It must run before
// submission: the completion callback fires on a pool worker and can beat
// the submit call's return.
func (g *ownershipGuard) taskAccepted(run *runState) {
	g.mu.Lock()
	defer g.mu.Unlock()
	run.pending++
}

// submissionRejected undoes taskAccepted for a submission the pool did not
// accept; the rejected task's callback never fires.
func (g *ownershipGuard) submissionRejected(run *runState) {
	g.mu.Lock()
	defer g.mu.Unlock()
	run.pending--
}

// taskObserved marks one accepted task as completed. Called from the pool
// completion callback, this is the release authority for runs the flow
// already abandoned.
func (g *ownershipGuard) taskObserved(run *runState) {
	g.mu.Lock()
	run.pending--
	release := run.finished && run.pending == 0
	if release {
		delete(g.runs, run.chatID)
	}
	g.mu.Unlock()
	if release {
		g.logRelease(run)
	}
}

// finish records the run flow's terminal decision. With no unobserved
// accepted task the guard releases immediately; otherwise release is
// deferred to the last completion callback.
func (g *ownershipGuard) finish(run *runState) {
	g.mu.Lock()
	run.finished = true
	release := run.pending == 0
	if release {
		delete(g.runs, run.chatID)
	}
	g.mu.Unlock()
	if release {
		g.logRelease(run)
	}
}

// inFlight reports the run's accepted-but-unobserved task count.
func (g *ownershipGuard) inFlight(run *runState) int {
	g.mu.Lock()
	defer g.mu.Unlock()
	return run.pending
}

// logRelease reports the guard release with the fields an operator needs
// to correlate it with the run that held it.
func (g *ownershipGuard) logRelease(run *runState) {
	g.log.WithInt64("chat_id", run.chatID).
		WithString("job_name", run.jobName).
		Info("dreaming per-chat ownership released after observed completion of all accepted pool tasks")
}
