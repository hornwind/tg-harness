package orchestrator

import (
	"context"
	"errors"
	"fmt"
	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	"strings"
	"sync"
	"time"

	"github.com/adrianbrad/queue"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/ctxwiring"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/sessionrewrite"
	"github.com/hornwind/tg-harness/internal/ai/tools/graphtools"
	"github.com/hornwind/tg-harness/internal/ai/tools/parallel"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

// Session is one active orchestration for a chat. It is owned by the
// orchestrator tool's in-flight map.
type Session struct {
	// Key identifies the session in ack text, log correlation, status/stop
	// lookups, and compaction archive file names.
	Key string

	// ChatID is the chat this session orchestrates for.
	ChatID int64

	// cancel terminates the session context; lifecycle is ctx-driven and
	// deadline-free.
	cancel context.CancelFunc

	// StartedAt records when the session began.
	StartedAt time.Time

	// dispatches is the per-session dispatch registry, created with the
	// session and shared with the interception executor. Its own mutex
	// guards parallel tool-goroutine writes and cross-goroutine status
	// reads.
	dispatches *dispatchRegistry

	// semEntry is the chat's session slot acquired by Call; released by the
	// deferred cleanup on every session exit path.
	semEntry *semaphoreEntry

	// deliverOnce guarantees exactly one terminal envelope per session,
	// resolving the stop-vs-natural-completion race.
	deliverOnce sync.Once

	// compactionSeq counts compactions that touched this session; the live
	// counter lives in the compaction instrument.
	compactionSeq int
}

// sessionBackend is the backend surface a session needs; the narrow local
// interface keeps the run loop testable without the global registry. The
// registry's concrete backend reaches it through the registryBackend
// wrapper below, whose comment explains why the indirection exists.
type sessionBackend interface {
	GetLLM() llms.Model
	GetContextLength() int
	GetName() string
	GetThinkingMode() llms.ThinkingMode
	GetMaxTokens() int
	CoreBackend() *core.Backend
}

// registryBackend adapts the registry's concrete backend to the session
// surface; the concrete GetLLM returns the provider client type, so the
// interface needs this thin wrapper.
type registryBackend struct {
	b *core.Backend
}

func (r registryBackend) GetLLM() llms.Model                 { return r.b.GetLLM() }
func (r registryBackend) GetContextLength() int              { return r.b.GetContextLength() }
func (r registryBackend) GetName() string                    { return r.b.GetName() }
func (r registryBackend) GetThinkingMode() llms.ThinkingMode { return r.b.GetThinkingMode() }
func (r registryBackend) GetMaxTokens() int                  { return r.b.GetMaxTokens() }
func (r registryBackend) CoreBackend() *core.Backend         { return r.b }

func defaultResolveBackend(opts core.AgentBackendOptions) (sessionBackend, error) {
	backend, err := core.GetBackendRegistry().ResolveAgentBackend(opts)
	if err != nil {
		return nil, fmt.Errorf("no AI backend available for orchestration: %w", err)
	}
	return registryBackend{b: backend}, nil
}

// Envelope identifiers for terminal deliveries.
const (
	orchestratorAgent    = "orchestrator"
	orchestratorUsername = "agent_orchestrator"
	orchestratorRole     = "user" // it must be only user
)

// outcomeKind labels the terminal envelope in logs.
type outcomeKind string

const (
	outcomeSuccess outcomeKind = "success"
	outcomeStopped outcomeKind = "stopped"
	outcomeFailed  outcomeKind = "failed"
)

// sessionReplayReasoning ties the provider option that returns reasoning_content
// to the compaction request shape so size estimates include replayed reasoning.
const sessionReplayReasoning = true

// runSession is the session goroutine: build the orchestrator context,
// select the backend, run the agent loop directly (no pool - the session
// has no deadline; pool submissions happen only inside delegate_task
// leaves), and deliver exactly one terminal envelope.
func (t *Tool) runSession(ctx context.Context, s *Session, taskPrompt string, cfg config.OrchestratorConfig) {
	// Registered FIRST so it runs LAST: even when the recover below fires,
	// the slot is released and the map entry removed on every exit path.
	defer func() {
		s.cancel()
		t.remove(s.ChatID)
		t.release(s.semEntry)
		t.log.WithInt64("chat_id", s.ChatID).
			WithString("session_id", s.Key).
			Info("orchestration session ended")
	}()
	// Recover SECOND (runs first on panic) so a panicking session still
	// delivers a failure envelope - and the cleanup above still runs after
	// it.
	defer func() {
		if r := recover(); r != nil {
			t.log.WithInt64("chat_id", s.ChatID).
				WithString("session_id", s.Key).
				WithString("panic_type", fmt.Sprintf("%T", r)).
				Error("orchestration session panicked")
			t.deliverTerminal(ctx, s, outcomeFailed,
				fmt.Sprintf("Orchestration %s failed: an internal error occurred (panic recovered); see the application logs", s.Key))
		}
	}()

	// Session spawn boundary: everything the session agent executes - its
	// direct tool calls and intercepted delegate_task dispatches - runs on
	// the orchestrator surface; a dispatched leaf overwrites the scope with
	// its own.
	ctx = requeststate.WithToolScope(ctx, requeststate.ScopeOrchestrator)
	// One read of the graph-tools switch per session; every per-run effect
	// that depends on it (the toolset exclusion and the grant) derives from
	// this value. The grant is stamped after the scope on purpose: stamping a
	// scope withdraws any earlier grant, so one issued first would be
	// silently lost (schemas visible, every graph call rejected).
	graphToolsAllowed := graphtools.DelegatedAllowed()
	if graphToolsAllowed {
		ctx = requeststate.WithGraphToolsGrant(ctx)
	}

	selection := core.AgentBackendOptions{
		AgentName:         orchestratorAgent,
		ConfiguredPurpose: cfg.Model,
		FallbackPurpose:   models.ModelPurposeAgent,
	}
	var prompt string
	var skillNames []string
	if definition, err := agents.GetLoader().GetAgent(orchestratorAgent); err == nil {
		prompt = definition.Content
		skillNames = definition.Skills
		selection.FilePurpose = definition.Model
	}
	backend, err := t.resolveBackend(selection)
	if err != nil {
		t.log.WithInt64("chat_id", s.ChatID).
			WithString("session_id", s.Key).
			WithString("error_category", lightweight.SafeErrorCategory(err)).
			Error("orchestration session has no backend")
		t.deliverTerminal(ctx, s, outcomeFailed,
			fmt.Sprintf("Orchestration %s failed: no AI backend is available for orchestration; check the configured models and backend health", s.Key))
		return
	}

	systemPrompt := ctxwiring.AssembleSystemPrompt(prompt, cfg.RulesDir, skillNames)
	mgr := ctxwiring.NewParameterizedManager(t.bridge.GetRepository(), false, "", cfg.RulesDir, requeststate.ScopeOrchestrator)
	history := mgr.BuildMinimal(systemPrompt, taskPrompt)

	// Session toolset: everything except the orchestrator itself, the
	// control tools, and the resource-heavy tools; delegate_task stays.
	filteredTools := t.bridge.GetFilteredToolSchemas(excludedToolsFor(graphToolsAllowed)...)
	if !toolsetCanReadFiles(filteredTools) {
		t.log.WithInt64("chat_id", s.ChatID).
			WithString("session_id", s.Key).
			Warn("orchestration toolset has no file-read tool; compaction archives cannot be read back by the session (the archive files still serve the user)")
	}

	agentLogger := t.log.WithString("component", "orchestrator-session")
	agentOpts := []lightweight.Option{
		lightweight.WithMaxIterations(cfg.MaxIterations),
		lightweight.WithLogger(agentLogger),
		// Fan-out: delegate_task calls of one round run concurrently.
		lightweight.WithParallelToolSubstrings(parallel.Substrings),
		// The session's own resolved backend capacity, so the session's
		// executions report their own utilization.
		lightweight.WithContextCapacity(int64(backend.GetContextLength())),
	}
	llmOpts := []llms.CallOption{
		llms.WithTools(filteredTools),
		llms.WithThinkingBudget(16384),
		// Reasoning models require reasoning_content in assistant messages
		// carrying tool calls.
		llms.WithReturnThinking(sessionReplayReasoning),
		llms.WithThinkingMode(backend.GetThinkingMode()),
	}

	if cfg.Compaction.Enabled {
		pool := agentpool.GetManager().Pool()
		appSession, sessionErr := sessionrewrite.NewSession(sessionrewrite.SessionParams{
			Compaction:      cfg.Compaction,
			Registry:        core.GetBackendRegistry(),
			Pool:            pool,
			Running:         backend.CoreBackend(),
			BackendName:     backend.GetName(),
			ContextTokens:   backend.GetContextLength(),
			MaxTokensHint:   backend.GetMaxTokens(),
			Tools:           filteredTools,
			ReplayReasoning: sessionReplayReasoning,
			Layout:          sessioncompact.NewMinimalLayout(len(history)),
			Identity:        s.Key,
			ChatID:          s.ChatID,
			Logger:          agentLogger,
			TaskTimeout:     sessionrewrite.AgentPoolTaskTimeout(config.GetConfig()),
		})
		if sessionErr != nil {
			t.log.WithInt64("chat_id", s.ChatID).
				WithString("session_id", s.Key).
				WithString("error_category", lightweight.SafeErrorCategory(sessionErr)).
				Error("orchestration session compaction setup failed")
			t.deliverTerminal(ctx, s, outcomeFailed,
				fmt.Sprintf("Orchestration %s failed: session compaction setup failed; check the configured models, agent pool, and orchestrator.compaction settings", s.Key))
			return
		}
		agentOpts = append(agentOpts, lightweight.WithSessionCompactor(appSession.Session))
	}

	interceptor := newSessionExecutor(s, t.bridge)
	executor := delegatetask.NewExecutionExecutor(delegatetask.Parent{Tools: filteredTools, Backend: backend.CoreBackend(), ReplayReasoning: sessionReplayReasoning, Intercept: interceptor.interceptDelegateTask}, t.bridge)
	agent := lightweight.New(backend.GetLLM(), executor, agentOpts...)
	resp, err := agent.Execute(ctx, &history, llmOpts...)
	t.finishRun(ctx, s, resp, err)
}

// finishRun classifies the agent run's outcome and delivers the one
// terminal envelope.
func (t *Tool) finishRun(ctx context.Context, s *Session, resp *llms.ContentResponse, err error) {
	switch {
	case err == nil:
		finalText := ""
		if resp != nil && len(resp.Choices) > 0 {
			finalText = resp.Choices[0].Content
		}
		t.deliverTerminal(ctx, s, outcomeSuccess, finalText)
	case errors.Is(err, context.Canceled), errors.Is(err, lightweight.ErrContextCancelled):
		t.deliverTerminal(ctx, s, outcomeStopped,
			fmt.Sprintf("Orchestration %s was stopped; no result was produced", s.Key))
	case errors.Is(err, lightweight.ErrCompactionStorm):
		t.deliverTerminal(ctx, s, outcomeFailed,
			fmt.Sprintf("Orchestration %s failed: compaction storm - repeated ineffective compaction aborted the session", s.Key))
	case errors.Is(err, lightweight.ErrMandatoryBudgetExceeded):
		t.deliverTerminal(ctx, s, outcomeFailed,
			fmt.Sprintf("Orchestration %s failed: mandatory session content exceeds the usable input budget after compaction; reduce the task or raise models[].context_length or lower orchestrator.compaction.generation_reserve", s.Key))
	case errors.Is(err, lightweight.ErrCompactionStorageFailed):
		t.deliverTerminal(ctx, s, outcomeFailed,
			fmt.Sprintf("Orchestration %s failed: session compaction could not publish required archive files; check orchestrator.compaction.archive_dir permissions and available disk space", s.Key))
	case errors.Is(err, lightweight.ErrMaxIterationsExceeded):
		t.deliverTerminal(ctx, s, outcomeFailed,
			fmt.Sprintf("Orchestration %s failed: iteration limit reached before the objective was completed; refine the task or raise the configured limit", s.Key))
	default:
		t.deliverTerminal(ctx, s, outcomeFailed,
			fmt.Sprintf("Orchestration %s failed: %s", s.Key, safeRunFailureReason(err)))
	}
}

func safeRunFailureReason(err error) string {
	switch {
	case errors.Is(err, lightweight.ErrModelPanic):
		return "an internal error occurred (panic recovered); see the application logs"
	case errors.Is(err, context.DeadlineExceeded):
		return "the execution deadline or backend request timeout expired; retry or check backend latency"
	case errors.Is(err, lightweight.ErrNoContent):
		return "the model backend returned an empty response; retry"
	default:
		return "the model backend returned an error; check the backend configuration and application logs"
	}
}

// deliverTerminal offers the terminal envelope to the chat's input queue
// exactly once per session. Full-queue backpressure: up to three attempts
// one backoff apart, then a single direct offer to the chat output queue;
// when both are full the outcome is logged and dropped (accepted residual).
func (t *Tool) deliverTerminal(ctx context.Context, s *Session, kind outcomeKind, text string) {
	s.deliverOnce.Do(func() {
		// outcomeKind and the metrics SessionOutcome constants carry the
		// same string values, so the conversion is exact.
		metrics.RecordOrchestratorSession(s.ChatID, metrics.SessionOutcome(kind))
		c := &models.Carriage{
			ChatID: s.ChatID,
			Msg: &models.Message{
				Username:  orchestratorUsername,
				Role:      orchestratorRole,
				Text:      text,
				Timestamp: time.Now().Format(time.RFC3339),
			},
			MsgType: models.MsgTypeReply,
		}

		for range 3 {
			if err := t.offerCarriage(s.ChatID, c, false); err == nil {
				t.logDelivered(s, kind, "inputs")
				return
			} else if !errors.Is(err, queue.ErrQueueIsFull) {
				t.logDeliveryFailure(s, kind, err, "inputs")
				return
			}
			// Queue full: wait out the backoff, but never past session
			// cancellation.
			timer := time.NewTimer(t.deliveryBackoff)
			select {
			case <-timer.C:
			case <-ctx.Done():
				timer.Stop()
				t.logDeliveryFailure(s, kind, ctx.Err(), "inputs")
				return
			}
		}

		if err := t.offerCarriage(s.ChatID, c, true); err == nil {
			t.logDelivered(s, kind, "outputs")
			return
		} else {
			t.logDeliveryFailure(s, kind, err, "outputs")
		}
	})
}

func (t *Tool) logDelivered(s *Session, kind outcomeKind, queueName string) {
	t.log.WithInt64("chat_id", s.ChatID).
		WithString("session_id", s.Key).
		WithString("outcome", string(kind)).
		WithString("queue", queueName).
		Info("terminal envelope delivered")
}

func (t *Tool) logDeliveryFailure(s *Session, kind outcomeKind, err error, queueName string) {
	t.log.WithInt64("chat_id", s.ChatID).
		WithString("session_id", s.Key).
		WithString("outcome", string(kind)).
		WithString("queue", queueName).
		WithString("error_category", lightweight.SafeErrorCategory(err)).
		Error("terminal envelope could not be delivered; message dropped")
}

// queueOffer is the production delivery: an offer to the chat's input
// queue (the consumer hands reply-type messages to the chat persona) or,
// as the last-resort fallback, straight to the output queue.
func queueOffer(chatID int64, c *models.Carriage, toOutputs bool) error {
	chatQueue := queuepool.GetQueuePool().GetChatQueue(chatID)
	if toOutputs {
		return chatQueue.Outputs.Offer(c)
	}
	return chatQueue.Inputs.Offer(c)
}

// toolsetCanReadFiles reports whether the session toolset contains a known
// file-read tool (substring match, so MCP-prefixed filesystem tools also
// qualify). A heuristic for a warning, not a gate.
func toolsetCanReadFiles(tools []llms.Tool) bool {
	for _, tool := range tools {
		if tool.Function == nil {
			continue
		}
		for _, reader := range orchestratorFileReadTools {
			if strings.Contains(tool.Function.Name, reader) {
				return true
			}
		}
	}
	return false
}

// newSessionKey builds the session identifier: a literal orch_ prefix, the
// chat ID, and the creation time in nanoseconds.
func newSessionKey(chatID int64) string {
	return fmt.Sprintf("orch_%d_%d", chatID, time.Now().UnixNano())
}

// newSessionContext builds the session context: a cancel-only child of
// Background (no deadline - the session runs as long as it needs) carrying
// a synthetic request ID so registry tools that require request state keep
// working inside the orchestration and leaf loops.
func newSessionContext(chatID int64) (context.Context, context.CancelFunc) {
	ctx, cancel := context.WithCancel(context.Background())
	requestID := requeststate.GenerateRequestID(chatID)
	return requeststate.SetRequestIDInContext(ctx, requestID), cancel
}

// semaphoreEntry is the per-chat one-session lock.
type semaphoreEntry struct {
	// ch has capacity 1; a held token means the chat has an active session.
	ch chan struct{}

	// createdAt backs the sweeper's idle-age check.
	createdAt time.Time
}

// getSemaphore returns the semaphore entry for a chat, creating one if
// needed. Creation runs under cleanupMu with a double-check so the sweeper
// can never race a concurrent creation.
func (t *Tool) getSemaphore(chatID int64) *semaphoreEntry {
	// Fast path: check without lock.
	if entry, ok := t.semaphores.Load(chatID); ok {
		return entry.(*semaphoreEntry)
	}

	// Slow path: create under the lock, coordinating with the sweeper.
	t.cleanupMu.Lock()
	defer t.cleanupMu.Unlock()
	if entry, ok := t.semaphores.Load(chatID); ok {
		return entry.(*semaphoreEntry)
	}
	entry := &semaphoreEntry{
		ch:        make(chan struct{}, 1),
		createdAt: time.Now(),
	}
	t.semaphores.Store(chatID, entry)
	return entry
}

// tryAcquire takes the chat's session slot without blocking. On failure the
// chat already has an active session; the caller can look up its key in the
// in-flight map for the decline message.
func (t *Tool) tryAcquire(chatID int64) (*semaphoreEntry, bool) {
	entry := t.getSemaphore(chatID)
	select {
	case entry.ch <- struct{}{}:
		return entry, true
	default:
		return entry, false
	}
}

// release returns a previously acquired session slot.
func (t *Tool) release(entry *semaphoreEntry) {
	<-entry.ch
}
