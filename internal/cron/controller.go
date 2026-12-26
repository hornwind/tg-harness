package cron

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"syscall"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/ctxwiring"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/sessionrewrite"
	"github.com/hornwind/tg-harness/internal/ai/skills"
	"github.com/hornwind/tg-harness/internal/messagestorage"
	"github.com/hornwind/tg-harness/internal/metrics"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/ctxbuild"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	agent "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

// defaultSystemPrompt is the last-resort system prompt for the isolated
// (non-fork) subagent path, used only when no agent resolves AND the
// standard system prompt file is unreadable. It is not part of a fallback
// chain.
const defaultSystemPrompt = "You are a helpful assistant executing a scheduled task."

// scheduledReplayReasoning ties the provider option that returns reasoning
// content to the compaction request shape so size estimates include replayed
// reasoning.
const scheduledReplayReasoning = true

// controllerLog is the logger for the controller component.
// Using a separate variable to avoid redeclaration with scheduler.go's log.
var controllerLog = logging.GetLogger().WithString("component", "controller")

// scheduledCompactionSequence makes each scheduled run's archive identity
// unique even when retries start within the same clock tick.
var scheduledCompactionSequence atomic.Uint64

// AgentPoolError types for error handling.
var (
	ErrAgentPoolFull    = errors.New("agent pool is full")
	ErrAgentPoolStopped = errors.New("agent pool is stopped")
	ErrInvalidAgentTask = errors.New("invalid agent task")
	ErrArchiveFailed    = errors.New("archive operation failed")
)

// Preserve actionable storage and lifecycle causes without logging wrapped
// run data, model output or arbitrary panic values.
func cronCause(err error) string {
	for _, cause := range []error{models.ErrRunNotFound, models.ErrBucketNotFound, models.ErrInvalidStatus, models.ErrInvalidTransition, context.Canceled, context.DeadlineExceeded, os.ErrPermission, os.ErrNotExist, os.ErrExist, os.ErrClosed} {
		if errors.Is(err, cause) {
			return cause.Error()
		}
	}
	if code, ok := errors.AsType[syscall.Errno](err); ok {
		return code.Error()
	}
	return fmt.Sprintf("%T", err)
}

// filterPendingRuns filters runs to return only pending ones scheduled at or before the threshold.
// This replaces storage-level filtering with in-memory filtering.
func filterPendingRuns(runs []*models.Run, threshold time.Time) []*models.Run {
	var pending []*models.Run
	for _, run := range runs {
		if run.Status == models.StatusPending && !run.ScheduledFor.After(threshold) {
			pending = append(pending, run)
		}
	}
	return pending
}

// filterArchivableRuns filters runs that are terminal (completed/failed/submitted)
// and have CompletedAt before the threshold.
// This replaces storage-level filtering with in-memory filtering.
func filterArchivableRuns(runs []*models.Run, threshold time.Time) []*models.Run {
	var archivable []*models.Run
	for _, run := range runs {
		if run.Status.Terminal() && run.CompletedAt != nil && run.CompletedAt.Before(threshold) {
			archivable = append(archivable, run)
		}
	}
	return archivable
}

// BackendRegistry provides access to LLM backends and the application summary
// registry.
type BackendRegistry interface {
	// GetBackend retrieves a backend by name.
	GetBackend(name string) (LLMBackend, error)
	// CoreRegistry returns the application registry that resolves summary
	// candidates and automatic default aliases.
	CoreRegistry() *core.BackendRegistry
}

// LLMBackend provides access to an LLM instance.
type LLMBackend interface {
	ChatOrigin() messagestorage.Origin
	// GetLLM returns the underlying LLM instance.
	GetLLM() LLM
	// GetThinkingMode returns the backend's configured thinking mode.
	GetThinkingMode() llms.ThinkingMode
	// ContextLength reports the resolved generation backend's context
	// length so cron-built agents can compute their own utilization. It
	// mirrors the registry backend's context length accessor.
	ContextLength() int
	// GetName returns the backend's registry name.
	GetName() string
	// GetMaxTokens returns the configured maximum-token planning hint.
	GetMaxTokens() int
	// CoreBackend returns the registry backend used for summary routing.
	CoreBackend() *core.Backend
}

// LLM is the interface for LLM content generation.
// This interface abstracts langchaingo's LLM to avoid import cycles.
type LLM interface {
	// GenerateContent generates a response from the LLM.
	GenerateContent(ctx context.Context, messages []llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error)
	// Call generates a response from a simple prompt.
	Call(ctx context.Context, prompt string, opts ...llms.CallOption) (string, error)
}

// ToolExecutor provides tool schemas and execution for agent execution.
// This interface abstracts the tools.ToolExecutor to avoid import cycles.
type ToolExecutor interface {
	// GetToolSchemas returns all registered tool schemas.
	GetToolSchemas() []llms.Tool
	// GetFilteredToolSchemas returns schemas minus the excluded names; the
	// cron surface uses it to withhold main-conversation-only tools.
	GetFilteredToolSchemas(excludeTools ...string) []llms.Tool
	// ProcessToolCall executes a tool call and returns the result.
	ProcessToolCall(ctx context.Context, toolCall llms.ToolCall) (any, error)
}

// AgentExecutor executes agent tasks and delivers results via callback.
type AgentExecutor interface {
	// Submit submits an agent task for execution.
	// The OnComplete callback is called when execution finishes.
	Submit(ctx context.Context, task *AgentTask) error
	// Pool returns the shared agent pool that executes tasks and nested
	// summary generation.
	Pool() *agentpool.AgentPool
}

// AgentTask represents a single agent execution task.
// This mirrors agentpool.AgentTask to avoid import cycles.
type AgentTask struct {
	// ID is the task identifier.
	ID string
	// Agent is the lightweight agent to execute.
	Agent Agent
	// History is the message history, passed by pointer.
	History *[]llms.MessageContent
	// LLMOptions are passed to the agent's Execute method.
	LLMOptions []llms.CallOption
	// OnComplete is called when execution finishes.
	OnComplete func(*AgentResult)
}

// Agent is the interface for agent execution.
// This mirrors agentpool.Agent to avoid import cycles.
type Agent interface {
	Execute(ctx context.Context, history *[]llms.MessageContent, opts ...llms.CallOption) (*llms.ContentResponse, error)
}

// AgentResult holds the result of agent execution.
// This mirrors agentpool.AgentResult to avoid import cycles.
type AgentResult struct {
	// TaskID matches the submitted task's ID.
	TaskID string
	// Response is the LLM response (nil on error).
	Response *llms.ContentResponse
	// Error is the execution error (nil on success).
	Error error
	// Duration is the total execution time.
	Duration time.Duration
}

// ResponseSender delivers execution results to users.
// This interface abstracts queuepool to avoid import cycles.
type ResponseSender interface {
	// SendResponse delivers a message to the specified chat.
	SendResponse(chatID int64, message string, msgType models.MsgType) error
}

// PromptSubmitter submits prompts for LLM processing.
// This interface abstracts queuepool to avoid import cycles.
type PromptSubmitter interface {
	// SubmitPrompt sends a user prompt to the LLM queue.
	SubmitPrompt(chatID int64, prompt string) error
}

// AgentResolver retrieves agent content by name.
// This interface abstracts agents.AgentLoader to avoid import cycles.
type AgentResolver interface {
	// GetAgentContent returns the markdown body content for the named agent.
	GetAgentContent(name string) (string, error)
	// GetAgentSkills returns the frontmatter skill names declared by the named agent.
	// Skill bodies are resolved by the caller through the skills loader.
	GetAgentSkills(name string) ([]string, error)
	// FormatAgentsMetadata returns formatted agent metadata for system prompt injection.
	FormatAgentsMetadata() string
}

// ControllerConfig holds configuration for the controller.
type ControllerConfig struct {
	// ControllerInterval is the polling interval for pending runs.
	ControllerInterval time.Duration
	// ArchiveInterval is the interval for archiving completed runs.
	ArchiveInterval time.Duration
	// ArchiveAfter is the age threshold for archiving runs.
	ArchiveAfter time.Duration
	// ArchiveDir is the directory for JSONL archive files.
	ArchiveDir string
	// MainSystemPromptFilePath is the path to the character's main system prompt file.
	MainSystemPromptFilePath string
	// WikiDir is the filesystem path where wiki data is stored.
	WikiDir string
	// WikiIndexPrompt is the prompt prefix prepended to the wiki index content.
	WikiIndexPrompt string
}

// DefaultControllerConfig returns sensible defaults.
func DefaultControllerConfig() ControllerConfig {
	return ControllerConfig{
		ControllerInterval: 30 * time.Second,
		ArchiveInterval:    5 * time.Minute,
		ArchiveAfter:       24 * time.Hour,
		ArchiveDir:         "./archive/cron",
	}
}

// Controller manages cron run execution and archival.
type Controller struct {
	mu     sync.RWMutex
	config ControllerConfig
	repo   models.Repository

	// Trigger channel shared with scheduler
	triggerCh chan struct{}

	// For Subagent Flow
	backendRegistry BackendRegistry
	toolExecutor    ToolExecutor
	responseSender  ResponseSender
	agentExecutor   AgentExecutor

	// For Direct Message Flow
	promptSubmitter PromptSubmitter

	// Agent resolver for system prompt and metadata (avoids importing agents package)
	agentResolver AgentResolver

	// Dreaming dispatch handler; nil until injected, and a dreaming run
	// arriving before injection fails truthfully instead of stranding.
	dreamingHandler DreamingHandler

	// Lifecycle management
	ctx     context.Context
	cancel  context.CancelFunc
	wg      sync.WaitGroup
	running bool
}

// NewController creates a new Controller instance.
func NewController(
	cfg ControllerConfig,
	repo models.Repository,
	triggerCh chan struct{},
	backendRegistry BackendRegistry,
	toolExecutor ToolExecutor,
	responseSender ResponseSender,
	promptSubmitter PromptSubmitter,
	agentExecutor AgentExecutor,
	agentResolver AgentResolver,
) (*Controller, error) {
	// Validate required dependencies
	if repo == nil {
		return nil, fmt.Errorf("repository is required")
	}
	if triggerCh == nil {
		return nil, fmt.Errorf("trigger channel is required")
	}
	if backendRegistry == nil {
		return nil, fmt.Errorf("backend registry is required")
	}
	if toolExecutor == nil {
		return nil, fmt.Errorf("tool executor is required")
	}
	if responseSender == nil {
		return nil, fmt.Errorf("response sender is required")
	}
	if promptSubmitter == nil {
		return nil, fmt.Errorf("prompt submitter is required")
	}
	if agentExecutor == nil {
		return nil, fmt.Errorf("agent executor is required")
	}

	// Create archive directory
	if err := os.MkdirAll(cfg.ArchiveDir, 0755); err != nil {
		return nil, fmt.Errorf("failed to create archive directory: %w", err)
	}

	return &Controller{
		config:          cfg,
		repo:            repo,
		triggerCh:       triggerCh,
		backendRegistry: backendRegistry,
		toolExecutor:    toolExecutor,
		responseSender:  responseSender,
		promptSubmitter: promptSubmitter,
		agentExecutor:   agentExecutor,
		agentResolver:   agentResolver,
	}, nil
}

// SetDreamingHandler injects the dreaming dispatch handler. It must be
// called before Start: run-processing goroutines read the field without a
// lock, and the pre-start ordering under the controller mutex makes the
// write visible to them.
func (c *Controller) SetDreamingHandler(handler DreamingHandler) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.dreamingHandler = handler
}

// recoverRunningRuns finds and recovers runs left in 'running' status
// from a previous unclean shutdown.
func (c *Controller) recoverRunningRuns() {
	buckets, err := c.repo.GetBuckets()
	if err != nil {
		controllerLog.WithError(err).Warn("recovery: failed to get buckets")
		return
	}

	var recoveredCount int
	for _, bucketName := range buckets {
		// Check for context cancellation
		select {
		case <-c.ctx.Done():
			controllerLog.Info("recovery: interrupted by context cancellation")
			return
		default:
		}

		// Application-owned roots are not chat buckets; initializing
		// context state inside them would corrupt their namespace.
		if bboltstor.IsReservedApplicationRoot(bucketName) {
			continue
		}

		runBucket, err := c.repo.GetRunBucket(bucketName)
		if err != nil {
			continue
		}

		runs, err := runBucket.ListAllRuns()
		if err != nil {
			continue
		}

		for _, run := range runs {
			if run.Status == models.StatusRunning {
				_ = run.MarkFailed("interrupted by restart")
				if err := runBucket.UpdateRun(run); err != nil {
					controllerLog.WithString("run_id", run.ID).WithError(err).
						Warn("recovery: failed to update run")
				} else {
					controllerLog.WithString("run_id", run.ID).
						Info("recovered run from running to failed")
					recoveredCount++
				}
			}
		}
	}

	if recoveredCount > 0 {
		controllerLog.WithInt("recovered", recoveredCount).Info("recovery pass complete")
	}
}

// Start begins the controller and archiver loops.
// It spawns two goroutines: one for reconciliation and one for archival.
// Returns an error if the controller is already running.
func (c *Controller) Start(ctx context.Context) error {
	c.mu.Lock()
	defer c.mu.Unlock()

	if c.running {
		return fmt.Errorf("controller already running")
	}

	c.ctx, c.cancel = context.WithCancel(ctx)
	c.running = true

	// Recovery pass for zombie runs left from previous unclean shutdown
	c.recoverRunningRuns()

	// Start controller reconciliation loop
	c.wg.Go(func() {
		c.controllerLoop()
	})

	// Start archiver loop (separate goroutine)
	c.wg.Go(func() {
		c.archiverLoop()
	})

	controllerLog.
		WithAny("controller_interval", c.config.ControllerInterval).
		WithAny("archive_interval", c.config.ArchiveInterval).
		Info("cron controller started")
	return nil
}

// Stop gracefully shuts down the controller.
// It cancels the context and waits for both goroutines to complete.
// Safe to call multiple times (idempotent).
func (c *Controller) Stop() {
	c.mu.Lock()
	if !c.running {
		c.mu.Unlock()
		return
	}
	c.running = false
	c.cancel()
	c.mu.Unlock()

	// Wait for both loops to complete
	c.wg.Wait()
	controllerLog.Info("cron controller stopped")
}

// IsRunning returns whether the controller is currently running.
func (c *Controller) IsRunning() bool {
	c.mu.RLock()
	defer c.mu.RUnlock()
	return c.running
}

// controllerLoop is the main reconciliation loop for processing pending runs.
func (c *Controller) controllerLoop() {
	ticker := time.NewTicker(c.config.ControllerInterval)
	defer ticker.Stop()

	for {
		select {
		case <-c.ctx.Done():
			controllerLog.Info("controller loop stopping")
			return
		case <-c.triggerCh:
			controllerLog.Debug("controller triggered via channel")
			c.reconcile()
		case <-ticker.C:
			// controllerLog.Debug("controller triggered via ticker")
			c.reconcile()
		}
	}
}

// reconcile finds and processes all pending runs across all buckets.
func (c *Controller) reconcile() {
	// start := time.Now()
	// var totalPending, totalProcessed int
	//
	// defer func() {
	// 	controllerLog.
	// 		WithAny("duration", time.Since(start)).
	// 		WithInt("pending_found", totalPending).
	// 		WithInt("processed", totalProcessed).
	// 		Info("reconciliation complete")
	// }()

	buckets, err := c.repo.GetBuckets()
	if err != nil {
		controllerLog.WithError(err).Warn("failed to get buckets")
		return
	}

	for _, bucketName := range buckets {
		// Application-owned roots are not chat buckets; initializing
		// context state inside them would corrupt their namespace.
		if bboltstor.IsReservedApplicationRoot(bucketName) {
			continue
		}

		runBucket, err := c.repo.GetRunBucket(bucketName)
		if err != nil {
			controllerLog.WithString("bucket", bucketName).WithError(err).
				Warn("failed to get run bucket")
			continue
		}

		// Fetch all runs and filter in memory
		allRuns, err := runBucket.ListAllRuns()
		if err != nil {
			controllerLog.WithString("bucket", bucketName).WithError(err).
				Warn("failed to list runs")
			continue
		}

		// Filter to pending runs scheduled at or before now
		pendingRuns := filterPendingRuns(allRuns, time.Now())
		// totalPending += len(pendingRuns)

		for _, run := range pendingRuns {
			c.processRun(run, runBucket)
			// totalProcessed++
		}
	}
}

// processRun routes a run to the appropriate execution flow.
// It updates the run status to running and spawns execution asynchronously.
func (c *Controller) processRun(run *models.Run, runBucket models.RunBucket) {
	// Update status to running
	if err := run.MarkRunning(); err != nil {
		controllerLog.WithString("run_id", run.ID).WithError(err).
			Warn("failed to mark run as running")
		return
	}

	if err := runBucket.UpdateRun(run); err != nil {
		controllerLog.WithString("run_id", run.ID).WithError(err).
			Warn("failed to update run status")
		return
	}

	// Route based on execution mode. Dreaming runs branch off ahead of the
	// subagent fork on the JobName prefix alone: a dreaming run must never
	// fall through to the generic or subagent flows, whose silent path
	// stores replies in the live chat context. A malformed chat suffix is
	// handled inside the dreaming flow as a failed run.
	if strings.HasPrefix(run.JobName, dreamingJobPrefix) {
		go c.processDreamingFlow(run, runBucket)
		return
	}

	if run.RunAsSubagent {
		go c.processSubagentFlow(run, runBucket)
	} else {
		go c.processDirectMessageFlow(run, runBucket)
	}
}

// processDirectMessageFlow handles runs without tool access.
// It submits the prompt to the LLM queue via PromptSubmitter and immediately
// marks the run as completed (fire-and-forget pattern).
func (c *Controller) processDirectMessageFlow(run *models.Run, runBucket models.RunBucket) {
	defer func() {
		if r := recover(); r != nil {
			controllerLog.WithString("run_id", run.ID).WithAny("panic", r).
				Error("panic in direct message flow")
			_ = run.MarkFailed(fmt.Sprintf("panic: %v", r))
			if err := runBucket.UpdateRun(run); err != nil {
				controllerLog.WithString("run_id", run.ID).WithError(err).
					Warn("failed to update run status")
			}
		}
	}()

	// Submit prompt via PromptSubmitter interface
	if err := c.promptSubmitter.SubmitPrompt(run.ChatID, run.Prompt); err != nil {
		controllerLog.
			WithString("run_id", run.ID).
			WithInt64("chat_id", run.ChatID).
			WithError(err).
			Warn("failed to submit prompt")
		_ = run.MarkFailed("failed to submit prompt")
		if err := runBucket.UpdateRun(run); err != nil {
			controllerLog.WithString("run_id", run.ID).WithError(err).
				Warn("failed to update run status")
		}
		return
	}

	// Mark as completed immediately (fire-and-forget)
	// The prompt has been sent to the LLM. The user will receive the
	// response through normal message handling. The cron system's job is done.
	_ = run.MarkSubmitted("prompt submitted to queue")
	if err := runBucket.UpdateRun(run); err != nil {
		controllerLog.WithString("run_id", run.ID).WithError(err).
			Warn("failed to mark run as submitted")
	}

	controllerLog.
		WithString("run_id", run.ID).
		WithInt64("chat_id", run.ChatID).
		WithString("job_name", run.JobName).
		WithInt("prompt_length", len(run.Prompt)).
		Info("direct message flow submitted")
}

// processDreamingFlow routes a dreaming run to the injected handler and
// persists the returned terminal status through the shared Run-update path.
// The handler runs synchronously in this per-run goroutine. The flow mirrors
// only the status-persistence half of the other flows: a dreaming run never
// delivers a reply to the chat and never writes live context, so there is
// deliberately no response-sending step here regardless of the run's Silent
// flag.
func (c *Controller) processDreamingFlow(run *models.Run, runBucket models.RunBucket) {
	defer func() {
		if r := recover(); r != nil {
			controllerLog.WithString("run_id", run.ID).WithAny("panic", r).
				Error("panic in dreaming flow")
			c.failDreamingRun(run, runBucket, fmt.Sprintf("panic: %v", r))
		}
	}()

	chatID, err := parseDreamingChatID(run.JobName)
	if err != nil {
		controllerLog.WithString("run_id", run.ID).
			WithString("job_name", run.JobName).
			WithError(err).
			Warn("malformed dreaming job name, failing run")
		c.failDreamingRun(run, runBucket, err.Error())
		return
	}

	if c.dreamingHandler == nil {
		controllerLog.WithString("run_id", run.ID).
			WithInt64("chat_id", chatID).
			WithString("job_name", run.JobName).
			Warn("dreaming handler not configured, failing run")
		c.failDreamingRun(run, runBucket, "dreaming handler not configured")
		return
	}

	status := c.dreamingHandler.RunDreaming(c.ctx, chatID, run.JobName)

	switch status {
	case models.StatusCompleted:
		if err := run.MarkCompleted(""); err != nil {
			controllerLog.WithString("run_id", run.ID).WithError(err).
				Warn("failed to mark dreaming run completed")
		}
	case models.StatusFailed:
		if err := run.MarkFailed("dreaming run failed"); err != nil {
			controllerLog.WithString("run_id", run.ID).WithError(err).
				Warn("failed to mark dreaming run failed")
		}
	default:
		// The handler contract allows only the two terminal statuses; any
		// other value still terminates the run so it is never left running.
		controllerLog.WithString("run_id", run.ID).
			WithString("returned_status", string(status)).
			Warn("dreaming handler returned a non-terminal status, failing run")
		if err := run.MarkFailed(fmt.Sprintf("dreaming handler returned non-terminal status %q", status)); err != nil {
			controllerLog.WithString("run_id", run.ID).WithError(err).
				Warn("failed to mark dreaming run failed")
		}
	}

	if err := runBucket.UpdateRun(run); err != nil {
		controllerLog.WithString("run_id", run.ID).WithError(err).
			Warn("failed to update run after dreaming completion")
	}

	controllerLog.
		WithString("run_id", run.ID).
		WithString("job_name", run.JobName).
		WithInt64("chat_id", chatID).
		WithString("status", string(run.Status)).
		Info("dreaming flow complete")
}

// failDreamingRun marks a dreaming run failed and persists it. It covers the
// paths where the handler was never invoked (malformed job name, missing
// handler, panic), so no dreaming run is ever left stranded in running.
func (c *Controller) failDreamingRun(run *models.Run, runBucket models.RunBucket, reason string) {
	if err := run.MarkFailed(reason); err != nil {
		controllerLog.WithString("run_id", run.ID).WithError(err).
			Warn("failed to mark dreaming run failed")
	}
	if err := runBucket.UpdateRun(run); err != nil {
		controllerLog.WithString("run_id", run.ID).WithError(err).
			Warn("failed to update run status")
	}
}

// processSubagentFlow handles runs that execute via lightweight-agent.
// It creates an agent with tool access, submits to AgentPool, and handles
// the response via OnComplete callback.
func (c *Controller) processSubagentFlow(run *models.Run, runBucket models.RunBucket) {
	// Get LLM from registry
	backend, err := c.backendRegistry.GetBackend("default")
	if err != nil || backend == nil {
		controllerLog.WithString("error_category", agent.SafeErrorCategory(err)).Error("default backend not found")
		_ = run.MarkFailed("default backend not available")
		if err := runBucket.UpdateRun(run); err != nil {
			controllerLog.WithString("run_id", run.ID).WithString("error_category", agent.SafeErrorCategory(err)).
				Warn("failed to update run status")
		}
		return
	}

	llm := backend.GetLLM()
	if llm == nil {
		controllerLog.Error("LLM not available from backend")
		_ = run.MarkFailed("LLM not available")
		if err := runBucket.UpdateRun(run); err != nil {
			controllerLog.WithString("run_id", run.ID).WithString("error_category", agent.SafeErrorCategory(err)).
				Warn("failed to update run status")
		}
		return
	}

	// Build history based on ForkContext setting. The construction layout is
	// captured alongside the messages so compaction boundaries travel with
	// the actual built context rather than being inferred later.
	built, err := c.buildScheduledContext(c.ctx, run, ctxbuild.WithChatTarget(backend.ChatOrigin()))
	if err != nil {
		controllerLog.WithString("run_id", run.ID).
			WithInt64("chat_id", run.ChatID).
			WithString("error_category", agent.SafeErrorCategory(err)).
			Error("fork context build failed, failing run")
		_ = run.MarkFailed(fmt.Sprintf(
			"failed to build scheduled subagent context for run %s (chat %d); check the system prompt file and chat storage, then retry",
			run.ID, run.ChatID,
		))
		if uerr := runBucket.UpdateRun(run); uerr != nil {
			controllerLog.WithString("run_id", run.ID).WithString("error_category", agent.SafeErrorCategory(uerr)).
				Warn("failed to update run status")
		}
		return
	}
	history := built.history

	// Create lightweight-agent with tool access. The executor is guard-wrapped
	// so tools excluded from subagent sessions are rejected at execution time;
	// the wrap covers both the fork and isolated branches because both share
	// this single construction site.
	guardedExecutor := agent.NewSubagentGuard(
		c.toolExecutor,
		agent.SubagentExcludedTools,
		fmt.Sprintf("cron run %s", run.ID),
	)

	// Build LLM options with tools. The schema array matches the execution
	// guard above: both derive from the shared exclusion list, so a tool
	// that would always be rejected never reaches the cron prompt.
	tools := c.toolExecutor.GetFilteredToolSchemas(agent.SubagentExcludedTools...)
	llmOpts := []llms.CallOption{
		llms.WithTools(tools),
		llms.WithThinkingBudget(16384),
		llms.WithReturnThinking(scheduledReplayReasoning),
		llms.WithThinkingMode(backend.GetThinkingMode()),
	}

	agentOpts := []agent.Option{
		// The cron run's own resolved backend capacity, so the run
		// reports its own utilization.
		agent.WithContextCapacity(int64(backend.ContextLength())),
	}
	appCfg := config.GetConfig()
	if scheduledCompactionEnabled(appCfg) {
		compactionSession, err := c.scheduledCompactionSession(appCfg, run, backend, built.layout, tools)
		if err != nil {
			controllerLog.WithString("run_id", run.ID).
				WithInt64("chat_id", run.ChatID).
				WithString("error_category", agent.SafeErrorCategory(err)).
				Error("scheduled subagent compaction setup failed, failing run")
			_ = run.MarkFailed(scheduledCompactionSetupFailureText())
			if uerr := runBucket.UpdateRun(run); uerr != nil {
				controllerLog.WithString("run_id", run.ID).WithString("error_category", agent.SafeErrorCategory(uerr)).
					Warn("failed to update run status")
			}
			return
		}
		agentOpts = append(agentOpts, agent.WithSessionCompactor(compactionSession.Session))
	}
	ag := agent.New(llm, guardedExecutor, agentOpts...)

	// Guard against injected executors reporting completion twice.
	var completeOnce sync.Once
	task := &AgentTask{
		ID:         run.ID,
		Agent:      ag,
		History:    &history,
		LLMOptions: llmOpts,
		OnComplete: func(result *AgentResult) {
			completeOnce.Do(func() {
				c.handleSubagentComplete(run, runBucket, result)
			})
		},
	}

	// Generate request ID for tool state isolation
	requestID := requeststate.GenerateRequestID(run.ChatID)
	// Both history branches execute on this one run-scoped context, so the
	// cron surface is bound once here.
	taskCtx := requeststate.WithToolScope(
		requeststate.SetRequestIDInContext(c.ctx, requestID),
		requeststate.ScopeCron,
	)

	// Submit to AgentExecutor (injected dependency)
	if err := c.agentExecutor.Submit(taskCtx, task); err != nil {
		controllerLog.WithString("run_id", run.ID).WithString("error_category", agent.SafeErrorCategory(err)).
			Warn("failed to submit to agent pool")
		switch {
		case errors.Is(err, ErrAgentPoolFull):
			// Full means admission was rejected. Undo the Running reservation
			// only in this case, since accepted work owns its callback.
			pending := *run
			pending.Status = models.StatusPending
			pending.StartedAt = nil
			if retryErr := runBucket.UpdateRun(&pending); retryErr == nil {
				controllerLog.WithString("run_id", run.ID).Warn("agent pool full, run returned to pending")
				return
			} else {
				controllerLog.WithString("run_id", run.ID).WithString("cause", cronCause(retryErr)).Error("failed to restore pending run after pool rejection")
			}
			_ = run.MarkFailed("agent pool full and retry could not be persisted")
		case errors.Is(err, ErrAgentPoolStopped):
			// Pool is shutting down
			controllerLog.WithString("run_id", run.ID).
				Error("agent pool stopped")
			_ = run.MarkFailed("agent pool stopped")
		case errors.Is(err, ErrInvalidAgentTask):
			// Invalid task configuration
			controllerLog.WithString("run_id", run.ID).WithString("error_category", agent.SafeErrorCategory(err)).
				Error("invalid task")
			_ = run.MarkFailed("invalid agent task")
		default:
			_ = run.MarkFailed("scheduled subagent could not be submitted to the agent pool; check pool health and application logs")
		}
		if err := runBucket.UpdateRun(run); err != nil {
			controllerLog.WithString("run_id", run.ID).WithString("error_category", agent.SafeErrorCategory(err)).
				Warn("failed to update run status")
		}
		return
	}

	controllerLog.
		WithString("run_id", run.ID).
		WithString("job_name", run.JobName).
		WithInt64("chat_id", run.ChatID).
		WithInt("prompt_length", len(run.Prompt)).
		WithBool("fork_context", run.ForkContext).
		WithString("agent", run.Agent).
		WithBool("silent", run.Silent).
		Info("subagent flow submitted")
}

// handleSubagentComplete processes the result of subagent execution.
// It updates the run status and sends the response to the chat.
func (c *Controller) handleSubagentComplete(
	run *models.Run,
	runBucket models.RunBucket,
	result *AgentResult,
) {
	if result.Error != nil {
		controllerLog.
			WithString("run_id", run.ID).
			WithString("error_category", agent.SafeErrorCategory(result.Error)).
			WithAny("duration", result.Duration).
			Warn("subagent execution failed")
		_ = run.MarkFailed(scheduledSubagentFailureText(result.Error))
	} else {
		// Extract response text
		responseText := extractResponseText(result.Response)
		_ = run.MarkCompleted(responseText)

		// Send response to chat
		c.sendResponseToChat(run.ChatID, responseText, run.Silent)
	}

	// Persist updated run
	if err := runBucket.UpdateRun(run); err != nil {
		controllerLog.WithString("run_id", run.ID).WithString("error_category", agent.SafeErrorCategory(err)).
			Warn("failed to update run after completion")
	}

	// Convergence point: fires once on both the success and failure branches.
	// Must sit here (after the if/else, before the final log) so a single call
	// records every outcome exactly once.
	c.observeSubagentDuration(run, result)

	controllerLog.
		WithString("run_id", run.ID).
		WithString("status", string(run.Status)).
		WithAny("duration", result.Duration).
		Info("subagent complete handled")
}

// observeSubagentDuration records the subagent execution duration on the
// subagent_duration_seconds histogram. The deferred recover isolates the
// metrics path: a panic here (e.g. a label-cardinality bug) is logged and
// swallowed so it never breaks run handling.
func (c *Controller) observeSubagentDuration(run *models.Run, result *AgentResult) {
	defer func() {
		if r := recover(); r != nil {
			controllerLog.WithString("panic_type", fmt.Sprintf("%T", r)).
				Warn("recovered panic while observing subagent duration metric")
		}
	}()

	// Skip zero/negative durations -- they would skew the histogram and carry
	// no signal (a nil result or an instantly-failed run has no meaningful
	// wall-clock).
	if result == nil || result.Duration <= 0 {
		return
	}

	// The cron path resolves the "default" backend in processSubagentFlow.
	// observeSubagentDuration does not receive the resolved backend, so the
	// literal matches what the registry resolves.
	metrics.SubagentDurationSeconds.
		WithLabelValues("default", cmp.Or(run.Agent, "general_purpose"), "true", cmp.Or(run.JobName, "none")).
		Observe(result.Duration.Seconds())
}

// scheduledCompactionEnabled reports whether the independent leaf compaction
// switch is on for scheduled RunAsSubagent runs.
func scheduledCompactionEnabled(appCfg *config.Config) bool {
	if appCfg == nil {
		return false
	}
	orchCfg := appCfg.GetOrchestratorConfig()
	return orchCfg != nil && orchCfg.Compaction.LeafEnabled
}

// scheduledCompactionSession builds fresh adaptive compaction state for one
// enabled scheduled subagent run, using the run's default working backend,
// effective tools, captured layout and a unique archive identity.
func (c *Controller) scheduledCompactionSession(
	appCfg *config.Config,
	run *models.Run,
	backend LLMBackend,
	layout sessioncompact.Layout,
	tools []llms.Tool,
) (*sessionrewrite.ApplicationSession, error) {
	orchCfg := appCfg.GetOrchestratorConfig()
	logger := logging.GetLogger().
		WithString("component", "cron-subagent").
		WithString("run_id", run.ID).
		WithInt64("chat_id", run.ChatID)
	if !scheduledToolsetCanReadFiles(tools) {
		logger.Warn("scheduled subagent compaction is enabled but the run toolset has no file-read tool; the agent cannot read compaction archives back")
	}
	return sessionrewrite.NewSession(sessionrewrite.SessionParams{
		Compaction:      orchCfg.Compaction,
		Registry:        c.backendRegistry.CoreRegistry(),
		Pool:            c.agentExecutor.Pool(),
		Running:         backend.CoreBackend(),
		BackendName:     backend.GetName(),
		ContextTokens:   backend.ContextLength(),
		MaxTokensHint:   backend.GetMaxTokens(),
		Tools:           tools,
		ReplayReasoning: scheduledReplayReasoning,
		Layout:          layout,
		Identity:        newScheduledCompactionIdentity(run),
		ChatID:          run.ChatID,
		Logger:          logger,
		TaskTimeout:     sessionrewrite.AgentPoolTaskTimeout(appCfg),
	})
}

// newScheduledCompactionIdentity builds a per-run archive identity that stays
// unique across retries, even when they start in the same clock tick.
func newScheduledCompactionIdentity(run *models.Run) string {
	return fmt.Sprintf(
		"cron_%d_%d_%d",
		run.ChatID,
		time.Now().UnixNano(),
		scheduledCompactionSequence.Add(1),
	)
}

// scheduledFileReadTools lists tool names that give a scheduled subagent
// read-back access to a compaction archive. This backs a warning heuristic,
// not a gate.
var scheduledFileReadTools = []string{
	"read_text_file",
	"read_multiple_text_files",
	"head_file",
	"tail_file",
	"read_file_lines",
	"read_file",
	"read_multiple_files",
}

// scheduledToolsetCanReadFiles reports whether any tool name matches a known
// file-read tool, including MCP-prefixed filesystem tools.
func scheduledToolsetCanReadFiles(tools []llms.Tool) bool {
	for _, tool := range tools {
		if tool.Function == nil {
			continue
		}
		for _, reader := range scheduledFileReadTools {
			if strings.Contains(tool.Function.Name, reader) {
				return true
			}
		}
	}
	return false
}

// scheduledSubagentFailureText maps terminal subagent failures to safe,
// actionable persisted text without exposing raw payloads or messages.
func scheduledSubagentFailureText(err error) string {
	switch {
	case errors.Is(err, agent.ErrContextCancelled), errors.Is(err, context.Canceled):
		return "scheduled subagent stopped: execution was canceled; no result was produced"
	case errors.Is(err, agent.ErrCompactionStorm):
		return "scheduled subagent failed: compaction storm - repeated ineffective compaction aborted the session"
	case errors.Is(err, agent.ErrMandatoryBudgetExceeded):
		return "scheduled subagent failed: mandatory session content exceeds the usable input budget after compaction; reduce the task or raise models[].context_length or lower orchestrator.compaction.generation_reserve"
	case errors.Is(err, agent.ErrCompactionStorageFailed):
		return "scheduled subagent failed: session compaction could not publish required archive files; check orchestrator.compaction.archive_dir permissions and available disk space"
	default:
		return fmt.Sprintf(
			"scheduled subagent failed: execution failed (%s); check the model backend and application logs",
			agent.SafeErrorCategory(err),
		)
	}
}

// scheduledCompactionSetupFailureText maps setup failures to safe persisted
// text without echoing configuration paths or backend error bodies.
func scheduledCompactionSetupFailureText() string {
	return "scheduled subagent compaction setup failed: check models, agent pool, backend registry, and orchestrator.compaction configuration"
}

// scheduledContext carries a built scheduled-subagent history together with
// the construction-owned layout that describes its protected and eligible
// regions.
type scheduledContext struct {
	history []llms.MessageContent
	layout  sessioncompact.Layout
}

// buildScheduledContext builds the constructed context and its layout for a
// scheduled subagent run. A fork failure is returned to the caller.
func (c *Controller) buildScheduledContext(ctx context.Context, run *models.Run, extraOpts ...ctxbuild.Option) (scheduledContext, error) {
	if run.ForkContext {
		return c.buildForkedContextWithLayout(ctx, run, extraOpts...)
	}
	mgr := ctxwiring.NewManager(c.repo, false, requeststate.ScopeCron)
	history := mgr.BuildMinimal(c.resolveIsolatedSystemPrompt(run), run.Prompt)
	return scheduledContext{
		history: history,
		layout:  sessioncompact.NewMinimalLayout(len(history)),
	}, nil
}

// buildForkedContextWithLayout assembles the full subagent context for a
// fork-mode run: the ctxbuild Build prefix for the run's chat (byte-identical
// to the main conversation path, merkle change detection disabled so Build is
// read-only and always ready), then the run's agent system message and one
// <loaded_skill> system message per frontmatter skill (only when the run
// names a resolvable agent), then the run prompt as the final human message.
//
// A Build error or an unexpected non-Ready status fails the run: no fallback
// context is built.
func (c *Controller) buildForkedContextWithLayout(ctx context.Context, run *models.Run, extraOpts ...ctxbuild.Option) (scheduledContext, error) {
	mgr := ctxwiring.NewManager(c.repo, false, requeststate.ScopeCron, extraOpts...)

	result, err := mgr.Build(ctx, run.ChatID)
	if err != nil {
		return scheduledContext{}, fmt.Errorf(
			"failed to build conversation context for run %s (chat %d): %w. Check that the system prompt file and chat storage are readable, then re-run the job",
			run.ID, run.ChatID, err,
		)
	}
	if result.Status != ctxbuild.BuildStatusReady {
		// Defensive: with merkle compaction disabled, Build can never return
		// a non-Ready status. This branch is intentionally not covered by
		// tests because the condition is unreachable.
		return scheduledContext{}, fmt.Errorf(
			"context build for run %s (chat %d) returned unexpected status %q (merkle compaction is disabled, status %q expected): this indicates a wiring bug, report it",
			run.ID, run.ChatID, result.Status, ctxbuild.BuildStatusReady,
		)
	}

	prefixCount := len(result.Messages)
	messages := result.Messages

	if run.Agent != "" {
		content, err := c.agentResolver.GetAgentContent(run.Agent)
		if err != nil {
			controllerLog.WithString("run_id", run.ID).
				WithString("agent", run.Agent).
				WithString("error_category", agent.SafeErrorCategory(err)).
				Warn("cron run agent not found, proceeding without agent message and skills")
		} else {
			messages = append(messages, llms.MessageContent{
				Role:  llms.ChatMessageTypeSystem,
				Parts: []llms.ContentPart{llms.TextContent{Text: content}},
			})
			messages = c.appendAgentSkillMessages(messages, run)
		}
	}

	history := append(messages, llms.MessageContent{
		Role:  llms.ChatMessageTypeHuman,
		Parts: []llms.ContentPart{llms.TextContent{Text: run.Prompt}},
	})
	layout := sessioncompact.NewForkLayout(sessioncompact.ForkCounts{
		ProtectedStatic:       result.Composition.ProtectedStatic,
		ProtectedPinnedMemory: result.Composition.ProtectedPinnedMemory,
		EligiblePriorSummary:  result.Composition.EligiblePriorSummary,
		ProtectedExamples:     result.Composition.ProtectedExamples,
		EligibleInherited:     result.Composition.EligibleInherited,
		ProtectedTask:         len(history) - prefixCount,
	})
	return scheduledContext{history: history, layout: layout}, nil
}

// appendAgentSkillMessages appends one <loaded_skill> system message per skill
// declared in the run agent's frontmatter. A skill that fails to load is
// skipped with a Warn; the run is never aborted for a skill failure.
func (c *Controller) appendAgentSkillMessages(messages []llms.MessageContent, run *models.Run) []llms.MessageContent {
	skillNames, err := c.agentResolver.GetAgentSkills(run.Agent)
	if err != nil {
		controllerLog.WithString("run_id", run.ID).
			WithString("agent", run.Agent).
			WithString("error_category", agent.SafeErrorCategory(err)).
			Warn("failed to resolve agent skill names, skipping skills")
		return messages
	}
	for _, skillName := range skillNames {
		skill, err := skills.GetLoader().GetSkill(skillName)
		if err != nil {
			controllerLog.WithString("skill", skillName).
				WithString("error_category", agent.SafeErrorCategory(err)).
				Warn("skill not found for agent, skipping")
			continue
		}
		messages = append(messages, llms.MessageContent{
			Role: llms.ChatMessageTypeSystem,
			Parts: []llms.ContentPart{llms.TextContent{
				Text: fmt.Sprintf("<loaded_skill name=\"%s\">\n%s\n</loaded_skill>", skillName, skill.Content),
			}},
		})
	}
	return messages
}

// resolveIsolatedSystemPrompt resolves the system prompt for a non-fork
// subagent run: the run's agent content with each frontmatter skill body
// folded in as a <loaded_skill> envelope when the run names a resolvable
// agent; otherwise the standard system prompt file content; if that file is
// unreadable, the last-resort default constant with a Warn. A skill that
// fails to load is skipped with a Warn; the run is never aborted for it.
func (c *Controller) resolveIsolatedSystemPrompt(run *models.Run) string {
	if run.Agent != "" {
		content, err := c.agentResolver.GetAgentContent(run.Agent)
		if err != nil {
			controllerLog.WithString("run_id", run.ID).
				WithString("agent", run.Agent).
				WithString("error_category", agent.SafeErrorCategory(err)).
				Warn("cron run agent not found, using standard system prompt")
		} else {
			return c.foldAgentSkillsIntoPrompt(content, run)
		}
	}

	promptPath := c.config.MainSystemPromptFilePath
	if promptPath != "" {
		data, err := os.ReadFile(promptPath)
		if err == nil && len(data) > 0 {
			return string(data)
		}
		controllerLog.WithString("path", promptPath).WithString("error_category", agent.SafeErrorCategory(err)).
			Warn("failed to read system prompt file, using last-resort default prompt")
	}
	return defaultSystemPrompt
}

// foldAgentSkillsIntoPrompt appends each successfully loaded frontmatter
// skill body to the agent content, wrapped in a <loaded_skill> envelope.
func (c *Controller) foldAgentSkillsIntoPrompt(agentContent string, run *models.Run) string {
	skillNames, err := c.agentResolver.GetAgentSkills(run.Agent)
	if err != nil {
		controllerLog.WithString("run_id", run.ID).
			WithString("agent", run.Agent).
			WithString("error_category", agent.SafeErrorCategory(err)).
			Warn("failed to resolve agent skill names, skipping skills")
		return agentContent
	}

	var sb strings.Builder
	sb.WriteString(agentContent)
	for _, skillName := range skillNames {
		skill, err := skills.GetLoader().GetSkill(skillName)
		if err != nil {
			controllerLog.WithString("skill", skillName).
				WithString("error_category", agent.SafeErrorCategory(err)).
				Warn("skill not found for agent, skipping")
			continue
		}
		fmt.Fprintf(&sb, "\n\n<loaded_skill name=\"%s\">\n%s\n</loaded_skill>", skillName, skill.Content)
	}
	return sb.String()
}

// extractResponseText extracts the text content from an LLM response.
func extractResponseText(resp *llms.ContentResponse) string {
	if resp == nil || len(resp.Choices) == 0 {
		return ""
	}

	choice := resp.Choices[0]
	return choice.Content
}

// sendResponseToChat delivers the execution result to the user.
// It sends the message via the ResponseSender interface.
func (c *Controller) sendResponseToChat(chatID int64, message string, silent bool) {
	if c.responseSender == nil {
		controllerLog.Error("response sender not initialized")
		return
	}

	msgType := models.MsgTypeCron
	if silent {
		msgType = models.MsgTypeInternalThinking
	}

	if err := c.responseSender.SendResponse(chatID, message, msgType); err != nil {
		controllerLog.WithInt64("chat_id", chatID).WithError(err).
			Warn("failed to send response to chat")
	}
}

// archiverLoop handles archival of completed runs to JSONL files.
// It runs on a separate ticker from the controller loop to avoid contention.
func (c *Controller) archiverLoop() {
	ticker := time.NewTicker(c.config.ArchiveInterval)
	defer ticker.Stop()

	for {
		select {
		case <-c.ctx.Done():
			controllerLog.Info("archiver loop stopping")
			return
		case <-ticker.C:
			controllerLog.Debug("archiver triggered via ticker")
			c.archiveOldRuns()
		}
	}
}

// archiveOldRuns finds and archives terminal runs older than ArchiveAfter.
// It writes runs to JSONL files (one per chat) and deletes them from storage.
func (c *Controller) archiveOldRuns() {
	start := time.Now()
	threshold := time.Now().Add(-c.config.ArchiveAfter)
	var totalArchived, totalErrors int

	defer func() {
		if totalArchived > 0 || totalErrors > 0 {
			controllerLog.
				WithAny("duration", time.Since(start)).
				WithInt("archived", totalArchived).
				WithInt("errors", totalErrors).
				WithAny("threshold", threshold).
				Info("archive cycle complete")
		}
	}()

	buckets, err := c.repo.GetBuckets()
	if err != nil {
		controllerLog.WithError(err).Warn("failed to get buckets for archival")
		return
	}

	for _, bucketName := range buckets {
		// Application-owned roots are not chat buckets; initializing
		// context state inside them would corrupt their namespace.
		if bboltstor.IsReservedApplicationRoot(bucketName) {
			continue
		}

		runBucket, err := c.repo.GetRunBucket(bucketName)
		if err != nil {
			controllerLog.WithString("bucket", bucketName).WithError(err).
				Warn("failed to get run bucket for archival")
			continue
		}

		// Fetch all runs and filter in memory
		allRuns, err := runBucket.ListAllRuns()
		if err != nil {
			controllerLog.WithString("bucket", bucketName).WithError(err).
				Warn("failed to list runs for archival")
			continue
		}

		// Filter to archivable runs (terminal status, old enough)
		archivableRuns := filterArchivableRuns(allRuns, threshold)

		if len(archivableRuns) == 0 {
			continue
		}

		// Archive runs for this bucket
		archived, errors := c.archiveRunsForBucket(bucketName, archivableRuns, runBucket)
		totalArchived += archived
		totalErrors += errors
	}
}

// archiveRunsForBucket writes runs to a JSONL file and deletes them from storage.
// Returns the count of archived runs and errors encountered.
// CRITICAL: Sync is called before delete to ensure durability.
func (c *Controller) archiveRunsForBucket(bucketName string, runs []*models.Run, runBucket models.RunBucket) (archived, errors int) {
	if len(runs) == 0 {
		return 0, 0
	}

	// Create archive file path: archiveDir/YYYY-MM-DD_bucketName.jsonl
	datePrefix := time.Now().Format("2006-01-02")
	archiveFileName := fmt.Sprintf("%s_%s.jsonl", datePrefix, bucketName)
	archivePath := filepath.Join(c.config.ArchiveDir, archiveFileName)

	// Open file for appending (creates if not exists)
	f, err := os.OpenFile(archivePath, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0644)
	if err != nil {
		controllerLog.WithString("path", archivePath).WithError(err).
			Error("failed to open archive file")
		return 0, len(runs)
	}
	defer func() { _ = f.Close() }()

	encoder := json.NewEncoder(f)

	// Phase 1: Write all runs to file
	var writtenRuns []*models.Run
	for _, run := range runs {
		if err := encoder.Encode(run); err != nil {
			controllerLog.
				WithString("run_id", run.ID).
				WithString("bucket", bucketName).
				WithError(err).
				Warn("failed to encode run to archive")
			errors++
			continue
		}
		writtenRuns = append(writtenRuns, run)
	}

	if len(writtenRuns) == 0 {
		return 0, errors
	}

	// Phase 2: Sync to ensure all data is durable on disk
	if err := f.Sync(); err != nil {
		controllerLog.WithString("path", archivePath).WithError(err).
			Error("failed to sync archive file")
		// Don't delete runs if sync fails - they'll be retried next cycle
		return 0, errors + len(writtenRuns)
	}

	// Phase 3: Delete runs only after successful sync
	for _, run := range writtenRuns {
		if err := runBucket.DeleteRun(run.ID); err != nil {
			controllerLog.
				WithString("run_id", run.ID).
				WithString("bucket", bucketName).
				WithError(err).
				Warn("failed to delete archived run")
			// Note: Run is archived but not deleted (idempotent on next cycle)
			continue
		}
		archived++
	}

	controllerLog.
		WithString("bucket", bucketName).
		WithInt("archived", archived).
		WithInt("errors", errors).
		WithString("file", archivePath).
		Info("bucket archive complete")

	return archived, errors
}
