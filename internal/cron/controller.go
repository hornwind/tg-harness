package cron

import (
	"context"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/skills"
	"github.com/hornwind/tg-harness/internal/models"
	agent "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/tmc/langchaingo/llms"
	"github.com/tmc/langchaingo/prompts"
)

const defaultSystemPrompt = "You are a helpful assistant executing a scheduled task."

// controllerLog is the logger for the controller component.
// Using a separate variable to avoid redeclaration with scheduler.go's log.
var controllerLog = logging.GetLogger().WithString("component", "controller")

// Matches msghandler.compactedContextKey -- keep in sync
const (
	cronCompactedContextKey = "compacted_context"
	cronPinnedMemoryKey     = "pinned_memory"
)

var cronRandSrc = rand.New(rand.NewSource(time.Now().UnixNano()))

// AgentPoolError types for error handling.
var (
	ErrAgentPoolFull    = errors.New("agent pool is full")
	ErrAgentPoolStopped = errors.New("agent pool is stopped")
	ErrInvalidAgentTask = errors.New("invalid agent task")
	ErrArchiveFailed    = errors.New("archive operation failed")
)

// resolveSystemPrompt determines the system prompt to use for a cron run.
// It follows a ForkContext-aware three-tier fallback chain:
//  1. If run.Agent is set and agent exists -> use agent's Content
//  2. If run.Agent is set but not found OR agent is empty:
//     a. If ForkContext=true -> try character prompt file -> defaultSystemPrompt
//     b. If ForkContext=false -> defaultSystemPrompt directly (spec Decision 1 item 3)
//  3. If all above fail -> use defaultSystemPrompt constant
//
// The agentResolver and mainSystemPromptFilePath are passed as parameters to
// avoid importing internal/ai/agents or pkg/config, which would create import cycles.
func resolveSystemPrompt(run *models.Run, agentResolver AgentResolver, mainSystemPromptFilePath string) string {
	// Tier 1: Try agent content
	if run.Agent != "" {
		content, err := agentResolver.GetAgentContent(run.Agent)
		if err == nil && content != "" {
			controllerLog.WithString("agent", run.Agent).Info("using agent content as system prompt")
			return content
		}
		controllerLog.WithString("agent", run.Agent).WithError(err).
			Warn("agent not found or empty, falling back to character prompt")
	}

	// ForkContext-aware branching (spec Decision 1 item 3):
	if !run.ForkContext && run.Agent == "" {
		controllerLog.Debug("no agent, no fork context, using default system prompt")
		return defaultSystemPrompt
	}

	// Tier 2: Try character prompt file
	if mainSystemPromptFilePath != "" {
		content, err := os.ReadFile(mainSystemPromptFilePath)
		if err == nil && len(content) > 0 {
			controllerLog.WithString("path", mainSystemPromptFilePath).Info("using character prompt file")
			return string(content)
		}
		controllerLog.WithString("path", mainSystemPromptFilePath).WithError(err).
			Warn("failed to read character prompt file, falling back to default")
	}

	// Tier 3: Default constant
	return defaultSystemPrompt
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

// BackendRegistry provides access to LLM backends.
// This interface abstracts the core.BackendRegistry to avoid import cycles.
type BackendRegistry interface {
	// GetBackend retrieves a backend by name.
	GetBackend(name string) (LLMBackend, error)
}

// LLMBackend provides access to an LLM instance.
// This interface abstracts the core.Backend to avoid import cycles.
type LLMBackend interface {
	// GetLLM returns the underlying LLM instance.
	GetLLM() LLM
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
	// ProcessToolCall executes a tool call and returns the result.
	ProcessToolCall(ctx context.Context, toolCall llms.ToolCall) (any, error)
}

// AgentExecutor executes agent tasks and delivers results via callback.
// This interface abstracts agentpool.AgentPool to avoid import cycles.
type AgentExecutor interface {
	// Submit submits an agent task for execution.
	// The OnComplete callback is called when execution finishes.
	Submit(ctx context.Context, task *AgentTask) error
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
				run.MarkFailed("interrupted by restart")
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
			controllerLog.Debug("controller triggered via ticker")
			c.reconcile()
		}
	}
}

// reconcile finds and processes all pending runs across all buckets.
func (c *Controller) reconcile() {
	start := time.Now()
	var totalPending, totalProcessed int

	defer func() {
		controllerLog.
			WithAny("duration", time.Since(start)).
			WithInt("pending_found", totalPending).
			WithInt("processed", totalProcessed).
			Info("reconciliation complete")
	}()

	buckets, err := c.repo.GetBuckets()
	if err != nil {
		controllerLog.WithError(err).Warn("failed to get buckets")
		return
	}

	for _, bucketName := range buckets {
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
		totalPending += len(pendingRuns)

		for _, run := range pendingRuns {
			c.processRun(run, runBucket)
			totalProcessed++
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

	// Route based on execution mode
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
			run.MarkFailed(fmt.Sprintf("panic: %v", r))
			runBucket.UpdateRun(run)
		}
	}()

	// Submit prompt via PromptSubmitter interface
	if err := c.promptSubmitter.SubmitPrompt(run.ChatID, run.Prompt); err != nil {
		controllerLog.
			WithString("run_id", run.ID).
			WithInt64("chat_id", run.ChatID).
			WithError(err).
			Warn("failed to submit prompt")
		run.MarkFailed("failed to submit prompt")
		runBucket.UpdateRun(run)
		return
	}

	// Mark as completed immediately (fire-and-forget)
	// The prompt has been sent to the LLM. The user will receive the
	// response through normal message handling. The cron system's job is done.
	run.MarkSubmitted("prompt submitted to queue")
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

// processSubagentFlow handles runs that execute via lightweight-agent.
// It creates an agent with tool access, submits to AgentPool, and handles
// the response via OnComplete callback.
func (c *Controller) processSubagentFlow(run *models.Run, runBucket models.RunBucket) {
	// Get LLM from registry
	backend, err := c.backendRegistry.GetBackend("default")
	if err != nil || backend == nil {
		controllerLog.WithError(err).Error("default backend not found")
		run.MarkFailed("default backend not available")
		runBucket.UpdateRun(run)
		return
	}

	llm := backend.GetLLM()
	if llm == nil {
		controllerLog.Error("LLM not available from backend")
		run.MarkFailed("LLM not available")
		runBucket.UpdateRun(run)
		return
	}

	// Resolve system prompt using three-tier fallback
	systemPrompt := resolveSystemPrompt(run, c.agentResolver, c.config.MainSystemPromptFilePath)

	// Build history based on ForkContext setting
	var history []llms.MessageContent
	if run.ForkContext {
		history = c.buildForkedContext(run.ChatID, systemPrompt, run.Prompt)
	} else {
		history = agent.BuildHistory(systemPrompt, run.Prompt, nil)
	}

	// Create lightweight-agent with tool access
	ag := agent.New(llm, c.toolExecutor)

	// Build LLM options with tools
	tools := c.toolExecutor.GetToolSchemas()
	llmOpts := []llms.CallOption{
		llms.WithTools(tools),
		llms.WithThinkingBudget(16384),
		llms.WithReturnThinking(true),
		llms.WithThinkingMode(llms.ThinkingModeHigh),
	}

	// Create AgentTask with OnComplete callback using local types
	task := &AgentTask{
		ID:         run.ID,
		Agent:      ag,
		History:    &history,
		LLMOptions: llmOpts,
		OnComplete: func(result *AgentResult) {
			c.handleSubagentComplete(run, runBucket, result)
		},
	}

	// Generate request ID for tool state isolation
	requestID := requeststate.GenerateRequestID(run.ChatID)
	taskCtx := requeststate.SetRequestIDInContext(c.ctx, requestID)

	// Submit to AgentExecutor (injected dependency)
	if err := c.agentExecutor.Submit(taskCtx, task); err != nil {
		controllerLog.WithString("run_id", run.ID).WithError(err).
			Warn("failed to submit to agent pool")
		switch {
		case errors.Is(err, ErrAgentPoolFull):
			// Pool is full, leave run as running for retry
			controllerLog.WithString("run_id", run.ID).
				Warn("agent pool full, will retry")
			return
		case errors.Is(err, ErrAgentPoolStopped):
			// Pool is shutting down
			controllerLog.WithString("run_id", run.ID).
				Error("agent pool stopped")
			run.MarkFailed("agent pool stopped")
		case errors.Is(err, ErrInvalidAgentTask):
			// Invalid task configuration
			controllerLog.WithString("run_id", run.ID).WithError(err).
				Error("invalid task")
			run.MarkFailed(err.Error())
		default:
			run.MarkFailed(err.Error())
		}
		runBucket.UpdateRun(run)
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
			WithError(result.Error).
			WithAny("duration", result.Duration).
			Warn("subagent execution failed")
		run.MarkFailed(result.Error.Error())
	} else {
		// Extract response text
		responseText := extractResponseText(result.Response)
		run.MarkCompleted(responseText)

		// Send response to chat
		c.sendResponseToChat(run.ChatID, responseText, run.Silent)
	}

	// Persist updated run
	if err := runBucket.UpdateRun(run); err != nil {
		controllerLog.WithString("run_id", run.ID).WithError(err).
			Warn("failed to update run after completion")
	}

	controllerLog.
		WithString("run_id", run.ID).
		WithString("status", string(run.Status)).
		WithAny("duration", result.Duration).
		Info("subagent complete handled")
}

// buildForkedContext constructs a full message history for forked runs by reading
// compacted context, pinned memory, message history, skills, and agents metadata
// from the chat's context bucket, then assembling them into []llms.MessageContent.
//
// Functions from msghandler, bboltstor, and agents are reimplemented inline
// because importing those packages creates an import cycle:
//
//	cron -> agents/msghandler/bboltstor -> config -> cron
func (c *Controller) buildForkedContext(chatID int64, systemPrompt string, prompt string) []llms.MessageContent {
	msgSlice := make([]*models.Message, 0, 100)

	bucketName := strconv.FormatInt(chatID, 10)
	ctxBkt, err := c.repo.GetCtxBucket(bucketName)
	if err != nil || ctxBkt == nil {
		controllerLog.WithInt64("chat_id", chatID).WithError(err).
			Warn("failed to get context bucket, using minimal history")
		return c.buildMinimalContext(systemPrompt, prompt)
	}

	// Read compacted context
	var compactedBytes []byte
	if cb, err := ctxBkt.Get(cronCompactedContextKey); err != nil {
		controllerLog.WithInt64("chat_id", chatID).WithError(err).
			Warn("failed to read compacted context")
	} else {
		compactedBytes = cb
	}

	// Read pinned memory
	var pinnedBytes []byte
	if pb, err := ctxBkt.Get(cronPinnedMemoryKey); err != nil {
		controllerLog.WithInt64("chat_id", chatID).WithError(err).
			Warn("failed to read pinned memory")
	} else {
		pinnedBytes = pb
	}

	// Get skills metadata
	skillMeta := skills.GetLoader().GetMeta()
	availableSkills := skills.FormatSkillsMetadata(skillMeta)

	// Get agents metadata via AgentResolver (avoids importing agents package)
	var availableAgents string
	if c.agentResolver != nil {
		availableAgents = c.agentResolver.FormatAgentsMetadata()
	}

	// Render system message using inline template (matches msghandler.PrepareSystemPromptMsg)
	sysMsg, err := cronPrepareSystemPromptMsg(
		systemPrompt,
		string(compactedBytes),
		string(pinnedBytes),
		availableSkills,
		availableAgents,
		skills.GetLoader().SkillsDir,
	)
	if err != nil {
		controllerLog.WithError(err).Warn("PrepareSystemPromptMsg failed, using bare system prompt")
		sysMsg = &models.Message{
			Role: "system",
			Text: systemPrompt,
		}
	}
	msgSlice = append(msgSlice, sysMsg)

	// Read and append message history
	if history, err := ctxBkt.GetCurrentContext(""); err != nil {
		controllerLog.WithInt64("chat_id", chatID).WithError(err).
			Warn("failed to read message history")
	} else if len(history) > 0 {
		msgSlice = append(msgSlice, history...)
	}

	// Wiki index injection — separate system message after history, before human message
	// if c.config.WikiDir != "" {
	// 	indexPath := filepath.Join(c.config.WikiDir, fmt.Sprintf("%d", chatID), "index.md")
	// 	if content, err := os.ReadFile(indexPath); err == nil {
	// 		wikiText := c.config.WikiIndexPrompt + "\n" + string(content)
	// 		msgSlice = append(msgSlice, &models.Message{
	// 			Role: "system",
	// 			Text: wikiText,
	// 		})
	// 	}
	// }
	if c.config.WikiDir != "" {
		indexPath := filepath.Join(c.config.WikiDir, fmt.Sprintf("%d", chatID), "index.md")
		if content, err := os.ReadFile(indexPath); err == nil {
			var wikiBuilder strings.Builder
			wikiBuilder.WriteString(c.config.WikiIndexPrompt)
			wikiBuilder.WriteByte('\n')
			wikiBuilder.WriteString("## Wiki Index: ")
			wikiBuilder.WriteString(filepath.Join(c.config.WikiDir, fmt.Sprintf("%d", chatID)))
			wikiBuilder.WriteByte('\n')
			wikiBuilder.Write(content)
			msgSlice = append(msgSlice, &models.Message{
				Role:     "system",
				Username: "wiki_index",
				Text:     wikiBuilder.String(),
			})
			log.Debug("Wiki index injected")
		}
	}

	// Convert through inline type pipeline (matches bboltstor + msghandler conversion)
	chatMsgs := cronModelToLangchainBatch(msgSlice)
	contents := cronChatMessagesToMessageContents(chatMsgs)

	// Append human message
	contents = append(contents, llms.TextParts(llms.ChatMessageTypeHuman, prompt))

	return contents
}

// buildMinimalContext constructs a minimal context with just system prompt and human message.
// Used as fallback when full context cannot be loaded.
func (c *Controller) buildMinimalContext(systemPrompt string, prompt string) []llms.MessageContent {
	return []llms.MessageContent{
		{
			Role:  llms.ChatMessageTypeSystem,
			Parts: []llms.ContentPart{llms.TextContent{Text: systemPrompt}},
		},
		{
			Role:  llms.ChatMessageTypeHuman,
			Parts: []llms.ContentPart{llms.TextContent{Text: prompt}},
		},
	}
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
	defer f.Close()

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

// ---------------------------------------------------------------------------
// Inline reimplementation of functions from msghandler and bboltstor.
// These are reimplemented here because importing those packages creates
// an import cycle: cron -> agents/msghandler/bboltstor -> config -> cron.
// Keep in sync with originals when those change.
// ---------------------------------------------------------------------------

// cronPrepareSystemPromptMsg creates a system prompt message.
// Reimplements msghandler.PrepareSystemPromptMsg to avoid import cycle.
func cronPrepareSystemPromptMsg(systemPrompt, context, memory, availableSkills, availableAgents, skillsPath string) (*models.Message, error) {
	if systemPrompt == "" {
		return nil, fmt.Errorf("system prompt is empty")
	}

	tpl := `
{{ .SystemPrompt }}

{{- if .Context }}
<context_summary>
{{ .Context }}
</context_summary>
{{ end }}

{{- if .PinnedMemory }}
<pinned_memory>
{{ .PinnedMemory }}
</pinned_memory>
{{ end }}

{{- if .AvailableSkills }}
Skills are located at {{ .SkillsPath }}/<skill-name>/SKILL.md. To use a skill, call the load_skill tool with the skill_name parameter. Each skill directory may contain additional files beyond SKILL.md.
<available_skills>
{{ .AvailableSkills }}
</available_skills>
{{ end }}

{{- if .AvailableAgents }}
<available_agents>
{{ .AvailableAgents }}
</available_agents>
{{ end }}
`
	values := map[string]any{
		"SystemPrompt":    systemPrompt,
		"Context":         context,
		"PinnedMemory":    memory,
		"AvailableSkills": availableSkills,
		"AvailableAgents": availableAgents,
		"SkillsPath":      skillsPath,
	}
	promptMsg, err := prompts.RenderTemplate(tpl, prompts.TemplateFormatGoTemplate, values)
	if err != nil {
		return nil, err
	}
	tpl = promptMsg

	return &models.Message{
		ID:   0,
		Role: "system",
		Text: tpl,
	}, nil
}

// cronMessageToText converts a Message to its text representation.
// This is a simplified version of utils.MessageToStringWithMeta that does not
// reference config.CharacterName (which would create an import cycle).
func cronMessageToText(msg models.Message) string {
	var builder strings.Builder
	if msg.RelatedMsg != "" {
		builder.WriteString(fmt.Sprintf("<related_message>\n%s\n</related_message>\n", msg.RelatedMsg))
		builder.WriteString("\n---\n")
	}
	if msg.Instructions != "" {
		builder.WriteString(fmt.Sprintf("<instructions>%s</instructions>\n", msg.Instructions))
	}
	if msg.Timestamp != "" {
		builder.WriteString(fmt.Sprintf("<timestamp>%s</timestamp>\n", msg.Timestamp))
	}
	if msg.Username != "" {
		builder.WriteString(fmt.Sprintf("<username>%s</username>\n", msg.Username))
	}
	if msg.Text != "" {
		builder.WriteString(msg.Text)
	}
	return builder.String()
}

// cronModelToLangchain converts an internal Message to LangChainGo format.
// Reimplements bboltstor.ModelToLangchain to avoid import cycle.
func cronModelToLangchain(msg *models.Message) llms.ChatMessage {
	if msg.Text == "" && len(msg.ToolCalls) == 0 {
		controllerLog.WithString("role", msg.Role).
			Warn("converting message with empty content")
	}

	if len(msg.ToolCalls) > 0 {
		return cronModelToLangchainWithToolCalls(msg)
	}

	return cronModelToLangchainTextOnly(msg)
}

func cronModelToLangchainTextOnly(msg *models.Message) llms.ChatMessage {
	switch msg.Role {
	case "user":
		return llms.GenericChatMessage{
			Content: cronMessageToText(*msg),
			Role:    msg.Role,
			Name:    msg.Username,
		}
	case "assistant":
		return llms.AIChatMessage{
			Content:          cronMessageToText(*msg),
			ReasoningContent: msg.ReasoningContent,
		}
	case "system":
		return llms.SystemChatMessage{
			Content: cronMessageToText(*msg),
		}
	case "tool":
		return llms.ToolChatMessage{
			Content: cronMessageToText(*msg),
		}
	case "function":
		return llms.FunctionChatMessage{
			Content: cronMessageToText(*msg),
		}
	default:
		return llms.GenericChatMessage{
			Content: cronMessageToText(*msg),
			Role:    msg.Role,
			Name:    msg.Username,
		}
	}
}

func cronModelToLangchainWithToolCalls(msg *models.Message) llms.ChatMessage {
	parts, err := cronUnmarshalToolCalls(msg.ToolCalls)
	if err != nil {
		controllerLog.WithString("role", msg.Role).WithError(err).
			Warn("failed to unmarshal ToolCalls, falling back to text-only")
		return cronModelToLangchainTextOnly(msg)
	}

	switch msg.Role {
	case "assistant":
		var toolCalls []llms.ToolCall
		for _, part := range parts {
			if tc, ok := part.(llms.ToolCall); ok {
				toolCalls = append(toolCalls, tc)
			}
		}
		return llms.AIChatMessage{
			Content:          cronMessageToText(*msg),
			ToolCalls:        toolCalls,
			ReasoningContent: msg.ReasoningContent,
		}
	case "tool":
		for _, part := range parts {
			if tcr, ok := part.(llms.ToolCallResponse); ok {
				return llms.ToolChatMessage{
					Content: tcr.Content,
					ID:      tcr.ToolCallID,
				}
			}
		}
		controllerLog.Warn("tool message has ToolCalls data but no ToolCallResponse, falling back to text-only")
		return cronModelToLangchainTextOnly(msg)
	default:
		controllerLog.WithString("role", msg.Role).
			Warn("unexpected role with ToolCalls, falling back to text-only")
		return cronModelToLangchainTextOnly(msg)
	}
}

func cronUnmarshalToolCalls(data json.RawMessage) ([]llms.ContentPart, error) {
	wrapped := fmt.Sprintf(`{"parts":%s}`, string(data))
	var mc llms.MessageContent
	if err := json.Unmarshal([]byte(wrapped), &mc); err != nil {
		return nil, fmt.Errorf("failed to unmarshal tool calls: %w", err)
	}
	return mc.Parts, nil
}

// cronModelToLangchainBatch converts multiple internal messages to LangChainGo format.
// Reimplements bboltstor.ModelToLangchainBatch to avoid import cycle.
func cronModelToLangchainBatch(messages []*models.Message) []llms.ChatMessage {
	if messages == nil {
		return nil
	}

	langchainMessages := make([]llms.ChatMessage, 0, len(messages))
	for _, msg := range messages {
		langchainMsg := cronModelToLangchain(msg)
		if langchainMsg != nil {
			langchainMessages = append(langchainMessages, langchainMsg)
		}
	}
	return langchainMessages
}

// cronChatMessagesToMessageContents converts []llms.ChatMessage to []llms.MessageContent.
// Reimplements msghandler.ChatMessagesToMessageContents to avoid import cycle.
func cronChatMessagesToMessageContents(messages []llms.ChatMessage) []llms.MessageContent {
	if messages == nil {
		return nil
	}

	messageContents := make([]llms.MessageContent, 0, len(messages))
	for _, msg := range messages {
		if msg == nil {
			continue
		}

		msgType := msg.GetType()

		// Handle AI messages with tool calls
		if aiMsg, ok := msg.(llms.AIChatMessage); ok && len(aiMsg.ToolCalls) > 0 {
			parts := []llms.ContentPart{}
			if aiMsg.Content != "" {
				parts = append(parts, llms.TextPart(aiMsg.Content))
			}
			for _, tc := range aiMsg.ToolCalls {
				parts = append(parts, tc)
			}
			mc := llms.MessageContent{
				Role:  msgType,
				Parts: parts,
			}
			if aiMsg.ReasoningContent != "" {
				mc.ReasoningContent = aiMsg.ReasoningContent
			}
			messageContents = append(messageContents, mc)
			continue
		}

		// Handle AI messages without tool calls (preserve ReasoningContent)
		if aiMsg, ok := msg.(llms.AIChatMessage); ok {
			mc := llms.MessageContent{
				Role:  msgType,
				Parts: []llms.ContentPart{llms.TextPart(aiMsg.Content)},
			}
			if aiMsg.ReasoningContent != "" {
				mc.ReasoningContent = aiMsg.ReasoningContent
			}
			messageContents = append(messageContents, mc)
			continue
		}

		// Handle tool messages with stored ID
		if toolMsg, ok := msg.(llms.ToolChatMessage); ok {
			mc := llms.MessageContent{
				Role: msgType,
				Parts: []llms.ContentPart{
					llms.ToolCallResponse{
						ToolCallID: toolMsg.ID,
						Content:    toolMsg.Content,
					},
				},
			}
			messageContents = append(messageContents, mc)
			continue
		}

		// Handle function messages (no stored ID, generate random)
		if msgType == llms.ChatMessageTypeFunction {
			messageContent := llms.MessageContent{
				Role: msgType,
				Parts: []llms.ContentPart{
					llms.ToolCallResponse{
						ToolCallID: cronRandHex(8),
						Content:    msg.GetContent(),
					},
				},
			}
			messageContents = append(messageContents, messageContent)
			continue
		}

		// Default: text-only conversion
		content := msg.GetContent()
		messageContent := llms.MessageContent{
			Role:  msgType,
			Parts: []llms.ContentPart{llms.TextPart(content)},
		}
		messageContents = append(messageContents, messageContent)
	}
	return messageContents
}

// cronRandHex returns a random hexadecimal string of length n.
// Reimplements msghandler.RandStringBytesMaskImprSrc to avoid import cycle.
func cronRandHex(n int) string {
	b := make([]byte, (n+1)/2)
	if _, err := cronRandSrc.Read(b); err != nil {
		panic(err)
	}
	return hex.EncodeToString(b)[:n]
}
