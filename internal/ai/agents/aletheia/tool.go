package aletheia

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
)

const (
	DefaultSolveTimeout = 40 * time.Minute
	cleanupInterval     = 10 * time.Minute
	cleanupAge          = 1 * time.Hour // Only cleanup semaphores older than this
)

var (
	ErrSolveInProgress = errors.New("solve already in progress for this chat")
)

// semaphoreEntry wraps a semaphore with metadata for cleanup
type semaphoreEntry struct {
	ch        chan struct{}
	createdAt time.Time
}

// Tool wraps the Aletheia agent as a LangChain tool.
// Config is cached at creation time for efficiency.
type Tool struct {
	cfg *Config

	// semaphores stores per-chat semaphores using sync.Map for lock-free reads
	semaphores sync.Map // map[int64]*semaphoreEntry

	// cleanupMu protects cleanup operations to prevent TOCTOU races
	cleanupMu sync.Mutex

	// inFlight tracks cancel functions for active solve operations
	inFlight   map[int64]context.CancelFunc
	inFlightMu sync.RWMutex

	// cleanup lifecycle
	stopCleanup chan struct{}
	wg          sync.WaitGroup

	log *logging.Logger
}

// NewTool creates a new Aletheia tool from application config.
// If appCfg is nil, uses default configuration.
func NewTool(appCfg *config.AletheiaConfig) *Tool {
	logger := logging.GetLogger()

	if appCfg == nil {
		logger.Warn("aletheia: nil config provided, using defaults")
		d := config.DefaultAletheiaConfig()
		appCfg = &d
	}
	t := &Tool{
		cfg:         convertConfig(appCfg),
		stopCleanup: make(chan struct{}),
		inFlight:    make(map[int64]context.CancelFunc),
		log:         logger,
	}
	t.startCleanup()
	return t
}

// convertConfig transforms application config to the legacy agent config.
// The iteration cap and approval score use their former defaults because the
// replacement schema defines solver steps and discrete verdicts instead.
// The parsed timeout is clamped to the legacy validator's 10-600 second range;
// the legacy Solve loop keeps its own default deadline.
func convertConfig(appCfg *config.AletheiaConfig) *Config {
	timeoutSec := 300
	if d, err := appCfg.GetTimeout(); err == nil {
		timeoutSec = min(max(int(d.Seconds()), 10), 600)
	}

	return &Config{
		MaxIterations:    5,
		Threshold:        0.8,
		TimeoutSeconds:   timeoutSec,
		GeneratorBackend: appCfg.GeneratorBackend,
		VerifierBackend:  appCfg.VerifierBackend,
		ReviserBackend:   appCfg.ReviserBackend,
	}
}

// getSemaphore returns the semaphore for a chat, creating one if needed.
// Uses mutex to coordinate with cleanup and prevent TOCTOU races.
func (t *Tool) getSemaphore(chatID int64) *semaphoreEntry {
	// Fast path: check without lock
	if entry, ok := t.semaphores.Load(chatID); ok {
		return entry.(*semaphoreEntry)
	}

	// Slow path: create with mutex to coordinate with cleanup
	t.cleanupMu.Lock()
	// Double-check after acquiring lock
	if entry, ok := t.semaphores.Load(chatID); ok {
		t.cleanupMu.Unlock()
		return entry.(*semaphoreEntry)
	}
	entry := &semaphoreEntry{
		ch:        make(chan struct{}, 1),
		createdAt: time.Now(),
	}
	t.semaphores.Store(chatID, entry)
	t.cleanupMu.Unlock()
	return entry
}

// startCleanup begins the periodic cleanup goroutine.
func (t *Tool) startCleanup() {
	t.wg.Add(1)
	go func() {
		defer t.wg.Done()
		ticker := time.NewTicker(cleanupInterval)
		defer ticker.Stop()

		for {
			select {
			case <-ticker.C:
				t.doCleanup()
			case <-t.stopCleanup:
				return
			}
		}
	}()
}

// doCleanup removes old idle semaphores.
// Only deletes entries that are both idle AND older than cleanupAge.
// Uses mutex to prevent TOCTOU race between Delete and semaphore release.
func (t *Tool) doCleanup() {
	// Collect keys to delete (can't delete while Range is active with mutex)
	var toDelete []int64
	var entriesToRelease []*semaphoreEntry

	t.cleanupMu.Lock()
	t.semaphores.Range(func(key, value any) bool {
		entry := value.(*semaphoreEntry)
		// Only delete if: idle AND old enough (1 hour grace period)
		if time.Since(entry.createdAt) > cleanupAge {
			select {
			case entry.ch <- struct{}{}:
				// Was idle, we acquired it - mark for deletion
				toDelete = append(toDelete, key.(int64))
				entriesToRelease = append(entriesToRelease, entry)
			default:
				// Was busy, skip
			}
		}
		return true
	})

	// Delete all marked entries while holding the lock
	for _, key := range toDelete {
		t.semaphores.Delete(key)
	}
	t.cleanupMu.Unlock()

	// Release semaphores after unlocking to allow immediate reuse if needed
	for _, entry := range entriesToRelease {
		<-entry.ch
	}
}

// Stop halts the cleanup goroutine and cancels all in-flight solve operations.
// Call during application shutdown for graceful termination.
func (t *Tool) Stop() {
	// Cancel all in-flight operations
	t.inFlightMu.Lock()
	for chatID, cancel := range t.inFlight {
		cancel()
		delete(t.inFlight, chatID)
		t.log.WithInt64("chat_id", chatID).Info("aletheia: canceled in-flight solve during shutdown")
	}
	t.inFlightMu.Unlock()

	// Stop cleanup goroutine
	close(t.stopCleanup)
	t.wg.Wait()
}

func (t *Tool) Name() string { return "aletheia_solve" }

func (t *Tool) Description() string {
	return "Use for complex problem-solving requiring iterative verification and refinement. " +
		"The agent generates solutions, verifies quality, and revises until meeting the threshold."
}

func (t *Tool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        t.Name(),
			Description: t.Description(),
			Parameters: map[string]any{
				"type": "object",
				"properties": map[string]any{
					"problem": map[string]any{
						"type":        "string",
						"description": "The problem statement to solve",
					},
				},
				"required": []string{"problem"},
			},
		},
	}
}

func (t *Tool) ValidateParameters(params map[string]any) error {
	if params == nil {
		return fmt.Errorf("parameters cannot be nil")
	}
	p, ok := params["problem"].(string)
	if !ok {
		return fmt.Errorf("problem must be a string")
	}
	if p == "" {
		return fmt.Errorf("problem cannot be empty")
	}
	return nil
}

func (t *Tool) Call(ctx context.Context, input string) (string, error) {
	var params struct {
		Problem string `json:"problem"`
	}
	if err := json.Unmarshal([]byte(input), &params); err != nil {
		return "", fmt.Errorf("parse input: %w", err)
	}

	chatID, ok := requeststate.GetChatIDFromContext(ctx)
	if !ok {
		return "", fmt.Errorf("chat ID not in context")
	}

	t.log.WithInt64("chat_id", chatID).WithString("problem", params.Problem).Info("aletheia: tool invoked")

	entry := t.getSemaphore(chatID)

	// Non-blocking acquisition
	select {
	case entry.ch <- struct{}{}:
		// Acquired
	default:
		return "", ErrSolveInProgress
	}

	// Create cancellable context for this solve
	// Use incoming ctx as base to preserve context values (e.g., request ID)
	solveCtx, cancel := context.WithTimeout(ctx, DefaultSolveTimeout)

	// Track in-flight operation
	t.inFlightMu.Lock()
	t.inFlight[chatID] = cancel
	t.inFlightMu.Unlock()

	// Spawn background goroutine
	go func(chatID int64, problem string, cfg *Config, sem chan struct{}) {
		defer func() {
			// Release semaphore
			<-sem

			// Remove from in-flight tracking
			t.inFlightMu.Lock()
			delete(t.inFlight, chatID)
			t.inFlightMu.Unlock()

			// Recover from panic
			if r := recover(); r != nil {
				t.log.WithInt64("chat_id", chatID).
					WithAny("panic", r).
					Error("aletheia: panic in background solve")
			}
		}()

		defer cancel()

		t.log.WithInt64("chat_id", chatID).Info("aletheia: starting background solve")

		if err := Solve(solveCtx, chatID, problem, "", cfg); err != nil {
			t.log.WithInt64("chat_id", chatID).WithError(err).
				Error("aletheia: background solve failed")
			return
		}

		t.log.WithInt64("chat_id", chatID).Info("aletheia: background solve completed")
	}(chatID, params.Problem, t.cfg, entry.ch)

	return "Problem-solving request accepted. I'm working on your solution and will deliver it shortly.", nil
}

func (t *Tool) HasRequestScopedState() bool { return false }
