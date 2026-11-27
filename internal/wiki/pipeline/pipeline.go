package pipeline

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/wiki/compiler"
	"github.com/hornwind/tg-harness/internal/wiki/linter"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	"golang.org/x/sync/semaphore"
)

// Cooldown duration between auto-trigger runs for the same chat.
// Spec says 60 minutes.
const defaultCooldown = 60 * time.Minute

// Pipeline orchestrates the lint-then-compile wiki workflow with per-chat cooldown.
type Pipeline struct {
	lastRun         sync.Map            // map[int64]time.Time -- per-chat cooldown tracking
	sem             *semaphore.Weighted // bounds concurrent periodic-triggered compilations
	done            chan struct{}       // closed to signal timer goroutine to stop
	PostCompileFunc func(chatID int64)  // called after successful Compile()
}

var (
	instance *Pipeline
	once     sync.Once
)

// Get returns the singleton Pipeline instance.
func Get() *Pipeline {
	once.Do(func() {
		instance = &Pipeline{
			sem:  semaphore.NewWeighted(3),
			done: make(chan struct{}),
		}
		instance.startPeriodicTimer()
	})
	return instance
}

// TriggerWikiPipeline runs lint-then-compile for the given chat.
// Designed for fire-and-forget goroutine invocation.
// Handles panic recovery, config gating, and cooldown internally.
func (p *Pipeline) TriggerWikiPipeline(chatID int64) {
	// Panic recovery -- goroutine must not crash the process.
	defer func() {
		if r := recover(); r != nil {
			logging.GetLogger().
				WithString("component", "wiki-pipeline").
				WithString("chatID", fmt.Sprintf("%d", chatID)).
				WithAny("panic", r).
				Error("Wiki pipeline recovered from panic")
		}
	}()

	// Nil config guard.
	cfg := config.GetConfig()
	if cfg == nil {
		return
	}

	// Config gate: both toggles must be true.
	if !cfg.ChatWiki.Enabled || !cfg.ChatWiki.AutoCompile {
		return
	}

	// Per-chat cooldown check.
	chatIDStr := fmt.Sprintf("%d", chatID)
	if last, ok := p.lastRun.Load(chatID); ok {
		if time.Since(last.(time.Time)) < defaultCooldown {
			logging.GetLogger().
				WithString("component", "wiki-pipeline").
				WithString("chatID", chatIDStr).
				Debug("Wiki pipeline skipped: cooldown active")
			return
		}
	}

	// Record run time before work begins.
	p.lastRun.Store(chatID, time.Now())

	// Resolve chat-specific wiki directory.
	chatWikiDir := filepath.Join(cfg.ChatWiki.WikiDir, chatIDStr)

	// Lint: structural checks only (no LLM semantic check).
	findings := linter.RunStructuralChecks(chatWikiDir)
	report := linter.FormatReport(findings)
	if err := linter.WriteReport(chatWikiDir, report); err != nil {
		logging.GetLogger().
			WithString("component", "wiki-pipeline").
			WithString("chatID", chatIDStr).
			WithError(err).
			Warn("Wiki pipeline: failed to write lint report")
	}

	// Compile with timeout from config.
	timeout, err := time.ParseDuration(cfg.ChatWiki.Timeout)
	if err != nil {
		logging.GetLogger().
			WithString("component", "wiki-pipeline").
			WithError(err).
			Error("Wiki pipeline: invalid timeout config, using default 1200s")
		timeout = 1200 * time.Second
	}

	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()

	if err := compiler.Compile(ctx, chatID); err != nil {
		if errors.Is(err, compiler.ErrNoPagesUpdated) {
			logging.GetLogger().
				WithString("component", "wiki-pipeline").
				WithString("chatID", chatIDStr).
				Warn("Wiki pipeline: agent completed but no pages updated")
		} else {
			logging.GetLogger().
				WithString("component", "wiki-pipeline").
				WithString("chatID", chatIDStr).
				WithError(err).
				Error("Wiki pipeline: compilation failed")
		}
		return
	}

	if p.PostCompileFunc != nil {
		p.PostCompileFunc(chatID)
	}

	logging.GetLogger().
		WithString("component", "wiki-pipeline").
		WithString("chatID", chatIDStr).
		Debug("Wiki pipeline completed")
}

// startPeriodicTimer launches the background goroutine that periodically
// checks all known chats for new archives and triggers compilation.
// Called once from Get().
func (p *Pipeline) startPeriodicTimer() {
	cfg := config.GetConfig()

	interval := 60 * time.Minute
	if cfg != nil && cfg.ChatWiki.AutoCompileInterval != "" {
		if parsed, err := time.ParseDuration(cfg.ChatWiki.AutoCompileInterval); err == nil {
			interval = parsed
		} else {
			logging.GetLogger().
				WithString("component", "wiki-pipeline").
				WithString("auto_compile_interval", cfg.ChatWiki.AutoCompileInterval).
				WithError(err).
				Warn("Wiki pipeline: invalid auto_compile_interval, defaulting to 60m")
		}
	}

	ticker := time.NewTicker(interval)
	go func() {
		defer func() {
			if r := recover(); r != nil {
				logging.GetLogger().
					WithString("component", "wiki-pipeline").
					WithAny("panic", r).
					Error("Wiki periodic timer goroutine recovered from panic")
			}
		}()

		// Wait one full interval before the first check.
		select {
		case <-time.After(interval):
		case <-p.done:
			ticker.Stop()
			return
		}

		for {
			select {
			case <-ticker.C:
				p.periodicCheck()
			case <-p.done:
				ticker.Stop()
				return
			}
		}
	}()
}

// periodicCheck runs on each timer tick. It discovers chat directories,
// checks for unindexed archives, and triggers compilation for those that
// have new files. Concurrent compilations are bounded by the semaphore.
func (p *Pipeline) periodicCheck() {
	cfg := config.GetConfig()
	if cfg == nil {
		return
	}
	if !cfg.ChatWiki.Enabled || !cfg.ChatWiki.AutoCompile {
		return
	}

	chatIDs := discoverChatIDs()
	if len(chatIDs) == 0 {
		return
	}

	var triggered int
	for _, chatID := range chatIDs {
		chatWikiDir := filepath.Join(cfg.ChatWiki.WikiDir, fmt.Sprintf("%d", chatID))

		meta, err := compiler.ReadMeta(chatWikiDir)
		if err != nil {
			logging.GetLogger().
				WithString("component", "wiki-pipeline").
				WithString("chatID", fmt.Sprintf("%d", chatID)).
				WithError(err).
				Warn("Wiki periodic check: failed to read meta, skipping chat")
			continue
		}

		newFiles, err := compiler.FindNewArchives(chatID, meta)
		if err != nil {
			logging.GetLogger().
				WithString("component", "wiki-pipeline").
				WithString("chatID", fmt.Sprintf("%d", chatID)).
				WithError(err).
				Warn("Wiki periodic check: failed to check archives, skipping chat")
			continue
		}

		if len(newFiles) == 0 {
			continue
		}

		triggered++
		go func(id int64) {
			if !p.sem.TryAcquire(1) {
				return
			}
			defer p.sem.Release(1)
			p.TriggerWikiPipeline(id)
		}(chatID)
	}

	logging.GetLogger().
		WithString("component", "wiki-pipeline").
		WithInt("total_chats", len(chatIDs)).
		WithInt("triggered", triggered).
		Debug("Wiki periodic check completed")
}

// discoverChatIDs scans the ./archive directory for subdirectories matching
// the pattern context_<chatID> and returns the parsed chat IDs.
// Returns nil if the directory does not exist or contains no valid entries.
func discoverChatIDs() []int64 {
	entries, err := os.ReadDir("./archive")
	if err != nil {
		return nil
	}

	var chatIDs []int64
	for _, entry := range entries {
		if !entry.IsDir() {
			continue
		}
		name := entry.Name()
		suffix, ok := strings.CutPrefix(name, "context_")
		if !ok {
			continue
		}
		chatID, err := strconv.ParseInt(suffix, 10, 64)
		if err != nil || chatID == 0 {
			logging.GetLogger().
				WithString("component", "wiki-pipeline").
				WithString("dir", name).
				Warn("discoverChatIDs: skipping directory with invalid chat ID suffix")
			continue
		}
		chatIDs = append(chatIDs, chatID)
	}
	return chatIDs
}
