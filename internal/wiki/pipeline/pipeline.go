package pipeline

import (
	"context"
	"fmt"
	"path/filepath"
	"sync"
	"time"

	"github.com/hornwind/tg-harness/internal/wiki/compiler"
	"github.com/hornwind/tg-harness/internal/wiki/linter"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Cooldown duration between auto-trigger runs for the same chat.
// Spec says 30 minutes.
const defaultCooldown = 30 * time.Minute

// Pipeline orchestrates the lint-then-compile wiki workflow with per-chat cooldown.
type Pipeline struct {
	lastRun sync.Map // map[int64]time.Time -- per-chat cooldown tracking
}

var (
	instance *Pipeline
	once     sync.Once
)

// Get returns the singleton Pipeline instance.
func Get() *Pipeline {
	once.Do(func() {
		instance = &Pipeline{}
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
			Error("Wiki pipeline: invalid timeout config, using default 600s")
		timeout = 600 * time.Second
	}

	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	defer cancel()

	if err := compiler.Compile(ctx, chatID); err != nil {
		logging.GetLogger().
			WithString("component", "wiki-pipeline").
			WithString("chatID", chatIDStr).
			WithError(err).
			Error("Wiki pipeline: compilation failed")
	}

	logging.GetLogger().
		WithString("component", "wiki-pipeline").
		WithString("chatID", chatIDStr).
		Debug("Wiki pipeline completed")
}
