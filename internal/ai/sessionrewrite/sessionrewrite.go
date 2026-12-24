// Package sessionrewrite connects adaptive session compaction with the
// application-owned summary candidate resolver and shared agent pool. It keeps
// backend selection out of the generic sessioncompact package.
package sessionrewrite

import (
	"context"
	"errors"
	"fmt"

	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/summaryroute"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

// Config supplies the application summary dependencies for one session.
// TaskTimeout is the effective agent_pool.task_timeout; zero selects the pool
// default of sixty minutes. Single-directory publication requires an
// ArchiveWriter that also implements ResultWriter or a paired ResultWriter
// targeting the same directory; otherwise archive and result writers may
// publish into separate directories.
type Config struct {
	LimitPolicy   sessioncompact.LimitInput
	Resolver      *summaryroute.Resolver
	Running       *core.Backend
	CleanupPrompt string
	ArchiveDir    string
	Identity      string
	ChatID        int64
	Logger        *logging.Logger
	TaskTimeout   time.Duration
	ArchiveWriter sessioncompact.ArchiveWriter
	ResultWriter  sessioncompact.ResultWriter
}

// Rewriter runs summary-backed session rewrites through the shared resolver.
// It is safe to reuse sequentially for one session. BindSingleGeneration
// installs cleanup only while the compactor hook runs.
type Rewriter struct {
	base   *sessioncompact.SummaryRewriter
	inline lightweight.SingleGenerationOperation
}

var _ sessioncompact.Rewriter = (*Rewriter)(nil)

// New builds a summary-backed session rewriter over the configured resolver.
// The resolver is required; Running may be nil when no session backend is
// known.
func New(cfg Config) (*Rewriter, error) {
	if cfg.Resolver == nil {
		return nil, fmt.Errorf("session rewriter requires a summary resolver")
	}
	rewriter := &Rewriter{}
	runner := resolverRunner{
		resolver: cfg.Resolver,
		policy:   cfg.LimitPolicy,
		running:  cfg.Running,
		inline:   func() lightweight.SingleGenerationOperation { return rewriter.inline },
		logger:   cfg.Logger,
		identity: cfg.Identity,
		chatID:   cfg.ChatID,
	}
	base, err := sessioncompact.NewSummaryRewriter(sessioncompact.SummaryRewriterConfig{
		SummaryRunner: runner,
		ArchiveWriter: cfg.ArchiveWriter,
		ResultWriter:  cfg.ResultWriter,
		CleanupPrompt: cfg.CleanupPrompt,
		ArchiveDir:    cfg.ArchiveDir,
		Identity:      cfg.Identity,
		ChatID:        cfg.ChatID,
		Logger:        cfg.Logger,
		TaskTimeout:   cfg.TaskTimeout,
	})
	if err != nil {
		return nil, err
	}
	rewriter.base = base
	return rewriter, nil
}

// Rewrite implements sessioncompact.Rewriter.
func (r *Rewriter) Rewrite(ctx context.Context, input sessioncompact.RewriteInput) (sessioncompact.RewriteResult, error) {
	return r.base.Rewrite(ctx, input)
}

// BindSingleGeneration supplies cleanup for the current compactor hook.
func (r *Rewriter) BindSingleGeneration(operation lightweight.SingleGenerationOperation) {
	r.inline = operation
}

type resolverRunner struct {
	policy   sessioncompact.LimitInput
	resolver *summaryroute.Resolver
	running  *core.Backend
	inline   func() lightweight.SingleGenerationOperation
	logger   *logging.Logger
	identity string
	chatID   int64
}

func (r resolverRunner) Begin() sessioncompact.SummaryOperation {
	operation := r.resolver.Begin(r.running)
	if r.logger != nil && operation != nil {
		for _, skipped := range operation.Skipped() {
			log := r.logger.
				WithString("component", "sessioncompact").
				WithString("backend", skipped.Backend).
				WithString("source", string(skipped.Source)).
				WithString("reason", string(skipped.Reason))
			if r.identity != "" {
				log = log.WithString("session_id", r.identity)
			}
			if r.chatID != 0 {
				log = log.WithInt64("chat_id", r.chatID)
			}
			log.Warn("summary backend candidate skipped")
		}
	}
	return &routeOperation{
		operation: operation,
		policy:    r.policy,
		inline:    r.inline,
	}
}

type routeOperation struct {
	policy    sessioncompact.LimitInput
	operation *summaryroute.Operation
	inline    func() lightweight.SingleGenerationOperation
}

func (o *routeOperation) Current() (sessioncompact.SummaryTarget, bool) {
	if o.operation == nil {
		return sessioncompact.SummaryTarget{}, false
	}
	target, ok := o.operation.Current()
	if !ok {
		return sessioncompact.SummaryTarget{}, false
	}
	converted := summaryTarget(target)
	if o.policy.TargetRatio > 0 {
		policy := o.policy
		policy.Backend = target.Name
		policy.ContextTokens = target.Capacity
		policy.MaxTokensHint = target.MaxTokens
		limits, err := sessioncompact.ComputeLimits(policy, nil)
		if err == nil {
			converted.InputLimit = limits.InputLimitTokens
		} else {
			converted.InputLimit = -1
		}
	}
	return converted, true
}

func (o *routeOperation) Generate(ctx context.Context, messages []llms.MessageContent) (sessioncompact.SummaryResult, error) {
	if o.operation == nil {
		return sessioncompact.SummaryResult{}, summaryroute.ErrExhausted
	}
	var inline lightweight.SingleGenerationOperation
	if o.inline != nil {
		inline = o.inline()
	}
	result, err := o.operation.Generate(ctx, messages, inline)
	if err != nil {
		if attempt, ok := errors.AsType[*summaryroute.AttemptError](err); ok && attempt != nil {
			return sessioncompact.SummaryResult{}, &sessioncompact.SummaryAttemptError{
				Failure:   summaryFailure(attempt.Failure),
				Exhausted: attempt.Exhausted,
			}
		}
		return sessioncompact.SummaryResult{}, err
	}
	return sessioncompact.SummaryResult{
		Text:   result.Text,
		Target: summaryTarget(result.Target),
		Usage:  summaryUsage(result.Usage),
	}, nil
}

func (o *routeOperation) RejectCurrent(kind sessioncompact.SummaryFailureKind, cause error) {
	if o.operation == nil {
		return
	}
	o.operation.RejectCurrent(routeFailureKind(kind), cause)
}

func summaryTarget(target summaryroute.Target) sessioncompact.SummaryTarget {
	return sessioncompact.SummaryTarget{
		Name:      target.Name,
		Source:    string(target.Source),
		Capacity:  target.Capacity,
		MaxTokens: target.MaxTokens,
	}
}

func summaryFailure(failure summaryroute.AttemptFailure) sessioncompact.SummaryFailure {
	return sessioncompact.SummaryFailure{
		Backend: failure.Backend,
		Source:  string(failure.Source),
		Kind:    summaryFailureKind(failure.Kind),
		Err:     failure.Err,
		Usage:   summaryUsage(failure.Usage),
	}
}

func summaryFailureKind(kind summaryroute.FailureKind) sessioncompact.SummaryFailureKind {
	switch kind {
	case summaryroute.FailureTimeout:
		return sessioncompact.SummaryFailureTimeout
	case summaryroute.FailureEmptyOutput:
		return sessioncompact.SummaryFailureEmptyOutput
	case summaryroute.FailureWindow:
		return sessioncompact.SummaryFailureWindow
	default:
		return sessioncompact.SummaryFailureGeneration
	}
}

func routeFailureKind(kind sessioncompact.SummaryFailureKind) summaryroute.FailureKind {
	switch kind {
	case sessioncompact.SummaryFailureGeneration:
		return summaryroute.FailureGeneration
	case sessioncompact.SummaryFailureTimeout:
		return summaryroute.FailureTimeout
	case sessioncompact.SummaryFailureEmptyOutput:
		return summaryroute.FailureEmptyOutput
	default:
		return summaryroute.FailureWindow
	}
}

func summaryUsage(usage summaryroute.Usage) sessioncompact.SummaryUsage {
	return sessioncompact.SummaryUsage{
		PromptTokens:       usage.PromptTokens,
		CompletionTokens:   usage.CompletionTokens,
		TotalTokens:        usage.TotalTokens,
		PromptReported:     usage.PromptReported,
		CompletionReported: usage.CompletionReported,
		TotalReported:      usage.TotalReported,
	}
}

func (o *routeOperation) ResetRegion() {
	if o.operation != nil {
		o.operation.ResetRegion()
	}
}
