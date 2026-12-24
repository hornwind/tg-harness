package sessionrewrite

import (
	"fmt"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/summaryroute"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/contextestimator"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

const defaultAgentPoolTaskTimeout = 60 * time.Minute

// SessionParams supplies the application-owned inputs for one adaptive
// compaction session. The caller supplies the actual working backend and the
// effective request tools; limit planning, reminder reservations, resolver
// routing and session state construction stay here.
type SessionParams struct {
	Compaction      config.CompactionConfig
	Registry        *core.BackendRegistry
	Pool            *agentpool.AgentPool
	Running         *core.Backend
	BackendName     string
	ContextTokens   int
	MaxTokensHint   int
	Tools           []llms.Tool
	ReplayReasoning bool
	Layout          sessioncompact.Layout
	Identity        string
	ChatID          int64
	Logger          *logging.Logger
	TaskTimeout     time.Duration
}

// ApplicationSession pairs the per-session adaptive compaction lifecycle with
// the application rewriter used to bind inline execution for pool workers.
type ApplicationSession struct {
	Session  *sessioncompact.Session
	Rewriter *Rewriter
}

// AgentPoolTaskTimeout resolves the effective agent_pool.task_timeout,
// matching the pool's default when configuration is absent or unparseable.
func AgentPoolTaskTimeout(cfg *config.Config) time.Duration {
	if cfg == nil {
		return defaultAgentPoolTaskTimeout
	}
	timeout, err := cfg.GetAgentPoolConfig().GetTaskTimeout()
	if err != nil || timeout <= 0 {
		return defaultAgentPoolTaskTimeout
	}
	return timeout
}

// NewSession builds fresh adaptive compaction state for one enabled consumer
// session. It starts from a cold estimator, derives limits from the supplied
// backend capacity and compaction policy, and routes summaries through the
// application registry and shared pool.
func NewSession(params SessionParams) (*ApplicationSession, error) {
	if params.Registry == nil {
		return nil, fmt.Errorf("session compaction requires a backend registry")
	}
	if params.Pool == nil {
		return nil, fmt.Errorf("session compaction requires an agent pool")
	}
	hint := 0
	if params.MaxTokensHint > 0 {
		hint = params.MaxTokensHint
	}
	limits, err := sessioncompact.ComputeLimits(sessioncompact.LimitInput{
		Backend:           params.BackendName,
		ContextTokens:     params.ContextTokens,
		TargetRatio:       params.Compaction.TargetRatio,
		TriggerRatio:      params.Compaction.TriggerRatio,
		GenerationReserve: params.Compaction.GenerationReserve,
		MaxTokensHint:     hint,
	}, params.Logger)
	if err != nil {
		return nil, fmt.Errorf(
			"derive session compaction limits for backend %q (context_length=%d): %w; allowed range: context tokens that satisfy 0 < target < effective trigger < context",
			params.BackendName, params.ContextTokens, err,
		)
	}
	resolver := summaryroute.NewResolver(params.Registry, params.Pool)
	rewriter, err := New(Config{
		Resolver:      resolver,
		LimitPolicy:   sessioncompact.LimitInput{TargetRatio: params.Compaction.TargetRatio, TriggerRatio: params.Compaction.TriggerRatio, GenerationReserve: params.Compaction.GenerationReserve},
		Running:       params.Running,
		CleanupPrompt: params.Compaction.CleanupPrompt,
		ArchiveDir:    params.Compaction.ArchiveDir,
		Identity:      params.Identity,
		ChatID:        params.ChatID,
		Logger:        params.Logger,
		TaskTimeout:   params.TaskTimeout,
	})
	if err != nil {
		return nil, err
	}
	inheritedReminder, workingReminder, err := reminderReservations(
		params.Compaction.ArchiveDir,
		params.Identity,
		params.Layout,
	)
	if err != nil {
		return nil, err
	}
	session, err := sessioncompact.NewSession(sessioncompact.SessionConfig{
		Limits:      limits,
		Calibration: contextestimator.New().State(),
		Layout:      params.Layout,
		Shape: sessioncompact.RequestShape{
			Tools:           params.Tools,
			ReplayReasoning: params.ReplayReasoning,
		},
		Rewriter:               rewriter,
		Logger:                 params.Logger,
		Identity:               params.Identity,
		ChatID:                 params.ChatID,
		InheritedReminderBytes: inheritedReminder,
		WorkingReminderBytes:   workingReminder,
	})
	if err != nil {
		return nil, err
	}
	return &ApplicationSession{Session: session, Rewriter: rewriter}, nil
}

func reminderReservations(archiveDir, identity string, layout sessioncompact.Layout) (int64, int64, error) {
	hasInherited := false
	for _, segment := range layout.Segments {
		if segment.Count > 0 &&
			(segment.Kind == sessioncompact.SegmentEligiblePriorSummary ||
				segment.Kind == sessioncompact.SegmentEligibleInherited) {
			hasInherited = true
			break
		}
	}
	var inheritedBytes int64
	workingSequence := 1
	if hasInherited {
		inheritedPath, err := sessioncompact.EstimateRegionArchivePath(archiveDir, identity, 1)
		if err != nil {
			return 0, 0, fmt.Errorf("estimate inherited archive reminder path: %w", err)
		}
		inheritedBytes = sessioncompact.ArchiveReminderBytes(inheritedPath)
		workingSequence = 2
	}
	workingPath, err := sessioncompact.EstimateRegionArchivePath(archiveDir, identity, workingSequence)
	if err != nil {
		return 0, 0, fmt.Errorf("estimate working archive reminder path: %w", err)
	}
	return inheritedBytes, sessioncompact.ArchiveReminderBytes(workingPath), nil
}
