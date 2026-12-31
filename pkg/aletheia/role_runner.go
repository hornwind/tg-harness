package aletheia

import (
	"context"
	"errors"
	"fmt"

	"github.com/google/uuid"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/sessionrewrite"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
	"github.com/hornwind/tg-harness/pkg/structuredoutput"
)

const replayReasoning = true

var (
	errRoleNoResult     = errors.New("role execution returned no agent result")
	errRoleNoResponse   = errors.New("role execution returned no response")
	errRoleNoChoices    = errors.New("role response has no choices")
	errRoleNilChoice    = errors.New("role response has a nil first choice")
	errRoleEmptyHistory = errors.New("role request history is empty")
)

// roleDecision is a pass-through alias for the concrete decoded decision
// owned by the role protocol. The runner stores the value unchanged and never
// interprets it.
type roleDecision = any

// roleConfig is the immutable execution view of one role. It is built from
// the frozen solver settings and the role protocol outputs and is shared by
// concurrent runs.
type roleConfig struct {
	name     string
	backend  *core.Backend
	tools    []llms.Tool
	executor lightweight.ToolExecutor
	format   structuredoutput.Format
	decode   func(raw string) (reply, error)
	history  func(in runState) ([]llms.MessageContent, error)
}

// reply is the validated outcome of one role invocation.
type reply struct {
	decision roleDecision
	content  string
	usage    roleUsageSnapshot
}

// roleUsageSnapshot is the detached usage contribution of one invocation.
// Summary totals are kept separate from working segments.
type roleUsageSnapshot struct {
	working lightweight.ExecutionUsage
	summary lightweight.TokenUsage
}

func (snap roleUsageSnapshot) addTo(roleTotal, compaction *lightweight.TokenUsage) {
	if roleTotal != nil {
		addTokenUsage(roleTotal, snap.working.Compacted)
		addTokenUsage(roleTotal, snap.working.Current)
	}
	if compaction != nil {
		addTokenUsage(compaction, snap.summary)
	}
}

func addTokenUsage(dst *lightweight.TokenUsage, src lightweight.TokenUsage) {
	dst.PromptTokens += src.PromptTokens
	dst.CompletionTokens += src.CompletionTokens
	dst.TotalTokens += src.TotalTokens
}

func snapshotRoleUsage(collector *lightweight.UsageCollector, appSession *sessionrewrite.ApplicationSession) roleUsageSnapshot {
	var snap roleUsageSnapshot
	if collector != nil {
		snap.working = collector.Snapshot()
	}
	if appSession != nil && appSession.Session != nil {
		summary := appSession.Session.SummaryUsage()
		snap.summary = lightweight.TokenUsage{
			PromptTokens:     summary.PromptTokens,
			CompletionTokens: summary.CompletionTokens,
			TotalTokens:      summary.TotalTokens,
		}
	}
	return snap
}

func buildRoleHistory(cfg roleConfig, in runState) ([]llms.MessageContent, error) {
	if cfg.history == nil {
		return nil, errors.New("role history builder is not configured")
	}
	history, err := cfg.history(in)
	if err != nil {
		return nil, fmt.Errorf("build role history: %w", err)
	}
	if len(history) == 0 {
		return nil, errRoleEmptyHistory
	}
	return history, nil
}

func baseRoleCallOptions(cfg roleConfig) []llms.CallOption {
	return []llms.CallOption{
		llms.WithReturnThinking(replayReasoning),
		llms.WithThinkingMode(cfg.backend.GetThinkingMode()),
		llms.WithTemperature(float64(cfg.backend.GetTemperature())),
		llms.WithTopP(float64(cfg.backend.GetTopP())),
		llms.WithFrequencyPenalty(float64(cfg.backend.GetFrequencyPenalty())),
		llms.WithPresencePenalty(float64(cfg.backend.GetPresencePenalty())),
		cfg.format.Option,
	}
}

func workingRoleCallOptions(cfg roleConfig) []llms.CallOption {
	opts := baseRoleCallOptions(cfg)
	if len(cfg.tools) > 0 {
		opts = append(opts, llms.WithTools(cfg.tools))
	}
	return opts
}

func roleLogger(name string) *logging.Logger {
	return logging.GetLogger().
		WithString("component", "aletheia").
		WithString("role", name)
}

func newRoleIdentity(name string) string {
	return fmt.Sprintf("%s_%s", name, uuid.NewString())
}

func terminalChoice(resp *llms.ContentResponse) (*llms.ContentChoice, error) {
	if resp == nil {
		return nil, errRoleNoResponse
	}
	if len(resp.Choices) == 0 {
		return nil, errRoleNoChoices
	}
	choice := resp.Choices[0]
	if choice == nil {
		return nil, errRoleNilChoice
	}
	if len(choice.ToolCalls) > 0 || choice.FuncCall != nil {
		return nil, lightweight.ErrUnexpectedToolCalls
	}
	return choice, nil
}

func (s *Solver) runRole(ctx context.Context, cfg roleConfig, in runState) (r reply, err error) {
	collector := &lightweight.UsageCollector{}
	var appSession *sessionrewrite.ApplicationSession
	defer func() {
		r.usage = snapshotRoleUsage(collector, appSession)
	}()

	if err := ctx.Err(); err != nil {
		return r, fmt.Errorf("role execution canceled: %w", err)
	}

	history, err := buildRoleHistory(cfg, in)
	if err != nil {
		return r, err
	}

	logger := roleLogger(cfg.name)
	appSession, err = sessionrewrite.NewSession(sessionrewrite.SessionParams{
		Compaction:      s.deps.Compaction,
		Registry:        s.deps.Registry,
		Pool:            s.deps.Pool,
		Running:         cfg.backend,
		BackendName:     cfg.backend.GetName(),
		ContextTokens:   cfg.backend.GetContextLength(),
		MaxTokensHint:   cfg.backend.GetMaxTokens(),
		Tools:           cfg.tools,
		ReplayReasoning: replayReasoning,
		Layout:          sessioncompact.NewMinimalLayout(len(history)),
		Identity:        newRoleIdentity(cfg.name),
		ChatID:          0,
		Logger:          logger,
	})
	if err != nil {
		return r, fmt.Errorf("initialize role session: %w", err)
	}

	executor := cfg.executor
	if len(cfg.tools) == 0 {
		executor = nil
	}
	agent := lightweight.New(
		cfg.backend.GetLLM(),
		executor,
		lightweight.WithSessionCompactor(appSession.Session),
		lightweight.WithUsageCollector(collector),
		lightweight.WithContextCapacity(int64(cfg.backend.GetContextLength())),
		lightweight.WithLogger(logger),
	)

	result, submitErr := s.deps.Pool.SubmitSync(ctx, &agentpool.AgentTask{
		Agent:      agent,
		History:    &history,
		LLMOptions: workingRoleCallOptions(cfg),
	})
	if result != nil && result.Error != nil {
		return r, fmt.Errorf("role execution failed: %w", result.Error)
	}
	if submitErr != nil {
		return r, fmt.Errorf("role execution failed: %w", submitErr)
	}
	if result == nil {
		return r, errRoleNoResult
	}
	if err := ctx.Err(); err != nil {
		return r, fmt.Errorf("role execution canceled: %w", err)
	}

	choice, err := terminalChoice(result.Response)
	if err != nil {
		return r, err
	}

	decoded, err := s.validateAndCorrectRoleResponse(ctx, cfg, &history, collector, choice.Content)
	if err != nil {
		return r, err
	}
	r.decision = decoded.decision
	r.content = decoded.content
	return r, nil
}
