package summaryroute_test

import (
	"context"
	"errors"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/summaryroute"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

func targetNames(targets []summaryroute.Target) []string {
	names := make([]string, 0, len(targets))
	for _, target := range targets {
		names = append(names, target.Name)
	}
	return names
}

func targetSources(targets []summaryroute.Target) []summaryroute.Source {
	sources := make([]summaryroute.Source, 0, len(targets))
	for _, target := range targets {
		sources = append(sources, target.Source)
	}
	return sources
}

func targetCapacities(targets []summaryroute.Target) []int {
	capacities := make([]int, 0, len(targets))
	for _, target := range targets {
		capacities = append(capacities, target.Capacity)
	}
	return capacities
}

func walkWithWindowReject(op *summaryroute.Operation) ([]summaryroute.Target, []summaryroute.AttemptFailure) {
	var targets []summaryroute.Target
	for {
		target, ok := op.Current()
		if !ok {
			break
		}
		targets = append(targets, target)
		op.RejectCurrent(summaryroute.FailureWindow, errScripted)
	}
	return targets, op.Failures()
}

func useGlobalRegistry(t *testing.T) *core.BackendRegistry {
	t.Helper()
	registry := core.GetBackendRegistry()
	clear := func() {
		for _, name := range registry.ListBackends() {
			_ = registry.RemoveBackend(name)
		}
	}
	clear()
	t.Cleanup(clear)
	return registry
}

func TestBeginExposesTargetSettings(t *testing.T) {
	capture := newAttemptCapture()
	server := newScriptedServer(t, capture, "sum", scriptStep{
		content: "summary text",
		usage:   totalTokensFor(10, 5),
	})
	registry := &core.BackendRegistry{}
	registerTestBackend(t, registry, "sum", server.URL, models.ModelPurposeSummarization, func(cfg *config.ModelConfig) {
		cfg.Model = "gpt-4"
		cfg.ContextLength = 8192
		cfg.MaxTokens = 2048
		cfg.Temperature = 0.3
		cfg.TopP = 0.8
		cfg.FrequencyPenalty = 0.2
		cfg.PresencePenalty = 0.1
		cfg.ThinkingMode = "low"
		cfg.RequestTimeout = "300ms"
	})
	pool := newTestPool(t)
	resolver := summaryroute.NewResolver(registry, pool)
	op := resolver.Begin(nil)

	target, ok := op.Current()
	require.True(t, ok)
	assert.Equal(t, "sum", target.Name)
	assert.Equal(t, summaryroute.SourceConfiguredSummarization, target.Source)
	assert.Equal(t, 8192, target.Capacity)
	assert.Equal(t, 2048, target.MaxTokens)
	assert.Equal(t, 300*time.Millisecond, target.Timeout)

	var callOpts llms.CallOptions
	for _, option := range target.Options {
		require.NotNil(t, option)
		option(&callOpts)
	}
	assert.InDelta(t, 0.3, callOpts.Temperature, 0.0001)
	assert.InDelta(t, 0.8, callOpts.TopP, 0.0001)
	assert.InDelta(t, 0.2, callOpts.FrequencyPenalty, 0.0001)
	assert.InDelta(t, 0.1, callOpts.PresencePenalty, 0.0001)
	thinking := llms.GetThinkingConfig(&callOpts)
	require.NotNil(t, thinking)
	assert.Equal(t, llms.ThinkingModeLow, thinking.Mode)

	messages := summaryMessages("transcript body")
	result, err := op.Generate(t.Context(), messages, nil)
	require.NoError(t, err)
	assert.Equal(t, "summary text", result.Text)
	assert.Equal(t, "sum", result.Target.Name)
	assert.Equal(t, summaryroute.SourceConfiguredSummarization, result.Target.Source)
	assert.NotNil(t, result.Response)
	assert.Equal(t, summaryroute.Usage{
		PromptTokens:       10,
		CompletionTokens:   5,
		TotalTokens:        15,
		PromptReported:     true,
		CompletionReported: true,
		TotalReported:      true,
	}, result.Usage)

	records := capture.recordsCopy()
	require.Len(t, records, 1)
	request := records[0].request
	assert.Equal(t, "gpt-4", request.Model)
	assert.Zero(t, request.MaxTokens, "the planning hint must not override max_tokens")
	assert.Zero(t, request.MaxCompletionTokens, "the planning hint must not override max_completion_tokens")
	require.NotNil(t, request.Temperature)
	assert.InDelta(t, 0.3, *request.Temperature, 0.0001)
	assert.InDelta(t, 0.2, request.FrequencyPenalty, 0.0001)
	assert.InDelta(t, 0.1, request.PresencePenalty, 0.0001)
	assert.Equal(t, "low", request.ReasoningEffort)
	assert.Equal(t, "transcript body", humanContent(request))
	assertNoToolDeclarations(t, records)
}

func TestConfiguredThinkingModeReachesWire(t *testing.T) {
	capture := newAttemptCapture()
	server := newScriptedServer(t, capture, "sum", scriptStep{content: "summary"})
	registry := &core.BackendRegistry{}
	registerTestBackend(t, registry, "sum", server.URL, models.ModelPurposeSummarization, func(cfg *config.ModelConfig) {
		cfg.Model = "gpt-5"
		cfg.ThinkingMode = "medium"
	})
	pool := newTestPool(t)
	op := summaryroute.NewResolver(registry, pool).Begin(nil)
	target, ok := op.Current()
	require.True(t, ok)
	assert.Zero(t, target.MaxTokens, "unset max_tokens stays zero in the planning hint")

	_, err := op.Generate(t.Context(), summaryMessages("body"), nil)
	require.NoError(t, err)

	records := capture.recordsCopy()
	require.Len(t, records, 1)
	assert.Equal(t, "gpt-5", records[0].request.Model)
	assert.Equal(t, "medium", records[0].request.ReasoningEffort)
}

type selectionFixture struct {
	registry       *core.BackendRegistry
	sumFirst       *core.Backend
	sumSecond      *core.Backend
	running        *core.Backend
	defaultBackend *core.Backend
}

func newSelectionFixture(t *testing.T) *selectionFixture {
	t.Helper()
	registry := &core.BackendRegistry{}
	addBackend := func(name string, purpose models.ModelPurpose, capacity int) *core.Backend {
		return registerTestBackend(t, registry, name, offlineBaseURL, purpose, func(cfg *config.ModelConfig) {
			cfg.ContextLength = capacity
		})
	}
	return &selectionFixture{
		registry:       registry,
		sumFirst:       addBackend("sum-first", models.ModelPurposeSummarization, 4000),
		sumSecond:      addBackend("sum-second", models.ModelPurposeSummarization, 3000),
		running:        addBackend("running-agent", models.ModelPurposeAgent, 2000),
		defaultBackend: addBackend("default", models.ModelPurposeDefault, 1000),
	}
}

func TestSelectionPriorityAndUnavailableCandidates(t *testing.T) {
	t.Run("configured order then session then default", func(t *testing.T) {
		fx := newSelectionFixture(t)
		op := summaryroute.NewResolver(fx.registry, nil).Begin(fx.running)
		targets, failures := walkWithWindowReject(op)

		assert.Equal(t, []string{"sum-first", "running-agent", "default"}, targetNames(targets))
		assert.Equal(t, []summaryroute.Source{
			summaryroute.SourceConfiguredSummarization,
			summaryroute.SourceSession,
			summaryroute.SourceDefault,
		}, targetSources(targets))
		assert.Equal(t, []int{4000, 2000, 1000}, targetCapacities(targets))
		require.Len(t, failures, 3)
		assert.Equal(t, []string{"sum-first", "running-agent", "default"}, []string{
			failures[0].Backend,
			failures[1].Backend,
			failures[2].Backend,
		})
		for _, failure := range failures {
			assert.Equal(t, summaryroute.FailureWindow, failure.Kind)
		}
		assert.Empty(t, op.Skipped())
		assert.True(t, op.Exhausted())
	})

	t.Run("unavailable summarizer uses next configured summarizer", func(t *testing.T) {
		fx := newSelectionFixture(t)
		require.NoError(t, fx.registry.SetBackendAvailability("sum-first", false))
		op := summaryroute.NewResolver(fx.registry, nil).Begin(fx.running)
		targets, _ := walkWithWindowReject(op)

		assert.Equal(t, []string{"sum-second", "running-agent", "default"}, targetNames(targets))
		assert.Contains(t, op.Skipped(), summaryroute.SkippedCandidate{
			Backend: "sum-first",
			Source:  summaryroute.SourceConfiguredSummarization,
			Reason:  summaryroute.SkipUnavailable,
		})
	})

	t.Run("both summarizers unavailable falls back to session", func(t *testing.T) {
		fx := newSelectionFixture(t)
		require.NoError(t, fx.registry.SetBackendAvailability("sum-first", false))
		require.NoError(t, fx.registry.SetBackendAvailability("sum-second", false))
		op := summaryroute.NewResolver(fx.registry, nil).Begin(fx.running)
		targets, _ := walkWithWindowReject(op)

		assert.Equal(t, []string{"running-agent", "default"}, targetNames(targets))
		skipped := op.Skipped()
		assert.Contains(t, skipped, summaryroute.SkippedCandidate{
			Backend: "sum-first",
			Source:  summaryroute.SourceConfiguredSummarization,
			Reason:  summaryroute.SkipUnavailable,
		})
		assert.Contains(t, skipped, summaryroute.SkippedCandidate{
			Backend: "sum-second",
			Source:  summaryroute.SourceConfiguredSummarization,
			Reason:  summaryroute.SkipUnavailable,
		})
	})

	t.Run("unavailable session skips to default", func(t *testing.T) {
		fx := newSelectionFixture(t)
		require.NoError(t, fx.registry.SetBackendAvailability("running-agent", false))
		op := summaryroute.NewResolver(fx.registry, nil).Begin(fx.running)
		targets, _ := walkWithWindowReject(op)

		assert.Equal(t, []string{"sum-first", "default"}, targetNames(targets))
		assert.Contains(t, op.Skipped(), summaryroute.SkippedCandidate{
			Backend: "running-agent",
			Source:  summaryroute.SourceSession,
			Reason:  summaryroute.SkipUnavailable,
		})
	})

	t.Run("unavailable default is skipped", func(t *testing.T) {
		fx := newSelectionFixture(t)
		require.NoError(t, fx.registry.SetBackendAvailability("default", false))
		op := summaryroute.NewResolver(fx.registry, nil).Begin(fx.running)
		targets, _ := walkWithWindowReject(op)

		assert.Equal(t, []string{"sum-first", "running-agent"}, targetNames(targets))
		assert.Contains(t, op.Skipped(), summaryroute.SkippedCandidate{
			Backend: "default",
			Source:  summaryroute.SourceDefault,
			Reason:  summaryroute.SkipUnavailable,
		})
	})

	t.Run("running backend equal to chosen summarizer is deduplicated", func(t *testing.T) {
		fx := newSelectionFixture(t)
		op := summaryroute.NewResolver(fx.registry, nil).Begin(fx.sumFirst)
		targets, _ := walkWithWindowReject(op)

		assert.Equal(t, []string{"sum-first", "default"}, targetNames(targets))
		assert.Equal(t, []summaryroute.Source{
			summaryroute.SourceConfiguredSummarization,
			summaryroute.SourceDefault,
		}, targetSources(targets))
		assert.Contains(t, op.Skipped(), summaryroute.SkippedCandidate{
			Backend: "sum-first",
			Source:  summaryroute.SourceSession,
			Reason:  summaryroute.SkipDuplicate,
		})
	})

	t.Run("running default is not repeated as default", func(t *testing.T) {
		fx := newSelectionFixture(t)
		require.NoError(t, fx.registry.SetBackendAvailability("sum-first", false))
		require.NoError(t, fx.registry.SetBackendAvailability("sum-second", false))
		op := summaryroute.NewResolver(fx.registry, nil).Begin(fx.defaultBackend)
		targets, _ := walkWithWindowReject(op)

		assert.Equal(t, []string{"default"}, targetNames(targets))
		assert.Equal(t, []summaryroute.Source{summaryroute.SourceSession}, targetSources(targets))
		assert.Contains(t, op.Skipped(), summaryroute.SkippedCandidate{
			Backend: "default",
			Source:  summaryroute.SourceDefault,
			Reason:  summaryroute.SkipDuplicate,
		})
	})

	t.Run("all unavailable yields empty chain", func(t *testing.T) {
		fx := newSelectionFixture(t)
		for _, name := range []string{"sum-first", "sum-second", "running-agent", "default"} {
			require.NoError(t, fx.registry.SetBackendAvailability(name, false))
		}
		op := summaryroute.NewResolver(fx.registry, nil).Begin(fx.running)

		targets, failures := walkWithWindowReject(op)
		assert.Empty(t, targets)
		assert.Empty(t, failures)
		assert.True(t, op.Exhausted())
		assert.Equal(t, []summaryroute.SkippedCandidate{
			{Backend: "sum-first", Source: summaryroute.SourceConfiguredSummarization, Reason: summaryroute.SkipUnavailable},
			{Backend: "sum-second", Source: summaryroute.SourceConfiguredSummarization, Reason: summaryroute.SkipUnavailable},
			{Backend: "running-agent", Source: summaryroute.SourceSession, Reason: summaryroute.SkipUnavailable},
			{Backend: "default", Source: summaryroute.SourceDefault, Reason: summaryroute.SkipUnavailable},
		}, op.Skipped())
	})

	t.Run("missing client and invalid capacity are skipped", func(t *testing.T) {
		registry := &core.BackendRegistry{}
		require.NoError(t, registry.RegisterBackend(
			"sum-no-client",
			config.ModelConfig{Name: "sum-no-client", ContextLength: 4000},
			true,
			models.ModelPurposeSummarization,
			nil,
		))
		registerTestBackend(t, registry, "sum-bad-capacity", offlineBaseURL, models.ModelPurposeSummarization, func(cfg *config.ModelConfig) {
			cfg.ContextLength = 0
		})
		registerTestBackend(t, registry, "sum-good", offlineBaseURL, models.ModelPurposeSummarization, func(cfg *config.ModelConfig) {
			cfg.ContextLength = 2000
		})

		op := summaryroute.NewResolver(registry, nil).Begin(nil)
		targets, _ := walkWithWindowReject(op)
		assert.Equal(t, []string{"sum-good"}, targetNames(targets))
		assert.Equal(t, []int{2000}, targetCapacities(targets))
		assert.Equal(t, []summaryroute.SkippedCandidate{
			{Backend: "sum-no-client", Source: summaryroute.SourceConfiguredSummarization, Reason: summaryroute.SkipMissingClient},
			{Backend: "sum-bad-capacity", Source: summaryroute.SourceConfiguredSummarization, Reason: summaryroute.SkipInvalidCapacity},
		}, op.Skipped())
	})
}

func TestOperationSnapshotAndNextCompactionReevaluation(t *testing.T) {
	registry := &core.BackendRegistry{}
	registerTestBackend(t, registry, "sum", offlineBaseURL, models.ModelPurposeSummarization, nil)
	registerTestBackend(t, registry, "default", offlineBaseURL, models.ModelPurposeDefault, nil)
	resolver := summaryroute.NewResolver(registry, nil)

	first := resolver.Begin(nil)
	firstTarget, ok := first.Current()
	require.True(t, ok)
	assert.Equal(t, "sum", firstTarget.Name)

	require.NoError(t, registry.SetBackendAvailability("sum", false))
	stillFirst, ok := first.Current()
	require.True(t, ok)
	assert.Equal(t, "sum", stillFirst.Name, "an existing operation keeps its snapshot")

	second := resolver.Begin(nil)
	secondTarget, ok := second.Current()
	require.True(t, ok)
	assert.Equal(t, "default", secondTarget.Name, "a new compaction re-evaluates availability")
	assert.Contains(t, second.Skipped(), summaryroute.SkippedCandidate{
		Backend: "sum",
		Source:  summaryroute.SourceConfiguredSummarization,
		Reason:  summaryroute.SkipUnavailable,
	})

	require.NoError(t, registry.SetBackendAvailability("sum", true))
	first.RejectCurrent(summaryroute.FailureWindow, errScripted)
	advanced, ok := first.Current()
	require.True(t, ok)
	assert.Equal(t, "default", advanced.Name)

	third := resolver.Begin(nil)
	thirdTarget, ok := third.Current()
	require.True(t, ok)
	assert.Equal(t, "sum", thirdTarget.Name, "fallback state is not sticky across compactions")
}

func TestRejectCurrentAdvancesToSmallerFallbackWindow(t *testing.T) {
	registry := &core.BackendRegistry{}
	registerTestBackend(t, registry, "wide", offlineBaseURL, models.ModelPurposeSummarization, func(cfg *config.ModelConfig) {
		cfg.ContextLength = 4000
	})
	registerTestBackend(t, registry, "default", offlineBaseURL, models.ModelPurposeDefault, func(cfg *config.ModelConfig) {
		cfg.ContextLength = 1000
	})
	op := summaryroute.NewResolver(registry, nil).Begin(nil)

	wide, ok := op.Current()
	require.True(t, ok)
	assert.Equal(t, "wide", wide.Name)
	assert.Equal(t, 4000, wide.Capacity)

	op.RejectCurrent(summaryroute.FailureWindow, errors.New("a group does not fit the wide window"))
	narrow, ok := op.Current()
	require.True(t, ok)
	assert.Equal(t, "default", narrow.Name)
	assert.Equal(t, 1000, narrow.Capacity)

	op.RejectCurrent(summaryroute.FailureWindow, errors.New("a group does not fit the narrow window"))
	assert.True(t, op.Exhausted())
	_, ok = op.Current()
	assert.False(t, ok)

	failures := op.Failures()
	require.Len(t, failures, 2)
	assert.Equal(t, summaryroute.FailureWindow, failures[0].Kind)
	assert.Equal(t, "wide", failures[0].Backend)
	assert.Equal(t, summaryroute.FailureWindow, failures[1].Kind)
	assert.Equal(t, "default", failures[1].Backend)
}

func TestFallbackGenerationFailuresAndExactAttemptOrder(t *testing.T) {
	capture := newAttemptCapture()
	sumServer := newScriptedServer(t, capture, "sum", scriptStep{status: 500})
	sessionServer := newScriptedServer(t, capture, "session", scriptStep{
		content: "   ",
		usage:   totalTokensFor(7, 3),
	})
	defaultServer := newScriptedServer(t, capture, "default", scriptStep{
		content: "final summary",
		usage:   totalTokensFor(11, 4),
	})

	registry := &core.BackendRegistry{}
	registerTestBackend(t, registry, "sum", sumServer.URL, models.ModelPurposeSummarization, func(cfg *config.ModelConfig) {
		cfg.Model = "gpt-5"
		cfg.ContextLength = 4000
		cfg.Temperature = 0.1
		cfg.ThinkingMode = "low"
		cfg.RequestTimeout = "2s"
	})
	session := registerTestBackend(t, registry, "session", sessionServer.URL, models.ModelPurposeAgent, func(cfg *config.ModelConfig) {
		cfg.Model = "gpt-5"
		cfg.ContextLength = 3000
		cfg.Temperature = 0.2
		cfg.ThinkingMode = "medium"
		cfg.RequestTimeout = "3s"
	})
	registerTestBackend(t, registry, "default", defaultServer.URL, models.ModelPurposeDefault, func(cfg *config.ModelConfig) {
		cfg.Model = "gpt-5"
		cfg.ContextLength = 2000
		cfg.Temperature = 0.3
		cfg.ThinkingMode = "high"
		cfg.RequestTimeout = "4s"
	})

	pool := newTestPool(t)
	op := summaryroute.NewResolver(registry, pool).Begin(session)
	messages := summaryMessages("transcript text")
	beforeMessages := append([]llms.MessageContent(nil), messages...)

	var targetsSeen []summaryroute.Target
	var attemptErrors []*summaryroute.AttemptError
	var result summaryroute.Result
	for {
		target, ok := op.Current()
		if !ok {
			break
		}
		targetsSeen = append(targetsSeen, target)
		attemptResult, err := op.Generate(t.Context(), messages, nil)
		if err == nil {
			result = attemptResult
			break
		}
		var attemptErr *summaryroute.AttemptError
		require.ErrorAs(t, err, &attemptErr, "unexpected terminal error on %s", target.Name)
		attemptErrors = append(attemptErrors, attemptErr)
	}

	require.Len(t, attemptErrors, 2)
	assert.False(t, attemptErrors[0].Exhausted)
	assert.False(t, attemptErrors[1].Exhausted)
	assert.Equal(t, "final summary", result.Text)
	assert.Equal(t, "default", result.Target.Name)
	assert.Equal(t, summaryroute.SourceDefault, result.Target.Source)
	assert.Equal(t, summaryroute.Usage{
		PromptTokens:       11,
		CompletionTokens:   4,
		TotalTokens:        15,
		PromptReported:     true,
		CompletionReported: true,
		TotalReported:      true,
	}, result.Usage)

	assert.Equal(t, []string{"sum", "session", "default"}, targetNames(targetsSeen))
	assert.Equal(t, []int{4000, 3000, 2000}, targetCapacities(targetsSeen))
	assert.Equal(t, []time.Duration{2 * time.Second, 3 * time.Second, 4 * time.Second}, []time.Duration{
		targetsSeen[0].Timeout,
		targetsSeen[1].Timeout,
		targetsSeen[2].Timeout,
	})

	failures := op.Failures()
	require.Len(t, failures, 2)
	assert.Equal(t, "sum", failures[0].Backend)
	assert.Equal(t, summaryroute.SourceConfiguredSummarization, failures[0].Source)
	assert.Equal(t, summaryroute.FailureGeneration, failures[0].Kind)
	assert.NotNil(t, failures[0].Err)
	assert.Equal(t, "session", failures[1].Backend)
	assert.Equal(t, summaryroute.SourceSession, failures[1].Source)
	assert.Equal(t, summaryroute.FailureEmptyOutput, failures[1].Kind)
	assert.ErrorIs(t, failures[1].Err, summaryroute.ErrEmptyOutput)
	assert.Equal(t, summaryroute.Usage{
		PromptTokens:       7,
		CompletionTokens:   3,
		TotalTokens:        10,
		PromptReported:     true,
		CompletionReported: true,
		TotalReported:      true,
	}, failures[1].Usage)

	assert.Equal(t, []string{"sum", "session", "default"}, capture.names())
	records := capture.recordsCopy()
	require.Len(t, records, 3)
	assert.Equal(t, []string{"low", "medium", "high"}, []string{
		records[0].request.ReasoningEffort,
		records[1].request.ReasoningEffort,
		records[2].request.ReasoningEffort,
	})
	for _, record := range records {
		assert.Equal(t, "gpt-5", record.request.Model)
		assert.Equal(t, "transcript text", humanContent(record.request))
	}
	assertNoToolDeclarations(t, records)
	assert.Equal(t, beforeMessages, messages, "summary generation must not mutate caller messages")
}

func TestExhaustedCandidatesReturnFailureFacts(t *testing.T) {
	capture := newAttemptCapture()
	sumServer := newScriptedServer(t, capture, "sum", scriptStep{status: 500})
	defaultServer := newScriptedServer(t, capture, "default", scriptStep{status: 503})
	registry := &core.BackendRegistry{}
	registerTestBackend(t, registry, "sum", sumServer.URL, models.ModelPurposeSummarization, nil)
	registerTestBackend(t, registry, "default", defaultServer.URL, models.ModelPurposeDefault, nil)
	pool := newTestPool(t)
	op := summaryroute.NewResolver(registry, pool).Begin(nil)

	_, err := op.Generate(t.Context(), summaryMessages("first"), nil)
	var firstErr *summaryroute.AttemptError
	require.ErrorAs(t, err, &firstErr)
	assert.False(t, firstErr.Exhausted)
	assert.Equal(t, "sum", firstErr.Failure.Backend)
	assert.Equal(t, summaryroute.FailureGeneration, firstErr.Failure.Kind)
	assert.False(t, op.Exhausted())

	_, err = op.Generate(t.Context(), summaryMessages("second"), nil)
	var finalErr *summaryroute.AttemptError
	require.ErrorAs(t, err, &finalErr)
	assert.True(t, finalErr.Exhausted)
	assert.Equal(t, "default", finalErr.Failure.Backend)
	assert.True(t, op.Exhausted())
	_, ok := op.Current()
	assert.False(t, ok)

	failures := op.Failures()
	require.Len(t, failures, 2)
	assert.Equal(t, []string{"sum", "default"}, []string{failures[0].Backend, failures[1].Backend})
	assert.Equal(t, []string{"sum", "default"}, capture.names())
}

func TestTimeoutFallbackReplansForSmallerWindow(t *testing.T) {
	capture := newAttemptCapture()
	wideServer := newScriptedServer(t, capture, "wide", scriptStep{block: true})
	narrowServer := newScriptedServer(t, capture, "narrow", scriptStep{content: "narrow summary"})
	registry := &core.BackendRegistry{}
	registerTestBackend(t, registry, "wide-sum", wideServer.URL, models.ModelPurposeSummarization, func(cfg *config.ModelConfig) {
		cfg.ContextLength = 4000
		cfg.RequestTimeout = "30ms"
	})
	narrow := registerTestBackend(t, registry, "narrow-session", narrowServer.URL, models.ModelPurposeAgent, func(cfg *config.ModelConfig) {
		cfg.ContextLength = 1000
		cfg.RequestTimeout = "5s"
	})

	pool := newTestPool(t, agentpool.WithMaxWorkers(1))
	op := summaryroute.NewResolver(registry, pool).Begin(narrow)

	wide, ok := op.Current()
	require.True(t, ok)
	assert.Equal(t, "wide-sum", wide.Name)
	assert.Equal(t, summaryroute.SourceConfiguredSummarization, wide.Source)
	assert.Equal(t, 4000, wide.Capacity)
	assert.Equal(t, 30*time.Millisecond, wide.Timeout)

	wideChunk := strings.Repeat("A", wide.Capacity)
	_, err := op.Generate(t.Context(), summaryMessages(wideChunk), nil)
	var timeoutErr *summaryroute.AttemptError
	require.ErrorAs(t, err, &timeoutErr)
	assert.Equal(t, summaryroute.FailureTimeout, timeoutErr.Failure.Kind)
	assert.Equal(t, "wide-sum", timeoutErr.Failure.Backend)
	assert.False(t, timeoutErr.Exhausted)
	require.NoError(t, t.Context().Err(), "parent context remained active after backend timeout")

	narrowTarget, ok := op.Current()
	require.True(t, ok)
	assert.Equal(t, "narrow-session", narrowTarget.Name)
	assert.Equal(t, summaryroute.SourceSession, narrowTarget.Source)
	assert.Equal(t, 1000, narrowTarget.Capacity)
	assert.Less(t, narrowTarget.Capacity, wide.Capacity)

	narrowChunk := strings.Repeat("B", narrowTarget.Capacity)
	result, err := op.Generate(t.Context(), summaryMessages(narrowChunk), nil)
	require.NoError(t, err)
	assert.Equal(t, "narrow summary", result.Text)
	assert.Equal(t, "narrow-session", result.Target.Name)
	assert.Equal(t, 1000, result.Target.Capacity)

	assert.Equal(t, []string{"wide", "narrow"}, capture.names())
	records := capture.recordsCopy()
	require.Len(t, records, 2)
	assert.Equal(t, wideChunk, humanContent(records[0].request))
	assert.Equal(t, narrowChunk, humanContent(records[1].request))
	assert.NotEqual(t, humanContent(records[0].request), humanContent(records[1].request),
		"the replanned chunk must not reuse the chunk sized for the wider backend")
	assert.LessOrEqual(t, len(humanContent(records[1].request)), narrowTarget.Capacity)
}

func TestDistinctExplicitRegistrationsWithSameModelRemainIndependent(t *testing.T) {
	capture := newAttemptCapture()
	sharedServer := newScriptedServer(t, capture, "shared",
		scriptStep{status: 500},
		scriptStep{content: "explicit default summary"},
	)
	registry := &core.BackendRegistry{}
	registerTestBackend(t, registry, "main", sharedServer.URL, models.ModelPurposeAgent, nil)
	registerTestBackend(t, registry, "default", sharedServer.URL, models.ModelPurposeDefault, nil)
	mainBackend, err := registry.GetBackend("main")
	require.NoError(t, err)
	defaultBackend, err := registry.GetBackend("default")
	require.NoError(t, err)
	require.NotEqual(t, mainBackend.ConfigurationOrigin(), defaultBackend.ConfigurationOrigin())

	pool := newTestPool(t)
	op := summaryroute.NewResolver(registry, pool).Begin(mainBackend)

	first, ok := op.Current()
	require.True(t, ok)
	assert.Equal(t, "main", first.Name)
	assert.Equal(t, summaryroute.SourceSession, first.Source)

	_, err = op.Generate(t.Context(), summaryMessages("body"), nil)
	var attemptErr *summaryroute.AttemptError
	require.ErrorAs(t, err, &attemptErr)
	assert.Equal(t, "main", attemptErr.Failure.Backend)
	assert.Equal(t, summaryroute.FailureGeneration, attemptErr.Failure.Kind)
	assert.False(t, attemptErr.Exhausted)

	second, ok := op.Current()
	require.True(t, ok)
	assert.Equal(t, "default", second.Name)
	assert.Equal(t, summaryroute.SourceDefault, second.Source)

	result, err := op.Generate(t.Context(), summaryMessages("body"), nil)
	require.NoError(t, err)
	assert.Equal(t, "explicit default summary", result.Text)
	assert.Equal(t, "default", result.Target.Name)
	assert.Equal(t, 2, capture.count(),
		"identical endpoint, model and credentials must not merge distinct explicit registrations")
	assert.False(t, result.Usage.PromptReported)
	assert.False(t, result.Usage.CompletionReported)
	assert.False(t, result.Usage.TotalReported)
}

func TestFillRegistryAutomaticDefaultAliasDeduplication(t *testing.T) {
	registry := useGlobalRegistry(t)
	capture := newAttemptCapture()
	server := newScriptedServer(t, capture, "main",
		scriptStep{status: 500},
		scriptStep{content: "alias summary", usage: totalTokensFor(2, 1)},
	)
	cfg := &config.Config{
		Models: []config.ModelConfig{
			{
				Name:           "main",
				URL:            server.URL,
				APIKey:         "test-key",
				Model:          "gpt-4",
				Purpose:        models.ModelPurposeAgent,
				ContextLength:  4000,
				ThinkingMode:   "low",
				RequestTimeout: "5s",
			},
		},
	}
	require.NoError(t, core.FillRegistry(cfg))

	mainBackend, err := registry.GetBackend("main")
	require.NoError(t, err)
	alias, err := registry.GetBackend("default")
	require.NoError(t, err)
	require.True(t, alias.IsAutomaticAlias())
	require.Equal(t, mainBackend.ConfigurationOrigin(), alias.ConfigurationOrigin())
	require.NotSame(t, mainBackend.GetLLM(), alias.GetLLM())

	pool := newTestPool(t)
	resolver := summaryroute.NewResolver(registry, pool)

	first := resolver.Begin(mainBackend)
	_, err = first.Generate(t.Context(), summaryMessages("body"), nil)
	var attemptErr *summaryroute.AttemptError
	require.ErrorAs(t, err, &attemptErr)
	assert.True(t, attemptErr.Exhausted)
	assert.Equal(t, "main", attemptErr.Failure.Backend)
	assert.Equal(t, 1, capture.count(), "the automatic default alias must not repeat the session backend")
	assert.Contains(t, first.Skipped(), summaryroute.SkippedCandidate{
		Backend: "default",
		Source:  summaryroute.SourceDefault,
		Reason:  summaryroute.SkipDuplicate,
	})

	second := resolver.Begin(nil)
	aliasTarget, ok := second.Current()
	require.True(t, ok)
	assert.Equal(t, "default", aliasTarget.Name)
	assert.Equal(t, summaryroute.SourceDefault, aliasTarget.Source)
	result, err := second.Generate(t.Context(), summaryMessages("body"), nil)
	require.NoError(t, err)
	assert.Equal(t, "alias summary", result.Text)
	assert.Equal(t, 2, capture.count())
}

func TestAutomaticDefaultAliasSkipsUnavailableSourceOrigin(t *testing.T) {
	registry := useGlobalRegistry(t)
	cfg := &config.Config{
		Models: []config.ModelConfig{
			{
				Name:           "only-sum",
				URL:            offlineBaseURL,
				APIKey:         "test-key",
				Model:          "gpt-4",
				Purpose:        models.ModelPurposeSummarization,
				ContextLength:  4000,
				ThinkingMode:   "low",
				RequestTimeout: "5s",
			},
		},
	}
	require.NoError(t, core.FillRegistry(cfg))

	source, err := registry.GetBackend("only-sum")
	require.NoError(t, err)
	alias, err := registry.GetBackend("default")
	require.NoError(t, err)
	require.True(t, alias.IsAutomaticAlias())
	require.Equal(t, source.ConfigurationOrigin(), alias.ConfigurationOrigin())

	require.NoError(t, registry.SetBackendAvailability("only-sum", false))
	op := summaryroute.NewResolver(registry, nil).Begin(nil)
	targets, _ := walkWithWindowReject(op)
	assert.Empty(t, targets, "the automatic alias repeats the unavailable configured origin")
	assert.True(t, op.Exhausted())
	assert.Equal(t, []summaryroute.SkippedCandidate{
		{Backend: "only-sum", Source: summaryroute.SourceConfiguredSummarization, Reason: summaryroute.SkipUnavailable},
		{Backend: "default", Source: summaryroute.SourceDefault, Reason: summaryroute.SkipDuplicate},
	}, op.Skipped())
}

func TestFillRegistryConfiguredOrderMissingRegistrationAndSecondSummarizer(t *testing.T) {
	registry := useGlobalRegistry(t)
	capture := newAttemptCapture()
	firstServer := newScriptedServer(t, capture, "first", scriptStep{content: "first summary"})
	secondServer := newScriptedServer(t, capture, "second", scriptStep{content: "second summary"})
	cfg := &config.Config{
		Models: []config.ModelConfig{
			{
				Name:           "missing-sum",
				URL:            firstServer.URL,
				APIKey:         "",
				Model:          "gpt-4",
				Purpose:        models.ModelPurposeSummarization,
				ContextLength:  4000,
				ThinkingMode:   "low",
				RequestTimeout: "5s",
			},
			{
				Name:           "first-sum",
				URL:            firstServer.URL,
				APIKey:         "test-key",
				Model:          "gpt-4",
				Purpose:        models.ModelPurposeSummarization,
				ContextLength:  4000,
				ThinkingMode:   "low",
				RequestTimeout: "5s",
			},
			{
				Name:           "second-sum",
				URL:            secondServer.URL,
				APIKey:         "test-key",
				Model:          "gpt-4",
				Purpose:        models.ModelPurposeSummarization,
				ContextLength:  3000,
				ThinkingMode:   "low",
				RequestTimeout: "5s",
			},
		},
	}
	require.NoError(t, core.FillRegistry(cfg))

	ordered := registry.OrderedBackends()
	orderedNames := make([]string, 0, len(ordered))
	for _, backend := range ordered {
		orderedNames = append(orderedNames, backend.GetName())
	}
	assert.Equal(t, []string{"first-sum", "second-sum"}, orderedNames)
	_, err := registry.GetBackend("default")
	require.Error(t, err, "the automatic default cannot be created from the unregistered first entry")

	pool := newTestPool(t)
	resolver := summaryroute.NewResolver(registry, pool)

	selectionOp := resolver.Begin(nil)
	targets, _ := walkWithWindowReject(selectionOp)
	assert.Equal(t, []string{"first-sum"}, targetNames(targets),
		"only the chosen configured summarizer enters the chain")

	firstOp := resolver.Begin(nil)
	firstTarget, ok := firstOp.Current()
	require.True(t, ok)
	assert.Equal(t, "first-sum", firstTarget.Name)
	assert.Equal(t, 4000, firstTarget.Capacity)
	result, err := firstOp.Generate(t.Context(), summaryMessages("body"), nil)
	require.NoError(t, err)
	assert.Equal(t, "first summary", result.Text)
	assert.Equal(t, []string{"first"}, capture.names())

	require.NoError(t, registry.SetBackendAvailability("first-sum", false))
	fallbackOp := resolver.Begin(nil)
	fallbackTarget, ok := fallbackOp.Current()
	require.True(t, ok)
	assert.Equal(t, "second-sum", fallbackTarget.Name)
	assert.Equal(t, summaryroute.SourceConfiguredSummarization, fallbackTarget.Source)
	assert.Equal(t, 3000, fallbackTarget.Capacity)
	result, err = fallbackOp.Generate(t.Context(), summaryMessages("body"), nil)
	require.NoError(t, err)
	assert.Equal(t, "second summary", result.Text)
	assert.Equal(t, []string{"first", "second"}, capture.names())
}

func TestParentCancellationAndDeadlineAreTerminal(t *testing.T) {
	t.Run("parent cancellation stops without fallback", func(t *testing.T) {
		capture := newAttemptCapture()
		sumServer := newScriptedServer(t, capture, "sum", scriptStep{block: true})
		defaultServer := newScriptedServer(t, capture, "default", scriptStep{content: "unused"})
		registry := &core.BackendRegistry{}
		registerTestBackend(t, registry, "sum", sumServer.URL, models.ModelPurposeSummarization, nil)
		registerTestBackend(t, registry, "default", defaultServer.URL, models.ModelPurposeDefault, nil)
		pool := newTestPool(t)
		op := summaryroute.NewResolver(registry, pool).Begin(nil)

		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		errCh := make(chan error, 1)
		go func() {
			_, err := op.Generate(ctx, summaryMessages("body"), nil)
			errCh <- err
		}()

		assert.Equal(t, "sum", capture.waitArrival(t))
		cancel()
		err := waitForResult(t, errCh, "canceled generation")
		require.ErrorIs(t, err, context.Canceled)
		var attemptErr *summaryroute.AttemptError
		assert.False(t, errors.As(err, &attemptErr), "cancellation is not a backend fallback failure")
		assert.Empty(t, op.Failures())
		target, ok := op.Current()
		require.True(t, ok)
		assert.Equal(t, "sum", target.Name)
		assert.Equal(t, []string{"sum"}, capture.names())
	})

	t.Run("parent deadline stops without fallback", func(t *testing.T) {
		capture := newAttemptCapture()
		sumServer := newScriptedServer(t, capture, "sum", scriptStep{block: true})
		defaultServer := newScriptedServer(t, capture, "default", scriptStep{content: "unused"})
		registry := &core.BackendRegistry{}
		registerTestBackend(t, registry, "sum", sumServer.URL, models.ModelPurposeSummarization, func(cfg *config.ModelConfig) {
			cfg.RequestTimeout = "5s"
		})
		registerTestBackend(t, registry, "default", defaultServer.URL, models.ModelPurposeDefault, nil)
		pool := newTestPool(t)
		op := summaryroute.NewResolver(registry, pool).Begin(nil)

		ctx, cancel := context.WithTimeout(t.Context(), 300*time.Millisecond)
		defer cancel()
		errCh := make(chan error, 1)
		go func() {
			_, err := op.Generate(ctx, summaryMessages("body"), nil)
			errCh <- err
		}()

		assert.Equal(t, "sum", capture.waitArrival(t))
		err := waitForResult(t, errCh, "deadline generation")
		require.ErrorIs(t, err, context.DeadlineExceeded)
		var attemptErr *summaryroute.AttemptError
		assert.False(t, errors.As(err, &attemptErr), "the earlier parent deadline is not a backend timeout fallback")
		assert.Empty(t, op.Failures())
		target, ok := op.Current()
		require.True(t, ok)
		assert.Equal(t, "sum", target.Name)
		assert.Equal(t, []string{"sum"}, capture.names())
	})

	t.Run("canceled context blocks the next candidate", func(t *testing.T) {
		capture := newAttemptCapture()
		firstServer := newScriptedServer(t, capture, "first", scriptStep{status: 500})
		secondServer := newScriptedServer(t, capture, "second", scriptStep{content: "unused"})
		registry := &core.BackendRegistry{}
		registerTestBackend(t, registry, "first", firstServer.URL, models.ModelPurposeSummarization, nil)
		registerTestBackend(t, registry, "default", secondServer.URL, models.ModelPurposeDefault, nil)
		pool := newTestPool(t)
		op := summaryroute.NewResolver(registry, pool).Begin(nil)

		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		_, err := op.Generate(ctx, summaryMessages("first"), nil)
		var attemptErr *summaryroute.AttemptError
		require.ErrorAs(t, err, &attemptErr)
		assert.False(t, attemptErr.Exhausted)
		cancel()

		_, err = op.Generate(ctx, summaryMessages("second"), nil)
		require.ErrorIs(t, err, context.Canceled)
		var canceledAttempt *summaryroute.AttemptError
		assert.False(t, errors.As(err, &canceledAttempt))
		assert.Equal(t, []string{"first"}, capture.names())
		assert.Len(t, op.Failures(), 1)
		target, ok := op.Current()
		require.True(t, ok)
		assert.Equal(t, "default", target.Name, "the canceled wait did not skip the remaining candidate")
	})
}

func TestInlineInProgressIsTerminalForOperation(t *testing.T) {
	capture := newAttemptCapture()
	started := make(chan struct{})
	hold := make(chan struct{})
	server := newScriptedServer(t, capture, "sum", scriptStep{
		content: "first inline summary",
		started: started,
		hold:    hold,
	})
	registry := &core.BackendRegistry{}
	registerTestBackend(t, registry, "sum", server.URL, models.ModelPurposeSummarization, nil)
	pool := newTestPool(t, agentpool.WithMaxWorkers(1))
	resolver := summaryroute.NewResolver(registry, pool)

	var inlinePtr atomic.Pointer[agentpool.InlineSingleGeneration]
	type progressOutcome struct {
		firstErr        error
		secondErr       error
		secondCurrent   string
		secondFailures  int
		secondExhausted bool
	}
	outcomeCh := make(chan progressOutcome, 1)
	parent := &functionAgent{execute: func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
		inline := inlinePtr.Load()
		firstOp := resolver.Begin(nil)
		secondOp := resolver.Begin(nil)
		firstErrCh := make(chan error, 1)
		go func() {
			_, err := firstOp.Generate(ctx, summaryMessages("first inline"), inline)
			firstErrCh <- err
		}()
		select {
		case <-started:
		case <-ctx.Done():
			close(hold)
			outcomeCh <- progressOutcome{firstErr: ctx.Err(), secondErr: ctx.Err()}
			return nil, ctx.Err()
		}
		_, secondErr := secondOp.Generate(ctx, summaryMessages("second inline"), inline)
		secondTarget, _ := secondOp.Current()
		close(hold)
		firstErr := <-firstErrCh
		outcomeCh <- progressOutcome{
			firstErr:        firstErr,
			secondErr:       secondErr,
			secondCurrent:   secondTarget.Name,
			secondFailures:  len(secondOp.Failures()),
			secondExhausted: secondOp.Exhausted(),
		}
		return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "parent"}}}, nil
	}}

	parentCtx, cancel := context.WithTimeout(t.Context(), 3*time.Second)
	defer cancel()
	parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent")}
	callbackDone := make(chan struct{})
	task := &agentpool.AgentTask{
		ID:         "parent",
		Agent:      wrapInlineParent(parent, &inlinePtr),
		History:    &parentHistory,
		OnComplete: func(*agentpool.AgentResult) { close(callbackDone) },
	}
	require.NoError(t, pool.Submit(parentCtx, task))
	waitForSignal(t, callbackDone, "parent callback")

	got := waitForResult(t, outcomeCh, "inline in-progress outcome")
	require.NoError(t, got.firstErr)
	require.ErrorIs(t, got.secondErr, agentpool.ErrInlineInProgress)
	var attemptErr *summaryroute.AttemptError
	assert.False(t, errors.As(got.secondErr, &attemptErr), "in-progress inline rejection is terminal, not a fallback failure")
	assert.Equal(t, "sum", got.secondCurrent)
	assert.Zero(t, got.secondFailures)
	assert.False(t, got.secondExhausted)
	assert.Equal(t, []string{"sum"}, capture.names())
}

type inlineOperationOutcome struct {
	err         error
	currentName string
	currentOK   bool
	failures    int
	exhausted   bool
}

func submitInlineOperationTask(
	t *testing.T,
	pool *agentpool.AgentPool,
	resolver *summaryroute.Resolver,
	parentCtx context.Context,
) (chan inlineOperationOutcome, chan struct{}) {
	t.Helper()
	return submitInlineOperationTaskWithCaller(t, pool, resolver, parentCtx, nil)
}

func submitInlineOperationTaskWithCaller(
	t *testing.T,
	pool *agentpool.AgentPool,
	resolver *summaryroute.Resolver,
	parentCtx context.Context,
	callerCtx context.Context,
) (chan inlineOperationOutcome, chan struct{}) {
	t.Helper()
	var inlinePtr atomic.Pointer[agentpool.InlineSingleGeneration]
	outcomeCh := make(chan inlineOperationOutcome, 1)
	callbackDone := make(chan struct{})
	parent := &functionAgent{execute: func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
		if callerCtx != nil {
			ctx = callerCtx
		}
		op := resolver.Begin(nil)
		_, err := op.Generate(ctx, summaryMessages("inline body"), inlinePtr.Load())
		target, ok := op.Current()
		outcomeCh <- inlineOperationOutcome{
			err:         err,
			currentName: target.Name,
			currentOK:   ok,
			failures:    len(op.Failures()),
			exhausted:   op.Exhausted(),
		}
		return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "parent"}}}, nil
	}}
	parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent")}
	task := &agentpool.AgentTask{
		ID:         "parent",
		Agent:      wrapInlineParent(parent, &inlinePtr),
		History:    &parentHistory,
		OnComplete: func(*agentpool.AgentResult) { close(callbackDone) },
	}
	require.NoError(t, pool.Submit(parentCtx, task))
	return outcomeCh, callbackDone
}

func TestInlinePathParentCancellationAndDeadlineAreTerminal(t *testing.T) {
	newFixture := func(t *testing.T) (*attemptCapture, *agentpool.AgentPool, *summaryroute.Resolver) {
		t.Helper()
		capture := newAttemptCapture()
		sumServer := newScriptedServer(t, capture, "sum", scriptStep{block: true})
		defaultServer := newScriptedServer(t, capture, "default", scriptStep{content: "unused"})
		registry := &core.BackendRegistry{}
		registerTestBackend(t, registry, "sum", sumServer.URL, models.ModelPurposeSummarization, func(cfg *config.ModelConfig) {
			cfg.RequestTimeout = "5s"
		})
		registerTestBackend(t, registry, "default", defaultServer.URL, models.ModelPurposeDefault, nil)
		pool := newTestPool(t, agentpool.WithMaxWorkers(1))
		return capture, pool, summaryroute.NewResolver(registry, pool)
	}

	t.Run("cancellation", func(t *testing.T) {
		capture, pool, resolver := newFixture(t)
		parentCtx, cancel := context.WithCancel(t.Context())
		defer cancel()
		outcomeCh, callbackDone := submitInlineOperationTask(t, pool, resolver, parentCtx)

		assert.Equal(t, "sum", capture.waitArrival(t))
		cancel()
		got := waitForResult(t, outcomeCh, "inline cancellation outcome")
		waitForSignal(t, callbackDone, "parent callback")

		require.ErrorIs(t, got.err, context.Canceled)
		var attemptErr *summaryroute.AttemptError
		assert.False(t, errors.As(got.err, &attemptErr))
		assert.Zero(t, got.failures)
		assert.False(t, got.exhausted)
		assert.True(t, got.currentOK)
		assert.Equal(t, "sum", got.currentName)
		assert.Equal(t, []string{"sum"}, capture.names())
	})

	t.Run("deadline", func(t *testing.T) {
		capture, pool, resolver := newFixture(t)
		parentCtx, cancel := context.WithTimeout(t.Context(), 300*time.Millisecond)
		defer cancel()
		outcomeCh, callbackDone := submitInlineOperationTask(t, pool, resolver, parentCtx)

		assert.Equal(t, "sum", capture.waitArrival(t))
		got := waitForResult(t, outcomeCh, "inline deadline outcome")
		waitForSignal(t, callbackDone, "parent callback")

		require.ErrorIs(t, got.err, context.DeadlineExceeded)
		var attemptErr *summaryroute.AttemptError
		assert.False(t, errors.As(got.err, &attemptErr), "the earlier parent deadline is not a backend timeout fallback")
		assert.Zero(t, got.failures)
		assert.False(t, got.exhausted)
		assert.True(t, got.currentOK)
		assert.Equal(t, "sum", got.currentName)
		assert.Equal(t, []string{"sum"}, capture.names())
	})

	t.Run("equal parent deadline shares cancellation without a fallback", func(t *testing.T) {
		capture := newAttemptCapture()
		sumServer := newScriptedServer(t, capture, "sum", scriptStep{content: "shared deadline summary"})
		defaultServer := newScriptedServer(t, capture, "default", scriptStep{content: "unused"})
		registry := &core.BackendRegistry{}
		registerTestBackend(t, registry, "sum", sumServer.URL, models.ModelPurposeSummarization, func(cfg *config.ModelConfig) {
			cfg.RequestTimeout = "5s"
		})
		registerTestBackend(t, registry, "default", defaultServer.URL, models.ModelPurposeDefault, nil)
		pool := newTestPool(t, agentpool.WithMaxWorkers(1))
		resolver := summaryroute.NewResolver(registry, pool)

		// A live parent deadline remains visible through the cleanup context.
		parentCtx := newManualDeadlineContext(time.Now().Add(time.Second))
		outcomeCh, callbackDone := submitInlineOperationTask(t, pool, resolver, parentCtx)
		got := waitForResult(t, outcomeCh, "equal parent deadline outcome")
		waitForSignal(t, callbackDone, "parent callback")

		require.NoError(t, got.err)
		assert.Zero(t, got.failures)
		assert.False(t, got.exhausted)
		assert.True(t, got.currentOK)
		assert.Equal(t, "sum", got.currentName)
		assert.Equal(t, []string{"sum"}, capture.names())
	})

	t.Run("expired caller deadline preserves the current candidate", func(t *testing.T) {
		capture := newAttemptCapture()
		sumServer := newScriptedServer(t, capture, "sum", scriptStep{content: "caller deadline summary"})
		defaultServer := newScriptedServer(t, capture, "default", scriptStep{content: "unused"})
		registry := &core.BackendRegistry{}
		registerTestBackend(t, registry, "sum", sumServer.URL, models.ModelPurposeSummarization, func(cfg *config.ModelConfig) {
			cfg.RequestTimeout = "5s"
		})
		registerTestBackend(t, registry, "default", defaultServer.URL, models.ModelPurposeDefault, nil)
		pool := newTestPool(t, agentpool.WithMaxWorkers(1))
		resolver := summaryroute.NewResolver(registry, pool)

		// The caller deadline precedes the worker deadline.
		callerCtx := newManualDeadlineContext(time.Now().Add(-time.Second))
		outcomeCh, callbackDone := submitInlineOperationTaskWithCaller(t, pool, resolver, t.Context(), callerCtx)
		got := waitForResult(t, outcomeCh, "caller deadline outcome")
		waitForSignal(t, callbackDone, "parent callback")

		require.ErrorIs(t, got.err, context.DeadlineExceeded)
		require.ErrorIs(t, got.err, agentpool.ErrGenerationContextEnded)
		assert.Zero(t, got.failures)
		assert.False(t, got.exhausted)
		assert.True(t, got.currentOK)
		assert.Equal(t, "sum", got.currentName)
		assert.Empty(t, capture.names())
		assert.NoError(t, callerCtx.Err())
	})
}

func TestInfrastructureErrorsDoNotChangeModels(t *testing.T) {
	capture := newAttemptCapture()
	server := newScriptedServer(t, capture, "sum", scriptStep{content: "unused"})
	newRegistry := func(t *testing.T) *core.BackendRegistry {
		t.Helper()
		registry := &core.BackendRegistry{}
		registerTestBackend(t, registry, "sum", server.URL, models.ModelPurposeSummarization, nil)
		registerTestBackend(t, registry, "default", server.URL, models.ModelPurposeDefault, nil)
		return registry
	}
	assertStoppedBeforeFallback := func(t *testing.T, op *summaryroute.Operation, err error) {
		t.Helper()
		var attemptErr *summaryroute.AttemptError
		assert.False(t, errors.As(err, &attemptErr), "infrastructure errors must not be recorded as fallback failures")
		assert.Empty(t, op.Failures())
		target, ok := op.Current()
		require.True(t, ok)
		assert.Equal(t, "sum", target.Name, "the candidate must not advance to another model")
		assert.False(t, op.Exhausted())
	}

	t.Run("nil pool", func(t *testing.T) {
		registry := newRegistry(t)
		op := summaryroute.NewResolver(registry, nil).Begin(nil)
		_, err := op.Generate(t.Context(), summaryMessages("body"), nil)
		require.ErrorIs(t, err, summaryroute.ErrPoolUnavailable)
		assertStoppedBeforeFallback(t, op, err)
	})

	t.Run("stopped pool", func(t *testing.T) {
		registry := newRegistry(t)
		pool := agentpool.New(agentpool.WithMaxWorkers(1))
		pool.StopAndWait()
		op := summaryroute.NewResolver(registry, pool).Begin(nil)
		_, err := op.Generate(t.Context(), summaryMessages("body"), nil)
		require.ErrorIs(t, err, agentpool.ErrPoolStopped)
		assert.NotErrorIs(t, err, context.Canceled)
		assertStoppedBeforeFallback(t, op, err)
	})

	t.Run("saturated pool", func(t *testing.T) {
		registry := newRegistry(t)
		pool := agentpool.New(
			agentpool.WithMaxWorkers(1),
			agentpool.WithQueueSize(1),
			agentpool.WithNonBlocking(true),
			agentpool.WithTaskTimeout(5*time.Second),
		)
		blocker := newBlockingAgent()
		t.Cleanup(func() {
			close(blocker.release)
			pool.StopAndWait()
		})
		blockerHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "blocker")}
		require.NoError(t, pool.Submit(t.Context(), &agentpool.AgentTask{Agent: blocker, History: &blockerHistory}))
		waitForSignal(t, blocker.started, "blocker start")
		fillerHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "filler")}
		require.NoError(t, pool.Submit(t.Context(), &agentpool.AgentTask{Agent: &functionAgent{}, History: &fillerHistory}))

		op := summaryroute.NewResolver(registry, pool).Begin(nil)
		_, err := op.Generate(t.Context(), summaryMessages("body"), nil)
		require.ErrorIs(t, err, agentpool.ErrPoolFull)
		assertStoppedBeforeFallback(t, op, err)
	})

	t.Run("unavailable inline capability", func(t *testing.T) {
		registry := newRegistry(t)
		pool := newTestPool(t)
		op := summaryroute.NewResolver(registry, pool).Begin(nil)
		_, err := op.Generate(t.Context(), summaryMessages("body"), &agentpool.InlineSingleGeneration{})
		require.ErrorIs(t, err, agentpool.ErrInlineUnavailable)
		assertStoppedBeforeFallback(t, op, err)
	})

	assert.Zero(t, capture.count(), "infrastructure failures must not call any backend")
}

func TestInlineGenerationUsesActiveWorkerThroughOperation(t *testing.T) {
	capture := newAttemptCapture()
	server := newScriptedServer(t, capture, "sum", scriptStep{
		content: "inline summary",
		usage:   totalTokensFor(4, 2),
	})
	registry := &core.BackendRegistry{}
	registerTestBackend(t, registry, "sum", server.URL, models.ModelPurposeSummarization, nil)
	pool := newTestPool(t, agentpool.WithMaxWorkers(1))
	resolver := summaryroute.NewResolver(registry, pool)

	var inlinePtr atomic.Pointer[agentpool.InlineSingleGeneration]
	type outcome struct {
		result summaryroute.Result
		err    error
	}
	outcomeCh := make(chan outcome, 1)
	parent := &functionAgent{execute: func(ctx context.Context, _ *[]llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
		op := resolver.Begin(nil)
		result, err := op.Generate(ctx, summaryMessages("inline transcript"), inlinePtr.Load())
		outcomeCh <- outcome{result: result, err: err}
		return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "parent"}}}, nil
	}}

	parentCtx, cancel := context.WithTimeout(t.Context(), 2*time.Second)
	defer cancel()
	parentHistory := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "parent task")}
	callbackDone := make(chan struct{})
	task := &agentpool.AgentTask{
		ID:         "parent",
		Agent:      wrapInlineParent(parent, &inlinePtr),
		History:    &parentHistory,
		OnComplete: func(*agentpool.AgentResult) { close(callbackDone) },
	}
	require.NoError(t, pool.Submit(parentCtx, task))
	waitForSignal(t, callbackDone, "parent callback")

	got := waitForResult(t, outcomeCh, "inline summary result")
	require.NoError(t, got.err)
	assert.Equal(t, "inline summary", got.result.Text)
	assert.Equal(t, "sum", got.result.Target.Name)
	assert.Equal(t, 1, capture.count())
	assert.Equal(t, 2, len(parentHistory))

	stats := pool.Stats()
	assert.Equal(t, uint64(1), stats.SubmittedTasks)
	assert.Equal(t, uint64(1), stats.CompletedTasks)
	assert.Equal(t, uint64(0), stats.FailedTasks)
}

func TestIncompleteOutputFallsBack(t *testing.T) {
	for _, reason := range []string{"length", "content_filter"} {
		t.Run(reason, func(t *testing.T) {
			capture := newAttemptCapture()
			first := newScriptedServer(t, capture, "sum", scriptStep{content: "incomplete", finish: reason, usage: totalTokensFor(7, 3)})
			second := newScriptedServer(t, capture, "default", scriptStep{content: "complete"})
			registry := &core.BackendRegistry{}
			registerTestBackend(t, registry, "sum", first.URL, models.ModelPurposeSummarization, nil)
			registerTestBackend(t, registry, "default", second.URL, models.ModelPurposeDefault, nil)
			op := summaryroute.NewResolver(registry, newTestPool(t)).Begin(nil)
			_, err := op.Generate(t.Context(), summaryMessages("transcript"), nil)
			require.Error(t, err)
			require.Len(t, op.Failures(), 1)
			require.EqualValues(t, 7, op.Failures()[0].Usage.PromptTokens)
			result, err := op.Generate(t.Context(), summaryMessages("transcript"), nil)
			require.NoError(t, err)
			require.Equal(t, "complete", result.Text)
		})
	}
}

type inlineParentCompactor struct {
	parent agentpool.Agent
	handle *atomic.Pointer[agentpool.InlineSingleGeneration]
}

func (c *inlineParentCompactor) BeforeRequest(context.Context, *[]llms.MessageContent) error {
	return nil
}
func (c *inlineParentCompactor) ObserveResponse(context.Context, lightweight.ResponseObservation) error {
	return nil
}
func (c *inlineParentCompactor) BeforeRequestWithSingleGeneration(ctx context.Context, h *[]llms.MessageContent, op lightweight.SingleGenerationOperation) error {
	c.handle.Store(op.(*agentpool.InlineSingleGeneration))
	_, err := c.parent.Execute(ctx, h)
	return err
}

type inlineParentModel struct{}

func (inlineParentModel) GenerateContent(context.Context, []llms.MessageContent, ...llms.CallOption) (*llms.ContentResponse, error) {
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: "parent"}}}, nil
}
func (inlineParentModel) Call(context.Context, string, ...llms.CallOption) (string, error) {
	return "parent", nil
}
func wrapInlineParent(parent agentpool.Agent, handle *atomic.Pointer[agentpool.InlineSingleGeneration]) *lightweight.Agent {
	return lightweight.New(inlineParentModel{}, nil, lightweight.WithSessionCompactor(&inlineParentCompactor{parent, handle}))
}
