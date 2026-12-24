package sessioncompact

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/contextestimator"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

type rwTestRequestRecord struct {
	target      SummaryTarget
	messages    []llms.MessageContent
	deadline    time.Time
	hasDeadline bool
}

type rwTestRejectRecord struct {
	kind  SummaryFailureKind
	cause error
}

type rwTestOperation struct {
	targets  []SummaryTarget
	index    int
	requests []rwTestRequestRecord
	rejects  []rwTestRejectRecord
	handler  func(op *rwTestOperation, ctx context.Context, target SummaryTarget, messages []llms.MessageContent) (SummaryResult, error)
}

func (o *rwTestOperation) Current() (SummaryTarget, bool) {
	if o.index >= len(o.targets) {
		return SummaryTarget{}, false
	}
	return o.targets[o.index], true
}

func (o *rwTestOperation) Generate(ctx context.Context, messages []llms.MessageContent) (SummaryResult, error) {
	target, ok := o.Current()
	if !ok {
		return SummaryResult{}, fmt.Errorf("fake summary operation exhausted")
	}
	deadline, hasDeadline := ctx.Deadline()
	o.requests = append(o.requests, rwTestRequestRecord{
		target:      target,
		messages:    messages,
		deadline:    deadline,
		hasDeadline: hasDeadline,
	})
	result, err := o.handler(o, ctx, target, messages)
	if err != nil {
		if attempt, ok := asSummaryAttempt(err); ok && !attempt.Exhausted {
			o.index++
		} else {
			o.index = len(o.targets)
		}
		return SummaryResult{}, err
	}
	if result.Target == (SummaryTarget{}) {
		result.Target = target
	}
	return result, nil
}

func (o *rwTestOperation) RejectCurrent(kind SummaryFailureKind, cause error) {
	o.rejects = append(o.rejects, rwTestRejectRecord{kind: kind, cause: cause})
	o.index++
}

func (o *rwTestOperation) failCurrent(kind SummaryFailureKind, usage SummaryUsage) error {
	return o.failCurrentWithError(kind, usage, errors.New("scripted summary failure"))
}

func (o *rwTestOperation) failCurrentWithError(kind SummaryFailureKind, usage SummaryUsage, cause error) error {
	return &SummaryAttemptError{
		Failure: SummaryFailure{
			Backend: "fake",
			Source:  "configured_summarization",
			Kind:    kind,
			Err:     cause,
			Usage:   usage,
		},
		Exhausted: o.index >= len(o.targets)-1,
	}
}

type rwTestRunner struct {
	begins int
	op     func() SummaryOperation
}

func (r *rwTestRunner) Begin() SummaryOperation {
	r.begins++
	return r.op()
}

type rwTestArchiveRecord struct {
	region  RegionKind
	removed []llms.MessageContent
}

type rwTestArchiveWriter struct {
	calls   []rwTestArchiveRecord
	pathFor func(region RegionKind, call int) string
	failFor func(region RegionKind, call int) error
}

func (w *rwTestArchiveWriter) WriteRegion(ctx context.Context, region RegionKind, removed []llms.MessageContent) (ArchiveReference, error) {
	if err := ctx.Err(); err != nil {
		return ArchiveReference{}, err
	}
	call := len(w.calls)
	w.calls = append(w.calls, rwTestArchiveRecord{region: region, removed: removed})
	if w.failFor != nil {
		if err := w.failFor(region, call); err != nil {
			return ArchiveReference{}, err
		}
	}
	path := fmt.Sprintf("/archive/%s-%03d.md", region, call)
	if w.pathFor != nil {
		path = w.pathFor(region, call)
	}
	return ArchiveReference{Path: path}, nil
}

func rwTestInput(
	t *testing.T,
	limits Limits,
	state contextestimator.State,
	shape RequestShape,
	planInput PlanInput,
) (RewriteInput, Plan, *Planner) {
	t.Helper()
	planner := mustPlanner(t, limits, state, shape)
	plan, err := planner.Plan(planInput)
	require.NoError(t, err)
	require.True(t, plan.Triggered, "fixture must trigger compaction: safe=%d trigger=%d", plan.Before.Forecast.SafeTokens, limits.EffectiveTriggerTokens)
	require.NotEmpty(t, plan.Regions, "fixture must produce a planned region")
	shapeCopy := shape
	shapeCopy.Tools = append([]llms.Tool(nil), shape.Tools...)
	input := RewriteInput{
		History:                cloneHistoryForRewrite(planInput.History),
		Layout:                 cloneLayout(planInput.Layout),
		Plan:                   plan,
		Shape:                  shapeCopy,
		InheritedSummary:       planInput.InheritedSummary,
		WorkingSummary:         planInput.WorkingSummary,
		UnseenStart:            planInput.UnseenStart,
		InheritedReminderBytes: planInput.InheritedReminderBytes,
		WorkingReminderBytes:   planInput.WorkingReminderBytes,
	}
	return input, plan, planner
}

func rwTestHumanText(messages []llms.MessageContent) string {
	for _, message := range messages {
		if message.Role != llms.ChatMessageTypeHuman {
			continue
		}
		for _, part := range message.Parts {
			if text, ok := part.(llms.TextContent); ok {
				return text.Text
			}
		}
	}
	return ""
}

func rwTestSystemText(messages []llms.MessageContent) string {
	for _, message := range messages {
		if message.Role != llms.ChatMessageTypeSystem {
			continue
		}
		for _, part := range message.Parts {
			if text, ok := part.(llms.TextContent); ok {
				return text.Text
			}
		}
	}
	return ""
}

func rwTestAssertOnlyTextRequests(t *testing.T, messages []llms.MessageContent) {
	t.Helper()
	require.Len(t, messages, 2)
	assert.Equal(t, llms.ChatMessageTypeSystem, messages[0].Role)
	assert.Equal(t, llms.ChatMessageTypeHuman, messages[1].Role)
	for _, message := range messages {
		for _, part := range message.Parts {
			_, ok := part.(llms.TextContent)
			assert.True(t, ok, "summary requests must carry only text content, got %T", part)
		}
		assert.Empty(t, message.ReasoningContent)
	}
}

func rwTestTagged(prefix, marker string, size int) string {
	return fmt.Sprintf("%s%s", prefix, fixedWidth(marker, size))
}

func TestSummaryRewriter_PromptPrecedenceAndPlacement(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	history := []llms.MessageContent{
		sys("SYSTEM-STATIC"),
		human("TASK-PROTECTED"),
		human(rwTestTagged("removed-region-", "REMOVED", 2600)),
		assistantText(rwTestTagged("retained-assistant-", "TAIL", 80)),
		human("retained-recent"),
	}
	layout := NewMinimalLayout(2)
	input, plan, _ := rwTestInput(t, limits, state, RequestShape{}, PlanInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.Len(t, plan.Regions, 1)
	regionPlan := plan.Regions[0]
	require.Equal(t, RegionWorking, regionPlan.Region)
	original := cloneHistoryForRewrite(input.History)

	customPrompt := "  CUSTOM SYSTEM PROMPT\npreserve exact whitespace\t\n"
	dir := shortTempDir(t)
	target := SummaryTarget{Name: "summarizer", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}
	op := &rwTestOperation{
		targets: []SummaryTarget{target},
		handler: func(_ *rwTestOperation, _ context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
			return SummaryResult{
				Text: "## Summary\n- decision: keep exact prompt",
				Usage: SummaryUsage{
					PromptTokens:       21,
					CompletionTokens:   9,
					TotalTokens:        30,
					PromptReported:     true,
					CompletionReported: true,
					TotalReported:      true,
				},
			}, nil
		},
	}
	runner := &rwTestRunner{op: func() SummaryOperation { return op }}
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: runner,
		CleanupPrompt: customPrompt,
		ArchiveDir:    dir,
		Identity:      "session",
		ChatID:        42,
		TaskTimeout:   2 * time.Minute,
	})
	require.NoError(t, err)
	assert.Equal(t, customPrompt, rewriter.prompt)

	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.NotNil(t, result.History)
	assert.Equal(t, original, input.History, "rewrite must not mutate input history")
	assert.True(t, result.WorkingSummary)
	assert.Equal(t, 1, result.SummaryCalls)
	assert.Equal(t, SummaryUsage{
		PromptTokens:       21,
		CompletionTokens:   9,
		TotalTokens:        30,
		PromptReported:     true,
		CompletionReported: true,
		TotalReported:      true,
	}, result.SummaryUsage)
	require.Len(t, op.requests, 1)
	assert.Equal(t, 1, runner.begins)
	request := op.requests[0]
	rwTestAssertOnlyTextRequests(t, request.messages)
	assert.Equal(t, customPrompt, rwTestSystemText(request.messages), "custom system prompt must be byte-for-byte exact")
	humanText := rwTestHumanText(request.messages)
	assert.Contains(t, humanText, fmt.Sprintf("Output goal: at most %d tokens.", regionPlan.SummaryBudgetTokens))
	assert.Contains(t, humanText, "BEGIN TRANSCRIPT DATA")
	assert.Contains(t, humanText, "END TRANSCRIPT DATA")
	assert.NotContains(t, rwTestSystemText(request.messages), "Output goal")
	requestBytes, err := cleanupRequestBytes(request.messages)
	require.NoError(t, err)
	byteWindow, err := summaryInputWindow(target)
	require.NoError(t, err)
	assert.LessOrEqual(t, requestBytes, byteWindow)
	assert.True(t, request.hasDeadline)

	archivePath := filepath.Join(dir, "session", "session_001.md")
	absArchive, err := filepath.Abs(archivePath)
	require.NoError(t, err)
	require.FileExists(t, absArchive)
	assert.Contains(t, mustReadFile(t, absArchive), "removed-region-REMOVED")
	replacementText := combineSummaryAndReminder("## Summary\n- decision: keep exact prompt", ArchiveReminder(absArchive))
	require.Len(t, result.History, 5)
	assert.Equal(t, llms.ChatMessageTypeHuman, result.History[2].Role)
	assert.Equal(t, replacementText, rwTestMessageText(result.History[2]))
	assert.Equal(t, rwTestTagged("retained-assistant-", "TAIL", 80), rwTestMessageText(result.History[3]))
	assert.Equal(t, "retained-recent", rwTestMessageText(result.History[4]))
	assert.Equal(t, 1+2, result.Layout.Segments[len(result.Layout.Segments)-1].Count)
	assert.Contains(t, replacementText, absArchive)

	t.Run("built-in prompt fallback", func(t *testing.T) {
		op := &rwTestOperation{
			targets: []SummaryTarget{{Name: "summarizer", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}},
			handler: func(_ *rwTestOperation, _ context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
				return SummaryResult{Text: "fallback prompt summary"}, nil
			},
		}
		runner := &rwTestRunner{op: func() SummaryOperation { return op }}
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: runner,
			CleanupPrompt: "",
			ArchiveWriter: &rwTestArchiveWriter{},
			Identity:      "session",
		})
		require.NoError(t, err)
		assert.Equal(t, defaultAdaptiveCleanupPrompt, rewriter.prompt)
		for _, phrase := range []string{
			"Task state", "Decisions", "reasons", "effects", "Completed actions", "evidence",
			"Artifacts", "paths", "Identifiers", "parameters", "Errors", "failures", "Unresolved work", "pending work", "next steps",
		} {
			assert.Contains(t, defaultAdaptiveCleanupPrompt, phrase)
		}
		result, err := rewriter.Rewrite(t.Context(), input)
		require.NoError(t, err)
		require.NotNil(t, result.History)
		require.Len(t, op.requests, 1)
		assert.Equal(t, defaultAdaptiveCleanupPrompt, rwTestSystemText(op.requests[0].messages))
	})
}

func TestSummaryRewriter_CleanupWindowUsesIndependentByteBudget(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	history := []llms.MessageContent{
		sys("SYSTEM-STATIC"),
		human("TASK-PROTECTED"),
	}
	for i := range 12 {
		history = append(history, human(rwTestTagged(
			fmt.Sprintf("group%d-", i), fmt.Sprintf("G%d", i), 800,
		)))
	}
	history = append(history, assistantText(rwTestTagged("retained-", "TAIL", 80)), human("recent"))
	layout := NewMinimalLayout(2)
	input, plan, _ := rwTestInput(t, limits, state, RequestShape{}, PlanInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.Len(t, plan.Regions, 1)
	target := SummaryTarget{Name: "summarizer", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}
	tokenWindow := int64(target.Capacity - target.MaxTokens)
	byteWindow, err := summaryInputWindow(target)
	require.NoError(t, err)
	require.Equal(t, tokenWindow, byteWindow)
	op := &rwTestOperation{
		targets: []SummaryTarget{target},
		handler: func(_ *rwTestOperation, _ context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
			return SummaryResult{Text: "SINGLE SUMMARY"}, nil
		},
	}
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
		CleanupPrompt: "PROMPT",
		ArchiveWriter: &rwTestArchiveWriter{},
		Identity:      "units",
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.NotNil(t, result.History)
	require.NotEmpty(t, op.requests)
	assert.Equal(t, len(op.requests), result.SummaryCalls)
	requestBytes, err := cleanupRequestBytes(op.requests[0].messages)
	require.NoError(t, err)
	assert.LessOrEqual(t, requestBytes, tokenWindow)
	assert.LessOrEqual(t, requestBytes, byteWindow, "request bytes must fit the cleanup byte window")
	assert.NotContains(t, rwTestHumanText(op.requests[0].messages), "PARTIAL SUMMARIES")
	assert.Contains(t, renderTranscript(result.History), "SINGLE SUMMARY")
}

func TestSummaryRewriter_ProviderThinkingCanariesExcludedFromCleanup(t *testing.T) {
	const (
		thinkingCanary       = "THINKING-CANARY-4c1e"
		redactedCanary       = "REDACTED-CANARY-7b92"
		cachedThinkingCanary = "CACHED-THINKING-CANARY-0d55"
		removedReasoning     = "REMOVED-REASONING-CANARY-a713"
		retainedThinking     = "RETAINED-THINKING-CANARY-f08b"
		retainedRedacted     = "RETAINED-REDACTED-CANARY-1e6d"
		retainedCachedThink  = "RETAINED-CACHED-THINKING-6a2f"
		retainedReasoning    = "RETAINED-REASONING-CANARY-93bc"
	)
	limits := sessionTestLimits(t)
	state := coldState()
	history := []llms.MessageContent{
		sys("SYSTEM-STATIC"),
		human("TASK-PROTECTED"),
		{
			Role: llms.ChatMessageTypeAI,
			Parts: []llms.ContentPart{
				llms.TextContent{Text: rwTestTagged("removed-", "REMOVED", 2600)},
				llms.ThinkingContent{Thinking: fmt.Sprintf("%s%s", thinkingCanary, strings.Repeat("Q", 6000)), Signature: "sig"},
				llms.RedactedThinkingContent{Data: redactedCanary},
				llms.CachedContent{
					ContentPart:  llms.ThinkingContent{Thinking: cachedThinkingCanary},
					CacheControl: &llms.CacheControl{Type: "ephemeral"},
				},
			},
			ReasoningContent: removedReasoning,
		},
		human("retained-user"),
		{
			Role: llms.ChatMessageTypeAI,
			Parts: []llms.ContentPart{
				llms.TextContent{Text: "retained-assistant"},
				llms.ThinkingContent{Thinking: retainedThinking, Signature: "retained-sig"},
				llms.RedactedThinkingContent{Data: retainedRedacted},
				llms.CachedContent{
					ContentPart:  llms.ThinkingContent{Thinking: retainedCachedThink},
					CacheControl: &llms.CacheControl{Type: "ephemeral"},
				},
			},
			ReasoningContent: retainedReasoning,
		},
		human("recent"),
	}
	layout := NewMinimalLayout(2)
	input, plan, _ := rwTestInput(t, limits, state, RequestShape{ReplayReasoning: true}, PlanInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.Len(t, plan.Regions, 1)
	dir := shortTempDir(t)
	target := SummaryTarget{Name: "summarizer", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}
	op := &rwTestOperation{
		targets: []SummaryTarget{target},
		handler: func(_ *rwTestOperation, _ context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
			return SummaryResult{Text: "THINKING-FREE SUMMARY"}, nil
		},
	}
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
		CleanupPrompt: "PROMPT",
		ArchiveDir:    dir,
		Identity:      "thinking",
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.NotNil(t, result.History)
	require.Len(t, op.requests, 1)
	assert.Equal(t, 1, result.SummaryCalls)
	request := op.requests[0]
	rwTestAssertOnlyTextRequests(t, request.messages)
	requestRendered := renderTranscript(request.messages)
	assert.Contains(t, requestRendered, "removed-REMOVED")
	for _, canary := range []string{
		thinkingCanary, redactedCanary, cachedThinkingCanary, removedReasoning,
		retainedThinking, retainedRedacted, retainedCachedThink, retainedReasoning,
	} {
		assert.NotContains(t, requestRendered, canary, "cleanup request must exclude provider reasoning canary %q", canary)
	}
	archives := rwTestArchiveFiles(t, dir)
	require.Len(t, archives, 1)
	archiveContent := mustReadFile(t, archives[0])
	for _, canary := range []string{thinkingCanary, redactedCanary, cachedThinkingCanary, removedReasoning} {
		assert.Contains(t, archiveContent, canary, "local archive must preserve removed provider reasoning canary %q", canary)
	}
	assert.Equal(t, removedReasoning, input.History[2].ReasoningContent)
	assert.Equal(t, retainedReasoning, input.History[4].ReasoningContent)
	liveRendered := renderTranscript(result.History)
	assert.NotContains(t, liveRendered, "removed-REMOVED")
	for _, canary := range []string{retainedThinking, retainedRedacted, retainedCachedThink, retainedReasoning} {
		assert.Contains(t, liveRendered, canary, "retained live message must preserve provider reasoning canary %q", canary)
	}
	var retainedMessage llms.MessageContent
	for _, message := range result.History {
		if message.ReasoningContent == retainedReasoning {
			retainedMessage = message
		}
	}
	require.Equal(t, llms.ChatMessageTypeAI, retainedMessage.Role)
	var foundThinking, foundRedacted, foundCachedThinking bool
	for _, part := range retainedMessage.Parts {
		switch value := part.(type) {
		case llms.ThinkingContent:
			if value.Thinking == retainedThinking {
				foundThinking = true
			}
		case llms.RedactedThinkingContent:
			if value.Data == retainedRedacted {
				foundRedacted = true
			}
		case llms.CachedContent:
			if inner, ok := value.ContentPart.(llms.ThinkingContent); ok && inner.Thinking == retainedCachedThink {
				foundCachedThinking = true
			}
		}
	}
	assert.True(t, foundThinking, "retained live ThinkingContent part must survive")
	assert.True(t, foundRedacted, "retained live RedactedThinkingContent part must survive")
	assert.True(t, foundCachedThinking, "retained live cached ThinkingContent part must survive")
}

func TestSummaryRewriter_ReasoningCanaryExcludedFromFallbackRequests(t *testing.T) {
	const canary = "REASONING-CANARY-7f3a9d"
	const retainedCanary = "RETAINED-REASONING-CANARY-91bc"
	limits := sessionTestLimits(t)
	state := coldState()
	history := []llms.MessageContent{
		sys("SYSTEM-STATIC"),
		human("TASK-PROTECTED"),
		assistantTextWithReasoning(rwTestTagged("removed-assistant-", "REMOVED", 2600), canary),
		human("retained-user"),
		assistantTextWithReasoning("retained-assistant", retainedCanary),
		human("retained-recent"),
	}
	layout := NewMinimalLayout(2)
	input, plan, _ := rwTestInput(t, limits, state, RequestShape{ReplayReasoning: true}, PlanInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.Len(t, plan.Regions, 1)
	require.Equal(t, canary, input.History[2].ReasoningContent)
	require.Equal(t, retainedCanary, input.History[4].ReasoningContent)

	dir := shortTempDir(t)
	op := &rwTestOperation{
		targets: []SummaryTarget{
			{Name: "primary-sum", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500},
			{Name: "fallback-sum", Source: "session", Capacity: 5000, MaxTokens: 500},
		},
		handler: func(op *rwTestOperation, _ context.Context, target SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
			if target.Name == "primary-sum" {
				return SummaryResult{}, op.failCurrent(SummaryFailureGeneration, SummaryUsage{
					PromptTokens: 5, CompletionTokens: 2, TotalTokens: 7,
					PromptReported: true, CompletionReported: true, TotalReported: true,
				})
			}
			return SummaryResult{Text: "FALLBACK SUMMARY", Usage: SummaryUsage{
				PromptTokens: 10, CompletionTokens: 4, TotalTokens: 14,
				PromptReported: true, CompletionReported: true, TotalReported: true,
			}}, nil
		},
	}
	runner := &rwTestRunner{op: func() SummaryOperation { return op }}
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: runner,
		CleanupPrompt: "CUSTOM EXCLUDE REASONING",
		ArchiveDir:    dir,
		Identity:      "canary",
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.NotNil(t, result.History)
	assert.Equal(t, 2, result.SummaryCalls)
	assert.Equal(t, SummaryUsage{
		PromptTokens: 15, CompletionTokens: 6, TotalTokens: 21,
		PromptReported: true, CompletionReported: true, TotalReported: true,
	}, result.SummaryUsage)
	assert.Equal(t, 1, result.FallbackAttempts, "the fallback candidate attempt must be counted once")
	assert.Equal(t, len(result.History), result.RetainedMessages)
	assert.Greater(t, result.ArchivedMessages, 0)
	assert.Equal(t, "fallback-sum", result.SummaryBackend)
	assert.Equal(t, "session", result.SummarySource)
	assert.Greater(t, result.SummaryBytes, int64(0))
	require.Len(t, op.requests, 2)
	for _, request := range op.requests {
		rwTestAssertOnlyTextRequests(t, request.messages)
		rendered := renderTranscript(request.messages)
		assert.NotContains(t, rendered, canary, "removed reasoning canary must not enter any cleanup request")
		assert.NotContains(t, rendered, retainedCanary, "retained reasoning canary must not enter any cleanup request")
		assert.Equal(t, "CUSTOM EXCLUDE REASONING", rwTestSystemText(request.messages))
	}
	archives := rwTestArchiveFiles(t, dir)
	require.NotEmpty(t, archives)
	archiveContainsRemovedReasoning := false
	for _, file := range archives {
		content := mustReadFile(t, file)
		if strings.Contains(content, "removed-assistant-REMOVED") {
			archiveContainsRemovedReasoning = true
			assert.Contains(t, content, canary, "local archive must preserve removed reasoning")
		}
	}
	assert.True(t, archiveContainsRemovedReasoning)
	assert.Equal(t, canary, input.History[2].ReasoningContent, "original removed message reasoning remains intact")
	assert.Equal(t, retainedCanary, input.History[4].ReasoningContent, "original retained message reasoning remains intact")
	assert.False(t, rwTestMessagesContain(result.History, canary), "removed reasoning must not enter candidate")
	assert.True(t, rwTestMessagesContain(result.History, retainedCanary), "retained reasoning survives in live messages")
	var retainedFound bool
	for _, message := range result.History {
		if message.ReasoningContent == retainedCanary {
			retainedFound = true
		}
	}
	assert.True(t, retainedFound, "retained assistant keeps its separate ReasoningContent field")
}

func rwTestChunkFixture(t *testing.T, state contextestimator.State, limits Limits) (RewriteInput, []llms.MessageContent, string, int64) {
	t.Helper()
	const prompt = "SUMMARIZE CHUNKS."
	toolCall := aiToolCalls("tool1", "read_file")
	toolCall.Parts = append(toolCall.Parts,
		llms.ThinkingContent{Thinking: "CHUNK-THINKING-CANARY-2f70", Signature: "sig"},
		llms.RedactedThinkingContent{Data: "CHUNK-REDACTED-CANARY-8a1c"},
	)
	toolCall.ReasoningContent = "CHUNK-REASONING-CANARY-5d2e"
	history := []llms.MessageContent{
		sys("S"),
		human("TASK-PROTECTED"),
		human(rwTestTagged("r1-", "R1", 400)),
		assistantTextWithReasoning(rwTestTagged("r2-", "R2", 400), "CHUNK-REASONING-CANARY-5d2e"),
		toolCall,
		toolResp("tool1-0", "read_file", rwTestTagged("tool-out-", "TOOL", 350)),
		human(rwTestTagged("r4-", "R4", 400)),
		assistantText(rwTestTagged("r5-", "R5", 400)),
		human(rwTestTagged("r6-", "R6", 400)),
		assistantTextWithReasoning(rwTestTagged("retained-", "TAIL", 100), "RETAINED-CHUNK-CANARY-934a"),
		human("recent"),
	}
	layout := NewMinimalLayout(2)
	shape := RequestShape{ReplayReasoning: true}
	input, plan, _ := rwTestInput(t, limits, state, shape, PlanInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.Len(t, plan.Regions, 1)
	regionPlan := plan.Regions[0]
	removed, _, err := removedMessagesForPlan(input.History, regionPlan)
	require.NoError(t, err)
	require.Greater(t, len(removed), 1)
	budget := regionPlan.SummaryBudgetTokens
	fullBytes, err := cleanupRequestBytes(buildTranscriptRequest(prompt, budget, renderTranscript(stripReasoning(removed))))
	require.NoError(t, err)
	groups, err := groupMessageUnits(removed)
	require.NoError(t, err)
	require.Greater(t, len(groups), 1)
	maxGroupBytes := int64(0)
	start := 0
	for _, group := range groups {
		size, err := cleanupRequestBytes(buildTranscriptRequest(prompt, budget, renderTranscript(stripReasoning(removed[start:group.end]))))
		require.NoError(t, err)
		if size > maxGroupBytes {
			maxGroupBytes = size
		}
		start = group.end
	}
	require.Greater(t, fullBytes, maxGroupBytes)
	window := maxGroupBytes + 1
	return input, removed, prompt, window
}

func TestSummaryRewriter_ChunkAndMergeExcludeReasoningCanary(t *testing.T) {
	const canary = "CHUNK-REASONING-CANARY-5d2e"
	const thinkingCanary = "CHUNK-THINKING-CANARY-2f70"
	const redactedCanary = "CHUNK-REDACTED-CANARY-8a1c"
	const retainedCanary = "RETAINED-CHUNK-CANARY-934a"
	limits := sessionTestLimits(t)
	state := coldState()
	input, removed, prompt, window := rwTestChunkFixture(t, state, limits)
	require.True(t, rwTestMessagesContain(removed, canary))
	require.True(t, rwTestMessagesContain(removed, thinkingCanary))
	require.True(t, rwTestMessagesContain(removed, redactedCanary))
	capacity := int(window) + 100

	dir := shortTempDir(t)
	chunkCount := 0
	op := &rwTestOperation{
		targets: []SummaryTarget{{Name: "chunk-sum", Source: "configured_summarization", Capacity: capacity, MaxTokens: 100}},
		handler: func(_ *rwTestOperation, _ context.Context, _ SummaryTarget, messages []llms.MessageContent) (SummaryResult, error) {
			human := rwTestHumanText(messages)
			if strings.Contains(human, "PARTIAL SUMMARIES") {
				return SummaryResult{Text: "MERGED SUMMARY"}, nil
			}
			chunkCount++
			return SummaryResult{Text: fmt.Sprintf("PARTIAL-%d", chunkCount)}, nil
		},
	}
	runner := &rwTestRunner{op: func() SummaryOperation { return op }}
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: runner,
		CleanupPrompt: prompt,
		ArchiveDir:    dir,
		Identity:      "chunk",
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.NotNil(t, result.History)
	require.GreaterOrEqual(t, len(op.requests), 3, "region must split into at least two chunks plus a merge")
	require.Equal(t, chunkCount+1, len(op.requests))
	for i, request := range op.requests {
		rwTestAssertOnlyTextRequests(t, request.messages)
		rendered := renderTranscript(request.messages)
		assert.NotContains(t, rendered, canary)
		assert.NotContains(t, rendered, thinkingCanary)
		assert.NotContains(t, rendered, redactedCanary)
		assert.NotContains(t, rendered, retainedCanary)
		assert.Equal(t, prompt, rwTestSystemText(request.messages))
		size, err := cleanupRequestBytes(request.messages)
		require.NoError(t, err)
		assert.LessOrEqual(t, size, window, "request %d must fit selected window", i)
		if i == len(op.requests)-1 {
			assert.Contains(t, rwTestHumanText(request.messages), "PARTIAL SUMMARIES")
			mergeText := rwTestHumanText(request.messages)
			previous := -1
			for n := 1; n <= chunkCount; n++ {
				index := strings.Index(mergeText, fmt.Sprintf("PARTIAL-%d", n))
				assert.Greater(t, index, previous, "partial summaries must appear in chronological order")
				previous = index
			}
		} else {
			assert.NotContains(t, rwTestHumanText(request.messages), "PARTIAL SUMMARIES")
		}
	}
	assert.NotContains(t, renderTranscript(result.History), canary)
	assert.NotContains(t, renderTranscript(result.History), thinkingCanary)
	assert.NotContains(t, renderTranscript(result.History), redactedCanary)
	assert.True(t, rwTestMessagesContain(result.History, retainedCanary))
	archivePath := rwTestFirstArchivePath(t, dir)
	var replacementFound bool
	for _, message := range result.History {
		text := rwTestMessageText(message)
		if strings.Contains(text, "MERGED SUMMARY") {
			replacementFound = true
			assert.Contains(t, text, archivePath)
			assert.NotContains(t, text, "No summary is available.")
		}
	}
	assert.True(t, replacementFound)
	archiveContent := mustReadFile(t, archivePath)
	assert.Contains(t, archiveContent, canary, "full chunk archive preserves removed reasoning")
	assert.Contains(t, archiveContent, thinkingCanary, "full chunk archive preserves removed thinking part")
	assert.Contains(t, archiveContent, redactedCanary, "full chunk archive preserves removed redacted thinking part")
	assert.Equal(t, 1, runner.begins)
	assert.Equal(t, len(op.requests), result.SummaryCalls)
}

func TestSummaryRewriter_ChunkFailureReplansWholeRegionOnFallback(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	input, _, prompt, window := rwTestChunkFixture(t, state, limits)
	smallCapacity := int(window) + 50
	firstTarget := SummaryTarget{Name: "small-sum", Source: "configured_summarization", Capacity: smallCapacity, MaxTokens: 50}
	secondTarget := SummaryTarget{Name: "large-sum", Source: "session", Capacity: 5000, MaxTokens: 500}
	op := &rwTestOperation{
		targets: []SummaryTarget{firstTarget, secondTarget},
		handler: func(op *rwTestOperation, _ context.Context, target SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
			if target.Name == "small-sum" {
				if len(op.requests) == 1 {
					return SummaryResult{Text: "PARTIAL-FIRST"}, nil
				}
				return SummaryResult{}, op.failCurrent(SummaryFailureGeneration, SummaryUsage{})
			}
			return SummaryResult{Text: "FINAL-FROM-LARGE"}, nil
		},
	}
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
		CleanupPrompt: prompt,
		ArchiveWriter: &rwTestArchiveWriter{},
		Identity:      "replan",
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.NotNil(t, result.History)
	require.Len(t, op.requests, 3, "two chunk calls on the first target plus one full request on the fallback")
	assert.Equal(t, "small-sum", op.requests[0].target.Name)
	assert.Equal(t, "small-sum", op.requests[1].target.Name)
	assert.Equal(t, "large-sum", op.requests[2].target.Name)
	assert.NotContains(t, rwTestHumanText(op.requests[1].messages), "PARTIAL SUMMARIES")
	fallbackText := rwTestHumanText(op.requests[2].messages)
	for _, marker := range []string{"r1-R1", "r2-R2", "tool-out-TOOL", "r4-R4"} {
		assert.Contains(t, fallbackText, marker, "fallback replans the whole original region")
	}
	assert.Equal(t, 3, result.SummaryCalls)
	assert.Contains(t, renderTranscript(result.History), "FINAL-FROM-LARGE")
	assert.NotContains(t, renderTranscript(result.History), "PARTIAL-FIRST")
}

func TestSummaryRewriter_MergeInputOverflowFallsBackAndIndivisibleGroupUsesFallback(t *testing.T) {
	t.Run("merge input does not fit fails backend and replans", func(t *testing.T) {
		limits := sessionTestLimits(t)
		state := coldState()
		input, removed, prompt, window := rwTestChunkFixture(t, state, limits)
		require.True(t, rwTestMessagesContain(removed, "r1-R1"))
		firstTarget := SummaryTarget{Name: "small-sum", Source: "configured_summarization", Capacity: int(window) + 50, MaxTokens: 50}
		secondTarget := SummaryTarget{Name: "large-sum", Source: "session", Capacity: 5000, MaxTokens: 500}
		largeChunk := rwTestTagged("BIGPARTIAL-", "Z", int(window))
		op := &rwTestOperation{
			targets: []SummaryTarget{firstTarget, secondTarget},
			handler: func(_ *rwTestOperation, _ context.Context, target SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
				if target.Name == "small-sum" {
					return SummaryResult{Text: largeChunk}, nil
				}
				return SummaryResult{Text: "SECOND TARGET SUMMARY"}, nil
			},
		}
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
			CleanupPrompt: prompt,
			ArchiveWriter: &rwTestArchiveWriter{},
			Identity:      "mergefit",
		})
		require.NoError(t, err)
		result, err := rewriter.Rewrite(t.Context(), input)
		require.NoError(t, err)
		require.NotNil(t, result.History)
		smallCalls := 0
		for _, request := range op.requests {
			if request.target.Name == "small-sum" {
				smallCalls++
				assert.NotContains(t, rwTestHumanText(request.messages), "PARTIAL SUMMARIES", "merge must not be sent when its input does not fit")
			}
		}
		assert.GreaterOrEqual(t, smallCalls, 2)
		require.NotEmpty(t, op.rejects)
		assert.Equal(t, SummaryFailureWindow, op.rejects[0].kind)
		assert.Contains(t, renderTranscript(result.History), "SECOND TARGET SUMMARY")
		assert.NotContains(t, renderTranscript(result.History), "BIGPARTIAL-")
	})

	t.Run("indivisible group tries distinct fallback without sending", func(t *testing.T) {
		limits := sessionTestLimits(t)
		state := coldState()
		history := []llms.MessageContent{
			sys("S"),
			human("TASK-PROTECTED"),
			aiToolCalls("big", "read_file"),
			toolResp("big-0", "read_file", fixedWidth("TOOLBIG", 2000)),
			human(rwTestTagged("r3-", "R3", 300)),
			assistantText(rwTestTagged("retained-", "TAIL", 100)),
			human("recent"),
		}
		layout := NewMinimalLayout(2)
		input, plan, _ := rwTestInput(t, limits, state, RequestShape{}, PlanInput{
			History: history, Layout: layout, UnseenStart: len(history),
		})
		require.Len(t, plan.Regions, 1)
		firstTarget := SummaryTarget{Name: "tiny-sum", Source: "configured_summarization", Capacity: 900, MaxTokens: 100}
		secondTarget := SummaryTarget{Name: "large-sum", Source: "session", Capacity: 5000, MaxTokens: 500}
		op := &rwTestOperation{
			targets: []SummaryTarget{firstTarget, secondTarget},
			handler: func(_ *rwTestOperation, _ context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
				return SummaryResult{Text: "LARGE SUMMARY"}, nil
			},
		}
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
			CleanupPrompt: "SHORT",
			ArchiveWriter: &rwTestArchiveWriter{},
			Identity:      "indivisible",
		})
		require.NoError(t, err)
		result, err := rewriter.Rewrite(t.Context(), input)
		require.NoError(t, err)
		require.NotNil(t, result.History)
		require.Len(t, op.requests, 1)
		assert.Equal(t, "large-sum", op.requests[0].target.Name)
		require.Len(t, op.rejects, 1)
		assert.Equal(t, SummaryFailureWindow, op.rejects[0].kind)
		assert.Contains(t, renderTranscript(result.History), "LARGE SUMMARY")
	})
}

func TestSummaryRewriter_SummaryFailurePolicies(t *testing.T) {
	t.Run("fits keeps original through session suppression", func(t *testing.T) {
		limits := sessionTestLimits(t)
		state := coldState()
		history := []llms.MessageContent{
			sys("SYSTEM"),
			human("TASK"),
			human(rwTestTagged("removed-", "REMOVED", 2500)),
			assistantText(rwTestTagged("retained-", "TAIL", 80)),
			human("recent"),
		}
		layout := NewMinimalLayout(2)
		input, plan, planner := rwTestInput(t, limits, state, RequestShape{}, PlanInput{
			History: history, Layout: layout, UnseenStart: len(history),
		})
		require.True(t, planner.limits.Fits(plan.Before.Forecast.SafeTokens))
		dir := shortTempDir(t)
		op := &rwTestOperation{
			targets: []SummaryTarget{{Name: "only", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}},
			handler: func(op *rwTestOperation, _ context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
				return SummaryResult{}, op.failCurrent(SummaryFailureEmptyOutput, SummaryUsage{})
			},
		}
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
			CleanupPrompt: "PROMPT",
			ArchiveDir:    dir,
			Identity:      "exhausted-fit",
		})
		require.NoError(t, err)
		result, err := rewriter.Rewrite(t.Context(), input)
		require.Error(t, err)
		assert.Nil(t, result.History)
		assert.NotErrorIs(t, err, lightweight.ErrContextCancelled)
		assert.NotErrorIs(t, err, context.DeadlineExceeded)
		assert.Contains(t, err.Error(), "working")
		assert.FileExists(t, filepath.Join(dir, "exhausted-fit", "exhausted-fit_001.md"))

		sessionRewriter := rewriteFunc(func(ctx context.Context, rewriteInput RewriteInput) (RewriteResult, error) {
			return rewriter.Rewrite(ctx, rewriteInput)
		})
		session := newSessionForTest(t, limits, state, layout, sessionRewriter)
		working := cloneHistoryForRewrite(history)
		require.NoError(t, session.BeforeRequest(t.Context(), &working))
		assert.Equal(t, history, working, "original history is retained")
		assert.True(t, session.suppressed)
		assert.Zero(t, session.ineffective, "summary failure is outside the ineffective attempt count")
		require.NoError(t, session.BeforeRequest(t.Context(), &working))
		assert.Equal(t, history, working)
	})

	t.Run("over input limit uses archive reminder and reports distinct degradation", func(t *testing.T) {
		limits := mustLimits(t, LimitInput{
			Backend: "primary", ContextTokens: 1000, TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 100,
		})
		state := fixedDensityState(0.45)
		history := []llms.MessageContent{
			sys("S"),
			human("TASK"),
			human(rwTestTagged("removed-", "REMOVED", 1800)),
			assistantText("retained-TAIL"),
			human("recent"),
		}
		layout := NewMinimalLayout(2)
		input, plan, _ := rwTestInput(t, limits, state, RequestShape{}, PlanInput{
			History: history, Layout: layout, UnseenStart: len(history),
		})
		require.False(t, plan.Before.Forecast.SafeTokens <= int64(limits.InputLimitTokens))
		logger, logs := observedLogger()
		const logCanary = "LOG-REASONING-CANARY-6e2b"
		op := &rwTestOperation{
			targets: []SummaryTarget{{Name: "only", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}},
			handler: func(op *rwTestOperation, _ context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
				return SummaryResult{}, op.failCurrentWithError(
					SummaryFailureGeneration, SummaryUsage{},
					fmt.Errorf("provider failure containing %s", logCanary),
				)
			},
		}
		archives := &rwTestArchiveWriter{pathFor: func(region RegionKind, _ int) string {
			return fmt.Sprintf("/archives/%s.md", region)
		}}
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
			CleanupPrompt: "PROMPT",
			ArchiveWriter: archives,
			Identity:      "reminder",
			Logger:        logger,
		})
		require.NoError(t, err)
		result, err := rewriter.Rewrite(t.Context(), input)
		require.NoError(t, err)
		require.NotNil(t, result.History)
		var replacement string
		for _, message := range result.History {
			if message.Role == llms.ChatMessageTypeHuman && strings.Contains(rwTestMessageText(message), "Earlier session history was compacted.") {
				replacement = rwTestMessageText(message)
			}
		}
		assert.Equal(t, ArchiveReminder("/archives/working.md"), replacement)
		require.NotEmpty(t, logs.All())
		foundDegrade := false
		for _, entry := range logs.All() {
			assert.NotContains(t, entry.Message, logCanary, "log messages must not leak provider error content")
			for field, value := range entry.ContextMap() {
				assert.NotContains(t, fmt.Sprint(value), logCanary, "log field %q must not leak provider error content", field)
			}
			if strings.Contains(entry.Message, "using archive reminder without generated summary") {
				foundDegrade = true
				fields := entry.ContextMap()
				assert.Equal(t, "working", fields["region"])
				assert.Equal(t, "/archives/working.md", fields["archive_path"])
			}
		}
		assert.True(t, foundDegrade)
	})

	t.Run("failed second region with successful first region", func(t *testing.T) {
		limits := mustLimits(t, LimitInput{
			Backend: "primary", ContextTokens: 1600, TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 100,
		})
		state := fixedDensityState(0.45)
		inherited := []llms.MessageContent{
			human(rwTestTagged("inh1-", "I1", 260)),
			human(rwTestTagged("inh2-", "I2", 260)),
			human(rwTestTagged("inh3-", "I3", 260)),
			human(rwTestTagged("inh4-", "I4", 260)),
		}
		working := []llms.MessageContent{
			human(rwTestTagged("wrk1-", "W1", 500)),
			human(rwTestTagged("wrk2-", "W2", 500)),
			assistantText(rwTestTagged("wrk-tail-", "WT", 80)),
			human("recent"),
		}
		history := make([]llms.MessageContent, 0, 2+len(inherited)+1+len(working))
		history = append(history, sys("STATIC"), human("PIN"))
		history = append(history, inherited...)
		history = append(history, sys("AGENT-TASK"))
		history = append(history, working...)
		layout := NewForkLayout(ForkCounts{
			ProtectedStatic:       1,
			ProtectedPinnedMemory: 1,
			EligibleInherited:     len(inherited),
			ProtectedTask:         1,
		})
		input, plan, _ := rwTestInput(t, limits, state, RequestShape{}, PlanInput{
			History: history, Layout: layout, UnseenStart: len(history),
		})
		require.Len(t, plan.Regions, 2)
		require.False(t, plan.Before.Forecast.SafeTokens <= int64(limits.InputLimitTokens))
		var firstSucceeded, workingFailed bool
		op := &rwTestOperation{
			targets: []SummaryTarget{{Name: "region-sum", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}},
			handler: func(op *rwTestOperation, _ context.Context, _ SummaryTarget, messages []llms.MessageContent) (SummaryResult, error) {
				human := rwTestHumanText(messages)
				if strings.Contains(human, "inh1-I1") && !strings.Contains(human, "wrk1-W1") {
					firstSucceeded = true
					return SummaryResult{Text: "INHERITED SUMMARY"}, nil
				}
				if strings.Contains(human, "wrk1-W1") {
					workingFailed = true
				}
				return SummaryResult{}, op.failCurrent(SummaryFailureGeneration, SummaryUsage{})
			},
		}
		archives := &rwTestArchiveWriter{pathFor: func(region RegionKind, _ int) string {
			return fmt.Sprintf("/archives/%s.md", region)
		}}
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
			CleanupPrompt: "PROMPT",
			ArchiveWriter: archives,
			Identity:      "partial",
		})
		require.NoError(t, err)
		result, err := rewriter.Rewrite(t.Context(), input)
		require.NoError(t, err)
		require.NotNil(t, result.History)
		assert.True(t, firstSucceeded)
		assert.True(t, workingFailed)
		rendered := renderTranscript(result.History)
		assert.Contains(t, rendered, "INHERITED SUMMARY")
		assert.Contains(t, rendered, ArchiveReminder("/archives/working.md"))
		assert.True(t, result.InheritedSummary)
		assert.True(t, result.WorkingSummary)
	})
}

func TestSummaryRewriter_OldArchiveReferenceSurvivesInNewArchive(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1600, TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	state := fixedDensityState(0.45)
	oldPath := "/old/archives/session_001.md"
	oldSummary := fmt.Sprintf("PREVIOUS SUMMARY\n%s", ArchiveReminder(oldPath))
	history := []llms.MessageContent{
		sys("STATIC"),
		human(oldSummary),
		human("EXAMPLE"),
		human(rwTestTagged("old-inherited-", "OLD", 800)),
		human(rwTestTagged("newer-inherited-", "NEW", 800)),
		sys("AGENT-TASK"),
		assistantText(rwTestTagged("tail-", "TAIL", 100)),
		human("recent"),
	}
	layout := NewForkLayout(ForkCounts{
		ProtectedStatic:      1,
		EligiblePriorSummary: 1,
		ProtectedExamples:    1,
		EligibleInherited:    2,
		ProtectedTask:        1,
	})
	input, plan, _ := rwTestInput(t, limits, state, RequestShape{}, PlanInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.NotEmpty(t, plan.Regions)
	dir := shortTempDir(t)
	op := &rwTestOperation{
		targets: []SummaryTarget{{Name: "sum", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}},
		handler: func(_ *rwTestOperation, _ context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
			return SummaryResult{Text: "NEW SUMMARY"}, nil
		},
	}
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
		CleanupPrompt: "PROMPT",
		ArchiveDir:    dir,
		Identity:      "oldref",
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.NotNil(t, result.History)
	archiveContent := mustReadFile(t, rwTestFirstArchivePath(t, dir))
	assert.Contains(t, archiveContent, oldPath, "new archive must include previous reminder and old archive path")
	assert.NotContains(t, renderTranscript(result.History), "/old/archives/session_001.md", "live history keeps only the current direct path")
	foundCurrentPath := false
	currentArchive := rwTestFirstArchivePath(t, dir)
	for _, message := range result.History {
		if strings.Contains(rwTestMessageText(message), currentArchive) {
			foundCurrentPath = true
		}
	}
	assert.True(t, foundCurrentPath)
}

func TestSummaryRewriter_ArchiveFailureAndCutExpansion(t *testing.T) {
	t.Run("archive failure preserves original when fitting and fails storage when over limit", func(t *testing.T) {
		limits := sessionTestLimits(t)
		state := coldState()
		history := []llms.MessageContent{
			sys("S"),
			human("TASK"),
			human(rwTestTagged("removed-", "REMOVED", 2600)),
			assistantText("retained"),
			human("recent"),
		}
		layout := NewMinimalLayout(2)
		input, _, _ := rwTestInput(t, limits, state, RequestShape{}, PlanInput{
			History: history, Layout: layout, UnseenStart: len(history),
		})
		runner := &rwTestRunner{op: func() SummaryOperation {
			return &rwTestOperation{
				targets: []SummaryTarget{{Name: "sum", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}},
				handler: func(_ *rwTestOperation, _ context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
					return SummaryResult{Text: "SUMMARY"}, nil
				},
			}
		}}
		writer := &rwTestArchiveWriter{failFor: func(RegionKind, int) error { return errors.New("disk full") }}
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: runner,
			CleanupPrompt: "PROMPT",
			ArchiveWriter: writer,
		})
		require.NoError(t, err)
		result, err := rewriter.Rewrite(t.Context(), input)
		require.Error(t, err)
		assert.Nil(t, result.History)
		assert.NotErrorIs(t, err, lightweight.ErrCompactionStorageFailed)
		assert.Len(t, writer.calls, 1)

		overLimits := mustLimits(t, LimitInput{
			Backend: "primary", ContextTokens: 1000, TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 100,
		})
		overInput, overPlan, _ := rwTestInput(t, overLimits, fixedDensityState(0.45), RequestShape{}, PlanInput{
			History: history, Layout: layout, UnseenStart: len(history),
		})
		require.False(t, overPlan.Before.Forecast.SafeTokens <= int64(overLimits.InputLimitTokens))
		overResult, err := rewriter.Rewrite(t.Context(), overInput)
		require.Error(t, err)
		assert.Nil(t, overResult.History)
		assert.ErrorIs(t, err, lightweight.ErrCompactionStorageFailed)
	})

	t.Run("summary overshoot with remaining eligible groups expands once", func(t *testing.T) {
		limits := mustLimits(t, LimitInput{
			Backend: "primary", ContextTokens: 1000, TargetRatio: 0.70, TriggerRatio: 0.75, GenerationReserve: 100,
		})
		state := fixedDensityState(0.45)
		inherited := []llms.MessageContent{
			human(rwTestTagged("inh1-", "I1", 90)),
		}
		working := []llms.MessageContent{
			human(rwTestTagged("wrk1-", "W1", 90)),
			human(rwTestTagged("wrk2-", "W2", 90)),
			human(rwTestTagged("wrk3-", "W3", 90)),
			human(rwTestTagged("wrk4-", "W4", 90)),
			human(rwTestTagged("wrk5-", "W5", 90)),
			human(rwTestTagged("wrk6-", "W6", 90)),
			human(rwTestTagged("wrk7-", "W7", 90)),
			human(rwTestTagged("wrk8-", "W8", 90)),
			human(rwTestTagged("wrk9-", "W9", 90)),
			human(rwTestTagged("wrk10-", "W10", 90)),
			assistantText(rwTestTagged("retained-", "TAIL", 80)),
			human("recent"),
		}
		history := make([]llms.MessageContent, 0, 2+len(inherited)+1+len(working))
		history = append(history, sys("STATIC"), human("PIN"))
		history = append(history, inherited...)
		history = append(history, sys("TASK"))
		history = append(history, working...)
		unseenStart := len(history) - 2
		layout := NewForkLayout(ForkCounts{
			ProtectedStatic:       1,
			ProtectedPinnedMemory: 1,
			EligibleInherited:     len(inherited),
			ProtectedTask:         1,
		})
		input, plan, planner := rwTestInput(t, limits, state, RequestShape{}, PlanInput{
			History: history, Layout: layout, UnseenStart: unseenStart,
		})
		require.Len(t, plan.Regions, 2)
		baseChoices := map[RegionKind]regionChoice{}
		paths := map[RegionKind]string{
			RegionInherited: "/archives/inherited_001.md",
			RegionWorking:   "/archives/working_001.md",
		}
		for _, regionPlan := range plan.Regions {
			reminder := ArchiveReminder(paths[regionPlan.Region])
			cut := 0
			for _, span := range regionPlan.RemovedRanges {
				cut += span.End - span.Start
			}
			baseChoices[regionPlan.Region] = regionChoice{changed: true, cut: cut, replacement: reminder, archivePath: paths[regionPlan.Region], reminder: reminder}
		}
		baseCandidate, err := assembleCandidate(input, planner, baseChoices)
		require.NoError(t, err)
		require.Greater(t, baseCandidate.projection.Forecast.SafeTokens, int64(limits.InputLimitTokens), "reminder-only candidate must remain over input limit to force expansion")

		op := &rwTestOperation{
			targets: []SummaryTarget{{Name: "sum", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}},
			handler: func(_ *rwTestOperation, _ context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
				return SummaryResult{Text: fixedWidth("HUGE SUMMARY", 500)}, nil
			},
		}
		writer := &rwTestArchiveWriter{pathFor: func(region RegionKind, call int) string {
			return fmt.Sprintf("/archives/expanded-%s-%03d.md", region, call)
		}}
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
			CleanupPrompt: "PROMPT",
			ArchiveWriter: writer,
			Identity:      "expand",
		})
		require.NoError(t, err)
		result, err := rewriter.Rewrite(t.Context(), input)
		require.NoError(t, err)
		require.NotNil(t, result.History)
		assert.Equal(t, 3, len(writer.calls), "two initial region archives plus one expand-once archive")
		lastArchive := ""
		for _, message := range result.History {
			text := rwTestMessageText(message)
			if strings.Contains(text, "Earlier session history was compacted.") && strings.Contains(text, "/archives/expanded-") {
				lastArchive = text
			}
		}
		assert.NotEmpty(t, lastArchive, "expanded region must point at fresh archive reminder")
		assert.NotContains(t, renderTranscript(result.History), "HUGE SUMMARY", "expanded candidate replaces summary with reminder-only")
	})
}

func rwTestMessagesContain(messages []llms.MessageContent, needle string) bool {
	return strings.Contains(renderTranscript(messages), needle)
}

func rwTestMessageText(message llms.MessageContent) string {
	var sb strings.Builder
	for _, part := range message.Parts {
		if text, ok := part.(llms.TextContent); ok {
			sb.WriteString(text.Text)
		}
	}
	return sb.String()
}

func rwTestArchiveFiles(t *testing.T, dir string) []string {
	t.Helper()
	var files []string
	err := filepath.WalkDir(dir, func(path string, entry os.DirEntry, err error) error {
		if err != nil {
			return err
		}
		if entry.IsDir() {
			return nil
		}
		files = append(files, path)
		return nil
	})
	require.NoError(t, err)
	return files
}

func rwTestFirstArchivePath(t *testing.T, dir string) string {
	t.Helper()
	files := rwTestArchiveFiles(t, dir)
	var archives []string
	for _, file := range files {
		if strings.HasSuffix(file, ".md") {
			archives = append(archives, file)
		}
	}
	require.NotEmpty(t, archives)
	return archives[0]
}

func TestSummaryRewriter_CleanupDeadlineAndCancellation(t *testing.T) {
	t.Run("cleanup timeout with live cancel-only parent uses summary failure policy", func(t *testing.T) {
		limits := mustLimits(t, LimitInput{
			Backend: "primary", ContextTokens: 1000, TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 100,
		})
		state := fixedDensityState(0.45)
		history := []llms.MessageContent{
			sys("S"),
			human("TASK"),
			human(rwTestTagged("removed-", "REMOVED", 1800)),
			assistantText("retained-TAIL"),
			human("recent"),
		}
		layout := NewMinimalLayout(2)
		input, plan, _ := rwTestInput(t, limits, state, RequestShape{}, PlanInput{
			History: history, Layout: layout, UnseenStart: len(history),
		})
		require.False(t, plan.Before.Forecast.SafeTokens <= int64(limits.InputLimitTokens))
		parent, cancel := context.WithCancel(context.Background())
		defer cancel()
		op := &rwTestOperation{
			targets: []SummaryTarget{{Name: "sum", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}},
			handler: func(_ *rwTestOperation, ctx context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
				<-ctx.Done()
				return SummaryResult{}, ctx.Err()
			},
		}
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
			CleanupPrompt: "PROMPT",
			ArchiveWriter: &rwTestArchiveWriter{pathFor: func(RegionKind, int) string {
				return "/archives/working.md"
			}},
			TaskTimeout: 35 * time.Millisecond,
		})
		require.NoError(t, err)
		start := time.Now()
		result, err := rewriter.Rewrite(parent, input)
		elapsed := time.Since(start)
		require.NoError(t, err)
		require.NotNil(t, result.History)
		assert.NoError(t, parent.Err(), "parent remains live")
		assert.Less(t, elapsed, 2*time.Second)
		assert.GreaterOrEqual(t, elapsed, 15*time.Millisecond)
		require.Len(t, op.requests, 1)
		assert.True(t, op.requests[0].hasDeadline)
		assert.Contains(t, renderTranscript(result.History), ArchiveReminder("/archives/working.md"))
		assert.NotContains(t, renderTranscript(result.History), "generated summary")
	})

	t.Run("cleanup timeout while original fits retains original without cancellation", func(t *testing.T) {
		limits := sessionTestLimits(t)
		state := coldState()
		history := []llms.MessageContent{
			sys("S"),
			human("TASK"),
			human(rwTestTagged("removed-", "REMOVED", 2600)),
			assistantText("retained"),
			human("recent"),
		}
		layout := NewMinimalLayout(2)
		input, plan, planner := rwTestInput(t, limits, state, RequestShape{}, PlanInput{
			History: history, Layout: layout, UnseenStart: len(history),
		})
		require.True(t, planner.limits.Fits(plan.Before.Forecast.SafeTokens))
		parent, cancel := context.WithCancel(context.Background())
		defer cancel()
		op := &rwTestOperation{
			targets: []SummaryTarget{{Name: "sum", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}},
			handler: func(_ *rwTestOperation, ctx context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
				<-ctx.Done()
				return SummaryResult{}, ctx.Err()
			},
		}
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
			CleanupPrompt: "PROMPT",
			ArchiveWriter: &rwTestArchiveWriter{},
			TaskTimeout:   30 * time.Millisecond,
		})
		require.NoError(t, err)
		start := time.Now()
		result, err := rewriter.Rewrite(parent, input)
		require.Error(t, err)
		assert.Nil(t, result.History)
		assert.NoError(t, parent.Err())
		assert.NotErrorIs(t, err, lightweight.ErrContextCancelled)
		assert.NotErrorIs(t, err, context.DeadlineExceeded)
		assert.Less(t, time.Since(start), 2*time.Second)
	})

	t.Run("shorter parent deadline propagates cancellation", func(t *testing.T) {
		limits := mustLimits(t, LimitInput{
			Backend: "primary", ContextTokens: 1000, TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 100,
		})
		state := fixedDensityState(0.45)
		history := []llms.MessageContent{
			sys("S"),
			human("TASK"),
			human(rwTestTagged("removed-", "REMOVED", 1800)),
			assistantText("retained-TAIL"),
			human("recent"),
		}
		layout := NewMinimalLayout(2)
		input, _, _ := rwTestInput(t, limits, state, RequestShape{}, PlanInput{
			History: history, Layout: layout, UnseenStart: len(history),
		})
		parent, cancel := context.WithTimeout(context.Background(), 45*time.Millisecond)
		defer cancel()
		parentDeadline, ok := parent.Deadline()
		require.True(t, ok)
		op := &rwTestOperation{
			targets: []SummaryTarget{{Name: "sum", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}},
			handler: func(_ *rwTestOperation, ctx context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
				<-ctx.Done()
				return SummaryResult{}, ctx.Err()
			},
		}
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
			CleanupPrompt: "PROMPT",
			ArchiveWriter: &rwTestArchiveWriter{},
			TaskTimeout:   5 * time.Second,
		})
		require.NoError(t, err)
		start := time.Now()
		result, err := rewriter.Rewrite(parent, input)
		elapsed := time.Since(start)
		require.Error(t, err)
		assert.Nil(t, result.History)
		assert.ErrorIs(t, err, context.DeadlineExceeded)
		assert.ErrorIs(t, err, lightweight.ErrContextCancelled)
		assert.ErrorIs(t, parent.Err(), context.DeadlineExceeded)
		assert.Less(t, elapsed, 2*time.Second)
		require.Len(t, op.requests, 1)
		assert.True(t, op.requests[0].hasDeadline)
		assert.True(t, op.requests[0].deadline.Equal(parentDeadline), "cleanup context must carry the earlier parent deadline")
	})

	t.Run("parent cancellation during call propagates", func(t *testing.T) {
		limits := sessionTestLimits(t)
		state := coldState()
		history := []llms.MessageContent{
			sys("S"),
			human("TASK"),
			human(rwTestTagged("removed-", "REMOVED", 2600)),
			assistantText("retained"),
			human("recent"),
		}
		layout := NewMinimalLayout(2)
		input, _, _ := rwTestInput(t, limits, state, RequestShape{}, PlanInput{
			History: history, Layout: layout, UnseenStart: len(history),
		})
		parent, cancel := context.WithCancel(context.Background())
		started := make(chan struct{})
		op := &rwTestOperation{
			targets: []SummaryTarget{{Name: "sum", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}},
			handler: func(_ *rwTestOperation, ctx context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
				close(started)
				<-ctx.Done()
				return SummaryResult{}, ctx.Err()
			},
		}
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
			CleanupPrompt: "PROMPT",
			ArchiveWriter: &rwTestArchiveWriter{},
			TaskTimeout:   5 * time.Second,
		})
		require.NoError(t, err)
		go func() {
			<-started
			cancel()
		}()
		result, err := rewriter.Rewrite(parent, input)
		require.Error(t, err)
		assert.Nil(t, result.History)
		assert.ErrorIs(t, err, lightweight.ErrContextCancelled)
		assert.ErrorIs(t, err, context.Canceled)
		assert.ErrorIs(t, parent.Err(), context.Canceled)
	})

	t.Run("fallback chunks and merge share one deadline", func(t *testing.T) {
		limits := sessionTestLimits(t)
		state := coldState()
		input, _, prompt, window := rwTestChunkFixture(t, state, limits)
		firstTarget := SummaryTarget{Name: "first", Source: "configured_summarization", Capacity: int(window) + 100, MaxTokens: 100}
		secondTarget := SummaryTarget{Name: "second", Source: "session", Capacity: int(window) + 100, MaxTokens: 100}
		chunks := 0
		op := &rwTestOperation{
			targets: []SummaryTarget{firstTarget, secondTarget},
			handler: func(op *rwTestOperation, _ context.Context, target SummaryTarget, messages []llms.MessageContent) (SummaryResult, error) {
				if target.Name == "first" {
					return SummaryResult{}, op.failCurrent(SummaryFailureGeneration, SummaryUsage{})
				}
				if strings.Contains(rwTestHumanText(messages), "PARTIAL SUMMARIES") {
					return SummaryResult{Text: "MERGED"}, nil
				}
				chunks++
				return SummaryResult{Text: "P"}, nil
			},
		}
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
			CleanupPrompt: prompt,
			ArchiveWriter: &rwTestArchiveWriter{},
			TaskTimeout:   7 * time.Minute,
		})
		require.NoError(t, err)
		result, err := rewriter.Rewrite(context.Background(), input)
		require.NoError(t, err)
		require.NotNil(t, result.History)
		require.GreaterOrEqual(t, len(op.requests), 3, "fallback attempt plus chunk requests plus merge")
		firstDeadline := op.requests[0].deadline
		for i, request := range op.requests {
			assert.True(t, request.hasDeadline)
			assert.True(t, request.deadline.Equal(firstDeadline), "request %d must share the compaction cleanup deadline", i)
		}
	})
}

func rwTestTwoRegionInput(t *testing.T, limits Limits, state contextestimator.State) (RewriteInput, Plan, *Planner) {
	t.Helper()
	inherited := []llms.MessageContent{
		human(rwTestTagged("inh1-", "I1", 90)),
	}
	working := []llms.MessageContent{
		human(rwTestTagged("wrk1-", "W1", 90)),
		human(rwTestTagged("wrk2-", "W2", 90)),
		human(rwTestTagged("wrk3-", "W3", 90)),
		human(rwTestTagged("wrk4-", "W4", 90)),
		human(rwTestTagged("wrk5-", "W5", 90)),
		human(rwTestTagged("wrk6-", "W6", 90)),
		human(rwTestTagged("wrk7-", "W7", 90)),
		human(rwTestTagged("wrk8-", "W8", 90)),
		human(rwTestTagged("wrk9-", "W9", 90)),
		human(rwTestTagged("wrk10-", "W10", 90)),
		assistantText(rwTestTagged("retained-", "TAIL", 80)),
		human("recent"),
	}
	history := make([]llms.MessageContent, 0, 2+len(inherited)+1+len(working))
	history = append(history, sys("STATIC"), human("PIN"))
	history = append(history, inherited...)
	history = append(history, sys("TASK"))
	history = append(history, working...)
	unseenStart := len(history) - 2
	layout := NewForkLayout(ForkCounts{
		ProtectedStatic:       1,
		ProtectedPinnedMemory: 1,
		EligibleInherited:     len(inherited),
		ProtectedTask:         1,
	})
	return rwTestInput(t, limits, state, RequestShape{}, PlanInput{
		History: history, Layout: layout, UnseenStart: unseenStart,
	})
}

func TestSummaryRewriter_SharedDeadlineAcrossBothRegions(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1000, TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	state := fixedDensityState(0.45)
	input, plan, _ := rwTestTwoRegionInput(t, limits, state)
	require.Len(t, plan.Regions, 2)
	parent, cancel := context.WithCancel(context.Background())
	defer cancel()
	op := &rwTestOperation{
		targets: []SummaryTarget{{Name: "sum", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}},
		handler: func(_ *rwTestOperation, ctx context.Context, _ SummaryTarget, messages []llms.MessageContent) (SummaryResult, error) {
			if strings.Contains(rwTestHumanText(messages), "inh1-I1") {
				return SummaryResult{Text: "INHERITED SUMMARY"}, nil
			}
			<-ctx.Done()
			return SummaryResult{}, ctx.Err()
		},
	}
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
		CleanupPrompt: "PROMPT",
		ArchiveWriter: &rwTestArchiveWriter{pathFor: func(region RegionKind, _ int) string {
			return fmt.Sprintf("/a/%s.md", region)
		}},
		TaskTimeout: 40 * time.Millisecond,
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(parent, input)
	require.NoError(t, err)
	require.NotNil(t, result.History)
	assert.NoError(t, parent.Err())
	require.Len(t, op.requests, 2)
	assert.True(t, op.requests[0].deadline.Equal(op.requests[1].deadline), "both regions share one cleanup deadline")
	rendered := renderTranscript(result.History)
	assert.Contains(t, rendered, "INHERITED SUMMARY")
	assert.Contains(t, rendered, ArchiveReminder("/a/working.md"))
}

func TestSummaryRewriter_OvershootRemovesLargestSummaryFirst(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1000, TargetRatio: 0.50, TriggerRatio: 0.75, GenerationReserve: 100,
	})
	state := fixedDensityState(0.45)
	input, plan, planner := rwTestTwoRegionInput(t, limits, state)
	require.Len(t, plan.Regions, 2)
	paths := map[RegionKind]string{
		RegionInherited: "/a/inherited.md",
		RegionWorking:   "/a/working.md",
	}
	cuts := map[RegionKind]int{}
	for _, regionPlan := range plan.Regions {
		cut := 0
		for _, span := range regionPlan.RemovedRanges {
			cut += span.End - span.Start
		}
		cuts[regionPlan.Region] = cut
	}
	choicesFor := func(inheritedSummary, workingSummary string) map[RegionKind]regionChoice {
		choices := make(map[RegionKind]regionChoice, 2)
		for _, regionPlan := range plan.Regions {
			reminder := ArchiveReminder(paths[regionPlan.Region])
			summaryText := inheritedSummary
			if regionPlan.Region == RegionWorking {
				summaryText = workingSummary
			}
			replacement := reminder
			if summaryText != "" {
				replacement = combineSummaryAndReminder(summaryText, reminder)
			}
			choices[regionPlan.Region] = regionChoice{
				changed:     true,
				cut:         cuts[regionPlan.Region],
				replacement: replacement,
				archivePath: paths[regionPlan.Region],
				reminder:    reminder,
				summaryText: summaryText,
			}
		}
		return choices
	}
	baseCandidate, err := assembleCandidate(input, planner, choicesFor("", ""))
	require.NoError(t, err)
	limit := int64(limits.InputLimitTokens)
	require.Less(t, baseCandidate.projection.Forecast.SafeTokens, limit-20)

	workingSummary := "WORKING-SMALL"
	withSmall, err := assembleCandidate(input, planner, choicesFor("", workingSummary))
	require.NoError(t, err)
	require.LessOrEqual(t, withSmall.projection.Forecast.SafeTokens, limit, "smaller summary must still fit before overshoot")

	threshold := int64(-1)
	var inheritedSummary string
	for length := 1; length < 4000; length++ {
		candidateText := strings.Repeat("I", length)
		projected, err := assembleCandidate(input, planner, choicesFor(candidateText, workingSummary))
		require.NoError(t, err)
		if projected.projection.Forecast.SafeTokens > limit {
			threshold = projected.projection.Forecast.SafeTokens
			inheritedSummary = candidateText
			break
		}
	}
	require.NotEqual(t, int64(-1), threshold, "fixture must reach an over-limit assembled candidate")
	require.Equal(t, limit+1, threshold, "candidate should sit one token above the input limit")

	rejects := 0
	op := &rwTestOperation{
		targets: []SummaryTarget{{Name: "sum", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}},
		handler: func(_ *rwTestOperation, _ context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
			rejects++
			if rejects == 1 {
				return SummaryResult{Text: inheritedSummary}, nil
			}
			return SummaryResult{Text: workingSummary}, nil
		},
	}
	writer := &rwTestArchiveWriter{pathFor: func(region RegionKind, _ int) string {
		return paths[region]
	}}
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
		CleanupPrompt: "PROMPT",
		ArchiveWriter: writer,
		Identity:      "overshoot",
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.NotNil(t, result.History)
	assert.Equal(t, 2, len(writer.calls), "overshoot removal must not expand the cut")
	assert.Equal(t, 2, len(op.requests))
	assert.NotContains(t, renderTranscript(result.History), "IIIIIIIIII", "largest summary text must be removed")
	assert.Contains(t, renderTranscript(result.History), workingSummary)
	var inheritedReminderOnly, workingWithSummary bool
	for _, message := range result.History {
		text := rwTestMessageText(message)
		if text == ArchiveReminder(paths[RegionInherited]) {
			inheritedReminderOnly = true
		}
		if strings.Contains(text, workingSummary) && strings.Contains(text, paths[RegionWorking]) {
			workingWithSummary = true
		}
	}
	assert.True(t, inheritedReminderOnly, "largest summary becomes its existing reminder in place")
	assert.True(t, workingWithSummary, "smaller summary remains when removing the largest is sufficient")
	finalProjection, err := planner.Project(ProjectionInput{
		History:     result.History,
		Layout:      result.Layout,
		UnseenStart: result.UnseenStart,
	})
	require.NoError(t, err)
	assert.LessOrEqual(t, finalProjection.Forecast.SafeTokens, limit)
}

func TestSummaryRewriter_EmptyOutputWithNilErrorFallsBack(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	history := []llms.MessageContent{
		sys("S"),
		human("TASK"),
		human(rwTestTagged("removed-", "REMOVED", 2600)),
		assistantText("retained"),
		human("recent"),
	}
	layout := NewMinimalLayout(2)
	input, _, _ := rwTestInput(t, limits, state, RequestShape{}, PlanInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	logger, logs := observedLogger()
	op := &rwTestOperation{
		targets: []SummaryTarget{
			{Name: "empty", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500},
			{Name: "working", Source: "session", Capacity: 5000, MaxTokens: 500},
		},
		handler: func(_ *rwTestOperation, _ context.Context, target SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
			if target.Name == "empty" {
				return SummaryResult{Text: "   ", Usage: SummaryUsage{PromptTokens: 4, CompletionTokens: 0, TotalTokens: 4, PromptReported: true, TotalReported: true}}, nil
			}
			return SummaryResult{Text: "VALID FALLBACK"}, nil
		},
	}
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
		CleanupPrompt: "PROMPT",
		ArchiveWriter: &rwTestArchiveWriter{},
		Identity:      "empty",
		Logger:        logger,
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.NotNil(t, result.History)
	assert.Equal(t, 2, result.SummaryCalls)
	require.Len(t, op.requests, 2)
	require.Len(t, op.rejects, 1)
	assert.Equal(t, SummaryFailureEmptyOutput, op.rejects[0].kind)
	assert.Contains(t, renderTranscript(result.History), "VALID FALLBACK")
	foundEmptyLog := false
	for _, entry := range logs.All() {
		if strings.Contains(entry.Message, "returned empty output") {
			foundEmptyLog = true
			assert.Equal(t, "empty", entry.ContextMap()["backend"])
		}
	}
	assert.True(t, foundEmptyLog)
}

func TestSummaryRewriter_PartialRegionFailureWhenOriginalFitsKeepsOriginal(t *testing.T) {
	limits := mustLimits(t, LimitInput{
		Backend: "primary", ContextTokens: 1500, TargetRatio: 0.30, TriggerRatio: 0.50, GenerationReserve: 150,
	})
	state := fixedDensityState(0.45)
	input, plan, planner := rwTestTwoRegionInput(t, limits, state)
	require.Len(t, plan.Regions, 2)
	require.True(t, planner.limits.Fits(plan.Before.Forecast.SafeTokens))
	original := cloneHistoryForRewrite(input.History)
	var inheritedSucceeded, workingFailed bool
	op := &rwTestOperation{
		targets: []SummaryTarget{{Name: "sum", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}},
		handler: func(op *rwTestOperation, _ context.Context, _ SummaryTarget, messages []llms.MessageContent) (SummaryResult, error) {
			human := rwTestHumanText(messages)
			if strings.Contains(human, "inh1-I1") && !strings.Contains(human, "wrk1-W1") {
				inheritedSucceeded = true
				return SummaryResult{Text: "INHERITED SUMMARY"}, nil
			}
			if strings.Contains(human, "wrk1-W1") {
				workingFailed = true
			}
			return SummaryResult{}, op.failCurrent(SummaryFailureGeneration, SummaryUsage{})
		},
	}
	writer := &rwTestArchiveWriter{}
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
		CleanupPrompt: "PROMPT",
		ArchiveWriter: writer,
		Identity:      "partial-fit",
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.Error(t, err)
	assert.Nil(t, result.History)
	assert.True(t, inheritedSucceeded)
	assert.True(t, workingFailed)
	assert.Len(t, writer.calls, 2, "both regions are archived before summary execution")
	assert.Equal(t, original, input.History, "candidate failure leaves input history untouched")
	assert.NotErrorIs(t, err, lightweight.ErrContextCancelled)
	assert.NotErrorIs(t, err, lightweight.ErrCompactionStorageFailed)

	sessionRewriter := rewriteFunc(func(ctx context.Context, rewriteInput RewriteInput) (RewriteResult, error) {
		return rewriter.Rewrite(ctx, rewriteInput)
	})
	session := newSessionForTest(t, limits, state, input.Layout, sessionRewriter)
	working := cloneHistoryForRewrite(input.History)
	require.NoError(t, session.BeforeRequest(t.Context(), &working))
	assert.Equal(t, original, working, "fit original retained after partial-region failure")
	assert.True(t, session.suppressed)
	assert.Zero(t, session.ineffective)
}

func TestBudgetAdviceDistinguishesCleanupDeadline(t *testing.T) {
	deadlineAdvice := budgetAdvice("cleanup_deadline")
	assert.Contains(t, deadlineAdvice, "cleanup deadline")
	assert.NotContains(t, deadlineAdvice, "larger-context")
	assert.NotContains(t, deadlineAdvice, "reduce protected instructions")
	failureAdvice := budgetAdvice("summary_failure")
	assert.Contains(t, failureAdvice, "reduce protected instructions")
}

func TestSummaryRewriter_OverlongOutputJudgedOnce(t *testing.T) {
	newFixture := func(t *testing.T) (Limits, contextestimator.State, Layout, []llms.MessageContent) {
		t.Helper()
		limits := sessionTestLimits(t)
		state := coldState()
		history := []llms.MessageContent{
			sys("SYSTEM"),
			human("TASK"),
			human(rwTestTagged("removed-", "REMOVED", 2600)),
			assistantText("retained-assistant"),
			human("recent"),
		}
		return limits, state, NewMinimalLayout(2), history
	}

	t.Run("candidate above limit retains original without recursion", func(t *testing.T) {
		limits, state, layout, history := newFixture(t)
		op := &rwTestOperation{
			targets: []SummaryTarget{{Name: "sum", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}},
			handler: func(_ *rwTestOperation, _ context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
				return SummaryResult{Text: strings.Repeat("Z", 6000)}, nil
			},
		}
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
			CleanupPrompt: "PROMPT",
			ArchiveWriter: &rwTestArchiveWriter{},
			Identity:      "overlong",
		})
		require.NoError(t, err)
		rewriteCalls := 0
		session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(ctx context.Context, rewriteInput RewriteInput) (RewriteResult, error) {
			rewriteCalls++
			return rewriter.Rewrite(ctx, rewriteInput)
		}))
		working := cloneHistoryForRewrite(history)
		require.NoError(t, session.BeforeRequest(t.Context(), &working))
		assert.Equal(t, history, working)
		assert.Equal(t, 1, rewriteCalls)
		require.Len(t, op.requests, 1)
		assert.True(t, session.suppressed)
		assert.Equal(t, 1, session.ineffective)
		require.NoError(t, session.BeforeRequest(t.Context(), &working))
		assert.Equal(t, 1, rewriteCalls)
		assert.Equal(t, 1, len(op.requests))
	})

	t.Run("overlong but shrinking summary judged once and not regenerated", func(t *testing.T) {
		limits, state, layout, history := newFixture(t)
		longSummary := fmt.Sprintf("LONG-%s", fixedWidth("SUMMARY", 700))
		op := &rwTestOperation{
			targets: []SummaryTarget{{Name: "sum", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}},
			handler: func(_ *rwTestOperation, _ context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
				return SummaryResult{Text: longSummary}, nil
			},
		}
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
			CleanupPrompt: "PROMPT",
			ArchiveWriter: &rwTestArchiveWriter{},
			Identity:      "overlong-fit",
		})
		require.NoError(t, err)
		rewriteCalls := 0
		session := newSessionForTest(t, limits, state, layout, rewriteFunc(func(ctx context.Context, rewriteInput RewriteInput) (RewriteResult, error) {
			rewriteCalls++
			return rewriter.Rewrite(ctx, rewriteInput)
		}))
		working := cloneHistoryForRewrite(history)
		require.NoError(t, session.BeforeRequest(t.Context(), &working))
		assert.Equal(t, 1, rewriteCalls)
		require.Len(t, op.requests, 1, "overlong output must not cause regeneration or recursive compaction")
		assert.Contains(t, renderTranscript(working), longSummary)
		assert.NotEqual(t, history, working)
	})
}

func TestSummaryRewriter_SummaryFailureErrCanaryNeverLogged(t *testing.T) {
	limits := sessionTestLimits(t)
	state := coldState()
	history := []llms.MessageContent{
		sys("SYSTEM"),
		human("TASK"),
		human(rwTestTagged("removed-", "REMOVED", 2500)),
		assistantText(rwTestTagged("retained-", "TAIL", 80)),
		human("recent"),
	}
	layout := NewMinimalLayout(2)
	input, plan, planner := rwTestInput(t, limits, state, RequestShape{}, PlanInput{
		History: history, Layout: layout, UnseenStart: len(history),
	})
	require.True(t, planner.limits.Fits(plan.Before.Forecast.SafeTokens))
	input.Attempt = 2
	const secretCanary = "SUMMARY-SECRET-CANARY-2b91"
	const payloadCanary = "SUMMARY-PAYLOAD-CANARY-7c44"
	logger, logs := observedDebugLogger()
	op := &rwTestOperation{
		targets: []SummaryTarget{{Name: "canary-backend", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}},
		handler: func(op *rwTestOperation, _ context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
			return SummaryResult{}, op.failCurrentWithError(
				SummaryFailureGeneration, SummaryUsage{},
				fmt.Errorf("provider body secret %s payload %s", secretCanary, payloadCanary),
			)
		},
	}
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
		CleanupPrompt: "PROMPT",
		ArchiveDir:    t.TempDir(),
		Identity:      "canary-summary",
		Logger:        logger,
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.Error(t, err)
	assert.Nil(t, result.History)
	assert.NotContains(t, err.Error(), secretCanary)
	assert.NotContains(t, err.Error(), payloadCanary)
	assert.Equal(t, 1, result.SummaryCalls)
	assert.Equal(t, "canary-backend", result.SummaryBackend, "failed attempts must attribute the attempted summary backend")
	assert.Equal(t, "configured_summarization", result.SummarySource)
	assert.False(t, offloadLogsContainMarkers(logs, secretCanary, payloadCanary),
		"SummaryFailure.Err content must not appear in any log level")
	require.NotEmpty(t, logs.All())
	foundAttempt := false
	for _, entry := range logs.All() {
		if entry.ContextMap()["attempt"] == int64(2) {
			foundAttempt = true
		}
	}
	assert.True(t, foundAttempt, "rewrite-layer events must carry the session attempt index")
}
