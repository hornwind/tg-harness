package sessioncompaction

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

func TestRegression_CancellationDuringSummaryStopsTimelyWithoutGeneration(t *testing.T) {
	archiveDir := t.TempDir()
	registry := &core.BackendRegistry{}
	pool := newPool(t, 1)
	logger, logs := observedLogger()
	started := make(chan struct{})
	summary := &summaryDoer{steps: []summaryStep{{
		onCall: func(ctx context.Context, _ capturedOpenAIRequest) error {
			close(started)
			<-ctx.Done()
			return ctx.Err()
		},
	}}}
	registerOfflineBackend(t, registry, "cancel-summary", models.ModelPurposeSummarization, 50000, 500, true, summary)
	workingBackend := registerOfflineBackend(t, registry, "cancel-working", models.ModelPurposeAgent, 6000, 0, true, &summaryDoer{})
	appSession := newApplicationSession(t, sessionFixtureParams{
		t:              t,
		registry:       registry,
		pool:           pool,
		working:        workingBackend,
		workingName:    "cancel-working",
		contextTokens:  6000,
		generationResv: 500,
		archiveDir:     archiveDir,
		identity:       "cancel-session",
		chatID:         9020,
		layout:         sessioncompact.NewMinimalLayout(2),
		cleanupPrompt:  "CANCEL CLEANUP",
		logger:         logger,
	})
	initial := []llms.MessageContent{
		systemMessage(fixedWidth("CANCEL-STATIC", 120)),
		humanMessage(fixedWidth("CANCEL-TASK", 120)),
		humanMessage(fixedWidth("CANCEL-OLD-ONE", 1000)),
		assistantMessage(fixedWidth("CANCEL-OLD-TWO", 1000)),
	}
	model := &scriptedModel{steps: []scriptedStep{{content: "CANCEL-MUST-NOT-GENERATE"}}}
	executor := &recordingExecutor{}
	agent := newWorkingAgent(t, model, executor, appSession, logger)
	history := cloneMessages(initial)
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()

	type executionResult struct {
		response *llms.ContentResponse
		err      error
	}
	done := make(chan executionResult, 1)
	go func() {
		response, err := agent.Execute(ctx, &history)
		done <- executionResult{response: response, err: err}
	}()

	select {
	case <-started:
	case <-time.After(3 * time.Second):
		t.Fatal("summary cleanup did not start")
	}
	cancel()
	select {
	case result := <-done:
		require.Error(t, result.err)
		assert.Nil(t, result.response)
		assert.True(t, errors.Is(result.err, context.Canceled))
		assert.ErrorIs(t, result.err, lightweight.ErrContextCancelled)
	case <-time.After(3 * time.Second):
		t.Fatal("agent did not return promptly after cancellation")
	}

	assert.Zero(t, model.callsMade(), "cancellation during preflight must not start working generation")
	assert.Empty(t, executor.effectsSnapshot())
	require.Len(t, summary.requestSnapshot(), 1)
	assert.True(t, messagesEqual(initial[0], history[0]))
	assert.True(t, messagesEqual(initial[1], history[1]))
	assert.True(t, messagesEqual(initial[2], history[2]))
	assert.True(t, messagesEqual(initial[3], history[3]))
	totals := totalsEntries(logs)
	require.Len(t, totals, 1)
	fields := totals[0].ContextMap()
	assert.Equal(t, "cancellation", fields["terminal_reason"])
	assert.Equal(t, int64(1), fields["attempts"])
	assert.Equal(t, int64(0), fields["effective_attempts"])
	assert.Equal(t, int64(0), fields["ineffective_attempts"])
	requireNoTempFiles(t, archiveDir)
}

func TestRegression_AllBackendsUnavailableNeverFormsStorm(t *testing.T) {
	t.Run("fitting history is suppressed and kept untouched", func(t *testing.T) {
		archiveDir := t.TempDir()
		registry := &core.BackendRegistry{}
		pool := newPool(t, 1)
		logger, logs := observedLogger()
		summaryBackendDoer := &summaryDoer{}
		registerOfflineBackend(t, registry, "unavailable-summary", models.ModelPurposeSummarization, 50000, 500, false, summaryBackendDoer)
		runningDoer := &summaryDoer{}
		workingBackend := registerOfflineBackend(t, registry, "unavailable-working", models.ModelPurposeAgent, 6000, 0, false, runningDoer)
		appSession := newApplicationSession(t, sessionFixtureParams{
			t:              t,
			registry:       registry,
			pool:           pool,
			working:        workingBackend,
			workingName:    "unavailable-working",
			contextTokens:  6000,
			generationResv: 500,
			archiveDir:     archiveDir,
			identity:       "unavailable-fit",
			chatID:         9021,
			layout:         sessioncompact.NewMinimalLayout(2),
			cleanupPrompt:  "UNAVAILABLE CLEANUP",
			logger:         logger,
		})
		const (
			oldMarker   = "UNAVAILABLE-OLD-BODY"
			finalMarker = "UNAVAILABLE-FINAL"
		)
		initial := []llms.MessageContent{
			systemMessage(fixedWidth("UNAVAILABLE-STATIC", 120)),
			humanMessage(fixedWidth("UNAVAILABLE-TASK", 120)),
			humanMessage(fixedWidth(oldMarker, 1000)),
			assistantMessage(fixedWidth("UNAVAILABLE-OLD-REPLY", 1000)),
		}
		model := &scriptedModel{steps: []scriptedStep{{
			content: finalMarker,
			usage:   map[string]any{"PromptTokens": 900, "CompletionTokens": 3, "TotalTokens": 903},
		}}}
		agent := newWorkingAgent(t, model, &recordingExecutor{}, appSession, logger)
		history := cloneMessages(initial)
		response, err := agent.Execute(t.Context(), &history)
		require.NoError(t, err)
		require.NotNil(t, response)
		assert.Equal(t, finalMarker, response.Choices[0].Content)
		assert.Equal(t, 1, model.callsMade())
		requests := model.requestSnapshot()
		require.Len(t, requests, 1)
		assert.Contains(t, historyText(requests[0].messages), oldMarker,
			"a suppressed fitting history is submitted unchanged")
		assert.Empty(t, summaryBackendDoer.requestSnapshot())
		assert.Empty(t, runningDoer.requestSnapshot())
		require.Len(t, archiveTranscriptFiles(t, archiveDir), 1)
		totals := totalsEntries(logs)
		require.Len(t, totals, 1)
		fields := totals[0].ContextMap()
		assert.Equal(t, int64(1), fields["attempts"])
		assert.Equal(t, int64(1), fields["deferred_attempts"])
		assert.Equal(t, int64(0), fields["ineffective_attempts"])
		assert.Equal(t, int64(0), fields["summary_calls"])
		assert.Empty(t, fields["terminal_reason"])
	})

	t.Run("over-limit history recovers with archive reminder and no summary call", func(t *testing.T) {
		const (
			removedMarker = "UNAVAILABLE-OVERSIZE-BODY"
			finalMarker   = "UNAVAILABLE-OVER-LIMIT-FINAL"
		)
		archiveDir := t.TempDir()
		registry := &core.BackendRegistry{}
		pool := newPool(t, 1)
		logger, logs := observedLogger()
		summaryBackendDoer := &summaryDoer{}
		registerOfflineBackend(t, registry, "unavailable-summary-2", models.ModelPurposeSummarization, 50000, 500, false, summaryBackendDoer)
		runningDoer := &summaryDoer{}
		workingBackend := registerOfflineBackend(t, registry, "unavailable-working-2", models.ModelPurposeAgent, 6000, 0, false, runningDoer)
		appSession := newApplicationSession(t, sessionFixtureParams{
			t:              t,
			registry:       registry,
			pool:           pool,
			working:        workingBackend,
			workingName:    "unavailable-working-2",
			contextTokens:  6000,
			generationResv: 500,
			archiveDir:     archiveDir,
			identity:       "unavailable-over",
			chatID:         9022,
			layout:         sessioncompact.NewMinimalLayout(2),
			cleanupPrompt:  "UNAVAILABLE OVER CLEANUP",
			logger:         logger,
		})
		initial := []llms.MessageContent{
			systemMessage(fixedWidth("UNAVAILABLE-OVER-STATIC", 120)),
			humanMessage(fixedWidth("UNAVAILABLE-OVER-TASK", 120)),
			humanMessage(fixedWidth(removedMarker, 12000)),
		}
		model := &scriptedModel{steps: []scriptedStep{{
			content: finalMarker,
			usage:   map[string]any{"PromptTokens": 300, "CompletionTokens": 3, "TotalTokens": 303},
		}}}
		agent := newWorkingAgent(t, model, &recordingExecutor{}, appSession, logger)
		history := cloneMessages(initial)
		response, err := agent.Execute(t.Context(), &history)
		require.NoError(t, err)
		require.NotNil(t, response)
		assert.Equal(t, finalMarker, response.Choices[0].Content)
		assert.Equal(t, 1, model.callsMade())
		archives := archiveTranscriptFiles(t, archiveDir)
		require.Len(t, archives, 1)
		assert.Contains(t, fileText(t, archives[0]), removedMarker)
		requests := model.requestSnapshot()
		require.Len(t, requests, 1)
		summaryIndex := requireSummaryBeforeTail(t, requests[0].messages, archives[0], "", "")
		require.Equal(t, len(requests[0].messages)-1, summaryIndex)
		reminder := messageText(requests[0].messages[summaryIndex])
		assert.Contains(t, reminder, "Earlier session history was compacted.")
		assert.NotContains(t, reminder, removedMarker)
		assert.Empty(t, summaryBackendDoer.requestSnapshot())
		assert.Empty(t, runningDoer.requestSnapshot())
		totals := totalsEntries(logs)
		require.Len(t, totals, 1)
		fields := totals[0].ContextMap()
		assert.Equal(t, int64(1), fields["attempts"])
		assert.Equal(t, int64(0), fields["deferred_attempts"])
		assert.Equal(t, int64(1), fields["effective_attempts"])
		assert.Equal(t, int64(0), fields["ineffective_attempts"])
		assert.Equal(t, int64(0), fields["summary_calls"])
		assert.Empty(t, fields["terminal_reason"])
	})
}

func TestRegression_RecoveredSummaryFailureAfterSuppressedAttempt(t *testing.T) {
	const (
		oldMarker1    = "RECOVERED-OLD-ONE"
		oldMarker2    = "RECOVERED-OLD-TWO"
		result1Marker = "RECOVERED-RESULT-ONE"
		result2Marker = "RECOVERED-RESULT-TWO"
		summaryMarker = "RECOVERED-SUMMARY"
		finalMarker   = "RECOVERED-FINAL"
	)
	archiveDir := t.TempDir()
	registry := &core.BackendRegistry{}
	pool := newPool(t, 1)
	logger, logs := observedLogger()
	summary := &summaryDoer{steps: []summaryStep{
		{status: 500},
		{content: summaryMarker, usage: &wireUsage{PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12}},
	}}
	registerOfflineBackend(t, registry, "recover-summary", models.ModelPurposeSummarization, 50000, 500, true, summary)
	runningDoer := &summaryDoer{}
	workingBackend := registerOfflineBackend(t, registry, "recover-working", models.ModelPurposeAgent, 6000, 0, false, runningDoer)
	appSession := newApplicationSession(t, sessionFixtureParams{
		t:              t,
		registry:       registry,
		pool:           pool,
		working:        workingBackend,
		workingName:    "recover-working",
		contextTokens:  6000,
		generationResv: 500,
		archiveDir:     archiveDir,
		identity:       "recover-session",
		chatID:         9023,
		layout:         sessioncompact.NewMinimalLayout(2),
		cleanupPrompt:  "RECOVER CLEANUP",
		logger:         logger,
	})
	model := &scriptedModel{steps: []scriptedStep{
		{
			toolCalls: []llms.ToolCall{toolCall("read_text_file", "rec-r1", `{"step":1}`)},
			usage:     map[string]any{"PromptTokens": 900, "CompletionTokens": 3, "TotalTokens": 903},
		},
		{
			toolCalls: []llms.ToolCall{toolCall("read_text_file", "rec-r2", `{"step":2}`)},
			usage:     map[string]any{"PromptTokens": 1500, "CompletionTokens": 3, "TotalTokens": 1503},
		},
		{
			content: finalMarker,
			usage:   map[string]any{"PromptTokens": 1000, "CompletionTokens": 4, "TotalTokens": 1004},
		},
	}}
	executor := &recordingExecutor{handler: func(_ context.Context, call llms.ToolCall) (any, error) {
		switch call.ID {
		case "rec-r1":
			return []byte(fixedWidth(result1Marker, 1400)), nil
		case "rec-r2":
			return []byte(fixedWidth(result2Marker, 1400)), nil
		default:
			return nil, fmt.Errorf("unexpected tool call %s", call.ID)
		}
	}}
	agent := newWorkingAgent(t, model, executor, appSession, logger)
	history := []llms.MessageContent{
		systemMessage(fixedWidth("RECOVERED-STATIC", 120)),
		humanMessage(fixedWidth("RECOVERED-TASK", 120)),
		humanMessage(fixedWidth(oldMarker1, 1000)),
		assistantMessage(fixedWidth(oldMarker2, 1000)),
	}

	response, err := agent.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.NotNil(t, response)
	assert.Equal(t, finalMarker, response.Choices[0].Content)
	assert.Equal(t, 3, model.callsMade(), "the suppressed attempt must not stop later progress")
	requests := model.requestSnapshot()
	require.Len(t, requests, 3)
	assert.Contains(t, historyText(requests[0].messages), oldMarker1,
		"first failed summary leaves fitting history unchanged")
	assert.Contains(t, historyText(requests[1].messages), oldMarker1)
	assert.Contains(t, historyText(requests[1].messages), result1Marker)

	archives := archiveTranscriptFiles(t, archiveDir)
	require.Len(t, archives, 2, "one staged archive per distinct attempt")
	assert.Contains(t, fileText(t, archives[1]), oldMarker1)
	assert.Contains(t, fileText(t, archives[1]), oldMarker2)
	assert.Contains(t, fileText(t, archives[1]), result1Marker)
	assert.NotContains(t, fileText(t, archives[1]), result2Marker)
	finalRequest := requests[2].messages
	summaryIndex := requireSummaryBeforeTail(t, finalRequest, archives[1], summaryMarker, "")
	require.Less(t, summaryIndex+1, len(finalRequest))
	nextCall, ok := finalRequest[summaryIndex+1].Parts[0].(llms.ToolCall)
	require.True(t, ok)
	assert.Equal(t, "rec-r2", nextCall.ID)
	assert.NotContains(t, historyText(finalRequest), oldMarker1)
	assert.NotContains(t, historyText(finalRequest), oldMarker2)
	assert.NotContains(t, historyText(finalRequest), result1Marker)
	assert.Contains(t, historyText(finalRequest), result2Marker)

	summaryRequests := summary.requestSnapshot()
	require.Len(t, summaryRequests, 2)
	for _, request := range summaryRequests {
		assert.Empty(t, request.Tools)
		require.Len(t, request.Messages, 2)
		assert.Equal(t, "RECOVER CLEANUP", request.messageTexts()[0])
		assert.Contains(t, request.messageTexts()[1], oldMarker1)
	}
	assert.Contains(t, summaryRequests[1].allText(), result1Marker)
	assert.Empty(t, runningDoer.requestSnapshot())
	totals := totalsEntries(logs)
	require.Len(t, totals, 1)
	fields := totals[0].ContextMap()
	assert.Equal(t, int64(2), fields["attempts"])
	assert.Equal(t, int64(1), fields["deferred_attempts"])
	assert.Equal(t, int64(1), fields["effective_attempts"])
	assert.Equal(t, int64(0), fields["ineffective_attempts"])
	assert.Equal(t, int64(2), fields["summary_calls"])
	assert.Equal(t, int64(10), fields["summary_prompt_tokens"])
	assert.Equal(t, int64(2), fields["summary_completion_tokens"])
	assert.Equal(t, int64(12), fields["summary_total_tokens"])
	assert.Empty(t, fields["terminal_reason"])
}

func TestRegression_TwoIneffectiveAttemptsFormRealStormAndStopGeneration(t *testing.T) {
	const (
		oldMarker1    = "STORM-OLD-ONE"
		oldMarker2    = "STORM-OLD-TWO"
		result1Marker = "STORM-RESULT-ONE"
		result2Marker = "STORM-RESULT-TWO"
		stormSummary  = "STORM-OVERSIZE-SUMMARY"
		finalMarker   = "STORM-MUST-NOT-GENERATE"
	)
	archiveDir := t.TempDir()
	registry := &core.BackendRegistry{}
	pool := newPool(t, 1)
	logger, logs := observedLogger()
	hugeSummary := fixedWidth(stormSummary, 20000)
	summary := &summaryDoer{steps: []summaryStep{
		{content: hugeSummary, usage: &wireUsage{PromptTokens: 10, CompletionTokens: 20000, TotalTokens: 20010}},
		{content: hugeSummary, usage: &wireUsage{PromptTokens: 10, CompletionTokens: 20000, TotalTokens: 20010}},
	}}
	registerOfflineBackend(t, registry, "storm-summary", models.ModelPurposeSummarization, 50000, 30000, true, summary)
	runningDoer := &summaryDoer{}
	workingBackend := registerOfflineBackend(t, registry, "storm-working", models.ModelPurposeAgent, 6000, 0, false, runningDoer)
	appSession := newApplicationSession(t, sessionFixtureParams{
		t:              t,
		registry:       registry,
		pool:           pool,
		working:        workingBackend,
		workingName:    "storm-working",
		contextTokens:  6000,
		generationResv: 500,
		archiveDir:     archiveDir,
		identity:       "storm-session",
		chatID:         9024,
		layout:         sessioncompact.NewMinimalLayout(2),
		cleanupPrompt:  "STORM CLEANUP",
		logger:         logger,
	})
	model := &scriptedModel{steps: []scriptedStep{
		{
			toolCalls: []llms.ToolCall{toolCall("read_text_file", "storm-r1", `{"step":1}`)},
			usage:     map[string]any{"PromptTokens": 900, "CompletionTokens": 3, "TotalTokens": 903},
		},
		{
			toolCalls: []llms.ToolCall{toolCall("read_text_file", "storm-r2", `{"step":2}`)},
			usage:     map[string]any{"PromptTokens": 1500, "CompletionTokens": 3, "TotalTokens": 1503},
		},
		{content: finalMarker},
	}}
	executor := &recordingExecutor{handler: func(_ context.Context, call llms.ToolCall) (any, error) {
		switch call.ID {
		case "storm-r1":
			return []byte(fixedWidth(result1Marker, 1400)), nil
		case "storm-r2":
			return []byte(fixedWidth(result2Marker, 1400)), nil
		default:
			return nil, fmt.Errorf("unexpected tool call %s", call.ID)
		}
	}}
	agent := newWorkingAgent(t, model, executor, appSession, logger)
	history := []llms.MessageContent{
		systemMessage(fixedWidth("STORM-STATIC", 120)),
		humanMessage(fixedWidth("STORM-TASK", 120)),
		humanMessage(fixedWidth(oldMarker1, 1000)),
		assistantMessage(fixedWidth(oldMarker2, 1000)),
	}

	response, err := agent.Execute(t.Context(), &history)
	require.Error(t, err)
	assert.Nil(t, response)
	assert.ErrorIs(t, err, lightweight.ErrCompactionStorm)
	assert.False(t, errors.Is(err, lightweight.ErrMandatoryBudgetExceeded))
	assert.False(t, errors.Is(err, lightweight.ErrCompactionStorageFailed))
	assert.Equal(t, 2, model.callsMade(), "no model generation after the terminal storm error")
	assert.NotContains(t, err.Error(), oldMarker1)
	assert.NotContains(t, err.Error(), stormSummary)
	effects := executor.effectsSnapshot()
	require.Len(t, effects, 2)
	assert.Equal(t, "storm-r1", effects[0].ID)
	assert.Equal(t, "storm-r2", effects[1].ID)

	archives := archiveTranscriptFiles(t, archiveDir)
	require.Len(t, archives, 2)
	for _, archive := range archives {
		text := fileText(t, archive)
		assert.Contains(t, text, oldMarker1)
		assert.Contains(t, text, oldMarker2)
		assert.NotContains(t, text, result2Marker)
	}
	assert.Contains(t, fileText(t, archives[1]), result1Marker)
	require.Len(t, summary.requestSnapshot(), 2)
	assert.Empty(t, runningDoer.requestSnapshot())

	totals := totalsEntries(logs)
	require.Len(t, totals, 1)
	fields := totals[0].ContextMap()
	assert.Equal(t, int64(2), fields["attempts"])
	assert.Equal(t, int64(0), fields["effective_attempts"])
	assert.Equal(t, int64(2), fields["ineffective_attempts"])
	assert.Equal(t, int64(2), fields["summary_calls"])
	assert.Equal(t, "compaction_storm", fields["terminal_reason"])
}

func TestRegression_ArchiveFailureDefersWhenFittingAndTerminatesWhenOverLimit(t *testing.T) {
	t.Run("fitting history is deferred and submitted unchanged", func(t *testing.T) {
		root := t.TempDir()
		blocked := filepath.Join(root, "blocked-archive")
		const blockedContent = "archive path is a regular file"
		require.NoError(t, os.WriteFile(blocked, []byte(blockedContent), 0o600))
		registry := &core.BackendRegistry{}
		pool := newPool(t, 1)
		logger, logs := observedLogger()
		workingBackend := registerOfflineBackend(t, registry, "archive-fit-working", models.ModelPurposeAgent, 6000, 0, true, &summaryDoer{})
		appSession := newApplicationSession(t, sessionFixtureParams{
			t:              t,
			registry:       registry,
			pool:           pool,
			working:        workingBackend,
			workingName:    "archive-fit-working",
			contextTokens:  6000,
			generationResv: 500,
			archiveDir:     blocked,
			identity:       "archive-fit",
			chatID:         9025,
			layout:         sessioncompact.NewMinimalLayout(2),
			cleanupPrompt:  "ARCHIVE FIT CLEANUP",
			logger:         logger,
		})
		const (
			oldMarker   = "ARCHIVE-FIT-OLD-BODY"
			finalMarker = "ARCHIVE-FIT-FINAL"
		)
		initial := []llms.MessageContent{
			systemMessage(fixedWidth("ARCHIVE-FIT-STATIC", 120)),
			humanMessage(fixedWidth("ARCHIVE-FIT-TASK", 120)),
			humanMessage(fixedWidth(oldMarker, 2000)),
		}
		model := &scriptedModel{steps: []scriptedStep{{
			content: finalMarker,
			usage:   map[string]any{"PromptTokens": 900, "CompletionTokens": 3, "TotalTokens": 903},
		}}}
		agent := newWorkingAgent(t, model, &recordingExecutor{}, appSession, logger)
		history := cloneMessages(initial)
		response, err := agent.Execute(t.Context(), &history)
		require.NoError(t, err)
		require.NotNil(t, response)
		assert.Equal(t, finalMarker, response.Choices[0].Content)
		assert.Equal(t, 1, model.callsMade())
		requests := model.requestSnapshot()
		require.Len(t, requests, 1)
		assert.Contains(t, historyText(requests[0].messages), oldMarker)
		data, readErr := os.ReadFile(blocked)
		require.NoError(t, readErr)
		assert.Equal(t, blockedContent, string(data))
		totals := totalsEntries(logs)
		require.Len(t, totals, 1)
		fields := totals[0].ContextMap()
		assert.Equal(t, int64(1), fields["attempts"])
		assert.Equal(t, int64(1), fields["deferred_attempts"])
		assert.Equal(t, int64(0), fields["effective_attempts"])
		assert.Equal(t, int64(0), fields["ineffective_attempts"])
		assert.Empty(t, fields["terminal_reason"])
	})

	t.Run("over-limit history terminates with storage failure before generation", func(t *testing.T) {
		root := t.TempDir()
		blocked := filepath.Join(root, "blocked-archive")
		const blockedContent = "archive path is a regular file"
		require.NoError(t, os.WriteFile(blocked, []byte(blockedContent), 0o600))
		registry := &core.BackendRegistry{}
		pool := newPool(t, 1)
		logger, logs := observedLogger()
		workingBackend := registerOfflineBackend(t, registry, "archive-over-working", models.ModelPurposeAgent, 6000, 0, true, &summaryDoer{})
		appSession := newApplicationSession(t, sessionFixtureParams{
			t:              t,
			registry:       registry,
			pool:           pool,
			working:        workingBackend,
			workingName:    "archive-over-working",
			contextTokens:  6000,
			generationResv: 500,
			archiveDir:     blocked,
			identity:       "archive-over",
			chatID:         9026,
			layout:         sessioncompact.NewMinimalLayout(2),
			cleanupPrompt:  "ARCHIVE OVER CLEANUP",
			logger:         logger,
		})
		const protectedCanary = "ARCHIVE-OVER-CANARY"
		initial := []llms.MessageContent{
			systemMessage(fixedWidth("ARCHIVE-OVER-STATIC", 120)),
			humanMessage(fixedWidth("ARCHIVE-OVER-TASK", 120)),
			humanMessage(fixedWidth(protectedCanary, 15000)),
		}
		model := &scriptedModel{steps: []scriptedStep{{content: "ARCHIVE-OVER-MUST-NOT-GENERATE"}}}
		executor := &recordingExecutor{}
		agent := newWorkingAgent(t, model, executor, appSession, logger)
		history := cloneMessages(initial)
		response, err := agent.Execute(t.Context(), &history)
		require.Error(t, err)
		assert.Nil(t, response)
		assert.ErrorIs(t, err, lightweight.ErrCompactionStorageFailed)
		assert.False(t, errors.Is(err, lightweight.ErrCompactionStorm))
		assert.NotContains(t, err.Error(), protectedCanary)
		assert.Zero(t, model.callsMade(), "terminal storage failure stops before model generation")
		assert.Empty(t, executor.effectsSnapshot())
		data, readErr := os.ReadFile(blocked)
		require.NoError(t, readErr)
		assert.Equal(t, blockedContent, string(data))
		totals := totalsEntries(logs)
		require.Len(t, totals, 1)
		fields := totals[0].ContextMap()
		assert.Equal(t, int64(1), fields["attempts"])
		assert.Equal(t, int64(0), fields["effective_attempts"])
		assert.Equal(t, int64(0), fields["ineffective_attempts"])
		assert.Equal(t, "storage_failure", fields["terminal_reason"])
	})
}

func TestRegression_NoSummaryBackendKeepsUsageStatusMissing(t *testing.T) {
	// A fitting history with no configured summary backend must defer without a
	// summary request and without fabricating summary usage status.
	registry := &core.BackendRegistry{}
	pool := newPool(t, 1)
	logger, logs := observedLogger()
	workingBackend := registerOfflineBackend(t, registry, "no-backend-working", models.ModelPurposeAgent, 6000, 0, false, &summaryDoer{})
	appSession := newApplicationSession(t, sessionFixtureParams{
		t:              t,
		registry:       registry,
		pool:           pool,
		working:        workingBackend,
		workingName:    "no-backend-working",
		contextTokens:  6000,
		generationResv: 500,
		archiveDir:     t.TempDir(),
		identity:       "no-backend",
		chatID:         9027,
		layout:         sessioncompact.NewMinimalLayout(2),
		cleanupPrompt:  "NO BACKEND CLEANUP",
		logger:         logger,
	})
	model := &scriptedModel{steps: []scriptedStep{{content: "NO-BACKEND-FINAL"}}}
	agent := newWorkingAgent(t, model, &recordingExecutor{}, appSession, logger)
	history := []llms.MessageContent{
		systemMessage(fixedWidth("NO-BACKEND-STATIC", 120)),
		humanMessage(fixedWidth("NO-BACKEND-TASK", 120)),
		humanMessage(fixedWidth("NO-BACKEND-OLD", 2000)),
	}
	response, err := agent.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.NotNil(t, response)
	assert.Equal(t, "NO-BACKEND-FINAL", response.Choices[0].Content)
	assert.Equal(t, 1, model.callsMade())
	totals := totalsEntries(logs)
	require.Len(t, totals, 1)
	fields := totals[0].ContextMap()
	assert.Equal(t, int64(0), fields["summary_calls"])
	assert.Equal(t, "missing", fields["summary_prompt_status"])
	assert.Equal(t, "missing", fields["summary_completion_status"])
	assert.Equal(t, "missing", fields["summary_total_status"])
	assert.Equal(t, int64(1), fields["deferred_attempts"])
	assert.Empty(t, fields["terminal_reason"])
}
