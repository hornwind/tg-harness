package sessioncompaction

import (
	"context"
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

func TestLifecycle_ForkMixedRegionsEmptyInheritedTailAndRepeatedCuts(t *testing.T) {
	const (
		cleanupPrompt     = "FORK CUSTOM CLEANUP PROMPT"
		static1           = "FORK-MAIN-SYSTEM"
		static2           = "FORK-RULES"
		pinnedMarker      = "FORK-PINNED-MEMORY"
		priorMarker       = "FORK-PRIOR-SUMMARY"
		exampleHuman      = "FORK-EXAMPLE-HUMAN"
		exampleAssistant  = "FORK-EXAMPLE-ASSISTANT"
		inheritedMarker0  = "FORK-INHERITED-0"
		inheritedMarker1  = "FORK-INHERITED-1"
		inheritedMarker2  = "FORK-INHERITED-2"
		inheritedMarker3  = "FORK-INHERITED-3"
		agentSystemMarker = "FORK-AGENT-SYSTEM"
		skillMarker       = "FORK-SKILL"
		taskMarker        = "FORK-TASK"
		workingMarker0    = "FORK-WORKING-0"
		workingMarker1    = "FORK-WORKING-1"
		workingMarker2    = "FORK-WORKING-2"
		workingMarker3    = "FORK-WORKING-3"
		result1Marker     = "ROUND-ONE-RESULT"
		result2Marker     = "ROUND-TWO-RESULT"
		finalMarker       = "FORK-FINAL-ANSWER"
	)
	archiveDir := t.TempDir()
	registry := &core.BackendRegistry{}
	pool := newPool(t, 1)
	logger, logs := observedLogger()
	summary := &summaryDoer{steps: []summaryStep{
		{content: "INHERITED-SUMMARY", usage: &wireUsage{PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12}},
		{content: "WORKING-SUMMARY-1", usage: &wireUsage{PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12}},
		{content: "WORKING-SUMMARY-2", usage: &wireUsage{PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12}},
	}}
	registerOfflineBackend(t, registry, "fork-summary", models.ModelPurposeSummarization, 50000, 500, true, summary)
	runningDoer := &summaryDoer{}
	workingBackend := registerOfflineBackend(t, registry, "fork-working", models.ModelPurposeAgent, 10000, 0, true, runningDoer)

	inherited := []llms.MessageContent{
		humanMessage(fixedWidth(inheritedMarker0, 1200)),
		assistantMessage(fixedWidth(inheritedMarker1, 1200)),
		humanMessage(fixedWidth(inheritedMarker2, 1200)),
		assistantMessage(fixedWidth(inheritedMarker3, 1200)),
	}
	initialWorking := []llms.MessageContent{
		humanMessage(fixedWidth(workingMarker0, 1200)),
		assistantMessage(fixedWidth(workingMarker1, 1200)),
		humanMessage(fixedWidth(workingMarker2, 1200)),
		assistantMessage(fixedWidth(workingMarker3, 1200)),
	}
	protectedStatic := []llms.MessageContent{
		systemMessage(fixedWidth(static1, 220)),
		systemMessage(fixedWidth(static2, 180)),
	}
	pinned := humanMessage(fixedWidth(pinnedMarker, 220))
	prior := humanMessage(fixedWidth(priorMarker, 320))
	examples := []llms.MessageContent{
		humanMessage(fixedWidth(exampleHuman, 180)),
		assistantMessage(fixedWidth(exampleAssistant, 180)),
	}
	protectedTask := []llms.MessageContent{
		systemMessage(fixedWidth(agentSystemMarker, 200)),
		systemMessage(fixedWidth(skillMarker, 200)),
		humanMessage(fixedWidth(taskMarker, 220)),
	}
	initial := make([]llms.MessageContent, 0, 20)
	initial = append(initial, protectedStatic...)
	initial = append(initial, pinned, prior)
	initial = append(initial, examples...)
	initial = append(initial, inherited...)
	initial = append(initial, protectedTask...)
	initial = append(initial, initialWorking...)
	layout := sessioncompact.NewForkLayout(sessioncompact.ForkCounts{
		ProtectedStatic:       len(protectedStatic),
		ProtectedPinnedMemory: 1,
		EligiblePriorSummary:  1,
		ProtectedExamples:     len(examples),
		EligibleInherited:     len(inherited),
		ProtectedTask:         len(protectedTask),
	})
	appSession := newApplicationSession(t, sessionFixtureParams{
		t:              t,
		registry:       registry,
		pool:           pool,
		working:        workingBackend,
		workingName:    "fork-working",
		contextTokens:  10000,
		generationResv: 500,
		targetRatio:    0.40,
		triggerRatio:   0.59,
		archiveDir:     archiveDir,
		identity:       "fork-session",
		chatID:         9003,
		layout:         layout,
		cleanupPrompt:  cleanupPrompt,
		logger:         logger,
	})
	model := &scriptedModel{steps: []scriptedStep{
		{
			toolCalls: []llms.ToolCall{toolCall("read_text_file", "round-1", `{"round":1}`)},
			usage:     map[string]any{"PromptTokens": 2000, "CompletionTokens": 3, "TotalTokens": 2003},
		},
		{
			toolCalls: []llms.ToolCall{toolCall("read_text_file", "round-2", `{"round":2}`)},
			usage:     map[string]any{"PromptTokens": 3400, "CompletionTokens": 3, "TotalTokens": 3403},
		},
		{
			content: finalMarker,
			usage:   map[string]any{"PromptTokens": 1800, "CompletionTokens": 4, "TotalTokens": 1804},
		},
	}}
	executor := &recordingExecutor{handler: func(_ context.Context, call llms.ToolCall) (any, error) {
		switch call.ID {
		case "round-1":
			return []byte(fixedWidth(result1Marker, 5000)), nil
		case "round-2":
			return []byte(fixedWidth(result2Marker, 5000)), nil
		default:
			return nil, fmt.Errorf("unexpected tool call %s", call.ID)
		}
	}}
	agent := newWorkingAgent(t, model, executor, appSession, logger)
	history := cloneMessages(initial)

	response, err := agent.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.NotNil(t, response)
	require.NotEmpty(t, response.Choices)
	assert.Equal(t, finalMarker, response.Choices[0].Content)
	assert.Equal(t, 3, model.callsMade())
	requests := model.requestSnapshot()
	require.Len(t, requests, 3)

	archives := archiveTranscriptFiles(t, archiveDir)
	require.Len(t, archives, 3, "inherited archive, first working archive and recompressed working archive")
	for _, path := range archives {
		info, statErr := os.Stat(path)
		require.NoError(t, statErr)
		assert.Equal(t, os.FileMode(0o600), info.Mode().Perm())
	}
	inheritedArchive := archives[0]
	workingArchive1 := archives[1]
	workingArchive2 := archives[2]
	inheritedArchiveText := fileText(t, inheritedArchive)
	assert.Contains(t, inheritedArchiveText, priorMarker)
	assert.Contains(t, inheritedArchiveText, inheritedMarker0)
	assert.Contains(t, inheritedArchiveText, inheritedMarker1)
	assert.Contains(t, inheritedArchiveText, inheritedMarker2)
	assert.Contains(t, inheritedArchiveText, inheritedMarker3)
	assert.NotContains(t, inheritedArchiveText, static1)
	assert.NotContains(t, inheritedArchiveText, static2)
	assert.NotContains(t, inheritedArchiveText, pinnedMarker)
	assert.NotContains(t, inheritedArchiveText, exampleHuman)
	assert.NotContains(t, inheritedArchiveText, agentSystemMarker)
	assert.NotContains(t, inheritedArchiveText, taskMarker)
	assert.NotContains(t, inheritedArchiveText, workingMarker0)
	workingArchive1Text := fileText(t, workingArchive1)
	assert.Contains(t, workingArchive1Text, workingMarker0)
	assert.Contains(t, workingArchive1Text, workingMarker1)
	assert.NotContains(t, workingArchive1Text, workingMarker2)
	assert.NotContains(t, workingArchive1Text, workingMarker3)
	assert.NotContains(t, workingArchive1Text, taskMarker)
	assert.NotContains(t, workingArchive1Text, pinnedMarker)
	assert.NotContains(t, workingArchive1Text, inheritedMarker0)
	workingArchive2Text := fileText(t, workingArchive2)
	assert.Contains(t, workingArchive2Text, "WORKING-SUMMARY-1")
	assert.Contains(t, workingArchive2Text, workingArchive1)
	assert.Contains(t, workingArchive2Text, workingMarker2)
	assert.Contains(t, workingArchive2Text, workingMarker3)
	assert.Contains(t, workingArchive2Text, result1Marker)
	assert.NotContains(t, workingArchive2Text, result2Marker)
	assert.NotContains(t, workingArchive2Text, taskMarker)
	assert.NotContains(t, workingArchive2Text, static1)
	assert.NotContains(t, workingArchive2Text, inheritedMarker0)

	// Initial preflight compaction: inherited region has no retained tail, so
	// its user-role summary ends the region directly before the protected
	// agent/task suffix. Working summary is adjacent to its retained tail.
	firstRequest := requests[0].messages
	require.GreaterOrEqual(t, len(firstRequest), 12)
	assertForkProtectedPrefix(t, firstRequest, protectedStatic, pinned, examples, protectedTask)
	inheritedSummaryIndex := requireSummaryBeforeTail(t, firstRequest, inheritedArchive, "INHERITED-SUMMARY", agentSystemMarker)
	require.Equal(t, len(protectedStatic)+1+len(examples), inheritedSummaryIndex,
		"empty inherited tail makes the summary the last inherited-region message")
	workingSummaryIndex1 := requireSummaryBeforeTail(t, firstRequest, workingArchive1, "WORKING-SUMMARY-1", workingMarker2)
	require.Greater(t, inheritedSummaryIndex, 0)
	require.Greater(t, workingSummaryIndex1, inheritedSummaryIndex)
	require.Equal(t, llms.ChatMessageTypeHuman, firstRequest[workingSummaryIndex1].Role)
	require.Less(t, workingSummaryIndex1+1, len(firstRequest))
	assert.Contains(t, historyText(firstRequest[workingSummaryIndex1+1:workingSummaryIndex1+2]), workingMarker2)

	// Repeated cut: previous working summary is replaced, inherited region and
	// all protected construction segments stay byte-identical and in order.
	finalRequest := requests[2].messages
	assertForkProtectedPrefix(t, finalRequest, protectedStatic, pinned, examples, protectedTask)
	finalInheritedIndex := requireSummaryBeforeTail(t, finalRequest, inheritedArchive, "INHERITED-SUMMARY", agentSystemMarker)
	assert.Equal(t, inheritedSummaryIndex, finalInheritedIndex)
	finalWorkingIndex := requireSummaryBeforeTail(t, finalRequest, workingArchive2, "WORKING-SUMMARY-2", "")
	assert.Equal(t, 1, strings.Count(historyText(finalRequest), "INHERITED-SUMMARY"))
	assert.NotContains(t, historyText(finalRequest), "WORKING-SUMMARY-1")
	assert.NotContains(t, historyText(finalRequest), workingMarker2)
	assert.NotContains(t, historyText(finalRequest), workingMarker3)
	assert.NotContains(t, historyText(finalRequest), result1Marker)
	assert.Contains(t, historyText(finalRequest), result2Marker)
	require.Less(t, finalWorkingIndex+1, len(finalRequest))
	firstTail := finalRequest[finalWorkingIndex+1]
	assert.Equal(t, llms.ChatMessageTypeAI, firstTail.Role)
	require.NotEmpty(t, firstTail.Parts)
	callPart, ok := firstTail.Parts[0].(llms.ToolCall)
	require.True(t, ok)
	assert.Equal(t, "round-2", callPart.ID)

	summaryRequests := summary.requestSnapshot()
	require.Len(t, summaryRequests, 3)
	for _, request := range summaryRequests {
		assert.Empty(t, request.Tools)
		require.Len(t, request.Messages, 2)
		assert.Equal(t, cleanupPrompt, request.messageTexts()[0])
		assert.Contains(t, request.messageTexts()[1], "BEGIN TRANSCRIPT DATA")
	}
	firstCleanup := summaryRequests[0].allText()
	assert.Contains(t, firstCleanup, priorMarker)
	assert.Contains(t, firstCleanup, inheritedMarker0)
	assert.NotContains(t, firstCleanup, pinnedMarker)
	assert.NotContains(t, firstCleanup, exampleHuman)
	assert.NotContains(t, firstCleanup, taskMarker)
	assert.NotContains(t, firstCleanup, workingMarker0)
	secondCleanup := summaryRequests[1].allText()
	assert.Contains(t, secondCleanup, workingMarker0)
	assert.NotContains(t, secondCleanup, inheritedMarker0)
	assert.NotContains(t, secondCleanup, taskMarker)
	thirdCleanup := summaryRequests[2].allText()
	assert.Contains(t, thirdCleanup, "WORKING-SUMMARY-1")
	assert.Contains(t, thirdCleanup, result1Marker)
	assert.NotContains(t, thirdCleanup, result2Marker)
	assert.NotContains(t, thirdCleanup, inheritedMarker0)
	assert.NotContains(t, thirdCleanup, taskMarker)
	assert.Empty(t, runningDoer.requestSnapshot())

	effects := executor.effectsSnapshot()
	require.Len(t, effects, 2)
	assert.Equal(t, "round-1", effects[0].ID)
	assert.Equal(t, "round-2", effects[1].ID)

	totals := totalsEntries(logs)
	require.Len(t, totals, 1)
	fields := totals[0].ContextMap()
	assert.Equal(t, int64(2), fields["attempts"])
	assert.Equal(t, int64(2), fields["effective_attempts"])
	assert.Equal(t, int64(3), fields["summary_calls"])
	assert.Equal(t, int64(30), fields["summary_prompt_tokens"])
	assert.Equal(t, int64(6), fields["summary_completion_tokens"])
	assert.Equal(t, int64(36), fields["summary_total_tokens"])
	assert.False(t, logsContainCanaries(logs, static1, pinnedMarker, exampleHuman, agentSystemMarker, taskMarker,
		result1Marker, result2Marker, "INHERITED-SUMMARY", "WORKING-SUMMARY-1"))
	requireNoTempFiles(t, archiveDir)
}

func assertForkProtectedPrefix(
	t *testing.T,
	messages []llms.MessageContent,
	protectedStatic []llms.MessageContent,
	pinned llms.MessageContent,
	examples []llms.MessageContent,
	protectedTask []llms.MessageContent,
) {
	t.Helper()
	require.GreaterOrEqual(t, len(messages), len(protectedStatic)+1+len(examples)+len(protectedTask))
	protected := make([]llms.MessageContent, 0, len(protectedStatic)+1+len(examples)+len(protectedTask))
	protected = append(protected, protectedStatic...)
	protected = append(protected, pinned)
	protected = append(protected, examples...)
	protected = append(protected, protectedTask...)
	text := historyText(messages)
	for _, message := range protected {
		content := messageText(message)
		if content == "" {
			continue
		}
		assert.Equal(t, 1, strings.Count(text, content), "protected content must appear exactly once")
	}
	for i := range protectedStatic {
		assert.True(t, messagesEqual(protectedStatic[i], messages[i]), "static prefix message %d", i)
	}
	pinnedIndex := len(protectedStatic)
	assert.True(t, messagesEqual(pinned, messages[pinnedIndex]), "pinned memory stays byte-identical")
	exampleStart := pinnedIndex + 1
	for i := range examples {
		assert.True(t, messagesEqual(examples[i], messages[exampleStart+i]), "example message %d", i)
	}
	taskStart := -1
	for i, message := range messages {
		if messagesEqual(protectedTask[0], message) {
			require.Equal(t, -1, taskStart, "protected task first message must appear exactly once")
			taskStart = i
		}
	}
	require.GreaterOrEqual(t, taskStart, exampleStart+len(examples), "protected task must follow examples and inherited summary")
	require.LessOrEqual(t, taskStart+len(protectedTask), len(messages))
	for i := range protectedTask {
		assert.True(t, messagesEqual(protectedTask[i], messages[taskStart+i]), "protected task message %d", i)
	}
}
