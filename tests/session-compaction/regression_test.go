package sessioncompaction

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

func TestRegression_RepeatedRebuildArchivesWholeRemovedGroupAndAvoidsStorm(t *testing.T) {
	const (
		staticMarker  = "BASELINE-STATIC"
		taskMarker    = "BASELINE-TASK"
		result1Marker = "BASELINE-FIRST-TOOL-RESULT"
		result2Marker = "BASELINE-SECOND-TOOL-RESULT"
		finalMarker   = "BASELINE-FINAL"
	)
	archiveDir := t.TempDir()
	registry := &core.BackendRegistry{}
	pool := newPool(t, 1)
	logger, logs := observedLogger()
	summary := &summaryDoer{steps: []summaryStep{
		{content: "BASELINE-SUMMARY-ONE", usage: &wireUsage{PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12}},
		{content: "BASELINE-SUMMARY-TWO", usage: &wireUsage{PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12}},
	}}
	registerOfflineBackend(t, registry, "baseline-summary", models.ModelPurposeSummarization, 50000, 500, true, summary)
	runningDoer := &summaryDoer{}
	workingBackend := registerOfflineBackend(t, registry, "baseline-working", models.ModelPurposeAgent, 6000, 0, true, runningDoer)
	initial := []llms.MessageContent{
		systemMessage(fixedWidth(staticMarker, 120)),
		humanMessage(fixedWidth(taskMarker, 120)),
		humanMessage(fixedWidth("BASELINE-OLD-ONE-", 1000)),
		assistantMessage(fixedWidth("BASELINE-OLD-TWO-", 1000)),
	}
	appSession := newApplicationSession(t, sessionFixtureParams{
		t:              t,
		registry:       registry,
		pool:           pool,
		working:        workingBackend,
		workingName:    "baseline-working",
		contextTokens:  6000,
		generationResv: 500,
		archiveDir:     archiveDir,
		identity:       "baseline-rebuild",
		chatID:         9010,
		layout:         sessioncompact.NewMinimalLayout(2),
		cleanupPrompt:  "BASELINE CLEANUP",
		logger:         logger,
	})
	model := &scriptedModel{steps: []scriptedStep{
		{
			toolCalls: []llms.ToolCall{toolCall("read_text_file", "first", `{"which":"first"}`)},
			usage:     map[string]any{"PromptTokens": 500, "CompletionTokens": 3, "TotalTokens": 503},
		},
		{
			toolCalls: []llms.ToolCall{toolCall("read_text_file", "second", `{"which":"second"}`)},
			usage:     map[string]any{"PromptTokens": 1600, "CompletionTokens": 3, "TotalTokens": 1603},
		},
		{
			content: finalMarker,
			usage:   map[string]any{"PromptTokens": 800, "CompletionTokens": 4, "TotalTokens": 804},
		},
	}}
	executor := &recordingExecutor{handler: func(_ context.Context, call llms.ToolCall) (any, error) {
		if call.ID == "first" {
			return []byte(fixedWidth(result1Marker, 2200)), nil
		}
		if call.ID == "second" {
			return []byte(fixedWidth(result2Marker, 2200)), nil
		}
		return nil, fmt.Errorf("unexpected tool call %s", call.ID)
	}}
	agent := newWorkingAgent(t, model, executor, appSession, logger)
	history := cloneMessages(initial)

	response, err := agent.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.NotNil(t, response)
	assert.Equal(t, finalMarker, response.Choices[0].Content)
	assert.Equal(t, 3, model.callsMade())
	requests := model.requestSnapshot()
	require.Len(t, requests, 3)
	archives := archiveTranscriptFiles(t, archiveDir)
	require.Len(t, archives, 2, "initial rebuild and second rebuild")
	assert.Contains(t, fileText(t, archives[0]), "BASELINE-OLD-ONE-")
	assert.Contains(t, fileText(t, archives[0]), "BASELINE-OLD-TWO-")
	assert.NotContains(t, fileText(t, archives[0]), result1Marker)
	assert.Contains(t, fileText(t, archives[1]), result1Marker,
		"the second rebuild must archive the complete first tool response")
	assert.Contains(t, fileText(t, archives[1]), `"which":"first"`,
		"the archived group includes the assistant call that requested the removed response")
	assert.NotContains(t, fileText(t, archives[1]), `"which":"second"`)
	assert.Contains(t, fileText(t, archives[1]), "BASELINE-SUMMARY-ONE")
	assert.NotContains(t, fileText(t, archives[1]), result2Marker)
	assert.NotContains(t, fileText(t, archives[1]), staticMarker)
	assert.NotContains(t, fileText(t, archives[1]), taskMarker)

	firstRequest := requests[0].messages
	requireSummaryBeforeTail(t, firstRequest, archives[0], "BASELINE-SUMMARY-ONE", "")
	secondRequest := requests[1].messages
	assert.Contains(t, historyText(secondRequest), result1Marker, "the newest tool result stays live until the next successful call")
	finalRequest := requests[2].messages
	summaryIndex := requireSummaryBeforeTail(t, finalRequest, archives[1], "BASELINE-SUMMARY-TWO", "")
	require.Less(t, summaryIndex+1, len(finalRequest))
	secondCall, ok := finalRequest[summaryIndex+1].Parts[0].(llms.ToolCall)
	require.True(t, ok)
	assert.Equal(t, "second", secondCall.ID)
	assert.NotContains(t, historyText(finalRequest), result1Marker)
	assert.Contains(t, historyText(finalRequest), result2Marker)
	assert.True(t, messagesEqual(initial[0], finalRequest[0]))
	assert.True(t, messagesEqual(initial[1], finalRequest[1]))

	totals := totalsEntries(logs)
	require.Len(t, totals, 1)
	fields := totals[0].ContextMap()
	assert.Equal(t, int64(2), fields["attempts"])
	assert.Equal(t, int64(2), fields["effective_attempts"])
	assert.Equal(t, int64(0), fields["ineffective_attempts"])
	assert.Empty(t, fields["terminal_reason"], "a progressing rebuild sequence must not end in a storm")
	assert.Equal(t, int64(2), fields["summary_calls"])
	assert.Empty(t, runningDoer.requestSnapshot())
}

func TestRegression_MultiCallGroupAndReasoningAreIndivisible(t *testing.T) {
	const (
		reasoningCanary = "MULTI-REASONING-CANARY"
		resultAMarker   = "MULTI-RESULT-A"
		resultBMarker   = "MULTI-RESULT-B"
		resultCMarker   = "MULTI-RESULT-C"
		summaryMarker   = "MULTI-SUMMARY"
		finalMarker     = "MULTI-FINAL"
	)
	archiveDir := t.TempDir()
	registry := &core.BackendRegistry{}
	pool := newPool(t, 1)
	logger, logs := observedLogger()
	summary := &summaryDoer{steps: []summaryStep{{
		content: summaryMarker,
		usage:   &wireUsage{PromptTokens: 9, CompletionTokens: 2, TotalTokens: 11},
	}}}
	registerOfflineBackend(t, registry, "multi-summary", models.ModelPurposeSummarization, 50000, 500, true, summary)
	runningDoer := &summaryDoer{}
	workingBackend := registerOfflineBackend(t, registry, "multi-working", models.ModelPurposeAgent, 6000, 0, true, runningDoer)
	appSession := newApplicationSession(t, sessionFixtureParams{
		t:               t,
		registry:        registry,
		pool:            pool,
		working:         workingBackend,
		workingName:     "multi-working",
		contextTokens:   6000,
		generationResv:  500,
		archiveDir:      archiveDir,
		identity:        "multi-group",
		chatID:          9011,
		layout:          sessioncompact.NewMinimalLayout(2),
		replayReasoning: true,
		cleanupPrompt:   "MULTI CLEANUP",
		logger:          logger,
	})
	model := &scriptedModel{steps: []scriptedStep{
		{
			reasoning: reasoningCanary,
			toolCalls: []llms.ToolCall{
				toolCall("parallel_a", "call-a", `{"slot":"a"}`),
				toolCall("parallel_b", "call-b", `{"slot":"b"}`),
			},
			usage: map[string]any{"PromptTokens": 150, "CompletionTokens": 4, "TotalTokens": 154},
		},
		{
			toolCalls: []llms.ToolCall{toolCall("follow_c", "call-c", `{"slot":"c"}`)},
			usage:     map[string]any{"PromptTokens": 1500, "CompletionTokens": 2, "TotalTokens": 1502},
		},
		{
			content: finalMarker,
			usage:   map[string]any{"PromptTokens": 1100, "CompletionTokens": 3, "TotalTokens": 1103},
		},
	}}
	executor := &recordingExecutor{handler: func(_ context.Context, call llms.ToolCall) (any, error) {
		switch call.ID {
		case "call-a":
			return []byte(fixedWidth(resultAMarker, 1400)), nil
		case "call-b":
			return []byte(fixedWidth(resultBMarker, 1400)), nil
		case "call-c":
			return []byte(fixedWidth(resultCMarker, 1400)), nil
		default:
			return nil, fmt.Errorf("unexpected tool call %s", call.ID)
		}
	}}
	agent := newWorkingAgent(t, model, executor, appSession, logger)
	history := []llms.MessageContent{
		systemMessage(fixedWidth("MULTI-STATIC", 120)),
		humanMessage(fixedWidth("MULTI-TASK", 120)),
	}
	initial := cloneMessages(history)

	response, err := agent.Execute(t.Context(), &history, llms.WithTools([]llms.Tool{{
		Type: "function", Function: &llms.FunctionDefinition{Name: "parallel_a"},
	}}))
	require.NoError(t, err)
	require.NotNil(t, response)
	assert.Equal(t, finalMarker, response.Choices[0].Content)
	assert.Equal(t, 3, model.callsMade())
	requests := model.requestSnapshot()
	require.Len(t, requests, 3)
	archives := archiveTranscriptFiles(t, archiveDir)
	require.Len(t, archives, 1)
	archiveText := fileText(t, archives[0])
	assert.Contains(t, archiveText, resultAMarker)
	assert.Contains(t, archiveText, resultBMarker)
	assert.NotContains(t, archiveText, resultCMarker)
	assert.Contains(t, archiveText, `"slot":"a"`)
	assert.Contains(t, archiveText, `"slot":"b"`)
	assert.Contains(t, archiveText, "parallel_a")
	assert.Contains(t, archiveText, "parallel_b")
	assert.Contains(t, archiveText, reasoningCanary, "the complete archive preserves reasoning")
	assert.NotContains(t, archiveText, "MULTI-STATIC")
	assert.NotContains(t, archiveText, "MULTI-TASK")

	cleanup := summary.requestSnapshot()
	require.Len(t, cleanup, 1)
	assert.NotContains(t, cleanup[0].allText(), reasoningCanary, "cleanup input excludes reasoning")
	assert.Contains(t, cleanup[0].allText(), resultAMarker)
	assert.Contains(t, cleanup[0].allText(), resultBMarker)
	assert.NotContains(t, cleanup[0].allText(), resultCMarker)
	assert.Empty(t, cleanup[0].Tools)

	finalRequest := requests[2].messages
	summaryIndex := requireSummaryBeforeTail(t, finalRequest, archives[0], summaryMarker, "")
	require.Less(t, summaryIndex+1, len(finalRequest))
	firstTailCall, ok := finalRequest[summaryIndex+1].Parts[0].(llms.ToolCall)
	require.True(t, ok)
	assert.Equal(t, "call-c", firstTailCall.ID)
	live := historyText(finalRequest)
	assert.NotContains(t, live, resultAMarker)
	assert.NotContains(t, live, resultBMarker)
	assert.NotContains(t, live, reasoningCanary)
	assert.Contains(t, live, resultCMarker)
	assert.Equal(t, 1, strings.Count(live, resultCMarker))
	assert.True(t, messagesEqual(initial[0], finalRequest[0]))
	assert.True(t, messagesEqual(initial[1], finalRequest[1]))
	assertToolProtocolComplete(t, finalRequest)
	require.NotEmpty(t, history)
	lastHistory := history[len(history)-1]
	assert.Equal(t, llms.ChatMessageTypeAI, lastHistory.Role)
	assert.Contains(t, messageText(lastHistory), finalMarker)
	assert.Equal(t, 1, strings.Count(historyText(history), finalMarker),
		"the final answer must be appended to caller history exactly once")

	for _, effect := range executor.effectsSnapshot() {
		if effect.ID == "call-a" || effect.ID == "call-b" || effect.ID == "call-c" {
			continue
		}
		t.Fatalf("unexpected tool effect %v", effect)
	}
	assert.Len(t, executor.effectsSnapshot(), 3)
	totals := totalsEntries(logs)
	require.Len(t, totals, 1)
	fields := totals[0].ContextMap()
	assert.Equal(t, int64(1), fields["attempts"])
	assert.Equal(t, int64(1), fields["effective_attempts"])
	assert.Empty(t, fields["terminal_reason"])
	assert.Empty(t, runningDoer.requestSnapshot())
}

func assertToolProtocolComplete(t *testing.T, messages []llms.MessageContent) {
	t.Helper()
	for i := 0; i < len(messages); {
		message := messages[i]
		if message.Role == llms.ChatMessageTypeTool {
			t.Fatalf("orphan tool response at index %d", i)
		}
		expected := make(map[string]bool)
		for _, part := range message.Parts {
			if call, ok := part.(llms.ToolCall); ok {
				expected[call.ID] = true
			}
		}
		if len(expected) == 0 {
			i++
			continue
		}
		seen := make(map[string]bool)
		next := i + 1
		for ; next < len(messages) && messages[next].Role == llms.ChatMessageTypeTool; next++ {
			for _, part := range messages[next].Parts {
				response, ok := part.(llms.ToolCallResponse)
				if !ok {
					continue
				}
				if !expected[response.ToolCallID] {
					t.Fatalf("tool response %s at index %d does not match assistant call", response.ToolCallID, next)
				}
				if seen[response.ToolCallID] {
					t.Fatalf("duplicate tool response for %s", response.ToolCallID)
				}
				seen[response.ToolCallID] = true
			}
		}
		require.Equal(t, len(expected), len(seen), "every assistant call must have exactly one response")
		i = next
	}
}

func TestRegression_ForkProtectedPrefixWithPinnedFirstHuman(t *testing.T) {
	const (
		mainSystem       = "FORK-REGRESSION-MAIN-SYSTEM"
		pinnedFirst      = "FORK-REGRESSION-PINNED-FIRST-HUMAN"
		inheritedOld     = "FORK-REGRESSION-INHERITED-OLD"
		inheritedTail    = "FORK-REGRESSION-INHERITED-TAIL"
		inheritedSummary = "FORK-REGRESSION-INHERITED-SUMMARY"
		workingSummary1  = "FORK-REGRESSION-WORKING-SUMMARY-1"
		workingSummary2  = "FORK-REGRESSION-WORKING-SUMMARY-2"
		agentSystem      = "FORK-REGRESSION-AGENT-SYSTEM"
		skillSystem      = "FORK-REGRESSION-SKILL"
		taskPrompt       = "FORK-REGRESSION-TASK"
		result1Marker    = "FORK-REGRESSION-RESULT-ONE"
		result2Marker    = "FORK-REGRESSION-RESULT-TWO"
		result3Marker    = "FORK-REGRESSION-RESULT-THREE"
		finalMarker      = "FORK-REGRESSION-FINAL"
	)
	archiveDir := t.TempDir()
	registry := &core.BackendRegistry{}
	pool := newPool(t, 1)
	logger, logs := observedLogger()
	summary := &summaryDoer{steps: []summaryStep{
		{content: inheritedSummary, usage: &wireUsage{PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12}},
		{content: workingSummary1, usage: &wireUsage{PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12}},
		{content: workingSummary2, usage: &wireUsage{PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12}},
	}}
	registerOfflineBackend(t, registry, "fork-reg-summary", models.ModelPurposeSummarization, 50000, 500, true, summary)
	runningDoer := &summaryDoer{}
	workingBackend := registerOfflineBackend(t, registry, "fork-reg-working", models.ModelPurposeAgent, 4000, 0, true, runningDoer)
	protectedStatic := []llms.MessageContent{systemMessage(fixedWidth(mainSystem, 160))}
	pinned := humanMessage(fixedWidth(pinnedFirst, 180))
	inherited := []llms.MessageContent{
		humanMessage(fixedWidth(inheritedOld, 1600)),
		assistantMessage(fixedWidth(inheritedTail, 1600)),
	}
	protectedTask := []llms.MessageContent{
		systemMessage(fixedWidth(agentSystem, 140)),
		systemMessage(fixedWidth(skillSystem, 140)),
		humanMessage(fixedWidth(taskPrompt, 160)),
	}
	initial := make([]llms.MessageContent, 0, 7)
	initial = append(initial, protectedStatic...)
	initial = append(initial, pinned)
	initial = append(initial, inherited...)
	initial = append(initial, protectedTask...)
	layout := sessioncompact.NewForkLayout(sessioncompact.ForkCounts{
		ProtectedStatic:       len(protectedStatic),
		ProtectedPinnedMemory: 1,
		EligibleInherited:     len(inherited),
		ProtectedTask:         len(protectedTask),
	})
	appSession := newApplicationSession(t, sessionFixtureParams{
		t:              t,
		registry:       registry,
		pool:           pool,
		working:        workingBackend,
		workingName:    "fork-reg-working",
		contextTokens:  4000,
		generationResv: 300,
		targetRatio:    0.2,
		triggerRatio:   0.3,
		archiveDir:     archiveDir,
		identity:       "fork-regression",
		chatID:         9012,
		layout:         layout,
		cleanupPrompt:  "FORK REGRESSION CLEANUP",
		logger:         logger,
	})
	tools := []llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{Name: "read_text_file"}}}
	model := &scriptedModel{steps: []scriptedStep{
		{
			toolCalls: []llms.ToolCall{toolCall("read_text_file", "fork-r1", `{"round":1}`)},
			usage:     map[string]any{"PromptTokens": 600, "CompletionTokens": 3, "TotalTokens": 603},
		},
		{
			toolCalls: []llms.ToolCall{toolCall("read_text_file", "fork-r2", `{"round":2}`)},
			usage:     map[string]any{"PromptTokens": 1700, "CompletionTokens": 3, "TotalTokens": 1703},
		},
		{
			toolCalls: []llms.ToolCall{toolCall("read_text_file", "fork-r3", `{"round":3}`)},
			usage:     map[string]any{"PromptTokens": 1900, "CompletionTokens": 3, "TotalTokens": 1903},
		},
		{
			content: finalMarker,
			usage:   map[string]any{"PromptTokens": 1400, "CompletionTokens": 4, "TotalTokens": 1404},
		},
	}}
	executor := &recordingExecutor{handler: func(_ context.Context, call llms.ToolCall) (any, error) {
		switch call.ID {
		case "fork-r1":
			return []byte(fixedWidth(result1Marker, 2200)), nil
		case "fork-r2":
			return []byte(fixedWidth(result2Marker, 2200)), nil
		case "fork-r3":
			return []byte(fixedWidth(result3Marker, 1400)), nil
		default:
			return nil, fmt.Errorf("unexpected tool call %s", call.ID)
		}
	}}
	agent := newWorkingAgent(t, model, executor, appSession, logger)
	history := cloneMessages(initial)
	response, err := agent.Execute(t.Context(), &history, llms.WithTools(tools))
	require.NoError(t, err)
	require.NotNil(t, response)
	require.NotEmpty(t, response.Choices)
	assert.Equal(t, finalMarker, response.Choices[0].Content)
	assert.Equal(t, 4, model.callsMade(), "three tool rounds and one final response")
	requests := model.requestSnapshot()
	require.Len(t, requests, 4)

	archives := archiveTranscriptFiles(t, archiveDir)
	require.Len(t, archives, 3, "inherited archive and two working-region midpoint cuts")
	inheritedArchive := archives[0]
	workingArchive1 := archives[1]
	workingArchive2 := archives[2]
	inheritedText := fileText(t, inheritedArchive)
	assert.Contains(t, inheritedText, inheritedOld)
	assert.Contains(t, inheritedText, inheritedTail)
	assert.NotContains(t, inheritedText, pinnedFirst)
	assert.NotContains(t, inheritedText, mainSystem)
	assert.NotContains(t, inheritedText, agentSystem)
	assert.NotContains(t, inheritedText, skillSystem)
	assert.NotContains(t, inheritedText, taskPrompt)
	assert.NotContains(t, inheritedText, result1Marker)
	workingText1 := fileText(t, workingArchive1)
	assert.Contains(t, workingText1, result1Marker)
	assert.Contains(t, workingText1, `"round":1`)
	assert.NotContains(t, workingText1, result2Marker)
	assert.NotContains(t, workingText1, result3Marker)
	assert.NotContains(t, workingText1, pinnedFirst)
	assert.NotContains(t, workingText1, taskPrompt)
	workingText2 := fileText(t, workingArchive2)
	assert.Contains(t, workingText2, workingSummary1)
	assert.Contains(t, workingText2, workingArchive1, "previous archive reference survives in the next archive")
	assert.Contains(t, workingText2, result2Marker)
	assert.Contains(t, workingText2, `"round":2`)
	assert.NotContains(t, workingText2, result3Marker)
	assert.NotContains(t, workingText2, workingSummary2)
	assert.NotContains(t, workingText2, pinnedFirst)
	assert.NotContains(t, workingText2, taskPrompt)

	for _, request := range requests {
		assertForkProtectedPrefix(t, request.messages, protectedStatic, pinned, nil, protectedTask)
	}
	firstRequest := requests[0].messages
	inheritedSummaryIndex := requireSummaryBeforeTail(t, firstRequest, inheritedArchive, inheritedSummary, agentSystem)
	assert.Equal(t, len(protectedStatic)+1, inheritedSummaryIndex,
		"empty inherited tail makes the summary the last inherited-region message")

	midRequest := requests[2].messages
	midSummaryIndex := requireSummaryBeforeTail(t, midRequest, workingArchive1, workingSummary1, "")
	require.Less(t, midSummaryIndex+1, len(midRequest))
	midTailCall, ok := midRequest[midSummaryIndex+1].Parts[0].(llms.ToolCall)
	require.True(t, ok)
	assert.Equal(t, "fork-r2", midTailCall.ID)
	require.Less(t, midSummaryIndex+2, len(midRequest))
	assert.Contains(t, historyText(midRequest[midSummaryIndex+2:midSummaryIndex+3]), result2Marker)
	assert.NotContains(t, historyText(midRequest), result1Marker)
	assert.NotContains(t, historyText(midRequest), workingSummary2)

	finalRequest := requests[3].messages
	finalInheritedIndex := requireSummaryBeforeTail(t, finalRequest, inheritedArchive, inheritedSummary, agentSystem)
	assert.Equal(t, inheritedSummaryIndex, finalInheritedIndex)
	finalWorkingIndex := requireSummaryBeforeTail(t, finalRequest, workingArchive2, workingSummary2, "")
	require.Less(t, finalWorkingIndex+1, len(finalRequest))
	finalTailCall, ok := finalRequest[finalWorkingIndex+1].Parts[0].(llms.ToolCall)
	require.True(t, ok)
	assert.Equal(t, "fork-r3", finalTailCall.ID)
	require.Less(t, finalWorkingIndex+2, len(finalRequest))
	assert.Contains(t, historyText(finalRequest[finalWorkingIndex+2:finalWorkingIndex+3]), result3Marker)
	assert.Equal(t, 1, strings.Count(historyText(finalRequest), inheritedSummary))
	assert.Equal(t, 1, strings.Count(historyText(finalRequest), workingSummary2))
	assert.NotContains(t, historyText(finalRequest), workingSummary1)
	assert.NotContains(t, historyText(finalRequest), result1Marker)
	assert.NotContains(t, historyText(finalRequest), result2Marker)
	assert.NotContains(t, historyText(finalRequest), inheritedOld)
	assert.NotContains(t, historyText(finalRequest), inheritedTail)
	assert.Contains(t, historyText(finalRequest), result3Marker)

	summaryRequests := summary.requestSnapshot()
	require.Len(t, summaryRequests, 3)
	for _, request := range summaryRequests {
		assert.Empty(t, request.Tools)
		require.Len(t, request.Messages, 2)
		assert.Equal(t, "FORK REGRESSION CLEANUP", request.messageTexts()[0])
		assert.Contains(t, request.messageTexts()[1], "BEGIN TRANSCRIPT DATA")
	}
	assert.Contains(t, summaryRequests[0].allText(), inheritedOld)
	assert.NotContains(t, summaryRequests[0].allText(), pinnedFirst)
	assert.NotContains(t, summaryRequests[0].allText(), taskPrompt)
	assert.Contains(t, summaryRequests[1].allText(), result1Marker)
	assert.NotContains(t, summaryRequests[1].allText(), result2Marker)
	assert.NotContains(t, summaryRequests[1].allText(), taskPrompt)
	assert.Contains(t, summaryRequests[2].allText(), workingSummary1)
	assert.Contains(t, summaryRequests[2].allText(), result2Marker)
	assert.NotContains(t, summaryRequests[2].allText(), result3Marker)
	assert.NotContains(t, summaryRequests[2].allText(), taskPrompt)
	assert.Empty(t, runningDoer.requestSnapshot())

	effects := executor.effectsSnapshot()
	require.Len(t, effects, 3)
	assert.Equal(t, "fork-r1", effects[0].ID)
	assert.Equal(t, "fork-r2", effects[1].ID)
	assert.Equal(t, "fork-r3", effects[2].ID)

	require.NotEmpty(t, history)
	lastHistory := history[len(history)-1]
	assert.Equal(t, llms.ChatMessageTypeAI, lastHistory.Role)
	assert.Contains(t, messageText(lastHistory), finalMarker)
	assert.Equal(t, 1, strings.Count(historyText(history), finalMarker))
	totals := totalsEntries(logs)
	require.Len(t, totals, 1)
	fields := totals[0].ContextMap()
	assert.Equal(t, int64(3), fields["attempts"])
	assert.Equal(t, int64(3), fields["effective_attempts"])
	assert.Equal(t, int64(3), fields["summary_calls"])
	assert.Equal(t, int64(30), fields["summary_prompt_tokens"])
	assert.Equal(t, int64(6), fields["summary_completion_tokens"])
	assert.Equal(t, int64(36), fields["summary_total_tokens"])
	assert.Empty(t, fields["terminal_reason"])
	assert.False(t, logsContainCanaries(logs, mainSystem, pinnedFirst, inheritedOld, inheritedTail,
		workingSummary1, workingSummary2, agentSystem, skillSystem, taskPrompt,
		result1Marker, result2Marker, result3Marker, finalMarker))
	requireNoTempFiles(t, archiveDir)
}

func TestRegression_FirstCallOversizedForkAndMandatoryContent(t *testing.T) {
	t.Run("cold-start exception dispatches one oversized fork request", func(t *testing.T) {
		const finalMarker = "COLD-START-FINAL"
		archiveDir := t.TempDir()
		registry := &core.BackendRegistry{}
		pool := newPool(t, 1)
		logger, logs := observedLogger()
		workingBackend := registerOfflineBackend(t, registry, "cold-working", models.ModelPurposeAgent, 1000, 0, true, &summaryDoer{})
		initial := []llms.MessageContent{
			systemMessage(fixedWidth("COLD-STATIC", 1200)),
			humanMessage(fixedWidth("COLD-PINNED", 100)),
			humanMessage(fixedWidth("COLD-TASK", 100)),
		}
		layout := sessioncompact.NewForkLayout(sessioncompact.ForkCounts{
			ProtectedStatic:       1,
			ProtectedPinnedMemory: 1,
			ProtectedTask:         1,
		})
		appSession := newApplicationSession(t, sessionFixtureParams{
			t:              t,
			registry:       registry,
			pool:           pool,
			working:        workingBackend,
			workingName:    "cold-working",
			contextTokens:  1000,
			generationResv: 200,
			targetRatio:    0.2,
			triggerRatio:   0.3,
			archiveDir:     archiveDir,
			identity:       "cold-fork",
			chatID:         9013,
			layout:         layout,
			cleanupPrompt:  "COLD CLEANUP",
			logger:         logger,
		})
		model := &scriptedModel{steps: []scriptedStep{{
			content: finalMarker,
			usage:   map[string]any{"PromptTokens": 500, "CompletionTokens": 2, "TotalTokens": 502},
		}}}
		agent := newWorkingAgent(t, model, &recordingExecutor{}, appSession, logger)
		history := cloneMessages(initial)
		response, err := agent.Execute(t.Context(), &history)
		require.NoError(t, err)
		require.NotNil(t, response)
		assert.Equal(t, finalMarker, response.Choices[0].Content)
		assert.Equal(t, 1, model.callsMade(), "cold-start exception permits exactly one working request")
		requests := model.requestSnapshot()
		require.Len(t, requests, 1)
		for i := range initial {
			assert.True(t, messagesEqual(initial[i], requests[0].messages[i]))
		}
		assert.Empty(t, archiveTranscriptFiles(t, archiveDir))
		attemptResults := logs.FilterMessage("session compaction attempt result").All()
		require.Len(t, attemptResults, 1)
		attemptFields := attemptResults[0].ContextMap()
		assert.Equal(t, "no_candidate", attemptFields["attempt_outcome"])
		assert.Equal(t, "cold_start_fallback", attemptFields["reason"])
		beforeSafe, ok := attemptFields["before_safe_tokens"].(int64)
		require.True(t, ok, "before_safe_tokens must be logged as int64")
		beforeCentral, ok := attemptFields["before_central_tokens"].(float64)
		require.True(t, ok, "before_central_tokens must be logged as float64")
		assert.Greater(t, beforeSafe, int64(800), "safe estimate must exceed the 800-token input limit")
		assert.LessOrEqual(t, beforeCentral, float64(800), "central estimate must fit the 800-token input limit")
		totals := totalsEntries(logs)
		require.Len(t, totals, 1)
		assert.Equal(t, int64(1), totals[0].ContextMap()["attempts"])
		assert.Equal(t, int64(0), totals[0].ContextMap()["deferred_attempts"])
		assert.Empty(t, totals[0].ContextMap()["terminal_reason"])
	})

	t.Run("mandatory protected fork content over limit terminates before generation", func(t *testing.T) {
		archiveDir := t.TempDir()
		registry := &core.BackendRegistry{}
		pool := newPool(t, 1)
		logger, logs := observedLogger()
		workingBackend := registerOfflineBackend(t, registry, "mandatory-working", models.ModelPurposeAgent, 1000, 0, true, &summaryDoer{})
		const protectedCanary = "MANDATORY-PROTECTED-CANARY"
		initial := []llms.MessageContent{
			systemMessage(fixedWidth(protectedCanary, 2500)),
			humanMessage(fixedWidth("MANDATORY-TASK", 100)),
		}
		layout := sessioncompact.NewForkLayout(sessioncompact.ForkCounts{
			ProtectedStatic: 1,
			ProtectedTask:   1,
		})
		appSession := newApplicationSession(t, sessionFixtureParams{
			t:              t,
			registry:       registry,
			pool:           pool,
			working:        workingBackend,
			workingName:    "mandatory-working",
			contextTokens:  1000,
			generationResv: 200,
			targetRatio:    0.2,
			triggerRatio:   0.3,
			archiveDir:     archiveDir,
			identity:       "mandatory-fork",
			chatID:         9014,
			layout:         layout,
			cleanupPrompt:  "MANDATORY CLEANUP",
			logger:         logger,
		})
		model := &scriptedModel{steps: []scriptedStep{{content: "MUST-NOT-GENERATE"}}}
		agent := newWorkingAgent(t, model, &recordingExecutor{}, appSession, logger)
		history := cloneMessages(initial)
		response, err := agent.Execute(t.Context(), &history)
		require.Error(t, err)
		assert.Nil(t, response)
		assert.ErrorIs(t, err, lightweight.ErrMandatoryBudgetExceeded)
		assert.False(t, errors.Is(err, lightweight.ErrCompactionStorm))
		assert.NotContains(t, err.Error(), protectedCanary)
		assert.Zero(t, model.callsMade(), "terminal budget failure stops before any model generation")
		assert.Empty(t, archiveTranscriptFiles(t, archiveDir))
		totals := totalsEntries(logs)
		require.Len(t, totals, 1)
		fields := totals[0].ContextMap()
		assert.Equal(t, int64(1), fields["attempts"])
		assert.Equal(t, "mandatory_budget", fields["terminal_reason"])
		assert.Equal(t, int64(0), fields["effective_attempts"])
		assert.Equal(t, int64(0), fields["ineffective_attempts"])
	})
}

func TestRegression_AllUsageMissingRunKeepsEstimatorUnknownAndProgresses(t *testing.T) {
	const (
		result1Marker = "NO-USAGE-RESULT-ONE"
		result2Marker = "NO-USAGE-RESULT-TWO"
		summaryMarker = "NO-USAGE-SUMMARY"
		finalMarker   = "NO-USAGE-FINAL"
	)
	archiveDir := t.TempDir()
	registry := &core.BackendRegistry{}
	pool := newPool(t, 1)
	logger, logs := observedLogger()
	summary := &summaryDoer{steps: []summaryStep{{content: summaryMarker}}}
	registerOfflineBackend(t, registry, "no-usage-summary", models.ModelPurposeSummarization, 50000, 500, true, summary)
	workingBackend := registerOfflineBackend(t, registry, "no-usage-working", models.ModelPurposeAgent, 6000, 0, true, &summaryDoer{})
	appSession := newApplicationSession(t, sessionFixtureParams{
		t:              t,
		registry:       registry,
		pool:           pool,
		working:        workingBackend,
		workingName:    "no-usage-working",
		contextTokens:  6000,
		generationResv: 500,
		archiveDir:     archiveDir,
		identity:       "no-usage",
		chatID:         9015,
		layout:         sessioncompact.NewMinimalLayout(2),
		cleanupPrompt:  "NO USAGE CLEANUP",
		logger:         logger,
	})
	model := &scriptedModel{steps: []scriptedStep{
		{toolCalls: []llms.ToolCall{toolCall("read_text_file", "r1", `{"step":1}`)}},
		{toolCalls: []llms.ToolCall{toolCall("read_text_file", "r2", `{"step":2}`)}},
		{content: finalMarker},
	}}
	executor := &recordingExecutor{handler: func(_ context.Context, call llms.ToolCall) (any, error) {
		if call.ID == "r1" {
			return []byte(fixedWidth(result1Marker, 2200)), nil
		}
		return []byte(fixedWidth(result2Marker, 2200)), nil
	}}
	agent := newWorkingAgent(t, model, executor, appSession, logger)
	history := []llms.MessageContent{
		systemMessage(fixedWidth("NO-USAGE-STATIC", 120)),
		humanMessage(fixedWidth("NO-USAGE-TASK", 120)),
	}
	response, err := agent.Execute(t.Context(), &history)
	require.NoError(t, err)
	require.NotNil(t, response)
	assert.Equal(t, finalMarker, response.Choices[0].Content)
	assert.Equal(t, 3, model.callsMade())
	archives := archiveTranscriptFiles(t, archiveDir)
	require.Len(t, archives, 1)
	assert.Contains(t, fileText(t, archives[0]), result1Marker)
	requests := model.requestSnapshot()
	require.Len(t, requests, 3)
	finalRequest := requests[2].messages
	summaryIndex := requireSummaryBeforeTail(t, finalRequest, archives[0], summaryMarker, "")
	require.Less(t, summaryIndex+1, len(finalRequest))
	secondCall, ok := finalRequest[summaryIndex+1].Parts[0].(llms.ToolCall)
	require.True(t, ok)
	assert.Equal(t, "r2", secondCall.ID)
	assert.NotContains(t, historyText(finalRequest), result1Marker)
	assert.Contains(t, historyText(finalRequest), result2Marker)

	observations := logs.FilterMessage("session compaction observation").All()
	require.Len(t, observations, 3)
	for _, entry := range observations {
		fields := entry.ContextMap()
		assert.Equal(t, "missing", fields["outcome"])
		assert.Equal(t, "usage_missing", fields["sample_reason"])
		assert.Equal(t, false, fields["pre_has_anchor"])
		assert.Equal(t, int64(0), fields["actual_prompt_tokens"])
	}
	totals := totalsEntries(logs)
	require.Len(t, totals, 1)
	fields := totals[0].ContextMap()
	assert.Equal(t, int64(1), fields["attempts"])
	assert.Equal(t, int64(1), fields["effective_attempts"])
	assert.Empty(t, fields["terminal_reason"])
	assert.Equal(t, int64(1), fields["summary_calls"])
	assert.Equal(t, "missing", fields["summary_prompt_status"])
	assert.Equal(t, "missing", fields["summary_completion_status"])
	assert.Equal(t, "missing", fields["summary_total_status"])
}
