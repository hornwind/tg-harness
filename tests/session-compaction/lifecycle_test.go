package sessioncompaction

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

func TestLifecycle_RepeatedToolBatchesCompactionFallbackAndFinalAnswer(t *testing.T) {
	const (
		cleanupPrompt = "OFFLINE CUSTOM CLEANUP PROMPT"
		staticMarker  = "STATIC-SYSTEM-MARKER"
		taskMarker    = "ORIGINAL-TASK-MARKER"
		result1Marker = "RESULT-ONE-MARKER"
		result2Marker = "RESULT-TWO-MARKER"
		result3Marker = "RESULT-THREE-MARKER"
		finalMarker   = "LIFECYCLE-FINAL-ANSWER"
	)
	tools := []llms.Tool{{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        "read_text_file",
			Description: "offline read fixture",
			Parameters:  map[string]any{"type": "object"},
		},
	}}
	archiveDir := t.TempDir()
	registry := &core.BackendRegistry{}
	pool := newPool(t, 2)
	logger, logs := observedLogger()

	failingThenSucceeding := &summaryDoer{steps: []summaryStep{
		{status: 500},
		{content: "CONFIGURED-SUMMARY-2", usage: &wireUsage{PromptTokens: 20, CompletionTokens: 5, TotalTokens: 25}},
		{content: "CONFIGURED-SUMMARY-3", usage: &wireUsage{PromptTokens: 20, CompletionTokens: 5, TotalTokens: 25}},
	}}
	registerOfflineBackend(t, registry, "summarizer", models.ModelPurposeSummarization, 50000, 500, true, failingThenSucceeding)
	runningDoer := &summaryDoer{steps: []summaryStep{{
		content: "RUNNING-FALLBACK-SUMMARY",
		usage:   &wireUsage{PromptTokens: 12, CompletionTokens: 3, TotalTokens: 15},
	}}}
	workingBackend := registerOfflineBackend(t, registry, "working", models.ModelPurposeAgent, 6000, 0, true, runningDoer)

	initial := []llms.MessageContent{
		systemMessage(fixedWidth(staticMarker, 120)),
		humanMessage(fixedWidth(taskMarker, 120)),
		humanMessage(fixedWidth("OLD-MESSAGE-ONE-", 1000)),
		assistantMessage(fixedWidth("OLD-MESSAGE-TWO-", 1000)),
	}
	layout := sessioncompact.NewMinimalLayout(2)
	appSession := newApplicationSession(t, sessionFixtureParams{
		t:              t,
		registry:       registry,
		pool:           pool,
		working:        workingBackend,
		workingName:    "working",
		contextTokens:  6000,
		generationResv: 500,
		archiveDir:     archiveDir,
		identity:       "lifecycle",
		chatID:         9001,
		layout:         layout,
		tools:          tools,
		cleanupPrompt:  cleanupPrompt,
		logger:         logger,
	})

	model := &scriptedModel{steps: []scriptedStep{
		{
			toolCalls: []llms.ToolCall{toolCall("read_text_file", "r1", `{"step":1}`)},
			usage:     map[string]any{"PromptTokens": 500, "CompletionTokens": 4, "TotalTokens": 504},
		},
		{
			toolCalls: []llms.ToolCall{toolCall("read_text_file", "r2", `{"step":2}`)},
			usage:     map[string]any{"PromptTokens": 1600, "CompletionTokens": 4, "TotalTokens": 1604},
		},
		{
			toolCalls: []llms.ToolCall{toolCall("read_text_file", "r3", `{"step":3}`)},
			usage:     map[string]any{"PromptTokens": 1900, "CompletionTokens": 4, "TotalTokens": 1904},
		},
		{
			content: finalMarker,
			usage:   map[string]any{"PromptTokens": 2600, "CompletionTokens": 6, "TotalTokens": 2606},
		},
	}}
	executor := &recordingExecutor{handler: func(_ context.Context, call llms.ToolCall) (any, error) {
		switch call.ID {
		case "r1":
			return []byte(fixedWidth(result1Marker, 2200)), nil
		case "r2":
			return []byte(fixedWidth(result2Marker, 2200)), nil
		case "r3":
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

	require.Len(t, requests[0].messages, 3, "initial preflight compacts old working history before the first model call")
	assert.True(t, messagesEqual(initial[0], requests[0].messages[0]), "protected system prefix must remain byte-identical")
	assert.True(t, messagesEqual(initial[1], requests[0].messages[1]), "protected task must remain byte-identical")

	finalRequest := requests[3].messages
	require.GreaterOrEqual(t, len(finalRequest), 3)
	assert.True(t, messagesEqual(initial[0], finalRequest[0]))
	assert.True(t, messagesEqual(initial[1], finalRequest[1]))
	assert.NotEmpty(t, requests[0].options.Tools, "working request retains its effective tool declarations")
	assert.NotContains(t, historyText(finalRequest), result1Marker)
	assert.NotContains(t, historyText(finalRequest), result2Marker)
	assert.Contains(t, historyText(finalRequest), result3Marker)
	assert.Contains(t, historyText(finalRequest), "CONFIGURED-SUMMARY-3")
	assert.NotContains(t, historyText(finalRequest), "CONFIGURED-SUMMARY-2")

	archives := archiveTranscriptFiles(t, archiveDir)
	require.Len(t, archives, 3)
	for _, path := range archives {
		info, statErr := os.Stat(path)
		require.NoError(t, statErr)
		assert.Equal(t, os.FileMode(0o600), info.Mode().Perm())
	}
	assert.Contains(t, fileText(t, archives[0]), "OLD-MESSAGE-ONE-")
	assert.Contains(t, fileText(t, archives[0]), "OLD-MESSAGE-TWO-")
	assert.NotContains(t, fileText(t, archives[0]), staticMarker)
	assert.NotContains(t, fileText(t, archives[0]), taskMarker)
	assert.Contains(t, fileText(t, archives[1]), result1Marker)
	assert.Contains(t, fileText(t, archives[1]), "RUNNING-FALLBACK-SUMMARY")
	assert.NotContains(t, fileText(t, archives[1]), result2Marker)
	assert.Contains(t, fileText(t, archives[2]), result2Marker)
	assert.Contains(t, fileText(t, archives[2]), "CONFIGURED-SUMMARY-2")
	assert.NotContains(t, fileText(t, archives[2]), result3Marker)
	assert.Contains(t, fileText(t, archives[2]), archives[1], "the previous summary reference survives inside the next archive")

	firstRequestSummaryIndex := requireSummaryBeforeTail(
		t, requests[0].messages, archives[0], "RUNNING-FALLBACK-SUMMARY", "")

	// The rebuilt region after the first tool round carries the second
	// archive and configured summary immediately before the retained r2 batch.
	secondRequest := requests[2].messages
	secondSummaryIndex := requireSummaryBeforeTail(t, secondRequest, archives[1], "CONFIGURED-SUMMARY-2", "")
	require.Less(t, secondSummaryIndex+1, len(secondRequest))
	secondTailCall, ok := secondRequest[secondSummaryIndex+1].Parts[0].(llms.ToolCall)
	require.True(t, ok)
	assert.Equal(t, "r2", secondTailCall.ID)
	require.Less(t, secondSummaryIndex+2, len(secondRequest))
	assert.Contains(t, messageText(secondRequest[secondSummaryIndex+2]), result2Marker)
	assert.NotContains(t, historyText(secondRequest), result1Marker)
	assert.Contains(t, historyText(secondRequest), result2Marker)

	// Final rebuilt working region: one user-role summary carrying exactly
	// one archive reference directly before the first retained tool message.
	workingSummaryIndex := requireSummaryBeforeTail(t, finalRequest, archives[2], "CONFIGURED-SUMMARY-3", "")
	assert.Equal(t, firstRequestSummaryIndex, workingSummaryIndex)
	require.GreaterOrEqual(t, workingSummaryIndex, 2)
	summaryMessage := finalRequest[workingSummaryIndex]
	summaryText := messageText(summaryMessage)
	assert.Equal(t, 1, strings.Count(summaryText, archives[2]))
	assert.NotContains(t, summaryText, result1Marker)
	assert.NotContains(t, summaryText, result2Marker)
	require.Less(t, workingSummaryIndex+1, len(finalRequest))
	firstTail := finalRequest[workingSummaryIndex+1]
	assert.Equal(t, llms.ChatMessageTypeAI, firstTail.Role)
	require.NotEmpty(t, firstTail.Parts)
	callPart, ok := firstTail.Parts[0].(llms.ToolCall)
	require.True(t, ok)
	assert.Equal(t, "r3", callPart.ID)

	effects := executor.effectsSnapshot()
	require.Len(t, effects, 3)
	assert.Equal(t, []toolEffect{
		{ID: "r1", Name: "read_text_file", Args: `{"step":1}`},
		{ID: "r2", Name: "read_text_file", Args: `{"step":2}`},
		{ID: "r3", Name: "read_text_file", Args: `{"step":3}`},
	}, effects, "each tool call executes exactly once in order, without replay")

	summaryRequests := failingThenSucceeding.requestSnapshot()
	runningRequests := runningDoer.requestSnapshot()
	require.Len(t, summaryRequests, 3)
	require.Len(t, runningRequests, 1)
	for _, request := range append(summaryRequests, runningRequests...) {
		assert.Empty(t, request.Tools, "cleanup requests never advertise tools")
		require.Len(t, request.Messages, 2)
		assert.Equal(t, "system", request.Messages[0].Role)
		assert.Equal(t, cleanupPrompt, request.messageTexts()[0], "custom cleanup prompt is preserved byte-for-byte")
		assert.Equal(t, "user", request.Messages[1].Role)
		assert.Contains(t, request.messageTexts()[1], "BEGIN TRANSCRIPT DATA")
		assert.NotContains(t, request.allText(), staticMarker)
		assert.NotContains(t, request.allText(), taskMarker)
	}
	assert.Contains(t, summaryRequests[0].allText(), "OLD-MESSAGE-ONE-")
	assert.NotContains(t, summaryRequests[0].allText(), result1Marker)
	assert.Contains(t, summaryRequests[1].allText(), result1Marker)
	assert.NotContains(t, summaryRequests[1].allText(), result2Marker)
	assert.Contains(t, summaryRequests[2].allText(), result2Marker)
	assert.NotContains(t, summaryRequests[2].allText(), result3Marker)

	observations := logs.FilterMessage("session compaction observation").All()
	require.Len(t, observations, 4)
	wantPromptTokens := []int64{500, 1600, 1900, 2600}
	for i, entry := range observations {
		fields := entry.ContextMap()
		assert.Equal(t, wantPromptTokens[i], fields["actual_prompt_tokens"],
			"working usage must calibrate the estimator, not summary usage")
		assert.Equal(t, true, fields["sample_accepted"])
	}
	totals := totalsEntries(logs)
	require.Len(t, totals, 1, "one final totals report for the execution")
	fields := totals[0].ContextMap()
	assert.Equal(t, int64(3), fields["attempts"])
	assert.Equal(t, int64(3), fields["effective_attempts"])
	assert.Equal(t, int64(0), fields["ineffective_attempts"])
	assert.Equal(t, int64(4), fields["summary_calls"])
	assert.Equal(t, int64(1), fields["fallback_attempts"])
	assert.Equal(t, int64(52), fields["summary_prompt_tokens"])
	assert.Equal(t, int64(13), fields["summary_completion_tokens"])
	assert.Equal(t, int64(65), fields["summary_total_tokens"])
	assert.Equal(t, "partial", fields["summary_prompt_status"], "a failed attempt without usage exports partial status")
	assert.Equal(t, "partial", fields["summary_completion_status"])
	assert.Equal(t, "partial", fields["summary_total_status"])
	assert.Equal(t, "lifecycle", fields["session_id"])
	assert.False(t, logsContainCanaries(logs, staticMarker, taskMarker, result1Marker, result2Marker, result3Marker,
		"CONFIGURED-SUMMARY-2", "RUNNING-FALLBACK-SUMMARY", cleanupPrompt))
	requireNoTempFiles(t, archiveDir)
}

func logsContainCanaries(logs *observer.ObservedLogs, canaries ...string) bool {
	for _, entry := range logs.All() {
		if containsAny(entry.Message, canaries...) {
			return true
		}
		for _, field := range entry.Context {
			if containsAny(fmt.Sprint(field.Interface), canaries...) {
				return true
			}
		}
	}
	return false
}

func TestLifecycle_OffloadAndBoundedMCPRead(t *testing.T) {
	const (
		largeHead   = "OFFLOAD-HEAD-MARKER"
		largeMiddle = "OFFLOAD-MIDDLE-SECRET-CANARY"
		largeTail   = "OFFLOAD-TAIL-MARKER"
		finalAnswer = "OFFLOAD-FINAL-ANSWER"
	)
	largeContent := fmt.Sprintf(
		"%s%s%s%s%s",
		fixedWidth(largeHead, 900),
		strings.Repeat("a", 14000),
		largeMiddle,
		strings.Repeat("b", 14000),
		fixedWidth(largeTail, 900),
	)
	archiveDir := t.TempDir()
	registry := &core.BackendRegistry{}
	pool := newPool(t, 1)
	logger, logs := observedLogger()
	offloadSummary := &summaryDoer{steps: []summaryStep{{status: 500}}}
	registerOfflineBackend(t, registry, "summarizer", models.ModelPurposeSummarization, 50000, 500, true, offloadSummary)
	defaultDoer := &summaryDoer{steps: []summaryStep{{
		content: "OFFLOAD-DEFAULT-FALLBACK-SUMMARY",
		usage:   &wireUsage{PromptTokens: 11, CompletionTokens: 2, TotalTokens: 13},
	}}}
	// The indivisible preview exceeds the working backend's cleanup window.
	workingBackend := registerOfflineBackend(t, registry, "working", models.ModelPurposeAgent, 10000, 0, true, &summaryDoer{})
	registerOfflineBackend(t, registry, "default", models.ModelPurposeChat, 50000, 500, true, defaultDoer)
	tools := []llms.Tool{{Type: "function", Function: &llms.FunctionDefinition{Name: "read_large_file"}}}
	tools = append(tools, llms.Tool{Type: "function", Function: &llms.FunctionDefinition{Name: "mcp_filesystem_read_text_file"}})
	layout := sessioncompact.NewMinimalLayout(2)
	appSession := newApplicationSession(t, sessionFixtureParams{
		t:              t,
		registry:       registry,
		pool:           pool,
		working:        workingBackend,
		workingName:    "working",
		contextTokens:  10000,
		generationResv: 500,
		archiveDir:     archiveDir,
		identity:       "offload",
		chatID:         9002,
		layout:         layout,
		tools:          tools,
		cleanupPrompt:  "OFFLOAD CLEANUP PROMPT",
		logger:         logger,
	})
	initial := []llms.MessageContent{
		systemMessage(fixedWidth("OFFLOAD-STATIC", 120)),
		humanMessage(fixedWidth("OFFLOAD-TASK", 120)),
	}
	fragmentStart := 10000
	fragmentLength := 128
	model := &scriptedModel{steps: []scriptedStep{
		{
			toolCalls: []llms.ToolCall{toolCall("read_large_file", "big-1", `{"path":"big.txt"}`)},
			usage:     map[string]any{"PromptTokens": 120, "CompletionTokens": 2, "TotalTokens": 122},
		},
		{
			prepareTools: func(messages []llms.MessageContent) []llms.ToolCall {
				require.NotEmpty(t, messages)
				path := extractResultPathFromPreview(messageText(messages[len(messages)-1]))
				require.NotEmpty(t, path)
				return []llms.ToolCall{toolCall(
					"mcp_filesystem_read_text_file",
					"mcp-1",
					fmt.Sprintf(`{"path":%q,"offset":%d,"length":%d}`, path, fragmentStart, fragmentLength),
				)}
			},
			usage: map[string]any{"PromptTokens": 6000, "CompletionTokens": 2, "TotalTokens": 6002},
		},
		{
			content: finalAnswer,
			usage:   map[string]any{"PromptTokens": 400, "CompletionTokens": 3, "TotalTokens": 403},
		},
	}}
	executor := &recordingExecutor{handler: func(_ context.Context, call llms.ToolCall) (any, error) {
		switch call.ID {
		case "big-1":
			return []byte(largeContent), nil
		case "mcp-1":
			path := parseJSONStringField(call.FunctionCall.Arguments, "path")
			require.NotEmpty(t, path)
			offset, offsetOK := parseJSONIntField(call.FunctionCall.Arguments, "offset")
			require.True(t, offsetOK, "MCP read must carry an integer offset")
			length, lengthOK := parseJSONIntField(call.FunctionCall.Arguments, "length")
			require.True(t, lengthOK, "MCP read must carry an integer length")
			assert.Equal(t, fragmentStart, offset)
			assert.Equal(t, fragmentLength, length)
			require.GreaterOrEqual(t, offset, 0)
			require.Positive(t, length)
			data, readErr := os.ReadFile(path)
			require.NoError(t, readErr)
			require.LessOrEqual(t, offset+length, len(data))
			fragment := data[offset : offset+length]
			assert.Len(t, fragment, length)
			assert.Equal(t, largeContent[offset:offset+length], string(fragment))
			return fragment, nil
		default:
			return nil, fmt.Errorf("unexpected tool call %s", call.ID)
		}
	}}
	agent := newWorkingAgent(t, model, executor, appSession, logger)

	var history []llms.MessageContent
	history = cloneMessages(initial)
	response, err := agent.Execute(t.Context(), &history, llms.WithTools(tools))
	require.NoError(t, err)
	require.NotNil(t, response)
	require.NotEmpty(t, response.Choices)
	assert.Equal(t, finalAnswer, response.Choices[0].Content)
	assert.Equal(t, 3, model.callsMade())
	requests := model.requestSnapshot()
	require.Len(t, requests, 3)
	secondRequest := requests[1].messages
	require.Len(t, secondRequest, 4, "protected prefix, assistant call and offloaded preview")
	assert.NotContains(t, historyText(secondRequest), largeMiddle)
	previewMessage := secondRequest[3]
	previewText := messageText(previewMessage)
	assert.Contains(t, previewText, "PARTIAL TOOL RESULT PREVIEW")
	assert.Contains(t, previewText, largeHead)
	assert.Contains(t, previewText, largeTail)
	assert.NotContains(t, previewText, largeMiddle)
	resultPath := extractResultPathFromPreview(previewText)
	require.NotEmpty(t, resultPath)
	assert.True(t, filepath.IsAbs(resultPath))
	assert.True(t, strings.HasPrefix(resultPath, archiveDir))
	published, readErr := os.ReadFile(resultPath)
	require.NoError(t, readErr)
	assert.Equal(t, largeContent, string(published), "offload file holds the exact original bytes once")
	info, statErr := os.Stat(resultPath)
	require.NoError(t, statErr)
	assert.Equal(t, os.FileMode(0o600), info.Mode().Perm())

	thirdRequest := requests[2].messages
	archives := archiveTranscriptFiles(t, archiveDir)
	require.Len(t, archives, 1)
	summaryIndex := requireSummaryBeforeTail(t, thirdRequest, archives[0], "OFFLOAD-DEFAULT-FALLBACK-SUMMARY", "")
	require.Less(t, summaryIndex+1, len(thirdRequest))
	firstTailCall, ok := thirdRequest[summaryIndex+1].Parts[0].(llms.ToolCall)
	require.True(t, ok)
	assert.Equal(t, "mcp-1", firstTailCall.ID)
	assert.NotContains(t, historyText(thirdRequest), largeMiddle)
	assert.NotContains(t, historyText(thirdRequest), "PARTIAL TOOL RESULT PREVIEW",
		"the offloaded preview was archived and summarized before the final request")
	assert.Contains(t, historyText(thirdRequest), largeContent[fragmentStart:fragmentStart+fragmentLength])
	archiveText := fileText(t, archives[0])
	assert.Contains(t, archiveText, "PARTIAL TOOL RESULT PREVIEW")
	assert.Contains(t, archiveText, resultPath)
	assert.NotContains(t, archiveText, largeMiddle, "the archive records the preview reference, not the original body")
	effects := executor.effectsSnapshot()
	require.Len(t, effects, 2)
	assert.Equal(t, "big-1", effects[0].ID)
	assert.Equal(t, "mcp-1", effects[1].ID)
	assert.Contains(t, effects[1].Args, resultPath)
	configuredSummaryRequests := offloadSummary.requestSnapshot()
	require.Len(t, configuredSummaryRequests, 1, "the configured summarizer fails once before fallback")
	defaultSummaryRequests := defaultDoer.requestSnapshot()
	require.Len(t, defaultSummaryRequests, 1, "the default backend provides the successful fallback summary")
	allSummaryRequests := append(append([]capturedOpenAIRequest(nil), configuredSummaryRequests...), defaultSummaryRequests...)
	for _, summaryRequest := range allSummaryRequests {
		assert.Empty(t, summaryRequest.Tools)
		assert.Len(t, summaryRequest.Messages, 2)
		assert.Equal(t, "OFFLOAD CLEANUP PROMPT", summaryRequest.messageTexts()[0])
		assert.Contains(t, summaryRequest.allText(), "PARTIAL TOOL RESULT PREVIEW")
		assert.Contains(t, summaryRequest.allText(), resultPath)
		assert.NotContains(t, summaryRequest.allText(), largeMiddle)
	}
	files := archiveFiles(t, archiveDir)
	require.Len(t, files, 2, "one preview archive and one full result file, with no repeated spill")
	requireNoTempFiles(t, archiveDir)
	assert.False(t, logsContainCanaries(logs, largeHead, largeMiddle, largeTail, finalAnswer, "OFFLOAD-DEFAULT-FALLBACK-SUMMARY"))
	observations := logs.FilterMessage("session compaction observation").All()
	require.Len(t, observations, 3)
	wantWorkingTokens := []int64{120, 6000, 400}
	for i, entry := range observations {
		assert.Equal(t, wantWorkingTokens[i], entry.ContextMap()["actual_prompt_tokens"])
	}
	totals := totalsEntries(logs)
	require.Len(t, totals, 1)
	fields := totals[0].ContextMap()
	assert.Equal(t, int64(2), fields["attempts"])
	assert.Equal(t, int64(2), fields["effective_attempts"])
	assert.Equal(t, int64(1), fields["result_files"])
	assert.Equal(t, int64(2), fields["fallback_attempts"])
	assert.Equal(t, int64(2), fields["summary_calls"])
	assert.Equal(t, int64(11), fields["summary_prompt_tokens"])
	assert.Equal(t, int64(2), fields["summary_completion_tokens"])
	assert.Equal(t, int64(13), fields["summary_total_tokens"])
	assert.Equal(t, "partial", fields["summary_prompt_status"], "a failed attempt without usage exports partial status")
	assert.Equal(t, "partial", fields["summary_completion_status"])
	assert.Equal(t, "partial", fields["summary_total_status"])
}

func parseJSONStringField(raw, field string) string {
	var values map[string]any
	if err := json.Unmarshal([]byte(raw), &values); err != nil {
		return ""
	}
	value, _ := values[field].(string)
	return value
}

func parseJSONIntField(raw, field string) (int, bool) {
	var values map[string]any
	if err := json.Unmarshal([]byte(raw), &values); err != nil {
		return 0, false
	}
	value, ok := values[field].(float64)
	if !ok || value != float64(int(value)) {
		return 0, false
	}
	return int(value), true
}
