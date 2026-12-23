package sessioncompaction

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

const (
	stressToolRounds    = 256
	stressHiddenDensity = 0.42
)

type stressRequestRecord struct {
	hiddenTruthTokens int64
	oracleBytes       int64
	usagePresent      bool
}

type stressWorkingModel struct {
	mu       sync.Mutex
	calls    int
	requests []modelCallRecord
	records  []stressRequestRecord
}

func (m *stressWorkingModel) GenerateContent(
	ctx context.Context,
	messages []llms.MessageContent,
	options ...llms.CallOption,
) (*llms.ContentResponse, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	var holder llms.CallOptions
	for _, opt := range options {
		if opt != nil {
			opt(&holder)
		}
	}

	m.mu.Lock()
	index := m.calls
	m.calls++
	record := modelCallRecord{
		messages: cloneMessages(messages),
		options:  holder,
	}
	record.options.Tools = slices.Clone(holder.Tools)
	m.requests = append(m.requests, record)
	m.mu.Unlock()

	oracleBytes := stressHiddenRequestBytes(messages, holder.Tools)
	hiddenTokens := int64(math.Ceil(float64(oracleBytes) * stressHiddenDensity))
	if hiddenTokens < 1 {
		hiddenTokens = 1
	}
	usagePresent := index%5 != 4

	m.mu.Lock()
	m.records = append(m.records, stressRequestRecord{
		hiddenTruthTokens: hiddenTokens,
		oracleBytes:       oracleBytes,
		usagePresent:      usagePresent,
	})
	m.mu.Unlock()

	if index > stressToolRounds {
		return nil, fmt.Errorf("unexpected stress working call %d", index+1)
	}
	choice := &llms.ContentChoice{}
	if index < stressToolRounds {
		choice.ToolCalls = []llms.ToolCall{toolCall(
			"read_text_file",
			fmt.Sprintf("stress-%03d", index),
			fmt.Sprintf(`{"step":%d}`, index),
		)}
		if index%7 == 0 {
			choice.ReasoningContent = fmt.Sprintf("STRESS-REASONING-%03d", index)
		}
	} else {
		choice.Content = "STRESS-FINAL-ANSWER"
	}
	if usagePresent {
		choice.GenerationInfo = map[string]any{
			"PromptTokens":     hiddenTokens,
			"CompletionTokens": int64(3),
			"TotalTokens":      hiddenTokens + 3,
		}
	}
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{choice}}, nil
}

func (m *stressWorkingModel) Call(context.Context, string, ...llms.CallOption) (string, error) {
	return "", errors.New("scalar model call is not expected")
}

func (m *stressWorkingModel) snapshot() ([]modelCallRecord, []stressRequestRecord, int) {
	m.mu.Lock()
	defer m.mu.Unlock()
	requests := make([]modelCallRecord, len(m.requests))
	for i, record := range m.requests {
		requests[i] = modelCallRecord{
			messages: cloneMessages(record.messages),
			options:  record.options,
		}
		requests[i].options.Tools = slices.Clone(record.options.Tools)
	}
	return requests, slices.Clone(m.records), m.calls
}

// stressHiddenRequestBytes renders an independent synthetic oracle for the
// request bytes. It deliberately does not call the production planner or
// estimator: the hidden token truth is scoring data only, and it remains
// available on calls where the scripted provider usage map is absent.
func stressHiddenRequestBytes(messages []llms.MessageContent, tools []llms.Tool) int64 {
	var sb strings.Builder
	for _, message := range messages {
		fmt.Fprintf(&sb, "msg:%s\n", message.Role)
		for _, part := range message.Parts {
			switch typed := part.(type) {
			case llms.TextContent:
				fmt.Fprintf(&sb, "text:%s\n", typed.Text)
			case llms.ToolCall:
				name := ""
				args := ""
				if typed.FunctionCall != nil {
					name = typed.FunctionCall.Name
					args = typed.FunctionCall.Arguments
				}
				fmt.Fprintf(&sb, "call:%s:%s:%s\n", typed.ID, name, args)
			case llms.ToolCallResponse:
				fmt.Fprintf(&sb, "response:%s:%s:%s\n", typed.ToolCallID, typed.Name, typed.Content)
			default:
				fmt.Fprintf(&sb, "part:%T\n", part)
			}
		}
		if message.ReasoningContent != "" {
			fmt.Fprintf(&sb, "reasoning:%s\n", message.ReasoningContent)
		}
	}
	if len(tools) > 0 {
		data, err := json.Marshal(tools)
		if err == nil {
			sb.Write(data)
		}
	}
	return int64(sb.Len())
}

func stressIsOffloadStep(step int) bool {
	return step >= 25 && step <= stressToolRounds-1 && (step-25)%37 == 0
}

func stressOffloadSteps() []int {
	var steps []int
	for step := 0; step < stressToolRounds; step++ {
		if stressIsOffloadStep(step) {
			steps = append(steps, step)
		}
	}
	return steps
}

func stressHugeResult(step int) string {
	head := fixedWidth(fmt.Sprintf("STRESS-OFFLOAD-HEAD-%03d-", step), 400)
	tail := fixedWidth(fmt.Sprintf("STRESS-OFFLOAD-TAIL-%03d-", step), 400)
	middle := fmt.Sprintf("STRESS-OFFLOAD-MIDDLE-%03d", step)
	return fmt.Sprintf(
		"%s%s%s%s%s",
		head,
		strings.Repeat("a", 6000),
		middle,
		strings.Repeat("b", 6000),
		tail,
	)
}

func stressResult(step int) []byte {
	if stressIsOffloadStep(step) {
		return []byte(stressHugeResult(step))
	}
	return []byte(fixedWidth(fmt.Sprintf("STRESS-RESULT-%03d-", step), 450))
}

func stressSummarySteps(prefix string, failPattern bool, count int) []summaryStep {
	steps := make([]summaryStep, count)
	for i := range count {
		usage := &wireUsage{PromptTokens: 10, CompletionTokens: 2, TotalTokens: 12}
		if i%6 == 5 {
			usage = nil
		}
		if failPattern && (i+1)%4 == 0 {
			steps[i] = summaryStep{status: http.StatusInternalServerError}
			continue
		}
		steps[i] = summaryStep{
			content: fmt.Sprintf("%s-%04d", prefix, i),
			usage:   usage,
		}
	}
	return steps
}

func stressLogInt64(fields map[string]interface{}, key string) (int64, bool) {
	switch value := fields[key].(type) {
	case int:
		return int64(value), true
	case int32:
		return int64(value), true
	case int64:
		return value, true
	case uint:
		return int64(value), true
	case uint32:
		return int64(value), true
	case uint64:
		return int64(value), true
	default:
		return 0, false
	}
}

func stressLogFloat64(fields map[string]interface{}, key string) (float64, bool) {
	switch value := fields[key].(type) {
	case float32:
		return float64(value), true
	case float64:
		return value, true
	case int:
		return float64(value), true
	case int64:
		return float64(value), true
	default:
		return 0, false
	}
}

func assertCompleteToolProtocol(t *testing.T, messages []llms.MessageContent) {
	t.Helper()
	for i := 0; i < len(messages); {
		if messages[i].Role == llms.ChatMessageTypeTool {
			t.Fatalf("tool response at index %d has no preceding tool call", i)
		}
		expected := make([]string, 0)
		for _, part := range messages[i].Parts {
			if call, ok := part.(llms.ToolCall); ok {
				require.NotEmpty(t, call.ID)
				require.NotContains(t, expected, call.ID, "call ID %q repeated within one assistant message", call.ID)
				expected = append(expected, call.ID)
			}
		}
		if len(expected) == 0 {
			i++
			continue
		}
		responseIDs := make([]string, 0, len(expected))
		next := i + 1
		for next < len(messages) && messages[next].Role == llms.ChatMessageTypeTool {
			messageIDs := make([]string, 0)
			for _, part := range messages[next].Parts {
				response, ok := part.(llms.ToolCallResponse)
				if !ok {
					continue
				}
				require.Contains(t, expected, response.ToolCallID)
				require.NotContains(t, responseIDs, response.ToolCallID,
					"duplicate response for call ID %q", response.ToolCallID)
				require.NotContains(t, messageIDs, response.ToolCallID,
					"duplicate response for call ID %q in one tool message", response.ToolCallID)
				messageIDs = append(messageIDs, response.ToolCallID)
				responseIDs = append(responseIDs, response.ToolCallID)
			}
			require.NotEmpty(t, messageIDs, "tool message at index %d has no response part", next)
			next++
		}
		require.Equal(t, expected, responseIDs, "responses at index %d must match call order and identity", i)
		i = next
	}
}

func assertStressLiveReasoning(t *testing.T, messages []llms.MessageContent) {
	t.Helper()
	for _, message := range messages {
		for _, part := range message.Parts {
			call, ok := part.(llms.ToolCall)
			if !ok {
				continue
			}
			stepText := strings.TrimPrefix(call.ID, "stress-")
			if stepText == call.ID {
				continue
			}
			step, err := strconv.Atoi(stepText)
			require.NoError(t, err)
			if step%7 == 0 {
				assert.Equal(t, fmt.Sprintf("STRESS-REASONING-%03d", step), message.ReasoningContent,
					"live tool-call group %s must retain its reasoning content", call.ID)
				continue
			}
			assert.Empty(t, message.ReasoningContent,
				"live tool-call group %s should not carry unexpected reasoning content", call.ID)
		}
	}
}

func TestStress_256WorkingIterationsBoundedHistoryWithoutFalseStorm(t *testing.T) {
	const (
		staticMarker = "STRESS-STATIC-MARKER"
		taskMarker   = "STRESS-TASK-MARKER"
		finalMarker  = "STRESS-FINAL-ANSWER"
	)
	tools := []llms.Tool{{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        "read_text_file",
			Description: "offline stress read fixture",
			Parameters:  map[string]any{"type": "object"},
		},
	}}
	archiveDir := t.TempDir()
	registry := &core.BackendRegistry{}
	pool := newPool(t, 2)
	logger, logs := observedLogger()

	configuredDoer := &summaryDoer{steps: stressSummarySteps("STRESS-CONFIG-SUMMARY", true, 512)}
	registerOfflineBackend(t, registry, "stress-summary", models.ModelPurposeSummarization, 50000, 500, true, configuredDoer)
	runningDoer := &summaryDoer{steps: stressSummarySteps("STRESS-RUNNING-SUMMARY", false, 512)}
	workingBackend := registerOfflineBackend(t, registry, "stress-working", models.ModelPurposeAgent, 4096, 0, true, runningDoer)

	// Oversized whole groups may require a larger fallback after the
	// configured summarizer fails and the working window is exhausted.
	fallbackDoer := &summaryDoer{steps: stressSummarySteps("STRESS-DEFAULT-SUMMARY", false, 512)}
	registerOfflineBackend(t, registry, "default", models.ModelPurposeChat, 50000, 500, true, fallbackDoer)
	appSession := newApplicationSession(t, sessionFixtureParams{
		t:               t,
		registry:        registry,
		pool:            pool,
		working:         workingBackend,
		workingName:     "stress-working",
		contextTokens:   4096,
		targetRatio:     0.35,
		triggerRatio:    0.50,
		generationResv:  256,
		archiveDir:      archiveDir,
		identity:        "stress-session",
		chatID:          9100,
		layout:          sessioncompact.NewMinimalLayout(2),
		tools:           tools,
		replayReasoning: true,
		cleanupPrompt:   "STRESS CLEANUP PROMPT",
		logger:          logger,
	})

	initial := []llms.MessageContent{
		systemMessage(fixedWidth(staticMarker, 120)),
		humanMessage(fixedWidth(taskMarker, 120)),
	}
	model := &stressWorkingModel{}
	executor := &recordingExecutor{handler: func(_ context.Context, call llms.ToolCall) (any, error) {
		step, ok := parseJSONIntField(call.FunctionCall.Arguments, "step")
		require.True(t, ok, "stress tool arguments must carry an integer step")
		return stressResult(step), nil
	}}
	agent := lightweight.New(
		model,
		executor,
		lightweight.WithMaxIterations(256),
		lightweight.WithSessionCompactor(appSession.Session),
		lightweight.WithLogger(logger),
	)
	history := cloneMessages(initial)

	response, err := agent.Execute(t.Context(), &history, llms.WithTools(tools))
	require.NoError(t, err)
	require.NotNil(t, response)
	require.NotEmpty(t, response.Choices)
	assert.Equal(t, finalMarker, response.Choices[0].Content)

	requests, records, callCount := model.snapshot()
	require.Equal(t, 257, callCount, "256 working tool rounds plus one terminal response")
	require.Len(t, requests, 257)
	require.Len(t, records, 257)

	expectedOffloads := stressOffloadSteps()
	offloadBodies := make(map[string]int, len(expectedOffloads))
	for _, step := range expectedOffloads {
		offloadBodies[stressHugeResult(step)] = step
	}
	maxLiveMessages := 0
	maxOracleBytes := int64(0)
	var allRequestText strings.Builder
	for i, request := range requests {
		require.NotEmpty(t, request.messages)
		assert.True(t, messagesEqual(initial[0], request.messages[0]), "static system segment changed on call %d", i)
		assert.True(t, messagesEqual(initial[1], request.messages[1]), "task segment changed on call %d", i)
		assert.Equal(t, 1, strings.Count(historyText(request.messages), staticMarker),
			"static segment must appear exactly once on call %d", i)
		assert.Equal(t, 1, strings.Count(historyText(request.messages), taskMarker),
			"task segment must appear exactly once on call %d", i)
		assertCompleteToolProtocol(t, request.messages)
		assertStressLiveReasoning(t, request.messages)
		if len(request.messages) > maxLiveMessages {
			maxLiveMessages = len(request.messages)
		}
		if records[i].oracleBytes > maxOracleBytes {
			maxOracleBytes = records[i].oracleBytes
		}
		allRequestText.WriteString(historyText(request.messages))
	}
	assert.LessOrEqual(t, maxLiveMessages, 20, "live history must stay bounded across 256 rounds")
	assert.LessOrEqual(t, maxOracleBytes, int64(12*1024),
		"full admitted request rendering must stay bounded across 256 rounds")
	t.Logf("stress bounds: max live messages=%d max oracle bytes=%d", maxLiveMessages, maxOracleBytes)
	allRequests := allRequestText.String()
	for _, step := range expectedOffloads {
		assert.NotContains(t, allRequests, fmt.Sprintf("STRESS-OFFLOAD-MIDDLE-%03d", step),
			"offloaded middle bytes must not remain in live requests")
		assert.Contains(t, allRequests, fmt.Sprintf("STRESS-OFFLOAD-HEAD-%03d-", step))
		assert.Contains(t, allRequests, fmt.Sprintf("STRESS-OFFLOAD-TAIL-%03d-", step))
	}

	effects := executor.effectsSnapshot()
	require.Len(t, effects, stressToolRounds)
	expectedEffects := make([]toolEffect, 0, stressToolRounds)
	for i := range stressToolRounds {
		expectedEffects = append(expectedEffects, toolEffect{
			ID:   fmt.Sprintf("stress-%03d", i),
			Name: "read_text_file",
			Args: fmt.Sprintf(`{"step":%d}`, i),
		})
	}
	assert.Equal(t, expectedEffects, effects, "each tool effect must execute exactly once in order")

	require.NotEmpty(t, history)
	lastHistory := history[len(history)-1]
	assert.Equal(t, llms.ChatMessageTypeAI, lastHistory.Role)
	assert.Contains(t, messageText(lastHistory), finalMarker)
	assert.Equal(t, 1, strings.Count(historyText(history), finalMarker))
	assert.True(t, messagesEqual(initial[0], history[0]))
	assert.True(t, messagesEqual(initial[1], history[1]))
	assertCompleteToolProtocol(t, history)

	observations := logs.FilterMessage("session compaction observation").All()
	require.Len(t, observations, 257)
	hiddenMisses := 0
	maxHiddenUnderSafe := int64(0)
	maxCentralError := 0.0
	for i, entry := range observations {
		fields := entry.ContextMap()
		inputLimit, okInput := stressLogInt64(fields, "input_limit_tokens")
		require.True(t, okInput, "observation %d must report the input limit", i)
		safePredicted, okSafe := stressLogInt64(fields, "forecast_safe_tokens")
		require.True(t, okSafe, "observation %d must report the safe prediction", i)
		centralPredicted, okCentral := stressLogFloat64(fields, "forecast_central_tokens")
		require.True(t, okCentral, "observation %d must report the central prediction", i)

		if safePredicted > inputLimit {
			require.Equal(t, 0, i,
				"an admission above the safe input limit is only allowed by the initial cold-start exception")
			assert.LessOrEqual(t, centralPredicted, float64(inputLimit),
				"cold-start admission must keep the central estimate within the input limit")
		}

		record := records[i]
		require.Positive(t, record.hiddenTruthTokens)
		if record.usagePresent {
			assert.Equal(t, true, fields["usage_present"])
			assert.Equal(t, true, fields["prompt_valid"])
			actualPrompt, okActual := stressLogInt64(fields, "actual_prompt_tokens")
			require.True(t, okActual)
			assert.Equal(t, record.hiddenTruthTokens, actualPrompt,
				"observed provider usage must match the scripted usage for call %d", i)
		} else {
			assert.Equal(t, false, fields["usage_present"])
			assert.Equal(t, false, fields["prompt_valid"])
			actualPrompt, okActual := stressLogInt64(fields, "actual_prompt_tokens")
			require.True(t, okActual)
			assert.Equal(t, int64(0), actualPrompt)
			_, hasDiagnostic := fields["actual_minus_predicted_tokens"]
			assert.False(t, hasDiagnostic, "missing usage must not create a prediction diagnostic")
		}

		if record.hiddenTruthTokens > inputLimit {
			hiddenMisses++
		}
		if under := record.hiddenTruthTokens - safePredicted; under > maxHiddenUnderSafe {
			maxHiddenUnderSafe = under
		}
		centralError := float64(record.hiddenTruthTokens) - centralPredicted
		if centralError > maxCentralError {
			maxCentralError = centralError
		}
	}
	assert.LessOrEqual(t, hiddenMisses, len(expectedOffloads),
		"hidden synthetic misses must remain bounded to the controlled offload-rebuild sequence")
	assert.LessOrEqual(t, maxHiddenUnderSafe, int64(96),
		"hidden synthetic underestimation must remain bounded in this controlled workload")
	t.Logf("stress hidden oracle: %d misses, max central underestimation %.1f tokens, max safe underestimation %d tokens",
		hiddenMisses, maxCentralError, maxHiddenUnderSafe)

	totals := totalsEntries(logs)
	require.Len(t, totals, 1)
	fields := totals[0].ContextMap()
	assert.Empty(t, fields["terminal_reason"])
	ineffectiveAttempts, okIneffective := stressLogInt64(fields, "ineffective_attempts")
	require.True(t, okIneffective)
	effectiveAttempts, okEffective := stressLogInt64(fields, "effective_attempts")
	require.True(t, okEffective)
	attempts, okAttempts := stressLogInt64(fields, "attempts")
	require.True(t, okAttempts)
	fallbackAttempts, okFallback := stressLogInt64(fields, "fallback_attempts")
	require.True(t, okFallback)
	resultFilesLogged, okResultFiles := stressLogInt64(fields, "result_files")
	require.True(t, okResultFiles)
	summaryCalls, okSummaryCalls := stressLogInt64(fields, "summary_calls")
	require.True(t, okSummaryCalls)
	assert.Zero(t, ineffectiveAttempts, "repeated progress must not form a false storm")
	assert.Greater(t, effectiveAttempts, int64(0))
	assert.GreaterOrEqual(t, attempts, int64(20),
		"repeated growth must cause many usable reductions")
	assert.Equal(t, attempts, effectiveAttempts)
	assert.Greater(t, fallbackAttempts, int64(0),
		"configured summary failures must fall back and recover")
	assert.Equal(t, int64(len(expectedOffloads)), resultFilesLogged)
	assert.Greater(t, summaryCalls, int64(0))

	resultFiles := make([]string, 0)
	transcripts := archiveTranscriptFiles(t, archiveDir)
	require.NotEmpty(t, transcripts)
	for _, path := range transcripts {
		info, statErr := os.Stat(path)
		require.NoError(t, statErr)
		assert.Equal(t, os.FileMode(0o600), info.Mode().Perm())
		text := fileText(t, path)
		assert.NotContains(t, text, staticMarker)
		assert.NotContains(t, text, taskMarker)
		for _, step := range expectedOffloads {
			assert.NotContains(t, text, fmt.Sprintf("STRESS-OFFLOAD-MIDDLE-%03d", step))
		}
	}
	for _, path := range archiveFiles(t, archiveDir) {
		if strings.HasSuffix(path, ".md") {
			continue
		}
		resultFiles = append(resultFiles, path)
	}
	archiveText := strings.Builder{}
	for _, path := range transcripts {
		archiveText.WriteString(fileText(t, path))
	}
	for step := 0; step < stressToolRounds; step += 7 {
		marker := fmt.Sprintf("STRESS-REASONING-%03d", step)
		liveCount := 0
		for _, message := range history {
			if message.ReasoningContent == marker {
				liveCount++
			}
		}
		archiveCount := strings.Count(archiveText.String(), fmt.Sprintf("reasoning: %s\n", marker))
		assert.Equal(t, 1, liveCount+archiveCount,
			"reasoning marker %s must survive exactly once in live history or archives", marker)
	}
	allSummaryRequests := append(configuredDoer.requestSnapshot(), runningDoer.requestSnapshot()...)
	allSummaryRequests = append(allSummaryRequests, fallbackDoer.requestSnapshot()...)
	require.NotEmpty(t, allSummaryRequests)
	sawOffloadMarker := false
	for _, summaryRequest := range allSummaryRequests {
		assert.NotContains(t, summaryRequest.Raw, "STRESS-REASONING-",
			"cleanup requests must exclude provider reasoning content")
		if strings.Contains(summaryRequest.Raw, "STRESS-OFFLOAD-HEAD-025-") {
			sawOffloadMarker = true
		}
	}
	assert.True(t, sawOffloadMarker,
		"positive control: at least one cleanup request must contain archived offload preview content")
	require.Len(t, resultFiles, len(expectedOffloads))
	seenBodies := make(map[int]bool, len(resultFiles))
	for _, path := range resultFiles {
		info, statErr := os.Stat(path)
		require.NoError(t, statErr)
		assert.Equal(t, os.FileMode(0o600), info.Mode().Perm())
		data, readErr := os.ReadFile(path)
		require.NoError(t, readErr)
		body := string(data)
		step, ok := offloadBodies[body]
		require.True(t, ok, "result file %s must preserve an exact original oversized tool body", path)
		require.False(t, seenBodies[step], "oversized result %d must publish exactly once", step)
		seenBodies[step] = true
	}
	assert.Len(t, seenBodies, len(expectedOffloads))
	assert.False(t, logsContainCanaries(logs, staticMarker, taskMarker, finalMarker,
		"STRESS-RESULT-000", "STRESS-OFFLOAD-MIDDLE-025", "STRESS-RUNNING-SUMMARY-0000", "STRESS-REASONING-000"))
	requireNoTempFiles(t, archiveDir)
}

type stressLimitModel struct {
	mu        sync.Mutex
	toolLimit int
	calls     int
}

func (m *stressLimitModel) GenerateContent(
	ctx context.Context,
	_ []llms.MessageContent,
	_ ...llms.CallOption,
) (*llms.ContentResponse, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	m.mu.Lock()
	index := m.calls
	m.calls++
	m.mu.Unlock()
	choice := &llms.ContentChoice{}
	if m.toolLimit >= 0 && index >= m.toolLimit {
		choice.Content = "LIMIT-FINAL"
	} else {
		choice.ToolCalls = []llms.ToolCall{toolCall(
			"limit_tool",
			fmt.Sprintf("limit-%03d", index),
			"{}",
		)}
	}
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{choice}}, nil
}

func (m *stressLimitModel) Call(context.Context, string, ...llms.CallOption) (string, error) {
	return "", errors.New("scalar model call is not expected")
}

func (m *stressLimitModel) callsMade() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls
}

func runStressLimitCase(
	t *testing.T,
	maxIterations int,
	toolLimit int,
) (int, int, error) {
	t.Helper()
	model := &stressLimitModel{toolLimit: toolLimit}
	executor := &recordingExecutor{}
	agent := lightweight.New(
		model,
		executor,
		lightweight.WithMaxIterations(maxIterations),
	)
	history := []llms.MessageContent{humanMessage("limit task")}
	_, err := agent.Execute(t.Context(), &history)
	return model.callsMade(), len(executor.effectsSnapshot()), err
}

func TestStress_ProductionIterationLimitsRemainEnforced(t *testing.T) {
	cfg := config.DefaultOrchestratorConfig()
	assert.Equal(t, 256, cfg.MaxIterations,
		"the production orchestrator default remains the 256-iteration cap")

	cases := []struct {
		name          string
		maxIterations int
		toolLimit     int
		wantCalls     int
		wantEffects   int
		wantSuccess   bool
	}{
		{
			name:          "256 tool rounds plus terminal response",
			maxIterations: 256,
			toolLimit:     256,
			wantCalls:     257,
			wantEffects:   256,
			wantSuccess:   true,
		},
		{
			name:          "257th tool round rejected",
			maxIterations: 256,
			toolLimit:     -1,
			wantCalls:     257,
			wantEffects:   256,
		},
		{
			name:          "180 tool rounds plus terminal response",
			maxIterations: 180,
			toolLimit:     180,
			wantCalls:     181,
			wantEffects:   180,
			wantSuccess:   true,
		},
		{
			name:          "181st tool round rejected",
			maxIterations: 180,
			toolLimit:     -1,
			wantCalls:     181,
			wantEffects:   180,
		},
	}
	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			calls, effects, err := runStressLimitCase(t, tc.maxIterations, tc.toolLimit)
			assert.Equal(t, tc.wantCalls, calls)
			assert.Equal(t, tc.wantEffects, effects)
			if tc.wantSuccess {
				require.NoError(t, err)
				return
			}
			require.ErrorIs(t, err, lightweight.ErrMaxIterationsExceeded)
		})
	}
}
