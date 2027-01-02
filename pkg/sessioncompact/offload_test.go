package sessioncompact

import (
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"

	"github.com/hornwind/tg-harness/pkg/contextestimator"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
)

func offloadTestInput(
	t *testing.T,
	limits Limits,
	state contextestimator.State,
	shape RequestShape,
	history []llms.MessageContent,
	layout Layout,
	unseenStart int,
) (RewriteInput, Plan, *Planner) {
	t.Helper()
	planner := mustPlanner(t, limits, state, shape)
	plan, err := planner.Plan(PlanInput{
		History: history, Layout: layout, UnseenStart: unseenStart,
	})
	require.NoError(t, err)
	shapeCopy := shape
	shapeCopy.Tools = append([]llms.Tool(nil), shape.Tools...)
	input := RewriteInput{
		History:     cloneHistoryForRewrite(history),
		Layout:      cloneLayout(layout),
		Plan:        plan,
		Shape:       shapeCopy,
		UnseenStart: unseenStart,
	}
	return input, plan, planner
}

func offloadLimits(t *testing.T, inputLimit int) Limits {
	t.Helper()
	contextTokens := inputLimit + inputLimit/2 + 64
	limits := mustLimits(t, LimitInput{
		Backend:           "primary",
		ContextTokens:     contextTokens,
		TargetRatio:       0.10,
		TriggerRatio:      0.50,
		GenerationReserve: contextTokens - inputLimit,
	})
	require.Equal(t, inputLimit, limits.InputLimitTokens)
	return limits
}

func offloadToolCallMessage(callID, name, args, reasoning string) llms.MessageContent {
	message := llms.MessageContent{
		Role: llms.ChatMessageTypeAI,
		Parts: []llms.ContentPart{llms.ToolCall{
			ID:           callID,
			Type:         "function",
			FunctionCall: &llms.FunctionCall{Name: name, Arguments: args},
		}},
	}
	if reasoning != "" {
		message.ReasoningContent = reasoning
	}
	return message
}

func offloadExtractHeadTail(t *testing.T, content string) (string, string) {
	t.Helper()
	const headMarker = "\nHead:\n"
	const tailMarker = "\nTail:\n"
	headStart := strings.Index(content, headMarker)
	require.NotEqual(t, -1, headStart, "offload content must contain head marker")
	rest := content[headStart+len(headMarker):]
	tailRelative := strings.Index(rest, tailMarker)
	require.NotEqual(t, -1, tailRelative, "offload content must contain tail marker")
	return rest[:tailRelative], rest[tailRelative+len(tailMarker):]
}

func observedInfoLogger() (*logging.Logger, *observer.ObservedLogs) {
	core, logs := observer.New(zapcore.InfoLevel)
	return &logging.Logger{SugaredLogger: zap.New(core).Sugar()}, logs
}

func offloadLogsContainMarkers(logs *observer.ObservedLogs, markers ...string) bool {
	for _, entry := range logs.All() {
		var sb strings.Builder
		sb.WriteString(entry.Message)
		for key, value := range entry.ContextMap() {
			fmt.Fprintf(&sb, " %s=%v", key, value)
		}
		text := sb.String()
		for _, marker := range markers {
			if strings.Contains(text, marker) {
				return true
			}
		}
	}
	return false
}

func TestSummaryRewriter_OffloadsOversizedToolResult(t *testing.T) {
	limits := offloadLimits(t, 550)
	state := fixedDensityState(0.45)
	shape := RequestShape{ReplayReasoning: true}
	originalContent := fmt.Sprintf("HEAD-CANARY-%s-TAIL-CANARY", strings.Repeat("m", 1900))
	require.False(t, strings.Contains(originalContent, "\n"))
	args := `{"path":"/secret/ARGS-CANARY"}`
	reasoning := "REASONING-CANARY-a1b2"
	history := []llms.MessageContent{
		sys("SYSTEM-STATIC"),
		human("TASK-PROTECTED"),
		offloadToolCallMessage("call-1", "read_file", args, reasoning),
		toolResp("call-1", "read_file", originalContent),
	}
	layout := NewForkLayout(ForkCounts{ProtectedStatic: 1, ProtectedTask: 1})
	input, plan, planner := offloadTestInput(t, limits, state, shape, history, layout, 2)
	require.True(t, plan.Triggered)
	require.False(t, plan.FitsInputLimit)
	require.Empty(t, plan.Regions)
	originalInput := cloneHistoryForRewrite(input.History)

	dir := shortTempDir(t)
	logger, logs := observedInfoLogger()
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation {
			t.Fatal("summary should not run when no region is planned")
			return nil
		}},
		ArchiveDir: dir,
		Identity:   "offload/session",
		Logger:     logger,
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.NotNil(t, result.History)
	assert.Equal(t, originalInput, input.History, "rewrite must not mutate the caller history")
	assert.Zero(t, result.SummaryCalls)
	assert.Equal(t, 1, result.ResultFiles)
	assert.Equal(t, len(result.History), result.RetainedMessages)
	assert.Zero(t, result.ArchivedMessages)

	require.Len(t, result.History, 4)
	require.Equal(t, llms.ChatMessageTypeTool, result.History[3].Role)
	response, ok := result.History[3].Parts[0].(llms.ToolCallResponse)
	require.True(t, ok)
	assert.Equal(t, "call-1", response.ToolCallID)
	assert.Equal(t, "read_file", response.Name)
	assert.True(t, strings.HasPrefix(response.Content, offloadedToolResultMarker))

	expectedPath := filepath.Join(dir, "offload_session", "offload_session_result_001.txt")
	assert.Contains(t, response.Content, expectedPath)
	assert.Contains(t, response.Content, fmt.Sprintf("Original tool result bytes: %d", len(originalContent)))
	assert.Contains(t, response.Content, "This is partial tool output.")
	assert.Contains(t, response.Content, "MCP")
	assert.Contains(t, response.Content, "read only the selected portions or needed ranges")
	head, tail := offloadExtractHeadTail(t, response.Content)
	require.NotEmpty(t, head)
	require.NotEmpty(t, tail)
	assert.True(t, strings.HasPrefix(originalContent, head))
	assert.True(t, strings.HasSuffix(originalContent, tail))
	assert.Contains(t, head, "HEAD-CANARY")
	assert.Contains(t, tail, "TAIL-CANARY")
	assert.True(t, utf8.ValidString(response.Content))
	omitted := len(originalContent) - len(head) - len(tail)
	assert.Contains(t, response.Content, fmt.Sprintf("Omitted from this preview: %d bytes", omitted))
	assert.Less(t, len(response.Content), len(originalContent))

	published, err := os.ReadFile(expectedPath)
	require.NoError(t, err)
	assert.Equal(t, []byte(originalContent), published, "result file must contain the exact original bytes")
	info, err := os.Stat(expectedPath)
	require.NoError(t, err)
	assert.Equal(t, os.FileMode(0o600), info.Mode().Perm())
	dirInfo, err := os.Stat(filepath.Dir(expectedPath))
	require.NoError(t, err)
	assert.Equal(t, os.FileMode(0o700), dirInfo.Mode().Perm())

	assistant := result.History[2]
	require.Len(t, assistant.Parts, 1)
	call, ok := assistant.Parts[0].(llms.ToolCall)
	require.True(t, ok)
	require.NotNil(t, call.FunctionCall)
	assert.Equal(t, args, call.FunctionCall.Arguments, "tool call arguments must be preserved verbatim")
	assert.Equal(t, reasoning, assistant.ReasoningContent, "reasoning must be preserved verbatim")

	finalProjection, err := planner.Project(ProjectionInput{
		History: result.History, Layout: result.Layout, UnseenStart: result.UnseenStart,
	})
	require.NoError(t, err)
	assert.True(t, planner.limits.Fits(finalProjection.Forecast.SafeTokens))

	entries := logs.FilterMessage("session compaction offloaded tool result to file").All()
	require.Len(t, entries, 1)
	fields := entries[0].ContextMap()
	assert.Equal(t, expectedPath, fields["path"])
	assert.Equal(t, int64(len(originalContent)), fields["original_bytes"])
	assert.Equal(t, int64(omitted), fields["omitted_bytes"])
	assert.False(t, offloadLogsContainMarkers(logs, "HEAD-CANARY", "TAIL-CANARY", strings.Repeat("m", 20)))
}

func TestSummaryRewriter_DoesNotOffloadWhenOrdinaryCandidateFits(t *testing.T) {
	limits := offloadLimits(t, 3000)
	state := fixedDensityState(0.45)
	oldMessages := make([]llms.MessageContent, 0, 7)
	oldMessages = append(oldMessages, sys("SYSTEM"), human("TASK"))
	for i := range 5 {
		oldMessages = append(oldMessages, human(fixedWidth(fmt.Sprintf("OLD-%d-", i), 1000)))
	}
	toolContent := fixedWidth("SMALL-RESULT-", 900)
	history := append(oldMessages,
		offloadToolCallMessage("call-small", "read_file", `{"k":"v"}`, ""),
		toolResp("call-small", "read_file", toolContent),
	)
	layout := NewForkLayout(ForkCounts{ProtectedStatic: 1, ProtectedTask: 1})
	unseenStart := len(history) - 2
	input, plan, planner := offloadTestInput(t, limits, state, RequestShape{}, history, layout, unseenStart)
	require.True(t, plan.Triggered)
	require.NotEmpty(t, plan.Regions)
	require.False(t, plan.FitsInputLimit)

	dir := shortTempDir(t)
	target := SummaryTarget{Name: "summarizer", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}
	op := &rwTestOperation{
		targets: []SummaryTarget{target},
		handler: func(_ *rwTestOperation, _ context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
			return SummaryResult{Text: "SUMMARY TEXT"}, nil
		},
	}
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
		ArchiveDir:    dir,
		Identity:      "fit/session",
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.NotNil(t, result.History)
	finalProjection, err := planner.Project(ProjectionInput{
		History: result.History, Layout: result.Layout, UnseenStart: result.UnseenStart,
	})
	require.NoError(t, err)
	assert.True(t, planner.limits.Fits(finalProjection.Forecast.SafeTokens))

	foundToolResponse := false
	for _, message := range result.History {
		for _, part := range message.Parts {
			if response, ok := part.(llms.ToolCallResponse); ok {
				foundToolResponse = true
				assert.Equal(t, toolContent, response.Content, "fitting candidate must keep protected tool results verbatim")
			}
		}
	}
	assert.True(t, foundToolResponse)
	entries, err := os.ReadDir(filepath.Join(dir, "fit_session"))
	require.NoError(t, err)
	hasArchive := false
	hasResult := false
	for _, entry := range entries {
		if strings.HasSuffix(entry.Name(), ".md") {
			hasArchive = true
		}
		if strings.HasSuffix(entry.Name(), "_result_001.txt") {
			hasResult = true
		}
	}
	assert.True(t, hasArchive, "ordinary compaction must still publish its transcript archive")
	assert.False(t, hasResult, "fitting ordinary candidate must not spill tool results")
}

func TestSummaryRewriter_MandatoryBudgetErrorWhenOffloadCannotFit(t *testing.T) {
	limits := offloadLimits(t, 700)
	state := fixedDensityState(0.45)
	shape := RequestShape{ReplayReasoning: true}
	taskText := fixedWidth("TASK-CANARY-", 3200)
	resultText := fixedWidth("RESULT-CANARY-", 2000)
	args := `{"query":"ARGS-CANARY"}`
	reasoning := "THINK-CANARY-77"
	history := []llms.MessageContent{
		sys("SYSTEM-PROTECTED"),
		human(taskText),
		offloadToolCallMessage("call-big", "search", args, reasoning),
		toolResp("call-big", "search", resultText),
	}
	layout := NewForkLayout(ForkCounts{ProtectedStatic: 1, ProtectedTask: 1})
	input, plan, _ := offloadTestInput(t, limits, state, shape, history, layout, 2)
	require.False(t, plan.FitsInputLimit)
	originalInput := cloneHistoryForRewrite(input.History)

	dir := filepath.Join(t.TempDir(), "never-created")
	logger, logs := observedLogger()
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation {
			t.Fatal("summary should not run without planned regions")
			return nil
		}},
		ArchiveDir: dir,
		Identity:   "overflow/session",
		Logger:     logger,
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.Error(t, err)
	assert.Nil(t, result.History)
	assert.ErrorIs(t, err, lightweight.ErrMandatoryBudgetExceeded)
	assert.False(t, errors.Is(err, lightweight.ErrCompactionStorageFailed))
	assert.False(t, errors.Is(err, lightweight.ErrCompactionStorm))
	assert.Contains(t, err.Error(), "tool_argument_tokens=")
	assert.NotContains(t, err.Error(), "TASK-CANARY-")
	assert.NotContains(t, err.Error(), "RESULT-CANARY-")
	assert.NotContains(t, err.Error(), "ARGS-CANARY")
	assert.NotContains(t, err.Error(), "THINK-CANARY")
	assert.Equal(t, originalInput, input.History)
	assert.NoDirExists(t, dir, "irreducible budget failure must not create archive storage")
	assert.False(t, offloadLogsContainMarkers(logs, "TASK-CANARY-", "RESULT-CANARY-", "ARGS-CANARY", "THINK-CANARY"))

	errorEntries := logs.FilterMessage("session compaction cannot fit mandatory content").All()
	require.Len(t, errorEntries, 1)
	fields := errorEntries[0].ContextMap()
	assert.Equal(t, "mandatory_budget", fields["reason"])
	assert.NotZero(t, fields["task_tokens"])
	assert.NotZero(t, fields["protected_context_tokens"])
	assert.NotZero(t, fields["tool_argument_tokens"])
	assert.NotZero(t, fields["reasoning_tokens"])
	assert.NotZero(t, fields["remaining_tool_result_tokens"])
	assert.Greater(t, fields["safe_tokens"], fields["input_limit_tokens"])
}

func TestSummaryRewriter_OffloadsLargestResultsWithStableTieOrder(t *testing.T) {
	limits := offloadLimits(t, 3000)
	state := fixedDensityState(0.45)
	contentFirst := fixedWidth("FIRST-2400-", 2400)
	contentSecond := fixedWidth("SECOND-3000-", 3000)
	contentThird := fixedWidth("THIRD-2400-", 2400)
	history := []llms.MessageContent{
		sys("SYSTEM"),
		human("TASK"),
		offloadToolCallMessage("call-0", "read_first", `{"file":"first"}`, ""),
		toolResp("call-0", "read_first", contentFirst),
		offloadToolCallMessage("call-1", "read_second", `{"file":"second"}`, ""),
		toolResp("call-1", "read_second", contentSecond),
		offloadToolCallMessage("call-2", "read_third", `{"file":"third"}`, ""),
		toolResp("call-2", "read_third", contentThird),
	}
	layout := NewForkLayout(ForkCounts{ProtectedStatic: 1, ProtectedTask: 1})
	input, plan, planner := offloadTestInput(t, limits, state, RequestShape{}, history, layout, 2)
	require.Empty(t, plan.Regions)
	require.False(t, plan.FitsInputLimit)

	dir := shortTempDir(t)
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation {
			t.Fatal("summary should not run without planned regions")
			return nil
		}},
		ArchiveDir: dir,
		Identity:   "ties/session",
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.Len(t, result.History, len(history))
	sessionDir := filepath.Join(dir, "ties_session")

	// The 3000-byte result is selected first, then the first 2400-byte tie;
	// the other equal-size result remains untouched.
	require.Equal(t, "call-1", toolResponseOf(t, result.History[5]).ToolCallID)
	secondPreview := toolResponseOf(t, result.History[5])
	assert.Contains(t, secondPreview.Content, filepath.Join(sessionDir, "ties_session_result_001.txt"))
	assert.True(t, strings.HasPrefix(secondPreview.Content, offloadedToolResultMarker))

	require.Equal(t, "call-0", toolResponseOf(t, result.History[3]).ToolCallID)
	firstPreview := toolResponseOf(t, result.History[3])
	assert.Contains(t, firstPreview.Content, filepath.Join(sessionDir, "ties_session_result_002.txt"))
	assert.True(t, strings.HasPrefix(firstPreview.Content, offloadedToolResultMarker))

	thirdResponse := toolResponseOf(t, result.History[7])
	assert.Equal(t, "call-2", thirdResponse.ToolCallID)
	assert.Equal(t, contentThird, thirdResponse.Content, "equal-size stable tie must leave the later response untouched")
	assert.Equal(t, "read_third", thirdResponse.Name)

	firstPublished, err := os.ReadFile(filepath.Join(sessionDir, "ties_session_result_001.txt"))
	require.NoError(t, err)
	assert.Equal(t, []byte(contentSecond), firstPublished)
	secondPublished, err := os.ReadFile(filepath.Join(sessionDir, "ties_session_result_002.txt"))
	require.NoError(t, err)
	assert.Equal(t, []byte(contentFirst), secondPublished)
	_, err = os.Stat(filepath.Join(sessionDir, "ties_session_result_003.txt"))
	assert.True(t, errors.Is(err, os.ErrNotExist), "offload must stop as soon as the remaining input fits")

	for i, message := range result.History {
		if message.Role == llms.ChatMessageTypeAI {
			require.Equal(t, llms.ChatMessageTypeAI, history[i].Role)
			assert.Equal(t, history[i].Parts, message.Parts, "assistant calls and arguments stay unchanged")
		}
	}
	finalProjection, err := planner.Project(ProjectionInput{
		History: result.History, Layout: result.Layout, UnseenStart: result.UnseenStart,
	})
	require.NoError(t, err)
	assert.True(t, planner.limits.Fits(finalProjection.Forecast.SafeTokens))
}

func toolResponseOf(t *testing.T, message llms.MessageContent) llms.ToolCallResponse {
	t.Helper()
	require.Len(t, message.Parts, 1)
	response, ok := message.Parts[0].(llms.ToolCallResponse)
	require.True(t, ok, "expected tool response, got %T", message.Parts[0])
	return response
}

func TestSummaryRewriter_EnormousArgumentNeverTruncated(t *testing.T) {
	limits := offloadLimits(t, 600)
	state := fixedDensityState(0.45)
	shape := RequestShape{ReplayReasoning: true}
	hugeArgs := fixedWidth(`{"blob":"ARG-CANARY-`, 4200)
	hugeReasoning := fixedWidth("REASON-CANARY-", 700)
	history := []llms.MessageContent{
		sys("SYSTEM"),
		human("TASK"),
		offloadToolCallMessage("call-enormous", "write_file", hugeArgs, hugeReasoning),
		toolResp("call-enormous", "write_file", fixedWidth("RESULT-CANARY-", 2000)),
	}
	layout := NewForkLayout(ForkCounts{ProtectedStatic: 1, ProtectedTask: 1})
	input, plan, _ := offloadTestInput(t, limits, state, shape, history, layout, 2)
	require.False(t, plan.FitsInputLimit)
	original := cloneHistoryForRewrite(input.History)
	dir := filepath.Join(t.TempDir(), "args-never-written")
	logger, logs := observedLogger()
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return nil }},
		ArchiveDir:    dir,
		Identity:      "arguments/session",
		Logger:        logger,
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.Error(t, err)
	assert.Nil(t, result.History)
	assert.ErrorIs(t, err, lightweight.ErrMandatoryBudgetExceeded)
	assert.Contains(t, err.Error(), "tool_argument_tokens=")
	assert.Contains(t, err.Error(), "reasoning_tokens=")
	assert.NotContains(t, err.Error(), "ARG-CANARY")
	assert.NotContains(t, err.Error(), "REASON-CANARY")
	assert.Equal(t, original, input.History)
	call := history[2].Parts[0].(llms.ToolCall)
	assert.Equal(t, hugeArgs, call.FunctionCall.Arguments)
	assert.Equal(t, hugeReasoning, history[2].ReasoningContent)
	assert.NoDirExists(t, dir)
	assert.False(t, offloadLogsContainMarkers(logs, "ARG-CANARY", "REASON-CANARY", "RESULT-CANARY"))
	entries := logs.FilterMessage("session compaction cannot fit mandatory content").All()
	require.Len(t, entries, 1)
	fields := entries[0].ContextMap()
	assert.Greater(t, fields["tool_argument_tokens"], int64(0))
	assert.Greater(t, fields["reasoning_tokens"], int64(0))
}

func TestSplitOffloadPreview_UTF8Boundaries(t *testing.T) {
	content := "A😀Ж中éB🙂Z"
	require.True(t, utf8.ValidString(content))
	for budget := int64(0); budget <= int64(len(content))+2; budget++ {
		head, tail := splitOffloadPreview(content, budget)
		assert.True(t, utf8.ValidString(head), "head must be valid UTF-8 at budget %d", budget)
		assert.True(t, utf8.ValidString(tail), "tail must be valid UTF-8 at budget %d", budget)
		assert.True(t, strings.HasPrefix(content, head), "head must be a prefix at budget %d", budget)
		assert.True(t, strings.HasSuffix(content, tail), "tail must be a suffix at budget %d", budget)
		if budget < int64(len(content)) {
			assert.LessOrEqual(t, int64(len(head))+int64(len(tail)), budget, "preview must stay within budget %d", budget)
			assert.LessOrEqual(t, len(head), len(content)-len(tail), "head and tail must not overlap at budget %d", budget)
		}
	}
	emptyHead, emptyTail := splitOffloadPreview("", 10)
	assert.Empty(t, emptyHead)
	assert.Empty(t, emptyTail)
}

func TestSummaryRewriter_OffloadsUnicodeSingleLineResult(t *testing.T) {
	limits := offloadLimits(t, 550)
	state := fixedDensityState(0.45)
	content := fmt.Sprintf("ПРЕФИКС-😀-%s-😀-СУФФИКС", strings.Repeat("Ж", 1000))
	require.True(t, utf8.ValidString(content))
	require.False(t, strings.Contains(content, "\n"))
	history := []llms.MessageContent{
		sys("SYSTEM"),
		human("TASK"),
		offloadToolCallMessage("call-unicode", "read_file", `{"path":"unicode"}`, ""),
		toolResp("call-unicode", "read_file", content),
	}
	layout := NewForkLayout(ForkCounts{ProtectedStatic: 1, ProtectedTask: 1})
	input, plan, planner := offloadTestInput(t, limits, state, RequestShape{}, history, layout, 2)
	require.False(t, plan.FitsInputLimit)
	dir := shortTempDir(t)
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation {
			t.Fatal("summary should not run")
			return nil
		}},
		ArchiveDir: dir,
		Identity:   "unicode/session",
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	response := toolResponseOf(t, result.History[3])
	assert.True(t, utf8.ValidString(response.Content))
	head, tail := offloadExtractHeadTail(t, response.Content)
	assert.True(t, utf8.ValidString(head))
	assert.True(t, utf8.ValidString(tail))
	assert.True(t, strings.HasPrefix(content, head))
	assert.True(t, strings.HasSuffix(content, tail))
	assert.LessOrEqual(t, len(head)+len(tail), len(content))
	assert.Contains(t, response.Content, fmt.Sprintf("Original tool result bytes: %d", len(content)))
	assert.Contains(t, response.Content, fmt.Sprintf("Omitted from this preview: %d bytes", len(content)-len(head)-len(tail)))
	expectedPath := filepath.Join(dir, "unicode_session", "unicode_session_result_001.txt")
	assert.Contains(t, response.Content, expectedPath)
	published, err := os.ReadFile(expectedPath)
	require.NoError(t, err)
	assert.Equal(t, []byte(content), published)
	finalProjection, err := planner.Project(ProjectionInput{
		History: result.History, Layout: result.Layout, UnseenStart: result.UnseenStart,
	})
	require.NoError(t, err)
	assert.True(t, planner.limits.Fits(finalProjection.Forecast.SafeTokens))
}

func TestSummaryRewriter_PathOverheadAffectsOffloadSizing(t *testing.T) {
	state := fixedDensityState(0.45)
	content := fixedWidth("PATH-OVERHEAD-", 2600)
	history := []llms.MessageContent{
		sys("SYSTEM"),
		human("TASK"),
		offloadToolCallMessage("call-path", "read_file", `{"k":"v"}`, ""),
		toolResp("call-path", "read_file", content),
	}
	layout := NewForkLayout(ForkCounts{ProtectedStatic: 1, ProtectedTask: 1})
	probePlanner := mustPlanner(t, offloadLimits(t, 500), state, RequestShape{})
	minimalHistory := func(path string) []llms.MessageContent {
		cloned := cloneHistoryForRewrite(history)
		response := toolResponseOf(t, cloned[3])
		response.Content = buildOffloadedToolResultContent(
			path, int64(len(content)), int64(len(content)), "", "",
		)
		cloned[3].Parts[0] = response
		return cloned
	}
	newRoots := func(t *testing.T) (shortRoot, longRoot, shortPath, longPath string, shortSafe, longSafe int64) {
		t.Helper()
		base := shortTempDir(t)
		shortRoot = filepath.Join(base, "s")
		longRoot = filepath.Join(base, strings.Repeat("longarchive", 20))
		shortPath = filepath.Join(shortRoot, "short_session", "short_session_result_001.txt")
		longPath = filepath.Join(longRoot, "long_session", "long_session_result_001.txt")
		require.Greater(t, len(longPath), len(shortPath)+150)
		shortProjection, err := probePlanner.Project(ProjectionInput{
			History: minimalHistory(shortPath), Layout: layout, UnseenStart: 2,
		})
		require.NoError(t, err)
		longProjection, err := probePlanner.Project(ProjectionInput{
			History: minimalHistory(longPath), Layout: layout, UnseenStart: 2,
		})
		require.NoError(t, err)
		shortSafe = shortProjection.Forecast.SafeTokens
		longSafe = longProjection.Forecast.SafeTokens
		require.Greater(t, longSafe, shortSafe+10)
		return shortRoot, longRoot, shortPath, longPath, shortSafe, longSafe
	}

	t.Run("long path overflows where short path fits", func(t *testing.T) {
		shortRoot, longRoot, shortPath, _, shortSafe, longSafe := newRoots(t)
		inputLimit := int((shortSafe + longSafe) / 2)
		require.Greater(t, int64(inputLimit), shortSafe)
		require.Less(t, int64(inputLimit), longSafe)
		limits := offloadLimits(t, inputLimit)
		input, plan, _ := offloadTestInput(t, limits, state, RequestShape{}, history, layout, 2)
		require.True(t, plan.Triggered)
		require.False(t, plan.FitsInputLimit)

		shortRewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return nil }},
			ArchiveDir:    shortRoot,
			Identity:      "short/session",
		})
		require.NoError(t, err)
		shortResult, err := shortRewriter.Rewrite(t.Context(), input)
		require.NoError(t, err)
		shortResponse := toolResponseOf(t, shortResult.History[3])
		assert.Contains(t, shortResponse.Content, shortPath)

		longRewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return nil }},
			ArchiveDir:    longRoot,
			Identity:      "long/session",
		})
		require.NoError(t, err)
		longResult, err := longRewriter.Rewrite(t.Context(), input)
		require.Error(t, err)
		assert.Nil(t, longResult.History)
		assert.ErrorIs(t, err, lightweight.ErrMandatoryBudgetExceeded)
		assert.NoDirExists(t, longRoot, "overflow caused by path overhead must not create files")
	})

	t.Run("long path included and reduces preview when feasible", func(t *testing.T) {
		shortRoot, longRoot, shortPath, longPath, _, longSafe := newRoots(t)
		inputLimit := int(longSafe) + 80
		limits := offloadLimits(t, inputLimit)
		input, plan, planner := offloadTestInput(t, limits, state, RequestShape{}, history, layout, 2)
		require.False(t, plan.FitsInputLimit)

		run := func(root, identity, expectedPath string) string {
			rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
				SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return nil }},
				ArchiveDir:    root,
				Identity:      identity,
			})
			require.NoError(t, err)
			result, err := rewriter.Rewrite(t.Context(), input)
			require.NoError(t, err)
			response := toolResponseOf(t, result.History[3])
			assert.Contains(t, response.Content, expectedPath)
			finalProjection, err := planner.Project(ProjectionInput{
				History: result.History, Layout: result.Layout, UnseenStart: result.UnseenStart,
			})
			require.NoError(t, err)
			assert.True(t, planner.limits.Fits(finalProjection.Forecast.SafeTokens))
			published, err := os.ReadFile(expectedPath)
			require.NoError(t, err)
			assert.Equal(t, []byte(content), published)
			return response.Content
		}
		shortContent := run(shortRoot, "short/session", shortPath)
		longContent := run(longRoot, "long/session", longPath)
		shortHead, shortTail := offloadExtractHeadTail(t, shortContent)
		longHead, longTail := offloadExtractHeadTail(t, longContent)
		shortPreview := len(shortHead) + len(shortTail)
		longPreview := len(longHead) + len(longTail)
		assert.Greater(t, shortPreview, longPreview, "longer absolute path metadata must consume preview budget")
		assert.Greater(t, longPreview, 0)
	})
}

func TestSummaryRewriter_LaterResultWriteFailurePreservesPublishedFilesAndHistory(t *testing.T) {
	limits := offloadLimits(t, 1500)
	state := fixedDensityState(0.45)
	contentFirst := fixedWidth("FAIL-FIRST-", 2400)
	contentSecond := fixedWidth("FAIL-SECOND-", 3000)
	history := []llms.MessageContent{
		sys("SYSTEM"),
		human("TASK"),
		offloadToolCallMessage("call-0", "read_first", `{"file":"first"}`, ""),
		toolResp("call-0", "read_first", contentFirst),
		offloadToolCallMessage("call-1", "read_second", `{"file":"second"}`, ""),
		toolResp("call-1", "read_second", contentSecond),
	}
	layout := NewForkLayout(ForkCounts{ProtectedStatic: 1, ProtectedTask: 1})
	input, plan, _ := offloadTestInput(t, limits, state, RequestShape{}, history, layout, 2)
	require.Empty(t, plan.Regions)
	require.False(t, plan.FitsInputLimit)
	originalInput := cloneHistoryForRewrite(input.History)

	dir := shortTempDir(t)
	publisher, err := newSessionArchiveWriter(dir, "fail/session")
	require.NoError(t, err)
	publisher.renameFile = func(oldPath, newPath string) error {
		if strings.HasSuffix(newPath, "fail_session_result_002.txt") {
			return errors.New("injected second result write failure")
		}
		return os.Rename(oldPath, newPath)
	}
	logger, logs := observedLogger()
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return nil }},
		ArchiveWriter: publisher,
		ResultWriter:  publisher,
		ArchiveDir:    dir,
		Identity:      "fail/session",
		Logger:        logger,
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.Error(t, err)
	assert.Nil(t, result.History)
	assert.ErrorIs(t, err, lightweight.ErrCompactionStorageFailed)
	assert.False(t, errors.Is(err, lightweight.ErrMandatoryBudgetExceeded))
	assert.False(t, errors.Is(err, lightweight.ErrCompactionStorm))
	assert.False(t, errors.Is(err, context.Canceled))
	assert.NotContains(t, err.Error(), "FAIL-FIRST-")
	assert.NotContains(t, err.Error(), "FAIL-SECOND-")
	assert.Equal(t, originalInput, input.History)

	sessionDir := filepath.Join(dir, "fail_session")
	firstPath := filepath.Join(sessionDir, "fail_session_result_001.txt")
	firstPublished, err := os.ReadFile(firstPath)
	require.NoError(t, err)
	assert.Equal(t, []byte(contentSecond), firstPublished, "earlier published result must stay usable")
	firstInfo, err := os.Stat(firstPath)
	require.NoError(t, err)
	assert.Equal(t, os.FileMode(0o600), firstInfo.Mode().Perm())
	_, err = os.Stat(filepath.Join(sessionDir, "fail_session_result_002.txt"))
	assert.True(t, errors.Is(err, os.ErrNotExist), "failed result must never publish its final path")
	assertNoTemporaryArchiveFiles(t, sessionDir)
	assert.False(t, offloadLogsContainMarkers(logs, "FAIL-FIRST-", "FAIL-SECOND-"))
	errorEntries := logs.FilterMessage("session compaction could not publish tool result file").All()
	require.Len(t, errorEntries, 1)
	assert.Equal(t, "result_write_failed", errorEntries[0].ContextMap()["reason"])

	publisher.renameFile = os.Rename
	retryResult, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.Len(t, retryResult.History, len(history))
	assert.Equal(t, "call-1", toolResponseOf(t, retryResult.History[5]).ToolCallID)
	assert.Contains(t, toolResponseOf(t, retryResult.History[5]).Content, filepath.Join(sessionDir, "fail_session_result_003.txt"))
	assert.Equal(t, "call-0", toolResponseOf(t, retryResult.History[3]).ToolCallID)
	assert.Contains(t, toolResponseOf(t, retryResult.History[3]).Content, filepath.Join(sessionDir, "fail_session_result_004.txt"))
	assert.NotContains(t, toolResponseOf(t, retryResult.History[5]).Content, "fail_session_result_002.txt")
	assert.NotContains(t, toolResponseOf(t, retryResult.History[3]).Content, "fail_session_result_002.txt")

	originalStill, err := os.ReadFile(firstPath)
	require.NoError(t, err)
	assert.Equal(t, []byte(contentSecond), originalStill)
	thirdPublished, err := os.ReadFile(filepath.Join(sessionDir, "fail_session_result_003.txt"))
	require.NoError(t, err)
	assert.Equal(t, []byte(contentSecond), thirdPublished)
	fourthPublished, err := os.ReadFile(filepath.Join(sessionDir, "fail_session_result_004.txt"))
	require.NoError(t, err)
	assert.Equal(t, []byte(contentFirst), fourthPublished)
	_, err = os.Stat(filepath.Join(sessionDir, "fail_session_result_002.txt"))
	assert.True(t, errors.Is(err, os.ErrNotExist))
	assertNoTemporaryArchiveFiles(t, sessionDir)
}

func TestSummaryRewriter_CanceledOffloadPreservesHistory(t *testing.T) {
	limits := offloadLimits(t, 550)
	state := fixedDensityState(0.45)
	content := fixedWidth("CANCEL-RESULT-", 2000)
	history := []llms.MessageContent{
		sys("SYSTEM"),
		human("TASK"),
		offloadToolCallMessage("call-cancel", "read_file", `{"k":"v"}`, ""),
		toolResp("call-cancel", "read_file", content),
	}
	layout := NewForkLayout(ForkCounts{ProtectedStatic: 1, ProtectedTask: 1})
	input, plan, _ := offloadTestInput(t, limits, state, RequestShape{}, history, layout, 2)
	require.False(t, plan.FitsInputLimit)
	originalInput := cloneHistoryForRewrite(input.History)

	t.Run("canceled before rewrite writes nothing", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "cancel-before")
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return nil }},
			ArchiveDir:    dir,
			Identity:      "cancel/before",
		})
		require.NoError(t, err)
		ctx, cancel := context.WithCancel(t.Context())
		cancel()
		result, err := rewriter.Rewrite(ctx, input)
		require.Error(t, err)
		assert.Nil(t, result.History)
		assert.ErrorIs(t, err, lightweight.ErrContextCancelled)
		assert.ErrorIs(t, err, context.Canceled)
		assert.Equal(t, originalInput, input.History)
		assert.NoDirExists(t, dir)
	})

	t.Run("cancel during first publish preserves usable file and live history", func(t *testing.T) {
		dir := shortTempDir(t)
		ctx, cancel := context.WithCancel(t.Context())
		defer cancel()
		publisher, err := newSessionArchiveWriter(dir, "cancel/session")
		require.NoError(t, err)
		publisher.renameFile = func(oldPath, newPath string) error {
			if err := os.Rename(oldPath, newPath); err != nil {
				return err
			}
			cancel()
			return nil
		}
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return nil }},
			ArchiveWriter: publisher,
			ResultWriter:  publisher,
			ArchiveDir:    dir,
			Identity:      "cancel/session",
		})
		require.NoError(t, err)
		result, err := rewriter.Rewrite(ctx, input)
		require.Error(t, err)
		assert.Nil(t, result.History)
		assert.ErrorIs(t, err, lightweight.ErrContextCancelled)
		assert.ErrorIs(t, err, context.Canceled)
		assert.False(t, errors.Is(err, lightweight.ErrCompactionStorageFailed))
		assert.Equal(t, originalInput, input.History)
		sessionDir := filepath.Join(dir, "cancel_session")
		publishedPath := filepath.Join(sessionDir, "cancel_session_result_001.txt")
		published, err := os.ReadFile(publishedPath)
		require.NoError(t, err)
		assert.Equal(t, []byte(content), published)
		assertNoTemporaryArchiveFiles(t, sessionDir)
		_, err = os.Stat(filepath.Join(sessionDir, "cancel_session_result_002.txt"))
		assert.True(t, errors.Is(err, os.ErrNotExist))
	})
}

func TestSummaryRewriter_OffloadsAfterOrdinarySummaryFailureAndSharesDirectory(t *testing.T) {
	limits := offloadLimits(t, 1000)
	state := fixedDensityState(0.45)
	resultContent := fixedWidth("UNSEEN-RESULT-", 2000)
	history := []llms.MessageContent{
		sys("SYSTEM"),
		human("TASK"),
		human(fixedWidth("OLD-1-", 600)),
		human(fixedWidth("OLD-2-", 600)),
		human(fixedWidth("OLD-3-", 600)),
		offloadToolCallMessage("call-unseen", "read_file", `{"k":"v"}`, ""),
		toolResp("call-unseen", "read_file", resultContent),
	}
	layout := NewForkLayout(ForkCounts{ProtectedStatic: 1, ProtectedTask: 1})
	input, plan, planner := offloadTestInput(t, limits, state, RequestShape{}, history, layout, 5)
	require.NotEmpty(t, plan.Regions)
	require.False(t, plan.FitsInputLimit)
	originalInput := cloneHistoryForRewrite(input.History)

	dir := shortTempDir(t)
	target := SummaryTarget{Name: "summarizer", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}
	op := &rwTestOperation{
		targets: []SummaryTarget{target},
		handler: func(operation *rwTestOperation, _ context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
			return SummaryResult{}, operation.failCurrent(SummaryFailureGeneration, SummaryUsage{})
		},
	}
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
		ArchiveDir:    dir,
		Identity:      "flow/session",
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.NotNil(t, result.History)
	assert.Equal(t, originalInput, input.History)
	assert.Equal(t, 1, result.SummaryCalls)
	require.Len(t, result.History, 5)
	workingReplacement := result.History[2]
	require.Equal(t, llms.ChatMessageTypeHuman, workingReplacement.Role)
	text, ok := workingReplacement.Parts[0].(llms.TextContent)
	require.True(t, ok)

	sessionDir := filepath.Join(dir, "flow_session")
	archivePath := filepath.Join(sessionDir, "flow_session_001.md")
	resultPath := filepath.Join(sessionDir, "flow_session_result_001.txt")
	assert.Contains(t, text.Text, archivePath)
	toolPreview := toolResponseOf(t, result.History[4])
	assert.Equal(t, "call-unseen", toolPreview.ToolCallID)
	assert.Equal(t, "read_file", toolPreview.Name)
	assert.True(t, strings.HasPrefix(toolPreview.Content, offloadedToolResultMarker))
	assert.Contains(t, toolPreview.Content, resultPath)

	archiveData, err := os.ReadFile(archivePath)
	require.NoError(t, err)
	archiveText := string(archiveData)
	assert.Contains(t, archiveText, "OLD-1-")
	assert.Contains(t, archiveText, "OLD-2-")
	assert.Contains(t, archiveText, "OLD-3-")
	publishedResult, err := os.ReadFile(resultPath)
	require.NoError(t, err)
	assert.Equal(t, []byte(resultContent), publishedResult)
	entryNames, err := os.ReadDir(sessionDir)
	require.NoError(t, err)
	assert.Len(t, entryNames, 2, "transcript and result must share one session directory")
	archiveInfo, err := os.Stat(archivePath)
	require.NoError(t, err)
	assert.Equal(t, os.FileMode(0o600), archiveInfo.Mode().Perm())
	resultInfo, err := os.Stat(resultPath)
	require.NoError(t, err)
	assert.Equal(t, os.FileMode(0o600), resultInfo.Mode().Perm())

	finalProjection, err := planner.Project(ProjectionInput{
		History: result.History, Layout: result.Layout, UnseenStart: result.UnseenStart,
	})
	require.NoError(t, err)
	assert.True(t, planner.limits.Fits(finalProjection.Forecast.SafeTokens))
}

func TestSummaryRewriter_SubsequentArchiveKeepsPreviewReferenceAndOffloadsOnlyNewResult(t *testing.T) {
	limits := offloadLimits(t, 800)
	state := fixedDensityState(0.45)
	contentFirst := fmt.Sprintf(
		"FIRST-HEAD-%s-MIDDLE-CANARY-%s-FIRST-TAIL",
		strings.Repeat("a", 800),
		strings.Repeat("b", 900),
	)
	firstHistory := []llms.MessageContent{
		sys("SYSTEM"),
		human("TASK"),
		offloadToolCallMessage("call-1", "read_file", `{"file":"first"}`, ""),
		toolResp("call-1", "read_file", contentFirst),
	}
	layout := NewForkLayout(ForkCounts{ProtectedStatic: 1, ProtectedTask: 1})
	firstInput, firstPlan, _ := offloadTestInput(t, limits, state, RequestShape{}, firstHistory, layout, 2)
	require.Empty(t, firstPlan.Regions)
	require.False(t, firstPlan.FitsInputLimit)

	dir := shortTempDir(t)
	target := SummaryTarget{Name: "summarizer", Source: "configured_summarization", Capacity: 5000, MaxTokens: 500}
	op := &rwTestOperation{
		targets: []SummaryTarget{target},
		handler: func(operation *rwTestOperation, _ context.Context, _ SummaryTarget, _ []llms.MessageContent) (SummaryResult, error) {
			return SummaryResult{}, operation.failCurrent(SummaryFailureGeneration, SummaryUsage{})
		},
	}
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return op }},
		ArchiveDir:    dir,
		Identity:      "repeat/session",
	})
	require.NoError(t, err)
	firstResult, err := rewriter.Rewrite(t.Context(), firstInput)
	require.NoError(t, err)
	require.NotNil(t, firstResult.History)
	firstPreview := toolResponseOf(t, firstResult.History[3])
	sessionDir := filepath.Join(dir, "repeat_session")
	firstResultPath := filepath.Join(sessionDir, "repeat_session_result_001.txt")
	assert.Contains(t, firstPreview.Content, firstResultPath)
	assert.Contains(t, firstPreview.Content, "FIRST-HEAD")
	assert.Contains(t, firstPreview.Content, "FIRST-TAIL")
	assert.NotContains(t, firstPreview.Content, "MIDDLE-CANARY")

	contentSecond := fixedWidth("SECOND-ORIGINAL-", 2000)
	secondHistory := []llms.MessageContent{
		sys("SYSTEM"),
		human("TASK"),
		firstResult.History[2],
		firstResult.History[3],
		offloadToolCallMessage("call-2", "read_file", `{"file":"second"}`, ""),
		toolResp("call-2", "read_file", contentSecond),
	}
	candidates := collectToolResponseCandidates(secondHistory, firstResult.previews)
	require.Len(t, candidates, 1, "previously offloaded preview must never be offloaded again")
	assert.Equal(t, int64(len(contentSecond)), candidates[0].originalBytes)
	assert.Equal(t, 5, candidates[0].loc.messageIndex)

	secondInput, secondPlan, planner := offloadTestInput(t, limits, state, RequestShape{}, secondHistory, layout, 4)
	secondInput.previews = firstResult.previews
	require.NotEmpty(t, secondPlan.Regions)
	require.False(t, secondPlan.FitsInputLimit)
	secondResult, err := rewriter.Rewrite(t.Context(), secondInput)
	require.NoError(t, err)
	require.NotNil(t, secondResult.History)
	assert.Equal(t, 1, secondResult.SummaryCalls)
	secondResultPath := filepath.Join(sessionDir, "repeat_session_result_002.txt")
	secondPreview := toolResponseOf(t, secondResult.History[4])
	assert.Equal(t, "call-2", secondPreview.ToolCallID)
	assert.Contains(t, secondPreview.Content, secondResultPath)
	assert.NotContains(t, secondPreview.Content, firstResultPath)
	finalProjection, err := planner.Project(ProjectionInput{
		History: secondResult.History, Layout: secondResult.Layout, UnseenStart: secondResult.UnseenStart,
	})
	require.NoError(t, err)
	assert.True(t, planner.limits.Fits(finalProjection.Forecast.SafeTokens))

	archivePath := filepath.Join(sessionDir, "repeat_session_001.md")
	archiveData, err := os.ReadFile(archivePath)
	require.NoError(t, err)
	archiveText := string(archiveData)
	assert.Contains(t, archiveText, offloadedToolResultMarker)
	assert.Contains(t, archiveText, firstResultPath)
	assert.Contains(t, archiveText, "FIRST-HEAD")
	assert.Contains(t, archiveText, "FIRST-TAIL")
	assert.NotContains(t, archiveText, "MIDDLE-CANARY", "subsequent archive must contain only the preview and reference, never the original body")

	firstPublished, err := os.ReadFile(firstResultPath)
	require.NoError(t, err)
	assert.Equal(t, []byte(contentFirst), firstPublished, "original result file must survive later compactions")
	assert.Contains(t, string(firstPublished), "MIDDLE-CANARY")
	secondPublished, err := os.ReadFile(secondResultPath)
	require.NoError(t, err)
	assert.Equal(t, []byte(contentSecond), secondPublished)
	_, err = os.Stat(filepath.Join(sessionDir, "repeat_session_result_003.txt"))
	assert.True(t, errors.Is(err, os.ErrNotExist))
	entries, err := os.ReadDir(sessionDir)
	require.NoError(t, err)
	assert.Len(t, entries, 3, "only the transcript and two result files exist in the shared directory")
	assertNoTemporaryArchiveFiles(t, sessionDir)
}

func TestSummaryRewriter_PreservesPublishedFilesAfterSessionExit(t *testing.T) {
	limits := offloadLimits(t, 550)
	state := fixedDensityState(0.45)
	layout := NewForkLayout(ForkCounts{ProtectedStatic: 1, ProtectedTask: 1})
	contentFirst := fixedWidth("SESSION-EXIT-FIRST-", 2000)
	historyFirst := []llms.MessageContent{
		sys("SYSTEM"), human("TASK"),
		offloadToolCallMessage("call-exit", "read_file", `{"k":"v"}`, ""),
		toolResp("call-exit", "read_file", contentFirst),
	}
	inputFirst, _, _ := offloadTestInput(t, limits, state, RequestShape{}, historyFirst, layout, 2)

	dir := shortTempDir(t)
	firstRewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return nil }},
		ArchiveDir:    dir,
		Identity:      "exit/session",
	})
	require.NoError(t, err)
	firstResult, err := firstRewriter.Rewrite(t.Context(), inputFirst)
	require.NoError(t, err)
	firstPath := filepath.Join(dir, "exit_session", "exit_session_result_001.txt")
	assert.Contains(t, toolResponseOf(t, firstResult.History[3]).Content, firstPath)
	firstRewriter = nil
	_ = firstRewriter

	contentSecond := fixedWidth("SESSION-EXIT-SECOND-", 2000)
	historySecond := []llms.MessageContent{
		sys("SYSTEM"), human("TASK"),
		offloadToolCallMessage("call-exit-2", "read_file", `{"k":"v"}`, ""),
		toolResp("call-exit-2", "read_file", contentSecond),
	}
	inputSecond, _, _ := offloadTestInput(t, limits, state, RequestShape{}, historySecond, layout, 2)
	secondRewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return nil }},
		ArchiveDir:    dir,
		Identity:      "exit/session",
	})
	require.NoError(t, err)
	secondResult, err := secondRewriter.Rewrite(t.Context(), inputSecond)
	require.NoError(t, err)
	secondPath := filepath.Join(dir, "exit_session_2", "exit_session_result_001.txt")
	assert.Contains(t, toolResponseOf(t, secondResult.History[3]).Content, secondPath)
	assert.NotEqual(t, filepath.Dir(firstPath), filepath.Dir(secondPath))

	publishedFirst, err := os.ReadFile(firstPath)
	require.NoError(t, err)
	assert.Equal(t, []byte(contentFirst), publishedFirst, "previous session files must stay intact after session exit")
	publishedSecond, err := os.ReadFile(secondPath)
	require.NoError(t, err)
	assert.Equal(t, []byte(contentSecond), publishedSecond)

	thirdRewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return nil }},
		ArchiveDir:    dir,
		Identity:      "other/session",
	})
	require.NoError(t, err)
	thirdResult, err := thirdRewriter.Rewrite(t.Context(), inputSecond)
	require.NoError(t, err)
	thirdPath := filepath.Join(dir, "other_session", "other_session_result_001.txt")
	assert.Contains(t, toolResponseOf(t, thirdResult.History[3]).Content, thirdPath)
	assert.NotEqual(t, filepath.Dir(secondPath), filepath.Dir(thirdPath))
	publishedFirstAgain, err := os.ReadFile(firstPath)
	require.NoError(t, err)
	assert.Equal(t, []byte(contentFirst), publishedFirstAgain)
}

func TestSession_OffloadTerminalFailuresAreDistinctFromStorm(t *testing.T) {
	limits := offloadLimits(t, 550)
	state := fixedDensityState(0.45)
	layout := NewForkLayout(ForkCounts{ProtectedStatic: 1, ProtectedTask: 1})
	prefix := []llms.MessageContent{sys("SYSTEM"), human("TASK")}

	newSession := func(t *testing.T, rewriter Rewriter) *Session {
		t.Helper()
		session, err := NewSession(SessionConfig{
			Limits: limits, Calibration: state, Layout: layout, Shape: RequestShape{},
			Rewriter: rewriter, Identity: "session-offload", ChatID: 9,
		})
		require.NoError(t, err)
		history := cloneHistoryForRewrite(prefix)
		require.NoError(t, session.BeforeRequest(t.Context(), &history))
		return session
	}

	t.Run("successful offload commits preview", func(t *testing.T) {
		dir := shortTempDir(t)
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return nil }},
			ArchiveDir:    dir,
			Identity:      "session/success",
		})
		require.NoError(t, err)
		session := newSession(t, rewriter)
		content := fixedWidth("SESSION-OFFLOAD-", 2000)
		history := append(cloneHistoryForRewrite(prefix),
			offloadToolCallMessage("call-session", "read_file", `{"k":"v"}`, ""),
			toolResp("call-session", "read_file", content),
		)
		require.NoError(t, session.BeforeRequest(t.Context(), &history))
		require.Len(t, history, 4)
		assert.Equal(t, len(prefix), session.WorkingStart())
		response := toolResponseOf(t, history[3])
		assert.True(t, strings.HasPrefix(response.Content, offloadedToolResultMarker))
		expectedPath := filepath.Join(dir, "session_success", "session_success_result_001.txt")
		assert.Contains(t, response.Content, expectedPath)
		published, err := os.ReadFile(expectedPath)
		require.NoError(t, err)
		assert.Equal(t, []byte(content), published)
		assert.True(t, session.pending.valid)
	})

	t.Run("storage failure is terminal and not storm", func(t *testing.T) {
		dir := shortTempDir(t)
		publisher, err := newSessionArchiveWriter(dir, "session/storage")
		require.NoError(t, err)
		publisher.renameFile = func(string, string) error {
			return errors.New("injected storage failure")
		}
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return nil }},
			ArchiveWriter: publisher,
			ResultWriter:  publisher,
			ArchiveDir:    dir,
			Identity:      "session/storage",
		})
		require.NoError(t, err)
		session := newSession(t, rewriter)
		history := append(cloneHistoryForRewrite(prefix),
			offloadToolCallMessage("call-storage", "read_file", `{"k":"v"}`, ""),
			toolResp("call-storage", "read_file", fixedWidth("STORAGE-CONTENT-", 2000)),
		)
		original := cloneHistoryForRewrite(history)
		err = session.BeforeRequest(t.Context(), &history)
		require.Error(t, err)
		assert.ErrorIs(t, err, lightweight.ErrCompactionStorageFailed)
		assert.False(t, errors.Is(err, lightweight.ErrCompactionStorm))
		assert.False(t, errors.Is(err, lightweight.ErrMandatoryBudgetExceeded))
		assert.Equal(t, original, history)
	})

	t.Run("irreducible context is terminal budget error not storm", func(t *testing.T) {
		dir := filepath.Join(t.TempDir(), "irreducible")
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return nil }},
			ArchiveDir:    dir,
			Identity:      "session/irreducible",
		})
		require.NoError(t, err)
		session := newSession(t, rewriter)
		history := append(cloneHistoryForRewrite(prefix), human(fixedWidth("IRREDUCIBLE-TASK-", 3000)))
		original := cloneHistoryForRewrite(history)
		err = session.BeforeRequest(t.Context(), &history)
		require.Error(t, err)
		assert.ErrorIs(t, err, lightweight.ErrMandatoryBudgetExceeded)
		assert.False(t, errors.Is(err, lightweight.ErrCompactionStorm))
		assert.False(t, errors.Is(err, lightweight.ErrCompactionStorageFailed))
		assert.Equal(t, original, history)
		assert.NoDirExists(t, dir)
	})
}

type offloadFakeResultWriter struct {
	estimatePath  string
	publishPath   string
	estimateCalls int
	writeCalls    int
}

func (w *offloadFakeResultWriter) EstimateResultPath(ctx context.Context, _ int) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	w.estimateCalls++
	return w.estimatePath, nil
}

func (w *offloadFakeResultWriter) WriteResult(ctx context.Context, content []byte) (ArchiveReference, error) {
	if err := ctx.Err(); err != nil {
		return ArchiveReference{}, err
	}
	if err := os.MkdirAll(filepath.Dir(w.publishPath), 0o700); err != nil {
		return ArchiveReference{}, err
	}
	if err := os.WriteFile(w.publishPath, content, 0o600); err != nil {
		return ArchiveReference{}, err
	}
	w.writeCalls++
	return ArchiveReference{Path: w.publishPath}, nil
}

func TestSummaryRewriter_OffloadRevalidatesDivergentPublishedPath(t *testing.T) {
	state := fixedDensityState(0.45)
	content := fixedWidth("DIVERGENT-RESULT-", 2600)
	history := []llms.MessageContent{
		sys("SYSTEM"),
		human("TASK"),
		offloadToolCallMessage("call-divergent", "read_file", `{"k":"v"}`, ""),
		toolResp("call-divergent", "read_file", content),
	}
	layout := NewForkLayout(ForkCounts{ProtectedStatic: 1, ProtectedTask: 1})
	probePlanner := mustPlanner(t, offloadLimits(t, 500), state, RequestShape{})
	minimalHistory := func(path string) []llms.MessageContent {
		cloned := cloneHistoryForRewrite(history)
		response := toolResponseOf(t, cloned[3])
		response.Content = buildOffloadedToolResultContent(
			path, int64(len(content)), int64(len(content)), "", "",
		)
		cloned[3].Parts[0] = response
		return cloned
	}
	newPaths := func(t *testing.T) (base, shortPath, longPath string, shortSafe, longSafe int64) {
		t.Helper()
		base = shortTempDir(t)
		shortPath = filepath.Join(base, "short_session", "short_session_result_001.txt")
		longPath = filepath.Join(base, strings.Repeat("collision-", 20), "long_session_result_001.txt")
		require.Greater(t, len(longPath), len(shortPath)+150)
		shortProjection, err := probePlanner.Project(ProjectionInput{
			History: minimalHistory(shortPath), Layout: layout, UnseenStart: 2,
		})
		require.NoError(t, err)
		longProjection, err := probePlanner.Project(ProjectionInput{
			History: minimalHistory(longPath), Layout: layout, UnseenStart: 2,
		})
		require.NoError(t, err)
		shortSafe = shortProjection.Forecast.SafeTokens
		longSafe = longProjection.Forecast.SafeTokens
		require.Greater(t, longSafe, shortSafe+10)
		return base, shortPath, longPath, shortSafe, longSafe
	}
	newRewriter := func(t *testing.T, writer ResultWriter) *SummaryRewriter {
		t.Helper()
		rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
			SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return nil }},
			ResultWriter:  writer,
			ArchiveDir:    shortTempDir(t),
			Identity:      "divergent/session",
		})
		require.NoError(t, err)
		return rewriter
	}

	t.Run("longer actual path shrinks preview and still fits", func(t *testing.T) {
		_, shortPath, longPath, _, longSafe := newPaths(t)
		limits := offloadLimits(t, int(longSafe)+80)
		input, plan, planner := offloadTestInput(t, limits, state, RequestShape{}, history, layout, 2)
		require.Empty(t, plan.Regions)
		require.False(t, plan.FitsInputLimit)

		baselineWriter := &offloadFakeResultWriter{estimatePath: shortPath, publishPath: shortPath}
		baselineResult, err := newRewriter(t, baselineWriter).Rewrite(t.Context(), input)
		require.NoError(t, err)
		baselineResponse := toolResponseOf(t, baselineResult.History[3])
		baselineHead, baselineTail := offloadExtractHeadTail(t, baselineResponse.Content)
		baselinePreview := len(baselineHead) + len(baselineTail)
		baselineData, err := os.ReadFile(shortPath)
		require.NoError(t, err)
		assert.Equal(t, []byte(content), baselineData)

		divergentWriter := &offloadFakeResultWriter{estimatePath: shortPath, publishPath: longPath}
		divergentResult, err := newRewriter(t, divergentWriter).Rewrite(t.Context(), input)
		require.NoError(t, err)
		response := toolResponseOf(t, divergentResult.History[3])
		assert.Contains(t, response.Content, longPath)
		assert.NotContains(t, response.Content, shortPath)
		head, tail := offloadExtractHeadTail(t, response.Content)
		divergentPreview := len(head) + len(tail)
		assert.Less(t, divergentPreview, baselinePreview, "actual published collision path must reduce preview allocation")
		assert.Greater(t, divergentPreview, 0)
		finalProjection, err := planner.Project(ProjectionInput{
			History: divergentResult.History, Layout: divergentResult.Layout, UnseenStart: divergentResult.UnseenStart,
		})
		require.NoError(t, err)
		assert.True(t, planner.limits.Fits(finalProjection.Forecast.SafeTokens))
		assert.Equal(t, 1, divergentWriter.writeCalls)
		published, err := os.ReadFile(longPath)
		require.NoError(t, err)
		assert.Equal(t, []byte(content), published)
		info, err := os.Stat(longPath)
		require.NoError(t, err)
		assert.Equal(t, os.FileMode(0o600), info.Mode().Perm())
		baselineStill, err := os.ReadFile(shortPath)
		require.NoError(t, err)
		assert.Equal(t, []byte(content), baselineStill)
	})

	t.Run("actual path overflow is mandatory budget with published file kept", func(t *testing.T) {
		_, shortPath, longPath, shortSafe, longSafe := newPaths(t)
		inputLimit := int((shortSafe + longSafe) / 2)
		require.Greater(t, int64(inputLimit), shortSafe)
		require.Less(t, int64(inputLimit), longSafe)
		limits := offloadLimits(t, inputLimit)
		input, plan, _ := offloadTestInput(t, limits, state, RequestShape{}, history, layout, 2)
		require.Empty(t, plan.Regions)
		require.False(t, plan.FitsInputLimit)
		original := cloneHistoryForRewrite(input.History)

		writer := &offloadFakeResultWriter{estimatePath: shortPath, publishPath: longPath}
		result, err := newRewriter(t, writer).Rewrite(t.Context(), input)
		require.Error(t, err)
		assert.Nil(t, result.History)
		assert.ErrorIs(t, err, lightweight.ErrMandatoryBudgetExceeded)
		assert.False(t, errors.Is(err, lightweight.ErrCompactionStorageFailed))
		assert.Contains(t, err.Error(), "minimal tool-result offload metadata with published paths still exceeds the input limit")
		assert.NotContains(t, err.Error(), "DIVERGENT-RESULT-")
		assert.Equal(t, original, input.History)
		assert.Equal(t, 1, writer.estimateCalls)
		assert.Equal(t, 1, writer.writeCalls)
		published, err := os.ReadFile(longPath)
		require.NoError(t, err)
		assert.Equal(t, []byte(content), published, "published file must remain usable after mandatory budget rejection")
		info, err := os.Stat(longPath)
		require.NoError(t, err)
		assert.Equal(t, os.FileMode(0o600), info.Mode().Perm())
		_, err = os.Stat(shortPath)
		assert.True(t, errors.Is(err, os.ErrNotExist))
	})
}

func TestSummaryRewriter_NoOffloadAtExactInputLimit(t *testing.T) {
	state := fixedDensityState(0.45)
	content := fixedWidth("BOUNDARY-RESULT-", 2000)
	history := []llms.MessageContent{
		sys("SYSTEM"),
		human("TASK"),
		offloadToolCallMessage("call-boundary", "read_file", `{"k":"v"}`, ""),
		toolResp("call-boundary", "read_file", content),
	}
	layout := NewForkLayout(ForkCounts{ProtectedStatic: 1, ProtectedTask: 1})
	probePlanner := mustPlanner(t, offloadLimits(t, 500), state, RequestShape{})
	projection, err := probePlanner.Project(ProjectionInput{
		History: history, Layout: layout, UnseenStart: 2,
	})
	require.NoError(t, err)
	exactLimit := int(projection.Forecast.SafeTokens)
	limits := offloadLimits(t, exactLimit)
	input, plan, _ := offloadTestInput(t, limits, state, RequestShape{}, history, layout, 2)
	require.True(t, plan.Triggered)
	require.True(t, plan.FitsInputLimit)
	require.Equal(t, int64(exactLimit), plan.Before.Forecast.SafeTokens)
	require.Empty(t, plan.Regions)

	root := filepath.Join(t.TempDir(), "boundary-archive")
	writer := &offloadFakeResultWriter{
		estimatePath: filepath.Join(root, "session", "session_result_001.txt"),
		publishPath:  filepath.Join(root, "session", "session_result_001.txt"),
	}
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return nil }},
		ResultWriter:  writer,
		ArchiveDir:    root,
		Identity:      "boundary",
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	assert.Nil(t, result.History)
	assert.Zero(t, writer.estimateCalls)
	assert.Zero(t, writer.writeCalls)
	assert.NoDirExists(t, root)
}

func TestSummaryRewriter_OffloadsResultStartingWithPreviewMarker(t *testing.T) {
	limits := offloadLimits(t, 700)
	state := fixedDensityState(0.45)
	originalContent := fmt.Sprintf("%s\nOriginal tool result bytes: 1 %s", offloadedToolResultMarker, fixedWidth("LEGITIMATE-", 2000))
	require.True(t, strings.HasPrefix(originalContent, offloadedToolResultMarker))

	history := []llms.MessageContent{
		sys("SYSTEM"),
		human("TASK"),
		offloadToolCallMessage("call-marker", "read_file", `{"k":"v"}`, ""),
		toolResp("call-marker", "read_file", originalContent),
	}
	layout := NewForkLayout(ForkCounts{ProtectedStatic: 1, ProtectedTask: 1})
	input, plan, planner := offloadTestInput(t, limits, state, RequestShape{}, history, layout, 2)
	require.Empty(t, plan.Regions)
	require.False(t, plan.FitsInputLimit)
	require.Len(t, collectToolResponseCandidates(history, nil), 1)

	dir := shortTempDir(t)
	rewriter, err := NewSummaryRewriter(SummaryRewriterConfig{
		SummaryRunner: &rwTestRunner{op: func() SummaryOperation { return nil }},
		ArchiveDir:    dir,
		Identity:      "marker/session",
	})
	require.NoError(t, err)
	result, err := rewriter.Rewrite(t.Context(), input)
	require.NoError(t, err)
	require.NotNil(t, result.History)
	response := toolResponseOf(t, result.History[3])
	expectedPath := filepath.Join(dir, "marker_session", "marker_session_result_001.txt")
	assert.Contains(t, response.Content, expectedPath)
	assert.True(t, result.previews[3])
	assert.Empty(t, collectToolResponseCandidates(result.History, result.previews), "published preview must be skipped on later compactions")
	published, err := os.ReadFile(expectedPath)
	require.NoError(t, err)
	assert.Equal(t, []byte(originalContent), published)
	finalProjection, err := planner.Project(ProjectionInput{
		History: result.History, Layout: result.Layout, UnseenStart: result.UnseenStart,
	})
	require.NoError(t, err)
	assert.True(t, planner.limits.Fits(finalProjection.Forecast.SafeTokens))
}
