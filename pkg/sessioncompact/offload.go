package sessioncompact

import (
	"context"
	"fmt"
	"path/filepath"
	"sort"
	"strings"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

const offloadedToolResultMarker = "[PARTIAL TOOL RESULT PREVIEW: session compaction offloaded the full tool output]"

type toolResponseLocation struct {
	messageIndex int
	partIndex    int
	cachedDepth  int
}

type offloadCandidate struct {
	savings       float64
	loc           toolResponseLocation
	content       string
	originalBytes int64
}

type offloadSelected struct {
	loc             toolResponseLocation
	content         string
	originalBytes   int64
	resultPath      string
	maxPreviewBytes int64
	head            string
	tail            string
	finalContent    string
}

func collectToolResponseCandidates(history []llms.MessageContent, previews map[int]bool) []offloadCandidate {
	candidates := make([]offloadCandidate, 0)
	for messageIndex, message := range history {
		if previews[messageIndex] || message.Role != llms.ChatMessageTypeTool {
			continue
		}
		for partIndex, part := range message.Parts {
			collectToolResponseParts(&candidates, part, messageIndex, partIndex, 0)
		}
	}
	return candidates
}

func collectToolResponseParts(
	candidates *[]offloadCandidate,
	part llms.ContentPart,
	messageIndex, partIndex, cachedDepth int,
) {
	switch typed := part.(type) {
	case llms.ToolCallResponse:
		if len(typed.Content) == 0 {
			return
		}
		*candidates = append(*candidates, offloadCandidate{
			loc: toolResponseLocation{
				messageIndex: messageIndex,
				partIndex:    partIndex,
				cachedDepth:  cachedDepth,
			},
			content:       typed.Content,
			originalBytes: int64(len(typed.Content)),
		})
	case llms.CachedContent:
		collectToolResponseParts(candidates, typed.ContentPart, messageIndex, partIndex, cachedDepth+1)
	}
}

func buildOffloadedToolResultContent(
	path string,
	originalBytes, omittedBytes int64,
	head, tail string,
) string {
	var sb strings.Builder
	sb.WriteString(offloadedToolResultMarker)
	fmt.Fprintf(&sb, "\nOriginal tool result bytes: %d", originalBytes)
	fmt.Fprintf(&sb, "\nOmitted from this preview: %d bytes", omittedBytes)
	fmt.Fprintf(&sb, "\nFull tool result file (absolute path): %s", path)
	sb.WriteString("\nThis is partial tool output. Use the configured MCP file-reading tools to read only the selected portions or needed ranges from the saved file; do not assume this preview is complete.")
	sb.WriteString("\nHead:\n")
	sb.WriteString(head)
	sb.WriteString("\nTail:\n")
	sb.WriteString(tail)
	return sb.String()
}

func splitOffloadPreview(content string, previewBytes int64) (string, string) {
	if previewBytes <= 0 || content == "" {
		return "", ""
	}
	if previewBytes >= int64(len(content)) {
		return content, ""
	}
	preview := int(previewBytes)
	headBudget := (preview + 1) / 2
	tailBudget := preview - headBudget
	headLen := validUTF8HeadLength(content, headBudget)
	tailStart := validUTF8TailStart(content, len(content)-tailBudget)
	if tailStart < headLen {
		tailStart = headLen
	}
	if tailStart > len(content) {
		tailStart = len(content)
	}
	return content[:headLen], content[tailStart:]
}

func validUTF8HeadLength(content string, budget int) int {
	if budget <= 0 {
		return 0
	}
	if budget >= len(content) {
		return len(content)
	}
	length := budget
	for length > 0 && !utf8.RuneStart(content[length]) {
		length--
	}
	return length
}

func validUTF8TailStart(content string, start int) int {
	if start < 0 {
		start = 0
	}
	if start > len(content) {
		return len(content)
	}
	for start < len(content) && !utf8.RuneStart(content[start]) {
		start++
	}
	return start
}

func applyByteDelta(base, delta int64) (int64, error) {
	if delta >= 0 {
		return addSize(base, delta)
	}
	return subtractSize(base, -delta)
}

func projectOffload(planner *Planner, base Projection, totalDelta int64) (Projection, error) {
	totalBytes, err := applyByteDelta(base.TotalBytes, totalDelta)
	if err != nil {
		return Projection{}, fmt.Errorf("apply total offload byte delta: %w", err)
	}
	protectedBytes, err := applyByteDelta(base.ProtectedBytes, totalDelta)
	if err != nil {
		return Projection{}, fmt.Errorf("apply protected offload byte delta: %w", err)
	}
	if protectedBytes > totalBytes {
		return Projection{}, fmt.Errorf("projected protected bytes %d exceed total bytes %d", protectedBytes, totalBytes)
	}
	return planner.projectSizes(totalBytes, protectedBytes, base.removedAnchorBytes)
}

func isProtectedCandidateMessage(resolved resolvedLayout, unseenStart, index int) bool {
	if index >= unseenStart {
		return true
	}
	for _, kind := range []SegmentKind{
		SegmentProtectedStatic,
		SegmentProtectedPinnedMemory,
		SegmentProtectedExamples,
		SegmentProtectedTask,
	} {
		if !resolved.has(kind) {
			continue
		}
		span := resolved.spanOf(kind)
		if index >= span.start && index < span.end {
			return true
		}
	}
	return false
}

func distributePreviewBytes(total int64, caps []int64) []int64 {
	shares := make([]int64, len(caps))
	if total <= 0 || len(caps) == 0 {
		return shares
	}
	remaining := total
	for remaining > 0 {
		active := int64(0)
		for i := range caps {
			if shares[i] < caps[i] {
				active++
			}
		}
		if active == 0 {
			break
		}
		per := remaining / active
		if per == 0 {
			per = 1
		}
		allocated := false
		for i := range caps {
			if remaining == 0 {
				break
			}
			if shares[i] >= caps[i] {
				continue
			}
			add := per
			if room := caps[i] - shares[i]; add > room {
				add = room
			}
			if add > remaining {
				add = remaining
			}
			if add <= 0 {
				continue
			}
			shares[i] += add
			remaining -= add
			allocated = true
		}
		if !allocated {
			break
		}
	}
	return shares
}

func sumPreviewCaps(caps []int64) (int64, error) {
	var total int64
	for _, capBytes := range caps {
		next, err := addSize(total, capBytes)
		if err != nil {
			return 0, err
		}
		total = next
	}
	return total, nil
}

func applyOffloadReplacements(
	history []llms.MessageContent,
	replacements []offloadSelected,
) error {
	for _, replacement := range replacements {
		loc := replacement.loc
		if loc.messageIndex < 0 || loc.messageIndex >= len(history) {
			return fmt.Errorf("offload message index %d is outside history length %d", loc.messageIndex, len(history))
		}
		message := &history[loc.messageIndex]
		if loc.partIndex < 0 || loc.partIndex >= len(message.Parts) {
			return fmt.Errorf("offload part index %d is outside message %d part count %d", loc.partIndex, loc.messageIndex, len(message.Parts))
		}
		part, ok := replaceToolResponsePart(message.Parts[loc.partIndex], loc.cachedDepth, replacement.finalContent)
		if !ok {
			return fmt.Errorf("offload target at message %d part %d is not a tool response", loc.messageIndex, loc.partIndex)
		}
		message.Parts[loc.partIndex] = part
	}
	return nil
}

func replaceToolResponsePart(part llms.ContentPart, cachedDepth int, content string) (llms.ContentPart, bool) {
	if cachedDepth == 0 {
		response, ok := part.(llms.ToolCallResponse)
		if !ok {
			return part, false
		}
		response.Content = content
		return response, true
	}
	cached, ok := part.(llms.CachedContent)
	if !ok {
		return part, false
	}
	inner, ok := replaceToolResponsePart(cached.ContentPart, cachedDepth-1, content)
	if !ok {
		return part, false
	}
	cached.ContentPart = inner
	return cached, true
}

func projectMinimalOffload(planner *Planner, base Projection, item offloadCandidate, path string, unseen int) (Projection, error) {
	if planner.calibration.HasAnchor && item.loc.messageIndex < unseen {
		base.removedAnchorBytes += item.originalBytes
	}
	minimal := buildOffloadedToolResultContent(path, item.originalBytes, item.originalBytes, "", "")
	return projectOffload(planner, base, int64(len(minimal))-item.originalBytes)
}

func rankOffloads(planner *Planner, candidate assembledCandidate, resolved resolvedLayout, items []offloadCandidate, path string) error {
	for i, item := range items {
		if !isProtectedCandidateMessage(resolved, candidate.unseenStart, item.loc.messageIndex) {
			continue
		}
		projection, err := projectMinimalOffload(planner, candidate.projection, item, path, candidate.unseenStart)
		if err != nil {
			return err
		}
		if projection.TotalBytes < candidate.projection.TotalBytes {
			items[i].savings = candidate.projection.conservativeTokens() - projection.conservativeTokens()
		}
	}
	sort.SliceStable(items, func(i, j int) bool { return items[i].savings > items[j].savings })
	return nil
}

func (r *SummaryRewriter) maybeOffloadToolResults(
	ctx context.Context,
	planner *Planner,
	candidate assembledCandidate,
	stats *summaryStats,
) (assembledCandidate, error) {
	if planner.limits.Fits(candidate.projection.Forecast.SafeTokens) {
		return candidate, nil
	}
	if err := ctx.Err(); err != nil {
		return assembledCandidate{}, sessionCanceledError(err)
	}
	resolved, err := resolveLayout(candidate.layout, len(candidate.history))
	if err != nil {
		return assembledCandidate{}, fmt.Errorf("resolve offload layout: %w", err)
	}
	candidates := collectToolResponseCandidates(candidate.history, candidate.previews)
	if len(candidates) == 0 {
		return assembledCandidate{}, r.mandatoryBudgetError(
			planner, candidate.history, resolved, candidate.projection,
			"no offloadable tool results remain",
			stats,
		)
	}
	originalProjection := candidate.projection
	selected := make([]offloadSelected, 0, len(candidates))
	lastProjection := originalProjection
	fitsAfterSelection := false

	for i := range candidates {
		resultPath, err := r.results.EstimateResultPath(ctx, len(selected))
		if err != nil {
			if ctxErr := ctx.Err(); ctxErr != nil {
				return assembledCandidate{}, sessionCanceledError(ctxErr)
			}
			if isSummaryCancellation(err) {
				return assembledCandidate{}, err
			}
			r.logWithAttempt(stats.attempt).
				WithString("reason", "result_path_failed").
				WithString("error_category", lightweight.SafeErrorCategory(err)).
				Error("session compaction could not size tool result file path")
			return assembledCandidate{}, fmt.Errorf("%w: estimate tool result path: %w", lightweight.ErrCompactionStorageFailed, err)
		}
		// A preview costs new bytes. Measured bodies only earn low-side
		// removal credit, whereas unseen bytes were never in the anchor.
		if i == 0 {
			if err := rankOffloads(planner, candidate, resolved, candidates, resultPath); err != nil {
				return assembledCandidate{}, err
			}
		}
		item := candidates[i]
		if item.savings <= 0 {
			break
		}
		projection, err := projectMinimalOffload(planner, lastProjection, item, resultPath, candidate.unseenStart)
		if err != nil {
			return assembledCandidate{}, err
		}
		if projection.TotalBytes >= lastProjection.TotalBytes || projection.conservativeTokens() >= lastProjection.conservativeTokens() {
			continue
		}
		selected = append(selected, offloadSelected{
			loc:           item.loc,
			content:       item.content,
			originalBytes: item.originalBytes,
			resultPath:    resultPath,
		})
		originalProjection.removedAnchorBytes = projection.removedAnchorBytes
		lastProjection = projection
		if planner.limits.Fits(projection.Forecast.SafeTokens) {
			fitsAfterSelection = true
			break
		}
	}
	if !fitsAfterSelection {
		if len(selected) == 0 {
			return assembledCandidate{}, r.mandatoryBudgetError(
				planner, candidate.history, resolved, originalProjection,
				"no tool result can be replaced without increasing request size",
				stats,
			)
		}
		return assembledCandidate{}, r.mandatoryBudgetError(
			planner, candidate.history, resolved, lastProjection,
			"minimal tool-result offload metadata still exceeds the input limit",
			stats,
		)
	}

	if err := ctx.Err(); err != nil {
		return assembledCandidate{}, sessionCanceledError(err)
	}
	// Only claim storage after a feasible selection. A competing session
	// can take the estimated directory before publication. Once claimed,
	// paths are stable and at most one new selection is needed.
	if writer, ok := r.results.(*sessionArchiveWriter); ok {
		dir, err := writer.claimResultDir()
		if err != nil {
			return assembledCandidate{}, fmt.Errorf("%w: claim result directory: %w", lightweight.ErrCompactionStorageFailed, err)
		}
		if dir != filepath.Dir(selected[0].resultPath) {
			return r.maybeOffloadToolResults(ctx, planner, candidate, stats)
		}
	}
	for i := range selected {
		if err := ctx.Err(); err != nil {
			return assembledCandidate{}, sessionCanceledError(err)
		}
		ref, err := r.results.WriteResult(ctx, []byte(selected[i].content))
		if err != nil {
			if ctxErr := ctx.Err(); ctxErr != nil {
				return assembledCandidate{}, sessionCanceledError(ctxErr)
			}
			if isSummaryCancellation(err) {
				return assembledCandidate{}, err
			}
			r.logWithAttempt(stats.attempt).
				WithString("reason", "result_write_failed").
				WithString("error_category", lightweight.SafeErrorCategory(err)).
				Error("session compaction could not publish tool result file")
			return assembledCandidate{}, fmt.Errorf("%w: publish tool result file: %w", lightweight.ErrCompactionStorageFailed, err)
		}
		if strings.TrimSpace(ref.Path) == "" {
			writeErr := fmt.Errorf("result writer returned an empty path")
			r.logWithAttempt(stats.attempt).
				WithString("reason", "result_write_failed").
				WithString("error_category", lightweight.SafeErrorCategory(writeErr)).
				Error("session compaction could not publish tool result file")
			return assembledCandidate{}, fmt.Errorf("%w: publish tool result file: %w", lightweight.ErrCompactionStorageFailed, writeErr)
		}
		absPath, err := filepath.Abs(ref.Path)
		if err != nil {
			writeErr := fmt.Errorf("resolve result file path %q: %w", ref.Path, err)
			r.logWithAttempt(stats.attempt).
				WithString("reason", "result_write_failed").
				WithString("error_category", lightweight.SafeErrorCategory(writeErr)).
				Error("session compaction could not publish tool result file")
			return assembledCandidate{}, fmt.Errorf("%w: publish tool result file: %w", lightweight.ErrCompactionStorageFailed, writeErr)
		}
		selected[i].resultPath = absPath
		stats.resultFiles++
	}

	var actualTotalDelta int64
	for i := range selected {
		minimalContent := buildOffloadedToolResultContent(
			selected[i].resultPath,
			selected[i].originalBytes, selected[i].originalBytes,
			"", "",
		)
		delta := int64(len(minimalContent)) - selected[i].originalBytes
		if delta >= 0 {
			return assembledCandidate{}, r.mandatoryBudgetError(
				planner, candidate.history, resolved, originalProjection,
				"published tool-result metadata cannot shrink the response",
				stats,
			)
		}
		maxPreviewBytes := selected[i].originalBytes - int64(len(minimalContent)) - 1
		if maxPreviewBytes < 0 {
			maxPreviewBytes = 0
		}
		selected[i].maxPreviewBytes = maxPreviewBytes
		actualTotalDelta += delta
	}
	minimalActualProjection, err := projectOffload(
		planner, originalProjection, actualTotalDelta,
	)
	if err != nil {
		return assembledCandidate{}, fmt.Errorf("project published tool-result offload metadata: %w", err)
	}
	if !planner.limits.Fits(minimalActualProjection.Forecast.SafeTokens) {
		return assembledCandidate{}, r.mandatoryBudgetError(
			planner, candidate.history, resolved, minimalActualProjection,
			"minimal tool-result offload metadata with published paths still exceeds the input limit",
			stats,
		)
	}

	caps := make([]int64, len(selected))
	for i := range selected {
		caps[i] = selected[i].maxPreviewBytes
	}
	totalCap, err := sumPreviewCaps(caps)
	if err != nil {
		return assembledCandidate{}, fmt.Errorf("size tool-result preview budget: %w", err)
	}
	previewProjection := func(totalPreview int64) (Projection, bool, error) {
		projection, err := projectOffload(planner, originalProjection, actualTotalDelta+totalPreview)
		if err != nil {
			return Projection{}, false, err
		}
		return projection, planner.limits.Fits(projection.Forecast.SafeTokens), nil
	}
	low, high := int64(0), totalCap
	var maxPreviewTotal int64
	for low <= high {
		mid := low + (high-low)/2
		_, fits, err := previewProjection(mid)
		if err != nil {
			return assembledCandidate{}, fmt.Errorf("project tool-result preview allocation: %w", err)
		}
		if fits {
			maxPreviewTotal = mid
			low = mid + 1
			continue
		}
		high = mid - 1
	}
	shares := distributePreviewBytes(maxPreviewTotal, caps)
	for i := range selected {
		head, tail := splitOffloadPreview(selected[i].content, shares[i])
		omittedBytes := selected[i].originalBytes - int64(len(head)) - int64(len(tail))
		if omittedBytes < 0 {
			omittedBytes = 0
		}
		selected[i].head = head
		selected[i].tail = tail
		selected[i].finalContent = buildOffloadedToolResultContent(
			selected[i].resultPath,
			selected[i].originalBytes, omittedBytes,
			head, tail,
		)
	}

	if err := ctx.Err(); err != nil {
		return assembledCandidate{}, sessionCanceledError(err)
	}
	if err := applyOffloadReplacements(candidate.history, selected); err != nil {
		return assembledCandidate{}, fmt.Errorf("apply tool-result offload replacements: %w", err)
	}
	if candidate.previews == nil {
		candidate.previews = make(map[int]bool)
	}
	for _, item := range selected {
		candidate.previews[item.loc.messageIndex] = true
	}
	finalProjection, err := planner.Project(ProjectionInput{
		removedAnchorBytes: originalProjection.removedAnchorBytes,
		History:            candidate.history,
		Layout:             candidate.layout,
		UnseenStart:        candidate.unseenStart,
	})
	if err != nil {
		return assembledCandidate{}, fmt.Errorf("project final offloaded candidate: %w", err)
	}
	if !planner.limits.Fits(finalProjection.Forecast.SafeTokens) {
		return assembledCandidate{}, r.mandatoryBudgetError(
			planner, candidate.history, resolved, finalProjection,
			"offloaded candidate still exceeds the input limit",
			stats,
		)
	}
	candidate.projection = finalProjection
	if err := ctx.Err(); err != nil {
		return assembledCandidate{}, sessionCanceledError(err)
	}
	for i := range selected {
		omittedBytes := selected[i].originalBytes - int64(len(selected[i].head)) - int64(len(selected[i].tail))
		r.logWithAttempt(stats.attempt).
			WithString("path", selected[i].resultPath).
			WithInt64("original_bytes", selected[i].originalBytes).
			WithInt64("omitted_bytes", omittedBytes).
			Info("session compaction offloaded tool result to file")
	}
	return candidate, nil
}

func (r *SummaryRewriter) mandatoryBudgetError(
	planner *Planner,
	history []llms.MessageContent,
	resolved resolvedLayout,
	projection Projection,
	detail string,
	stats *summaryStats,
) error {
	breakdown := offloadBudgetTokens(planner, history, resolved)
	r.logWithAttempt(stats.attempt).
		WithString("reason", "mandatory_budget").
		WithString("detail", detail).
		WithInt64("safe_tokens", projection.Forecast.SafeTokens).
		WithInt("input_limit_tokens", planner.limits.InputLimitTokens).
		WithInt("context_tokens", planner.limits.ContextTokens).
		WithInt64("tool_schema_tokens", breakdown.toolSchemaTokens).
		WithInt64("protected_context_tokens", breakdown.protectedContextTokens).
		WithInt64("task_tokens", breakdown.taskTokens).
		WithInt64("tool_argument_tokens", breakdown.toolArgumentTokens).
		WithInt64("reasoning_tokens", breakdown.reasoningTokens).
		WithInt64("remaining_tool_result_tokens", breakdown.remainingToolResultTokens).
		Error("session compaction cannot fit mandatory content")
	return fmt.Errorf(
		"%w: mandatory content remains too large after ordinary reduction and tool-result offloading (%s): safe_tokens=%d input_limit=%d context_tokens=%d tool_schema_tokens=%d protected_context_tokens=%d task_tokens=%d tool_argument_tokens=%d reasoning_tokens=%d remaining_tool_result_tokens=%d; protected task, system context, tool schemas, arguments, and reasoning are never truncated; reduce protected instructions or task size, or use a larger-context model",
		lightweight.ErrMandatoryBudgetExceeded,
		detail,
		projection.Forecast.SafeTokens,
		planner.limits.InputLimitTokens,
		planner.limits.ContextTokens,
		breakdown.toolSchemaTokens,
		breakdown.protectedContextTokens,
		breakdown.taskTokens,
		breakdown.toolArgumentTokens,
		breakdown.reasoningTokens,
		breakdown.remainingToolResultTokens,
	)
}

// offloadBudgetBreakdown reports central-density token estimates for
// explanatory budget fields. Components can overlap (for example tool
// arguments and reasoning inside protected or unseen messages) and omit
// message framing plus uncertainty margin, so they do not sum to safe_tokens.
type offloadBudgetBreakdown struct {
	toolSchemaTokens          int64
	protectedContextTokens    int64
	taskTokens                int64
	toolArgumentTokens        int64
	reasoningTokens           int64
	remainingToolResultTokens int64
}

func offloadBudgetTokens(
	planner *Planner,
	history []llms.MessageContent,
	resolved resolvedLayout,
) offloadBudgetBreakdown {
	density := planner.calibration.Density
	var protectedContextBytes int64
	var taskBytes int64
	for _, kind := range []SegmentKind{
		SegmentProtectedStatic,
		SegmentProtectedPinnedMemory,
		SegmentProtectedExamples,
	} {
		if !resolved.has(kind) {
			continue
		}
		span := resolved.spanOf(kind)
		protectedContextBytes += segmentCleanBytes(history, span)
	}
	if resolved.has(SegmentProtectedTask) {
		taskBytes = segmentCleanBytes(history, resolved.spanOf(SegmentProtectedTask))
	}
	return offloadBudgetBreakdown{
		toolSchemaTokens:          estimateBytesToTokens(planner.schemaBytes, density),
		protectedContextTokens:    estimateBytesToTokens(protectedContextBytes, density),
		taskTokens:                estimateBytesToTokens(taskBytes, density),
		toolArgumentTokens:        estimateBytesToTokens(toolArgumentBytes(history), density),
		reasoningTokens:           estimateBytesToTokens(reasoningBytes(history), density),
		remainingToolResultTokens: estimateBytesToTokens(toolResultContentBytes(history), density),
	}
}

func segmentCleanBytes(history []llms.MessageContent, span segmentSpan) int64 {
	var total int64
	for _, message := range history[span.start:span.end] {
		total += measureMessage(message, false)
	}
	return total
}

func estimateBytesToTokens(bytes int64, density float64) int64 {
	if bytes <= 0 {
		return 0
	}
	tokens, err := tokensForBytesCeil(bytes, density)
	if err != nil {
		return 0
	}
	return tokens
}

func toolArgumentBytes(history []llms.MessageContent) int64 {
	var total int64
	for _, message := range history {
		for _, part := range message.Parts {
			total += partToolArgumentBytes(part)
		}
	}
	return total
}

func partToolArgumentBytes(part llms.ContentPart) int64 {
	switch typed := part.(type) {
	case llms.ToolCall:
		if typed.FunctionCall == nil {
			return 0
		}
		return int64(len(typed.FunctionCall.Arguments))
	case llms.CachedContent:
		return partToolArgumentBytes(typed.ContentPart)
	default:
		return 0
	}
}

func reasoningBytes(history []llms.MessageContent) int64 {
	var total int64
	for _, message := range history {
		total += int64(len(message.ReasoningContent))
		for _, part := range message.Parts {
			total += partReasoningBytes(part)
		}
	}
	return total
}

func partReasoningBytes(part llms.ContentPart) int64 {
	switch typed := part.(type) {
	case llms.ThinkingContent:
		return int64(len(typed.Thinking)) + int64(len(typed.Signature))
	case llms.RedactedThinkingContent:
		return int64(len(typed.Data))
	case llms.CachedContent:
		return partReasoningBytes(typed.ContentPart)
	default:
		return 0
	}
}

func toolResultContentBytes(history []llms.MessageContent) int64 {
	var total int64
	for _, message := range history {
		for _, part := range message.Parts {
			total += partToolResultContentBytes(part)
		}
	}
	return total
}

func partToolResultContentBytes(part llms.ContentPart) int64 {
	switch typed := part.(type) {
	case llms.ToolCallResponse:
		return int64(len(typed.Content))
	case llms.CachedContent:
		return partToolResultContentBytes(typed.ContentPart)
	default:
		return 0
	}
}
