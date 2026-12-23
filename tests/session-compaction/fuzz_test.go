package sessioncompaction

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/contextestimator"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/sessioncompact"
)

const (
	fuzzModeBoundary = iota
	fuzzModeMultiCall
	fuzzModeRepeatedIDs
	fuzzModeEmptyBodies
	fuzzModeUnicode
	fuzzModeMissingResponse
	fuzzModeExtremeTiny
	fuzzModeExtremeLarge
	fuzzModeRepeatedRewrites
	fuzzModeArchiveFailure
	fuzzModeResultFailure
	fuzzModeOffload
	fuzzModeInvalidResponse
	fuzzModeZeroOneGroup
	fuzzModeRepeatedIdentical
	fuzzModeLargeInput
	fuzzModeCount
)

const (
	fuzzMaxPayloadBytes = 2048
	fuzzMaxBodyBytes    = 8192
	fuzzGeneratedPrefix = "FUZZ-GENERATED-SUMMARY"
	fuzzReminderPrefix  = "Earlier session history was compacted."
)

type fuzzArchiveWrite struct {
	path     string
	region   sessioncompact.RegionKind
	messages []llms.MessageContent
}

type fuzzResultWrite struct {
	path    string
	content []byte
}

type fuzzArchiveStore struct {
	mu              sync.Mutex
	identity        string
	nextArchive     int
	nextResult      int
	archives        []fuzzArchiveWrite
	results         []fuzzResultWrite
	archiveAttempts int
	resultAttempts  int
	failArchive     bool
	failResult      bool
}

func newFuzzArchiveStore(identity string) *fuzzArchiveStore {
	return &fuzzArchiveStore{identity: identity}
}

func (s *fuzzArchiveStore) archivePath(sequence int) string {
	return filepath.Join(
		"/offline-fuzz-archive",
		fmt.Sprintf("%s_%03d.md", s.identity, sequence),
	)
}

func (s *fuzzArchiveStore) resultPath(sequence int) string {
	return filepath.Join(
		"/offline-fuzz-archive",
		fmt.Sprintf("%s_result_%03d.txt", s.identity, sequence),
	)
}

func (s *fuzzArchiveStore) WriteRegion(
	ctx context.Context,
	region sessioncompact.RegionKind,
	removed []llms.MessageContent,
) (sessioncompact.ArchiveReference, error) {
	if err := ctx.Err(); err != nil {
		return sessioncompact.ArchiveReference{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.archiveAttempts++
	if s.failArchive {
		return sessioncompact.ArchiveReference{}, errors.New("offline fuzz archive publication failure")
	}
	s.nextArchive++
	path := s.archivePath(s.nextArchive)
	s.archives = append(s.archives, fuzzArchiveWrite{
		path:     path,
		region:   region,
		messages: cloneMessages(removed),
	})
	return sessioncompact.ArchiveReference{Path: path}, nil
}

func (s *fuzzArchiveStore) WriteResult(
	ctx context.Context,
	content []byte,
) (sessioncompact.ArchiveReference, error) {
	if err := ctx.Err(); err != nil {
		return sessioncompact.ArchiveReference{}, err
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	s.resultAttempts++
	if s.failResult {
		return sessioncompact.ArchiveReference{}, errors.New("offline fuzz result publication failure")
	}
	s.nextResult++
	path := s.resultPath(s.nextResult)
	s.results = append(s.results, fuzzResultWrite{
		path:    path,
		content: slices.Clone(content),
	})
	return sessioncompact.ArchiveReference{Path: path}, nil
}

func (s *fuzzArchiveStore) EstimateResultPath(ctx context.Context, offset int) (string, error) {
	if err := ctx.Err(); err != nil {
		return "", err
	}
	if offset < 0 {
		return "", fmt.Errorf("result path offset must be nonnegative, got %d", offset)
	}
	s.mu.Lock()
	defer s.mu.Unlock()
	return s.resultPath(s.nextResult + offset + 1), nil
}

func (s *fuzzArchiveStore) snapshot() (
	[]fuzzArchiveWrite,
	[]fuzzResultWrite,
	int,
	int,
) {
	s.mu.Lock()
	defer s.mu.Unlock()
	archives := make([]fuzzArchiveWrite, len(s.archives))
	for i, write := range s.archives {
		archives[i] = fuzzArchiveWrite{
			path:     write.path,
			region:   write.region,
			messages: cloneMessages(write.messages),
		}
	}
	results := make([]fuzzResultWrite, len(s.results))
	for i, result := range s.results {
		results[i] = fuzzResultWrite{
			path:    result.path,
			content: slices.Clone(result.content),
		}
	}
	return archives, results, s.archiveAttempts, s.resultAttempts
}

func (s *fuzzArchiveStore) hasResultContent(content []byte) (string, bool) {
	s.mu.Lock()
	defer s.mu.Unlock()
	for _, result := range s.results {
		if string(result.content) == string(content) {
			return result.path, true
		}
	}
	return "", false
}

type fuzzSummaryRunner struct{}

func (fuzzSummaryRunner) Begin() sessioncompact.SummaryOperation {
	return &fuzzSummaryOperation{
		target: sessioncompact.SummaryTarget{
			Name:      "fuzz-summary",
			Source:    "summarization",
			Capacity:  100000,
			MaxTokens: 100,
		},
	}
}

type fuzzSummaryOperation struct {
	target   sessioncompact.SummaryTarget
	rejected bool
}

func (o *fuzzSummaryOperation) Current() (sessioncompact.SummaryTarget, bool) {
	if o.rejected {
		return sessioncompact.SummaryTarget{}, false
	}
	return o.target, true
}

func (o *fuzzSummaryOperation) Generate(
	ctx context.Context,
	_ []llms.MessageContent,
) (sessioncompact.SummaryResult, error) {
	if err := ctx.Err(); err != nil {
		return sessioncompact.SummaryResult{}, err
	}
	return sessioncompact.SummaryResult{
		Text:   fuzzGeneratedPrefix,
		Target: o.target,
	}, nil
}

func (o *fuzzSummaryOperation) RejectCurrent(sessioncompact.SummaryFailureKind, error) {
	o.rejected = true
}

func fuzzBoundedPayload(data []byte) []byte {
	if len(data) > fuzzMaxPayloadBytes {
		return data[:fuzzMaxPayloadBytes]
	}
	return data
}

func fuzzRunePrefix(value string, maxBytes int) string {
	if maxBytes <= 0 {
		return ""
	}
	if len(value) <= maxBytes {
		return value
	}
	cut := maxBytes
	for cut > 0 && !utf8.RuneStart(value[cut]) {
		cut--
	}
	return value[:cut]
}

// Fixed fixture sizes are load-bearing for crossing policy thresholds and are
// passed explicitly by callers, so payload length cannot change fixture shape;
// payload only fills the requested size via truncation or padding.
func fuzzText(payload []byte, tag string, size int) string {
	if size <= 0 {
		return ""
	}
	prefix := fmt.Sprintf("%s:", tag)
	if len(prefix) >= size {
		return prefix[:size]
	}
	sanitized := strings.ToValidUTF8(string(payload), "?")
	remaining := size - len(prefix)
	sanitized = fuzzRunePrefix(sanitized, remaining)
	padding := remaining - len(sanitized)
	if padding < 0 {
		padding = 0
	}
	return fmt.Sprintf("%s%s%s", prefix, sanitized, strings.Repeat("z", padding))
}

func fuzzToolCallArgs(turn, slot int, payload []byte) string {
	pad := fuzzText(payload, fmt.Sprintf("arg-%d-%d", turn, slot), 32)
	return fmt.Sprintf(`{"turn":%d,"slot":%d,"pad":%q}`, turn, slot, pad)
}

func fuzzToolGroup(
	turn int,
	callIDs []string,
	bodySize int,
	emptyBodies bool,
	identicalText bool,
	payload []byte,
) []llms.MessageContent {
	calls := make([]llms.ToolCall, 0, len(callIDs))
	for slot, id := range callIDs {
		calls = append(calls, toolCall(
			"fuzz_tool",
			id,
			fuzzToolCallArgs(turn, slot, payload),
		))
	}
	assistant := toolCallMessage(calls...)
	if turn%2 == 0 {
		assistant.ReasoningContent = fuzzText(payload, fmt.Sprintf("reason-%d", turn), 32)
	}
	group := []llms.MessageContent{assistant}
	for slot := range callIDs {
		content := ""
		if !emptyBodies {
			tag := fmt.Sprintf("result-%d-%d", turn, slot)
			if identicalText {
				tag = fmt.Sprintf("identical-%d", slot)
			}
			content = fuzzText(payload, tag, bodySize)
		}
		group = append(group, toolResponseMessage(callIDs[slot], "fuzz_tool", content))
	}
	return group
}

func fuzzLimitsForMode(mode int) (sessioncompact.Limits, error) {
	input := sessioncompact.LimitInput{
		Backend:           "fuzz-working",
		ContextTokens:     2048,
		TargetRatio:       0.50,
		TriggerRatio:      0.60,
		GenerationReserve: 32,
	}
	switch mode {
	case fuzzModeExtremeTiny:
		input.ContextTokens = 64
		input.TargetRatio = 0.25
		input.TriggerRatio = 0.50
		input.GenerationReserve = 1
	case fuzzModeExtremeLarge:
		input.ContextTokens = 1000000
		input.TargetRatio = 0.25
		input.TriggerRatio = 0.50
		input.GenerationReserve = 1000
	case fuzzModeEmptyBodies:
		input.ContextTokens = 1024
	}
	return sessioncompact.ComputeLimits(input, nil)
}

func newFuzzSession(
	t *testing.T,
	mode int,
	layout sessioncompact.Layout,
	store *fuzzArchiveStore,
) (*sessioncompact.Session, error) {
	t.Helper()
	limits, err := fuzzLimitsForMode(mode)
	if err != nil {
		return nil, err
	}
	rewriter, err := sessioncompact.NewSummaryRewriter(sessioncompact.SummaryRewriterConfig{
		SummaryRunner: fuzzSummaryRunner{},
		ArchiveWriter: store,
		ResultWriter:  store,
		CleanupPrompt: "FUZZ CLEANUP PROMPT",
		ArchiveDir:    "/offline-fuzz-archive",
		Identity:      store.identity,
		ChatID:        9200,
		TaskTimeout:   5 * time.Second,
	})
	if err != nil {
		return nil, err
	}
	return sessioncompact.NewSession(sessioncompact.SessionConfig{
		Limits:      limits,
		Calibration: contextestimator.New().State(),
		Layout:      layout,
		Shape: sessioncompact.RequestShape{
			Tools: []llms.Tool{{
				Type: "function",
				Function: &llms.FunctionDefinition{
					Name:        "fuzz_tool",
					Description: "offline fuzz tool",
					Parameters:  map[string]any{"type": "object"},
				},
			}},
			ReplayReasoning: true,
		},
		Rewriter:             rewriter,
		Identity:             store.identity,
		ChatID:               9200,
		WorkingReminderBytes: sessioncompact.ArchiveReminderBytes(store.archivePath(1)),
	})
}

func fuzzIsGeneratedSummary(message llms.MessageContent) bool {
	if message.Role != llms.ChatMessageTypeHuman {
		return false
	}
	text := messageText(message)
	return strings.HasPrefix(text, fuzzGeneratedPrefix) ||
		strings.HasPrefix(text, fuzzReminderPrefix)
}

func fuzzProtectedPrefix(payload []byte) []llms.MessageContent {
	return []llms.MessageContent{
		systemMessage(fuzzText(payload, "FUZZ-STATIC", 96)),
		humanMessage(fuzzText(payload, "FUZZ-TASK", 96)),
	}
}

func fuzzVerifyInvariants(
	t *testing.T,
	current []llms.MessageContent,
	protected []llms.MessageContent,
	canonicalWorking []llms.MessageContent,
	store *fuzzArchiveStore,
) {
	t.Helper()
	protectedCount := len(protected)
	require.GreaterOrEqual(t, len(current), protectedCount)
	for i := range protected {
		assert.True(t, messagesEqual(protected[i], current[i]),
			"protected message %d must remain unchanged", i)
	}
	assertCompleteToolProtocol(t, current)

	working := current[protectedCount:]
	generatedSummary := false
	if len(working) > 0 && fuzzIsGeneratedSummary(working[0]) {
		generatedSummary = true
		working = working[1:]
	}
	for _, message := range working {
		assert.False(t, fuzzIsGeneratedSummary(message),
			"generated summary must occupy only the working-region start slot")
	}
	require.LessOrEqual(t, len(working), len(canonicalWorking),
		"live working history cannot contain more messages than the canonical source")
	offset := len(canonicalWorking) - len(working)
	for i := range working {
		assert.True(t, messagesEqual(canonicalWorking[offset+i], working[i]),
			"live working message %d must preserve original role, order and IDs", i)
	}

	archives, _, _, _ := store.snapshot()
	if offset == 0 {
		assert.False(t, generatedSummary, "no removed material should not create a summary")
		assert.Empty(t, archives, "no removed material should not create archives")
		return
	}
	require.True(t, generatedSummary, "removing material must place a summary or reminder in the live region")
	summaryText := messageText(current[protectedCount])
	referenced := 0
	for _, archive := range archives {
		if strings.Contains(summaryText, archive.path) {
			referenced++
		}
	}
	assert.Equal(t, 1, referenced, "the live summary must reference exactly one published archive path")

	removed := canonicalWorking[:offset]
	archivedMessages := make([]llms.MessageContent, 0)
	for _, archive := range archives {
		assert.Equal(t, sessioncompact.RegionWorking, archive.region,
			"fuzz fixture compaction must archive the working region")
		assertCompleteToolProtocol(t, archive.messages)
		for _, message := range archive.messages {
			if fuzzIsGeneratedSummary(message) {
				continue
			}
			archivedMessages = append(archivedMessages, message)
		}
	}
	require.Len(t, archivedMessages, len(removed),
		"archive content must recover every removed original message exactly once")
	for i := range removed {
		assert.True(t, messagesEqual(removed[i], archivedMessages[i]),
			"removed message %d must appear in archive order", i)
	}
}

func fuzzBuildStandardFixture(
	mode int,
	payload []byte,
) ([]llms.MessageContent, []llms.MessageContent, sessioncompact.Layout, []llms.MessageContent) {
	protected := fuzzProtectedPrefix(payload)
	layout := sessioncompact.NewMinimalLayout(len(protected))
	history := cloneMessages(protected)
	appendSingle := func(turn int) {
		group := fuzzToolGroup(
			turn,
			[]string{fmt.Sprintf("fuzz-call-%d", turn)},
			180,
			false,
			false,
			payload,
		)
		history = append(history, group...)
	}
	switch mode {
	case fuzzModeBoundary:
		for turn := range 5 {
			group := fuzzToolGroup(
				turn,
				[]string{
					fmt.Sprintf("boundary-%d-a", turn),
					fmt.Sprintf("boundary-%d-b", turn),
				},
				180,
				false,
				false,
				payload,
			)
			history = append(history, group...)
			if turn == 1 {
				history = append(history, humanMessage(fuzzText(payload, "between-groups", 120)))
			}
		}
	case fuzzModeMultiCall:
		for turn := range 5 {
			group := fuzzToolGroup(
				turn,
				[]string{
					fmt.Sprintf("multi-%d-a", turn),
					fmt.Sprintf("multi-%d-b", turn),
					fmt.Sprintf("multi-%d-c", turn),
				},
				120,
				false,
				false,
				payload,
			)
			history = append(history, group...)
		}
	case fuzzModeRepeatedIDs:
		for turn := range 5 {
			ids := []string{fmt.Sprintf("reused-%d", turn)}
			if turn == 0 || turn == 1 {
				ids = []string{"reused-call-a", "reused-call-b"}
			}
			group := fuzzToolGroup(turn, ids, 160, false, false, payload)
			history = append(history, group...)
		}
	case fuzzModeEmptyBodies:
		for turn := range 5 {
			group := fuzzToolGroup(
				turn,
				[]string{
					fmt.Sprintf("empty-%d-a", turn),
					fmt.Sprintf("empty-%d-b", turn),
				},
				0,
				true,
				false,
				payload,
			)
			history = append(history, group...)
			history = append(history, humanMessage(""))
		}
	case fuzzModeUnicode:
		for turn := range 5 {
			group := fuzzToolGroup(
				turn,
				[]string{fmt.Sprintf("unicode-%d", turn)},
				180,
				false,
				false,
				payload,
			)
			history = append(history, group...)
		}
	case fuzzModeRepeatedRewrites:
		for turn := range 6 {
			appendSingle(turn)
		}
	case fuzzModeArchiveFailure:
		for turn := range 5 {
			group := fuzzToolGroup(
				turn,
				[]string{
					fmt.Sprintf("archive-fail-%d-a", turn),
					fmt.Sprintf("archive-fail-%d-b", turn),
				},
				180,
				false,
				false,
				payload,
			)
			history = append(history, group...)
		}
	case fuzzModeZeroOneGroup:
		if len(payload) > 0 && payload[0]%2 == 1 {
			appendSingle(0)
		}
	case fuzzModeRepeatedIdentical:
		for turn := range 6 {
			group := fuzzToolGroup(
				turn,
				[]string{fmt.Sprintf("identical-%d", turn)},
				180,
				false,
				true,
				payload,
			)
			history = append(history, group...)
			history = append(history, humanMessage(fuzzText(payload, "identical-human", 120)))
		}
	case fuzzModeLargeInput:
		bodySize := 300
		if len(payload) > 1 {
			bodySize = 200 + int(payload[1])
		}
		for turn := range 8 {
			group := fuzzToolGroup(
				turn,
				[]string{fmt.Sprintf("large-%d", turn)},
				bodySize,
				false,
				false,
				payload,
			)
			history = append(history, group...)
		}
	default:
		for turn := range 5 {
			appendSingle(turn)
		}
	}
	return history, protected, layout, cloneMessages(history[len(protected):])
}

func fuzzBuildMalformedFixture(mode int, payload []byte) ([]llms.MessageContent, []llms.MessageContent, sessioncompact.Layout) {
	protected := fuzzProtectedPrefix(payload)
	layout := sessioncompact.NewMinimalLayout(len(protected))
	history := cloneMessages(protected)
	assistant := toolCallMessage(
		toolCall("fuzz_tool", "missing-a", fuzzToolCallArgs(0, 0, payload)),
		toolCall("fuzz_tool", "missing-b", fuzzToolCallArgs(0, 1, payload)),
	)
	history = append(history, assistant)
	if mode == fuzzModeMissingResponse {
		history = append(history, toolResponseMessage(
			"missing-a",
			"fuzz_tool",
			fuzzText(payload, "missing-a", 180),
		))
		return history, protected, layout
	}
	history = append(history, toolResponseMessage(
		"unrelated-response-id",
		"fuzz_tool",
		fuzzText(payload, "unexpected", 180),
	))
	return history, protected, layout
}

func fuzzBuildOffloadFixture(payload []byte) ([]llms.MessageContent, []llms.MessageContent, sessioncompact.Layout, string) {
	protected := fuzzProtectedPrefix(payload)
	layout := sessioncompact.NewMinimalLayout(len(protected))
	head := fuzzText(payload, "FUZZ-OFFLOAD-HEAD", 256)
	middle := fuzzText(payload, "FUZZ-OFFLOAD-MIDDLE", 128)
	tail := fuzzText(payload, "FUZZ-OFFLOAD-TAIL", 256)
	huge := fmt.Sprintf(
		"%s%s%s%s%s",
		head,
		strings.Repeat("a", fuzzMaxBodyBytes/2-512),
		middle,
		strings.Repeat("b", fuzzMaxBodyBytes/2-512),
		tail,
	)
	huge = fuzzRunePrefix(huge, fuzzMaxBodyBytes)
	return protected, cloneMessages(protected), layout, huge
}

func fuzzAssertOffloadResult(
	t *testing.T,
	history []llms.MessageContent,
	before []llms.MessageContent,
	protected []llms.MessageContent,
	huge string,
	store *fuzzArchiveStore,
) {
	t.Helper()
	protectedCount := len(protected)
	require.GreaterOrEqual(t, len(history), protectedCount)
	assertCompleteToolProtocol(t, history)
	require.Equal(t, len(before), len(history), "offloading must preserve live message count and role order")
	require.Less(t, protectedCount, len(history))
	responseIndex := len(history) - 1
	for i := range history {
		if i == responseIndex {
			continue
		}
		assert.True(t, messagesEqual(before[i], history[i]),
			"untouched message %d must remain structurally identical after offload", i)
	}
	beforeResponse, okBefore := before[responseIndex].Parts[0].(llms.ToolCallResponse)
	require.True(t, okBefore)
	afterResponse, okAfter := history[responseIndex].Parts[0].(llms.ToolCallResponse)
	require.True(t, okAfter)
	assert.Equal(t, beforeResponse.ToolCallID, afterResponse.ToolCallID)
	assert.Equal(t, beforeResponse.Name, afterResponse.Name)
	assert.Contains(t, messageText(history[responseIndex]), "PARTIAL TOOL RESULT PREVIEW")
	assert.Contains(t, messageText(history[responseIndex]), "FUZZ-OFFLOAD-HEAD")
	assert.Contains(t, messageText(history[responseIndex]), "FUZZ-OFFLOAD-TAIL")
	assert.NotContains(t, messageText(history[responseIndex]), "FUZZ-OFFLOAD-MIDDLE")
	resultPath := extractResultPathFromPreview(messageText(history[responseIndex]))
	require.NotEmpty(t, resultPath)
	assert.True(t, filepath.IsAbs(resultPath))
	_, results, _, resultAttempts := store.snapshot()
	require.Len(t, results, 1)
	assert.Equal(t, resultPath, results[0].path)
	assert.Equal(t, huge, string(results[0].content), "result file must hold the exact original bytes")
	storedPath, found := store.hasResultContent([]byte(huge))
	assert.True(t, found)
	assert.Equal(t, resultPath, storedPath)
	assert.Positive(t, resultAttempts)
}

func FuzzSessionCompaction(f *testing.F) {
	seeds := [][]byte{
		{byte(fuzzModeBoundary), 'b', 'o', 'u', 'n', 'd', 'a', 'r', 'y'},
		{byte(fuzzModeMultiCall), 'm', 'u', 'l', 't', 'i'},
		{byte(fuzzModeRepeatedIDs), 'r', 'e', 'u', 's', 'e', 'd'},
		{byte(fuzzModeEmptyBodies)},
		{byte(fuzzModeUnicode), 'h', 0xc3, 0xa9, 'l', 'l', 'o', ' ', 0xe4, 0xb8, 0x96, 0xe7, 0x95, 0x8c, ' ', 0xf0, 0x9f, 0x99, 0x82},
		{byte(fuzzModeMissingResponse), 'm', 'i', 's', 's', 'i', 'n', 'g'},
		{byte(fuzzModeExtremeTiny)},
		{byte(fuzzModeExtremeLarge), 'l', 'a', 'r', 'g', 'e'},
		{byte(fuzzModeRepeatedRewrites), 'r', 'e', 'p', 'e', 'a', 't'},
		{byte(fuzzModeArchiveFailure), 'a', 'r', 'c', 'h', 'i', 'v', 'e'},
		{byte(fuzzModeResultFailure), 'r', 'e', 's', 'u', 'l', 't'},
		{byte(fuzzModeOffload), 'o', 'f', 'f', 'l', 'o', 'a', 'd'},
		{byte(fuzzModeInvalidResponse), 'i', 'n', 'v', 'a', 'l', 'i', 'd'},
		{byte(fuzzModeZeroOneGroup)},
		{byte(fuzzModeZeroOneGroup), 1},
		{byte(fuzzModeRepeatedIdentical), 'r', 'e', 'p', 'e', 'a', 't', 'e', 'd'},
		{byte(fuzzModeLargeInput), 'L'},
	}
	largeSeed := make([]byte, 4096)
	for i := range largeSeed {
		largeSeed[i] = byte('A' + i%26)
	}
	largeSeed[0] = byte(fuzzModeLargeInput)
	seeds = append(seeds, largeSeed)
	for _, seed := range seeds {
		f.Add(seed)
	}

	f.Fuzz(func(t *testing.T, data []byte) {
		if len(data) > fuzzMaxPayloadBytes+1 {
			data = data[:fuzzMaxPayloadBytes+1]
		}
		mode := fuzzModeBoundary
		var payload []byte
		if len(data) > 0 {
			mode = int(data[0]) % fuzzModeCount
			payload = fuzzBoundedPayload(data[1:])
		}
		ctx := t.Context()

		if mode == fuzzModeExtremeTiny || mode == fuzzModeExtremeLarge {
			protected := fuzzProtectedPrefix(payload)
			layout := sessioncompact.NewMinimalLayout(len(protected))
			history := cloneMessages(protected)
			if mode == fuzzModeExtremeLarge {
				history, protected, layout, _ = fuzzBuildStandardFixture(fuzzModeRepeatedIDs, payload)
			}
			original := cloneMessages(history)
			store := newFuzzArchiveStore("fuzz-session")
			session, err := newFuzzSession(t, mode, layout, store)
			require.NoError(t, err)
			beforeErr := session.BeforeRequest(ctx, &history)
			if mode == fuzzModeExtremeTiny {
				require.ErrorIs(t, beforeErr, lightweight.ErrMandatoryBudgetExceeded)
			} else {
				require.NoError(t, beforeErr)
			}
			require.Equal(t, len(original), len(history))
			for i := range original {
				assert.True(t, messagesEqual(original[i], history[i]))
			}
			archives, results, archiveAttempts, resultAttempts := store.snapshot()
			assert.Empty(t, archives)
			assert.Empty(t, results)
			assert.Zero(t, archiveAttempts)
			assert.Zero(t, resultAttempts)
			return
		}

		if mode == fuzzModeMissingResponse || mode == fuzzModeInvalidResponse {
			history, _, layout := fuzzBuildMalformedFixture(mode, payload)
			original := cloneMessages(history)
			store := newFuzzArchiveStore("fuzz-session")
			session, err := newFuzzSession(t, mode, layout, store)
			require.NoError(t, err)
			beforeErr := session.BeforeRequest(ctx, &history)
			require.Error(t, beforeErr, "malformed tool groups must be rejected")
			require.Equal(t, len(original), len(history))
			for i := range original {
				assert.True(t, messagesEqual(original[i], history[i]))
			}
			archives, results, archiveAttempts, resultAttempts := store.snapshot()
			assert.Empty(t, archives)
			assert.Empty(t, results)
			assert.Zero(t, archiveAttempts)
			assert.Zero(t, resultAttempts)
			return
		}

		if mode == fuzzModeOffload || mode == fuzzModeResultFailure {
			protected, history, layout, huge := fuzzBuildOffloadFixture(payload)
			store := newFuzzArchiveStore("fuzz-session")
			store.failResult = mode == fuzzModeResultFailure
			session, err := newFuzzSession(t, mode, layout, store)
			require.NoError(t, err)
			require.NoError(t, session.BeforeRequest(ctx, &history))
			require.NoError(t, session.ObserveResponse(ctx, lightweight.ResponseObservation{
				SubmittedLen: len(history),
			}))
			require.Equal(t, protected, history)
			history = append(history, toolCallMessage(toolCall(
				"fuzz_tool",
				"offload-call",
				fuzzToolCallArgs(0, 0, payload),
			)))
			history = append(history, toolResponseMessage("offload-call", "fuzz_tool", huge))
			before := cloneMessages(history)
			beforeErr := session.BeforeRequest(ctx, &history)
			if mode == fuzzModeResultFailure {
				require.ErrorIs(t, beforeErr, lightweight.ErrCompactionStorageFailed)
				require.Equal(t, len(before), len(history))
				for i := range before {
					assert.True(t, messagesEqual(before[i], history[i]))
				}
				archives, results, _, resultAttempts := store.snapshot()
				assert.Empty(t, archives)
				assert.Empty(t, results)
				assert.Positive(t, resultAttempts)
				return
			}
			require.NoError(t, beforeErr)
			fuzzAssertOffloadResult(t, history, before, protected, huge, store)
			return
		}

		history, protected, layout, canonicalWorking := fuzzBuildStandardFixture(mode, payload)
		store := newFuzzArchiveStore("fuzz-session")
		store.failArchive = mode == fuzzModeArchiveFailure
		session, err := newFuzzSession(t, mode, layout, store)
		require.NoError(t, err)

		if mode == fuzzModeZeroOneGroup {
			original := cloneMessages(history)
			require.NoError(t, session.BeforeRequest(ctx, &history))
			require.Equal(t, len(original), len(history))
			for i := range original {
				assert.True(t, messagesEqual(original[i], history[i]))
			}
			archives, results, archiveAttempts, resultAttempts := store.snapshot()
			assert.Empty(t, archives)
			assert.Empty(t, results)
			assert.Zero(t, archiveAttempts)
			assert.Zero(t, resultAttempts)
			return
		}

		if mode == fuzzModeArchiveFailure {
			original := cloneMessages(history)
			beforeErr := session.BeforeRequest(ctx, &history)
			if beforeErr != nil {
				require.ErrorIs(t, beforeErr, lightweight.ErrCompactionStorageFailed)
			}
			require.Equal(t, len(original), len(history))
			for i := range original {
				assert.True(t, messagesEqual(original[i], history[i]))
			}
			archives, results, archiveAttempts, resultAttempts := store.snapshot()
			assert.Empty(t, archives)
			assert.Empty(t, results)
			assert.Positive(t, archiveAttempts)
			assert.Zero(t, resultAttempts)
			return
		}

		rounds := 1
		if mode == fuzzModeRepeatedRewrites {
			rounds = 3
		}
		for round := 0; round < rounds; round++ {
			beforeErr := session.BeforeRequest(ctx, &history)
			require.NoError(t, beforeErr, "valid fixture must compact without error")
			fuzzVerifyInvariants(t, history, protected, canonicalWorking, store)
			require.NoError(t, session.ObserveResponse(ctx, lightweight.ResponseObservation{
				SubmittedLen: len(history),
			}))
			if round == rounds-1 {
				break
			}
			turn := 10 + round*2
			for offset := range 2 {
				group := fuzzToolGroup(
					turn+offset,
					[]string{fmt.Sprintf("appended-%d-%d", round, offset)},
					160,
					false,
					false,
					payload,
				)
				canonicalWorking = append(canonicalWorking, cloneMessages(group)...)
				history = append(history, cloneMessages(group)...)
			}
		}

		archives, results, archiveAttempts, resultAttempts := store.snapshot()
		require.NotEmpty(t, archives, "valid compacting fixture must externalize removed material")
		assert.Empty(t, results)
		assert.Positive(t, archiveAttempts)
		assert.Zero(t, resultAttempts)
		if mode == fuzzModeRepeatedRewrites {
			assert.GreaterOrEqual(t, len(archives), 2, "repeated rewrites must publish distinct archives")
		}
	})
}
