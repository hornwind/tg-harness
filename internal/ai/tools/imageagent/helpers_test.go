package imageagent

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/gif"
	"image/jpeg"
	"image/png"
	"os"
	"path/filepath"
	"sync"
	"testing"
	"time"

	"github.com/adrianbrad/queue"
	"github.com/h2non/bimg"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/imagegeneration"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	llms "github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

const (
	rawAcceptanceText = "Image generation request accepted. The requested images are being generated and will be delivered shortly."
	busyErrorText     = "generation already in progress: wait for the current image generation in this chat to finish, then retry"
)

func captureLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, observed := observer.New(zapcore.DebugLevel)
	logger := logging.GetLogger()
	original := logger.SugaredLogger
	logger.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() { logger.SugaredLogger = original })
	return observed
}

func hasLogMessage(logs *observer.ObservedLogs, level zapcore.Level, message string) bool {
	for _, entry := range logs.All() {
		if entry.Level == level && entry.Message == message {
			return true
		}
	}
	return false
}

func waitForLog(t *testing.T, logs *observer.ObservedLogs, level zapcore.Level, message string) {
	t.Helper()
	require.Eventually(t, func() bool {
		return hasLogMessage(logs, level, message)
	}, 3*time.Second, 5*time.Millisecond, "timed out waiting for log %q", message)
}

func logEntryWithMessage(logs *observer.ObservedLogs, level zapcore.Level, message string) (observer.LoggedEntry, bool) {
	for _, entry := range logs.All() {
		if entry.Level == level && entry.Message == message {
			return entry, true
		}
	}
	return observer.LoggedEntry{}, false
}

// testQueue wraps a real blocking queue and signals successful offers.
type testQueue struct {
	queue.Queue[*models.Carriage]
	offered chan *models.Carriage
	offers  int
	mu      sync.Mutex
}

func newTestQueue(capacity int) *testQueue {
	return &testQueue{
		Queue:   queue.NewBlocking([]*models.Carriage{}, queue.WithCapacity(capacity)),
		offered: make(chan *models.Carriage, 64),
	}
}

func (q *testQueue) Offer(elem *models.Carriage) error {
	err := q.Queue.Offer(elem)
	if err == nil {
		q.mu.Lock()
		q.offers++
		q.mu.Unlock()
		select {
		case q.offered <- elem:
		default:
		}
	}
	return err
}

func (q *testQueue) offerCount() int {
	q.mu.Lock()
	defer q.mu.Unlock()
	return q.offers
}

type testChatQueue struct {
	inputs  *testQueue
	outputs *testQueue
	chat    *queuepool.ChatQueue
}

func newTestChatQueue(capacity int) *testChatQueue {
	inputs := newTestQueue(capacity)
	outputs := newTestQueue(capacity)
	return &testChatQueue{
		inputs:  inputs,
		outputs: outputs,
		chat:    &queuepool.ChatQueue{Inputs: inputs, Outputs: outputs},
	}
}

type testQueueSource struct {
	mu       sync.Mutex
	capacity int
	chats    map[int64]*testChatQueue
}

func newTestQueueSource(capacity int) *testQueueSource {
	return &testQueueSource{capacity: capacity, chats: make(map[int64]*testChatQueue)}
}

func (s *testQueueSource) GetChatQueue(chatID int64) *queuepool.ChatQueue {
	return s.get(chatID).chat
}

func (s *testQueueSource) get(chatID int64) *testChatQueue {
	s.mu.Lock()
	defer s.mu.Unlock()
	if cq, ok := s.chats[chatID]; ok {
		return cq
	}
	cq := newTestChatQueue(s.capacity)
	s.chats[chatID] = cq
	return cq
}

func (s *testQueueSource) waitNotice(t *testing.T, chatID int64) *models.Carriage {
	t.Helper()
	select {
	case c := <-s.get(chatID).inputs.offered:
		return c
	case <-time.After(3 * time.Second):
		t.Fatal("timed out waiting for tool notice")
		return nil
	}
}

func (s *testQueueSource) noticeOffers(chatID int64) int {
	return s.get(chatID).inputs.offerCount()
}

type rawCall struct {
	ctx       context.Context
	input     string
	chatID    int64
	requestID string
}

type rawResponse struct {
	message           string
	err               error
	accept            bool
	releaseGeneration bool
	panicAfterAccept  bool
}

type fakeRawGenerator struct {
	mu           sync.Mutex
	held         map[int64]*imagegeneration.GateLease
	schema       llms.Tool
	acquireCalls int
	releaseCalls int
	calls        []rawCall
	responder    func(callIndex int, ctx context.Context, input string) rawResponse
}

func newFakeRawGenerator() *fakeRawGenerator {
	return &fakeRawGenerator{
		held: map[int64]*imagegeneration.GateLease{},
		schema: llms.Tool{
			Type: "function",
			Function: &llms.FunctionDefinition{
				Name:        agentGenerationToolName,
				Description: "Generate images from a text prompt.",
				Parameters: map[string]any{
					"type": "object",
					"properties": map[string]any{
						"prompt": map[string]any{"type": "string"},
					},
					"required": []string{"prompt"},
				},
			},
		},
	}
}

func (f *fakeRawGenerator) GetOpenAISchema() llms.Tool { return f.schema }

func (f *fakeRawGenerator) AcquireGateLease(chatID int64) (*imagegeneration.GateLease, error) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.acquireCalls++
	if _, held := f.held[chatID]; held {
		return nil, fmt.Errorf("%w: wait for the current image generation in this chat to finish, then retry", imagegeneration.ErrGenerationInProgress)
	}
	lease := &imagegeneration.GateLease{}
	f.held[chatID] = lease
	return lease, nil
}

func (f *fakeRawGenerator) ReleaseGateLease(lease *imagegeneration.GateLease) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.releaseCalls++
	if lease == nil {
		return
	}
	for chatID, current := range f.held {
		if current == lease {
			delete(f.held, chatID)
			return
		}
	}
}

func (f *fakeRawGenerator) CallWithGateLease(ctx context.Context, lease *imagegeneration.GateLease, input string, onAccepted func()) (string, error) {
	chatID, _ := requeststate.GetChatIDFromContext(ctx)
	requestID, _ := requeststate.GetRequestIDFromContext(ctx)

	f.mu.Lock()
	callIndex := len(f.calls)
	f.calls = append(f.calls, rawCall{ctx: ctx, input: input, chatID: chatID, requestID: requestID})
	owned := lease != nil && f.held[chatID] == lease
	responder := f.responder
	f.mu.Unlock()

	if !owned {
		return "", fmt.Errorf("image generation failed: this request no longer owns the chat generation lease; wait for the current image generation in this chat to finish before retrying")
	}

	resp := rawResponse{message: rawAcceptanceText, accept: true, releaseGeneration: true}
	if responder != nil {
		resp = responder(callIndex, ctx, input)
	}
	if !resp.accept {
		return resp.message, resp.err
	}

	f.mu.Lock()
	if f.held[chatID] != lease {
		f.mu.Unlock()
		return "", fmt.Errorf("image generation failed: this request no longer owns the chat generation lease; wait for the current image generation in this chat to finish before retrying")
	}
	next := &imagegeneration.GateLease{}
	f.held[chatID] = next
	if onAccepted != nil {
		onAccepted()
	}
	if resp.releaseGeneration {
		delete(f.held, chatID)
	}
	f.mu.Unlock()
	if resp.panicAfterAccept {
		panic("raw generator panicked after acceptance")
	}
	return resp.message, resp.err
}

func (f *fakeRawGenerator) setResponder(responder func(callIndex int, ctx context.Context, input string) rawResponse) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.responder = responder
}

func (f *fakeRawGenerator) isHeld(chatID int64) bool {
	f.mu.Lock()
	defer f.mu.Unlock()
	_, held := f.held[chatID]
	return held
}

func (f *fakeRawGenerator) heldLease(chatID int64) *imagegeneration.GateLease {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.held[chatID]
}

func (f *fakeRawGenerator) callCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return len(f.calls)
}

func (f *fakeRawGenerator) callAt(i int) rawCall {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.calls[i]
}

func (f *fakeRawGenerator) acquireCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.acquireCalls
}

func (f *fakeRawGenerator) releaseCount() int {
	f.mu.Lock()
	defer f.mu.Unlock()
	return f.releaseCalls
}

type recordedLLMCall struct {
	history   []llms.MessageContent
	opts      llms.CallOptions
	requestID string
	chatID    int64
}

type scriptedLLM struct {
	mu      sync.Mutex
	calls   []recordedLLMCall
	handler func(callIndex int, ctx context.Context, messages []llms.MessageContent) (*llms.ContentResponse, error)
}

func newScriptedLLM(handler func(callIndex int, ctx context.Context, messages []llms.MessageContent) (*llms.ContentResponse, error)) *scriptedLLM {
	return &scriptedLLM{handler: handler}
}

func (l *scriptedLLM) GenerateContent(ctx context.Context, messages []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	var callOpts llms.CallOptions
	for _, opt := range options {
		opt(&callOpts)
	}
	requestID, _ := requeststate.GetRequestIDFromContext(ctx)
	chatID, _ := requeststate.GetChatIDFromContext(ctx)
	historyCopy := cloneHistory(messages)

	l.mu.Lock()
	index := len(l.calls)
	l.calls = append(l.calls, recordedLLMCall{
		history:   historyCopy,
		opts:      callOpts,
		requestID: requestID,
		chatID:    chatID,
	})
	handler := l.handler
	l.mu.Unlock()

	if handler == nil {
		return textResponse("done"), nil
	}
	return handler(index, ctx, messages)
}

func (l *scriptedLLM) Call(ctx context.Context, prompt string, options ...llms.CallOption) (string, error) {
	resp, err := l.GenerateContent(ctx, []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, prompt)}, options...)
	if err != nil {
		return "", err
	}
	if resp != nil && len(resp.Choices) > 0 {
		return resp.Choices[0].Content, nil
	}
	return "", nil
}

func (l *scriptedLLM) callCount() int {
	l.mu.Lock()
	defer l.mu.Unlock()
	return len(l.calls)
}

func (l *scriptedLLM) callAt(i int) recordedLLMCall {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.calls[i]
}

func (l *scriptedLLM) allCalls() []recordedLLMCall {
	l.mu.Lock()
	defer l.mu.Unlock()
	out := make([]recordedLLMCall, len(l.calls))
	copy(out, l.calls)
	return out
}

func cloneHistory(messages []llms.MessageContent) []llms.MessageContent {
	out := make([]llms.MessageContent, len(messages))
	for i, msg := range messages {
		out[i] = msg
		out[i].Parts = append([]llms.ContentPart(nil), msg.Parts...)
	}
	return out
}

func textResponse(content string) *llms.ContentResponse {
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{Content: content}}}
}

func toolCallResponse(calls ...llms.ToolCall) *llms.ContentResponse {
	return &llms.ContentResponse{Choices: []*llms.ContentChoice{{ToolCalls: calls}}}
}

func toolCall(id, name, args string) llms.ToolCall {
	return llms.ToolCall{
		ID:           id,
		Type:         "function",
		FunctionCall: &llms.FunctionCall{Name: name, Arguments: args},
	}
}

// scriptedSequence returns a scripted LLM that serves the responses in order
// and errors if called more times than scripted.
func scriptedSequence(responses ...*llms.ContentResponse) *scriptedLLM {
	return newScriptedLLM(func(index int, _ context.Context, _ []llms.MessageContent) (*llms.ContentResponse, error) {
		if index >= len(responses) {
			return nil, fmt.Errorf("unexpected model call %d; scripted %d responses", index+1, len(responses))
		}
		return responses[index], nil
	})
}

type testBackend struct {
	llm           llms.Model
	purpose       models.ModelPurpose
	thinkingMode  llms.ThinkingMode
	contextLength int
}

func newTestBackend(llm llms.Model) testBackend {
	return testBackend{
		llm:           llm,
		purpose:       models.ModelPurposeVision,
		thinkingMode:  llms.ThinkingModeHigh,
		contextLength: 128000,
	}
}

func (b testBackend) GetLLM() llms.Model              { return b.llm }
func (b testBackend) GetPurpose() models.ModelPurpose { return b.purpose }
func (b testBackend) GetThinkingMode() llms.ThinkingMode {
	if b.thinkingMode == "" {
		return llms.ThinkingModeHigh
	}
	return b.thinkingMode
}
func (b testBackend) GetContextLength() int { return b.contextLength }

func withBackend(t *testing.T, backend VisionBackend, err error) {
	t.Helper()
	original := resolveVisionBackend
	resolveVisionBackend = func() (VisionBackend, error) { return backend, err }
	t.Cleanup(func() { resolveVisionBackend = original })
}

type harnessConfig struct {
	llm            llms.Model
	backend        *testBackend
	raw            *fakeRawGenerator
	source         *testQueueSource
	submitter      TaskSubmitter
	promptResolver PromptResolver
	fetchUserAgent string
	fetchTimeout   time.Duration
}

type harness struct {
	tool      *ImageGenerationTool
	raw       *fakeRawGenerator
	source    *testQueueSource
	logs      *observer.ObservedLogs
	backend   testBackend
	submitter TaskSubmitter
}

type harnessOption func(*harnessConfig)

func withLLM(llm llms.Model) harnessOption {
	return func(c *harnessConfig) { c.llm = llm }
}

func withSubmitter(submitter TaskSubmitter) harnessOption {
	return func(c *harnessConfig) { c.submitter = submitter }
}

func withQueueSource(source *testQueueSource) harnessOption {
	return func(c *harnessConfig) { c.source = source }
}

func withRawGenerator(raw *fakeRawGenerator) harnessOption {
	return func(c *harnessConfig) { c.raw = raw }
}

func withPromptResolver(resolver PromptResolver) harnessOption {
	return func(c *harnessConfig) { c.promptResolver = resolver }
}

func withFetchConfig(userAgent string, timeout time.Duration) harnessOption {
	return func(c *harnessConfig) {
		c.fetchUserAgent = userAgent
		c.fetchTimeout = timeout
	}
}

func newHarness(t *testing.T, options ...harnessOption) *harness {
	t.Helper()
	cfg := &harnessConfig{
		fetchUserAgent: "test-agent",
		fetchTimeout:   5 * time.Second,
		promptResolver: func() (string, error) { return "test image agent system prompt", nil },
	}
	for _, opt := range options {
		opt(cfg)
	}
	if cfg.source == nil {
		cfg.source = newTestQueueSource(32)
	}
	if cfg.raw == nil {
		cfg.raw = newFakeRawGenerator()
	}
	if cfg.backend == nil {
		llm := cfg.llm
		if llm == nil {
			llm = newScriptedLLM(nil)
		}
		backend := newTestBackend(llm)
		cfg.backend = &backend
	}
	withBackend(t, *cfg.backend, nil)
	logs := captureLogs(t)

	var pool *agentpool.AgentPool
	submitter := cfg.submitter
	if submitter == nil {
		pool = agentpool.New(agentpool.WithMaxWorkers(2), agentpool.WithQueueSize(16))
		t.Cleanup(pool.StopAndWait)
		submitter = pool
	}

	tool := NewImageGenerationTool(Config{
		RawTool:        cfg.raw,
		FetchUserAgent: cfg.fetchUserAgent,
		FetchTimeout:   cfg.fetchTimeout,
		Pool:           submitter,
		QueueSource:    cfg.source,
		PromptResolver: cfg.promptResolver,
	})
	return &harness{
		tool:      tool,
		raw:       cfg.raw,
		source:    cfg.source,
		logs:      logs,
		backend:   *cfg.backend,
		submitter: submitter,
	}
}

func requestContext(chatID int64) (context.Context, string) {
	requestID := requeststate.GenerateRequestID(chatID)
	return requeststate.SetRequestIDInContext(context.Background(), requestID), requestID
}

func mustJSON(t *testing.T, params map[string]any) string {
	t.Helper()
	data, err := jsonMarshal(params)
	require.NoError(t, err)
	return data
}

func jsonMarshal(v any) (string, error) {
	data, err := json.Marshal(v)
	return string(data), err
}

func withImagesDir(t *testing.T) string {
	t.Helper()
	dir := t.TempDir()
	require.NoError(t, os.MkdirAll(filepath.Join(dir, "images"), 0o755))
	old, err := os.Getwd()
	require.NoError(t, err)
	require.NoError(t, os.Chdir(dir))
	t.Cleanup(func() { _ = os.Chdir(old) })
	return dir
}

func writeImageFile(t *testing.T, dir, name string, data []byte) string {
	t.Helper()
	path := filepath.Join(dir, name)
	require.NoError(t, os.MkdirAll(filepath.Dir(path), 0o755))
	require.NoError(t, os.WriteFile(path, data, 0o600))
	return path
}

func makeJPEG(t *testing.T, w, h int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.Set(x, y, color.RGBA{R: uint8(x % 256), G: uint8(y % 256), B: 128, A: 255})
		}
	}
	var buf bytes.Buffer
	require.NoError(t, jpeg.Encode(&buf, img, &jpeg.Options{Quality: 90}))
	return buf.Bytes()
}

func makePNG(t *testing.T, w, h int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.Set(x, y, color.RGBA{R: uint8(x % 256), G: 200, B: uint8(y % 256), A: 255})
		}
	}
	var buf bytes.Buffer
	require.NoError(t, png.Encode(&buf, img))
	return buf.Bytes()
}

func makeWebP(t *testing.T, w, h int) []byte {
	t.Helper()
	data, err := bimg.NewImage(makePNG(t, w, h)).Convert(bimg.WEBP)
	require.NoError(t, err)
	return data
}

func makeGIF(t *testing.T, w, h int) []byte {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.Set(x, y, color.RGBA{R: 10, G: 20, B: 30, A: 255})
		}
	}
	var buf bytes.Buffer
	require.NoError(t, gif.Encode(&buf, img, nil))
	return buf.Bytes()
}
