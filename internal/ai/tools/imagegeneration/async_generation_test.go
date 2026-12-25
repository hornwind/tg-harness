package imagegeneration

import (
	"context"
	"encoding/json"
	"fmt"
	"os"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
)

// mockImageGenClient is a controllable ImageGenClientInterface for tool tests.
type mockImageGenClient struct {
	mu       sync.Mutex
	result   GenerationResult
	err      error
	delay    time.Duration
	calls    int
	requests []GenerationRequest
	lastCtx  context.Context
	ctxErr   error
	done     chan struct{}
}

func (m *mockImageGenClient) Generate(ctx context.Context, req GenerationRequest) (GenerationResult, error) {
	m.mu.Lock()
	m.calls++
	m.requests = append(m.requests, req)
	m.lastCtx = ctx
	result, genErr := m.result, m.err
	m.mu.Unlock()

	if m.delay > 0 {
		timer := time.NewTimer(m.delay)
		defer timer.Stop()
		select {
		case <-timer.C:
		case <-ctx.Done():
		}
	}
	m.mu.Lock()
	m.ctxErr = ctx.Err()
	m.mu.Unlock()

	if m.done != nil {
		select {
		case m.done <- struct{}{}:
		default:
		}
	}
	return result, genErr
}

func (m *mockImageGenClient) Close() {}

func (m *mockImageGenClient) callCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls
}

func (m *mockImageGenClient) lastRequest() GenerationRequest {
	m.mu.Lock()
	defer m.mu.Unlock()
	if len(m.requests) == 0 {
		return GenerationRequest{}
	}
	return m.requests[len(m.requests)-1]
}

func (m *mockImageGenClient) contextError() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.ctxErr
}

func (m *mockImageGenClient) setOutcome(result GenerationResult, err error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.result, m.err = result, err
}

// testProviderConfigForModel builds a minimal enabled configuration for a model.
func testProviderConfigForModel(model string) config.ImageGenerationConfig {
	return config.ImageGenerationConfig{
		Enabled:  true,
		Endpoint: "https://test.example.com/v1",
		Model:    model,
	}
}

// testProviderConfig is the default configuration for tool tests.
func testProviderConfig() config.ImageGenerationConfig {
	return testProviderConfigForModel("qwen-image-3.0")
}

// testRequestContext returns a context carrying a valid request ID and the
// chat ID encoded in it.
func testRequestContext(chatID int64) (context.Context, int64) {
	requestID := requeststate.GenerateRequestID(chatID)
	return requeststate.SetRequestIDInContext(context.Background(), requestID), chatID
}

// requeststateWithRequestID places an arbitrary request ID in a context.
func requeststateWithRequestID(requestID string) context.Context {
	return requeststate.SetRequestIDInContext(context.Background(), requestID)
}

// mustJSON marshals tool arguments.
func mustJSON(t *testing.T, params map[string]any) string {
	t.Helper()
	data, err := json.Marshal(params)
	require.NoError(t, err)
	return string(data)
}

// testPNGData returns a minimal payload with a PNG signature.
func testPNGData() []byte {
	return []byte{0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n', 't', 'e', 's', 't'}
}

// testJPEGData returns a minimal payload with a JPEG signature.
func testJPEGData() []byte {
	return []byte{0xFF, 0xD8, 0xFF, 0xE0, 't', 'e', 's', 't'}
}

// testWebPData returns a minimal payload with a WebP signature.
func testWebPData() []byte {
	return []byte("RIFF\x04\x00\x00\x00WEBP")
}

// testGenerationResult builds a result with count PNG payloads.
func testGenerationResult(count int) GenerationResult {
	result := GenerationResult{ProviderImageCount: count, ProviderRequestID: "provider-request-1"}
	for i := 0; i < count; i++ {
		result.Images = append(result.Images, testPNGData())
	}
	return result
}

// newAsyncTestTool builds a tool with a mock client and real test queues.
func newAsyncTestTool(t *testing.T, mock *mockImageGenClient) (*ImageGenerationTool, *testQueueSource) {
	t.Helper()
	return newAsyncTestToolWithCapacity(t, mock, 8)
}

// newAsyncTestToolWithCapacity builds a tool whose queues have the given capacity.
func newAsyncTestToolWithCapacity(t *testing.T, mock *mockImageGenClient, capacity int) (*ImageGenerationTool, *testQueueSource) {
	t.Helper()
	tool := NewImageGenerationTool(testProviderConfig(), t.TempDir())
	t.Cleanup(tool.Close)
	tool.client = mock
	source := newTestQueueSource(capacity)
	tool.queues = source
	return tool, source
}

// gateHeld reports whether a chat currently holds the gate.
func (t *ImageGenerationTool) gateHeld(chatID int64) bool {
	t.gate.mu.Lock()
	defer t.gate.mu.Unlock()
	_, held := t.gate.held[chatID]
	return held
}

// gateToken returns the current owner token for a chat, if held.
func (t *ImageGenerationTool) gateToken(chatID int64) (gateToken, bool) {
	t.gate.mu.Lock()
	defer t.gate.mu.Unlock()
	token, held := t.gate.held[chatID]
	return token, held
}

// gateEntryCount reports the number of active gate entries.
func (t *ImageGenerationTool) gateEntryCount() int {
	t.gate.mu.Lock()
	defer t.gate.mu.Unlock()
	return len(t.gate.held)
}

func waitForGateFree(t *testing.T, tool *ImageGenerationTool, chatID int64) {
	t.Helper()
	require.Eventually(t, func() bool {
		return !tool.gateHeld(chatID)
	}, 3*time.Second, 5*time.Millisecond, "gate for chat %d was not released", chatID)
}

// captureLogs swaps the logging singleton's zap logger for an observer and
// restores it on cleanup.
func captureLogs(t *testing.T) *observer.ObservedLogs {
	t.Helper()
	core, observed := observer.New(zapcore.DebugLevel)
	logger := logging.GetLogger()
	original := logger.SugaredLogger
	logger.SugaredLogger = zap.New(core).Sugar()
	t.Cleanup(func() { logger.SugaredLogger = original })
	return observed
}

func TestCall_ReturnsAcceptanceBeforeGenerationCompletes(t *testing.T) {
	mock := &mockImageGenClient{
		result: testGenerationResult(1),
		delay:  300 * time.Millisecond,
		done:   make(chan struct{}, 1),
	}
	tool, _ := newAsyncTestTool(t, mock)
	ctx, chatID := testRequestContext(101)

	start := time.Now()
	result, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "a lighthouse at dusk"}))
	elapsed := time.Since(start)

	require.NoError(t, err)
	assert.Contains(t, result, "accepted")
	assert.Contains(t, result, "generated")
	assert.Less(t, elapsed, 100*time.Millisecond, "Call must not wait for generation")
	assert.True(t, tool.gateHeld(chatID), "gate should be held while generation is active")

	<-mock.done
	waitForGateFree(t, tool, chatID)
}

func TestCall_BackgroundGenerationExecutes(t *testing.T) {
	mock := &mockImageGenClient{
		result: testGenerationResult(2),
		done:   make(chan struct{}, 1),
	}
	tool, source := newAsyncTestTool(t, mock)
	ctx, chatID := testRequestContext(102)

	result, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "two lighthouses", "n": 2}))
	require.NoError(t, err)
	assert.Contains(t, result, "accepted")

	<-mock.done
	waitForGateFree(t, tool, chatID)
	assert.Equal(t, 1, mock.callCount())

	files, err := os.ReadDir(tool.imagesDir)
	require.NoError(t, err)
	require.Len(t, files, 2)
	for _, file := range files {
		assert.NotEmpty(t, file.Name())
	}

	chatQueue := source.GetChatQueue(chatID)
	waitForQueueSize(t, chatQueue.Outputs, 1)
	waitForQueueSize(t, chatQueue.Inputs, 1)

	outputs := drainQueue(t, chatQueue.Outputs)
	require.Len(t, outputs, 1)
	assert.Equal(t, 2, len(outputs[0].Images))
}

func TestCall_AdapterReceivesNormalizedRequest(t *testing.T) {
	mock := &mockImageGenClient{
		result: testGenerationResult(3),
		done:   make(chan struct{}, 1),
	}
	tool, _ := newAsyncTestTool(t, mock)
	ctx, chatID := testRequestContext(103)

	_, err := tool.Call(ctx, mustJSON(t, map[string]any{
		"prompt":          "a lighthouse",
		"negative_prompt": "blurry, watermark",
		"aspect_ratio":    "16:9",
		"n":               3,
	}))
	require.NoError(t, err)
	<-mock.done
	waitForGateFree(t, tool, chatID)

	assert.Equal(t, GenerationRequest{
		Prompt:         "a lighthouse",
		NegativePrompt: "blurry, watermark",
		AspectRatio:    "16:9",
		Count:          3,
	}, mock.lastRequest())
}

func TestCall_SameChatFailsFast(t *testing.T) {
	mock := &mockImageGenClient{
		result: testGenerationResult(1),
		delay:  200 * time.Millisecond,
		done:   make(chan struct{}, 2),
	}
	tool, _ := newAsyncTestTool(t, mock)
	ctx, chatID := testRequestContext(104)

	_, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "first"}))
	require.NoError(t, err)

	_, err = tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "second"}))
	require.Error(t, err)
	assert.ErrorIs(t, err, ErrGenerationInProgress)
	assert.Contains(t, err.Error(), "wait")

	<-mock.done
	waitForGateFree(t, tool, chatID)
	assert.Equal(t, 1, mock.callCount(), "the second call must not start a generation")
}

func TestCall_SameChatRaceAdmitsExactlyOne(t *testing.T) {
	mock := &mockImageGenClient{
		result: testGenerationResult(1),
		delay:  150 * time.Millisecond,
		done:   make(chan struct{}, 1),
	}
	tool, _ := newAsyncTestTool(t, mock)
	ctx, chatID := testRequestContext(105)

	const contenders = 8
	args := mustJSON(t, map[string]any{"prompt": "race"})
	start := make(chan struct{})
	errs := make(chan error, contenders)
	var wg sync.WaitGroup
	for i := 0; i < contenders; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			<-start
			_, err := tool.Call(ctx, args)
			errs <- err
		}()
	}
	close(start)
	wg.Wait()
	close(errs)

	successes := 0
	inProgress := 0
	for err := range errs {
		switch {
		case err == nil:
			successes++
		case assert.ErrorIs(t, err, ErrGenerationInProgress):
			inProgress++
		}
	}
	assert.Equal(t, 1, successes, "exactly one contender should acquire the gate")
	assert.Equal(t, contenders-1, inProgress)

	<-mock.done
	waitForGateFree(t, tool, chatID)
	assert.Equal(t, 1, mock.callCount())
}

func TestCall_CrossChatIndependent(t *testing.T) {
	mock := &mockImageGenClient{
		result: testGenerationResult(1),
		delay:  150 * time.Millisecond,
		done:   make(chan struct{}, 2),
	}
	tool, source := newAsyncTestTool(t, mock)

	ctxA, chatA := testRequestContext(106)
	ctxB, chatB := testRequestContext(107)
	_, errA := tool.Call(ctxA, mustJSON(t, map[string]any{"prompt": "chat A"}))
	_, errB := tool.Call(ctxB, mustJSON(t, map[string]any{"prompt": "chat B"}))
	require.NoError(t, errA)
	require.NoError(t, errB)
	assert.True(t, tool.gateHeld(chatA))
	assert.True(t, tool.gateHeld(chatB))

	<-mock.done
	<-mock.done
	waitForGateFree(t, tool, chatA)
	waitForGateFree(t, tool, chatB)
	assert.Equal(t, 2, mock.callCount())
	assert.Equal(t, 0, tool.gateEntryCount(), "gate map should not keep stale entries")
	waitForQueueSize(t, source.GetChatQueue(chatA).Outputs, 1)
	waitForQueueSize(t, source.GetChatQueue(chatB).Outputs, 1)
}

func TestCall_DetachedContextSurvivesCallerCancellation(t *testing.T) {
	mock := &mockImageGenClient{
		result: testGenerationResult(1),
		delay:  150 * time.Millisecond,
		done:   make(chan struct{}, 1),
	}
	tool, _ := newAsyncTestTool(t, mock)

	baseCtx, chatID := testRequestContext(108)
	ctx, cancel := context.WithCancel(baseCtx)
	_, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "detached"}))
	require.NoError(t, err)

	cancel()

	<-mock.done
	waitForGateFree(t, tool, chatID)
	assert.NoError(t, mock.contextError(), "the background generation must not inherit caller cancellation")
}

func TestCall_GateReleasedOnEveryOutcome(t *testing.T) {
	tests := []struct {
		name        string
		result      GenerationResult
		generateErr error
		fillOutputs bool
		wantNotices int
		wantOutputs int
	}{
		{
			name:        "success",
			result:      testGenerationResult(1),
			wantOutputs: 1,
		},
		{
			name:        "provider rejected",
			generateErr: &ProviderError{Outcome: OutcomeRejected, StatusCode: 400, Message: "rejected"},
			wantNotices: 1,
		},
		{
			name:        "provider unknown",
			generateErr: &ProviderError{Outcome: OutcomeUnknown, Message: "unknown"},
			wantNotices: 1,
		},
		{
			name:        "no usable images",
			result:      GenerationResult{ProviderImageCount: 0},
			wantNotices: 1,
		},
		{
			name:        "output queue full",
			result:      testGenerationResult(1),
			fillOutputs: true,
			wantNotices: 1,
			wantOutputs: 1,
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			mock := &mockImageGenClient{
				result: tt.result,
				err:    tt.generateErr,
				done:   make(chan struct{}, 1),
			}
			capacity := 8
			if tt.fillOutputs {
				capacity = 1
			}
			tool, source := newAsyncTestToolWithCapacity(t, mock, capacity)
			chatID := int64(109)
			ctx, _ := testRequestContext(chatID)
			chatQueue := source.GetChatQueue(chatID)
			if tt.fillOutputs {
				require.NoError(t, chatQueue.Outputs.Offer(&models.Carriage{ChatID: chatID}))
			}

			_, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "gate lifecycle"}))
			require.NoError(t, err)

			<-mock.done
			waitForGateFree(t, tool, chatID)

			if tt.wantNotices > 0 {
				waitForQueueSize(t, chatQueue.Inputs, tt.wantNotices)
			}
			assert.Equal(t, tt.wantOutputs, chatQueue.Outputs.Size())
			assert.Equal(t, 0, tool.gateEntryCount())
		})
	}
}

func TestCall_RetryAfterFailureSucceeds(t *testing.T) {
	providerErr := &ProviderError{Outcome: OutcomeRejected, StatusCode: 400, Message: "rejected"}
	mock := &mockImageGenClient{
		err:  providerErr,
		done: make(chan struct{}, 2),
	}
	tool, source := newAsyncTestTool(t, mock)
	ctx, chatID := testRequestContext(110)

	_, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "first attempt"}))
	require.NoError(t, err)
	<-mock.done
	waitForGateFree(t, tool, chatID)

	mock.setOutcome(testGenerationResult(1), nil)
	_, err = tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "second attempt"}))
	require.NoError(t, err)
	<-mock.done
	waitForGateFree(t, tool, chatID)

	chatQueue := source.GetChatQueue(chatID)
	waitForQueueSize(t, chatQueue.Outputs, 1)
	waitForQueueSize(t, chatQueue.Inputs, 2) // failure notice plus success note

	inputs := drainQueue(t, chatQueue.Inputs)
	assert.Equal(t, models.MsgType("tool_notice"), inputs[0].MsgType)
	assert.Equal(t, models.MsgType("mention"), inputs[1].MsgType)
}

func TestCall_FailureNoticeIsAssistantRoleToolNotice(t *testing.T) {
	mock := &mockImageGenClient{
		err: &ProviderError{
			Outcome:    OutcomeRejected,
			StatusCode: 422,
			RequestID:  "prov-rejected",
			Message:    "image generation request was rejected by the provider (HTTP 422): adjust the prompt and retry",
		},
		done: make(chan struct{}, 1),
	}
	tool, source := newAsyncTestTool(t, mock)
	ctx, chatID := testRequestContext(111)

	_, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "rejected"}))
	require.NoError(t, err)
	<-mock.done
	waitForGateFree(t, tool, chatID)

	chatQueue := source.GetChatQueue(chatID)
	waitForQueueSize(t, chatQueue.Inputs, 1)
	assert.Equal(t, 0, chatQueue.Outputs.Size())

	notices := drainQueue(t, chatQueue.Inputs)
	require.Len(t, notices, 1)
	notice := notices[0]
	assert.Equal(t, models.MsgType("tool_notice"), notice.MsgType)
	require.NotNil(t, notice.Msg)
	assert.Equal(t, "assistant", notice.Msg.Role)
	require.NotEqual(t, "system", notice.Msg.Role)
	assert.Equal(t, ImageGeneratorIdentity, notice.Msg.Username)
	assert.Contains(t, notice.Msg.Text, "rejected")
	assert.Contains(t, notice.Msg.Text, ImageGeneratorIdentity)
	assert.Contains(t, notice.Msg.Text, "retry")
}

func TestCall_QueueFullKeepsFilesAndWritesBilledNotice(t *testing.T) {
	mock := &mockImageGenClient{
		result: testGenerationResult(1),
		done:   make(chan struct{}, 1),
	}
	tool := NewImageGenerationTool(testProviderConfig(), t.TempDir())
	t.Cleanup(tool.Close)
	tool.client = mock
	source := newTestQueueSource(1)
	tool.queues = source
	chatID := int64(112)
	ctx, _ := testRequestContext(chatID)
	chatQueue := source.GetChatQueue(chatID)
	require.NoError(t, chatQueue.Outputs.Offer(&models.Carriage{ChatID: chatID}))

	_, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "queue full"}))
	require.NoError(t, err)
	<-mock.done
	waitForGateFree(t, tool, chatID)

	waitForQueueSize(t, chatQueue.Inputs, 1)
	notices := drainQueue(t, chatQueue.Inputs)
	require.Len(t, notices, 1)
	assert.Equal(t, models.MsgType("tool_notice"), notices[0].MsgType)
	assert.Contains(t, notices[0].Msg.Text, string(OutcomeBilledUndelivered))
	assert.Contains(t, notices[0].Msg.Text, "Saved files:")

	files, err := os.ReadDir(tool.imagesDir)
	require.NoError(t, err)
	require.Len(t, files, 1)
	assert.Contains(t, notices[0].Msg.Text, files[0].Name())
	assert.Equal(t, 1, chatQueue.Outputs.Size(), "the pre-existing output carriage should remain")
}

func TestCall_FewerImagesThanRequested(t *testing.T) {
	observed := captureLogs(t)
	result := GenerationResult{
		Images:             [][]byte{testPNGData(), testPNGData()},
		ProviderImageCount: 2,
		ProviderRequestID:  "provider-partial",
	}
	mock := &mockImageGenClient{
		result: result,
		done:   make(chan struct{}, 1),
	}
	tool, source := newAsyncTestTool(t, mock)
	ctx, chatID := testRequestContext(113)

	_, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "four please", "n": 4}))
	require.NoError(t, err)
	<-mock.done
	waitForGateFree(t, tool, chatID)

	chatQueue := source.GetChatQueue(chatID)
	waitForQueueSize(t, chatQueue.Outputs, 1)
	waitForQueueSize(t, chatQueue.Inputs, 1)

	outputs := drainQueue(t, chatQueue.Outputs)
	require.Len(t, outputs, 1)
	assert.Len(t, outputs[0].Images, 2)

	notes := drainQueue(t, chatQueue.Inputs)
	require.Len(t, notes, 1)
	assert.Contains(t, notes[0].Msg.Text, "2 images delivered")

	entries := observed.FilterMessage("Image generation provider returned fewer images than requested").All()
	require.Len(t, entries, 1)
	fields := entries[0].ContextMap()
	assert.Equal(t, int64(4), fields["requested_images"])
	assert.Equal(t, int64(2), fields["returned_images"])
	assert.Equal(t, int64(2), fields["delivered_images"])
}

func TestCall_GenerationErrorUsesUnknownOutcomeForUnclassifiedErrors(t *testing.T) {
	mock := &mockImageGenClient{
		err:  fmt.Errorf("unexpected adapter failure"),
		done: make(chan struct{}, 1),
	}
	tool, source := newAsyncTestTool(t, mock)
	ctx, chatID := testRequestContext(114)

	_, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "unexpected"}))
	require.NoError(t, err)
	<-mock.done
	waitForGateFree(t, tool, chatID)

	chatQueue := source.GetChatQueue(chatID)
	waitForQueueSize(t, chatQueue.Inputs, 1)
	notices := drainQueue(t, chatQueue.Inputs)
	require.Len(t, notices, 1)
	assert.Contains(t, notices[0].Msg.Text, string(OutcomeUnknown))
	assert.NotContains(t, notices[0].Msg.Text, "unexpected adapter failure")
}
