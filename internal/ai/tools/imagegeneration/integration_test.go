package imagegeneration

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const fakeProviderRequestID = "provider-request-integration"

// fakeProviderRequest captures one provider HTTP request.
type fakeProviderRequest struct {
	method        string
	path          string
	body          []byte
	authorization string
}

// fakeProvider is a local OpenAI-compatible image endpoint.
type fakeProvider struct {
	server   *httptest.Server
	requests chan fakeProviderRequest
	count    atomic.Int64
}

// newFakeProvider starts a provider that always answers with status and body.
func newFakeProvider(t *testing.T, status int, body []byte) *fakeProvider {
	t.Helper()
	provider := &fakeProvider{requests: make(chan fakeProviderRequest, 16)}
	provider.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requestBody, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, "failed to read request body", http.StatusInternalServerError)
			return
		}
		provider.count.Add(1)
		select {
		case provider.requests <- fakeProviderRequest{
			method:        r.Method,
			path:          r.URL.Path,
			body:          requestBody,
			authorization: r.Header.Get("Authorization"),
		}:
		default:
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("x-request-id", fakeProviderRequestID)
		w.WriteHeader(status)
		_, _ = w.Write(body)
	}))
	t.Cleanup(provider.server.Close)
	return provider
}

// receiveRequest returns the next captured provider request.
func (p *fakeProvider) receiveRequest(t *testing.T) fakeProviderRequest {
	t.Helper()
	select {
	case request := <-p.requests:
		return request
	case <-time.After(3 * time.Second):
		t.Fatal("fake provider received no request")
		return fakeProviderRequest{}
	}
}

// imageResponseBody encodes images as a successful provider response.
func imageResponseBody(t *testing.T, images ...[]byte) []byte {
	t.Helper()
	payloads := make([]string, 0, len(images))
	for _, image := range images {
		payloads = append(payloads, base64.StdEncoding.EncodeToString(image))
	}
	return rawImageResponse(t, payloads...)
}

// rawImageResponse builds a response from raw b64_json values, allowing
// deliberately defective entries.
func rawImageResponse(t *testing.T, payloads ...string) []byte {
	t.Helper()
	type imageDatum struct {
		B64JSON string `json:"b64_json"`
	}
	response := struct {
		Data []imageDatum `json:"data"`
	}{}
	for _, payload := range payloads {
		response.Data = append(response.Data, imageDatum{B64JSON: payload})
	}
	body, err := json.Marshal(response)
	require.NoError(t, err)
	return body
}

// newIntegrationTool builds a tool against the fake provider with real queues.
func newIntegrationTool(t *testing.T, provider *fakeProvider) (*ImageGenerationTool, *testQueueSource) {
	t.Helper()
	cfg := config.ImageGenerationConfig{
		Enabled:  true,
		Endpoint: fmt.Sprintf("%s/v1", provider.server.URL),
		Model:    "qwen-image-3.0",
	}
	tool := NewImageGenerationTool(cfg, t.TempDir())
	t.Cleanup(tool.Close)
	source := newTestQueueSource(8)
	tool.queues = source
	return tool, source
}

// decodeProviderBody parses a captured provider request body.
func decodeProviderBody(t *testing.T, request fakeProviderRequest) map[string]any {
	t.Helper()
	var body map[string]any
	require.NoError(t, json.Unmarshal(request.body, &body))
	return body
}

// imagePaths returns the saved files in the tool's images directory.
func imagePaths(t *testing.T, tool *ImageGenerationTool) []string {
	t.Helper()
	entries, err := os.ReadDir(tool.imagesDir)
	require.NoError(t, err)
	paths := make([]string, 0, len(entries))
	for _, entry := range entries {
		paths = append(paths, filepath.Join(tool.imagesDir, entry.Name()))
	}
	return paths
}

func TestIntegration_SuccessEndToEnd(t *testing.T) {
	provider := newFakeProvider(t, http.StatusOK, imageResponseBody(t, testPNGData(), testWebPData()))
	tool, source := newIntegrationTool(t, provider)
	chatID := int64(7001)
	ctx, _ := testRequestContext(chatID)

	acknowledgment, err := tool.Call(ctx, mustJSON(t, map[string]any{
		"prompt":       "a lighthouse at dusk",
		"aspect_ratio": "16:9",
		"n":            2,
	}))
	require.NoError(t, err)
	assert.Contains(t, acknowledgment, "accepted")

	chatQueue := source.GetChatQueue(chatID)
	waitForQueueSize(t, chatQueue.Inputs, 1)
	waitForQueueSize(t, chatQueue.Outputs, 1)
	waitForGateFree(t, tool, chatID)
	assert.Equal(t, int64(1), provider.count.Load(), "one invocation must send exactly one provider request")

	request := provider.receiveRequest(t)
	assert.Equal(t, http.MethodPost, request.method)
	assert.Equal(t, "/v1/images/generations", request.path)
	assert.Empty(t, request.authorization, "an empty API key must not send an Authorization header")
	body := decodeProviderBody(t, request)
	assert.Equal(t, "qwen-image-3.0", body["model"])
	assert.Equal(t, "a lighthouse at dusk", body["prompt"])
	assert.Equal(t, float64(2), body["n"])
	assert.Equal(t, "b64_json", body["response_format"])
	assert.Equal(t, "1344x768", body["size"])
	assert.Equal(t, false, body["prompt_extend"])

	outputs := drainQueue(t, chatQueue.Outputs)
	require.Len(t, outputs, 1)
	output := outputs[0]
	assert.Equal(t, models.MsgType("output_images"), output.MsgType)
	require.Len(t, output.Images, 2)
	for _, path := range output.Images {
		info, statErr := os.Stat(path)
		require.NoError(t, statErr)
		assert.Positive(t, info.Size())
	}
	assert.True(t, strings.HasSuffix(output.Images[0], ".png"))
	assert.True(t, strings.HasSuffix(output.Images[1], ".webp"))

	notes := drainQueue(t, chatQueue.Inputs)
	require.Len(t, notes, 1)
	assert.Equal(t, models.MsgType("mention"), notes[0].MsgType)
	assert.Contains(t, notes[0].Msg.Text, "2 images delivered")
}

func TestIntegration_AutoOmitsSize(t *testing.T) {
	provider := newFakeProvider(t, http.StatusOK, imageResponseBody(t, testPNGData()))
	tool, source := newIntegrationTool(t, provider)
	chatID := int64(7002)
	ctx, _ := testRequestContext(chatID)

	_, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "auto sized"}))
	require.NoError(t, err)

	waitForQueueSize(t, source.GetChatQueue(chatID).Outputs, 1)
	waitForGateFree(t, tool, chatID)

	body := decodeProviderBody(t, provider.receiveRequest(t))
	assert.NotContains(t, body, "size", "auto must omit the provider size field")
}

func TestIntegration_FourImages(t *testing.T) {
	provider := newFakeProvider(t, http.StatusOK, imageResponseBody(t, testPNGData(), testPNGData(), testPNGData(), testPNGData()))
	tool, source := newIntegrationTool(t, provider)
	chatID := int64(7003)
	ctx, _ := testRequestContext(chatID)

	_, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "four images", "n": 4}))
	require.NoError(t, err)

	chatQueue := source.GetChatQueue(chatID)
	waitForQueueSize(t, chatQueue.Outputs, 1)
	waitForQueueSize(t, chatQueue.Inputs, 1)
	waitForGateFree(t, tool, chatID)

	outputs := drainQueue(t, chatQueue.Outputs)
	require.Len(t, outputs, 1)
	assert.Len(t, outputs[0].Images, 4)
	notes := drainQueue(t, chatQueue.Inputs)
	require.Len(t, notes, 1)
	assert.Contains(t, notes[0].Msg.Text, "4 images delivered")

	body := decodeProviderBody(t, provider.receiveRequest(t))
	assert.Equal(t, float64(4), body["n"])
}

func TestIntegration_ProviderErrorWritesToolNotice(t *testing.T) {
	errorBody := []byte(`{"error":{"message":"invalid model for image generation","type":"invalid_request_error"}}`)
	provider := newFakeProvider(t, http.StatusBadRequest, errorBody)
	tool, source := newIntegrationTool(t, provider)
	chatID := int64(7004)
	ctx, _ := testRequestContext(chatID)

	_, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "rejected request"}))
	require.NoError(t, err)

	chatQueue := source.GetChatQueue(chatID)
	waitForQueueSize(t, chatQueue.Inputs, 1)
	waitForGateFree(t, tool, chatID)

	assert.Equal(t, 0, chatQueue.Outputs.Size(), "a background failure must not create a user carriage")
	assert.Empty(t, imagePaths(t, tool), "a rejected provider request must not save files")

	notices := drainQueue(t, chatQueue.Inputs)
	require.Len(t, notices, 1)
	notice := notices[0]
	assert.Equal(t, models.MsgType("tool_notice"), notice.MsgType)
	assert.Equal(t, "tool_notice", string(notice.MsgType))
	require.NotNil(t, notice.Msg)
	assert.Equal(t, "assistant", notice.Msg.Role)
	assert.Contains(t, notice.Msg.Text, imageGeneratorIdentity)
	assert.Contains(t, notice.Msg.Text, string(OutcomeRejected))
	assert.Contains(t, notice.Msg.Text, "retry")
}

func TestIntegration_RequestCounting(t *testing.T) {
	provider := newFakeProvider(t, http.StatusOK, imageResponseBody(t, testPNGData()))
	tool, source := newIntegrationTool(t, provider)
	chatID := int64(7005)
	ctx, _ := testRequestContext(chatID)

	_, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "one request"}))
	require.NoError(t, err)

	waitForQueueSize(t, source.GetChatQueue(chatID).Outputs, 1)
	waitForGateFree(t, tool, chatID)

	assert.Equal(t, int64(1), provider.count.Load(), "one invocation must send exactly one provider request")
}

func TestIntegration_PartialImageReturns(t *testing.T) {
	provider := newFakeProvider(t, http.StatusOK, rawImageResponse(t,
		base64.StdEncoding.EncodeToString(testPNGData()),
		"",
	))
	tool, source := newIntegrationTool(t, provider)
	chatID := int64(7006)
	ctx, _ := testRequestContext(chatID)

	_, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "partially defective", "n": 2}))
	require.NoError(t, err)

	chatQueue := source.GetChatQueue(chatID)
	waitForQueueSize(t, chatQueue.Outputs, 1)
	waitForQueueSize(t, chatQueue.Inputs, 1)
	waitForGateFree(t, tool, chatID)

	outputs := drainQueue(t, chatQueue.Outputs)
	require.Len(t, outputs, 1)
	assert.Len(t, outputs[0].Images, 1)

	notes := drainQueue(t, chatQueue.Inputs)
	require.Len(t, notes, 1)
	assert.Equal(t, models.MsgType("mention"), notes[0].MsgType)
	assert.Contains(t, notes[0].Msg.Text, "1 image delivered")
}

func TestIntegration_PartialSaveFailure(t *testing.T) {
	observed := captureLogs(t)
	unsupported := []byte("GIF89a-not-a-supported-image")
	provider := newFakeProvider(t, http.StatusOK, imageResponseBody(t, testPNGData(), unsupported))
	tool, source := newIntegrationTool(t, provider)
	chatID := int64(7007)
	ctx, _ := testRequestContext(chatID)

	_, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "one unsupported", "n": 2}))
	require.NoError(t, err)

	chatQueue := source.GetChatQueue(chatID)
	waitForQueueSize(t, chatQueue.Outputs, 1)
	waitForQueueSize(t, chatQueue.Inputs, 1)
	waitForGateFree(t, tool, chatID)

	outputs := drainQueue(t, chatQueue.Outputs)
	require.Len(t, outputs, 1)
	assert.Len(t, outputs[0].Images, 1)

	notes := drainQueue(t, chatQueue.Inputs)
	require.Len(t, notes, 1)
	assert.Equal(t, models.MsgType("mention"), notes[0].MsgType, "a partial save is a success, not a failure notice")
	assert.Contains(t, notes[0].Msg.Text, "1 image delivered")

	entries := observed.FilterMessage("Some generated images could not be saved").All()
	require.Len(t, entries, 1)
	assert.Equal(t, int64(1), entries[0].ContextMap()["rejected_images"])
}

func TestIntegration_AllImagesUnsupportedIsBilledUndelivered(t *testing.T) {
	unsupported := []byte("GIF89a-not-a-supported-image")
	provider := newFakeProvider(t, http.StatusOK, imageResponseBody(t, unsupported, unsupported))
	tool, source := newIntegrationTool(t, provider)
	chatID := int64(7008)
	ctx, _ := testRequestContext(chatID)

	_, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "no usable image", "n": 2}))
	require.NoError(t, err)

	chatQueue := source.GetChatQueue(chatID)
	waitForQueueSize(t, chatQueue.Inputs, 1)
	waitForGateFree(t, tool, chatID)

	assert.Equal(t, 0, chatQueue.Outputs.Size())
	assert.Empty(t, imagePaths(t, tool))

	notices := drainQueue(t, chatQueue.Inputs)
	require.Len(t, notices, 1)
	assert.Equal(t, models.MsgType("tool_notice"), notices[0].MsgType)
	assert.Contains(t, notices[0].Msg.Text, string(OutcomeBilledUndelivered))
	assert.Contains(t, notices[0].Msg.Text, "check before regenerating")
}

func TestIntegration_FewerImagesThanRequested(t *testing.T) {
	observed := captureLogs(t)
	provider := newFakeProvider(t, http.StatusOK, imageResponseBody(t, testPNGData(), testPNGData()))
	tool, source := newIntegrationTool(t, provider)
	chatID := int64(7009)
	ctx, _ := testRequestContext(chatID)

	_, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "fewer than requested", "n": 4}))
	require.NoError(t, err)

	chatQueue := source.GetChatQueue(chatID)
	waitForQueueSize(t, chatQueue.Outputs, 1)
	waitForQueueSize(t, chatQueue.Inputs, 1)
	waitForGateFree(t, tool, chatID)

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

func TestIntegration_FailureAuditJoinsIdentifiers(t *testing.T) {
	observed := captureLogs(t)
	provider := newFakeProvider(t, http.StatusTooManyRequests, []byte(`{"error":{"message":"rate limited","type":"rate_limit_error"}}`))
	tool, source := newIntegrationTool(t, provider)

	chatID := int64(7010)
	requestID := requeststate.GenerateRequestID(chatID)
	ctx := requeststate.SetRequestIDInContext(context.Background(), requestID)
	prompt := "audit correlation"

	_, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": prompt}))
	require.NoError(t, err)

	waitForQueueSize(t, source.GetChatQueue(chatID).Inputs, 1)
	waitForGateFree(t, tool, chatID)

	entries := observed.FilterMessage("Image generation failed").All()
	require.Len(t, entries, 1, "one background failure must write one audit entry")
	fields := entries[0].ContextMap()
	assert.Equal(t, chatID, fields["chat_id"])
	assert.Equal(t, requestID, fields["request_id"])
	assert.Equal(t, fakeProviderRequestID, fields["provider_request_id"])
	assert.Equal(t, int64(http.StatusTooManyRequests), fields["provider_status"])
	assert.Equal(t, "qwen-image-3.0", fields["model"])
	assert.Equal(t, int64(1), fields["image_count"])
	assert.Equal(t, DefaultAspectRatio, fields["aspect_ratio"])
	assert.Equal(t, string(OutcomeRateLimited), fields["outcome"])
	assert.Equal(t, int64(utf8.RuneCountInString(prompt)), fields["prompt_length"])
}

func TestDetectImageExtension(t *testing.T) {
	tests := []struct {
		name      string
		data      []byte
		wantExt   string
		wantValid bool
	}{
		{name: "png", data: testPNGData(), wantExt: ".png", wantValid: true},
		{name: "jpeg", data: testJPEGData(), wantExt: ".jpg", wantValid: true},
		{name: "webp", data: testWebPData(), wantExt: ".webp", wantValid: true},
		{name: "gif unsupported", data: []byte("GIF89a"), wantValid: false},
		{name: "empty", data: nil, wantValid: false},
		{name: "short riff", data: []byte("RIFF"), wantValid: false},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			ext, ok := detectImageExtension(tt.data)
			assert.Equal(t, tt.wantValid, ok)
			assert.Equal(t, tt.wantExt, ext)
		})
	}
}

func TestDetectImageExtension_RejectsOversizedPayload(t *testing.T) {
	oversized := make([]byte, MaxDecodedImageBytes+1)
	copy(oversized, pngSignature)

	_, ok := detectImageExtension(oversized)
	assert.False(t, ok)
}

func TestImageFilename_ChatScopedSameTimestamp(t *testing.T) {
	const timestamp = int64(1797123940035316442)

	first := imageFilename(111, timestamp, 0, ".png")
	second := imageFilename(222, timestamp, 0, ".png")
	nextImage := imageFilename(111, timestamp, 1, ".png")

	assert.NotEqual(t, first, second, "different chats at the same timestamp must not collide")
	assert.NotEqual(t, first, nextImage, "images in one invocation must not collide")
	assert.Contains(t, first, "img_111_")
	assert.True(t, strings.HasSuffix(first, ".png"))
}

func TestSaveImages_PartialSaveFailure(t *testing.T) {
	tool := NewImageGenerationTool(testProviderConfig(), t.TempDir())
	t.Cleanup(tool.Close)

	paths, rejected, failed := tool.saveImages(333, [][]byte{testPNGData(), []byte("GIF89a")})
	assert.Len(t, paths, 1)
	assert.Equal(t, 1, rejected)
	assert.Equal(t, 0, failed)
	require.FileExists(t, paths[0])
}

func TestSaveImages_AllSavesFailOnUnwritableDirectory(t *testing.T) {
	tool := NewImageGenerationTool(testProviderConfig(), t.TempDir())
	t.Cleanup(tool.Close)

	require.NoError(t, os.Chmod(tool.imagesDir, 0555))
	t.Cleanup(func() { _ = os.Chmod(tool.imagesDir, 0755) })

	paths, rejected, failed := tool.saveImages(334, [][]byte{testPNGData()})
	assert.Empty(t, paths)
	assert.Equal(t, 0, rejected)
	assert.Equal(t, 1, failed)
}

func TestSaveImages_RejectsEmptyAndOversizedPayloads(t *testing.T) {
	tool := NewImageGenerationTool(testProviderConfig(), t.TempDir())
	t.Cleanup(tool.Close)

	oversized := make([]byte, MaxDecodedImageBytes+1)
	copy(oversized, pngSignature)

	paths, rejected, failed := tool.saveImages(335, [][]byte{nil, oversized})
	assert.Empty(t, paths)
	assert.Equal(t, 2, rejected)
	assert.Equal(t, 0, failed)
}

// TestWriteImageFile_ConcurrentChatsSameIndex verifies chat-scoped name
// disjointness and payload integrity for two chats writing the same image index
// concurrently. Timestamp collision and exclusive-creation retry are covered
// deterministically by TestWriteImageFile_CollisionRetriesWithFreshTimestamp.
func TestWriteImageFile_ConcurrentChatsSameIndex(t *testing.T) {
	tool := NewImageGenerationTool(testProviderConfig(), t.TempDir())
	t.Cleanup(tool.Close)

	const iterations = 100

	type writeResult struct {
		path    string
		payload []byte
		err     error
	}

	for iteration := 0; iteration < iterations; iteration++ {
		payloadA := append(testPNGData(), byte(iteration))
		payloadB := append(testJPEGData(), byte(iteration))
		results := make(chan writeResult, 2)

		go func() {
			path, err := tool.writeImageFile(111, 0, ".png", payloadA)
			results <- writeResult{path: path, payload: payloadA, err: err}
		}()
		go func() {
			path, err := tool.writeImageFile(222, 0, ".jpg", payloadB)
			results <- writeResult{path: path, payload: payloadB, err: err}
		}()

		first, second := <-results, <-results
		require.NoError(t, first.err)
		require.NoError(t, second.err)
		require.NotEqual(t, first.path, second.path, "iteration %d produced a filename collision", iteration)

		for _, result := range []writeResult{first, second} {
			require.FileExists(t, result.path)
			data, err := os.ReadFile(result.path)
			require.NoError(t, err)
			assert.Equal(t, result.payload, data, "file %s must contain its own payload", result.path)
		}
	}
}

// TestWriteImageFile_CollisionRetriesWithFreshTimestamp pins exclusive-creation
// retry behavior: an existing file is never overwritten and the retry uses a
// fresh timestamp.
func TestWriteImageFile_CollisionRetriesWithFreshTimestamp(t *testing.T) {
	tool := NewImageGenerationTool(testProviderConfig(), t.TempDir())
	t.Cleanup(tool.Close)

	const (
		chatID    = int64(555)
		index     = 0
		timestamp = int64(1797123940035316442)
	)
	collidingPath := filepath.Join(tool.imagesDir, imageFilename(chatID, timestamp, index, ".png"))
	sentinel := []byte("existing file must not be overwritten")
	require.NoError(t, os.WriteFile(collidingPath, sentinel, 0644))

	timestamps := []int64{timestamp, timestamp + 1}
	calls := 0
	tool.now = func() int64 {
		if calls >= len(timestamps) {
			return timestamps[len(timestamps)-1] + 1
		}
		value := timestamps[calls]
		calls++
		return value
	}

	payload := append(testPNGData(), 'n', 'e', 'w')
	path, err := tool.writeImageFile(chatID, index, ".png", payload)
	require.NoError(t, err)
	assert.NotEqual(t, collidingPath, path)
	assert.Equal(t, filepath.Join(tool.imagesDir, imageFilename(chatID, timestamp+1, index, ".png")), path)

	existing, err := os.ReadFile(collidingPath)
	require.NoError(t, err)
	assert.Equal(t, sentinel, existing, "exclusive creation must not overwrite an existing file")

	created, err := os.ReadFile(path)
	require.NoError(t, err)
	assert.Equal(t, payload, created)
}

// TestWriteImageFile_CollisionExhaustsAttempts verifies the bounded retry loop
// fails without ever overwriting the colliding file.
func TestWriteImageFile_CollisionExhaustsAttempts(t *testing.T) {
	tool := NewImageGenerationTool(testProviderConfig(), t.TempDir())
	t.Cleanup(tool.Close)

	const (
		chatID    = int64(556)
		index     = 0
		timestamp = int64(1797123940035316443)
	)
	collidingPath := filepath.Join(tool.imagesDir, imageFilename(chatID, timestamp, index, ".png"))
	sentinel := []byte("existing file must not be overwritten")
	require.NoError(t, os.WriteFile(collidingPath, sentinel, 0644))
	tool.now = func() int64 { return timestamp }

	path, err := tool.writeImageFile(chatID, index, ".png", testPNGData())
	require.Error(t, err)
	assert.Empty(t, path)
	assert.Contains(t, err.Error(), fmt.Sprintf("after %d attempts", maxFilenameAttempts))

	existing, readErr := os.ReadFile(collidingPath)
	require.NoError(t, readErr)
	assert.Equal(t, sentinel, existing)
}
