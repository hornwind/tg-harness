package imagegeneration

import (
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// dashScopeFakeRequest captures one DashScope provider request.
type dashScopeFakeRequest struct {
	method        string
	path          string
	authorization string
	body          []byte
}

// dashScopeFakeProvider is a local DashScope-compatible endpoint.
type dashScopeFakeProvider struct {
	server   *httptest.Server
	requests chan dashScopeFakeRequest
	count    atomic.Int64
}

// newDashScopeFakeProvider starts a TLS provider that always answers with
// status and body.
func newDashScopeFakeProvider(t *testing.T, status int, body string) *dashScopeFakeProvider {
	t.Helper()
	provider := &dashScopeFakeProvider{requests: make(chan dashScopeFakeRequest, 4)}
	provider.server = httptest.NewTLSServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requestBody, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, "failed to read request body", http.StatusInternalServerError)
			return
		}
		provider.count.Add(1)
		select {
		case provider.requests <- dashScopeFakeRequest{
			method:        r.Method,
			path:          r.URL.Path,
			authorization: r.Header.Get("Authorization"),
			body:          requestBody,
		}:
		default:
		}
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(status)
		_, _ = io.WriteString(w, body)
	}))
	t.Cleanup(provider.server.Close)
	return provider
}

// receiveRequest returns the next captured provider request.
func (p *dashScopeFakeProvider) receiveRequest(t *testing.T) dashScopeFakeRequest {
	t.Helper()
	select {
	case request := <-p.requests:
		return request
	case <-time.After(3 * time.Second):
		t.Fatal("fake DashScope provider received no request")
		return dashScopeFakeRequest{}
	}
}

// newDashScopeIntegrationTool builds a tool against the fake provider with
// real queues and the test TLS client.
func newDashScopeIntegrationTool(t *testing.T, provider *dashScopeFakeProvider) (*ImageGenerationTool, *testQueueSource) {
	t.Helper()
	cfg := config.ImageGenerationConfig{
		Enabled:  true,
		Type:     config.ImageGenerationTypeDashScope,
		Endpoint: dashScopeTestEndpoint(provider.server.URL),
		APIKey:   "test-key",
		Model:    "qwen-image-3.0",
	}
	tool := NewImageGenerationTool(cfg, t.TempDir())
	t.Cleanup(tool.Close)
	// The constructor builds a production client; replace it with the test
	// client that trusts the fake server certificate.
	tool.client.Close()
	tool.client = newDashScopeClient(cfg, provider.server.Client())
	source := newTestQueueSource(8)
	tool.queues = source
	return tool, source
}

func TestDashScopeIntegration_SuccessEndToEnd(t *testing.T) {
	provider := newDashScopeFakeProvider(t, http.StatusOK, dashScopeSuccessBody(t,
		"req-integration",
		dashScopeDataURI(string(testPNGData())),
	))
	tool, source := newDashScopeIntegrationTool(t, provider)
	chatID := int64(7101)
	ctx, _ := testRequestContext(chatID)

	acknowledgment, err := tool.Call(ctx, mustJSON(t, map[string]any{
		"prompt":       "a lighthouse at dusk",
		"aspect_ratio": "16:9",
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
	assert.Equal(t, "/api/v1/services/aigc/multimodal-generation/generation", request.path)
	assert.Equal(t, "Bearer test-key", request.authorization)

	var body map[string]any
	require.NoError(t, json.Unmarshal(request.body, &body))
	assert.Equal(t, "qwen-image-3.0", body["model"])
	parameters, ok := body["parameters"].(map[string]any)
	require.True(t, ok, "parameters must be a JSON object")
	assert.Equal(t, "b64_json", parameters["response_format"])
	assert.Equal(t, "1344*768", parameters["size"])
	input, ok := body["input"].(map[string]any)
	require.True(t, ok, "input must be a JSON object")
	messages, ok := input["messages"].([]any)
	require.True(t, ok, "input.messages must be a JSON array")
	require.Len(t, messages, 1)
	message, ok := messages[0].(map[string]any)
	require.True(t, ok, "the message must be a JSON object")
	assert.Equal(t, "user", message["role"])
	content, ok := message["content"].([]any)
	require.True(t, ok, "message.content must be a JSON array")
	require.Len(t, content, 1)
	contentPart, ok := content[0].(map[string]any)
	require.True(t, ok, "the content item must be a JSON object")
	assert.Equal(t, "a lighthouse at dusk", contentPart["text"])

	outputs := drainQueue(t, chatQueue.Outputs)
	require.Len(t, outputs, 1)
	output := outputs[0]
	assert.Equal(t, models.MsgType("output_images"), output.MsgType)
	require.Len(t, output.Images, 1)
	info, statErr := os.Stat(output.Images[0])
	require.NoError(t, statErr)
	assert.Positive(t, info.Size())
	assert.True(t, strings.HasSuffix(output.Images[0], ".png"))

	notes := drainQueue(t, chatQueue.Inputs)
	require.Len(t, notes, 1)
	assert.Equal(t, models.MsgType("mention"), notes[0].MsgType)
	assert.Contains(t, notes[0].Msg.Text, "1 image delivered")
}

func TestDashScopeIntegration_ProviderErrorWritesToolNotice(t *testing.T) {
	provider := newDashScopeFakeProvider(t, http.StatusBadRequest,
		`{"request_id":"req-1","code":"InvalidParameter","message":"bad size"}`)
	tool, source := newDashScopeIntegrationTool(t, provider)
	chatID := int64(7102)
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
	require.NotNil(t, notice.Msg)
	assert.Contains(t, notice.Msg.Text, imageGeneratorIdentity)
	assert.Contains(t, notice.Msg.Text, string(OutcomeRejected))
	assert.Contains(t, notice.Msg.Text, "InvalidParameter: bad size")
	assert.NotContains(t, notice.Msg.Text, "test-key")
}
