package imageagent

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
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/internal/ai/agents"
	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/tools/imagegeneration"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/internal/queuepool"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	llms "github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"
)

const integrationProviderRequestID = "provider-request-imageagent"

type integrationProviderRequest struct {
	method        string
	path          string
	body          []byte
	authorization string
}

// integrationProvider is a local OpenAI-compatible image endpoint that can
// hold its response so a test can observe the chat gate while generation is
// in flight.
type integrationProvider struct {
	server      *httptest.Server
	requests    chan integrationProviderRequest
	release     chan struct{}
	releaseOnce sync.Once
	status      int
	body        []byte
}

func newIntegrationProvider(t *testing.T, status int, body []byte, hold bool) *integrationProvider {
	t.Helper()
	provider := &integrationProvider{
		requests: make(chan integrationProviderRequest, 16),
		status:   status,
		body:     body,
	}
	if hold {
		provider.release = make(chan struct{})
	}
	provider.server = httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		requestBody, err := io.ReadAll(r.Body)
		if err != nil {
			http.Error(w, "failed to read request body", http.StatusInternalServerError)
			return
		}
		select {
		case provider.requests <- integrationProviderRequest{
			method:        r.Method,
			path:          r.URL.Path,
			body:          requestBody,
			authorization: r.Header.Get("Authorization"),
		}:
		default:
		}
		if provider.release != nil {
			<-provider.release
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("x-request-id", integrationProviderRequestID)
		w.WriteHeader(provider.status)
		_, _ = w.Write(provider.body)
	}))
	t.Cleanup(provider.server.Close)
	t.Cleanup(provider.unblock)
	return provider
}

func (p *integrationProvider) unblock() {
	p.releaseOnce.Do(func() {
		if p.release != nil {
			close(p.release)
		}
	})
}

func (p *integrationProvider) receiveRequest(t *testing.T) integrationProviderRequest {
	t.Helper()
	select {
	case request := <-p.requests:
		return request
	case <-time.After(3 * time.Second):
		t.Fatal("fake provider received no request")
		return integrationProviderRequest{}
	}
}

func integrationImageResponseBody(t *testing.T, image []byte) []byte {
	t.Helper()
	body, err := json.Marshal(map[string]any{
		"data": []map[string]string{{
			"b64_json": base64.StdEncoding.EncodeToString(image),
		}},
	})
	require.NoError(t, err)
	return body
}

func newIntegrationRawTool(t *testing.T, endpoint, imagesDir string) *imagegeneration.ImageGenerationTool {
	t.Helper()
	raw := imagegeneration.NewImageGenerationTool(config.ImageGenerationConfig{
		Enabled:  true,
		Endpoint: endpoint,
		Model:    "qwen-image-3.0",
	}, imagesDir)
	t.Cleanup(raw.Close)
	return raw
}

func newIntegrationTool(t *testing.T, raw RawGenerator, resolver DefinitionResolver) (*ImageGenerationTool, *queuepool.QueuePool) {
	t.Helper()
	pool := agentpool.New(agentpool.WithMaxWorkers(2), agentpool.WithQueueSize(16))
	t.Cleanup(pool.StopAndWait)
	queues := queuepool.GetQueuePool()
	return NewImageGenerationTool(Config{
		RawTool:            raw,
		FetchUserAgent:     "test-agent",
		FetchTimeout:       5 * time.Second,
		Pool:               pool,
		QueueSource:        queues,
		DefinitionResolver: resolver,
	}), queues
}

func TestIntegration_ImageAgentBackendUsesDefinitionThenVisionThenDefault(t *testing.T) {
	dir := withImagesDir(t)
	reference := makePNG(t, 16, 16)
	writeImageFile(t, dir, "images/routing.png", reference)
	registry := core.GetBackendRegistry()
	provider := newIntegrationProvider(t, http.StatusBadRequest, []byte(`{"error":{"message":"provider refused request"}}`), false)
	register := func(t *testing.T, name, model string, purpose models.ModelPurpose, capacity int) {
		t.Helper()
		baseURL := fmt.Sprintf("%s/v1", provider.server.URL)
		client, err := openai.New(openai.WithToken("test-token"), openai.WithModel(model), openai.WithBaseURL(baseURL))
		require.NoError(t, err)
		require.NoError(t, registry.RegisterBackend(name, config.ModelConfig{
			Name: name, Model: model, URL: baseURL, ContextLength: capacity,
		}, true, purpose, client))
		t.Cleanup(func() { require.NoError(t, registry.RemoveBackend(name)) })
	}
	register(t, "default", "fallback-endpoint-model", models.ModelPurposeChat, 16000)
	register(t, "image-agent-specialist", "special-endpoint-model", "image-purpose", 32000)

	for _, tc := range []struct {
		name        string
		filePurpose string
		model       string
		vision      bool
	}{
		{name: "file wins over vision", filePurpose: " Image-Purpose ", model: "special-endpoint-model", vision: true},
		{name: "missing file purpose uses vision", filePurpose: "missing-purpose", model: "vision-endpoint-model", vision: true},
		{name: "missing vision uses named default", filePurpose: "missing-purpose", model: "fallback-endpoint-model"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if tc.vision {
				register(t, "image-agent-vision", "vision-endpoint-model", models.ModelPurposeVision, 24000)
			}
			agentsDir := t.TempDir()
			file := fmt.Sprintf("---\nname: image-generation\ndescription: Image agent\nmodel: %q\n---\nPrivate image agent instructions.\n", tc.filePurpose)
			require.NoError(t, os.WriteFile(filepath.Join(agentsDir, "image-generation.md"), []byte(file), 0o600))
			loader := agents.NewAgentLoader(agentsDir)
			require.NoError(t, loader.Scan())

			pool := agentpool.New(agentpool.WithMaxWorkers(1))
			t.Cleanup(pool.StopAndWait)
			queue := newTestQueueSource(4)
			raw := newFakeRawGenerator()
			loads := 0
			tool := NewImageGenerationTool(Config{
				RawTool: raw, Pool: pool, QueueSource: queue,
				DefinitionResolver: func() (*agents.Agent, error) {
					loads++
					return loader.GetAgent(agentDefinitionName)
				},
			})
			ctx, _ := requestContext(9205)
			_, err := tool.Call(ctx, `{"prompt":"Draw the reference","references":[{"image_path":"./images/routing.png"}]}`)
			require.NoError(t, err)
			request := provider.receiveRequest(t)
			assert.Equal(t, "/v1/chat/completions", request.path)
			var body map[string]any
			require.NoError(t, json.Unmarshal(request.body, &body))
			assert.Equal(t, tc.model, body["model"])
			assert.Contains(t, string(request.body), "Private image agent instructions.")
			assert.Contains(t, string(request.body), base64.StdEncoding.EncodeToString(reference))
			assert.NotContains(t, strings.ToLower(string(request.body)), strings.TrimSpace(strings.ToLower(tc.filePurpose)))

			notice := queue.waitNotice(t, 9205)
			require.NotNil(t, notice.Msg)
			assert.Contains(t, notice.Msg.Text, "image agent model request failed")
			assert.Empty(t, provider.requests, "generation failure must not dispatch to a different backend")
			assert.Equal(t, 1, loads)
			assert.Zero(t, raw.callCount())
		})
	}
}

func TestIntegration_MainCallRunsAgentRawToolAndDelivers(t *testing.T) {
	dir := withImagesDir(t)
	referenceBytes := makePNG(t, 16, 16)
	writeImageFile(t, dir, "images/ref.png", referenceBytes)
	logs := captureLogs(t)

	originalRead := readReferenceFile
	readStarted := make(chan struct{}, 1)
	releaseRead := make(chan struct{})
	var releaseOnce sync.Once
	releaseReadRef := func() { releaseOnce.Do(func() { close(releaseRead) }) }
	readReferenceFile = func(path string) ([]byte, error) {
		select {
		case readStarted <- struct{}{}:
		default:
		}
		<-releaseRead
		return originalRead(path)
	}
	t.Cleanup(func() { readReferenceFile = originalRead })

	agentsDir := t.TempDir()
	agentFile := filepath.Join(agentsDir, "image-generation.md")
	require.NoError(t, os.WriteFile(agentFile, []byte(`---
name: image-generation
description: Draws images from user requests.
unknown_field: tolerated
---
Operator-defined image agent instructions.
`), 0o600))
	loader := agents.NewAgentLoader(agentsDir)
	require.NoError(t, loader.Scan())
	definition, err := loader.GetAgent(agentDefinitionName)
	require.NoError(t, err, "operator-provided agent definition must resolve through the standard loader")
	assert.Equal(t, "image-generation", definition.Name)
	assert.Equal(t, "Draws images from user requests.", definition.Description)
	assert.Equal(t, "Operator-defined image agent instructions.", definition.Content)
	definitionResolver := func() (*agents.Agent, error) {
		return loader.GetAgent(agentDefinitionName)
	}

	provider := newIntegrationProvider(t, http.StatusOK, integrationImageResponseBody(t, makePNG(t, 20, 20)), true)
	defer provider.unblock()
	defer releaseReadRef()

	llm := scriptedSequence(
		toolCallResponse(toolCall("gen-1", agentGenerationToolName, `{"prompt":"a red fox in the snow","aspect_ratio":"16:9","n":1}`)),
		textResponse("The image is being created."),
	)
	withBackend(t, newTestBackend(llm), nil)

	raw := newIntegrationRawTool(t, fmt.Sprintf("%s/v1", provider.server.URL), t.TempDir())
	tool, queues := newIntegrationTool(t, raw, definitionResolver)
	chatID := int64(9201)
	chatQueue := queues.GetChatQueue(chatID)
	ctx, _ := requestContext(chatID)
	args := mustJSON(t, map[string]any{
		"prompt":     "draw a red fox in the snow",
		"references": []any{map[string]any{"image_path": "./images/ref.png"}},
	})

	start := time.Now()
	acceptance, err := tool.Call(ctx, args)
	elapsed := time.Since(start)
	require.NoError(t, err)
	assert.Contains(t, acceptance, "accepted")
	assert.Contains(t, acceptance, "delivered to this chat")
	assert.Less(t, elapsed, 500*time.Millisecond, "main call must return before asynchronous reference preparation completes")

	select {
	case <-readStarted:
	case <-time.After(3 * time.Second):
		t.Fatal("background reference preparation did not start")
	}

	_, err = tool.Call(ctx, args)
	require.Error(t, err, "a second main call during reference preparation must be refused")
	assert.Equal(t, busyErrorText, err.Error())

	releaseReadRef()
	request := provider.receiveRequest(t)
	assert.Equal(t, http.MethodPost, request.method)
	assert.Equal(t, "/v1/images/generations", request.path)
	assert.Empty(t, request.authorization)

	var providerBody map[string]any
	require.NoError(t, json.Unmarshal(request.body, &providerBody))
	assert.Equal(t, "a red fox in the snow", providerBody["prompt"])
	assert.Equal(t, "qwen-image-3.0", providerBody["model"])
	assert.Equal(t, float64(1), providerBody["n"])
	assert.Equal(t, "1344x768", providerBody["size"])
	assert.NotContains(t, string(request.body), "images/ref.png", "reference images must not reach the provider")
	assert.NotContains(t, string(request.body), "data:image", "reference data URLs must not reach the provider")
	assert.NotContains(t, string(request.body), base64.StdEncoding.EncodeToString(referenceBytes), "reference bytes must not reach the provider")

	_, err = tool.Call(ctx, args)
	require.Error(t, err, "a second main call during generation must be refused")
	assert.ErrorIs(t, err, imagegeneration.ErrGenerationInProgress)

	provider.unblock()

	require.Eventually(t, func() bool {
		return chatQueue.Outputs.Size() == 1 && chatQueue.Inputs.Size() == 1
	}, 5*time.Second, 5*time.Millisecond, "success must deliver one output carriage and one success note")

	output, err := chatQueue.Outputs.Get()
	require.NoError(t, err)
	assert.Equal(t, models.MsgTypeOutputImages, output.MsgType)
	require.Len(t, output.Images, 1)
	savedPath := output.Images[0]
	info, statErr := os.Stat(savedPath)
	require.NoError(t, statErr)
	assert.Positive(t, info.Size())

	note, err := chatQueue.Inputs.Get()
	require.NoError(t, err)
	assert.Equal(t, models.MsgTypeMention, note.MsgType)
	require.NotNil(t, note.Msg)
	assert.Equal(t, "user", note.Msg.Role)
	assert.Equal(t, imagegeneration.ImageGeneratorIdentity, note.Msg.Username)
	assert.Contains(t, note.Msg.Text, "1 image delivered")

	waitForLog(t, logs, zapcore.InfoLevel, "image agent run succeeded")
	assert.Equal(t, 0, chatQueue.Inputs.Size(), "a successful run must not emit a failure notice")
	require.Eventually(t, func() bool {
		lease, leaseErr := raw.AcquireGateLease(chatID)
		if leaseErr != nil {
			return false
		}
		raw.ReleaseGateLease(lease)
		return true
	}, 3*time.Second, 5*time.Millisecond, "generation gate must be released after delivery")

	require.Equal(t, 2, llm.callCount())
	firstCall := llm.callAt(0)
	require.Len(t, firstCall.opts.Tools, 3)
	assert.Equal(t, agentGenerationToolName, firstCall.opts.Tools[0].Function.Name)
	assert.Equal(t, raw.GetOpenAISchema().Function.Name, firstCall.opts.Tools[0].Function.Name)
	assert.Equal(t, definition.Content, firstCall.history[0].Parts[0].(llms.TextContent).Text,
		"operator-provided agent definition must supply the system prompt")
	parts := firstCall.history[1].Parts
	require.Len(t, parts, 2)
	assert.Equal(t, "draw a red fox in the snow", parts[0].(llms.TextContent).Text)
	imagePart, ok := parts[1].(llms.ImageURLContent)
	require.True(t, ok)
	mime, decoded := decodeDataURL(t, imagePart.URL)
	assert.Equal(t, "image/png", mime)
	assert.Equal(t, referenceBytes, decoded)
}

func TestIntegration_AgentFailureOffersBoundedHistoryNotice(t *testing.T) {
	logs := captureLogs(t)
	longDetail := strings.Repeat("x", 2000)
	llm := newScriptedLLM(func(int, context.Context, []llms.MessageContent) (*llms.ContentResponse, error) {
		return nil, fmt.Errorf("model backend failed: %s", longDetail)
	})
	withBackend(t, newTestBackend(llm), nil)

	raw := newIntegrationRawTool(t, "https://127.0.0.1:18080/v1", t.TempDir())
	tool, queues := newIntegrationTool(t, raw, testDefinition)
	chatID := int64(9202)
	chatQueue := queues.GetChatQueue(chatID)
	ctx, _ := requestContext(chatID)

	acceptance, err := tool.Call(ctx, mustJSON(t, map[string]any{"prompt": "draw a red fox"}))
	require.NoError(t, err)
	assert.Contains(t, acceptance, "accepted")

	require.Eventually(t, func() bool {
		return chatQueue.Inputs.Size() == 1
	}, 5*time.Second, 5*time.Millisecond, "a failed run must enqueue one history notice")
	notice, err := chatQueue.Inputs.Get()
	require.NoError(t, err)
	assert.Equal(t, models.MsgTypeToolNotice, notice.MsgType)
	require.NotNil(t, notice.Msg)
	assert.Equal(t, imagegeneration.ImageGeneratorIdentity, notice.Msg.Username)
	assert.Equal(t, "assistant", notice.Msg.Role)
	assert.Contains(t, notice.Msg.Text, failureRuntime)
	assert.LessOrEqual(t, utf8.RuneCountInString(notice.Msg.Text), imagegeneration.MaxNoticeRunes)
	assert.NotContains(t, notice.Msg.Text, longDetail, "long failure detail must be truncated")
	assert.Equal(t, 0, chatQueue.Outputs.Size(), "a failed run must not create a user carriage")
	assert.Equal(t, 0, chatQueue.Inputs.Size(), "a failed run must emit exactly one notice")
	waitForLog(t, logs, zapcore.ErrorLevel, "image agent run failed")
	require.Eventually(t, func() bool {
		lease, leaseErr := raw.AcquireGateLease(chatID)
		if leaseErr != nil {
			return false
		}
		raw.ReleaseGateLease(lease)
		return true
	}, 3*time.Second, 5*time.Millisecond, "generation gate must be released after a failed run")
}
