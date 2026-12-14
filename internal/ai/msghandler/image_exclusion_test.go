package msghandler

import (
	"encoding/json"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// requestToolNames decodes the tools array of one captured request body.
func requestToolNames(t *testing.T, body string) []string {
	t.Helper()
	var decoded struct {
		Tools []struct {
			Function struct {
				Name string `json:"name"`
			} `json:"function"`
		} `json:"tools"`
	}
	require.NoError(t, json.Unmarshal([]byte(body), &decoded))
	names := make([]string, 0, len(decoded.Tools))
	for _, tool := range decoded.Tools {
		names = append(names, tool.Function.Name)
	}
	return names
}

const imageExclusionSummaryBody = `{"id":"chatcmpl-img-exclusion","object":"chat.completion","created":1700000000,"model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":"summary text"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}`

// newImageExclusionHandler builds a handler over a real executor whose
// enabled image-generation registration is present.
func newImageExclusionHandler(t *testing.T) *MessageHandler {
	t.Helper()

	registry := tools.GetLangChainToolRegistry()
	prior, priorErr := registry.GetTool("image_generation")
	if priorErr == nil {
		require.NoError(t, registry.RemoveTool("image_generation"))
	}
	t.Cleanup(func() {
		if priorErr == nil {
			assert.NoError(t, registry.RegisterTool(prior))
			return
		}
		_ = registry.RemoveTool("image_generation")
	})

	prev := config.GetConfig()
	config.SetConfig(&config.Config{
		ImageGeneration: config.ImageGenerationConfig{
			Enabled:  true,
			Endpoint: "https://127.0.0.1:18080",
			Model:    "qwen-image-3.0",
		},
		ImagesDir: t.TempDir(),
	})
	t.Cleanup(func() { config.SetConfig(prev) })

	executor, err := tools.NewToolExecutor(NewMockRepository())
	require.NoError(t, err)
	t.Cleanup(func() { _ = executor.Close() })
	require.Contains(t, executor.ListTools(), "image_generation",
		"the enabled fixture must register the tool so the exclusion is observable")

	return &MessageHandler{
		storage:      NewMockRepository(),
		toolExecutor: executor,
		stateManager: requeststate.NewDefaultRequestStateManager(),
	}
}

// TestSummarizationSchemasExcludeImageGeneration pins both auxiliary
// summarization paths: even with an enabled registration, neither request
// advertises the billed image-generation tool.
func TestSummarizationSchemasExcludeImageGeneration(t *testing.T) {
	handler := newImageExclusionHandler(t)

	server, captured := newStatusCaptureServer(t, imageExclusionSummaryBody)
	registerStatusBackend(t, "image-exclusion-summarizer", models.ModelPurposeSummarization, server.URL, 128000)

	messages := []*models.Message{{Role: "user", Text: "hello"}}

	summary, err := handler.summarizeMessages(t.Context(), 990001, "summarize the conversation", messages)
	require.NoError(t, err)
	assert.NotEmpty(t, summary)

	bodies := captured()
	require.Len(t, bodies, 1)
	names := requestToolNames(t, bodies[0])
	assert.Contains(t, names, "sequentialthinking", "the request must carry the non-excluded tools")
	assert.NotContains(t, names, "image_generation",
		"reply summarization must not advertise image_generation")

	summary, err = handler.summarizeMessagesWithInstructions(t.Context(), 990002, messages, "focus on decisions")
	require.NoError(t, err)
	assert.NotEmpty(t, summary)

	bodies = captured()
	require.Len(t, bodies, 2)
	names = requestToolNames(t, bodies[1])
	assert.Contains(t, names, "sequentialthinking")
	assert.NotContains(t, names, "image_generation",
		"compaction summarization must not advertise image_generation")
}
