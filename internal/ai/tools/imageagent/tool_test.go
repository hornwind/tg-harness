package imageagent

import (
	"context"
	"errors"
	"fmt"
	"strings"
	"sync"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	llms "github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap/zapcore"
)

// noopSubmitter is a TaskSubmitter that records nothing and accepts every task.
type noopSubmitter struct{}

func (noopSubmitter) Submit(context.Context, *agentpool.AgentTask) error { return nil }

func newValidationTool(t *testing.T, raw *fakeRawGenerator) *ImageGenerationTool {
	t.Helper()
	return NewImageGenerationTool(Config{
		RawTool:     raw,
		Pool:        noopSubmitter{},
		QueueSource: newTestQueueSource(4),
		PromptResolver: func() (string, error) {
			return "test image agent system prompt", nil
		},
	})
}

func TestMainTool_SchemaAndDescription(t *testing.T) {
	tool := newValidationTool(t, newFakeRawGenerator())

	assert.Equal(t, "image_generation", tool.Name())
	assert.False(t, tool.HasRequestScopedState())

	desc := tool.Description()
	for _, want := range []string{
		"prompt",
		"references",
		"four",
		"image_path",
		"<list_of_images>",
		"./images",
		"image_url",
		"http",
		"https",
		"asynchronous",
		"delivered to the chat",
		"when ready",
	} {
		assert.Contains(t, desc, want)
	}
	assert.NotContains(t, desc, "aspect_ratio")
	assert.NotContains(t, desc, "negative_prompt")

	schema := tool.GetOpenAISchema()
	require.NotNil(t, schema.Function)
	assert.Equal(t, "function", schema.Type)
	assert.Equal(t, "image_generation", schema.Function.Name)
	assert.Equal(t, desc, schema.Function.Description)

	params, ok := schema.Function.Parameters.(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "object", params["type"])
	assert.Equal(t, []string{"prompt"}, params["required"])

	props, ok := params["properties"].(map[string]any)
	require.True(t, ok)
	assert.Len(t, props, 2)
	assert.NotContains(t, props, "aspect_ratio")
	assert.NotContains(t, props, "n")
	assert.NotContains(t, props, "negative_prompt")

	promptProp, ok := props["prompt"].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "string", promptProp["type"])

	refsProp, ok := props["references"].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "array", refsProp["type"])
	assert.Equal(t, 4, refsProp["maxItems"])
	items, ok := refsProp["items"].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "object", items["type"])
	itemProps, ok := items["properties"].(map[string]any)
	require.True(t, ok)
	assert.Len(t, itemProps, 2)
	assert.Contains(t, itemProps, "image_path")
	assert.Contains(t, itemProps, "image_url")
}

func TestCall_StructuralValidationFailures(t *testing.T) {
	raw := newFakeRawGenerator()
	tool := newValidationTool(t, raw)
	ctx, _ := requestContext(900)

	originalStart := startRun
	started := 0
	startRun = func(*runState) {
		started++
	}
	t.Cleanup(func() { startRun = originalStart })
	withBackend(t, newTestBackend(newScriptedLLM(nil)), nil)

	tooMany := make([]any, 5)
	for i := range tooMany {
		tooMany[i] = map[string]any{"image_path": fmt.Sprintf("./images/%d.png", i)}
	}

	tests := []struct {
		name         string
		input        string
		wantContains []string
	}{
		{name: "malformed JSON", input: "not-json", wantContains: []string{"invalid JSON", "prompt"}},
		{name: "JSON array", input: "[]", wantContains: []string{"invalid JSON", "JSON object"}},
		{name: "JSON null", input: "null", wantContains: []string{"JSON object", "null"}},
		{name: "missing prompt", input: `{}`, wantContains: []string{"prompt", "required"}},
		{name: "non-string prompt", input: `{"prompt": 123}`, wantContains: []string{"prompt", "must be a string", "float64"}},
		{name: "empty prompt", input: `{"prompt": ""}`, wantContains: []string{"prompt", "must not be empty"}},
		{name: "whitespace prompt", input: `{"prompt": "   \n\t"}`, wantContains: []string{"prompt", "must not be empty"}},
		{
			name:         "legacy aspect_ratio",
			input:        `{"prompt": "a cat", "aspect_ratio": "16:9"}`,
			wantContains: []string{"aspect_ratio", "shape", "count", "exclusions", "'prompt'"},
		},
		{
			name:         "legacy n and negative_prompt",
			input:        `{"prompt": "a cat", "n": 2, "negative_prompt": "blurry"}`,
			wantContains: []string{"n", "negative_prompt", "shape, image count, and exclusions"},
		},
		{name: "references wrong type", input: `{"prompt": "a cat", "references": "x"}`, wantContains: []string{"references", "array", "string"}},
		{name: "too many references", input: mustJSON(t, map[string]any{"prompt": "a cat", "references": tooMany}), wantContains: []string{"references", "at most 4", "5"}},
		{name: "reference not object", input: `{"prompt": "a cat", "references": ["x"]}`, wantContains: []string{"references[0]", "object"}},
		{name: "reference null", input: `{"prompt": "a cat", "references": [null]}`, wantContains: []string{"references[0]", "object"}},
		{name: "reference both sources", input: `{"prompt": "a cat", "references": [{"image_path": "./images/a.png", "image_url": "https://example.com/a.png"}]}`, wantContains: []string{"references[0]", "both", "image_path", "image_url"}},
		{name: "reference neither source", input: `{"prompt": "a cat", "references": [{"foo": "bar"}]}`, wantContains: []string{"references[0]", "neither", "image_path", "image_url"}},
		{name: "image_path non-string", input: `{"prompt": "a cat", "references": [{"image_path": 42}]}`, wantContains: []string{"references[0].image_path", "string", "float64"}},
		{name: "image_path empty", input: `{"prompt": "a cat", "references": [{"image_path": ""}]}`, wantContains: []string{"references[0].image_path", "must not be empty"}},
		{name: "image_path whitespace", input: `{"prompt": "a cat", "references": [{"image_path": "   "}]}`, wantContains: []string{"references[0].image_path", "must not be empty"}},
		{name: "image_url non-string", input: `{"prompt": "a cat", "references": [{"image_url": 42}]}`, wantContains: []string{"references[0].image_url", "string"}},
		{name: "image_url empty", input: `{"prompt": "a cat", "references": [{"image_url": ""}]}`, wantContains: []string{"references[0].image_url", "must not be empty"}},
		{name: "image_url malformed", input: `{"prompt": "a cat", "references": [{"image_url": "http://[::1"}]}`, wantContains: []string{"references[0].image_url", "absolute", "http:// or https://"}},
		{name: "image_url non-http scheme", input: `{"prompt": "a cat", "references": [{"image_url": "ftp://example.com/a.png"}]}`, wantContains: []string{"references[0].image_url", "absolute", "http:// or https://"}},
		{name: "image_url hostless", input: `{"prompt": "a cat", "references": [{"image_url": "https:///a.png"}]}`, wantContains: []string{"references[0].image_url", "host"}},
		{name: "image_url relative", input: `{"prompt": "a cat", "references": [{"image_url": "/a.png"}]}`, wantContains: []string{"references[0].image_url", "absolute"}},
		{name: "later item position", input: `{"prompt": "a cat", "references": [{"image_path": "./images/a.png"}, {"image_url": "not a url"}]}`, wantContains: []string{"references[1].image_url"}},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			acquiresBefore := raw.acquireCount()
			startedBefore := started
			result, err := tool.Call(ctx, tt.input)
			require.Error(t, err)
			assert.Empty(t, result)
			for _, want := range tt.wantContains {
				assert.Contains(t, err.Error(), want)
			}
			assert.Equal(t, acquiresBefore, raw.acquireCount(), "structural failure must not acquire a lease")
			assert.Equal(t, startedBefore, started, "structural failure must not start a run")
		})
	}
}

func TestCall_StructuralValidationAcceptsOptionalFields(t *testing.T) {
	raw := newFakeRawGenerator()
	tool := newValidationTool(t, raw)

	originalStart := startRun
	var started []*runState
	startRun = func(r *runState) {
		started = append(started, r)
	}
	t.Cleanup(func() { startRun = originalStart })
	withBackend(t, newTestBackend(newScriptedLLM(nil)), nil)

	validInputs := []string{
		`{"prompt": "a cat"}`,
		`{"prompt": "a cat", "unknown": true}`,
		`{"prompt": "a cat", "references": null}`,
		`{"prompt": "a cat", "references": []}`,
		`{"prompt": "a cat", "references": [{"image_path": "./images/a.png"}, {"image_url": "https://example.com/b.png?x=1"}]}`,
	}
	for i, input := range validInputs {
		inputCtx, _ := requestContext(int64(902 + i))
		result, err := tool.Call(inputCtx, input)
		require.NoError(t, err)
		assert.Contains(t, result, "accepted")
	}
	assert.Len(t, started, len(validInputs))
	for _, run := range started {
		run.cancelRun()
	}

	assert.NoError(t, tool.ValidateParameters(map[string]any{"prompt": "a cat", "unrelated": 1}))
	assert.NoError(t, tool.ValidateParameters(map[string]any{
		"prompt":     "a cat",
		"references": []any{map[string]any{"image_url": "https://example.com/a.png"}},
	}))
	assert.Error(t, tool.ValidateParameters(nil))
	assert.Error(t, tool.ValidateParameters(map[string]any{"prompt": "a cat", "aspect_ratio": "1:1"}))
}

func TestCall_NoIOSeamsInvoked(t *testing.T) {
	dir := withImagesDir(t)
	writeImageFile(t, dir, "images/ref.png", makePNG(t, 10, 10))

	originalScope := scopeReferencePath
	originalRead := readReferenceFile
	originalFetch := fetchReferenceURL
	originalValidate := validateReferenceImage
	originalPrepare := prepareReferenceImage
	t.Cleanup(func() {
		scopeReferencePath = originalScope
		readReferenceFile = originalRead
		fetchReferenceURL = originalFetch
		validateReferenceImage = originalValidate
		prepareReferenceImage = originalPrepare
	})

	var mu sync.Mutex
	called := map[string]int{}
	record := func(name string) {
		mu.Lock()
		called[name]++
		mu.Unlock()
	}
	scopeReferencePath = func(string) (string, error) {
		record("scope")
		return "", errors.New("io should not run in main call")
	}
	readReferenceFile = func(string) ([]byte, error) {
		record("read")
		return nil, errors.New("io should not run in main call")
	}
	fetchReferenceURL = func(string, string, time.Duration) ([]byte, string, error) {
		record("fetch")
		return nil, "", errors.New("io should not run in main call")
	}
	validateReferenceImage = func([]byte) (string, error) {
		record("validate")
		return "", errors.New("io should not run in main call")
	}
	prepareReferenceImage = func(context.Context, []byte) ([]byte, string, error) {
		record("prepare")
		return nil, "", errors.New("io should not run in main call")
	}

	raw := newFakeRawGenerator()
	originalStart := startRun
	startedRun := false
	startRun = func(*runState) {
		startedRun = true
	}
	t.Cleanup(func() { startRun = originalStart })
	withBackend(t, newTestBackend(newScriptedLLM(nil)), nil)

	tool := newValidationTool(t, raw)
	ctx, _ := requestContext(902)
	input := `{"prompt": "draw this", "references": [{"image_path": "./images/ref.png"}, {"image_url": "https://example.com/ref.png"}]}`

	start := time.Now()
	result, err := tool.Call(ctx, input)
	elapsed := time.Since(start)
	require.NoError(t, err)
	assert.Contains(t, result, "accepted")
	assert.True(t, startedRun)
	assert.Less(t, elapsed, 500*time.Millisecond)

	mu.Lock()
	defer mu.Unlock()
	assert.Empty(t, called, "main Call must perform no reference I/O")
}

func TestCall_BackendResolution(t *testing.T) {
	ctx, _ := requestContext(910)

	tests := []struct {
		name         string
		backend      VisionBackend
		resolveErr   error
		wantContains []string
	}{
		{
			name:         "resolver error",
			resolveErr:   errors.New("registry unavailable"),
			wantContains: []string{"registry unavailable", "vision"},
		},
		{
			name:         "no backend",
			backend:      nil,
			wantContains: []string{"no vision model", "purpose: vision"},
		},
		{
			name:         "non-vision fallback rejected",
			backend:      testBackend{llm: newScriptedLLM(nil), purpose: models.ModelPurposeDefault},
			wantContains: []string{"purpose 'vision'", "purpose: vision"},
		},
		{
			name:         "vision backend without LLM",
			backend:      testBackend{purpose: models.ModelPurposeVision, llm: nil},
			wantContains: []string{"no LLM configured", "vision-purpose"},
		},
	}

	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			raw := newFakeRawGenerator()
			tool := newValidationTool(t, raw)
			originalStart := startRun
			started := 0
			startRun = func(*runState) {
				started++
			}
			t.Cleanup(func() { startRun = originalStart })
			withBackend(t, tt.backend, tt.resolveErr)

			result, err := tool.Call(ctx, `{"prompt": "a cat"}`)
			require.Error(t, err)
			assert.Empty(t, result)
			for _, want := range tt.wantContains {
				assert.Contains(t, err.Error(), want)
			}
			assert.Equal(t, 0, raw.acquireCount(), "backend failure must not acquire a lease")
			assert.Equal(t, 0, started, "backend failure must not start a run")
		})
	}
}

func TestCall_RealCoreBackendWithoutLLM(t *testing.T) {
	registry := core.GetBackendRegistry()
	name := fmt.Sprintf("imageagent-test-vision-no-llm-%d", time.Now().UnixNano())
	require.NoError(t, registry.RegisterBackend(name, config.ModelConfig{}, true, models.ModelPurposeVision, nil))
	t.Cleanup(func() { _ = registry.RemoveBackend(name) })

	backend, err := registry.GetBackend(name)
	require.NoError(t, err)

	raw := newFakeRawGenerator()
	originalStart := startRun
	started := 0
	startRun = func(*runState) {
		started++
	}
	t.Cleanup(func() { startRun = originalStart })

	tool := NewImageGenerationTool(Config{
		RawTool:     raw,
		Pool:        noopSubmitter{},
		QueueSource: newTestQueueSource(4),
		PromptResolver: func() (string, error) {
			return "prompt", nil
		},
		BackendResolver: func() (VisionBackend, error) {
			return visionBackendAdapter{b: backend}, nil
		},
	})

	ctx, _ := requestContext(956)
	result, err := tool.Call(ctx, `{"prompt":"a cat"}`)
	require.Error(t, err)
	assert.Empty(t, result)
	assert.Contains(t, err.Error(), "no LLM configured")
	assert.Equal(t, 0, raw.acquireCount(), "missing LLM must not acquire a lease")
	assert.Equal(t, 0, started, "missing LLM must not start a run")
}

func TestCall_BusyChatReturnsExistingError(t *testing.T) {
	raw := newFakeRawGenerator()
	tool := newValidationTool(t, raw)
	originalStart := startRun
	var started []*runState
	startRun = func(r *runState) {
		started = append(started, r)
	}
	t.Cleanup(func() { startRun = originalStart })
	withBackend(t, newTestBackend(newScriptedLLM(nil)), nil)

	ctx, _ := requestContext(920)
	_, err := tool.Call(ctx, `{"prompt": "first"}`)
	require.NoError(t, err)
	require.Len(t, started, 1)

	_, err = tool.Call(ctx, `{"prompt": "second"}`)
	require.Error(t, err)
	assert.Equal(t, busyErrorText, err.Error())
	assert.Len(t, started, 1, "busy chat must not start a run")
	assert.True(t, raw.isHeld(920))

	started[0].cancelRun()
}

func TestCall_RequestIDErrors(t *testing.T) {
	raw := newFakeRawGenerator()
	tool := newValidationTool(t, raw)
	withBackend(t, newTestBackend(newScriptedLLM(nil)), nil)

	_, err := tool.Call(context.Background(), `{"prompt": "a cat"}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "request identifier")
	assert.Contains(t, err.Error(), "normal chat turn")

	malformed := requeststate.SetRequestIDInContext(context.Background(), "req_abc_123")
	_, err = tool.Call(malformed, `{"prompt": "a cat"}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "chat identifier")
	assert.Contains(t, err.Error(), "normal chat turn")
	assert.Equal(t, 0, raw.acquireCount())
}

func TestCall_AsyncAcceptanceAndGateLifecycle(t *testing.T) {
	dir := withImagesDir(t)
	writeImageFile(t, dir, "images/ref.png", makePNG(t, 10, 10))

	llmStarted := make(chan struct{}, 1)
	releaseLLM := make(chan struct{})
	var releaseOnce sync.Once
	release := func() { releaseOnce.Do(func() { close(releaseLLM) }) }
	t.Cleanup(release)

	prompt := "draw a lighthouse with a long prompt"
	llm := newScriptedLLM(func(index int, ctx context.Context, _ []llms.MessageContent) (*llms.ContentResponse, error) {
		if index > 0 {
			return textResponse("done"), nil
		}
		select {
		case llmStarted <- struct{}{}:
		default:
		}
		select {
		case <-releaseLLM:
			return toolCallResponse(toolCall("accept-1", agentGenerationToolName, `{"prompt": "a lighthouse"}`)), nil
		case <-ctx.Done():
			return nil, ctx.Err()
		}
	})
	h := newHarness(t, withLLM(llm))

	ctx, mainRequestID := requestContext(930)
	args := mustJSON(t, map[string]any{
		"prompt":     prompt,
		"references": []any{map[string]any{"image_path": "./images/ref.png"}},
	})

	start := time.Now()
	result, err := h.tool.Call(ctx, args)
	elapsed := time.Since(start)
	require.NoError(t, err)
	assert.Contains(t, result, "accepted")
	assert.Contains(t, result, "delivered to this chat")
	assert.Contains(t, result, "when ready")
	assert.NotContains(t, result, "has been generated")
	assert.Less(t, elapsed, 500*time.Millisecond, "main call must return before background work completes")

	select {
	case <-llmStarted:
	case <-time.After(3 * time.Second):
		t.Fatal("background run did not reach the model")
	}

	_, err = h.tool.Call(ctx, args)
	require.Error(t, err)
	assert.Equal(t, busyErrorText, err.Error())
	assert.Equal(t, 0, h.raw.callCount())

	release()
	waitForLog(t, h.logs, zapcore.InfoLevel, "image agent run succeeded")
	assert.False(t, h.raw.isHeld(930))
	assert.Equal(t, 0, h.source.noticeOffers(930))
	assert.Equal(t, 1, h.raw.callCount())

	acceptEntry, ok := logEntryWithMessage(h.logs, zapcore.InfoLevel, "image agent request accepted")
	require.True(t, ok)
	fields := acceptEntry.ContextMap()
	assert.EqualValues(t, 930, fields["chat_id"])
	assert.EqualValues(t, 1, fields["reference_count"])
	assert.EqualValues(t, utf8.RuneCountInString(prompt), fields["prompt_length"])
	runID, ok := fields["run_request_id"].(string)
	require.True(t, ok)
	assert.NotEqual(t, mainRequestID, runID)
	assert.True(t, strings.HasPrefix(runID, "req_930_"))
	for _, entry := range h.logs.All() {
		assert.NotContains(t, entry.Message, prompt)
		for _, field := range entry.ContextMap() {
			assert.NotContains(t, fmt.Sprintf("%v", field), prompt)
		}
	}
}

func TestCall_SyntheticRequestIDUniqueAndChatScoped(t *testing.T) {
	raw := newFakeRawGenerator()
	tool := newValidationTool(t, raw)
	originalStart := startRun
	var runs []*runState
	startRun = func(r *runState) {
		runs = append(runs, r)
	}
	t.Cleanup(func() { startRun = originalStart })
	withBackend(t, newTestBackend(newScriptedLLM(nil)), nil)

	ctxA, requestIDA := requestContext(940)
	_, err := tool.Call(ctxA, `{"prompt": "first chat"}`)
	require.NoError(t, err)
	ctxB, requestIDB := requestContext(941)
	_, err = tool.Call(ctxB, `{"prompt": "second chat"}`)
	require.NoError(t, err)
	require.Len(t, runs, 2)
	for _, run := range runs {
		run.cancelRun()
	}

	runA, runB := runs[0], runs[1]
	assert.NotEqual(t, requestIDA, runA.runRequestID)
	assert.NotEqual(t, requestIDB, runB.runRequestID)
	assert.NotEqual(t, runA.runRequestID, runB.runRequestID)
	assert.True(t, strings.HasPrefix(runA.runRequestID, "req_940_"))
	assert.True(t, strings.HasPrefix(runB.runRequestID, "req_941_"))
	chatA, ok := requeststate.GetChatIDFromRequestID(runA.runRequestID)
	require.True(t, ok)
	assert.EqualValues(t, 940, chatA)
	chatB, ok := requeststate.GetChatIDFromRequestID(runB.runRequestID)
	require.True(t, ok)
	assert.EqualValues(t, 941, chatB)
}

func TestMainTool_OwnedToolSchemas(t *testing.T) {
	tool := newValidationTool(t, newFakeRawGenerator())
	require.NotNil(t, tool.sequential)
	require.NotNil(t, tool.contextStatus)
	assert.Equal(t, "sequentialthinking", tool.sequential.GetOpenAISchema().Function.Name)
	assert.Equal(t, "context_status", tool.contextStatus.GetOpenAISchema().Function.Name)
}

func TestCall_ConfigBackendResolverInjection(t *testing.T) {
	raw := newFakeRawGenerator()
	originalStart := startRun
	var started []*runState
	startRun = func(r *runState) {
		started = append(started, r)
	}
	t.Cleanup(func() { startRun = originalStart })

	backend := newTestBackend(newScriptedLLM(nil))
	backendResolver := func() (VisionBackend, error) { return backend, nil }
	tool := NewImageGenerationTool(Config{
		RawTool:         raw,
		Pool:            noopSubmitter{},
		QueueSource:     newTestQueueSource(4),
		PromptResolver:  func() (string, error) { return "prompt", nil },
		BackendResolver: backendResolver,
	})
	ctx, _ := requestContext(955)
	result, err := tool.Call(ctx, `{"prompt":"a cat"}`)
	require.NoError(t, err)
	assert.Contains(t, result, "accepted")
	require.Len(t, started, 1)
	started[0].cancelRun()

	nonVision := newTestBackend(newScriptedLLM(nil))
	nonVision.purpose = models.ModelPurposeDefault
	tool = NewImageGenerationTool(Config{
		RawTool:         newFakeRawGenerator(),
		Pool:            noopSubmitter{},
		QueueSource:     newTestQueueSource(4),
		BackendResolver: func() (VisionBackend, error) { return nonVision, nil },
	})
	_, err = tool.Call(ctx, `{"prompt":"a cat"}`)
	require.Error(t, err)
	assert.Contains(t, err.Error(), "purpose 'vision'")
}
