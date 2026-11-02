package graphwire

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	gmodels "github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/prompts"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// fakePool executes submitted tasks synchronously on the caller's
// context, standing in for the real pool where pool mechanics are not
// under test.
type fakePool struct {
	mu       sync.Mutex
	failWith error
	tasks    []*agentpool.AgentTask
}

func (p *fakePool) Submit(ctx context.Context, task *agentpool.AgentTask) error {
	p.mu.Lock()
	defer p.mu.Unlock()
	if p.failWith != nil {
		return p.failWith
	}
	p.tasks = append(p.tasks, task)
	result := &agentpool.AgentResult{TaskID: task.ID}
	result.Response, result.Error = task.Agent.Execute(ctx, task.History, task.LLMOptions...)
	if task.OnComplete != nil {
		task.OnComplete(result)
	}
	return nil
}

func (p *fakePool) submitted() []*agentpool.AgentTask {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]*agentpool.AgentTask(nil), p.tasks...)
}

// bodyCapture records the last request body under a mutex.
type bodyCapture struct {
	mu   sync.Mutex
	body []byte
}

func (c *bodyCapture) set(b []byte) {
	c.mu.Lock()
	defer c.mu.Unlock()
	c.body = b
}

func (c *bodyCapture) get() []byte {
	c.mu.Lock()
	defer c.mu.Unlock()
	return c.body
}

type scriptedResp struct {
	status  int
	content string
}

// chatBody builds a minimal chat-completions 200 body carrying content.
func chatBody(content string) map[string]any {
	return map[string]any{
		"id":      "chatcmpl-test",
		"object":  "chat.completion",
		"created": 1,
		"model":   "test-model",
		"choices": []any{map[string]any{
			"index":         0,
			"finish_reason": "stop",
			"message":       map[string]any{"role": "assistant", "content": content},
		}},
	}
}

// newScriptedServer returns an httptest chat-completions server serving
// the scripted responses in order (repeating the last entry once the
// script is exhausted) and counting requests.
func newScriptedServer(t *testing.T, script []scriptedResp) (*httptest.Server, *atomic.Int32) {
	t.Helper()
	var calls atomic.Int32
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		i := int(calls.Add(1)) - 1
		resp := script[min(i, len(script)-1)]
		if resp.status != http.StatusOK {
			http.Error(w, "scripted failure", resp.status)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(chatBody(resp.content))
	}))
	t.Cleanup(srv.Close)
	return srv, &calls
}

// registerBackend registers a real backend, backed by a real LLM pointing
// at srvURL, in the real global BackendRegistry under a unique name.
func registerBackend(t *testing.T, name string, native bool, srvURL string) {
	t.Helper()
	gen, err := openai.New(
		openai.WithToken("test-token"),
		openai.WithModel("test-model"),
		openai.WithBaseURL(fmt.Sprintf("%s/v1", srvURL)),
	)
	require.NoError(t, err)
	cfg := config.ModelConfig{
		Name:                     name,
		Url:                      srvURL,
		JSONSchemaResponseFormat: native,
	}
	require.NoError(t, core.GetBackendRegistry().RegisterBackend(name, cfg, true, models.ModelPurposeChat, gen))
}

func newTestAdapter(t *testing.T, pool poolSubmitter, defaultName, smallName string, wait llmWaitFunc, randFn func() float64) *LLMAdapter {
	t.Helper()
	adapter, err := NewLLMAdapter(LLMAdapterConfig{
		Registry: core.GetBackendRegistry(),
		Pool:     pool,
		Backends: map[llm.Tier]string{
			llm.TierDefault: defaultName,
			llm.TierSmall:   smallName,
		},
		Wait: wait,
		Rand: randFn,
	})
	require.NoError(t, err)
	return adapter
}

func testSchema() *llm.Schema {
	return &llm.Schema{
		Name: "extraction",
		Properties: []llm.Property{
			{Name: "answer", Type: "string", Required: true},
		},
	}
}

func baseMessages() []llm.Message {
	return []llm.Message{
		{Role: llm.RoleSystem, Text: "system instructions"},
		{Role: llm.RoleUser, Text: "user input"},
	}
}

func TestGenerateNativeAndFallbackWire(t *testing.T) {
	const languageInstr = "\nAlways answer in English."
	testCases := []struct {
		name   string
		native bool
	}{
		{name: "native json_schema wrapper", native: true},
		{name: "fallback json_object wrapper", native: false},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			var captured bodyCapture
			srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
				body, _ := io.ReadAll(r.Body)
				captured.set(body)
				w.Header().Set("Content-Type", "application/json")
				_ = json.NewEncoder(w).Encode(chatBody(`{"answer": "ok"}`))
			}))
			t.Cleanup(srv.Close)

			backendName := "graphwire-wire-fallback"
			if tc.native {
				backendName = "graphwire-wire-native"
			}
			registerBackend(t, backendName, tc.native, srv.URL)

			messages := []llm.Message{
				{Role: llm.RoleSystem, Text: "You extract\u200bfacts."},
				{Role: llm.RoleUser, Text: "user input"},
			}
			snapshot := append([]llm.Message(nil), messages...)
			pool := &fakePool{}
			adapter, err := NewLLMAdapter(LLMAdapterConfig{
				Registry:            core.GetBackendRegistry(),
				Pool:                pool,
				Backends:            map[llm.Tier]string{llm.TierDefault: backendName, llm.TierSmall: backendName},
				LanguageInstruction: languageInstr,
				Wait:                func(context.Context, time.Duration) error { return nil },
				Rand:                func() float64 { return 0 },
			})
			require.NoError(t, err)

			raw, err := adapter.Generate(t.Context(), llm.TierDefault, messages, testSchema())
			require.NoError(t, err)
			assert.Equal(t, `{"answer": "ok"}`, raw)
			require.Equal(t, snapshot, messages, "caller messages must be unchanged")

			var req struct {
				Messages []struct {
					Role    string `json:"role"`
					Content string `json:"content"`
				} `json:"messages"`
				Temperature    float64         `json:"temperature"`
				ResponseFormat json.RawMessage `json:"response_format"`
			}
			require.NoError(t, json.Unmarshal(captured.get(), &req))
			assert.Equal(t, generationTemperature, req.Temperature)

			serialized, err := testSchema().Serialize()
			require.NoError(t, err)

			require.Len(t, req.Messages, 2)
			assert.Equal(t, "system", req.Messages[0].Role)
			// CleanInput strips the zero-width space; the language
			// instruction lands on message 0 in both branches.
			assert.Equal(t, fmt.Sprintf("You extractfacts.%s", languageInstr), req.Messages[0].Content)
			assert.Equal(t, "user", req.Messages[1].Role)
			if tc.native {
				var fmtMap map[string]any
				require.NoError(t, json.Unmarshal(req.ResponseFormat, &fmtMap))
				assert.Equal(t, "json_schema", fmtMap["type"])
				inner, ok := fmtMap["json_schema"].(map[string]any)
				require.True(t, ok)
				assert.Equal(t, "extraction", inner["name"])
				assert.Equal(t, false, inner["strict"])
				var direct any
				require.NoError(t, json.Unmarshal([]byte(serialized), &direct))
				assert.Equal(t, direct, inner["schema"])
				assert.Equal(t, "user input", req.Messages[1].Content)
				assert.NotContains(t, req.Messages[1].Content, "Respond with a JSON object")
			} else {
				var fmtMap map[string]any
				require.NoError(t, json.Unmarshal(req.ResponseFormat, &fmtMap))
				assert.Len(t, fmtMap, 1)
				assert.Equal(t, "json_object", fmtMap["type"])
				assert.Equal(t,
					fmt.Sprintf("user input%s", fmt.Sprintf(schemaAppendFormat, serialized)),
					req.Messages[1].Content)
			}

			// One single-shot task, fresh empty history per task.
			tasks := pool.submitted()
			require.Len(t, tasks, 1)
			require.NotNil(t, tasks[0].History)
			assert.Empty(t, *tasks[0].History)
		})
	}
}

func TestSchemaSerializationParity(t *testing.T) {
	dynamic := llm.NewDynamicSchema("dynamic", []gmodels.SchemaEntry{
		{Name: "name", Type: "string", Description: "entity name", Required: true},
		{Name: "aliases", Type: "string[]", Nullable: true, HasDefault: true},
		{Name: "weight", Type: "number", HasDefault: true, Default: 1.5},
	})
	schemas := map[string]*llm.Schema{
		"ExtractedEntitiesSchema":   prompts.ExtractedEntitiesSchema(),
		"ExtractedEdgesSchema":      prompts.ExtractedEdgesSchema(),
		"CombinedExtractionSchema":  prompts.CombinedExtractionSchema(),
		"EdgeTimestampsSchema":      prompts.EdgeTimestampsSchema(),
		"BatchEdgeTimestampsSchema": prompts.BatchEdgeTimestampsSchema(),
		"NodeDuplicateSchema":       prompts.NodeDuplicateSchema(),
		"NodeResolutionsSchema":     prompts.NodeResolutionsSchema(),
		"EdgeDuplicateSchema":       prompts.EdgeDuplicateSchema(),
		"SummarizedEntitiesSchema":  prompts.SummarizedEntitiesSchema(),
		"SummarySchema":             prompts.SummarySchema(),
		"SummaryDescriptionSchema":  prompts.SummaryDescriptionSchema(),
		"NewDynamicSchema":          dynamic,
	}
	for name, schema := range schemas {
		t.Run(name, func(t *testing.T) {
			serialized, err := schema.Serialize()
			require.NoError(t, err)
			wrapper, err := nativeFormatPayload(schema.Name, serialized)
			require.NoError(t, err)
			var parsed struct {
				Type       string `json:"type"`
				JSONSchema struct {
					Name   string          `json:"name"`
					Strict bool            `json:"strict"`
					Schema json.RawMessage `json:"schema"`
				} `json:"json_schema"`
			}
			require.NoError(t, json.Unmarshal(wrapper, &parsed))
			assert.Equal(t, "json_schema", parsed.Type)
			assert.Equal(t, schema.Name, parsed.JSONSchema.Name)
			assert.False(t, parsed.JSONSchema.Strict)
			var embedded, direct any
			require.NoError(t, json.Unmarshal(parsed.JSONSchema.Schema, &embedded))
			require.NoError(t, json.Unmarshal([]byte(serialized), &direct))
			assert.Equal(t, direct, embedded)
		})
	}

	// The serialized object keeps its pinned key layout inside the
	// wrapper: additionalProperties stays absent, $defs/$ref structure,
	// title, required and type survive the embedding.
	serialized, err := prompts.CombinedExtractionSchema().Serialize()
	require.NoError(t, err)
	var obj map[string]any
	require.NoError(t, json.Unmarshal([]byte(serialized), &obj))
	assert.NotContains(t, obj, "additionalProperties")
	assert.Contains(t, obj, "$defs")
	assert.Contains(t, obj, "title")
	assert.Contains(t, obj, "required")
	assert.Equal(t, "object", obj["type"])
	props, ok := obj["properties"].(map[string]any)
	require.True(t, ok)
	entities, ok := props["extracted_entities"].(map[string]any)
	require.True(t, ok)
	items, ok := entities["items"].(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "#/$defs/CombinedEntity", items["$ref"])
}

func TestMissingBackendFailsLoudly(t *testing.T) {
	srv, calls := newScriptedServer(t, []scriptedResp{{status: http.StatusOK, content: `{"answer":"ok"}`}})
	registerBackend(t, "graphwire-present-small", false, srv.URL)

	t.Run("unregistered name is terminal Query", func(t *testing.T) {
		adapter := newTestAdapter(t, &fakePool{}, "graphwire-no-such-backend", "graphwire-present-small", nil, nil)
		_, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
		require.Error(t, err)
		ge, ok := errors.AsType[*grapherr.Error](err)
		require.True(t, ok)
		assert.Equal(t, grapherr.KindQuery, ge.Kind)
		assert.Contains(t, err.Error(), "graphwire-no-such-backend")
		assert.EqualValues(t, 0, calls.Load())
	})

	t.Run("tier missing from Backends is terminal Query", func(t *testing.T) {
		// Built directly: NewLLMAdapter rejects an incomplete map, so
		// this exercises the runtime lookup path.
		adapter := &LLMAdapter{
			registry: core.GetBackendRegistry(),
			pool:     &fakePool{},
			backends: map[llm.Tier]string{llm.TierDefault: "graphwire-present-small"},
			wait:     func(context.Context, time.Duration) error { return nil },
			rand:     func() float64 { return 0 },
		}
		_, err := adapter.Generate(t.Context(), llm.TierSmall, baseMessages(), testSchema())
		require.Error(t, err)
		ge, ok := errors.AsType[*grapherr.Error](err)
		require.True(t, ok)
		assert.Equal(t, grapherr.KindQuery, ge.Kind)
		assert.EqualValues(t, 0, calls.Load())
	})
}

func TestRetryTableAndBound(t *testing.T) {
	recordingWait := func(waits *[]time.Duration) llmWaitFunc {
		return func(_ context.Context, d time.Duration) error {
			*waits = append(*waits, d)
			return nil
		}
	}
	fixedRand := func() float64 { return 0.5 }
	assertBounds := func(t *testing.T, waits []time.Duration) {
		t.Helper()
		for _, w := range waits {
			assert.GreaterOrEqual(t, w, minBackoff)
			assert.LessOrEqual(t, w, maxBackoff)
		}
	}

	t.Run("429 then 500 then 200 succeeds on the third attempt", func(t *testing.T) {
		srv, calls := newScriptedServer(t, []scriptedResp{
			{status: http.StatusTooManyRequests},
			{status: http.StatusInternalServerError},
			{status: http.StatusOK, content: `{"answer":"ok"}`},
		})
		registerBackend(t, "graphwire-retry-mixed", false, srv.URL)
		var waits []time.Duration
		adapter := newTestAdapter(t, &fakePool{}, "graphwire-retry-mixed", "graphwire-retry-mixed", recordingWait(&waits), fixedRand)

		raw, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
		require.NoError(t, err)
		assert.Equal(t, `{"answer":"ok"}`, raw)
		assert.EqualValues(t, 3, calls.Load())
		require.Len(t, waits, 2)
		// rand 0.5: base 10s -> 5s + 2.5s, base 20s -> 10s + 5s.
		assert.Equal(t, 7500*time.Millisecond, waits[0])
		assert.Equal(t, 15*time.Second, waits[1])
		assertBounds(t, waits)
	})

	t.Run("408 is terminal and not retried", func(t *testing.T) {
		srv, calls := newScriptedServer(t, []scriptedResp{
			{status: http.StatusRequestTimeout},
			{status: http.StatusOK, content: `{"answer":"ok"}`},
		})
		registerBackend(t, "graphwire-retry-408", false, srv.URL)
		var waits []time.Duration
		adapter := newTestAdapter(t, &fakePool{}, "graphwire-retry-408", "graphwire-retry-408", recordingWait(&waits), fixedRand)

		_, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
		require.Error(t, err)
		ge, ok := errors.AsType[*grapherr.Error](err)
		require.True(t, ok)
		assert.Equal(t, grapherr.KindQuery, ge.Kind)
		se, ok := errors.AsType[*openai.APIStatusError](err)
		require.True(t, ok)
		assert.Equal(t, http.StatusRequestTimeout, se.StatusCode)
		assert.EqualValues(t, 1, calls.Load())
		assert.Empty(t, waits)
	})

	t.Run("empty content retries to exhaustion as Transport", func(t *testing.T) {
		srv, calls := newScriptedServer(t, []scriptedResp{
			{status: http.StatusOK, content: ""},
			{status: http.StatusOK, content: ""},
			{status: http.StatusOK, content: ""},
			{status: http.StatusOK, content: ""},
		})
		registerBackend(t, "graphwire-retry-empty", false, srv.URL)
		var waits []time.Duration
		adapter := newTestAdapter(t, &fakePool{}, "graphwire-retry-empty", "graphwire-retry-empty", recordingWait(&waits), fixedRand)

		_, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
		require.Error(t, err)
		ge, ok := errors.AsType[*grapherr.Error](err)
		require.True(t, ok)
		assert.Equal(t, grapherr.KindTransport, ge.Kind)
		assert.ErrorIs(t, err, errEmptyResponse)
		assert.Contains(t, err.Error(), "after 4 attempts")
		assert.EqualValues(t, 4, calls.Load())
		require.Len(t, waits, 3)
		assertBounds(t, waits)
	})

	t.Run("invalid JSON retries to exhaustion as Transport", func(t *testing.T) {
		srv, calls := newScriptedServer(t, []scriptedResp{
			{status: http.StatusOK, content: "not json, just prose"},
			{status: http.StatusOK, content: "still not json"},
			{status: http.StatusOK, content: "nope"},
			{status: http.StatusOK, content: "never json"},
		})
		registerBackend(t, "graphwire-retry-json", false, srv.URL)
		var waits []time.Duration
		adapter := newTestAdapter(t, &fakePool{}, "graphwire-retry-json", "graphwire-retry-json", recordingWait(&waits), fixedRand)

		_, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
		require.Error(t, err)
		ge, ok := errors.AsType[*grapherr.Error](err)
		require.True(t, ok)
		assert.Equal(t, grapherr.KindTransport, ge.Kind)
		assert.ErrorIs(t, err, errJSONDecode)
		assert.EqualValues(t, 4, calls.Load())
		require.Len(t, waits, 3)
	})

	t.Run("429 is capped at four attempts", func(t *testing.T) {
		srv, calls := newScriptedServer(t, []scriptedResp{
			{status: http.StatusTooManyRequests},
			{status: http.StatusTooManyRequests},
			{status: http.StatusTooManyRequests},
			{status: http.StatusTooManyRequests},
			{status: http.StatusTooManyRequests},
			{status: http.StatusTooManyRequests},
		})
		registerBackend(t, "graphwire-retry-cap", false, srv.URL)
		var waits []time.Duration
		pool := &fakePool{}
		adapter := newTestAdapter(t, pool, "graphwire-retry-cap", "graphwire-retry-cap", recordingWait(&waits), fixedRand)

		_, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
		require.Error(t, err)
		ge, ok := errors.AsType[*grapherr.Error](err)
		require.True(t, ok)
		assert.Equal(t, grapherr.KindQuery, ge.Kind)
		se, ok := errors.AsType[*openai.APIStatusError](err)
		require.True(t, ok)
		assert.Equal(t, http.StatusTooManyRequests, se.StatusCode)
		assert.Contains(t, err.Error(), "after 4 attempts")
		assert.EqualValues(t, 4, calls.Load())
		require.Len(t, waits, 3)
		assertBounds(t, waits)

		// Four attempts, four single-shot tasks, each with a fresh
		// empty history pointer.
		tasks := pool.submitted()
		require.Len(t, tasks, 4)
		for _, task := range tasks {
			require.NotNil(t, task.History)
			assert.Empty(t, *task.History)
		}
	})

	t.Run("5xx exhaustion is Transport", func(t *testing.T) {
		srv, calls := newScriptedServer(t, []scriptedResp{
			{status: http.StatusBadGateway},
			{status: http.StatusBadGateway},
			{status: http.StatusBadGateway},
			{status: http.StatusBadGateway},
			{status: http.StatusBadGateway},
		})
		registerBackend(t, "graphwire-retry-5xx", false, srv.URL)
		var waits []time.Duration
		adapter := newTestAdapter(t, &fakePool{}, "graphwire-retry-5xx", "graphwire-retry-5xx", recordingWait(&waits), fixedRand)

		_, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
		require.Error(t, err)
		ge, ok := errors.AsType[*grapherr.Error](err)
		require.True(t, ok)
		assert.Equal(t, grapherr.KindTransport, ge.Kind)
		assert.EqualValues(t, 4, calls.Load())
	})

	t.Run("cancellation during wait prevents another attempt", func(t *testing.T) {
		srv, calls := newScriptedServer(t, []scriptedResp{
			{status: http.StatusTooManyRequests},
			{status: http.StatusOK, content: `{"answer":"ok"}`},
		})
		registerBackend(t, "graphwire-retry-cancel", false, srv.URL)
		cancelingWait := func(context.Context, time.Duration) error { return context.Canceled }
		adapter := newTestAdapter(t, &fakePool{}, "graphwire-retry-cancel", "graphwire-retry-cancel", cancelingWait, fixedRand)

		_, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
		require.Error(t, err)
		ge, ok := errors.AsType[*grapherr.Error](err)
		require.True(t, ok)
		assert.Equal(t, grapherr.KindCancelled, ge.Kind)
		assert.EqualValues(t, 1, calls.Load())
	})
}

func TestValidateOnceTerminal(t *testing.T) {
	srv, calls := newScriptedServer(t, []scriptedResp{
		{status: http.StatusTooManyRequests},
		{status: http.StatusOK, content: `{"other": 1}`},
		{status: http.StatusOK, content: `{"answer":"never reached"}`},
	})
	registerBackend(t, "graphwire-validate", false, srv.URL)
	var waits []time.Duration
	adapter := newTestAdapter(t, &fakePool{}, "graphwire-validate", "graphwire-validate",
		func(_ context.Context, d time.Duration) error {
			waits = append(waits, d)
			return nil
		}, func() float64 { return 0 })

	_, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
	require.Error(t, err)
	ge, ok := errors.AsType[*grapherr.Error](err)
	require.True(t, ok)
	assert.Equal(t, grapherr.KindValidation, ge.Kind)
	assert.Contains(t, err.Error(), `"answer" is missing`)

	// Validation runs once after the final decode and is terminal: the
	// 429 was retried, the schema violation was not.
	assert.EqualValues(t, 2, calls.Load())
	require.Len(t, waits, 1)
}
