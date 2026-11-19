package graphwire

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"
	"unicode/utf8"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/graphmemory/grapherr"
	"github.com/hornwind/tg-harness/internal/graphmemory/llm"
	gmodels "github.com/hornwind/tg-harness/internal/graphmemory/models"
	"github.com/hornwind/tg-harness/internal/graphmemory/prompts"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	agent "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"go.uber.org/zap"
	"go.uber.org/zap/zapcore"
	"go.uber.org/zap/zaptest/observer"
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

// requestLog records the body of every scripted request in call order.
type requestLog struct {
	mu     sync.Mutex
	bodies [][]byte
}

func (l *requestLog) add(b []byte) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.bodies = append(l.bodies, b)
}

func (l *requestLog) all() [][]byte {
	l.mu.Lock()
	defer l.mu.Unlock()
	return append([][]byte(nil), l.bodies...)
}

// wireMessage is one entry of the chat-completions messages array.
type wireMessage struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

// messagesAt decodes the n-th recorded request's messages array.
func messagesAt(t *testing.T, log *requestLog, n int) []wireMessage {
	t.Helper()
	bodies := log.all()
	require.Greater(t, len(bodies), n, "request %d was never recorded", n)
	var req struct {
		Messages []wireMessage `json:"messages"`
	}
	require.NoError(t, json.Unmarshal(bodies[n], &req))
	return req.Messages
}

// newCapturingServer mirrors newScriptedServer but also records every
// request body, so tests can assert the wire shape per attempt.
func newCapturingServer(t *testing.T, script []scriptedResp) (*httptest.Server, *atomic.Int32, *requestLog) {
	t.Helper()
	var calls atomic.Int32
	log := &requestLog{}
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, _ := io.ReadAll(r.Body)
		log.add(body)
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
	return srv, &calls, log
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
	return newTestAdapterLogged(t, pool, defaultName, smallName, wait, randFn, nil)
}

// newTestAdapterLogged mirrors newTestAdapter with an injected audit
// logger so tests can observe the adapter's own records.
func newTestAdapterLogged(t *testing.T, pool poolSubmitter, defaultName, smallName string, wait llmWaitFunc, randFn func() float64, logger *logging.Logger) *LLMAdapter {
	t.Helper()
	adapter, err := NewLLMAdapter(LLMAdapterConfig{
		Registry: core.GetBackendRegistry(),
		Pool:     pool,
		Backends: map[llm.Tier]string{
			llm.TierDefault: defaultName,
			llm.TierSmall:   smallName,
		},
		Logger: logger,
		Wait:   wait,
		Rand:   randFn,
	})
	require.NoError(t, err)
	return adapter
}

// recordWaits returns a Wait seam recording every requested backoff.
func recordWaits(waits *[]time.Duration) llmWaitFunc {
	return func(_ context.Context, d time.Duration) error {
		*waits = append(*waits, d)
		return nil
	}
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
			// The backend is registered without a temperature, so the
			// request carries the zero value unchanged.
			assert.Equal(t, 0.0, req.Temperature)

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
				assert.NotContains(t, req.Messages[1].Content, schemaAntiEchoPreamble)
			} else {
				var fmtMap map[string]any
				require.NoError(t, json.Unmarshal(req.ResponseFormat, &fmtMap))
				assert.Len(t, fmtMap, 1)
				assert.Equal(t, "json_object", fmtMap["type"])
				assert.Equal(t,
					fmt.Sprintf("user input%s%s", fmt.Sprintf(schemaAppendFormat, serialized), schemaAntiEchoPreamble),
					req.Messages[1].Content)
			}

			// The shared agent receives the prepared request and appends
			// its answer only to this attempt's private history.
			tasks := pool.submitted()
			require.Len(t, tasks, 1)
			require.IsType(t, (*agent.Agent)(nil), tasks[0].Agent)
			require.NotNil(t, tasks[0].History)
			require.Len(t, *tasks[0].History, 3)
			for i, message := range req.Messages {
				assert.Equal(t, message.Content, messageText(t, (*tasks[0].History)[i]))
			}
			assert.Equal(t, llms.ChatMessageTypeAI, (*tasks[0].History)[2].Role)
		})
	}
}

// messageText extracts the single text part prepMessages produces.
func messageText(t *testing.T, m llms.MessageContent) string {
	t.Helper()
	require.Len(t, m.Parts, 1)
	text, ok := m.Parts[0].(llms.TextContent)
	require.True(t, ok, "the message part is not text")
	return text.Text
}

// attributeFieldSet is the minimal dynamic descriptor the attribute
// extraction call kinds serialize.
func attributeFieldSet(typeName string) gmodels.FieldSet {
	return gmodels.FieldSet{
		Type: typeName,
		Fields: []gmodels.FieldDescriptor{
			{Name: "role", Type: gmodels.FieldString, Description: "The role described in the source text"},
		},
	}
}

// TestLanguageInstructionPlacementPerCallKind pins the append order for
// every live call kind: the effective instruction lands at the end of the
// system message and the schema framing at the end of the user message, for
// both the built-in default and an operator override. Each row serializes
// its own schema, so a kind whose preparation path diverges fails here.
func TestLanguageInstructionPlacementPerCallKind(t *testing.T) {
	kinds := []struct {
		name   string
		schema *llm.Schema
	}{
		{"extract-nodes", prompts.ExtractedEntitiesSchema()},
		{"dedupe-nodes", prompts.NodeResolutionsSchema()},
		{"extract-edges", prompts.ExtractedEdgesSchema()},
		{"dedupe-edges", prompts.EdgeDuplicateSchema()},
		{"edge-attributes", prompts.FieldSetSchema(attributeFieldSet("Company"), "Company attributes")},
		{"edge-timestamps", prompts.EdgeTimestampsSchema()},
		{"node-attributes", prompts.FieldSetSchema(attributeFieldSet("Person"), "")},
		{"summarize-nodes", prompts.SummarizedEntitiesSchema()},
		{"community-summary", prompts.SummarySchema()},
		{"summary-description", prompts.SummaryDescriptionSchema()},
		{"bulk-combined-extraction", prompts.CombinedExtractionSchema()},
		{"bulk-edge-timestamps", prompts.BatchEdgeTimestampsSchema()},
		{"bulk-dedupe-edges", prompts.EdgeDuplicateSchema()},
	}
	variants := []struct {
		name        string
		instruction string
	}{
		{"default", config.DefaultLanguageInstruction},
		{"override", "\n\nRespond in the language of the source."},
	}
	for _, kind := range kinds {
		t.Run(kind.name, func(t *testing.T) {
			serialized, err := kind.schema.Serialize()
			require.NoError(t, err)
			require.NotEmpty(t, serialized)
			framing := fmt.Sprintf(schemaAppendFormat, serialized)
			for _, variant := range variants {
				t.Run(variant.name, func(t *testing.T) {
					require.NotEmpty(t, variant.instruction, "a placement pin needs a non-empty instruction")
					prepared := prepMessages(baseMessages(), framing, variant.instruction)
					require.Len(t, prepared, 2)
					assert.Equal(t, llms.ChatMessageTypeSystem, prepared[0].Role)
					assert.Equal(t, llms.ChatMessageTypeHuman, prepared[1].Role)
					system := messageText(t, prepared[0])
					user := messageText(t, prepared[1])
					assert.True(t, strings.HasSuffix(system, variant.instruction),
						"the system message must end with the effective instruction")
					assert.True(t, strings.HasSuffix(user, framing),
						"the user message must end with the schema framing")
					assert.NotContains(t, system, "Respond with a JSON object",
						"the schema framing must not interleave into the system message")
					// Non-vacuity: this row's own serialized schema bytes
					// drive the framing the user message carries.
					assert.Contains(t, framing, serialized)
					assert.Contains(t, user, serialized)
				})
			}
		})
	}
}

// TestLanguageInstructionWirePerVariant traces the effective instruction to
// the wire: for the built-in default and an override, the recorded system
// message ends with that instruction, and the override request carries none
// of the default text.
func TestLanguageInstructionWirePerVariant(t *testing.T) {
	variants := []struct {
		name        string
		instruction string
	}{
		{"default", config.DefaultLanguageInstruction},
		{"override", "\n\nRespond in the language of the source."},
	}
	for _, variant := range variants {
		t.Run(variant.name, func(t *testing.T) {
			srv, _, log := newCapturingServer(t, []scriptedResp{{status: http.StatusOK, content: `{"answer": "ok"}`}})
			backendName := "graphwire-language-" + variant.name
			registerBackend(t, backendName, false, srv.URL)

			adapter, err := NewLLMAdapter(LLMAdapterConfig{
				Registry:            core.GetBackendRegistry(),
				Pool:                &fakePool{},
				Backends:            map[llm.Tier]string{llm.TierDefault: backendName, llm.TierSmall: backendName},
				LanguageInstruction: variant.instruction,
				Wait:                func(context.Context, time.Duration) error { return nil },
				Rand:                func() float64 { return 0 },
			})
			require.NoError(t, err)
			_, err = adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
			require.NoError(t, err)

			messages := messagesAt(t, log, 0)
			require.Len(t, messages, 2)
			assert.Equal(t, "system", messages[0].Role)
			assert.True(t, strings.HasSuffix(messages[0].Content, variant.instruction),
				"the wire system message must end with the effective instruction")
			if variant.name == "override" {
				assert.NotContains(t, messages[0].Content, "Write ALL extracted information",
					"the override wire must not carry the default text")
				assert.NotContains(t, string(log.all()[0]), "Write ALL extracted information")
			} else {
				assert.Contains(t, messages[0].Content, config.DefaultLanguageInstruction)
			}
		})
	}
}

// TestLanguageInstructionKeepsEnglishRelationTypes pins the edge schema's
// relation-type rule: relation types stay English SCREAMING_SNAKE_CASE with
// the documented examples, independent of the language instruction.
func TestLanguageInstructionKeepsEnglishRelationTypes(t *testing.T) {
	serialized, err := prompts.ExtractedEdgesSchema().Serialize()
	require.NoError(t, err)
	var doc map[string]any
	require.NoError(t, json.Unmarshal([]byte(serialized), &doc))
	defs, ok := doc["$defs"].(map[string]any)
	require.True(t, ok, "the edge schema carries $defs")
	edge, ok := defs["Edge"].(map[string]any)
	require.True(t, ok, "the edge schema definition is Edge")
	properties, ok := edge["properties"].(map[string]any)
	require.True(t, ok)
	relationType, ok := properties["relation_type"].(map[string]any)
	require.True(t, ok)
	description, ok := relationType["description"].(string)
	require.True(t, ok)
	assert.Contains(t, description, "SCREAMING_SNAKE_CASE")
	assert.Contains(t, description, "WORKS_AT")
	assert.Contains(t, description, "LIVES_IN")
	assert.Contains(t, description, "IS_FRIENDS_WITH")
}

// echoAnswerSchema is the smallest schema whose description a response
// can copy at the top level.
func echoAnswerSchema() *llm.Schema {
	return &llm.Schema{
		Name: "echo-guard-answer",
		Properties: []llm.Property{
			{Name: "answer", Type: "string", Required: true, Description: "The answer text"},
		},
	}
}

// edgeFactDescription returns the pinned description of the edge fact
// field, which is the real text a schema-echo failure reproduces.
func edgeFactDescription(t *testing.T) string {
	t.Helper()
	for _, property := range prompts.ExtractedEdgesSchema().Defs[0].Properties {
		if property.Name == "fact" {
			require.NotEmpty(t, property.Description, "the edge fact description must exist")
			return property.Description
		}
	}
	t.Fatal("the edge schema has no fact property")
	return ""
}

// noDelayWait skips the retry backoff so retry-path tests finish at once.
func noDelayWait(context.Context, time.Duration) error { return nil }

func TestEchoGuardItemEchoRetriesThenRecovers(t *testing.T) {
	echoed := fmt.Sprintf(
		`{"edges":[{"source_entity_name":"Alice","target_entity_name":"Bob","relation_type":"CONGRATULATED","fact":%q,"episode_indices":[0]}]}`,
		edgeFactDescription(t))
	valid := `{"edges":[{"source_entity_name":"Alice","target_entity_name":"Bob","relation_type":"CONGRATULATED","fact":"Alice congratulated Bob","episode_indices":[0]}]}`
	srv, calls, log := newCapturingServer(t, []scriptedResp{
		{status: http.StatusOK, content: echoed},
		{status: http.StatusOK, content: valid},
	})
	const backend = "graphwire-echo-item"
	registerBackend(t, backend, false, srv.URL)
	adapter := newTestAdapter(t, &fakePool{}, backend, backend, noDelayWait, func() float64 { return 0 })

	raw, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), prompts.ExtractedEdgesSchema())
	require.NoError(t, err)
	assert.Equal(t, valid, raw)
	assert.EqualValues(t, 2, calls.Load(), "one echo attempt plus one recovery")

	messages := messagesAt(t, log, 1)
	require.Len(t, messages, 3, "the retry appends exactly one correction message")
	assert.Equal(t, "user", messages[2].Role)
	assert.Contains(t, messages[2].Content, rejectionPhrase)
	assert.Contains(t, messages[2].Content, "fact")
}

func TestEchoGuardTopLevelEchoRetries(t *testing.T) {
	srv, calls, log := newCapturingServer(t, []scriptedResp{
		{status: http.StatusOK, content: `{"answer":"The answer text"}`},
		{status: http.StatusOK, content: `{"answer":"ok"}`},
	})
	const backend = "graphwire-echo-top"
	registerBackend(t, backend, false, srv.URL)
	adapter := newTestAdapter(t, &fakePool{}, backend, backend, noDelayWait, func() float64 { return 0 })

	raw, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), echoAnswerSchema())
	require.NoError(t, err)
	assert.Equal(t, `{"answer":"ok"}`, raw)
	assert.EqualValues(t, 2, calls.Load())

	messages := messagesAt(t, log, 1)
	require.Len(t, messages, 3)
	assert.Contains(t, messages[2].Content, rejectionPhrase)
	assert.Contains(t, messages[2].Content, "answer")
}

// TestEchoGuardNoFalsePositive pins the highest-risk boundary: content
// that resembles schema vocabulary without reproducing description text
// must pass on the first attempt.
func TestEchoGuardNoFalsePositive(t *testing.T) {
	t.Run("sub-threshold description fragment", func(t *testing.T) {
		const body = `{"short":"a short value mentioning Name in passing","long":"Alice visited the museum","other":"works_at"}`
		srv, calls, log := newCapturingServer(t, []scriptedResp{{status: http.StatusOK, content: body}})
		const backend = "graphwire-echo-fp-short"
		registerBackend(t, backend, false, srv.URL)
		adapter := newTestAdapter(t, &fakePool{}, backend, backend, noDelayWait, func() float64 { return 0 })

		schema := &llm.Schema{
			Name: "echo-guard-fp",
			Properties: []llm.Property{
				{Name: "short", Type: "string", Required: true, Description: "Name"},
				{Name: "long", Type: "string", Required: true, Description: "A natural language description of the relationship between the entities, paraphrased from the source text"},
				{Name: "other", Type: "string", Required: true},
			},
		}
		raw, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), schema)
		require.NoError(t, err)
		assert.Equal(t, body, raw)
		assert.EqualValues(t, 1, calls.Load(), "valid content must pass on the first attempt")
		assert.Len(t, messagesAt(t, log, 0), 2, "no correction message is appended")
	})

	t.Run("schema-shaped edge values", func(t *testing.T) {
		const body = `{"edges":[{"source_entity_name":"Alice","target_entity_name":"Bob","relation_type":"VISITED","fact":"Alice visited Bob at the museum","episode_indices":[0]}]}`
		srv, calls, log := newCapturingServer(t, []scriptedResp{{status: http.StatusOK, content: body}})
		const backend = "graphwire-echo-fp-edge"
		registerBackend(t, backend, false, srv.URL)
		adapter := newTestAdapter(t, &fakePool{}, backend, backend, noDelayWait, func() float64 { return 0 })

		raw, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), prompts.ExtractedEdgesSchema())
		require.NoError(t, err)
		assert.Equal(t, body, raw)
		assert.EqualValues(t, 1, calls.Load())
		assert.Len(t, messagesAt(t, log, 0), 2)
	})
}

func TestEchoGuardExhaustion(t *testing.T) {
	srv, calls := newScriptedServer(t, []scriptedResp{
		{status: http.StatusOK, content: `{"answer":"The answer text"}`},
	})
	const backend = "graphwire-echo-exhaustion"
	registerBackend(t, backend, false, srv.URL)
	adapter := newTestAdapter(t, &fakePool{}, backend, backend, noDelayWait, func() float64 { return 0 })

	raw, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), echoAnswerSchema())
	require.Error(t, err)
	assert.Empty(t, raw)
	assert.ErrorIs(t, err, errShapeViolation)
	assert.Contains(t, err.Error(), "generation failed after 4 attempts")
	assert.EqualValues(t, 4, calls.Load(), "the existing four-attempt budget bounds the retries")
}

// TestEchoGuardVocabularyOnly pins that echo reasons carry schema
// vocabulary only: the offending field name and the word description,
// never another property's model-supplied value.
func TestEchoGuardVocabularyOnly(t *testing.T) {
	const sentinel = "SENTINEL-MODEL-VALUE-x7q"
	srv, calls, log := newCapturingServer(t, []scriptedResp{
		{status: http.StatusOK, content: `{"echoed":"The answer text","other":"SENTINEL-MODEL-VALUE-x7q"}`},
		{status: http.StatusOK, content: `{"echoed":"fine","other":"done"}`},
	})
	const backend = "graphwire-echo-vocab"
	registerBackend(t, backend, false, srv.URL)
	obsCore, obs := observer.New(zapcore.DebugLevel)
	logger := &logging.Logger{SugaredLogger: zap.New(obsCore).Sugar()}
	adapter := newTestAdapterLogged(t, &fakePool{}, backend, backend, noDelayWait, func() float64 { return 0 }, logger)

	schema := &llm.Schema{
		Name: "echo-guard-vocab",
		Properties: []llm.Property{
			{Name: "echoed", Type: "string", Required: true, Description: "The answer text"},
			{Name: "other", Type: "string", Required: true},
		},
	}
	_, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), schema)
	require.NoError(t, err)
	assert.EqualValues(t, 2, calls.Load())

	messages := messagesAt(t, log, 1)
	require.Len(t, messages, 3)
	correction := messages[2].Content
	assert.Contains(t, correction, "echoed")
	assert.Contains(t, correction, "description")
	assert.NotContains(t, correction, sentinel)

	entries := obs.FilterMessage(schemaViolationLogMsg).All()
	require.Len(t, entries, 1)
	record := fmt.Sprintf("%v", entries[0].ContextMap())
	assert.Contains(t, record, "echoed")
	assert.Contains(t, record, "description")
	assert.NotContains(t, record, sentinel)
}

func TestAntiEchoPreambleWording(t *testing.T) {
	const want = "\n\nThe field descriptions in the schema describe what a value looks like; they are never themselves valid values. If you cannot produce a valid value for a required item, omit the item or return an empty list. Never copy description text into a value. Never emit null for a field unless the schema explicitly allows null."
	assert.Equal(t, want, schemaAntiEchoPreamble)
}

// TestFramingPreferenceAndFallbackStability pins the framing decision on
// the wire: a model whose config enables native json_schema carries the
// schema in the response payload and appends nothing to the messages, while
// a model without the capability uses the fixed schema-as-prompt framing,
// which must be byte-identical across calls for the same schema.
func TestFramingPreferenceAndFallbackStability(t *testing.T) {
	t.Run("native embeds the schema verbatim without message framing", func(t *testing.T) {
		srv, calls, log := newCapturingServer(t, []scriptedResp{{status: http.StatusOK, content: `{"edges": []}`}})
		const backend = "graphwire-framing-native"
		registerBackend(t, backend, true, srv.URL)
		adapter := newTestAdapter(t, &fakePool{}, backend, backend, noDelayWait, func() float64 { return 0 })

		schema := prompts.ExtractedEdgesSchema()
		serialized, err := schema.Serialize()
		require.NoError(t, err)
		_, err = adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), schema)
		require.NoError(t, err)
		assert.EqualValues(t, 1, calls.Load())

		bodies := log.all()
		require.Len(t, bodies, 1)
		var req struct {
			Messages       []wireMessage   `json:"messages"`
			ResponseFormat json.RawMessage `json:"response_format"`
		}
		require.NoError(t, json.Unmarshal(bodies[0], &req))
		var format struct {
			Type       string `json:"type"`
			JSONSchema struct {
				Name   string          `json:"name"`
				Strict bool            `json:"strict"`
				Schema json.RawMessage `json:"schema"`
			} `json:"json_schema"`
		}
		require.NoError(t, json.Unmarshal(req.ResponseFormat, &format))
		assert.Equal(t, "json_schema", format.Type)
		assert.Equal(t, schema.Name, format.JSONSchema.Name)
		assert.False(t, format.JSONSchema.Strict)
		assert.JSONEq(t, serialized, string(format.JSONSchema.Schema), "the embedded schema must equal the direct serialization")
		require.Len(t, req.Messages, 2)
		assert.Equal(t, "user input", req.Messages[1].Content, "the native framing appends nothing to the messages")
		for _, message := range req.Messages {
			assert.NotContains(t, message.Content, "Respond with a JSON object")
			assert.NotContains(t, message.Content, schemaAntiEchoPreamble)
		}
	})

	fallbackCases := []struct {
		name   string
		schema *llm.Schema
		body   string
	}{
		{"entities", prompts.ExtractedEntitiesSchema(), `{"extracted_entities": []}`},
		{"edges", prompts.ExtractedEdgesSchema(), `{"edges": []}`},
	}
	for _, tc := range fallbackCases {
		t.Run("fallback framing is byte-stable/"+tc.name, func(t *testing.T) {
			srv, calls, log := newCapturingServer(t, []scriptedResp{{status: http.StatusOK, content: tc.body}})
			backend := "graphwire-framing-fallback-" + tc.name
			registerBackend(t, backend, false, srv.URL)
			adapter := newTestAdapter(t, &fakePool{}, backend, backend, noDelayWait, func() float64 { return 0 })

			serialized, err := tc.schema.Serialize()
			require.NoError(t, err)
			wantFraming := fmt.Sprintf(schemaAppendFormat, serialized) + schemaAntiEchoPreamble

			for range 2 {
				_, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), tc.schema)
				require.NoError(t, err)
			}
			assert.EqualValues(t, 2, calls.Load())

			first := messagesAt(t, log, 0)
			second := messagesAt(t, log, 1)
			require.Len(t, first, 2)
			require.Len(t, second, 2)
			assert.Equal(t, "user input"+wantFraming, first[1].Content)
			assert.Equal(t, first[1].Content, second[1].Content,
				"the fallback framing must not vary across calls for the same schema")
		})
	}

	t.Run("per-model flag selects the framing in both directions", func(t *testing.T) {
		srv, _, log := newCapturingServer(t, []scriptedResp{{status: http.StatusOK, content: `{"answer":"ok"}`}})
		const nativeBackend = "graphwire-framing-optout-native"
		const fallbackBackend = "graphwire-framing-optout-fallback"
		registerBackend(t, nativeBackend, true, srv.URL)
		registerBackend(t, fallbackBackend, false, srv.URL)
		nativeAdapter := newTestAdapter(t, &fakePool{}, nativeBackend, nativeBackend, noDelayWait, func() float64 { return 0 })
		fallbackAdapter := newTestAdapter(t, &fakePool{}, fallbackBackend, fallbackBackend, noDelayWait, func() float64 { return 0 })

		schema := testSchema()
		serialized, err := schema.Serialize()
		require.NoError(t, err)
		_, err = nativeAdapter.Generate(t.Context(), llm.TierDefault, baseMessages(), schema)
		require.NoError(t, err)
		_, err = fallbackAdapter.Generate(t.Context(), llm.TierDefault, baseMessages(), schema)
		require.NoError(t, err)

		nativeMessages := messagesAt(t, log, 0)
		fallbackMessages := messagesAt(t, log, 1)
		require.Len(t, nativeMessages, 2)
		require.Len(t, fallbackMessages, 2)
		assert.Equal(t, "user input", nativeMessages[1].Content)
		assert.Equal(t, "user input"+fmt.Sprintf(schemaAppendFormat, serialized)+schemaAntiEchoPreamble, fallbackMessages[1].Content)

		bodies := log.all()
		require.Len(t, bodies, 2)
		var nativePayload struct {
			ResponseFormat map[string]any `json:"response_format"`
		}
		require.NoError(t, json.Unmarshal(bodies[0], &nativePayload))
		assert.Equal(t, "json_schema", nativePayload.ResponseFormat["type"])
		var fallbackPayload struct {
			ResponseFormat map[string]any `json:"response_format"`
		}
		require.NoError(t, json.Unmarshal(bodies[1], &fallbackPayload))
		assert.Equal(t, "json_object", fallbackPayload.ResponseFormat["type"])
	})

	t.Run("zero-value model config leaves the capability off", func(t *testing.T) {
		var modelConfig config.ModelConfig
		assert.False(t, modelConfig.JSONSchemaResponseFormat, "the per-model capability defaults off")

		srv, _, _ := newCapturingServer(t, []scriptedResp{{status: http.StatusOK, content: `{"answer":"ok"}`}})
		const backend = "graphwire-framing-zero-value"
		registerBackend(t, backend, false, srv.URL)
		registered, err := core.GetBackendRegistry().GetBackend(backend)
		require.NoError(t, err)
		assert.False(t, registered.SupportsJSONSchemaResponseFormat())
	})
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

		// Failed attempts retain only their own prepared request.
		tasks := pool.submitted()
		require.Len(t, tasks, 4)
		for _, task := range tasks {
			require.IsType(t, (*agent.Agent)(nil), task.Agent)
			require.NotNil(t, task.History)
			require.Len(t, *task.History, 2)
			assert.Equal(t, "system instructions", messageText(t, (*task.History)[0]))
			assert.Contains(t, messageText(t, (*task.History)[1]), "user input")
		}
		assert.NotSame(t, tasks[0].History, tasks[1].History)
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

// rejectionPhrase is the fixed opening of the correction message; the
// quoted violation follows it.
const rejectionPhrase = "The previous response was rejected by schema validation"

// TestShapeViolationRetriesToExhaustion replaces the former validate-once
// contract test. The script ends on an invalid body on purpose: a valid
// final entry would make the retry succeed and hide the exhaustion path.
func TestShapeViolationRetriesToExhaustion(t *testing.T) {
	srv, calls := newScriptedServer(t, []scriptedResp{
		{status: http.StatusTooManyRequests},
		{status: http.StatusOK, content: `{"other": 1}`},     // missing required property
		{status: http.StatusOK, content: `{"answer": 42}`},   // wrong type
		{status: http.StatusOK, content: `{"answer": null}`}, // null for a non-nullable property
		// Never served while the budget holds; a fifth call would return a
		// valid body and expose an over-budget attempt as a nil error.
		{status: http.StatusOK, content: `{"answer": "never reached"}`},
	})
	registerBackend(t, "graphwire-f1-exhaustion", false, srv.URL)
	var waits []time.Duration
	adapter := newTestAdapter(t, &fakePool{}, "graphwire-f1-exhaustion", "graphwire-f1-exhaustion",
		recordWaits(&waits), func() float64 { return 0 })

	_, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
	require.Error(t, err)
	ge, ok := errors.AsType[*grapherr.Error](err)
	require.True(t, ok)
	assert.Equal(t, grapherr.KindValidation, ge.Kind)
	assert.ErrorIs(t, err, errShapeViolation)

	// Four attempts, three waits, and only the last violation survives.
	assert.EqualValues(t, 4, calls.Load())
	assert.Equal(t, []time.Duration{5 * time.Second, 10 * time.Second, 20 * time.Second}, waits)
	assert.Contains(t, err.Error(), "after 4 attempts")
	assert.Contains(t, err.Error(), `"answer" is null`)
	assert.NotContains(t, err.Error(), "is missing")
	assert.NotContains(t, err.Error(), "is a JSON number")
}

func TestShapeViolationThenValidReturnsBody(t *testing.T) {
	srv, calls := newScriptedServer(t, []scriptedResp{
		{status: http.StatusOK, content: `{"other": 1}`},
		{status: http.StatusOK, content: `{"answer":"ok"}`},
	})
	registerBackend(t, "graphwire-f1-then-valid", false, srv.URL)
	var waits []time.Duration
	adapter := newTestAdapter(t, &fakePool{}, "graphwire-f1-then-valid", "graphwire-f1-then-valid",
		recordWaits(&waits), func() float64 { return 0 })

	raw, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
	require.NoError(t, err)
	assert.Equal(t, `{"answer":"ok"}`, raw)
	assert.EqualValues(t, 2, calls.Load())
	assert.Equal(t, []time.Duration{5 * time.Second}, waits)
}

// schemaViolationLogMsg is the fixed audit message for one schema-invalid
// attempt.
const schemaViolationLogMsg = "graphmemory generation attempt produced a schema-invalid response"

func TestSchemaViolationRetryIsLogged(t *testing.T) {
	srv, calls := newScriptedServer(t, []scriptedResp{
		{status: http.StatusOK, content: `{"other": 1}`},   // missing required property
		{status: http.StatusOK, content: `{"answer": 42}`}, // wrong type
		{status: http.StatusOK, content: `{"answer": "ok"}`},
	})
	const backend = "graphwire-n2-logged"
	registerBackend(t, backend, true, srv.URL)
	obsCore, obs := observer.New(zapcore.DebugLevel)
	logger := &logging.Logger{SugaredLogger: zap.New(obsCore).Sugar()}
	var waits []time.Duration
	adapter := newTestAdapterLogged(t, &fakePool{}, backend, backend,
		recordWaits(&waits), func() float64 { return 0 }, logger)

	raw, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
	require.NoError(t, err)
	assert.Equal(t, `{"answer": "ok"}`, raw)
	assert.EqualValues(t, 3, calls.Load())
	assert.Equal(t, []time.Duration{5 * time.Second, 10 * time.Second}, waits)

	entries := obs.FilterMessage(schemaViolationLogMsg).All()
	require.Len(t, entries, 2, "one record per schema violation and none for the valid attempt")
	wantFragments := []string{`"answer" is missing`, "is a JSON number"}
	for i, entry := range entries {
		assert.Equal(t, zapcore.WarnLevel, entry.Level)
		fields := entry.ContextMap()
		assert.Equal(t, "graphwire", fields["component"])
		assert.Equal(t, backend, fields["backend"])
		assert.EqualValues(t, i+1, fields["attempt"])
		got, ok := fields["error"].(string)
		require.True(t, ok, "the record must carry the violation as text")
		assert.Contains(t, got, wantFragments[i])
		assert.True(t, utf8.ValidString(got), "the logged violation must stay valid UTF-8")
		assert.LessOrEqual(t, len(got), correctionMaxBytes, "the logged violation must stay inside the correction cap")
	}

	t.Run("transport retries are not schema violations", func(t *testing.T) {
		srv, calls := newScriptedServer(t, []scriptedResp{
			{status: http.StatusTooManyRequests},
			{status: http.StatusOK, content: `{"answer": "ok"}`},
		})
		const backend = "graphwire-n2-logged-transport"
		registerBackend(t, backend, true, srv.URL)
		obsCore, obs := observer.New(zapcore.DebugLevel)
		logger := &logging.Logger{SugaredLogger: zap.New(obsCore).Sugar()}
		var waits []time.Duration
		adapter := newTestAdapterLogged(t, &fakePool{}, backend, backend,
			recordWaits(&waits), func() float64 { return 0 }, logger)

		raw, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
		require.NoError(t, err)
		assert.Equal(t, `{"answer": "ok"}`, raw)
		assert.EqualValues(t, 2, calls.Load())
		assert.Zero(t, obs.FilterMessage(schemaViolationLogMsg).Len())
	})
}

func TestShapeViolationOnlyExhaustsBudget(t *testing.T) {
	srv, calls := newScriptedServer(t, []scriptedResp{
		{status: http.StatusOK, content: `{"other": 1}`},
		{status: http.StatusOK, content: `{"answer": 42}`},
		{status: http.StatusOK, content: `{"answer": null}`},
		{status: http.StatusOK, content: `{"different": true}`},
		{status: http.StatusOK, content: `{"answer": "never reached"}`},
	})
	registerBackend(t, "graphwire-f1-exhaust-only", false, srv.URL)
	var waits []time.Duration
	adapter := newTestAdapter(t, &fakePool{}, "graphwire-f1-exhaust-only", "graphwire-f1-exhaust-only",
		recordWaits(&waits), func() float64 { return 0 })

	_, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
	require.Error(t, err)
	ge, ok := errors.AsType[*grapherr.Error](err)
	require.True(t, ok)
	assert.Equal(t, grapherr.KindValidation, ge.Kind)
	assert.ErrorIs(t, err, errShapeViolation)
	assert.Contains(t, err.Error(), "after 4 attempts")
	assert.EqualValues(t, 4, calls.Load())
	assert.Equal(t, []time.Duration{5 * time.Second, 10 * time.Second, 20 * time.Second}, waits)
}

func TestAttemptRequestsCarryExactlyOneCorrection(t *testing.T) {
	srv, calls, log := newCapturingServer(t, []scriptedResp{
		{status: http.StatusOK, content: `{"other": 1}`},
		{status: http.StatusOK, content: `{"answer":"ok"}`},
	})
	registerBackend(t, "graphwire-f1-correction-shape", true, srv.URL)
	pool := &fakePool{}
	var waits []time.Duration
	adapter := newTestAdapter(t, pool, "graphwire-f1-correction-shape", "graphwire-f1-correction-shape",
		recordWaits(&waits), func() float64 { return 0 })

	raw, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
	require.NoError(t, err)
	assert.Equal(t, `{"answer":"ok"}`, raw)
	assert.EqualValues(t, 2, calls.Load())

	first := messagesAt(t, log, 0)
	require.Len(t, first, 2)
	assert.Equal(t, wireMessage{Role: "system", Content: "system instructions"}, first[0])
	assert.Equal(t, wireMessage{Role: "user", Content: "user input"}, first[1])

	retry := messagesAt(t, log, 1)
	require.Len(t, retry, 3)
	assert.Equal(t, first, retry[:2], "the original messages must survive a retry unchanged")
	assert.Equal(t, "user", retry[2].Role)
	assert.Contains(t, retry[2].Content, `"answer" is missing`)
	assert.Contains(t, retry[2].Content, "Return the complete JSON object")
	assert.Equal(t, 1, strings.Count(retry[2].Content, rejectionPhrase))
	for _, m := range retry[:2] {
		assert.NotContains(t, m.Content, rejectionPhrase)
	}

	// One pool task per model attempt, so the wire capture lines up.
	tasks := pool.submitted()
	require.Len(t, tasks, 2)
	assert.EqualValues(t, len(tasks), calls.Load())
}

func TestCorrectionReplacesPriorViolation(t *testing.T) {
	srv, calls, log := newCapturingServer(t, []scriptedResp{
		{status: http.StatusOK, content: `{"other": 1}`},
		{status: http.StatusOK, content: `{"answer": 42}`},
		{status: http.StatusOK, content: `{"answer":"ok"}`},
	})
	registerBackend(t, "graphwire-f1-replace", true, srv.URL)
	var waits []time.Duration
	adapter := newTestAdapter(t, &fakePool{}, "graphwire-f1-replace", "graphwire-f1-replace",
		recordWaits(&waits), func() float64 { return 0 })

	raw, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
	require.NoError(t, err)
	assert.Equal(t, `{"answer":"ok"}`, raw)
	assert.EqualValues(t, 3, calls.Load())
	assert.Equal(t, []time.Duration{5 * time.Second, 10 * time.Second}, waits)

	require.Len(t, messagesAt(t, log, 0), 2)

	second := messagesAt(t, log, 1)
	require.Len(t, second, 3)
	assert.Contains(t, second[2].Content, `"answer" is missing`)
	assert.NotContains(t, second[2].Content, `"answer" is a JSON number`)
	assert.Equal(t, 1, strings.Count(second[2].Content, rejectionPhrase))

	third := messagesAt(t, log, 2)
	require.Len(t, third, 3, "corrections must not accumulate across retries")
	assert.Contains(t, third[2].Content, `"answer" is a JSON number`)
	assert.NotContains(t, third[2].Content, `"answer" is missing`)
	assert.Equal(t, 1, strings.Count(third[2].Content, rejectionPhrase))
}

func TestPreflightFailuresMakeZeroCalls(t *testing.T) {
	srv, calls := newScriptedServer(t, []scriptedResp{
		{status: http.StatusOK, content: `{"answer":"ok"}`},
	})
	registerBackend(t, "graphwire-f1-preflight", false, srv.URL)

	emptyTypeSchema := &llm.Schema{
		Name: "extraction",
		Properties: []llm.Property{
			{Name: "answer", Type: "", Required: true},
		},
	}
	testCases := []struct {
		name     string
		messages []llm.Message
		schema   *llm.Schema
	}{
		{name: "nil schema", messages: baseMessages(), schema: nil},
		{name: "empty message list", messages: nil, schema: testSchema()},
		{name: "unserializable property type", messages: baseMessages(), schema: emptyTypeSchema},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			pool := &fakePool{}
			adapter := newTestAdapter(t, pool, "graphwire-f1-preflight", "graphwire-f1-preflight",
				func(context.Context, time.Duration) error { return nil }, func() float64 { return 0 })

			raw, err := adapter.Generate(t.Context(), llm.TierDefault, tc.messages, tc.schema)
			require.Error(t, err)
			assert.Empty(t, raw)
			ge, ok := errors.AsType[*grapherr.Error](err)
			require.True(t, ok)
			assert.Equal(t, grapherr.KindValidation, ge.Kind)
			assert.False(t, errors.Is(err, errShapeViolation), "a preflight failure is not a retryable shape violation")
			assert.EqualValues(t, 0, calls.Load())
			assert.Empty(t, pool.submitted())
		})
	}
}

func TestMixedTransportAndShapeViolationShareOneBudget(t *testing.T) {
	srv, calls, log := newCapturingServer(t, []scriptedResp{
		{status: http.StatusTooManyRequests},
		{status: http.StatusOK, content: `{"answer": 42}`},
		{status: http.StatusOK, content: `{"answer":"ok"}`},
	})
	registerBackend(t, "graphwire-f1-mixed-budget", true, srv.URL)
	var waits []time.Duration
	adapter := newTestAdapter(t, &fakePool{}, "graphwire-f1-mixed-budget", "graphwire-f1-mixed-budget",
		recordWaits(&waits), func() float64 { return 0 })

	raw, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
	require.NoError(t, err)
	assert.Equal(t, `{"answer":"ok"}`, raw)
	assert.EqualValues(t, 3, calls.Load())
	assert.Equal(t, []time.Duration{5 * time.Second, 10 * time.Second}, waits)

	assert.Len(t, messagesAt(t, log, 1), 2, "a transport retry carries no correction")
	retry := messagesAt(t, log, 2)
	require.Len(t, retry, 3)
	assert.Contains(t, retry[2].Content, `"answer" is a JSON number`)
	assert.Equal(t, 1, strings.Count(retry[2].Content, rejectionPhrase))
}

func TestCorrectionNotCarriedPastTransportRetry(t *testing.T) {
	srv, calls, log := newCapturingServer(t, []scriptedResp{
		{status: http.StatusOK, content: `{"other": 1}`},
		{status: http.StatusTooManyRequests},
		{status: http.StatusOK, content: `{"answer":"ok"}`},
	})
	registerBackend(t, "graphwire-f1-past-transport", true, srv.URL)
	var waits []time.Duration
	adapter := newTestAdapter(t, &fakePool{}, "graphwire-f1-past-transport", "graphwire-f1-past-transport",
		recordWaits(&waits), func() float64 { return 0 })

	raw, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
	require.NoError(t, err)
	assert.Equal(t, `{"answer":"ok"}`, raw)
	assert.EqualValues(t, 3, calls.Load())
	assert.Equal(t, []time.Duration{5 * time.Second, 10 * time.Second}, waits)

	first := messagesAt(t, log, 0)
	require.Len(t, first, 2)
	corrected := messagesAt(t, log, 1)
	require.Len(t, corrected, 3)
	assert.Equal(t, 1, strings.Count(corrected[2].Content, rejectionPhrase))

	afterTransport := messagesAt(t, log, 2)
	assert.Equal(t, first, afterTransport, "a retry after a transport failure derives a fresh request from the base")
	for _, m := range afterTransport {
		assert.NotContains(t, m.Content, rejectionPhrase)
	}
}

func TestCancellationDuringWaitAfterShapeViolation(t *testing.T) {
	srv, calls := newScriptedServer(t, []scriptedResp{
		{status: http.StatusOK, content: `{"other": 1}`},
		{status: http.StatusOK, content: `{"answer":"ok"}`},
	})
	registerBackend(t, "graphwire-f1-cancel-wait", false, srv.URL)
	var waits []time.Duration
	adapter := newTestAdapter(t, &fakePool{}, "graphwire-f1-cancel-wait", "graphwire-f1-cancel-wait",
		func(_ context.Context, d time.Duration) error {
			waits = append(waits, d)
			return context.Canceled
		}, func() float64 { return 0 })

	raw, err := adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
	require.Error(t, err)
	ge, ok := errors.AsType[*grapherr.Error](err)
	require.True(t, ok)
	assert.Equal(t, grapherr.KindCancelled, ge.Kind)
	assert.ErrorIs(t, err, context.Canceled)
	assert.Empty(t, raw)
	assert.EqualValues(t, 1, calls.Load())
	assert.Equal(t, []time.Duration{5 * time.Second}, waits)
}

func TestCorrectionIsBoundedAndRuneSafe(t *testing.T) {
	// The marker is budgeted inside the cap, never appended past it.
	quoteBudget := correctionMaxBytes - len(correctionMarker)

	testCases := []struct {
		name  string
		input string
		want  string
	}{
		{
			name:  "short valid violation passes through",
			input: rejectionPhrase,
			want:  rejectionPhrase,
		},
		{
			name:  "exactly the cap passes through",
			input: strings.Repeat("a", correctionMaxBytes),
			want:  strings.Repeat("a", correctionMaxBytes),
		},
		{
			name:  "long ASCII is clipped with the marker",
			input: strings.Repeat("a", correctionMaxBytes*4),
			want:  fmt.Sprintf("%s%s", strings.Repeat("a", quoteBudget), correctionMarker),
		},
		{
			name:  "a rune straddling the cap is dropped whole",
			input: fmt.Sprintf("%s€%s", strings.Repeat("a", quoteBudget-1), strings.Repeat("b", 64)),
			want:  fmt.Sprintf("%s%s", strings.Repeat("a", quoteBudget-1), correctionMarker),
		},
		{
			name:  "invalid bytes become the replacement character",
			input: "\xff",
			want:  fmt.Sprintf("%s%s", "�", correctionMarker),
		},
	}
	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			got := truncateViolation(tc.input)
			assert.Equal(t, tc.want, got)
			assert.LessOrEqual(t, len(got), correctionMaxBytes)
			assert.True(t, utf8.ValidString(got), "the quoted violation must stay valid UTF-8")
		})
	}

	t.Run("correction message quotes only the bounded violation", func(t *testing.T) {
		long := strings.Repeat("x", correctionMaxBytes*3)
		wantQuote := fmt.Sprintf("%s%s", strings.Repeat("x", quoteBudget), correctionMarker)
		msg := correctionMessage(errors.New(long))
		assert.Equal(t, fmt.Sprintf(correctionFormat, wantQuote), msg)
		assert.NotContains(t, msg, long, "the unbounded violation must never reach the request")
	})
}

type timeoutDoer struct{}

func (timeoutDoer) Do(*http.Request) (*http.Response, error) {
	return nil, context.DeadlineExceeded
}

func TestProviderTimeoutIsNotExecutionCancellation(t *testing.T) {
	gen, err := openai.New(openai.WithToken("test"), openai.WithModel("test"), openai.WithHTTPClient(timeoutDoer{}))
	require.NoError(t, err)
	const name = "graphwire-provider-timeout"
	require.NoError(t, core.GetBackendRegistry().RegisterBackend(name,
		config.ModelConfig{Name: name}, true, models.ModelPurposeChat, gen))
	pool := &fakePool{}
	adapter := newTestAdapter(t, pool, name, name, nil, nil)
	_, err = adapter.Generate(t.Context(), llm.TierDefault, baseMessages(), testSchema())
	require.ErrorIs(t, err, context.DeadlineExceeded)
	ge, ok := errors.AsType[*grapherr.Error](err)
	require.True(t, ok)
	assert.Equal(t, grapherr.KindTransport, ge.Kind)
	assert.NotErrorIs(t, err, agent.ErrContextCancelled)
	assert.Len(t, pool.submitted(), 1)
}

func TestContextErrorClassification(t *testing.T) {
	for _, cause := range []error{context.Canceled, context.DeadlineExceeded} {
		t.Run(cause.Error(), func(t *testing.T) {
			// A provider may return a context error while the actual
			// execution context is still live; that remains Query.
			providerErr := mapProviderError(cause)
			ge, ok := errors.AsType[*grapherr.Error](providerErr)
			require.True(t, ok)
			assert.Equal(t, grapherr.KindQuery, ge.Kind)
			assert.ErrorIs(t, providerErr, cause)

			executionErr := mapProviderError(fmt.Errorf("%w: %w", agent.ErrContextCancelled, cause))
			ge, ok = errors.AsType[*grapherr.Error](executionErr)
			require.True(t, ok)
			assert.Equal(t, grapherr.KindCancelled, ge.Kind)
			assert.ErrorIs(t, executionErr, cause)
		})
	}
}
