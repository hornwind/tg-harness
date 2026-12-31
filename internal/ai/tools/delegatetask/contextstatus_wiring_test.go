package delegatetask_test

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"os"
	"path/filepath"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/delegatetask"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
)

// wiringRepository is the minimal repository the real tool executor needs.
type wiringRepository struct{}

func (wiringRepository) CreateBucket(string) error      { return nil }
func (wiringRepository) DeleteBucket(string) error      { return nil }
func (wiringRepository) InitContextBucket(string) error { return nil }
func (wiringRepository) GetCtxBucket(string) (models.ContextBucket, error) {
	return nil, fmt.Errorf("context buckets are unsupported by the wiring repository")
}
func (wiringRepository) GetRunBucket(string) (models.RunBucket, error) {
	return nil, fmt.Errorf("run buckets are unsupported by the wiring repository")
}
func (wiringRepository) GetBuckets() ([]string, error)   { return nil, nil }
func (wiringRepository) GetTgBuckets() ([]string, error) { return nil, nil }
func (wiringRepository) Close()                          {}

// wiringSetupConfig points the global config at a prompt file the leaf
// context build can read.
func wiringSetupConfig(t *testing.T) {
	t.Helper()
	promptFile := filepath.Join(t.TempDir(), "prompt.txt")
	if err := os.WriteFile(promptFile, []byte("WIRING-SYSTEM-PROMPT"), 0o644); err != nil {
		t.Fatalf("write prompt file: %v", err)
	}
	prev := config.GetConfig()
	config.SetConfig(&config.Config{
		MainSystemPromptFilePath: promptFile,
		CharacterName:            "test-bot",
		DelegateTask:             config.DefaultDelegateTaskConfig(),
	})
	t.Cleanup(func() { config.SetConfig(prev) })
}

const wiringToolCallBody = `{"id":"chatcmpl-w","object":"chat.completion","created":1700000000,"model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"%s","type":"function","function":{"name":"%s","arguments":"{}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":%d}}`

const wiringPlainBody = `{"id":"chatcmpl-w","object":"chat.completion","created":1700000000,"model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":"leaf done"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":%d}}`

// wiringNoopTool is a registered no-op tool the scripted leaf model calls.
type wiringNoopTool struct{}

func (n *wiringNoopTool) Name() string        { return "wiring_probe" }
func (n *wiringNoopTool) Description() string { return "Test helper tool that returns a fixed answer." }

func (n *wiringNoopTool) Call(ctx context.Context, input string) (string, error) {
	return "noop", nil
}

func (n *wiringNoopTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        n.Name(),
			Description: n.Description(),
			Parameters: map[string]any{
				"type":       "object",
				"properties": map[string]any{},
			},
		},
	}
}

func (n *wiringNoopTool) ValidateParameters(params map[string]any) error { return nil }
func (n *wiringNoopTool) HasRequestScopedState() bool                    { return false }

// wiringProvider delegates tool execution to the real executor (so the
// registered status adapter resolves) while recording the leaf's
// execution-bound tracker capacity.
type wiringProvider struct {
	*tools.ToolExecutor
	mu         sync.Mutex
	capacities []int64
}

func (p *wiringProvider) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	if tr, ok := contextstatus.FromContext(ctx); ok {
		p.mu.Lock()
		p.capacities = append(p.capacities, tr.Snapshot().Capacity)
		p.mu.Unlock()
	}
	return p.ToolExecutor.ProcessToolCall(ctx, tc)
}

func (p *wiringProvider) observed() []int64 {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]int64(nil), p.capacities...)
}

// newWiringLeafServer starts a scripted capture server and registers an
// agent-purpose backend with the given capacity pointing at it.
func newWiringLeafServer(t *testing.T, backendName string, contextLength int, scripted ...string) func() []string {
	t.Helper()
	var mu sync.Mutex
	var bodies []string
	served := 0
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		body, err := io.ReadAll(r.Body)
		if err != nil {
			w.WriteHeader(http.StatusInternalServerError)
			return
		}
		mu.Lock()
		bodies = append(bodies, string(body))
		idx := served
		if idx >= len(scripted) {
			idx = len(scripted) - 1
		}
		served++
		mu.Unlock()

		w.Header().Set("Content-Type", "application/json")
		_, err = fmt.Fprint(w, scripted[idx])
		assert.NoError(t, err)
	}))
	t.Cleanup(server.Close)

	fakeLLM, err := openai.New(
		openai.WithModel("test-model"),
		openai.WithBaseURL(server.URL),
		openai.WithToken("test-key"),
	)
	require.NoError(t, err)
	modelCfg := config.ModelConfig{
		Name:          backendName,
		Model:         "test-model",
		URL:           server.URL,
		APIKey:        "test-key",
		ContextLength: contextLength,
	}
	require.NoError(t, core.GetBackendRegistry().RegisterBackend(backendName, modelCfg, true, models.ModelPurposeAgent, fakeLLM))
	t.Cleanup(func() { _ = core.GetBackendRegistry().RemoveBackend(backendName) })

	return func() []string {
		mu.Lock()
		defer mu.Unlock()
		return append([]string(nil), bodies...)
	}
}

// newWiringProvider builds the recording provider over the real tool
// executor, so the registered status adapter resolves inside leaves.
func newWiringProvider(t *testing.T) *wiringProvider {
	t.Helper()
	executor, err := tools.NewToolExecutor(wiringRepository{})
	require.NoError(t, err)
	require.NoError(t, executor.RegisterTool(&wiringNoopTool{}))
	return &wiringProvider{ToolExecutor: executor}
}

type wiringExecutionProvider interface {
	lightweight.ToolExecutor
	GetFilteredToolSchemas(...string) []llms.Tool
}

func wiringDelegateToolCall(id, input string) llms.ToolCall {
	return llms.ToolCall{
		ID: id, Type: "function",
		FunctionCall: &llms.FunctionCall{Name: "delegate_task", Arguments: input},
	}
}

func wiringDelegateCall(provider wiringExecutionProvider) func(context.Context, string) (any, error) {
	parent := delegatetask.Parent{Tools: provider.GetFilteredToolSchemas(), ReplayReasoning: true}
	executor := delegatetask.NewExecutionExecutor(parent, provider)
	return func(ctx context.Context, input string) (any, error) {
		return executor.ProcessToolCall(ctx, wiringDelegateToolCall("test-delegation", input))
	}
}

func wiringLeafCtx() context.Context {
	ctx := requeststate.SetRequestIDInContext(context.Background(), requeststate.GenerateRequestID(123456))
	return requeststate.WithToolScope(ctx, requeststate.ScopeMain)
}

type wiringMessages struct {
	Messages []struct {
		Role      string `json:"role"`
		ToolCalls []struct {
			ID       string `json:"id"`
			Function struct {
				Name string `json:"name"`
			} `json:"function"`
		} `json:"tool_calls"`
		Content    string `json:"content"`
		ToolCallID string `json:"tool_call_id"`
	} `json:"messages"`
}

// wiringStatusTexts returns the status tool results carried by one request
// body, matched by the context_status call IDs the assistant declared.
func wiringStatusTexts(t *testing.T, body string) []string {
	t.Helper()
	var req wiringMessages
	require.NoError(t, json.Unmarshal([]byte(body), &req))
	ids := map[string]bool{}
	for _, m := range req.Messages {
		if m.Role != "assistant" {
			continue
		}
		for _, tc := range m.ToolCalls {
			if tc.Function.Name == contextstatus.ToolName {
				ids[tc.ID] = true
			}
		}
	}
	var out []string
	for _, m := range req.Messages {
		if m.Content != "" && ids[m.ToolCallID] {
			out = append(out, m.Content)
		}
	}
	return out
}

// wiringHasSynthetic reports whether the body's assistant messages carry a
// synthetic status call (distinct provider prefix).
func wiringHasSynthetic(t *testing.T, body string) bool {
	t.Helper()
	var req wiringMessages
	require.NoError(t, json.Unmarshal([]byte(body), &req))
	for _, m := range req.Messages {
		for _, tc := range m.ToolCalls {
			if tc.Function.Name == contextstatus.ToolName && strings.HasPrefix(tc.ID, "call_ctxstatus_") {
				return true
			}
		}
	}
	return false
}

// TestDelegatetaskLeafCapacityPassed pins the leaf wiring: the leaf agent
// carries its own resolved agent-purpose backend capacity into its
// executions, and a manual status report uses that capacity, never another
// backend's.
func TestDelegatetaskLeafCapacityPassed(t *testing.T) {
	wiringSetupConfig(t)

	t.Run("manual status reports the leaf backend capacity", func(t *testing.T) {
		requests := newWiringLeafServer(t, "wiring-leaf-wide", 200000,
			fmt.Sprintf(wiringToolCallBody, "m1", contextstatus.ToolName, 80000),
			fmt.Sprintf(wiringPlainBody, 40000),
		)
		provider := newWiringProvider(t)
		call := wiringDelegateCall(provider)

		out, err := call(wiringLeafCtx(), `{"prompt": "report your usage"}`)
		require.NoError(t, err)
		assert.Equal(t, "leaf done", out)

		bodies := requests()
		require.GreaterOrEqual(t, len(bodies), 2)
		texts := wiringStatusTexts(t, bodies[1])
		require.Len(t, texts, 1)
		assert.Contains(t, texts[0], "Context usage: 40.0% (80,000 / 200,000 tokens)")

		capacities := provider.observed()
		require.NotEmpty(t, capacities)
		for _, c := range capacities {
			assert.Equal(t, int64(200000), c)
		}
	})

	t.Run("automatic injection fires above the leaf backend threshold", func(t *testing.T) {
		requests := newWiringLeafServer(t, "wiring-leaf-narrow", 100000,
			fmt.Sprintf(wiringToolCallBody, "p1", "wiring_probe", 80000),
			fmt.Sprintf(wiringPlainBody, 40000),
		)
		provider := newWiringProvider(t)
		call := wiringDelegateCall(provider)

		out, err := call(wiringLeafCtx(), `{"prompt": "run the probe"}`)
		require.NoError(t, err)
		assert.Equal(t, "leaf done", out)

		bodies := requests()
		require.GreaterOrEqual(t, len(bodies), 2)
		assert.True(t, wiringHasSynthetic(t, bodies[1]),
			"80% of the leaf's own 100000 capacity injects one synthetic status call")
		texts := wiringStatusTexts(t, bodies[1])
		require.Len(t, texts, 1)
		assert.Contains(t, texts[0], "Context usage: 80.0% (80,000 / 100,000 tokens)")

		for _, c := range provider.observed() {
			assert.Equal(t, int64(100000), c)
		}
	})
}

// TestNoParentStateInheritance pins the leaf isolation rule: a leaf whose
// calling context carries a parent tracker (same request lineage) cannot
// read or mutate it. The leaf's own fresh Execute binding decides; the
// parent's watermark stays untouched.
func TestNoParentStateInheritance(t *testing.T) {
	wiringSetupConfig(t)

	requests := newWiringLeafServer(t, "wiring-leaf-isolated", 100000,
		fmt.Sprintf(wiringToolCallBody, "p1", "wiring_probe", 72000),
		fmt.Sprintf(wiringPlainBody, 40000),
	)
	call := wiringDelegateCall(newWiringProvider(t))

	parent := contextstatus.New(999999, contextstatus.InjectOff)
	parent.Acknowledge(contextstatus.Snapshot{Utilization: 0.99, UtilizationValid: true})
	ctx := contextstatus.Bind(wiringLeafCtx(), parent)

	out, err := call(ctx, `{"prompt": "run the probe"}`)
	require.NoError(t, err)
	assert.Equal(t, "leaf done", out)

	// The leaf injected at 72% of its own capacity: an inherited 0.99
	// watermark would have suppressed it.
	bodies := requests()
	require.GreaterOrEqual(t, len(bodies), 2)
	assert.True(t, wiringHasSynthetic(t, bodies[1]))

	// The parent tracker was neither observed through nor advanced by the
	// leaf run.
	snap := parent.Snapshot()
	assert.Equal(t, uint64(0), snap.Seq)
	assert.True(t, snap.WatermarkSet)
	assert.Equal(t, 0.99, snap.Watermark)
}
