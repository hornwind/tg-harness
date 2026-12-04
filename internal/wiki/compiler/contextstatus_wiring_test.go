package compiler

import (
	"context"
	"net/http"
	"net/http/httptest"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
)

// capLLM scripts one tool-calling response (with token usage) followed by a
// plain answer.
type capLLM struct {
	mu        sync.Mutex
	responses []*llms.ContentResponse
	calls     int
}

func (m *capLLM) GenerateContent(_ context.Context, _ []llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.calls >= len(m.responses) {
		return &llms.ContentResponse{}, nil
	}
	resp := m.responses[m.calls]
	m.calls++
	return resp, nil
}

func (m *capLLM) Call(ctx context.Context, prompt string, _ ...llms.CallOption) (string, error) {
	return "answer", nil
}

// capProvider records the execution-bound tracker's capacity at every tool
// execution and which tools ran.
type capProvider struct {
	mu         sync.Mutex
	capacities []int64
	names      []string
}

func (p *capProvider) GetFilteredToolSchemas(_ ...string) []llms.Tool { return nil }

func (p *capProvider) ProcessToolCall(ctx context.Context, tc llms.ToolCall) (any, error) {
	if tr, ok := contextstatus.FromContext(ctx); ok {
		p.mu.Lock()
		p.capacities = append(p.capacities, tr.Snapshot().Capacity)
		p.names = append(p.names, tc.FunctionCall.Name)
		p.mu.Unlock()
	}
	return "ok", nil
}

func (p *capProvider) observed() ([]int64, []string) {
	p.mu.Lock()
	defer p.mu.Unlock()
	return append([]int64(nil), p.capacities...), append([]string(nil), p.names...)
}

// TestWikiCompilerCarriesCapacity pins the resolver-to-construction wiring:
// the capacity delivered by resolveLLM reaches the spawned agent, whose
// Execute binding the executor observes. An 80% response also injects one
// synthetic status call, proving eligibility is live on this path.
func TestWikiCompilerCarriesCapacity(t *testing.T) {
	llm := &capLLM{responses: []*llms.ContentResponse{
		{
			Choices: []*llms.ContentChoice{{
				GenerationInfo: map[string]any{"TotalTokens": int64(160000)},
				ToolCalls: []llms.ToolCall{{
					ID:           "w1",
					Type:         "function",
					FunctionCall: &llms.FunctionCall{Name: "probe", Arguments: "{}"},
				}},
			}},
		},
		{Choices: []*llms.ContentChoice{{Content: "answer"}}},
	}}
	prov := &capProvider{}

	_, err := spawnCompilerAgent(t.Context(), llm, llms.ThinkingModeLow, 200000, prov, int64(7711), "system", "user")
	require.NoError(t, err)

	capacities, names := prov.observed()
	require.NotEmpty(t, capacities, "the tool round must have executed")
	for _, c := range capacities {
		assert.Equal(t, int64(200000), c, "every execution saw the resolver-delivered capacity")
	}
	assert.Contains(t, names, contextstatus.ToolName,
		"80% of the delivered capacity injects one synthetic status call on the compiler path")
}

// registerResolverBackend registers the agent-purpose backend that resolveLLM
// resolves, carrying the given context length, and removes it when the test
// ends. The LLM points at a local server no request should ever reach: the
// resolver only reads registry fields, so any HTTP call would be a defect
// worth failing loudly.
func registerResolverBackend(t *testing.T, contextLength int) *openai.LLM {
	t.Helper()
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(http.StatusInternalServerError)
	}))
	t.Cleanup(server.Close)

	fakeLLM, err := openai.New(
		openai.WithModel("test-model"),
		openai.WithBaseURL(server.URL),
		openai.WithToken("test-key"),
	)
	require.NoError(t, err)

	name := "wiki-compiler-resolver-capacity"
	modelCfg := config.ModelConfig{
		Name:          name,
		Model:         "test-model",
		URL:           server.URL,
		APIKey:        "test-key",
		ThinkingMode:  string(llms.ThinkingModeMedium),
		ContextLength: contextLength,
	}
	require.NoError(t, core.GetBackendRegistry().RegisterBackend(name, modelCfg, true, models.ModelPurposeAgent, fakeLLM))
	t.Cleanup(func() { _ = core.GetBackendRegistry().RemoveBackend(name) })
	return fakeLLM
}

// TestWikiCompilerResolverCarriesCapacity pins the resolver's registry lookup:
// the capacity resolveLLM reports must come from the backend registered for
// the agent purpose. The registered length is a distinctive number unused
// elsewhere in this file, so a hardcoded capacity or one read from the wrong
// source fails the equality check.
func TestWikiCompilerResolverCarriesCapacity(t *testing.T) {
	const distinctiveCapacity = 123456

	fakeLLM := registerResolverBackend(t, distinctiveCapacity)

	resolvedLLM, resolvedMode, resolvedCapacity, err := resolveLLM()
	require.NoError(t, err)
	assert.Equal(t, fakeLLM, resolvedLLM, "the resolver must return the registered backend's own LLM")
	assert.Equal(t, llms.ThinkingModeMedium, resolvedMode, "the resolver must return the registered backend's thinking mode")
	assert.Equal(t, int64(distinctiveCapacity), resolvedCapacity, "the resolver must report the registered backend's context length, not a constant or a value from another source")
}
