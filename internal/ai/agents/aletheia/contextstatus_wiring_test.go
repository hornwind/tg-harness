package aletheia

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

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms/openai"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
)

const aletheiaToolCallBody = `{"id":"chatcmpl-a","object":"chat.completion","created":1700000000,"model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":null,"tool_calls":[{"id":"%s","type":"function","function":{"name":"probe","arguments":"{}"}}]},"finish_reason":"tool_calls"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":%d}}`

const aletheiaPlainBody = `{"id":"chatcmpl-a","object":"chat.completion","created":1700000000,"model":"test-model","choices":[{"index":0,"message":{"role":"assistant","content":"%s"},"finish_reason":"stop"}],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":%d}}`

// newAletheiaBackend registers a named backend with the given capacity
// against a scripted capture server.
func newAletheiaBackend(t *testing.T, backendName string, contextLength int, scripted ...string) func() []string {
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
		_, _ = fmt.Fprint(w, scripted[idx])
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
	require.NoError(t, core.GetBackendRegistry().RegisterBackend(backendName, modelCfg, true, models.ModelPurposeDefault, fakeLLM))
	t.Cleanup(func() { _ = core.GetBackendRegistry().RemoveBackend(backendName) })

	return func() []string {
		mu.Lock()
		defer mu.Unlock()
		return append([]string(nil), bodies...)
	}
}

// aletheiaInjected reports whether any assistant message in the body carries
// a synthetic context_status call.
func aletheiaInjected(t *testing.T, body string) bool {
	t.Helper()
	var req struct {
		Messages []struct {
			Role      string `json:"role"`
			ToolCalls []struct {
				ID       string `json:"id"`
				Function struct {
					Name string `json:"name"`
				} `json:"function"`
			} `json:"tool_calls"`
		} `json:"messages"`
	}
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

// TestAletheiaAgentsOwnCapacity pins the per-role wiring. Every role runs
// the same scripted usage; the roles differ only in their named backend's
// capacity, and the injection decision reflects each role's own capacity:
// 130000 tokens is 65% of the generator's 200000 (silent) but 130% of the
// reviser's and verifier's 100000 (injected).
func TestAletheiaAgentsOwnCapacity(t *testing.T) {
	sharedScript := []string{
		fmt.Sprintf(aletheiaToolCallBody, "p1", 130000),
		fmt.Sprintf(aletheiaPlainBody, "final text", 40000),
	}

	t.Run("generator at 65 percent of its 200000 stays silent", func(t *testing.T) {
		requests := newAletheiaBackend(t, "aletheia-wiring-gen", 200000, sharedScript...)
		agent := NewGeneratorAgent("aletheia-wiring-gen")

		solution, err := agent.Generate(context.Background(), "problem", "context", 0, "req-gen", 456)
		require.NoError(t, err)
		require.NotNil(t, solution)

		bodies := requests()
		require.GreaterOrEqual(t, len(bodies), 2)
		assert.False(t, aletheiaInjected(t, bodies[1]),
			"65% of the generator's own capacity must not inject")
	})

	t.Run("reviser at 130 percent of its 100000 injects", func(t *testing.T) {
		requests := newAletheiaBackend(t, "aletheia-wiring-rev", 100000, sharedScript...)
		agent := NewReviserAgent("aletheia-wiring-rev")

		solution, err := agent.Revise(context.Background(), "problem", &Solution{Content: "draft"}, &VerifierOutput{Route: RouteRevise, Feedback: "improve"}, 0, "req-rev", 456)
		require.NoError(t, err)
		require.NotNil(t, solution)

		bodies := requests()
		require.GreaterOrEqual(t, len(bodies), 2)
		assert.True(t, aletheiaInjected(t, bodies[1]),
			"130% of the reviser's own capacity injects")
	})

	t.Run("verifier at 130 percent of its 100000 injects", func(t *testing.T) {
		requests := newAletheiaBackend(t, "aletheia-wiring-ver", 100000,
			fmt.Sprintf(aletheiaToolCallBody, "p1", 130000),
			fmt.Sprintf(aletheiaPlainBody, `{"route":"approve","score":0.9}`, 40000),
		)
		agent := NewVerifierAgent("aletheia-wiring-ver", 0.8)

		output, err := agent.Verify(context.Background(), "problem", &Solution{Content: "draft"}, 0, "req-ver", 456)
		require.NoError(t, err)
		require.NotNil(t, output)

		bodies := requests()
		require.GreaterOrEqual(t, len(bodies), 2)
		assert.True(t, aletheiaInjected(t, bodies[1]),
			"130% of the verifier's own capacity injects")
	})
}
