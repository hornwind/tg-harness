package agent_test

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	agent "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/require"
)

type singleGenerationModel struct {
	t        *testing.T
	tracker  *contextstatus.Tracker
	response *llms.ContentResponse
	calls    int
}

func (m *singleGenerationModel) GenerateContent(ctx context.Context, history []llms.MessageContent, options ...llms.CallOption) (*llms.ContentResponse, error) {
	m.calls++
	tracker, ok := contextstatus.FromContext(ctx)
	require.True(m.t, ok)
	require.Same(m.t, m.tracker, tracker)
	var configured llms.CallOptions
	for _, option := range options {
		option(&configured)
	}
	require.Equal(m.t, "selected-model", configured.Model)
	return m.response, nil
}

func (m *singleGenerationModel) Call(context.Context, string, ...llms.CallOption) (string, error) {
	m.t.Error("unexpected scalar model call")
	return "", nil
}

type singleGenerationExecutor struct{ calls int }

func (e *singleGenerationExecutor) ProcessToolCall(context.Context, llms.ToolCall) (interface{}, error) {
	e.calls++
	return "unexpected", nil
}

func TestSingleGenerationThroughPoolPreservesResponseAndCallerState(t *testing.T) {
	tracker := contextstatus.New(1000, contextstatus.InjectOn)
	response := &llms.ContentResponse{Choices: []*llms.ContentChoice{{
		NativeMessage: json.RawMessage(`{"role":"assistant","content":null,"unknown":9007199254740993}`),
		ToolCalls:     []llms.ToolCall{{ID: "call_a", Type: "function", FunctionCall: &llms.FunctionCall{Name: "probe", Arguments: "{}"}}},
	}}}
	model := &singleGenerationModel{t: t, tracker: tracker, response: response}
	executor := &singleGenerationExecutor{}
	history := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "original")}
	before, err := json.Marshal(history)
	require.NoError(t, err)
	pool := agentpool.New(agentpool.WithMaxWorkers(1))
	defer pool.StopAndWait()
	result, err := pool.SubmitSync(contextstatus.Bind(t.Context(), tracker), &agentpool.AgentTask{
		Agent: agent.New(model, executor, agent.WithSingleGeneration()), History: &history,
		LLMOptions: []llms.CallOption{llms.WithModel("selected-model")},
	})
	require.NoError(t, err)
	require.Same(t, response, result.Response)
	require.Equal(t, 1, model.calls)
	require.Zero(t, executor.calls)
	after, err := json.Marshal(history)
	require.NoError(t, err)
	require.Equal(t, string(before), string(after))
}
