package vision

import (
	"context"
	"encoding/json"
	"fmt"
	"sync"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"

	cstool "github.com/hornwind/tg-harness/internal/ai/tools/contextstatus"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/agentpool"
	"github.com/hornwind/tg-harness/pkg/contextstatus"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
)

// scriptedVisionLLM serves scripted responses in order and counts calls.
type scriptedVisionLLM struct {
	mu        sync.Mutex
	responses []*llms.ContentResponse
	calls     int
}

func (m *scriptedVisionLLM) GenerateContent(_ context.Context, _ []llms.MessageContent, _ ...llms.CallOption) (*llms.ContentResponse, error) {
	m.mu.Lock()
	defer m.mu.Unlock()
	if m.calls >= len(m.responses) {
		return &llms.ContentResponse{}, nil
	}
	resp := m.responses[m.calls]
	m.calls++
	return resp, nil
}

func (m *scriptedVisionLLM) Call(ctx context.Context, prompt string, opts ...llms.CallOption) (string, error) {
	return "vision answer", nil
}

func (m *scriptedVisionLLM) callCount() int {
	m.mu.Lock()
	defer m.mu.Unlock()
	return m.calls
}

// scriptedVisionBackend is a vision-purpose backend over a scripted LLM with
// a configurable context capacity.
type scriptedVisionBackend struct {
	llm           *scriptedVisionLLM
	contextLength int
}

func (b scriptedVisionBackend) GetLLM() llms.Model                 { return b.llm }
func (b scriptedVisionBackend) GetPurpose() models.ModelPurpose    { return models.ModelPurposeVision }
func (b scriptedVisionBackend) GetThinkingMode() llms.ThinkingMode { return llms.ThinkingModeLow }
func (b scriptedVisionBackend) GetContextLength() int              { return b.contextLength }

// visionStatusCall is a model-requested status call.
func visionStatusCall(id string) llms.ToolCall {
	return llms.ToolCall{ID: id, Type: "function", FunctionCall: &llms.FunctionCall{Name: contextstatus.ToolName, Arguments: "{}"}}
}

// visionToolResp scripts a tool-calling response with the given total tokens.
func visionToolResp(total int64, calls ...llms.ToolCall) *llms.ContentResponse {
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{
			GenerationInfo: map[string]any{"TotalTokens": total},
			ToolCalls:      calls,
		}},
	}
}

// visionPlainResp scripts a terminal text response.
func visionPlainResp(content string, total int64) *llms.ContentResponse {
	return &llms.ContentResponse{
		Choices: []*llms.ContentChoice{{
			GenerationInfo: map[string]any{"TotalTokens": total},
			Content:        content,
		}},
	}
}

// runVisionExecution drives the real vision Call with the given backend and
// returns the captured llmOpts and the final history.
func runVisionExecution(t *testing.T, ctx context.Context, backend visionBackend, llm *scriptedVisionLLM) ([]llms.CallOption, []llms.MessageContent) {
	t.Helper()
	inside := writeTestImage(t)

	var capturedOpts []llms.CallOption
	var finalHistory []llms.MessageContent
	withVisionSeeds(t, backend, nil,
		func(ctx context.Context, agent *lightweight.Agent, history *[]llms.MessageContent, llmOpts []llms.CallOption) (*agentpool.AgentResult, error) {
			capturedOpts = llmOpts
			resp, err := agent.Execute(ctx, history, llmOpts...)
			finalHistory = *history
			return &agentpool.AgentResult{Response: resp}, err
		})

	input := fmt.Sprintf(`{"image_path":%q,"question":"describe this image"}`, inside)
	_, err := NewVisionTool(defaultTestUA, defaultTestTimeout).Call(ctx, input)
	require.NoError(t, err)
	return capturedOpts, finalHistory
}

func TestVisionStatusOnlySchema(t *testing.T) {
	llm := &scriptedVisionLLM{responses: []*llms.ContentResponse{visionPlainResp("done", 40000)}}
	backend := scriptedVisionBackend{llm: llm, contextLength: 100000}

	capturedOpts, _ := runVisionExecution(t, context.Background(), backend, llm)

	applied := &llms.CallOptions{}
	for _, opt := range capturedOpts {
		opt(applied)
	}
	require.Len(t, applied.Tools, 1, "vision exposes exactly one tool; no general registry capability leaks in")
	tool := applied.Tools[0]
	assert.Equal(t, contextstatus.ToolName, tool.Function.Name)
	assert.Equal(t, "function", tool.Type)
	params, ok := tool.Function.Parameters.(map[string]any)
	require.True(t, ok)
	assert.Equal(t, "object", params["type"])
	props, ok := params["properties"].(map[string]any)
	require.True(t, ok)
	assert.Empty(t, props, "the status tool takes no arguments")
}

func TestVisionMinimalExecutor(t *testing.T) {
	exec := &statusOnlyExecutor{adapter: cstool.New()}
	tracker := contextstatus.New(100000, contextstatus.InjectOn)
	tracker.Observe(int64(72400))
	ctx := contextstatus.Bind(context.Background(), tracker)

	t.Run("executes the status tool", func(t *testing.T) {
		out, err := exec.ProcessToolCall(ctx, visionStatusCall("m1"))
		require.NoError(t, err)
		text, ok := out.(string)
		require.True(t, ok)
		assert.Contains(t, text, "Context usage: 72.4% (72,400 / 100,000 tokens)")
		assert.True(t, tracker.Snapshot().WatermarkSet, "a usable report advances the watermark")
	})

	t.Run("rejects other tool names actionably", func(t *testing.T) {
		_, err := exec.ProcessToolCall(ctx, llms.ToolCall{
			ID:           "x1",
			Type:         "function",
			FunctionCall: &llms.FunctionCall{Name: "websearch", Arguments: "{}"},
		})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "vision executor supports only the context_status tool")
		assert.Contains(t, err.Error(), "websearch")
		assert.Contains(t, err.Error(), "Ask the user instead", "the error says what to do next")
	})

	t.Run("rejects a call without a function", func(t *testing.T) {
		_, err := exec.ProcessToolCall(ctx, llms.ToolCall{ID: "x2"})
		require.Error(t, err)
		assert.Contains(t, err.Error(), "carries no function")
	})
}

func TestVisionOwnCapacity(t *testing.T) {
	llm := &scriptedVisionLLM{responses: []*llms.ContentResponse{
		visionToolResp(80000, visionStatusCall("m1")),
		visionPlainResp("vision answer", 40000),
	}}
	backend := scriptedVisionBackend{llm: llm, contextLength: 100000}

	// A parent tracker with a 0.99 watermark is bound in the calling
	// context: the vision execution's fresh binding must shadow it, and its
	// manual report must use vision's own 100000 capacity.
	parent := contextstatus.New(999999, contextstatus.InjectOff)
	parent.Acknowledge(contextstatus.Snapshot{Utilization: 0.99, UtilizationValid: true})
	ctx := contextstatus.Bind(context.Background(), parent)

	_, history := runVisionExecution(t, ctx, backend, llm)

	var statusResults []string
	for _, msg := range history {
		if msg.Role != llms.ChatMessageTypeTool {
			continue
		}
		for _, part := range msg.Parts {
			if resp, ok := part.(llms.ToolCallResponse); ok && resp.Name == contextstatus.ToolName {
				statusResults = append(statusResults, resp.Content)
			}
		}
	}
	require.Len(t, statusResults, 1)
	assert.Contains(t, statusResults[0], "Context usage: 80.0% (80,000 / 100,000 tokens)",
		"the report uses the vision backend's own capacity")

	parentSnap := parent.Snapshot()
	assert.Equal(t, uint64(0), parentSnap.Seq, "the parent tracker is never observed through")
	assert.Equal(t, 0.99, parentSnap.Watermark, "the parent watermark is never advanced")
}

func TestVisionAboveThresholdInjects(t *testing.T) {
	llm := &scriptedVisionLLM{responses: []*llms.ContentResponse{
		// A non-status tool call at 85%: the shared seam appends one
		// synthetic status call after the model's call.
		visionToolResp(85000, llms.ToolCall{
			ID:           "p1",
			Type:         "function",
			FunctionCall: &llms.FunctionCall{Name: "some_other_tool", Arguments: "{}"},
		}),
		visionPlainResp("vision answer", 40000),
	}}
	backend := scriptedVisionBackend{llm: llm, contextLength: 100000}

	_, history := runVisionExecution(t, context.Background(), backend, llm)

	// The assistant message carries the model's call plus exactly one
	// synthetic status call after it.
	var assistant *llms.MessageContent
	for i := range history {
		if history[i].Role == llms.ChatMessageTypeAI && len(history[i].Parts) > 1 {
			assistant = &history[i]
		}
	}
	require.NotNil(t, assistant)
	var calls []llms.ToolCall
	var texts []string
	for _, part := range assistant.Parts {
		switch p := part.(type) {
		case llms.ToolCall:
			calls = append(calls, p)
		case llms.TextContent:
			texts = append(texts, p.Text)
		}
	}
	require.Len(t, calls, 2)
	assert.Equal(t, "some_other_tool", calls[0].FunctionCall.Name)
	assert.Equal(t, contextstatus.ToolName, calls[1].FunctionCall.Name)
	assert.Equal(t, "function", calls[1].Type)
	assert.Contains(t, calls[1].ID, "call_ctxstatus_")

	// Both calls got exactly one result, in call order: the foreign tool
	// was rejected actionably, the status call reported 85%.
	var results []llms.ToolCallResponse
	for _, msg := range history {
		if msg.Role != llms.ChatMessageTypeTool {
			continue
		}
		for _, part := range msg.Parts {
			if resp, ok := part.(llms.ToolCallResponse); ok {
				results = append(results, resp)
			}
		}
	}
	require.Len(t, results, 2)
	assert.Equal(t, "p1", results[0].ToolCallID)
	assert.Contains(t, results[0].Content, "vision executor supports only the context_status tool")
	assert.Equal(t, calls[1].ID, results[1].ToolCallID)
	assert.Contains(t, results[1].Content, "Context usage: 85.0% (85,000 / 100,000 tokens)")
}

func TestVisionTerminalNoInjection(t *testing.T) {
	t.Run("empty terminal answer adds no turn", func(t *testing.T) {
		llm := &scriptedVisionLLM{responses: []*llms.ContentResponse{
			visionPlainResp("vision answer", 99000),
		}}
		backend := scriptedVisionBackend{llm: llm, contextLength: 100000}

		_, history := runVisionExecution(t, context.Background(), backend, llm)

		assert.Equal(t, 1, llm.callCount(), "no extra model roundtrip is added for a terminal answer")
		for _, msg := range history {
			assert.NotEqual(t, llms.ChatMessageTypeTool, msg.Role, "no tool round happens")
		}
	})

	t.Run("manual status call executes normally", func(t *testing.T) {
		llm := &scriptedVisionLLM{responses: []*llms.ContentResponse{
			visionToolResp(80000, visionStatusCall("m1")),
			visionPlainResp("vision answer", 40000),
		}}
		backend := scriptedVisionBackend{llm: llm, contextLength: 100000}

		_, history := runVisionExecution(t, context.Background(), backend, llm)

		assert.Equal(t, 2, llm.callCount())
		var statusResults []string
		for _, msg := range history {
			if msg.Role != llms.ChatMessageTypeTool {
				continue
			}
			for _, part := range msg.Parts {
				if resp, ok := part.(llms.ToolCallResponse); ok && resp.Name == contextstatus.ToolName {
					statusResults = append(statusResults, resp.Content)
				}
			}
		}
		require.Len(t, statusResults, 1)
		assert.Contains(t, statusResults[0], "Context usage: 80.0% (80,000 / 100,000 tokens)")
	})
}

func TestVisionUnavailableTexts(t *testing.T) {
	t.Run("no configured capacity yields the tokens-only text", func(t *testing.T) {
		llm := &scriptedVisionLLM{responses: []*llms.ContentResponse{
			visionToolResp(80000, visionStatusCall("m1")),
			visionPlainResp("vision answer", 40000),
		}}
		backend := scriptedVisionBackend{llm: llm, contextLength: 0}

		_, history := runVisionExecution(t, context.Background(), backend, llm)

		var statusResults []string
		for _, msg := range history {
			if msg.Role != llms.ChatMessageTypeTool {
				continue
			}
			for _, part := range msg.Parts {
				if resp, ok := part.(llms.ToolCallResponse); ok && resp.Name == contextstatus.ToolName {
					statusResults = append(statusResults, resp.Content)
				}
			}
		}
		require.Len(t, statusResults, 1)
		// The shared loop wraps string tool results in a JSON envelope;
		// unmarshal to compare the tool's exact output text.
		var text string
		require.NoError(t, json.Unmarshal([]byte(statusResults[0]), &text))
		assert.Equal(t, "Context usage: 80,000 tokens; percentage unavailable because this execution has no configured context capacity.", text)
	})

	t.Run("missing usage yields the unavailable text", func(t *testing.T) {
		llm := &scriptedVisionLLM{responses: []*llms.ContentResponse{
			{Choices: []*llms.ContentChoice{{
				ToolCalls: []llms.ToolCall{visionStatusCall("m1")},
			}}},
			visionPlainResp("vision answer", 40000),
		}}
		backend := scriptedVisionBackend{llm: llm, contextLength: 100000}

		_, history := runVisionExecution(t, context.Background(), backend, llm)

		var statusResults []string
		for _, msg := range history {
			if msg.Role != llms.ChatMessageTypeTool {
				continue
			}
			for _, part := range msg.Parts {
				if resp, ok := part.(llms.ToolCallResponse); ok && resp.Name == contextstatus.ToolName {
					statusResults = append(statusResults, resp.Content)
				}
			}
		}
		require.Len(t, statusResults, 1)
		var text string
		require.NoError(t, json.Unmarshal([]byte(statusResults[0]), &text))
		assert.Equal(t, "Context usage unavailable: the latest model response did not provide a valid token count.", text)
	})
}
