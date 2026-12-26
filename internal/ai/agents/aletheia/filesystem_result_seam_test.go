package aletheia

import (
	"context"
	"testing"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	toolstmc "github.com/hornwind/tg-harness/pkg/langchaingo/tools"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const filesystemSeamToolName = "filesystem_result_seam_raw_tool"

type filesystemSeamRawTool struct {
	raw string
}

func (t *filesystemSeamRawTool) Name() string        { return filesystemSeamToolName }
func (t *filesystemSeamRawTool) Description() string { return "raw result seam tool" }
func (t *filesystemSeamRawTool) Call(_ context.Context, _ string) (string, error) {
	return t.raw, nil
}

type filesystemSeamModel struct {
	responses []*llms.ContentResponse
	calls     int
}

func (m *filesystemSeamModel) GenerateContent(
	_ context.Context,
	_ []llms.MessageContent,
	_ ...llms.CallOption,
) (*llms.ContentResponse, error) {
	if m.calls >= len(m.responses) {
		return &llms.ContentResponse{}, nil
	}
	response := m.responses[m.calls]
	m.calls++
	return response, nil
}

func (m *filesystemSeamModel) Call(
	ctx context.Context,
	prompt string,
	options ...llms.CallOption,
) (string, error) {
	response, err := m.GenerateContent(
		ctx,
		[]llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, prompt)},
		options...,
	)
	if err != nil {
		return "", err
	}
	if len(response.Choices) == 0 {
		return "", nil
	}
	return response.Choices[0].Content, nil
}

func filesystemSeamScript() []*llms.ContentResponse {
	return []*llms.ContentResponse{
		{
			Choices: []*llms.ContentChoice{
				{
					ToolCalls: []llms.ToolCall{
						{
							ID:   "call-1",
							Type: "function",
							FunctionCall: &llms.FunctionCall{
								Name:      filesystemSeamToolName,
								Arguments: "{}",
							},
						},
					},
				},
			},
		},
		{
			Choices: []*llms.ContentChoice{{Content: "done"}},
		},
	}
}

func filesystemSeamToolResponseContent(t *testing.T, history []llms.MessageContent) string {
	t.Helper()
	for _, message := range history {
		if message.Role != llms.ChatMessageTypeTool {
			continue
		}
		for _, part := range message.Parts {
			response, ok := part.(llms.ToolCallResponse)
			if !ok {
				continue
			}
			return response.Content
		}
	}
	t.Fatal("history must contain a tool response message")
	return ""
}

// TestFilesystemResultSeamRawStringExecutorLightweight pins the raw-string
// Aletheia adapter plus lightweight agent consumer seam.
func TestFilesystemResultSeamRawStringExecutorLightweight(t *testing.T) {
	for _, tc := range []struct {
		name        string
		raw         string
		wantContent string
	}{
		{name: "raw_hello", raw: "hello", wantContent: `"hello"`},
		{name: "quoted_hello", raw: `"hello"`, wantContent: `"\"hello\""`},
		{name: "null", raw: "null", wantContent: `"null"`},
		{name: "large_integer", raw: "9007199254740993", wantContent: `"9007199254740993"`},
	} {
		t.Run(tc.name, func(t *testing.T) {
			rawTool := &filesystemSeamRawTool{raw: tc.raw}
			adapter := NewToolExecutorAdapter([]toolstmc.Tool{rawTool})

			toolCall := llms.ToolCall{
				ID:   "call-1",
				Type: "function",
				FunctionCall: &llms.FunctionCall{
					Name:      filesystemSeamToolName,
					Arguments: "{}",
				},
			}
			result, err := adapter.ProcessToolCall(t.Context(), toolCall)
			require.NoError(t, err)
			assert.Equal(t, tc.raw, result)

			model := &filesystemSeamModel{responses: filesystemSeamScript()}
			agent := lightweight.New(model, adapter)
			history := lightweight.BuildHistory("system", "user", nil)
			_, err = agent.Execute(t.Context(), &history)
			require.NoError(t, err)
			assert.Equal(t, 2, model.calls)
			assert.Equal(t, tc.wantContent, filesystemSeamToolResponseContent(t, history))
		})
	}
}
