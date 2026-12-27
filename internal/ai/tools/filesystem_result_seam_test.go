package tools

import (
	"context"
	"encoding/json"
	"testing"

	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const filesystemSeamProbeName = "filesystem_result_seam_probe"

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

func filesystemSeamScript(probeName, arguments string) []*llms.ContentResponse {
	return []*llms.ContentResponse{
		{
			Choices: []*llms.ContentChoice{
				{
					ToolCalls: []llms.ToolCall{
						{
							ID:   "call-1",
							Type: "function",
							FunctionCall: &llms.FunctionCall{
								Name:      probeName,
								Arguments: arguments,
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

// TestFilesystemResultSeamDecodingExecutorLightweightWikiProvider pins the
// decoding ToolExecutor plus lightweight agent consumer through the wiki
// query provider seam.
func TestFilesystemResultSeamDecodingExecutorLightweightWikiProvider(t *testing.T) {
	setFilesystemTestConfig(t, config.FilesystemConfig{Enabled: false})

	executor, err := NewToolExecutor(newMockRepository())
	require.NoError(t, err)
	t.Cleanup(func() { _ = executor.Close() })

	probe := &mockLangChainTool{
		name:        filesystemSeamProbeName,
		description: "result seam probe",
		executeFunc: func(_ context.Context, input string) (string, error) {
			return input, nil
		},
	}
	registry := GetLangChainToolRegistry()
	prior, priorErr := registry.GetTool(probe.Name())
	if priorErr == nil {
		require.NoError(t, registry.RemoveTool(probe.Name()))
	}
	require.NoError(t, registry.RegisterTool(probe))
	t.Cleanup(func() {
		if priorErr == nil {
			assert.NoError(t, registry.RegisterTool(prior))
			return
		}
		_ = registry.RemoveTool(probe.Name())
	})

	for _, tc := range []struct {
		name        string
		raw         string
		wantDecoded any
		wantContent string
	}{
		{name: "raw_hello", raw: "hello", wantDecoded: "hello", wantContent: `"hello"`},
		{name: "quoted_hello", raw: `"hello"`, wantDecoded: "hello", wantContent: `"hello"`},
		{name: "null", raw: "null", wantDecoded: nil, wantContent: ""},
		{
			name:        "large_integer",
			raw:         "9007199254740993",
			wantDecoded: json.Number("9007199254740993"),
			wantContent: "9007199254740993",
		},
		{
			name: "large_integer_object",
			raw:  `{"max_output_bytes":9007199254740993,"nested":{"n":9007199254740993}}`,
			wantDecoded: map[string]any{
				"max_output_bytes": json.Number("9007199254740993"),
				"nested":           map[string]any{"n": json.Number("9007199254740993")},
			},
			wantContent: `{"max_output_bytes":9007199254740993,"nested":{"n":9007199254740993}}`,
		},
		{
			name:        "trailing_text",
			raw:         `{"n":1} trailing`,
			wantDecoded: `{"n":1} trailing`,
			wantContent: `"{\"n\":1} trailing"`,
		},
		{
			name:        "trailing_value",
			raw:         `{"n":1}{"n":2}`,
			wantDecoded: `{"n":1}{"n":2}`,
			wantContent: `"{\"n\":1}{\"n\":2}"`,
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			toolCall := llms.ToolCall{
				ID:   "call-1",
				Type: "function",
				FunctionCall: &llms.FunctionCall{
					Name:      filesystemSeamProbeName,
					Arguments: tc.raw,
				},
			}

			decoded, err := executor.ProcessToolCall(t.Context(), toolCall)
			require.NoError(t, err)
			assert.Equal(t, tc.wantDecoded, decoded)

			model := &filesystemSeamModel{
				responses: filesystemSeamScript(filesystemSeamProbeName, tc.raw),
			}
			agent := lightweight.New(model, NewWikiQueryProvider(executor))
			history := lightweight.BuildHistory("system", "user", nil)
			_, err = agent.Execute(t.Context(), &history)
			require.NoError(t, err)
			assert.Equal(t, 2, model.calls)
			assert.Equal(t, tc.wantContent, filesystemSeamToolResponseContent(t, history))
		})
	}
}
