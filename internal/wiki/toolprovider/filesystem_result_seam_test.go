package toolprovider

import (
	"context"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	lightweight "github.com/hornwind/tg-harness/pkg/lightweight-agent"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const filesystemWikiSeamProbeName = "filesystem_wiki_result_seam_probe"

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

func filesystemSeamScript(arguments string) []*llms.ContentResponse {
	return []*llms.ContentResponse{
		{
			Choices: []*llms.ContentChoice{
				{
					ToolCalls: []llms.ToolCall{
						{
							ID:   "call-1",
							Type: "function",
							FunctionCall: &llms.FunctionCall{
								Name:      filesystemWikiSeamProbeName,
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

// TestFilesystemWikiResultSeamRawStringProviderLightweight pins the wiki
// registry raw-string provider and lightweight agent consumer seam.
func TestFilesystemWikiResultSeamRawStringProviderLightweight(t *testing.T) {
	registry := tools.GetLangChainToolRegistry()
	prior, priorErr := registry.GetTool(filesystemWikiSeamProbeName)
	if priorErr == nil {
		require.NoError(t, registry.RemoveTool(filesystemWikiSeamProbeName))
	}
	probe := &mockLangChainTool{
		name:        filesystemWikiSeamProbeName,
		description: "wiki result seam probe",
		callFunc: func(_ context.Context, input string) (string, error) {
			return input, nil
		},
	}
	require.NoError(t, registry.RegisterTool(probe))
	t.Cleanup(func() {
		if priorErr == nil {
			assert.NoError(t, registry.RegisterTool(prior))
			return
		}
		_ = registry.RemoveTool(filesystemWikiSeamProbeName)
	})

	provider := &RegistryProvider{}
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
			toolCall := llms.ToolCall{
				ID:   "call-1",
				Type: "function",
				FunctionCall: &llms.FunctionCall{
					Name:      filesystemWikiSeamProbeName,
					Arguments: tc.raw,
				},
			}
			result, err := provider.ProcessToolCall(t.Context(), toolCall)
			require.NoError(t, err)
			assert.Equal(t, tc.raw, result)

			model := &filesystemSeamModel{responses: filesystemSeamScript(tc.raw)}
			agent := lightweight.New(model, provider)
			history := lightweight.BuildHistory("system", "user", nil)
			_, err = agent.Execute(t.Context(), &history)
			require.NoError(t, err)
			assert.Equal(t, 2, model.calls)
			assert.Equal(t, tc.wantContent, filesystemSeamToolResponseContent(t, history))
		})
	}
}

func TestFilesystemWikiExclusionsPreserveMcpSearchAsymmetry(t *testing.T) {
	assert.Contains(t, DefaultExcludedTools, "mcp_rust-mcp-filesystem_search_files")
	assert.NotContains(t, DefaultExcludedTools, "search_files")

	for _, name := range []string{
		"directory_size",
		"create_directory",
		"directory_tree",
		"list_allowed_directories",
		"list_directory",
		"list_directory_with_sizes",
		"get_file_info",
		"head_file",
		"tail_file",
		"read_file_lines",
		"read_multiple_files",
		"read_file",
		"edit_file",
		"move_file",
		"write_file",
		"search_files",
		"search_files_content",
	} {
		assert.NotContains(t, DefaultExcludedTools, name)
	}
}
