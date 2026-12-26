package msghandler

import (
	"context"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

const filesystemMainSeamProbeName = "filesystem_main_result_seam_probe"

// TestFilesystemMainResultSeamDecodingExecutor pins the decoding ToolExecutor
// plus the main toolcalls seam.
func TestFilesystemMainResultSeamDecodingExecutor(t *testing.T) {
	registry := tools.GetLangChainToolRegistry()
	prior, priorErr := registry.GetTool(filesystemMainSeamProbeName)
	if priorErr == nil {
		require.NoError(t, registry.RemoveTool(filesystemMainSeamProbeName))
	}
	probe := &simpleProbeTool{
		name: filesystemMainSeamProbeName,
		call: func(_ context.Context, input string) (string, error) {
			return input, nil
		},
	}
	require.NoError(t, registry.RegisterTool(probe))
	t.Cleanup(func() {
		if priorErr == nil {
			assert.NoError(t, registry.RegisterTool(prior))
			return
		}
		_ = registry.RemoveTool(filesystemMainSeamProbeName)
	})

	prev := config.GetConfig()
	config.SetConfig(&config.Config{})
	t.Cleanup(func() { config.SetConfig(prev) })

	executor, err := tools.NewToolExecutor(NewMockRepository())
	require.NoError(t, err)
	t.Cleanup(func() { _ = executor.Close() })

	for _, tc := range []struct {
		name        string
		raw         string
		wantContent string
	}{
		{name: "raw_hello", raw: "hello", wantContent: "hello"},
		{name: "quoted_hello", raw: `"hello"`, wantContent: "hello"},
		{name: "null", raw: "null", wantContent: "{}"},
		{name: "large_integer", raw: "9007199254740993", wantContent: "9007199254740992"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			toolCall := llms.ToolCall{
				ID:   "call-1",
				Type: "function",
				FunctionCall: &llms.FunctionCall{
					Name:      filesystemMainSeamProbeName,
					Arguments: tc.raw,
				},
			}

			message, isError := executeSingleToolCallOutcome(t.Context(), executor, toolCall)
			assert.False(t, isError)
			require.Len(t, message.Parts, 1)
			response, ok := message.Parts[0].(llms.ToolCallResponse)
			require.True(t, ok)
			assert.Equal(t, tc.wantContent, response.Content)
			assert.Equal(t, filesystemMainSeamProbeName, response.Name)
			assert.Equal(t, "call-1", response.ToolCallID)
		})
	}
}
