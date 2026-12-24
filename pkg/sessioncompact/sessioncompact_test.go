package sessioncompact

import (
	"fmt"
	"os"
	"strings"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

func sys(text string) llms.MessageContent {
	return llms.TextParts(llms.ChatMessageTypeSystem, text)
}

func human(text string) llms.MessageContent {
	return llms.TextParts(llms.ChatMessageTypeHuman, text)
}

func aiToolCalls(id string, names ...string) llms.MessageContent {
	msg := llms.MessageContent{Role: llms.ChatMessageTypeAI}
	for i, name := range names {
		msg.Parts = append(msg.Parts, llms.ToolCall{
			ID:           fmt.Sprintf("%s-%d", id, i),
			Type:         "function",
			FunctionCall: &llms.FunctionCall{Name: name, Arguments: `{"k":"v"}`},
		})
	}
	return msg
}

func toolResp(id, name, content string) llms.MessageContent {
	return llms.MessageContent{
		Role: llms.ChatMessageTypeTool,
		Parts: []llms.ContentPart{llms.ToolCallResponse{
			ToolCallID: id,
			Name:       name,
			Content:    content,
		}},
	}
}

// shortTempDir returns a temporary directory with a short absolute path so
// rendered archive reminders stay bounded across test environments.
func shortTempDir(t *testing.T) string {
	t.Helper()
	dir, err := os.MkdirTemp("", "sc")
	require.NoError(t, err)
	t.Cleanup(func() { _ = os.RemoveAll(dir) })
	return dir
}

func assistantText(text string) llms.MessageContent {
	return llms.TextParts(llms.ChatMessageTypeAI, text)
}

func assistantTextWithReasoning(text, reasoning string) llms.MessageContent {
	msg := llms.TextParts(llms.ChatMessageTypeAI, text)
	msg.ReasoningContent = reasoning
	return msg
}

// fixedWidth returns ASCII content of exactly size bytes starting with marker.
func fixedWidth(marker string, size int) string {
	if len(marker) > size {
		panic(fmt.Sprintf("marker %q exceeds size %d", marker, size))
	}
	return fmt.Sprintf("%s%s", marker, strings.Repeat("x", size-len(marker)))
}

func mustReadFile(t *testing.T, path string) string {
	t.Helper()
	data, err := os.ReadFile(path)
	require.NoError(t, err)
	return string(data)
}

func cloneMessages(messages []llms.MessageContent) []llms.MessageContent {
	cloned := make([]llms.MessageContent, len(messages))
	for i, msg := range messages {
		msg.Parts = append([]llms.ContentPart(nil), msg.Parts...)
		cloned[i] = msg
	}
	return cloned
}

func liveText(messages []llms.MessageContent) string {
	var sb strings.Builder
	for _, msg := range messages {
		for _, part := range msg.Parts {
			switch p := part.(type) {
			case llms.TextContent:
				sb.WriteString(p.Text)
				sb.WriteString("\n")
			case llms.ToolCall:
				if p.FunctionCall != nil {
					sb.WriteString(p.FunctionCall.Name)
					sb.WriteString("\n")
				}
			case llms.ToolCallResponse:
				sb.WriteString(p.Content)
				sb.WriteString("\n")
			}
		}
	}
	return sb.String()
}

// TestArchive_RendersToolProtocol: tool calls render with name and
// arguments; tool responses with name and content; roles are named per
// message heading.
func TestArchive_RendersToolProtocol(t *testing.T) {
	messages := []llms.MessageContent{
		sys("S"),
		human("do it"),
		aiToolCalls("c1", "get_weather"),
		toolResp("c1-0", "get_weather", `{"temp":21}`),
	}
	out := renderTranscript(messages)

	assert.Contains(t, out, "[0] system")
	assert.Contains(t, out, "[1] human")
	assert.Contains(t, out, "[2] assistant")
	assert.Contains(t, out, "tool call get_weather({\"k\":\"v\"})")
	assert.Contains(t, out, "[3] tool")
	assert.Contains(t, out, "tool response get_weather: {\"temp\":21}")
}

// TestNoInternalImports fails if any file of this package imports an
// internal/ path: structural independence from the internal tree is a
// hard requirement of the package.
func TestNoInternalImports(t *testing.T) {
	entries, err := os.ReadDir(".")
	require.NoError(t, err)
	for _, e := range entries {
		if e.IsDir() || !strings.HasSuffix(e.Name(), ".go") || strings.HasSuffix(e.Name(), "_test.go") {
			continue
		}
		data, err := os.ReadFile(e.Name())
		require.NoError(t, err)
		assert.NotContains(t, string(data), "tg-harness/internal/",
			"%s must not import internal packages", e.Name())
	}
}
