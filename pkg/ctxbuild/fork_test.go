package ctxbuild

import (
	"math"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

func TestBuildForkPreservesPrefixAndOwnsNestedParts(t *testing.T) {
	const arguments = `{ "query": "a\u002fb", "number": 9007199254740993 }`
	const firstSkill = "<loaded_skill name=\"first\">\nfirst body\n</loaded_skill>"
	const secondSkill = "<loaded_skill name=\"second\">\nsecond body\n</loaded_skill>"
	history := []llms.MessageContent{
		{Role: llms.ChatMessageTypeSystem, Parts: []llms.ContentPart{
			llms.CachedContent{
				ContentPart:  &llms.TextContent{Text: "original instructions"},
				CacheControl: &llms.CacheControl{Type: "ephemeral", Duration: time.Minute},
			},
		}},
		llms.TextParts(llms.ChatMessageTypeSystem, "pinned"),
		llms.TextParts(llms.ChatMessageTypeHuman, "prior summary"),
		llms.TextParts(llms.ChatMessageTypeHuman, "example"),
		{Role: llms.ChatMessageTypeHuman, Parts: []llms.ContentPart{
			&llms.ImageURLContent{URL: "https://example.test/image", Detail: "high"},
			llms.BinaryContent{MIMEType: "image/png", Data: []byte{1, 2}},
			&llms.CachedContent{
				ContentPart: &llms.BinaryContent{MIMEType: "image/png", Data: []byte{3, 4}},
			},
		}},
		{Role: llms.ChatMessageTypeAI, ReasoningContent: "exact reasoning\n", Parts: []llms.ContentPart{
			&llms.ThinkingContent{Thinking: "visible thinking", Signature: "opaque"},
			llms.RedactedThinkingContent{Data: "redacted"},
			&llms.ToolCall{
				ID: "call-1", Type: "function",
				FunctionCall: &llms.FunctionCall{Name: "read_file", Arguments: arguments},
			},
		}},
		{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
			&llms.ToolCallResponse{ToolCallID: "call-1", Name: "read_file", Content: "exact result\n"},
		}},
	}
	opts := ForkOptions{
		Composition: Composition{
			ProtectedStatic: 1, ProtectedPinnedMemory: 1, EligiblePriorSummary: 1,
			ProtectedExamples: 1, EligibleInherited: 3,
		},
		AgentInstructions: "child instructions",
		LoadedSkills:      []string{firstSkill, secondSkill},
		Prompt:            "  exact task\n",
	}
	first, err := BuildFork(history, opts)
	require.NoError(t, err)
	second, err := BuildFork(history, opts)
	require.NoError(t, err)

	require.Len(t, first.Messages, len(history)+4)
	assert.Equal(t, opts.Composition, first.Composition)
	assert.Equal(t, 4, first.ProtectedTask)
	assert.Equal(t, history, first.Messages[:len(history)])
	assert.Equal(t, first.Messages, second.Messages)
	assert.Equal(t, []llms.MessageContent{
		llms.TextParts(llms.ChatMessageTypeSystem, "child instructions"),
		llms.TextParts(llms.ChatMessageTypeSystem, firstSkill),
		llms.TextParts(llms.ChatMessageTypeSystem, secondSkill),
		llms.TextParts(llms.ChatMessageTypeHuman, opts.Prompt),
	}, first.Messages[len(history):])

	cachedText := first.Messages[0].Parts[0].(llms.CachedContent)
	cachedText.CacheControl.Duration = time.Hour
	cachedText.ContentPart.(*llms.TextContent).Text = "child changed text"
	first.Messages[4].Parts[0].(*llms.ImageURLContent).Detail = "low"
	first.Messages[4].Parts[1].(llms.BinaryContent).Data[0] = 9
	first.Messages[4].Parts[2].(*llms.CachedContent).ContentPart.(*llms.BinaryContent).Data[0] = 9
	first.Messages[5].Parts[0].(*llms.ThinkingContent).Signature = "changed"
	first.Messages[5].Parts[2].(*llms.ToolCall).FunctionCall.Arguments = "{}"
	first.Messages[6].Parts[0].(*llms.ToolCallResponse).Content = "changed"
	first.Messages[1] = llms.TextParts(llms.ChatMessageTypeHuman, "replaced message")

	second.Messages[4].Parts[2].(*llms.CachedContent).ContentPart.(*llms.BinaryContent).Data[1] = 8
	assert.Equal(t, []byte{9, 4}, first.Messages[4].Parts[2].(*llms.CachedContent).ContentPart.(*llms.BinaryContent).Data)
	assert.Equal(t, []byte{3, 4}, history[4].Parts[2].(*llms.CachedContent).ContentPart.(*llms.BinaryContent).Data)
	assert.Equal(t, time.Minute, history[0].Parts[0].(llms.CachedContent).CacheControl.Duration)
	assert.Equal(t, arguments, second.Messages[5].Parts[2].(*llms.ToolCall).FunctionCall.Arguments)
	second.Messages[4].Parts[2].(*llms.CachedContent).ContentPart.(*llms.BinaryContent).Data[1] = 4
	assert.Equal(t, history, second.Messages[:len(history)])
	assert.Equal(t, "original instructions", history[0].Parts[0].(llms.CachedContent).ContentPart.(*llms.TextContent).Text)
	assert.Equal(t, "high", history[4].Parts[0].(*llms.ImageURLContent).Detail)
	assert.Equal(t, []byte{1, 2}, history[4].Parts[1].(llms.BinaryContent).Data)
	assert.Equal(t, "opaque", history[5].Parts[0].(*llms.ThinkingContent).Signature)
	assert.Equal(t, arguments, history[5].Parts[2].(*llms.ToolCall).FunctionCall.Arguments)
	assert.Equal(t, "exact result\n", history[6].Parts[0].(*llms.ToolCallResponse).Content)
}

func TestBuildForkPromptOnlySuffix(t *testing.T) {
	prefix := []llms.MessageContent{llms.TextParts(llms.ChatMessageTypeHuman, "caller")}
	fork, err := BuildFork(prefix, ForkOptions{
		Composition: Composition{EligibleInherited: 1},
		Prompt:      "child",
	})
	require.NoError(t, err)
	assert.Equal(t, 1, fork.ProtectedTask)
	assert.Equal(t, []llms.MessageContent{prefix[0], llms.TextParts(llms.ChatMessageTypeHuman, "child")}, fork.Messages)
}

func TestBuildForkRejectsInvalidPrefix(t *testing.T) {
	human := llms.TextParts(llms.ChatMessageTypeHuman, "caller")
	call := llms.ToolCall{
		ID: "call-1", Type: "function",
		FunctionCall: &llms.FunctionCall{Name: "read_file", Arguments: "{}"},
	}
	assistant := func(parts ...llms.ContentPart) llms.MessageContent {
		return llms.MessageContent{Role: llms.ChatMessageTypeAI, Parts: parts}
	}
	exchange := assistant(call)
	result := llms.MessageContent{Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{
		llms.ToolCallResponse{ToolCallID: call.ID, Name: "read_file", Content: "result"},
	}}
	tests := []struct {
		name        string
		history     []llms.MessageContent
		composition Composition
		blankPrompt bool
	}{
		{name: "empty history"},
		{name: "blank prompt", history: []llms.MessageContent{human}, blankPrompt: true},
		{name: "wrong total", history: []llms.MessageContent{human}, composition: Composition{ProtectedStatic: 2}},
		{name: "negative count", history: []llms.MessageContent{human}, composition: Composition{ProtectedStatic: -1, EligibleInherited: 2}},
		{name: "overflowing counts", history: []llms.MessageContent{human}, composition: Composition{ProtectedStatic: math.MaxInt, EligibleInherited: math.MaxInt}},
		{name: "two prior summaries", history: []llms.MessageContent{human, human}, composition: Composition{EligiblePriorSummary: 2}},
		{name: "orphan response", history: []llms.MessageContent{human, result}},
		{name: "unknown response ID", history: []llms.MessageContent{exchange, {
			Role: llms.ChatMessageTypeTool, Parts: []llms.ContentPart{llms.ToolCallResponse{ToolCallID: "other"}},
		}}},
		{name: "duplicate response", history: []llms.MessageContent{exchange, result, result}},
		{name: "duplicate call ID", history: []llms.MessageContent{assistant(call, call), result}},
		{name: "missing response", history: []llms.MessageContent{human, exchange}},
		{name: "interrupted exchange", history: []llms.MessageContent{exchange, human, result}},
		{name: "composition splits exchange", history: []llms.MessageContent{human, exchange, result},
			composition: Composition{ProtectedStatic: 2, EligibleInherited: 1}},
		{name: "missing function call", history: []llms.MessageContent{
			assistant(llms.ToolCall{ID: call.ID, Type: "function"}), result,
		}},
		{name: "invalid function arguments", history: []llms.MessageContent{
			assistant(llms.ToolCall{ID: call.ID, Type: "function", FunctionCall: &llms.FunctionCall{Name: "read_file", Arguments: "{broken"}}), result,
		}},
	}
	for _, tt := range tests {
		t.Run(tt.name, func(t *testing.T) {
			composition := tt.composition
			if composition == (Composition{}) {
				composition.EligibleInherited = len(tt.history)
			}
			prompt := "child"
			if tt.blankPrompt {
				prompt = " \t\n"
			}
			fork, err := BuildFork(tt.history, ForkOptions{Composition: composition, Prompt: prompt})
			require.Error(t, err)
			assert.Nil(t, fork)
		})
	}
}
