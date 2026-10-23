package ctxbuild

import (
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/tests/unit/factories"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// --- Cycle 1: user-role mapping ---

func TestModelToChatMessage_UserRole(t *testing.T) {
	t.Parallel()
	msg := &models.Message{Role: "user", Text: "hello", Username: "alice"}
	cm := ModelToChatMessage(msg, "Bot")
	if cm == nil {
		t.Fatal("expected non-nil ChatMessage for user role")
	}
	// GenericChatMessage.GetType() always returns ChatMessageTypeGeneric;
	// the meaningful discriminator for user/system roles is the Role field.
	gcm, ok := cm.(llms.GenericChatMessage)
	if !ok {
		t.Fatalf("expected GenericChatMessage, got %T", cm)
	}
	if gcm.Role != "user" {
		t.Fatalf("expected Role 'user', got %q", gcm.Role)
	}
	if gcm.Name != "alice" {
		t.Fatalf("expected Name 'alice', got %q", gcm.Name)
	}
}

// --- Cycle 2: system-role mapping ---

func TestModelToChatMessage_SystemRole(t *testing.T) {
	t.Parallel()
	msg := &models.Message{Role: "system", Text: "you are helpful"}
	cm := ModelToChatMessage(msg, "Bot")
	if cm == nil {
		t.Fatal("expected non-nil ChatMessage for system role")
	}
	// GenericChatMessage carries the system role in its Role field.
	gcm, ok := cm.(llms.GenericChatMessage)
	if !ok {
		t.Fatalf("expected GenericChatMessage, got %T", cm)
	}
	if gcm.Role != "system" {
		t.Fatalf("expected Role 'system', got %q", gcm.Role)
	}
}

// --- Cycle 3: assistant text only (no tool calls) ---

func TestModelToChatMessage_AssistantTextOnly(t *testing.T) {
	t.Parallel()
	msg := &models.Message{Role: "assistant", Text: "sure thing"}
	cm := ModelToChatMessage(msg, "Bot")
	if cm == nil {
		t.Fatal("expected non-nil ChatMessage for assistant role")
	}
	if cm.GetType() != llms.ChatMessageTypeAI {
		t.Fatalf("expected ChatMessageTypeAI, got %s", cm.GetType())
	}
	aiMsg, ok := cm.(llms.AIChatMessage)
	if !ok {
		t.Fatalf("expected AIChatMessage, got %T", cm)
	}
	if aiMsg.Content != "sure thing" {
		t.Fatalf("expected Content 'sure thing', got %q", aiMsg.Content)
	}
	if len(aiMsg.ToolCalls) != 0 {
		t.Fatalf("expected empty ToolCalls, got %d", len(aiMsg.ToolCalls))
	}
}

// --- Cycle 4: assistant WITH tool calls ---

func TestModelToChatMessage_AssistantWithToolCalls(t *testing.T) {
	t.Parallel()
	factory := factories.NewMessageFactory()
	toolCalls := []llms.ToolCall{
		{
			ID:           "tc_1",
			Type:         "function",
			FunctionCall: &llms.FunctionCall{Name: "get_weather", Arguments: `{"city":"Berlin"}`},
		},
	}
	msg := factory.CreateAssistantToolCallMessage("let me check", toolCalls, "")
	cm := ModelToChatMessage(msg, "Bot")
	if cm == nil {
		t.Fatal("expected non-nil ChatMessage for assistant with tool calls")
	}
	aiMsg, ok := cm.(llms.AIChatMessage)
	if !ok {
		t.Fatalf("expected AIChatMessage, got %T", cm)
	}
	if len(aiMsg.ToolCalls) == 0 {
		t.Fatal("expected non-empty ToolCalls")
	}
	if aiMsg.ToolCalls[0].ID != "tc_1" {
		t.Fatalf("expected ToolCall ID 'tc_1', got %q", aiMsg.ToolCalls[0].ID)
	}
	if aiMsg.ToolCalls[0].FunctionCall.Name != "get_weather" {
		t.Fatalf("expected function name 'get_weather', got %q", aiMsg.ToolCalls[0].FunctionCall.Name)
	}
	if !strings.Contains(aiMsg.Content, "let me check") {
		t.Fatalf("expected content to preserve text, got %q", aiMsg.Content)
	}
}

// --- Regression Lock 1: assistant empty-text-with-ToolCalls ---

func TestModelToChatMessage_AssistantEmptyTextWithToolCalls(t *testing.T) {
	t.Parallel()
	factory := factories.NewMessageFactory()
	toolCalls := []llms.ToolCall{
		{ID: "tc_42", Type: "function", FunctionCall: &llms.FunctionCall{Name: "ping", Arguments: "{}"}},
	}
	msg := factory.CreateAssistantToolCallMessage("", toolCalls, "")
	cm := ModelToChatMessage(msg, "Bot")
	if cm == nil {
		t.Fatal("expected non-nil ChatMessage")
	}
	aiMsg, ok := cm.(llms.AIChatMessage)
	if !ok {
		t.Fatalf("expected AIChatMessage, got %T", cm)
	}
	if len(aiMsg.ToolCalls) == 0 {
		t.Fatal("expected non-empty ToolCalls despite empty text")
	}
}

// --- Cycle 5: ReasoningContent preservation ---

func TestModelToChatMessage_ReasoningContentPreserved(t *testing.T) {
	t.Parallel()
	factory := factories.NewMessageFactory()
	toolCalls := []llms.ToolCall{
		{ID: "tc_5", Type: "function", FunctionCall: &llms.FunctionCall{Name: "f", Arguments: "{}"}},
	}
	msg := factory.CreateAssistantToolCallMessage("answer", toolCalls, "thinking...")
	cm := ModelToChatMessage(msg, "Bot")
	aiMsg, ok := cm.(llms.AIChatMessage)
	if !ok {
		t.Fatalf("expected AIChatMessage, got %T", cm)
	}
	if aiMsg.ReasoningContent != "thinking..." {
		t.Fatalf("expected ReasoningContent 'thinking...', got %q", aiMsg.ReasoningContent)
	}

	// Also verify ChatMessageToMessageContent preserves it.
	mc := ChatMessageToMessageContent(aiMsg)
	if mc.ReasoningContent != "thinking..." {
		t.Fatalf("expected MessageContent ReasoningContent 'thinking...', got %q", mc.ReasoningContent)
	}
}

// --- Cycle 6: tool-role pairing ---

func TestModelToChatMessage_ToolRole_PairsByID(t *testing.T) {
	t.Parallel()
	factory := factories.NewMessageFactory()
	msg := factory.CreateToolResponseMessage("tc_123", "weather", "sunny")
	cm := ModelToChatMessage(msg, "Bot")
	if cm == nil {
		t.Fatal("expected non-nil ChatMessage for tool role")
	}
	if cm.GetType() != llms.ChatMessageTypeTool {
		t.Fatalf("expected ChatMessageTypeTool, got %s", cm.GetType())
	}
	toolMsg, ok := cm.(llms.ToolChatMessage)
	if !ok {
		t.Fatalf("expected ToolChatMessage, got %T", cm)
	}
	if toolMsg.ID != "tc_123" {
		t.Fatalf("expected ID 'tc_123', got %q", toolMsg.ID)
	}
	if !strings.Contains(toolMsg.Content, "sunny") {
		t.Fatalf("expected content to contain response text 'sunny', got %q", toolMsg.Content)
	}
}

// --- Cycle 7: function-role generates hex id ---

func TestModelToChatMessage_FunctionRole(t *testing.T) {
	t.Parallel()
	msg := &models.Message{Role: "function", Text: "result data"}
	cm := ModelToChatMessage(msg, "Bot")
	if cm == nil {
		t.Fatal("expected non-nil ChatMessage for function role")
	}
	if cm.GetType() != llms.ChatMessageTypeFunction {
		t.Fatalf("expected ChatMessageTypeFunction, got %s", cm.GetType())
	}
	fcm, ok := cm.(llms.FunctionChatMessage)
	if !ok {
		t.Fatalf("expected FunctionChatMessage, got %T", cm)
	}
	// FunctionChatMessage itself has no ID field; the hex ID is generated in
	// ChatMessageToMessageContent when converting to the API form. Verify that path.
	mc := ChatMessageToMessageContent(fcm)
	if len(mc.Parts) != 1 {
		t.Fatalf("expected 1 part, got %d", len(mc.Parts))
	}
	tcr, ok := mc.Parts[0].(llms.ToolCallResponse)
	if !ok {
		t.Fatalf("expected ToolCallResponse part, got %T", mc.Parts[0])
	}
	if tcr.ToolCallID == "" {
		t.Fatal("expected non-empty generated hex ToolCallID for function role")
	}
}

// --- Cycle 8: character-name username suppression AND keep (D8) ---

func TestMessageToText_SuppressesAndKeepsUsername(t *testing.T) {
	t.Parallel()

	// Sub-test A: Username == CharacterName suppresses the tag.
	t.Run("suppress_when_equal", func(t *testing.T) {
		t.Parallel()
		msg := &models.Message{Role: "user", Text: "hi there", Username: "Alice"}
		cm := ModelToChatMessage(msg, "Alice")
		gcm, ok := cm.(llms.GenericChatMessage)
		if !ok {
			t.Fatalf("expected GenericChatMessage, got %T", cm)
		}
		if strings.Contains(gcm.Content, "<username>Alice") {
			t.Fatalf("expected username tag suppressed, content was: %s", gcm.Content)
		}
		if !strings.Contains(gcm.Content, "hi there") {
			t.Fatalf("expected text preserved, got: %s", gcm.Content)
		}
	})

	// Sub-test B: Username != CharacterName keeps the tag.
	t.Run("keep_when_different", func(t *testing.T) {
		t.Parallel()
		msg := &models.Message{Role: "user", Text: "hi there", Username: "Bob"}
		cm := ModelToChatMessage(msg, "Alice")
		gcm, ok := cm.(llms.GenericChatMessage)
		if !ok {
			t.Fatalf("expected GenericChatMessage, got %T", cm)
		}
		if !strings.Contains(gcm.Content, "<username>Bob</username>") {
			t.Fatalf("expected username tag present, content was: %s", gcm.Content)
		}
	})
}

// --- Cycle 9: nil and empty inputs ---

func TestModelToChatMessage_NilMessage(t *testing.T) {
	t.Parallel()
	if got := ModelToChatMessage(nil, "Bot"); got != nil {
		t.Fatalf("expected nil for nil input, got %T", got)
	}
}

func TestModelToChatMessageBatch_NilSlice(t *testing.T) {
	t.Parallel()
	if got := ModelToChatMessageBatch(nil, "Bot"); got != nil {
		t.Fatalf("expected nil for nil slice, got %v", got)
	}
	if got := ModelToChatMessageBatch([]*models.Message{}, "Bot"); got != nil {
		t.Fatalf("expected nil for empty slice, got %v", got)
	}
}

func TestChatMessagesToMessageContents_NilSlice(t *testing.T) {
	t.Parallel()
	if got := ChatMessagesToMessageContents(nil); got != nil {
		t.Fatalf("expected nil for nil slice, got %v", got)
	}
	if got := ChatMessagesToMessageContents([]llms.ChatMessage{}); got != nil {
		t.Fatalf("expected nil for empty slice, got %v", got)
	}
}

// --- Cycle 10: MessageContentToModel text parts and role mapping ---

func TestMessageContentToModel_TextParts(t *testing.T) {
	t.Parallel()
	mc := llms.MessageContent{
		Role:  llms.ChatMessageTypeAI,
		Parts: []llms.ContentPart{llms.TextContent{Text: "hi"}},
	}
	msg := MessageContentToModel(mc, "alice")
	if msg == nil {
		t.Fatal("expected non-nil Message")
	}
	if msg.Text != "hi" {
		t.Fatalf("expected Text 'hi', got %q", msg.Text)
	}
	if msg.Role != "assistant" {
		t.Fatalf("expected Role 'assistant', got %q", msg.Role)
	}
	if msg.Username != "alice" {
		t.Fatalf("expected Username 'alice', got %q", msg.Username)
	}
}

func TestMessageContentToModel_RoleMapping(t *testing.T) {
	t.Parallel()
	cases := []struct {
		role     llms.ChatMessageType
		wantRole string
	}{
		{llms.ChatMessageTypeHuman, "user"},
		{llms.ChatMessageTypeAI, "assistant"},
		{llms.ChatMessageTypeSystem, "system"},
		{llms.ChatMessageTypeTool, "tool"},
		{llms.ChatMessageTypeFunction, "function"},
	}
	for _, tc := range cases {
		mc := llms.MessageContent{Role: tc.role, Parts: []llms.ContentPart{llms.TextContent{Text: "x"}}}
		msg := MessageContentToModel(mc, "u")
		if msg.Role != tc.wantRole {
			t.Fatalf("role %s: expected %q, got %q", tc.role, tc.wantRole, msg.Role)
		}
	}
}

// --- Cycle 11: MessageContentToModel tool-call sanitization ---

func TestMessageContentToModel_ToolCall_SanitizesInvalidArgs(t *testing.T) {
	t.Parallel()
	mc := llms.MessageContent{
		Role: llms.ChatMessageTypeAI,
		Parts: []llms.ContentPart{
			llms.ToolCall{
				ID:           "tc_bad",
				Type:         "function",
				FunctionCall: &llms.FunctionCall{Name: "broken", Arguments: "{not json"},
			},
		},
	}
	msg := MessageContentToModel(mc, "u")
	if msg == nil {
		t.Fatal("expected non-nil Message")
	}
	if len(msg.ToolCalls) == 0 {
		t.Fatal("expected non-empty ToolCalls JSON")
	}
	// Unmarshal through the MessageContent wrapper (same as unmarshalToolCalls),
	// because ToolCall uses custom JSON that only round-trips via ContentPart.
	parts, err := unmarshalToolCalls(msg.ToolCalls)
	if err != nil {
		t.Fatalf("failed to unmarshal stored ToolCalls: %v", err)
	}
	if len(parts) != 1 {
		t.Fatalf("expected 1 ToolCall, got %d", len(parts))
	}
	tc, ok := parts[0].(llms.ToolCall)
	if !ok {
		t.Fatalf("expected ToolCall part, got %T", parts[0])
	}
	if tc.FunctionCall.Arguments != "{}" {
		t.Fatalf("expected sanitized arguments '{}', got %q", tc.FunctionCall.Arguments)
	}
}

func TestMessageContentToModel_ToolCall_ValidJSONPassesThrough(t *testing.T) {
	t.Parallel()
	validArgs := `{"city":"Berlin"}`
	mc := llms.MessageContent{
		Role: llms.ChatMessageTypeAI,
		Parts: []llms.ContentPart{
			llms.ToolCall{
				ID:           "tc_ok",
				Type:         "function",
				FunctionCall: &llms.FunctionCall{Name: "weather", Arguments: validArgs},
			},
		},
	}
	msg := MessageContentToModel(mc, "u")
	parts, err := unmarshalToolCalls(msg.ToolCalls)
	if err != nil {
		t.Fatalf("failed to unmarshal: %v", err)
	}
	tc, ok := parts[0].(llms.ToolCall)
	if !ok {
		t.Fatalf("expected ToolCall part, got %T", parts[0])
	}
	if tc.FunctionCall.Arguments != validArgs {
		t.Fatalf("expected valid args to pass through unchanged, got %q", tc.FunctionCall.Arguments)
	}
}

// --- Cycle 12: ChatMessageToMessageContent full mapping ---

func TestChatMessageToMessageContent(t *testing.T) {
	t.Parallel()

	t.Run("ai_text_only", func(t *testing.T) {
		t.Parallel()
		mc := ChatMessageToMessageContent(llms.AIChatMessage{Content: "hello"})
		if mc.Role != llms.ChatMessageTypeAI {
			t.Fatalf("expected AI role, got %s", mc.Role)
		}
		if len(mc.Parts) != 1 {
			t.Fatalf("expected 1 part, got %d", len(mc.Parts))
		}
		tc, ok := mc.Parts[0].(llms.TextContent)
		if !ok {
			t.Fatalf("expected TextContent, got %T", mc.Parts[0])
		}
		if tc.Text != "hello" {
			t.Fatalf("expected text 'hello', got %q", tc.Text)
		}
	})

	t.Run("ai_with_tool_calls", func(t *testing.T) {
		t.Parallel()
		aiMsg := llms.AIChatMessage{
			Content:          "calling tool",
			ReasoningContent: "reasoning here",
			ToolCalls: []llms.ToolCall{
				{ID: "tc_x", Type: "function", FunctionCall: &llms.FunctionCall{Name: "f", Arguments: "{}"}},
			},
		}
		mc := ChatMessageToMessageContent(aiMsg)
		if mc.Role != llms.ChatMessageTypeAI {
			t.Fatalf("expected AI role, got %s", mc.Role)
		}
		// Parts: [TextContent, ToolCall]
		if len(mc.Parts) != 2 {
			t.Fatalf("expected 2 parts, got %d", len(mc.Parts))
		}
		if _, ok := mc.Parts[0].(llms.TextContent); !ok {
			t.Fatalf("expected first part TextContent, got %T", mc.Parts[0])
		}
		tc, ok := mc.Parts[1].(llms.ToolCall)
		if !ok {
			t.Fatalf("expected second part ToolCall, got %T", mc.Parts[1])
		}
		if tc.ID != "tc_x" {
			t.Fatalf("expected ToolCall ID 'tc_x', got %q", tc.ID)
		}
		if mc.ReasoningContent != "reasoning here" {
			t.Fatalf("expected ReasoningContent preserved, got %q", mc.ReasoningContent)
		}
	})

	t.Run("tool_message", func(t *testing.T) {
		t.Parallel()
		mc := ChatMessageToMessageContent(llms.ToolChatMessage{ID: "tc_99", Content: "result data"})
		if mc.Role != llms.ChatMessageTypeTool {
			t.Fatalf("expected Tool role, got %s", mc.Role)
		}
		if len(mc.Parts) != 1 {
			t.Fatalf("expected 1 part, got %d", len(mc.Parts))
		}
		tcr, ok := mc.Parts[0].(llms.ToolCallResponse)
		if !ok {
			t.Fatalf("expected ToolCallResponse, got %T", mc.Parts[0])
		}
		if tcr.ToolCallID != "tc_99" {
			t.Fatalf("expected ToolCallID 'tc_99', got %q", tcr.ToolCallID)
		}
		if tcr.Content != "result data" {
			t.Fatalf("expected content 'result data', got %q", tcr.Content)
		}
	})

	t.Run("function_message", func(t *testing.T) {
		t.Parallel()
		mc := ChatMessageToMessageContent(llms.FunctionChatMessage{Content: "fn result"})
		if mc.Role != llms.ChatMessageTypeFunction {
			t.Fatalf("expected Function role, got %s", mc.Role)
		}
		if len(mc.Parts) != 1 {
			t.Fatalf("expected 1 part, got %d", len(mc.Parts))
		}
		tcr, ok := mc.Parts[0].(llms.ToolCallResponse)
		if !ok {
			t.Fatalf("expected ToolCallResponse, got %T", mc.Parts[0])
		}
		if tcr.ToolCallID == "" {
			t.Fatal("expected non-empty generated hex ID")
		}
		if tcr.Content != "fn result" {
			t.Fatalf("expected content 'fn result', got %q", tcr.Content)
		}
	})

	t.Run("generic_default", func(t *testing.T) {
		t.Parallel()
		mc := ChatMessageToMessageContent(llms.GenericChatMessage{Content: "generic text", Role: "custom"})
		if mc.Role != llms.ChatMessageTypeGeneric {
			t.Fatalf("expected Generic role, got %s", mc.Role)
		}
		if len(mc.Parts) != 1 {
			t.Fatalf("expected 1 part, got %d", len(mc.Parts))
		}
		tc, ok := mc.Parts[0].(llms.TextContent)
		if !ok {
			t.Fatalf("expected TextContent, got %T", mc.Parts[0])
		}
		if tc.Text != "generic text" {
			t.Fatalf("expected 'generic text', got %q", tc.Text)
		}
	})
}

// --- Cycle 13: Batch and plural wrappers ---

func TestModelToChatMessageBatch(t *testing.T) {
	t.Parallel()
	msgs := []*models.Message{
		{Role: "user", Text: "first", Username: "u1"},
		{Role: "assistant", Text: "second"},
		{Role: "system", Text: "third"},
	}
	result := ModelToChatMessageBatch(msgs, "Bot")
	if len(result) != 3 {
		t.Fatalf("expected 3 messages, got %d", len(result))
	}
	// user -> GenericChatMessage with Role "user"
	gcm, ok := result[0].(llms.GenericChatMessage)
	if !ok || gcm.Role != "user" {
		t.Fatalf("expected first GenericChatMessage with Role 'user', got %T (role=%q)", result[0], gcm.Role)
	}
	// assistant -> AIChatMessage
	if _, ok := result[1].(llms.AIChatMessage); !ok {
		t.Fatalf("expected second AIChatMessage, got %T", result[1])
	}
	// system -> GenericChatMessage with Role "system"
	gcm, ok = result[2].(llms.GenericChatMessage)
	if !ok || gcm.Role != "system" {
		t.Fatalf("expected third GenericChatMessage with Role 'system', got %T (role=%q)", result[2], gcm.Role)
	}
}

func TestChatMessagesToMessageContents(t *testing.T) {
	t.Parallel()
	msgs := []llms.ChatMessage{
		llms.AIChatMessage{Content: "a"},
		llms.AIChatMessage{Content: "b"},
	}
	result := ChatMessagesToMessageContents(msgs)
	if len(result) != 2 {
		t.Fatalf("expected 2 contents, got %d", len(result))
	}
}

// --- Regression Lock 2: round-trip ToolCall pairing end-to-end ---

func TestRoundTrip_ToolCallPairing(t *testing.T) {
	t.Parallel()
	factory := factories.NewMessageFactory()

	assistantMsg := factory.CreateAssistantToolCallMessage(
		"let me check the weather",
		[]llms.ToolCall{
			{
				ID:           "tc_1",
				Type:         "function",
				FunctionCall: &llms.FunctionCall{Name: "get_weather", Arguments: `{"city":"Berlin"}`},
			},
		},
		"",
	)
	toolMsg := factory.CreateToolResponseMessage("tc_1", "get_weather", "sunny, 22C")

	msgs := []*models.Message{assistantMsg, toolMsg}

	// Model -> ChatMessage
	chatMsgs := ModelToChatMessageBatch(msgs, "Alice")
	if len(chatMsgs) != 2 {
		t.Fatalf("expected 2 chat messages, got %d", len(chatMsgs))
	}

	// ChatMessage -> MessageContent
	contents := ChatMessagesToMessageContents(chatMsgs)
	if len(contents) != 2 {
		t.Fatalf("expected 2 message contents, got %d", len(contents))
	}

	// (a) AI MessageContent Parts contain a ToolCall with ID "tc_1".
	var foundToolCall bool
	for _, part := range contents[0].Parts {
		if tc, ok := part.(llms.ToolCall); ok && tc.ID == "tc_1" {
			foundToolCall = true
			break
		}
	}
	if !foundToolCall {
		t.Fatal("expected AI message to contain ToolCall with ID 'tc_1'")
	}

	// (b) Tool MessageContent Parts contain a ToolCallResponse with ToolCallID "tc_1".
	var foundResponse bool
	for _, part := range contents[1].Parts {
		if tcr, ok := part.(llms.ToolCallResponse); ok && tcr.ToolCallID == "tc_1" {
			foundResponse = true
			break
		}
	}
	if !foundResponse {
		t.Fatal("expected tool message to contain ToolCallResponse with ToolCallID 'tc_1'")
	}

	// (c) Pairing order: AI message precedes tool message.
	if contents[0].Role != llms.ChatMessageTypeAI {
		t.Fatalf("expected first content to be AI, got %s", contents[0].Role)
	}
	if contents[1].Role != llms.ChatMessageTypeTool {
		t.Fatalf("expected second content to be Tool, got %s", contents[1].Role)
	}
}
