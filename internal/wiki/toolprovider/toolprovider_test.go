package toolprovider

import (
	"context"
	"slices"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"

	"github.com/hornwind/tg-harness/internal/ai/tools"
)

type mockLangChainTool struct {
	name        string
	description string
	callFunc    func(ctx context.Context, input string) (string, error)
}

func (m *mockLangChainTool) Name() string        { return m.name }
func (m *mockLangChainTool) Description() string { return m.description }
func (m *mockLangChainTool) Call(ctx context.Context, input string) (string, error) {
	if m.callFunc != nil {
		return m.callFunc(ctx, input)
	}
	return "mock result", nil
}
func (m *mockLangChainTool) GetOpenAISchema() llms.Tool {
	return llms.Tool{
		Type: "function",
		Function: &llms.FunctionDefinition{
			Name:        m.name,
			Description: m.description,
			Parameters: map[string]any{
				"type":       "object",
				"properties": map[string]any{},
				"required":   []string{},
			},
		},
	}
}
func (m *mockLangChainTool) ValidateParameters(params map[string]any) error { return nil }
func (m *mockLangChainTool) HasRequestScopedState() bool                    { return false }

func TestRegistryProvider_GetFilteredToolSchemas_ExcludesTools(t *testing.T) {
	provider := &RegistryProvider{}
	result := provider.GetFilteredToolSchemas("delegate_task", "aletheia_solve")

	for _, tool := range result {
		if tool.Function != nil {
			name := tool.Function.Name
			if name == "delegate_task" || name == "aletheia_solve" {
				t.Errorf("filtered result contains excluded tool %q", name)
			}
		}
	}
}

// TestDefaultExcludedTools_ContainsControlTools pins the containment matrix:
// wiki agent sessions must exclude all four control tools so a wiki agent
// cannot spawn subagents or stop an orchestration.
func TestDefaultExcludedTools_ContainsControlTools(t *testing.T) {
	for _, name := range []string{"delegate_task", "agent", "orchestrator_status", "orchestrator_stop"} {
		if !slices.Contains(DefaultExcludedTools, name) {
			t.Errorf("DefaultExcludedTools must contain %q", name)
		}
	}
	if slices.Contains(DefaultExcludedTools, "Agent") {
		t.Error("DefaultExcludedTools must not contain the legacy \"Agent\" name")
	}
}

func TestRegistryProvider_GetFilteredToolSchemas_EmptyExclude(t *testing.T) {
	provider := &RegistryProvider{}
	// Just verify no panic; registry may be empty in test env.
	_ = provider.GetFilteredToolSchemas()
}

func TestRegistryProvider_ProcessToolCall_Delegates(t *testing.T) {
	registry := tools.GetLangChainToolRegistry()
	toolName := "test_toolprovider_delegates_tool"
	if err := registry.RegisterTool(&mockLangChainTool{
		name:        toolName,
		description: "test",
		callFunc: func(ctx context.Context, input string) (string, error) {
			return `{"result":"delegated"}`, nil
		},
	}); err != nil {
		t.Fatalf("failed to register tool: %v", err)
	}
	defer func() {
		if err := registry.RemoveTool(toolName); err != nil {
			t.Errorf("failed to remove tool: %v", err)
		}
	}()

	provider := &RegistryProvider{}
	tc := llms.ToolCall{
		FunctionCall: &llms.FunctionCall{
			Name:      toolName,
			Arguments: `{"q":"hello"}`,
		},
	}

	result, err := provider.ProcessToolCall(t.Context(), tc)
	if err != nil {
		t.Fatalf("unexpected error: %v", err)
	}
	if result == nil {
		t.Fatal("expected non-nil result")
	}
}

func TestRegistryProvider_ProcessToolCall_ToolNotFound(t *testing.T) {
	provider := &RegistryProvider{}
	tc := llms.ToolCall{
		FunctionCall: &llms.FunctionCall{
			Name:      "nonexistent_tool_xyz",
			Arguments: "{}",
		},
	}

	_, err := provider.ProcessToolCall(t.Context(), tc)
	if err == nil {
		t.Fatal("expected error for nonexistent tool")
	}
	if !strings.Contains(err.Error(), "nonexistent_tool_xyz") {
		t.Errorf("error should contain tool name, got: %v", err)
	}
	if !strings.Contains(err.Error(), "wiki tool provider:") {
		t.Errorf("error should contain provider prefix, got: %v", err)
	}
}

func TestRegistryProvider_Singleton(t *testing.T) {
	p1 := RegistryProviderInst
	p2 := RegistryProviderInst
	if p1 != p2 {
		t.Fatal("RegistryProviderInst should be the same instance")
	}
}

// TestDefaultExcludedTools_ContainsTaskTools pins the wiki surface filter:
// wiki agent sessions must not see the shared chat task list, so all four
// task tool names are excluded.
func TestDefaultExcludedTools_ContainsTaskTools(t *testing.T) {
	for _, name := range []string{"TaskCreate", "TaskGet", "TaskList", "TaskUpdate"} {
		if !slices.Contains(DefaultExcludedTools, name) {
			t.Errorf("DefaultExcludedTools must contain %q", name)
		}
	}
}

// TestDefaultExcludedTools_ContainsImageGeneration pins the wiki compiler
// boundary: a wiki agent must never see the billed image-generation tool.
func TestDefaultExcludedTools_ContainsImageGeneration(t *testing.T) {
	if !slices.Contains(DefaultExcludedTools, "image_generation") {
		t.Error("DefaultExcludedTools must contain \"image_generation\"")
	}
}
