package toolprovider

import (
	"context"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// TestWikiProviderBindsWikiScope pins the wiki surface binding: tools the
// wiki agents invoke execute with the wiki scope, overwriting whatever scope
// the calling context carried.
func TestWikiProviderBindsWikiScope(t *testing.T) {
	toolName := "test_toolprovider_scope_tool"

	var gotScope requeststate.ToolScope
	var gotOK bool
	registry := tools.GetLangChainToolRegistry()
	if err := registry.RegisterTool(&mockLangChainTool{
		name:        toolName,
		description: "test",
		callFunc: func(ctx context.Context, input string) (string, error) {
			gotScope, gotOK = requeststate.ToolScopeFromContext(ctx)
			return `{"result":"ok"}`, nil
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
			Arguments: "{}",
		},
	}

	t.Run("plain context gets the wiki scope", func(t *testing.T) {
		if _, err := provider.ProcessToolCall(t.Context(), tc); err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !gotOK {
			t.Fatal("expected the wiki scope marker to be present")
		}
		if gotScope != requeststate.ScopeWiki {
			t.Errorf("expected scope %v, got %v", requeststate.ScopeWiki, gotScope)
		}
	})

	t.Run("caller scope is overwritten", func(t *testing.T) {
		ctx := requeststate.WithToolScope(t.Context(), requeststate.ScopeMain)
		if _, err := provider.ProcessToolCall(ctx, tc); err != nil {
			t.Fatalf("unexpected error: %v", err)
		}
		if !gotOK {
			t.Fatal("expected the wiki scope marker to be present")
		}
		if gotScope != requeststate.ScopeWiki {
			t.Errorf("expected scope %v, got %v", requeststate.ScopeWiki, gotScope)
		}
	})
}
