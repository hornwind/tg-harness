package graphtools

import (
	"fmt"
	"testing"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
)

// TestGraphToolsScopeMatrix crosses every canonical graph-tool name with
// the guard's execution-scope outcomes: only an explicitly present main
// scope plus a trusted nonzero chat ID passes, and every other marker
// combination refuses with an error naming the tool, so no name can reach
// a memory seam from a non-main surface.
func TestGraphToolsScopeMatrix(t *testing.T) {
	const chatID int64 = 123456789
	for _, name := range ToolNames() {
		t.Run(name, func(t *testing.T) {
			t.Run("main scope with trusted chat passes", func(t *testing.T) {
				scope, err := requireMainScope(mainScopeCtx(t, chatID), name)
				require.NoError(t, err)
				assert.Equal(t, chatID, scope.chatID)
				assert.Equal(t, "123456789", scope.group)
			})
			t.Run("absent scope marker refuses", func(t *testing.T) {
				ctx := requeststate.SetRequestIDInContext(t.Context(), requeststate.GenerateRequestID(chatID))
				_, err := requireMainScope(ctx, name)
				require.Error(t, err)
				assert.Contains(t, err.Error(), fmt.Sprintf("%s rejected", name))
			})
			t.Run("main scope with zero chat refuses", func(t *testing.T) {
				_, err := requireMainScope(mainScopeCtx(t, 0), name)
				require.Error(t, err)
				assert.Contains(t, err.Error(), fmt.Sprintf("%s rejected", name))
			})
			for _, scope := range []requeststate.ToolScope{
				requeststate.ScopeSubagentLeaf,
				requeststate.ScopeOrchestrator,
				requeststate.ScopeCron,
				requeststate.ScopeWiki,
			} {
				t.Run(fmt.Sprintf("%s scope refuses", scopeLabel(scope)), func(t *testing.T) {
					ctx := requeststate.WithToolScope(mainScopeCtx(t, chatID), scope)
					_, err := requireMainScope(ctx, name)
					require.Error(t, err)
					assert.Contains(t, err.Error(), fmt.Sprintf("%s rejected", name))
				})
			}
		})
	}
}
