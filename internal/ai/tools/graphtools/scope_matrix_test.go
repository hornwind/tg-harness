package graphtools

import (
	"context"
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
			t.Run("dreaming scope with trusted chat passes", func(t *testing.T) {
				ctx := requeststate.WithToolScope(mainScopeCtx(t, chatID), requeststate.ScopeDreaming)
				scope, err := requireMainScope(ctx, name)
				require.NoError(t, err)
				assert.Equal(t, chatID, scope.chatID)
				assert.Equal(t, "123456789", scope.group)
			})
			t.Run("dreaming scope with zero chat refuses", func(t *testing.T) {
				ctx := requeststate.WithToolScope(mainScopeCtx(t, 0), requeststate.ScopeDreaming)
				_, err := requireMainScope(ctx, name)
				require.Error(t, err)
				assert.Contains(t, err.Error(), fmt.Sprintf("%s rejected", name))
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

// TestGraphToolsScopeMatrix_DelegatedGrant extends the matrix with the
// graph-tools grant: for every canonical graph-tool name, a delegated scope
// (subagent leaf or orchestrator) that holds the grant passes with the same
// canonical group as main, while the grant never rescues a zero chat, a
// scope that is never delegated (cron, wiki), a missing scope marker, or a
// scope stamped after the grant.
func TestGraphToolsScopeMatrix_DelegatedGrant(t *testing.T) {
	const chatID int64 = 123456789
	delegated := []requeststate.ToolScope{requeststate.ScopeSubagentLeaf, requeststate.ScopeOrchestrator}
	refuses := func(t *testing.T, name string, ctx context.Context) {
		t.Helper()
		_, err := requireMainScope(ctx, name)
		require.Error(t, err)
		assert.Contains(t, err.Error(), fmt.Sprintf("%s rejected", name))
	}
	for _, name := range ToolNames() {
		t.Run(name, func(t *testing.T) {
			for _, scope := range delegated {
				t.Run(fmt.Sprintf("%s scope with grant passes", scopeLabel(scope)), func(t *testing.T) {
					got, err := requireMainScope(grantedScopeCtx(t, chatID, scope), name)
					require.NoError(t, err)
					assert.Equal(t, chatID, got.chatID)
					assert.Equal(t, "123456789", got.group)
				})
				t.Run(fmt.Sprintf("%s scope with grant and zero chat refuses", scopeLabel(scope)), func(t *testing.T) {
					refuses(t, name, grantedScopeCtx(t, 0, scope))
				})
			}
			for _, granted := range delegated {
				for _, reStamp := range delegated {
					t.Run(fmt.Sprintf("grant on %s then %s re-stamp refuses", scopeLabel(granted), scopeLabel(reStamp)), func(t *testing.T) {
						refuses(t, name, requeststate.WithToolScope(grantedScopeCtx(t, chatID, granted), reStamp))
					})
				}
			}
			for _, scope := range []requeststate.ToolScope{requeststate.ScopeCron, requeststate.ScopeWiki} {
				t.Run(fmt.Sprintf("%s scope with grant refuses", scopeLabel(scope)), func(t *testing.T) {
					refuses(t, name, grantedScopeCtx(t, chatID, scope))
				})
			}
			t.Run("absent scope marker with grant refuses", func(t *testing.T) {
				ctx := requeststate.WithGraphToolsGrant(requeststate.SetRequestIDInContext(t.Context(), requeststate.GenerateRequestID(chatID)))
				refuses(t, name, ctx)
			})
		})
	}
}

// TestGuardAcceptsScopeDreamingTrustedChat pins the dreaming admission
// across every graph tool: the dreaming scope with a trusted nonzero chat
// minted into the request ID derives the same canonical group as main.
func TestGuardAcceptsScopeDreamingTrustedChat(t *testing.T) {
	const chatID int64 = 123456789
	for _, name := range ToolNames() {
		t.Run(name, func(t *testing.T) {
			ctx := requeststate.WithToolScope(mainScopeCtx(t, chatID), requeststate.ScopeDreaming)
			scope, err := requireMainScope(ctx, name)
			require.NoError(t, err)
			assert.Equal(t, chatID, scope.chatID)
			assert.Equal(t, "123456789", scope.group)
		})
	}
}

// TestGuardRefusesMissingZeroCrossChatDreaming pins the dreaming refusal
// edges: a missing scope marker, a zero trusted chat, and any attempt to
// redirect the trusted group away from the minted request ID.
func TestGuardRefusesMissingZeroCrossChatDreaming(t *testing.T) {
	const chatID int64 = 987654321

	t.Run("missing scope marker refuses", func(t *testing.T) {
		ctx := requeststate.SetRequestIDInContext(t.Context(), requeststate.GenerateRequestID(chatID))
		_, err := requireMainScope(ctx, "add_memory")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "add_memory rejected")
	})

	t.Run("zero chat refuses", func(t *testing.T) {
		ctx := requeststate.WithToolScope(mainScopeCtx(t, 0), requeststate.ScopeDreaming)
		_, err := requireMainScope(ctx, "add_memory")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "add_memory rejected")
	})

	t.Run("cross-chat arguments cannot redirect the trusted group", func(t *testing.T) {
		ctx := requeststate.WithToolScope(mainScopeCtx(t, chatID), requeststate.ScopeDreaming)
		scope, err := requireMainScope(ctx, "search_nodes")
		require.NoError(t, err)
		assert.Equal(t, "987654321", scope.group)

		// The group is host-derived only: the search_nodes argument parser
		// rejects a forged group key, so a foreign group supplied by the
		// model never reaches the graph layer.
		forged := fmt.Sprintf(`{"query":"x","group":"%d"}`, chatID+1)
		_, reason := parseSearchArgs(forged, testLimits())
		assert.NotEmpty(t, reason, "a model-supplied group key must be rejected")
	})

	t.Run("wrong-scope refusal message names the permitted surfaces", func(t *testing.T) {
		ctx := requeststate.WithToolScope(mainScopeCtx(t, chatID), requeststate.ScopeWiki)
		_, err := requireMainScope(ctx, "search_nodes")
		require.Error(t, err)
		assert.Contains(t, err.Error(), "dreaming maintenance pass")
	})

	t.Run("scope label names the dreaming surface", func(t *testing.T) {
		assert.Equal(t, "dreaming", scopeLabel(requeststate.ScopeDreaming))
	})
}
