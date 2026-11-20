package aletheia

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/stretchr/testify/assert"
)

// TestWithAletheiaScope_OverridesInheritedMain: the verification loop's
// boundary overwrites the main-conversation scope the outer aletheia_solve
// call arrived with.
func TestWithAletheiaScope_OverridesInheritedMain(t *testing.T) {
	mainCtx := requeststate.WithToolScope(t.Context(), requeststate.ScopeMain)
	scope, ok := requeststate.ToolScopeFromContext(withAletheiaScope(mainCtx))
	assert.True(t, ok)
	assert.Equal(t, requeststate.ScopeSubagentLeaf, scope)
}

// TestWithAletheiaScope_MarksBareContext: a caller without any scope marker
// still gets an explicit nested-surface marker, so presence checks stay
// meaningful.
func TestWithAletheiaScope_MarksBareContext(t *testing.T) {
	scope, ok := requeststate.ToolScopeFromContext(withAletheiaScope(t.Context()))
	assert.True(t, ok)
	assert.Equal(t, requeststate.ScopeSubagentLeaf, scope)
}

// TestWrapContext_SetsNoToolScope: the request-ID wrapper stays scope-free;
// scope annotations live only at execution-boundary sites.
func TestWrapContext_SetsNoToolScope(t *testing.T) {
	wrapped, _ := WrapContext(t.Context(), 1)
	_, ok := requeststate.ToolScopeFromContext(wrapped)
	if ok {
		t.Fatal("WrapContext must not set a tool scope")
	}
}
