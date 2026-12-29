package toolsearch

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/stretchr/testify/assert"
)

// dreamingFixtureSet builds a FINAL set holding exactly the given names so
// the dreaming exclusion case can be exercised against a controlled corpus.
func dreamingFixtureSet(names ...string) *DeferredSet {
	final := make(map[string]struct{}, len(names))
	for _, name := range names {
		final[name] = struct{}{}
	}
	return &DeferredSet{final: final}
}

// unhandledScope is a scope value no ScopeExclusions case matches. It
// reproduces what a dreaming request would hit if the explicit case were
// absent: the silent nil default that leaves every deferred tool eligible.
const unhandledScope = requeststate.ToolScope(200)

// TestScopeDreamingExcludesMCPActiveSetPresentVsAbsent pins that the
// explicit dreaming case excludes the live deferred corpus while the
// case-absent behavior (an unhandled scope value) does not. The fixture is
// published with SetActive first: ScopeExclusions reads the process-wide
// active set, so without a fixture both arms read nil and prove nothing.
func TestScopeDreamingExcludesMCPActiveSetPresentVsAbsent(t *testing.T) {
	t.Cleanup(func() { SetActive(nil) })
	set := dreamingFixtureSet("mcp_fs_search", "mcp_dreaming_fixture")
	SetActive(set)

	// Case present: exactly the fixture corpus is excluded, so its members
	// are ineligible on the dreaming scope.
	assert.Equal(t, []string{"mcp_dreaming_fixture", "mcp_fs_search"},
		ScopeExclusions(requeststate.ScopeDreaming, nil))
	assert.False(t, set.IsEligible("mcp_dreaming_fixture", requeststate.ScopeDreaming))

	// Control arm: the unhandled scope falls to the silent nil default and
	// the same deferred tool stays eligible.
	assert.Nil(t, ScopeExclusions(unhandledScope, nil))
	assert.True(t, set.IsEligible("mcp_dreaming_fixture", unhandledScope))

	// Main keeps no exclusions even with a corpus published — the premise
	// the dreaming derivation relies on when it reads Eligible(ScopeMain)
	// as the complete deferred corpus.
	assert.Nil(t, ScopeExclusions(requeststate.ScopeMain, nil))
}

// TestScopeDreamingExclusionDynamicNotStaticLiteral pins that the dreaming
// exclusion is derived from the live active set rather than a hand-copied
// mcp_* literal: the same scope value yields different exclusions under
// different published corpora, and a disabled feature excludes nothing.
func TestScopeDreamingExclusionDynamicNotStaticLiteral(t *testing.T) {
	t.Cleanup(func() { SetActive(nil) })

	SetActive(dreamingFixtureSet("mcp_a_one", "mcp_b_two"))
	assert.Equal(t, []string{"mcp_a_one", "mcp_b_two"},
		ScopeExclusions(requeststate.ScopeDreaming, nil))

	SetActive(dreamingFixtureSet("mcp_c_three"))
	assert.Equal(t, []string{"mcp_c_three"},
		ScopeExclusions(requeststate.ScopeDreaming, nil))

	SetActive(nil)
	assert.Nil(t, ActiveSet())
	assert.Nil(t, ScopeExclusions(requeststate.ScopeDreaming, nil))
}

// TestScopeDreamingExcludesActiveNativeShellNames pins that dreaming's
// dynamic derivation naturally excludes native shell tools whenever they are
// part of the active deferred corpus.
func TestScopeDreamingExcludesActiveNativeShellNames(t *testing.T) {
	t.Cleanup(func() { SetActive(nil) })
	set := dreamingFixtureSet("execute_command", "shell_info")
	SetActive(set)

	assert.Equal(t, []string{"execute_command", "shell_info"},
		ScopeExclusions(requeststate.ScopeDreaming, nil))
	assert.False(t, set.IsEligible("execute_command", requeststate.ScopeDreaming))
	assert.False(t, set.IsEligible("shell_info", requeststate.ScopeDreaming))
}
