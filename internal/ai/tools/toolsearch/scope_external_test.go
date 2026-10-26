package toolsearch_test

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/internal/wiki/toolprovider"
	"github.com/stretchr/testify/assert"
)

// The wiki exclusion basis is a local mirror of
// toolprovider.DefaultExcludedTools (the toolsearch package cannot import
// toolprovider: toolprovider imports the tools package, which imports
// toolsearch). Running in the external test package makes the import legal;
// this pin fails whenever either list drifts.
func TestWikiMirrorMatchesToolprovider(t *testing.T) {
	assert.Equal(t, toolprovider.DefaultExcludedTools, toolsearch.ScopeExclusions(requeststate.ScopeWiki, nil))
}
