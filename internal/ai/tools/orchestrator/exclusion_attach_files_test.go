package orchestrator

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

// TestOrchestratorExcludedTools_ContainsAttachFiles verifies the session
// toolset filters out attach_files: a session carries its own request ID and
// its delivery path never drains attachment state, so an attachment made
// inside a session would be dropped right after a success confirmation.
func TestOrchestratorExcludedTools_ContainsAttachFiles(t *testing.T) {
	assert.Contains(t, orchestratorExcludedTools, "attach_files")
}
