package tools

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/requeststate"
	"github.com/hornwind/tg-harness/internal/ai/tools/attachfiles"
	"github.com/hornwind/tg-harness/internal/ai/tools/parallel"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestRegistry_AttachFilesRegistration verifies the attach_files tool
// registers under its exported name. A nil allowed-dirs list is safe here:
// the constructor falls back to ./images, and a missing directory only
// drops entries with warnings, never an error.
func TestRegistry_AttachFilesRegistration(t *testing.T) {
	registry := NewLangChainToolRegistry()
	tool := attachfiles.NewAttachFilesTool(nil, requeststate.NewDefaultRequestStateManager())
	require.NoError(t, registry.RegisterTool(tool))

	found, err := registry.GetTool("attach_files")
	require.NoError(t, err)
	assert.Equal(t, "attach_files", found.Name())
}

// TestAttachFiles_NotInParallelSubstrings guards against attach_files ever
// landing in the parallel-dispatch list: its calls must stay inline in the
// tool loop so attachment state settles before the response is built.
func TestAttachFiles_NotInParallelSubstrings(t *testing.T) {
	assert.NotContains(t, parallel.Substrings, "attach_files")
}
