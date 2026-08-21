package requeststate

import (
	"testing"

	"github.com/stretchr/testify/assert"
)

func TestGetSharedManager_SameInstanceAndWriteThrough(t *testing.T) {
	a := GetSharedManager()
	b := GetSharedManager()
	assert.Same(t, a, b)

	// writer side (stand-in for the tool)
	err := a.SetState("req_shared_1", "attach_files", []string{"/tmp/x"})
	assert.NoError(t, err)
	t.Cleanup(func() { _ = a.CleanupRequest("req_shared_1") })

	// reader side (stand-in for msghandler)
	got, ok := b.GetState("req_shared_1", "attach_files")
	assert.True(t, ok)
	assert.Equal(t, []string{"/tmp/x"}, got)
}
