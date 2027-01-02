package delegatetask

import (
	"context"
	"testing"
	"time"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestChildContextInheritsDepthAndCancellation(t *testing.T) {
	root, cancel := context.WithTimeout(t.Context(), time.Minute)
	defer cancel()
	require.Zero(t, depth(root))
	_, err := childContext(root, 0)
	require.Error(t, err)

	parent, err := childContext(root, 2)
	require.NoError(t, err)
	require.Equal(t, 1, depth(parent))
	_, err = childContext(parent, 1)
	require.Error(t, err)

	first, err := childContext(parent, 2)
	require.NoError(t, err)
	second, err := childContext(parent, 2)
	require.NoError(t, err)
	assert.Equal(t, 2, depth(first))
	assert.Equal(t, 2, depth(second))
	assert.Equal(t, 1, depth(parent))
	assert.Zero(t, depth(root))
	_, err = childContext(first, 2)
	require.ErrorContains(t, err, "continue locally")

	rootDeadline, ok := root.Deadline()
	require.True(t, ok)
	childDeadline, ok := second.Deadline()
	require.True(t, ok)
	assert.Equal(t, rootDeadline, childDeadline)

	cancel()
	assert.ErrorIs(t, first.Err(), context.Canceled)
	assert.ErrorIs(t, second.Err(), context.Canceled)
}
