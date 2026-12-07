package bboltstor_test

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/tools/toolsearch"
	"github.com/hornwind/tg-harness/internal/repository/bboltstor"
	"github.com/stretchr/testify/assert"
)

func TestIsReservedApplicationRoot(t *testing.T) {
	t.Run("application cache root is reserved", func(t *testing.T) {
		assert.True(t, bboltstor.IsReservedApplicationRoot(toolsearch.ToolSummariesBucket))
		assert.True(t, bboltstor.IsReservedApplicationRoot("sticker_captions"))
	})

	t.Run("chat roots and legacy names are not reserved", func(t *testing.T) {
		assert.False(t, bboltstor.IsReservedApplicationRoot("123456789"))
		assert.False(t, bboltstor.IsReservedApplicationRoot("contexts"))
		assert.False(t, bboltstor.IsReservedApplicationRoot(""))
	})
}
