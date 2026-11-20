package graphtools

import (
	"encoding/json"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// TestFixedShapeResultsUnderCodecFloor pins the three fixed-response tools
// against the shared budget floor. Their success outputs are constants
// (one uuid and a note, one count for each deletion), so a size check
// against the floor here is the whole guarantee they need: the codec
// cannot encode their shapes itself without importing this package.
func TestFixedShapeResultsUnderCodecFloor(t *testing.T) {
	floor := envelope.MinBudgetBytes(60)

	t.Run("add_memory accepted document", func(t *testing.T) {
		doc, err := json.Marshal(map[string]any{
			"accepted": true,
			"uuid":     "123e4567-e89b-12d3-a456-426614174001",
			"note":     noteAcceptedNoVisibility,
		})
		require.NoError(t, err)
		assert.Less(t, len(doc), floor)
	})

	t.Run("delete_entity_edge count document", func(t *testing.T) {
		for _, deleted := range []int{0, 1} {
			doc, err := json.Marshal(deleteEntityEdgeEnvelope{Deleted: deleted})
			require.NoError(t, err)
			assert.Less(t, len(doc), floor, "deleted=%d", deleted)
		}
	})

	t.Run("delete_entity_node count document", func(t *testing.T) {
		for _, deleted := range []int{0, 1} {
			doc, err := json.Marshal(deleteEntityNodeEnvelope{Deleted: deleted})
			require.NoError(t, err)
			assert.Less(t, len(doc), floor, "deleted=%d", deleted)
		}
	})
}
