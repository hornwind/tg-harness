package dreaming

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/messagestorage"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/require"
)

func TestTailProjectionPreservesVisibleContext(t *testing.T) {
	row := models.Message{Role: "user", Text: "weather", ReplyContext: "Paris trip", RelatedMsg: "related", Username: "ann", Timestamp: "time", Instructions: "PRIVATE_INSTRUCTION", ReasoningContent: "PRIVATE_REASONING"}
	text, err := renderTail([]*models.Message{&row})
	require.NoError(t, err)
	for _, value := range []string{"weather", "Paris trip", "related", "ann", "time"} {
		require.Contains(t, text, value)
	}
	require.NotContains(t, text, "PRIVATE_")
}

func TestTailProjectionRejectsUnsupportedRecords(t *testing.T) {
	row, err := messagestorage.Decode([]byte(`{"v":1,"role":"assistant","data":{"origin":{"api":"anthropic_messages","backend":"foreign","model":"model"},"items":[{"type":"text","text":"hi"}]}}`))
	require.NoError(t, err)
	text, err := renderTail([]*models.Message{&row})
	require.ErrorIs(t, err, messagestorage.ErrUnsupportedProjection)
	require.Empty(t, text)
}

func TestTailProjectionRejectsIncompleteToolGroup(t *testing.T) {
	row := models.Message{Role: "tool", ToolCalls: []byte(`[{"type":"tool_response","tool_response":{"tool_call_id":"orphan","name":"f","content":"fact"}}]`)}
	text, err := renderTail([]*models.Message{&row})
	require.ErrorIs(t, err, messagestorage.ErrInvalidRecord)
	require.Empty(t, text)
}
