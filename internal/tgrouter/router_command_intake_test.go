package tgrouter

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
)

// fakeCtx (vision_intake_test.go) embeds tele.Context and only overrides
// Message/Chat/Accept. The handler reads the payload from the tele.Message
// itself (tgMsg.Payload), which telebot's cmdRx extraction populates in
// production — so the test sets Payload directly on the message literal.
func TestCommandIntake_BuildsCarriage(t *testing.T) {
	o, cap := newIntakeRouterCapture(t, nil) // capture-only queue via sendFunc seam

	c := &fakeCtx{
		msg: &tele.Message{
			ID:      42,
			Sender:  &tele.User{Username: "alice"},
			Payload: "extra words",
		},
		chat: &tele.Chat{ID: 99, Type: tele.ChatPrivate},
	}

	err := o.commandIntakeHandler(t.Context(), c, "compact")
	require.NoError(t, err)

	require.NotNil(t, cap.last)
	assert.Equal(t, models.MsgTypeCommand, cap.last.MsgType)
	assert.Equal(t, int64(99), cap.last.ChatID)
	assert.Equal(t, 0, cap.last.ReplyTo)
	require.NotNil(t, cap.last.Msg)
	assert.Equal(t, "compact", cap.last.Msg.Text)             // slash-less name
	assert.Equal(t, "extra words", cap.last.Msg.Instructions) // raw payload
	assert.Equal(t, "alice", cap.last.Msg.Username)
	assert.Equal(t, "user", cap.last.Msg.Role)
	assert.NotEmpty(t, cap.last.Msg.Timestamp) // addTimestamp=true
}

func TestCommandIntake_NilMessage_NoEnqueue(t *testing.T) {
	o, cap := newIntakeRouterCapture(t, nil)
	c := &fakeCtx{}
	require.NoError(t, o.commandIntakeHandler(t.Context(), c, "compact"))
	assert.Nil(t, cap.last)
}
