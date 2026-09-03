package tgrouter

import (
	"context"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
)

// Reproduces the production "telebot: unsupported endpoint" error: the
// mention path passed the handler's error return value to Bot.Trigger as an
// endpoint, but Trigger only accepts string endpoints and button pointers.
// The mention carriage was still enqueued (the handler ran as the argument),
// so the only visible symptom was the spurious error log per mention.
func TestAIStoreHandler_Mention_NoUnsupportedEndpointError(t *testing.T) {
	o, cap := newBotRouterCapture(t, nil, "mybot", "MyBot")

	const mention = "@mybot"
	c := &fakeCtx{
		msg: &tele.Message{
			ID:       100,
			Text:     mention + " hello",
			Entities: []tele.MessageEntity{mentionEntity(0, len(mention))},
			Sender:   &tele.User{Username: "alice"},
		},
		chat: &tele.Chat{ID: 42, Type: tele.ChatSuperGroup},
	}

	err := o.aiStoreHandler(context.Background(), c)
	require.NoError(t, err)

	require.NotNil(t, cap.last)
	assert.Equal(t, models.MsgTypeMention, cap.last.MsgType)
	assert.Contains(t, cap.last.Msg.Text, "MyBot hello")
	assert.NotContains(t, cap.last.Msg.Text, mention)
}
