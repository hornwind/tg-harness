package tgrouter

import (
	"context"
	"fmt"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
)

// Dispatch fixtures: the allow-listed human sender, a private and a group
// chat, and the reply targets. The bot identity (fakeBotID/fakeBotUsername)
// comes from the fake API's getMe.
const (
	allowedUserID int64 = 111
	privateChatID int64 = 111
	groupChatID   int64 = -100200
)

func dispatchUser(id int64, username string) *tele.User {
	return &tele.User{ID: id, Username: username}
}

// botReplyMsg is a message originally sent by the bot itself.
func botReplyMsg() *tele.Message {
	return &tele.Message{
		ID:     49,
		Text:   "bot said",
		Sender: dispatchUser(fakeBotID, fakeBotUsername),
	}
}

// newDispatchRouter builds a real bot (poller never started) against the
// fake API with the production handlers registered, an allow-listed
// sender/chat, and a capture queue. Updates are driven via ProcessUpdate.
func newDispatchRouter(t *testing.T) (*routerOptions, *tele.Bot, *albumCapture) {
	t.Helper()
	srv := newFakeBotAPIServer(t)
	bot, err := tele.NewBot(tele.Settings{
		URL:         srv.URL,
		Token:       "test",
		Synchronous: true,
	})
	require.NoError(t, err)

	cap := &albumCapture{}
	qi := &QueueIntegration{
		sendFunc: func(_ context.Context, c *models.Carriage) error {
			cap.record(c)
			return nil
		},
	}
	o := &routerOptions{
		Bot:              bot,
		queueIntegration: qi,
		allowUserMap:     map[int64]struct{}{allowedUserID: {}},
		allowChatMap:     map[int64]struct{}{groupChatID: {}},
	}
	o.registerHandlers(t.Context())
	return o, bot, cap
}

// TestProcessUpdate_ReplyToBot_Private_EnqueuesExactlyOnce pins the
// double-dispatch contract: telebot fires OnReply and then OnText for a text
// reply, and only the reply path may enqueue - one user turn must yield
// exactly one carriage.
func TestProcessUpdate_ReplyToBot_Private_EnqueuesExactlyOnce(t *testing.T) {
	_, bot, cap := newDispatchRouter(t)

	bot.ProcessUpdate(tele.Update{
		Message: &tele.Message{
			ID:      50,
			Text:    "hello there",
			Sender:  dispatchUser(allowedUserID, "alice"),
			Chat:    &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate},
			ReplyTo: botReplyMsg(),
		},
	})

	cars := cap.snapshot()
	require.Len(t, cars, 1, "a reply to the bot must enqueue exactly one carriage")
	assert.Equal(t, models.MsgTypeReply, cars[0].MsgType)
}

// TestProcessUpdate_ReplyToBot_Group_EnqueuesExactlyOnce is the group-chat
// variant of the double-dispatch guard.
func TestProcessUpdate_ReplyToBot_Group_EnqueuesExactlyOnce(t *testing.T) {
	_, bot, cap := newDispatchRouter(t)

	bot.ProcessUpdate(tele.Update{
		Message: &tele.Message{
			ID:      51,
			Text:    "group reply",
			Sender:  dispatchUser(allowedUserID, "alice"),
			Chat:    &tele.Chat{ID: groupChatID, Type: tele.ChatGroup},
			ReplyTo: botReplyMsg(),
		},
	})

	cars := cap.snapshot()
	require.Len(t, cars, 1, "a reply to the bot must enqueue exactly one carriage")
	assert.Equal(t, models.MsgTypeReply, cars[0].MsgType)
}

// TestProcessUpdate_ReplyToBotPlusMention_EnqueuesExactlyOnce pins that the
// reply path wins over the mention path when a message both replies to the
// bot and @-mentions it: exactly one carriage, typed as a reply.
func TestProcessUpdate_ReplyToBotPlusMention_EnqueuesExactlyOnce(t *testing.T) {
	_, bot, cap := newDispatchRouter(t)

	const mention = "@testbot"
	bot.ProcessUpdate(tele.Update{
		Message: &tele.Message{
			ID:   52,
			Text: fmt.Sprintf("%s please help", mention),
			Entities: []tele.MessageEntity{
				{Type: tele.EntityMention, Offset: 0, Length: len(mention)},
			},
			Sender:  dispatchUser(allowedUserID, "alice"),
			Chat:    &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate},
			ReplyTo: botReplyMsg(),
		},
	})

	cars := cap.snapshot()
	require.Len(t, cars, 1, "reply+mention must enqueue exactly one carriage")
	assert.Equal(t, models.MsgTypeReply, cars[0].MsgType, "reply takes precedence over mention")
}

// TestProcessUpdate_CommandAsReply_CommandWins pins dispatch precedence: a
// registered slash command sent as a reply goes to the command handler only.
func TestProcessUpdate_CommandAsReply_CommandWins(t *testing.T) {
	_, bot, cap := newDispatchRouter(t)

	bot.ProcessUpdate(tele.Update{
		Message: &tele.Message{
			ID:      53,
			Text:    "/compact archive now",
			Sender:  dispatchUser(allowedUserID, "alice"),
			Chat:    &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate},
			ReplyTo: botReplyMsg(),
		},
	})

	cars := cap.snapshot()
	require.Len(t, cars, 1)
	assert.Equal(t, models.MsgTypeCommand, cars[0].MsgType)
}

// TestProcessUpdate_ReplyToOtherUser_StoredOnce pins that a reply to anyone
// but the bot stays on the plain storage path: stored once with the quoted
// text.
func TestProcessUpdate_ReplyToOtherUser_StoredOnce(t *testing.T) {
	_, bot, cap := newDispatchRouter(t)

	bot.ProcessUpdate(tele.Update{
		Message: &tele.Message{
			ID:     54,
			Text:   "i agree with bob",
			Sender: dispatchUser(allowedUserID, "alice"),
			Chat:   &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate},
			ReplyTo: &tele.Message{
				ID:     48,
				Text:   "bob said",
				Sender: dispatchUser(777, "bob"),
			},
		},
	})

	cars := cap.snapshot()
	require.Len(t, cars, 1)
	assert.Equal(t, models.MsgTypePrivate, cars[0].MsgType)
	require.NotNil(t, cars[0].Msg)
	assert.Equal(t, "bob said", cars[0].Msg.RelatedMsg, "quoted text must be stored")
}

// TestProcessUpdate_ReplyToNilSender_DoesNotPanic pins the channel-origin
// quoted message case: ReplyTo.Sender may be nil (Telegram channel posts
// carry no sender); the reply classification must treat it as a non-bot
// reply and store the message once.
func TestProcessUpdate_ReplyToNilSender_DoesNotPanic(t *testing.T) {
	_, bot, cap := newDispatchRouter(t)

	bot.ProcessUpdate(tele.Update{
		Message: &tele.Message{
			ID:     55,
			Text:   "quoting a channel post",
			Sender: dispatchUser(allowedUserID, "alice"),
			Chat:   &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate},
			ReplyTo: &tele.Message{
				ID:     47,
				Text:   "channel said",
				Sender: nil,
			},
		},
	})

	cars := cap.snapshot()
	require.Len(t, cars, 1, "a reply with no sender is not a bot reply and stores once")
	assert.Equal(t, models.MsgTypePrivate, cars[0].MsgType)
	require.NotNil(t, cars[0].Msg)
	assert.Equal(t, "channel said", cars[0].Msg.RelatedMsg)
}

// ---------------------------------------------------------------------------
// Queue context checks (shutdown boundary)
// ---------------------------------------------------------------------------

// TestSendMessageToQueue_CancelledCtx_DoesNotOffer pins that a cancelled
// context never reaches the queue offer: the enqueue path checks ctx before
// touching the queue and fails with the cancellation error.
func TestSendMessageToQueue_CancelledCtx_DoesNotOffer(t *testing.T) {
	called := false
	qi := &QueueIntegration{
		sendFunc: func(_ context.Context, _ *models.Carriage) error {
			called = true
			return nil
		},
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	err := qi.SendMessageToQueue(ctx, &models.Carriage{ChatID: 42})

	require.Error(t, err, "a cancelled ctx must fail the send")
	assert.ErrorIs(t, err, context.Canceled)
	assert.False(t, called, "a cancelled ctx must not reach the queue offer")
}

// TestReceiveMessageFromQueue_CancelledCtx_ChecksCtxFirst pins that a
// cancelled context fails before the queue pool is touched.
func TestReceiveMessageFromQueue_CancelledCtx_ChecksCtxFirst(t *testing.T) {
	qi := NewQueueIntegration()
	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	// Unique chat ID in the shared singleton pool; its queue stays empty, so
	// only the ctx check can produce the cancellation error.
	const chatID int64 = 987654321
	_, err := qi.ReceiveMessageFromQueue(ctx, chatID)

	require.Error(t, err, "a cancelled ctx must fail the receive")
	assert.ErrorIs(t, err, context.Canceled)
}
