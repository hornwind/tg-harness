package tgrouter

import (
	"context"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
)

// newBotRouterCapture wires a routerOptions with a fake downloader, a Bot with
// Me populated (needed by classifyImageTurn/myMention), and a capture-only
// queue. Used by tests that exercise reply/mention classification.
func newBotRouterCapture(t *testing.T, dl imageDownloader, username, firstName string) (*routerOptions, *capture) {
	t.Helper()
	cap := &capture{}
	qi := &QueueIntegration{
		sendFunc: func(_ context.Context, c *models.Carriage) error {
			cap.last = c
			return nil
		},
	}
	return &routerOptions{
		queueIntegration: qi,
		downloader:       dl,
		Bot: &tele.Bot{
			Me: &tele.User{Username: username, FirstName: firstName},
		},
	}, cap
}

// mentionEntity builds a tele.MessageEntity of type "mention" pointing at the
// substring starting at offset with the given length. Used to simulate the
// CaptionEntities Telegram sends when a caption @-mentions the bot.
func mentionEntity(offset, length int) tele.MessageEntity {
	return tele.MessageEntity{Type: tele.EntityMention, Offset: offset, Length: length}
}

// ---------------------------------------------------------------------------
// classifyImageTurn unit tests
// ---------------------------------------------------------------------------

func TestClassifyImageTurn_ReplyToBot_WinsOverMention(t *testing.T) {
	o := &routerOptions{
		Bot: &tele.Bot{Me: &tele.User{Username: "mybot", FirstName: "MyBot"}},
	}
	username := "@" + "mybot"
	caption := username + " describe this"
	entities := []tele.MessageEntity{mentionEntity(0, len(username))}

	// replyToBot=true takes precedence over mention.
	msgType, out := o.classifyImageTurn(true, caption, entities, models.MsgTypeSupergroup)
	assert.Equal(t, models.MsgTypeReply, msgType)
	assert.Equal(t, caption, out, "caption unchanged on reply path")
}

func TestClassifyImageTurn_Mention_ReplacesAtBot(t *testing.T) {
	o := &routerOptions{
		Bot: &tele.Bot{Me: &tele.User{Username: "mybot", FirstName: "MyBot"}},
	}
	username := "@" + "mybot"
	caption := username + " describe this"
	entities := []tele.MessageEntity{mentionEntity(0, len(username))}

	msgType, out := o.classifyImageTurn(false, caption, entities, models.MsgTypeSupergroup)
	assert.Equal(t, models.MsgTypeMention, msgType)
	assert.Contains(t, out, "MyBot")
	assert.NotContains(t, out, "@"+"mybot")
}

func TestClassifyImageTurn_Neither_DefaultType(t *testing.T) {
	o := &routerOptions{
		Bot: &tele.Bot{Me: &tele.User{Username: "mybot", FirstName: "MyBot"}},
	}
	caption := "just a caption"

	msgType, out := o.classifyImageTurn(false, caption, nil, models.MsgTypeSupergroup)
	assert.Equal(t, models.MsgTypeSupergroup, msgType)
	assert.Equal(t, caption, out)
}

func TestClassifyImageTurn_ReplyToBot_NoMention(t *testing.T) {
	o := &routerOptions{
		Bot: &tele.Bot{Me: &tele.User{Username: "mybot", FirstName: "MyBot"}},
	}
	caption := "what is in this image?"

	msgType, out := o.classifyImageTurn(true, caption, nil, models.MsgTypeSupergroup)
	assert.Equal(t, models.MsgTypeReply, msgType)
	assert.Equal(t, caption, out)
}

// ---------------------------------------------------------------------------
// imageIntakeHandler reply/mention dispatch tests
// ---------------------------------------------------------------------------

func TestImageIntake_ReplyToBot_RoutesAsReply(t *testing.T) {
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })

	o, cap := newBotRouterCapture(t, &fakeDownloader{fileBytes: []byte("jpeg")}, "mybot", "MyBot")

	const msgID = 100
	c := &fakeCtx{
		msg: &tele.Message{
			ID:      msgID,
			Caption: "what is this?",
			Photo:   &tele.Photo{File: tele.File{FileID: "fid"}},
			Sender:  &tele.User{Username: "alice"},
			ReplyTo: &tele.Message{
				Text:   "here is a bot message",
				Sender: &tele.User{Username: "mybot"},
			},
		},
		chat: &tele.Chat{ID: 42, Type: tele.ChatSuperGroup},
	}

	require.NoError(t, o.imageIntakeHandler(context.Background(), c, false))
	require.NotNil(t, cap.last)
	assert.Equal(t, models.MsgTypeReply, cap.last.MsgType)
	assert.Equal(t, msgID, cap.last.ReplyTo, "ReplyTo set to incoming msgID on reply path")
	assert.Equal(t, "here is a bot message", cap.last.Msg.RelatedMsg)
	assert.Contains(t, cap.last.Msg.Text, "<list_of_images>")
}

func TestImageIntake_CaptionMention_RoutesAsMention(t *testing.T) {
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })

	o, cap := newBotRouterCapture(t, &fakeDownloader{fileBytes: []byte("jpeg")}, "mybot", "MyBot")

	const msgID = 200
	username := "@" + "mybot"
	caption := username + " describe this"
	c := &fakeCtx{
		msg: &tele.Message{
			ID:                msgID,
			Caption:           caption,
			CaptionEntities:   []tele.MessageEntity{mentionEntity(0, len(username))},
			Photo:             &tele.Photo{File: tele.File{FileID: "fid"}},
			Sender:            &tele.User{Username: "bob"},
		},
		chat: &tele.Chat{ID: 99, Type: tele.ChatSuperGroup},
	}

	require.NoError(t, o.imageIntakeHandler(context.Background(), c, false))
	require.NotNil(t, cap.last)
	assert.Equal(t, models.MsgTypeMention, cap.last.MsgType)
	assert.Equal(t, msgID, cap.last.ReplyTo, "ReplyTo set to incoming msgID on mention path")
	// Caption transformed: @mybot replaced by MyBot.
	assert.Contains(t, cap.last.Msg.Text, "MyBot describe this")
	assert.NotContains(t, cap.last.Msg.Text, "@"+"mybot")
	assert.Contains(t, cap.last.Msg.Text, "<list_of_images>")
}

func TestImageIntake_ReplyAndMention_ReplyWins(t *testing.T) {
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })

	o, cap := newBotRouterCapture(t, &fakeDownloader{fileBytes: []byte("jpeg")}, "mybot", "MyBot")

	const msgID = 300
	username := "@" + "mybot"
	caption := username + " describe this"
	c := &fakeCtx{
		msg: &tele.Message{
			ID:                msgID,
			Caption:           caption,
			CaptionEntities:   []tele.MessageEntity{mentionEntity(0, len(username))},
			Photo:             &tele.Photo{File: tele.File{FileID: "fid"}},
			Sender:            &tele.User{Username: "carol"},
			ReplyTo: &tele.Message{
				Text:   "bot said something",
				Sender: &tele.User{Username: "mybot"},
			},
		},
		chat: &tele.Chat{ID: 55, Type: tele.ChatSuperGroup},
	}

	require.NoError(t, o.imageIntakeHandler(context.Background(), c, false))
	require.NotNil(t, cap.last)
	assert.Equal(t, models.MsgTypeReply, cap.last.MsgType, "reply takes precedence over mention")
	// Caption NOT transformed on reply path.
	assert.Contains(t, cap.last.Msg.Text, username)
	assert.NotContains(t, cap.last.Msg.Text, "MyBot describe")
}

func TestImageIntake_PlainGroupPhoto_DefaultRouting(t *testing.T) {
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })

	o, cap := newBotRouterCapture(t, &fakeDownloader{fileBytes: []byte("jpeg")}, "mybot", "MyBot")

	const msgID = 400
	c := &fakeCtx{
		msg: &tele.Message{
			ID:      msgID,
			Caption: "look at this",
			Photo:   &tele.Photo{File: tele.File{FileID: "fid"}},
			Sender:  &tele.User{Username: "dave"},
		},
		chat: &tele.Chat{ID: 77, Type: tele.ChatSuperGroup},
	}

	require.NoError(t, o.imageIntakeHandler(context.Background(), c, false))
	require.NotNil(t, cap.last)
	assert.Equal(t, models.MsgTypeSupergroup, cap.last.MsgType)
	assert.Equal(t, 0, cap.last.ReplyTo, "no ReplyTo on default path")
	assert.Empty(t, cap.last.Msg.RelatedMsg, "no RelatedMsg on default path")
}

func TestImageIntake_PrivatePhoto_DefaultPrivate(t *testing.T) {
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })

	o, cap := newBotRouterCapture(t, &fakeDownloader{fileBytes: []byte("jpeg")}, "mybot", "MyBot")

	const msgID = 500
	c := &fakeCtx{
		msg: &tele.Message{
			ID:      msgID,
			Photo:   &tele.Photo{File: tele.File{FileID: "fid"}},
			Sender:  &tele.User{Username: "eve"},
		},
		chat: &tele.Chat{ID: 88, Type: tele.ChatPrivate},
	}

	require.NoError(t, o.imageIntakeHandler(context.Background(), c, false))
	require.NotNil(t, cap.last)
	assert.Equal(t, models.MsgTypePrivate, cap.last.MsgType)
	assert.Equal(t, 0, cap.last.ReplyTo)
}

// ---------------------------------------------------------------------------
// Album flush reply/mention dispatch tests
// ---------------------------------------------------------------------------

// newAlbumRouterWithBot wires an album router whose Bot.Me is populated so
// classifyImageTurn can resolve @mentions. It mirrors newAlbumRouter but adds
// the Bot field.
func newAlbumRouterWithBot(t *testing.T, username, firstName string) (*routerOptions, *albumBuffer, *albumCapture) {
	t.Helper()
	cap := &albumCapture{}
	qi := &QueueIntegration{
		sendFunc: func(_ context.Context, c *models.Carriage) error {
			cap.record(c)
			return nil
		},
	}
	o := &routerOptions{
		queueIntegration: qi,
		albumBuffer:      nil,
		Bot: &tele.Bot{
			Me: &tele.User{Username: username, FirstName: firstName},
		},
	}
	o.albumBuffer = newAlbumBuffer(o)
	return o, o.albumBuffer, cap
}

// albumPhotoWithReply builds a fakeCtx for an album photo that is a reply to
// the bot.
func albumPhotoWithReply(chatID int64, msgID int, albumID, caption, sender, replyText, botUsername string) *fakeCtx {
	return &fakeCtx{
		msg: &tele.Message{
			ID:      msgID,
			AlbumID: albumID,
			Caption: caption,
			Photo:   &tele.Photo{File: tele.File{FileID: "fid"}},
			Sender:  &tele.User{Username: sender},
			ReplyTo: &tele.Message{
				Text:   replyText,
				Sender: &tele.User{Username: botUsername},
			},
		},
		chat: &tele.Chat{ID: chatID, Type: tele.ChatSuperGroup},
	}
}

// albumPhotoWithMention builds a fakeCtx for an album photo whose caption
// mentions the bot.
func albumPhotoWithMention(chatID int64, msgID int, albumID, caption, sender, botUsername string) *fakeCtx {
	username := "@" + botUsername
	return &fakeCtx{
		msg: &tele.Message{
			ID:                msgID,
			AlbumID:           albumID,
			Caption:           caption,
			CaptionEntities:   []tele.MessageEntity{mentionEntity(0, len(username))},
			Photo:             &tele.Photo{File: tele.File{FileID: "fid"}},
			Sender:            &tele.User{Username: sender},
		},
		chat: &tele.Chat{ID: chatID, Type: tele.ChatSuperGroup},
	}
}

func TestAlbumFlush_ReplyToBot_RoutesAsReply(t *testing.T) {
	o, b, cap := newAlbumRouterWithBot(t, "mybot", "MyBot")
	// Silence unused o (router is reached via albumBuffer back-reference).
	_ = o

	const leaderMsgID = 10
	require.NoError(t, b.add(
		albumPhotoWithReply(1, leaderMsgID, "A", "what is this?", "alice", "bot message", "mybot"),
		"./images/tg_1_10.jpg",
		"what is this?",
	))

	b.flushAlbum("A")

	cars := cap.snapshot()
	require.Len(t, cars, 1)
	c := cars[0]
	assert.Equal(t, models.MsgTypeReply, c.MsgType)
	assert.Equal(t, leaderMsgID, c.ReplyTo, "ReplyTo set to leader msgID on reply path")
	assert.Equal(t, "bot message", c.Msg.RelatedMsg)
	assert.Contains(t, c.Msg.Text, "(album of")
}

func TestAlbumFlush_CaptionMention_RoutesAsMention(t *testing.T) {
	o, b, cap := newAlbumRouterWithBot(t, "mybot", "MyBot")
	_ = o

	const leaderMsgID = 20
	username := "@" + "mybot"
	caption := username + " describe these"
	require.NoError(t, b.add(
		albumPhotoWithMention(1, leaderMsgID, "M", caption, "bob", "mybot"),
		"./images/tg_1_20.jpg",
		caption,
	))

	b.flushAlbum("M")

	cars := cap.snapshot()
	require.Len(t, cars, 1)
	c := cars[0]
	assert.Equal(t, models.MsgTypeMention, c.MsgType)
	assert.Equal(t, leaderMsgID, c.ReplyTo, "ReplyTo set to leader msgID on mention path")
	// Caption transformed: @mybot replaced by MyBot.
	assert.True(t, strings.HasPrefix(c.Msg.Text, "MyBot describe these"), "caption transformed; got %q", c.Msg.Text)
	assert.NotContains(t, c.Msg.Text, "@"+"mybot")
}
