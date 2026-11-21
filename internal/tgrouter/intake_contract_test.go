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

// Handler return-value contract: telebot's Context.Accept answers a payment
// pre-checkout query; on an ordinary message update it returns "telebot:
// context pre checkout query is nil". The intake handlers below all run on
// message paths, so a successfully processed intake must return exactly nil -
// any other value lands in Bot.OnError and drowns real failures in noise.
// These tests use native contexts from Bot.NewContext so the real telebot
// Context implementation is exercised; permissive fakes masked this bug.

// newNativeIntakeRouter wires a production-shaped routerOptions against the
// recording fake Bot API: a real bot (Me populated by getMe), a capture
// queue, a fake downloader, a real album buffer, and the production handler
// registrations. Handlers are driven directly with native contexts, or whole
// updates through ProcessUpdate.
func newNativeIntakeRouter(t *testing.T, dl imageDownloader) (*routerOptions, *fakeAPI, *albumCapture) {
	t.Helper()
	api := newRecordingBotAPI(t)
	bot, err := tele.NewBot(tele.Settings{
		URL:         api.url,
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
		downloader:       dl,
	}
	o.albumBuffer = newAlbumBuffer(o)
	withMenuInventoryPath(t)
	o.registerHandlers(t.Context())
	return o, api, cap
}

// nativeCtx builds a real telebot context for a message update.
func nativeCtx(bot *tele.Bot, msg *tele.Message) tele.Context {
	return bot.NewContext(tele.Update{Message: msg})
}

// withImagesDir points the package images dir at a temp dir for one test and
// returns the dir.
func withImagesDir(t *testing.T) string {
	t.Helper()
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })
	return tmp
}

// TestChatWhitelist_DeniedUser_ReturnsNil pins the deny path: a private-chat
// sender outside the allow list is skipped with a nil error, and the next
// middleware never runs.
func TestChatWhitelist_DeniedUser_ReturnsNil(t *testing.T) {
	o, _, _ := newNativeIntakeRouter(t, &fakeDownloader{})
	nextCalled := false
	handler := o.ChatWhitelist()(func(tele.Context) error {
		nextCalled = true
		return nil
	})

	err := handler(nativeCtx(o.Bot, &tele.Message{
		ID:     1,
		Text:   "hi",
		Sender: dispatchUser(4242, "stranger"),
		Chat:   &tele.Chat{ID: 4242, Type: tele.ChatPrivate},
	}))

	require.NoError(t, err, "a denied user must complete the middleware with nil, not a payment-only Accept error")
	assert.False(t, nextCalled, "a denied user must not reach the next middleware")
}

// TestChatWhitelist_DeniedChat_ReturnsNil pins the group deny path: a group
// outside the allow list is skipped with a nil error, and the next middleware
// never runs.
func TestChatWhitelist_DeniedChat_ReturnsNil(t *testing.T) {
	o, _, _ := newNativeIntakeRouter(t, &fakeDownloader{})
	nextCalled := false
	handler := o.ChatWhitelist()(func(tele.Context) error {
		nextCalled = true
		return nil
	})

	err := handler(nativeCtx(o.Bot, &tele.Message{
		ID:     2,
		Text:   "hi",
		Sender: dispatchUser(allowedUserID, "alice"),
		Chat:   &tele.Chat{ID: -100999, Type: tele.ChatGroup},
	}))

	require.NoError(t, err, "a denied chat must complete the middleware with nil, not a payment-only Accept error")
	assert.False(t, nextCalled, "a denied chat must not reach the next middleware")
}

// TestNewGroupHandler_ReturnsNil pins the greet path: a successfully enqueued
// new-group greeting returns nil.
func TestNewGroupHandler_ReturnsNil(t *testing.T) {
	o, _, cap := newNativeIntakeRouter(t, &fakeDownloader{})

	err := o.aiNewGroupHandler(t.Context(), nativeCtx(o.Bot, &tele.Message{
		ID:     3,
		Sender: dispatchUser(allowedUserID, "alice"),
		Chat:   &tele.Chat{ID: groupChatID, Type: tele.ChatGroup},
	}))

	require.NoError(t, err)
	require.Len(t, cap.snapshot(), 1, "sanity: the greeting carriage was enqueued before the return")
}

// TestAIStoreHandler_ReturnsNil pins the storage path: an ordinary group text
// that enqueues exactly one carriage returns nil.
func TestAIStoreHandler_ReturnsNil(t *testing.T) {
	o, _, cap := newNativeIntakeRouter(t, &fakeDownloader{})

	err := o.aiStoreHandler(t.Context(), nativeCtx(o.Bot, &tele.Message{
		ID:     4,
		Text:   "plain storage text",
		Sender: dispatchUser(allowedUserID, "alice"),
		Chat:   &tele.Chat{ID: groupChatID, Type: tele.ChatGroup},
	}))

	require.NoError(t, err)
	require.Len(t, cap.snapshot(), 1, "sanity: the storage carriage was enqueued before the return")
}

// TestAIReplyHandler_ReturnsNil pins the reply path: a reply to the bot that
// enqueues exactly one carriage returns nil.
func TestAIReplyHandler_ReturnsNil(t *testing.T) {
	o, _, cap := newNativeIntakeRouter(t, &fakeDownloader{})

	err := o.aiReplyHandler(t.Context(), nativeCtx(o.Bot, &tele.Message{
		ID:      5,
		Text:    "a reply to the bot",
		Sender:  dispatchUser(allowedUserID, "alice"),
		Chat:    &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate},
		ReplyTo: botReplyMsg(),
	}))

	require.NoError(t, err)
	require.Len(t, cap.snapshot(), 1, "sanity: the reply carriage was enqueued before the return")
}

// TestMentionHandler_ReturnsNil pins the mention path: an @-mention that
// enqueues exactly one carriage returns nil.
func TestMentionHandler_ReturnsNil(t *testing.T) {
	o, _, cap := newNativeIntakeRouter(t, &fakeDownloader{})
	const mention = "@testbot"

	err := o.aiAnswerByMention(t.Context(), nativeCtx(o.Bot, &tele.Message{
		ID:       6,
		Text:     fmt.Sprintf("%s please help", mention),
		Entities: []tele.MessageEntity{{Type: tele.EntityMention, Offset: 0, Length: len(mention)}},
		Sender:   dispatchUser(allowedUserID, "alice"),
		Chat:     &tele.Chat{ID: groupChatID, Type: tele.ChatSuperGroup},
	}))

	require.NoError(t, err)
	require.Len(t, cap.snapshot(), 1, "sanity: the mention carriage was enqueued before the return")
}

// TestCommandIntake_ReturnsNil pins the command path: an enqueued command
// carriage returns nil.
func TestCommandIntake_ReturnsNil(t *testing.T) {
	o, _, cap := newNativeIntakeRouter(t, &fakeDownloader{})

	err := o.commandIntakeHandler(t.Context(), nativeCtx(o.Bot, &tele.Message{
		ID:     7,
		Text:   "/compact archive",
		Sender: dispatchUser(allowedUserID, "alice"),
		Chat:   &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate},
	}), "compact")

	require.NoError(t, err)
	require.Len(t, cap.snapshot(), 1, "sanity: the command carriage was enqueued before the return")
}

// TestImageIntake_IgnoredDocument_ReturnsNil pins the ignore path: a
// non-image document is skipped with nil and nothing is enqueued.
func TestImageIntake_IgnoredDocument_ReturnsNil(t *testing.T) {
	o, _, cap := newNativeIntakeRouter(t, &fakeDownloader{})

	err := o.imageIntakeHandler(t.Context(), nativeCtx(o.Bot, &tele.Message{
		ID:       8,
		Document: &tele.Document{FileID: "fid", MIME: "application/pdf", FileName: "doc.pdf"},
		Sender:   dispatchUser(allowedUserID, "alice"),
		Chat:     &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate},
	}), true)

	require.NoError(t, err)
	assert.Empty(t, cap.snapshot(), "an ignored document must not enqueue")
}

// TestImageIntake_Success_ReturnsNil pins the success path: a downloaded
// photo whose carriage enqueues returns nil.
func TestImageIntake_Success_ReturnsNil(t *testing.T) {
	withImagesDir(t)
	o, _, cap := newNativeIntakeRouter(t, &fakeDownloader{fileBytes: []byte("jpeg-bytes")})

	err := o.imageIntakeHandler(t.Context(), nativeCtx(o.Bot, &tele.Message{
		ID:      9,
		Caption: "a caption",
		Photo:   &tele.Photo{FileID: "fid"},
		Sender:  dispatchUser(allowedUserID, "alice"),
		Chat:    &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate},
	}), false)

	require.NoError(t, err)
	require.Len(t, cap.snapshot(), 1, "sanity: the image carriage was enqueued before the return")
}

// TestAlbumAdd_ReturnsNil pins the album buffer intake: a buffered album
// photo returns nil.
func TestAlbumAdd_ReturnsNil(t *testing.T) {
	o, _, _ := newNativeIntakeRouter(t, &fakeDownloader{})

	err := o.albumBuffer.add(nativeCtx(o.Bot, &tele.Message{
		ID:      10,
		AlbumID: "C1",
		Photo:   &tele.Photo{FileID: "fid"},
		Sender:  dispatchUser(allowedUserID, "alice"),
		Chat:    &tele.Chat{ID: groupChatID, Type: tele.ChatGroup},
	}), "./images/tg_1_10.jpg", "")

	require.NoError(t, err)
	// Disarm the debounce timer so the batch cannot flush after the test.
	o.albumBuffer.Stop()
}

// ---------------------------------------------------------------------------
// UTF-16 entity offsets (mention routing)
// ---------------------------------------------------------------------------

// TestProcessUpdate_EmojiBeforeMention_RoutesAsMention pins the entity-offset
// contract at the dispatch level: Telegram counts offsets and lengths in
// UTF-16 code units, so an emoji (two units) before the mention must not
// derail mention extraction. A mis-extracted mention silently routes an
// addressed message as ordinary group storage.
func TestProcessUpdate_EmojiBeforeMention_RoutesAsMention(t *testing.T) {
	o, _, cap := newNativeIntakeRouter(t, &fakeDownloader{})

	// "😀 " occupies 3 UTF-16 units (2 for the emoji, 1 for the space), so
	// the mention entity starts at offset 3.
	o.Bot.ProcessUpdate(tele.Update{
		Message: &tele.Message{
			ID:       60,
			Text:     "😀 @testbot hi",
			Entities: []tele.MessageEntity{{Type: tele.EntityMention, Offset: 3, Length: len("@testbot")}},
			Sender:   dispatchUser(allowedUserID, "alice"),
			Chat:     &tele.Chat{ID: groupChatID, Type: tele.ChatGroup},
		},
	})

	cars := cap.snapshot()
	require.Len(t, cars, 1)
	assert.Equal(t, models.MsgTypeMention, cars[0].MsgType,
		"an emoji before the mention must not turn an addressed message into plain storage")
}

// TestProcessUpdate_EmojiInCaptionBeforeMention_RoutesAsMention is the photo
// variant: the mention rides in the caption entities, and the image intake
// must classify the turn as a mention despite the leading emoji.
func TestProcessUpdate_EmojiInCaptionBeforeMention_RoutesAsMention(t *testing.T) {
	withImagesDir(t)
	o, _, cap := newNativeIntakeRouter(t, &fakeDownloader{fileBytes: []byte("jpeg-bytes")})

	o.Bot.ProcessUpdate(tele.Update{
		Message: &tele.Message{
			ID:              61,
			Caption:         "😀 @testbot what is this",
			CaptionEntities: []tele.MessageEntity{{Type: tele.EntityMention, Offset: 3, Length: len("@testbot")}},
			Photo:           &tele.Photo{FileID: "fid"},
			Sender:          dispatchUser(allowedUserID, "alice"),
			Chat:            &tele.Chat{ID: groupChatID, Type: tele.ChatGroup},
		},
	})

	cars := cap.snapshot()
	require.Len(t, cars, 1)
	assert.Equal(t, models.MsgTypeMention, cars[0].MsgType,
		"an emoji before the caption mention must not turn an addressed photo into plain storage")
}
