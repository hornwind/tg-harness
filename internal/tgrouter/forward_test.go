package tgrouter

import (
	"fmt"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
)

const forwardTestTag = `<forwarded_message origin="channel" source="SpaceX" date="2026-01-02T03:04:05Z">`

func channelOrigin(title string) *tele.MessageOrigin {
	return &tele.MessageOrigin{Type: "channel", DateUnixtime: 1767323045, Chat: &tele.Chat{Title: title}}
}

func TestWrapForwardedMessage(t *testing.T) {
	for _, tt := range []struct {
		name string
		msg  *tele.Message
		tag  string
	}{
		{"channel", &tele.Message{Origin: channelOrigin("SpaceX")}, forwardTestTag},
		{"user", &tele.Message{Origin: &tele.MessageOrigin{Type: "user", Sender: &tele.User{Username: "alice"}}}, `<forwarded_message origin="user" source="@alice">`},
		{"visible name", &tele.Message{Origin: &tele.MessageOrigin{Type: "user", Sender: &tele.User{FirstName: "Alice", LastName: "Smith"}}}, `<forwarded_message origin="user" source="Alice Smith">`},
		{"hidden user", &tele.Message{Origin: &tele.MessageOrigin{Type: "hidden_user", SenderUsername: "Secret Name"}}, `<forwarded_message origin="hidden_user">`},
		{"chat escaping", &tele.Message{Origin: &tele.MessageOrigin{Type: "chat", SenderChat: &tele.Chat{Title: `Ops & <Team> "One"`}}}, `<forwarded_message origin="chat" source="Ops &amp; &lt;Team&gt; &#34;One&#34;">`},
		{"automatic", &tele.Message{AutomaticForward: true}, `<forwarded_message automatic="true">`},
		{"automatic channel", &tele.Message{Origin: channelOrigin("SpaceX"), AutomaticForward: true}, `<forwarded_message origin="channel" source="SpaceX" date="2026-01-02T03:04:05Z" automatic="true">`},
		{"ordinary", &tele.Message{}, ""},
		{"nil", nil, ""},
	} {
		t.Run(tt.name, func(t *testing.T) {
			want := "hello"
			if tt.tag != "" {
				want = tt.tag + "hello</forwarded_message>"
			}
			assert.Equal(t, want, forwardedTag(tt.msg).wrap("hello"))
		})
	}
}

func TestForwardedTextAndOrdinaryViaDispatch(t *testing.T) {
	bot, cap := newDispatchRouter(t)
	chat := &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate}
	sender := dispatchUser(allowedUserID, "alice")

	bot.ProcessUpdate(tele.Update{Message: &tele.Message{
		ID: 60, Text: "forwarded words", Sender: sender, Chat: chat,
		Origin: channelOrigin("SpaceX"),
	}})
	bot.ProcessUpdate(tele.Update{Message: &tele.Message{
		ID: 61, Text: "ordinary words", Sender: sender, Chat: chat,
	}})

	cars := cap.snapshot()
	require.Len(t, cars, 2)
	assert.Equal(t, forwardTestTag+"forwarded words</forwarded_message>", cars[0].Msg.Text)
	assert.Equal(t, "alice", cars[0].Msg.Username, "forwarding sender is preserved")
	assert.Equal(t, models.MsgTypePrivate, cars[0].MsgType)
	assert.Equal(t, "ordinary words", cars[1].Msg.Text)
}

func TestForwardedReplyAndRelatedMessage(t *testing.T) {
	bot, cap := newDispatchRouter(t)
	chat := &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate}
	sender := dispatchUser(allowedUserID, "alice")
	wrapped := func(content string) string {
		return forwardTestTag + content + "</forwarded_message>"
	}

	// A forwarded reply to the bot stays on the reply route and wraps its text.
	bot.ProcessUpdate(tele.Update{Message: &tele.Message{
		ID: 62, Text: "reply to bot", Sender: sender, Chat: chat,
		ReplyTo: botReplyMsg(), Origin: channelOrigin("SpaceX"),
	}})
	// An ordinary reply to a forwarded message wraps the related message.
	bot.ProcessUpdate(tele.Update{Message: &tele.Message{
		ID: 63, Text: "plain reply", Sender: sender, Chat: chat,
		ReplyTo: &tele.Message{ID: 50, Text: "quoted forward", Sender: dispatchUser(777, "bob"), Origin: channelOrigin("SpaceX")},
	}})

	cars := cap.snapshot()
	require.Len(t, cars, 2)
	assert.Equal(t, models.MsgTypeReply, cars[0].MsgType)
	assert.Equal(t, wrapped("reply to bot"), cars[0].Msg.Text)
	assert.Equal(t, "bot said", cars[0].Msg.RelatedMsg)
	assert.Equal(t, models.MsgTypePrivate, cars[1].MsgType)
	assert.Equal(t, "plain reply", cars[1].Msg.Text)
	assert.Equal(t, wrapped("quoted forward"), cars[1].Msg.RelatedMsg)
}

func TestForwardedMentionWrapsTransformedText(t *testing.T) {
	o, cap := newBotRouterCapture(t, nil)
	const mention = "@mybot"
	c := &fakeCtx{
		msg: &tele.Message{
			ID: 64, Text: mention + " hello",
			Entities: []tele.MessageEntity{mentionEntity(len(mention))},
			Sender:   &tele.User{Username: "alice"},
			Origin:   channelOrigin("SpaceX"),
		},
		chat: &tele.Chat{ID: 42, Type: tele.ChatSuperGroup},
	}
	require.NoError(t, o.aiStoreHandler(t.Context(), c))
	require.NotNil(t, cap.last)
	assert.Equal(t, models.MsgTypeMention, cap.last.MsgType)
	assert.Equal(t, forwardTestTag+"MyBot hello</forwarded_message>", cap.last.Msg.Text)
}

func TestForwardedPhotoAndDocumentPreserveMediaBlock(t *testing.T) {
	for _, tt := range []struct {
		name    string
		msg     *tele.Message
		isDoc   bool
		pathExt string
	}{
		{
			name: "photo with caption",
			msg: &tele.Message{
				ID: 70, Caption: "photo caption",
				Photo: &tele.Photo{File: tele.File{FileID: "fid"}, Width: 100},
			},
			pathExt: ".jpg",
		},
		{
			name:    "captionless photo",
			msg:     &tele.Message{ID: 71, Photo: &tele.Photo{File: tele.File{FileID: "fid"}}},
			pathExt: ".jpg",
		},
		{
			name: "image document",
			msg: &tele.Message{
				ID: 72, Caption: "doc caption",
				Document: &tele.Document{File: tele.File{FileID: "fid"}, MIME: "image/png", FileName: "pic.PNG"},
			},
			isDoc:   true,
			pathExt: ".PNG",
		},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := withImagesDir(t)
			o, cap := newIntakeRouterCapture(t, &fakeDownloader{fileBytes: []byte("image")})
			tt.msg.Sender = &tele.User{Username: "alice"}
			tt.msg.Origin = channelOrigin("SpaceX")
			c := &fakeCtx{msg: tt.msg, chat: &tele.Chat{ID: 111, Type: tele.ChatPrivate}}
			require.NoError(t, o.imageIntakeHandler(t.Context(), c, tt.isDoc))
			require.NotNil(t, cap.last)
			path := fmt.Sprintf("%s/tg_111_%d%s", dir, tt.msg.ID, tt.pathExt)
			body := fmt.Sprintf("<list_of_images>\n%s\n</list_of_images>", path)
			if tt.msg.Caption != "" {
				body = fmt.Sprintf("%s\n%s", tt.msg.Caption, body)
			}
			want := forwardTestTag + body + "</forwarded_message>"
			assert.Equal(t, want, cap.last.Msg.Text)
			assert.Equal(t, "alice", cap.last.Msg.Username)
		})
	}
}

func TestForwardedAlbumMetadataIndependentOfCaption(t *testing.T) {
	_, b, cap := newAlbumRouter(t)
	chat := &tele.Chat{ID: 1, Type: tele.ChatPrivate}
	sender := &tele.User{Username: "alice"}
	origin := channelOrigin("SpaceX")

	first := &fakeCtx{msg: &tele.Message{
		ID: 10, AlbumID: "F", Photo: &tele.Photo{File: tele.File{FileID: "fid"}},
		Sender: sender, Origin: origin,
	}, chat: chat}
	second := &fakeCtx{msg: &tele.Message{
		ID: 11, AlbumID: "F", Caption: "later caption",
		Photo:  &tele.Photo{File: tele.File{FileID: "fid"}},
		Sender: sender,
	}, chat: chat}

	require.NoError(t, b.add(first, inboundFile{path: "./images/a.jpg"}, ""))
	require.NoError(t, b.add(second, inboundFile{path: "./images/b.jpg"}, "later caption"))
	b.flushAlbum("F")

	cars := cap.snapshot()
	require.Len(t, cars, 1)
	body := "later caption\n(album of 2 images)\n<list_of_images>\n./images/a.jpg\n./images/b.jpg\n</list_of_images>"
	want := forwardTestTag + body + "</forwarded_message>"
	assert.Equal(t, want, cars[0].Msg.Text)
}

func TestForwardedStickerWrapsCaptionForDownstreamRender(t *testing.T) {
	withImagesDir(t)
	o, cap := newIntakeRouterCapture(t, &fakeDownloader{fileBytes: []byte("image")})
	msg := &tele.Message{
		ID: 80, Sticker: incomingSticker(),
		Sender: &tele.User{Username: "alice"},
		Origin: channelOrigin("SpaceX"),
	}
	c := &fakeCtx{msg: msg, chat: &tele.Chat{ID: 111, Type: tele.ChatPrivate}}
	require.NoError(t, o.stickerIntakeHandler(t.Context(), c))
	require.NotNil(t, cap.last)
	assert.Equal(t, forwardTestTag+"</forwarded_message>", cap.last.Msg.Text)
	assert.Equal(t, "alice", cap.last.Msg.Username)
}
