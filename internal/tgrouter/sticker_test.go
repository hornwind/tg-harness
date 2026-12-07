package tgrouter

import (
	"context"
	"errors"
	"fmt"
	"path/filepath"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
)

type stickerCaptionCache struct {
	caption string
	err     error
}

func (s *stickerCaptionCache) Get(string) (string, bool, error) {
	return s.caption, s.caption != "", s.err
}

func (s *stickerCaptionCache) Put(string, string) error { return nil }

type stickerDownloader struct {
	fakeDownloader
	fileIDs []string
}

func (d *stickerDownloader) FileByID(id string) (tele.File, error) {
	d.fileIDs = append(d.fileIDs, id)
	return d.fakeDownloader.FileByID(id)
}

func incomingSticker() *tele.Sticker {
	return &tele.Sticker{File: tele.File{FileID: "download-id", UniqueID: "stable-sticker"}, Emoji: "🙂"}
}

func TestProcessUpdateStickerRoutingAndWhitelist(t *testing.T) {
	for _, tt := range []struct {
		name     string
		chatID   int64
		chatType tele.ChatType
		userID   int64
		reply    bool
		wantType models.MsgType
		wantSize int
	}{
		{"private", privateChatID, tele.ChatPrivate, allowedUserID, false, models.MsgTypePrivate, 1},
		{"group accumulation", groupChatID, tele.ChatGroup, allowedUserID, false, models.MsgTypeGroup, 1},
		{"reply to bot", groupChatID, tele.ChatGroup, allowedUserID, true, models.MsgTypeReply, 1},
		{"denied user", privateChatID, tele.ChatPrivate, 424242, false, "", 0},
		{"denied group", -454545, tele.ChatGroup, allowedUserID, false, "", 0},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dl := &stickerDownloader{}
			o, _, capture := newNativeIntakeRouter(t, dl)
			t.Cleanup(o.albumBuffer.Stop)
			o.stickerCaptions = &stickerCaptionCache{caption: "A smiling cat."}
			msg := &tele.Message{
				ID: 80, Sticker: incomingSticker(),
				Chat: &tele.Chat{ID: tt.chatID, Type: tt.chatType}, Sender: dispatchUser(tt.userID, "alice"),
			}
			if tt.reply {
				msg.ReplyTo = botReplyMsg()
			}
			o.Bot.ProcessUpdate(tele.Update{Message: msg})
			carriages := capture.snapshot()
			require.Len(t, carriages, tt.wantSize)
			require.Empty(t, dl.fileIDs, "cached and rejected stickers must not download")
			if tt.wantSize == 0 {
				return
			}
			carriage := carriages[0]
			require.Equal(t, tt.wantType, carriage.MsgType)
			require.Equal(t, "user", carriage.Msg.Role)
			require.Equal(t, "alice", carriage.Msg.Username)
			require.Equal(t, "stable-sticker", carriage.Sticker.UniqueID)
			require.Empty(t, carriage.Sticker.ImagePath)
			require.Empty(t, carriage.Images)
			require.Empty(t, carriage.Msg.Text, "router must leave recognition to the chat consumer")
			if tt.reply {
				require.Equal(t, msg.ID, carriage.ReplyTo)
			}
		})
	}
}

func TestStickerIntakeDownloadsStaticAndPreviewImages(t *testing.T) {
	for _, tt := range []struct {
		name        string
		animated    bool
		video       bool
		thumbnail   bool
		missingID   bool
		resolveErr  error
		downloadErr error
		wantFileID  string
		wantSuffix  string
	}{
		{name: "static", wantFileID: "download-id", wantSuffix: ".webp"},
		{name: "animated preview", animated: true, thumbnail: true, wantFileID: "thumbnail-id", wantSuffix: "_preview.jpg"},
		{name: "video preview", video: true, thumbnail: true, wantFileID: "thumbnail-id", wantSuffix: "_preview.jpg"},
		{name: "no preview", animated: true},
		{name: "no stable identity", missingID: true},
		{name: "resolve fails", resolveErr: errors.New("resolve failed"), wantFileID: "download-id"},
		{name: "download fails", downloadErr: errors.New("download failed"), wantFileID: "download-id"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := withImagesDir(t)
			dl := &stickerDownloader{fakeDownloader: fakeDownloader{
				fileBytes: []byte("image"), resolveErr: tt.resolveErr, downloadErr: tt.downloadErr, partialBytes: []byte("partial"),
			}}
			o, capture := newIntakeRouterCapture(t, dl)
			sticker := incomingSticker()
			sticker.Animated, sticker.Video = tt.animated, tt.video
			if tt.thumbnail {
				sticker.Thumbnail = &tele.Photo{File: tele.File{FileID: "thumbnail-id", UniqueID: "thumbnail-identity"}}
			}
			if tt.missingID {
				sticker.UniqueID = ""
			}
			msg := &tele.Message{ID: 81, Sticker: sticker, Sender: dispatchUser(allowedUserID, "alice")}
			ctx := &fakeCtx{msg: msg, chat: &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate}}
			require.NoError(t, o.stickerIntakeHandler(t.Context(), ctx))
			require.NotNil(t, capture.last, "download failures still preserve the sticker event")
			require.Equal(t, sticker.UniqueID, capture.last.Sticker.UniqueID, "preview uses the original sticker identity")
			require.Equal(t, tt.animated || tt.video, capture.last.Sticker.IsPreview)
			if tt.wantFileID != "" {
				require.Equal(t, []string{tt.wantFileID}, dl.fileIDs)
			} else {
				require.Empty(t, dl.fileIDs)
			}
			if tt.wantSuffix != "" {
				path := filepath.Join(dir, fmt.Sprintf("sticker_%d_81%s", privateChatID, tt.wantSuffix))
				require.Equal(t, path, capture.last.Sticker.ImagePath)
				require.FileExists(t, path)
			} else {
				require.Empty(t, capture.last.Sticker.ImagePath)
			}
			if tt.downloadErr != nil {
				require.NoFileExists(t, filepath.Join(dir, fmt.Sprintf("sticker_%d_81.webp", privateChatID)))
			}
		})
	}
}

func TestStickerIntakeCancellationAndQueueError(t *testing.T) {
	dl := &stickerDownloader{}
	o, capture := newIntakeRouterCapture(t, dl)
	msg := &tele.Message{ID: 82, Sticker: incomingSticker()}
	c := &fakeCtx{msg: msg, chat: &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate}}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	require.ErrorIs(t, o.stickerIntakeHandler(ctx, c), context.Canceled)
	require.Nil(t, capture.last)
	require.Empty(t, dl.fileIDs)
	o.stickerCaptions = &stickerCaptionCache{caption: "A smiling cat."}
	want := errors.New("queue full")
	o.queueIntegration.sendFunc = func(context.Context, *models.Carriage) error { return want }
	require.ErrorIs(t, o.stickerIntakeHandler(t.Context(), c), want)
}

func TestStickerRelatedMetadataOnTextAndMediaReplies(t *testing.T) {
	for _, kind := range []string{"private text", "mention", "bot reply", "photo", "album", "sticker"} {
		t.Run(kind, func(t *testing.T) {
			withImagesDir(t)
			o, _, capture := newNativeIntakeRouter(t, &fakeDownloader{fileBytes: []byte("image")})
			t.Cleanup(o.albumBuffer.Stop)
			o.stickerCaptions = &stickerCaptionCache{caption: "Cached sticker."}
			quoted := incomingSticker()
			quoted.Animated = true
			msg := &tele.Message{
				ID: 83, Text: "explain this", Sender: dispatchUser(allowedUserID, "alice"),
				Chat:    &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate},
				ReplyTo: &tele.Message{ID: 82, Sticker: quoted, Sender: dispatchUser(allowedUserID, "original")},
			}
			switch kind {
			case "mention":
				msg.Chat = &tele.Chat{ID: groupChatID, Type: tele.ChatSuperGroup}
				msg.Text = "@testbot explain this"
				msg.Entities = tele.Entities{{Type: tele.EntityMention, Offset: 0, Length: len("@testbot")}}
			case "bot reply":
				msg.ReplyTo.Sender.ID = fakeBotID
			case "photo", "album":
				msg.Text, msg.Caption = "", "explain this"
				msg.Photo = &tele.Photo{File: tele.File{FileID: "photo"}}
				if kind == "album" {
					msg.AlbumID = "sticker-quote-album"
				}
			case "sticker":
				msg.Text, msg.Sticker = "", incomingSticker()
			}
			o.Bot.ProcessUpdate(tele.Update{Message: msg})
			if kind == "album" {
				o.albumBuffer.flushAlbum(msg.AlbumID)
			}
			carriages := capture.snapshot()
			require.Len(t, carriages, 1)
			related := carriages[0].RelatedSticker
			require.NotNil(t, related)
			require.Equal(t, "stable-sticker", related.UniqueID)
			require.Equal(t, "🙂", related.Emoji)
			require.True(t, related.IsPreview)
			require.Empty(t, related.ImagePath, "quoting does not redownload a sticker")
			require.Contains(t, carriages[0].Msg.RelatedMsg, "Sticker from original.")
		})
	}
}
