package tgrouter

import (
	"fmt"
	"os"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/hornwind/tg-harness/pkg/utils"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
)

func TestProcessUpdate_ReplyImagePathsStayInRelatedMessage(t *testing.T) {
	for _, tt := range []struct {
		name       string
		chatID     int64
		chatType   tele.ChatType
		mention    bool
		originalBy int64
		wantType   models.MsgType
	}{
		{"private", privateChatID, tele.ChatPrivate, false, allowedUserID, models.MsgTypePrivate},
		{"group mention", groupChatID, tele.ChatGroup, true, allowedUserID, models.MsgTypeMention},
		{"reply to bot", groupChatID, tele.ChatGroup, false, fakeBotID, models.MsgTypeReply},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := withImagesDir(t)
			o, _, cap := newNativeIntakeRouter(t, &fakeDownloader{})
			path := fmt.Sprintf("%s/tg_%d_49.jpg", dir, tt.chatID)
			require.NoError(t, os.WriteFile(path, []byte("jpeg"), 0o600))
			text := "describe the background"
			var entities tele.Entities
			if tt.mention {
				text = "@testbot describe the background"
				entities = tele.Entities{{Type: tele.EntityMention, Offset: 0, Length: len("@testbot")}}
			}
			o.Bot.ProcessUpdate(tele.Update{Message: &tele.Message{
				ID: 50, Text: text, Entities: entities,
				Sender: dispatchUser(allowedUserID, "alice"),
				Chat:   &tele.Chat{ID: tt.chatID, Type: tt.chatType},
				ReplyTo: &tele.Message{
					ID: 49, Caption: "original caption", Photo: &tele.Photo{FileID: "fid"},
					Sender: dispatchUser(tt.originalBy, "original"),
				},
			}})
			cars := cap.snapshot()
			require.Len(t, cars, 1)
			car := cars[0]
			assert.Equal(t, tt.wantType, car.MsgType)
			assert.Equal(t, fmt.Sprintf("original caption\n<list_of_images>\n%s\n</list_of_images>", path), car.Msg.RelatedMsg)
			assert.NotContains(t, car.Msg.Text, "<list_of_images>")
			assert.Contains(t, car.Msg.Text, "describe the background")
			assert.Empty(t, car.Images)

			originalConfig := config.GetConfig()
			config.SetConfig(&config.Config{CharacterName: "bot"})
			t.Cleanup(func() { config.SetConfig(originalConfig) })
			assert.Contains(t, utils.MessageToStringWithMeta(*car.Msg), path)
			assert.Contains(t, car.Msg.StringWithoutInstructions(), path)
		})
	}
}

func TestBuildRelatedMessage(t *testing.T) {
	for _, tt := range []struct {
		name      string
		replied   *tele.Message
		fileName  string
		directory bool
		wantText  string
		wantPath  bool
	}{
		{name: "no reply"},
		{name: "text takes precedence", replied: &tele.Message{ID: 49, Text: "text", Caption: "caption"}, wantText: "text"},
		{name: "caption fallback", replied: &tele.Message{ID: 49, Caption: "caption"}, wantText: "caption"},
		{name: "photo caption", replied: &tele.Message{ID: 49, Caption: "caption", Photo: &tele.Photo{}}, fileName: "tg_111_49.jpg", wantText: "caption", wantPath: true},
		{name: "photo only", replied: &tele.Message{ID: 49, Photo: &tele.Photo{}}, fileName: "tg_111_49.jpg", wantPath: true},
		{name: "missing photo", replied: &tele.Message{ID: 49, Caption: "caption", Photo: &tele.Photo{}}, wantText: "caption"},
		{name: "directory is not an image", replied: &tele.Message{ID: 49, Caption: "caption", Photo: &tele.Photo{}}, fileName: "tg_111_49.jpg", directory: true, wantText: "caption"},
		{name: "image document preserves extension", replied: &tele.Message{ID: 49, Caption: "caption", Document: &tele.Document{MIME: "image/png", FileName: "image.PNG"}}, fileName: "tg_111_49.PNG", wantText: "caption", wantPath: true},
		{name: "image document without extension", replied: &tele.Message{ID: 49, Document: &tele.Document{MIME: "image/png", FileName: "image"}}, fileName: "tg_111_49.jpg", wantPath: true},
		{name: "non-image document", replied: &tele.Message{ID: 49, Caption: "caption", Document: &tele.Document{MIME: "application/pdf", FileName: "file.pdf"}}, fileName: "tg_111_49.pdf", wantText: "caption"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			dir := withImagesDir(t)
			var path string
			if tt.fileName != "" {
				path = fmt.Sprintf("%s/%s", dir, tt.fileName)
				if tt.directory {
					require.NoError(t, os.Mkdir(path, 0o700))
				} else {
					require.NoError(t, os.WriteFile(path, []byte("image"), 0o600))
				}
			}
			want := tt.wantText
			if tt.wantPath {
				block := fmt.Sprintf("<list_of_images>\n%s\n</list_of_images>", path)
				want = block
				if tt.wantText != "" {
					want = fmt.Sprintf("%s\n%s", tt.wantText, block)
				}
			}
			assert.Equal(t, want, buildRelatedMessage(privateChatID, tt.replied))
		})
	}
}

func TestLocalImagePath_PreservesRelativePrefix(t *testing.T) {
	originalDir := imagesDir
	imagesDir = "./images"
	t.Cleanup(func() { imagesDir = originalDir })
	assert.Equal(t, "./images/tg_-100200_49.jpg", localImagePath(groupChatID, &tele.Message{ID: 49, Photo: &tele.Photo{}}))
	assert.Equal(t, "./images/tg_-100200_49.PNG", localImagePath(groupChatID, &tele.Message{ID: 49, Document: &tele.Document{MIME: "image/png", FileName: "file.PNG"}}))
	assert.Empty(t, localImagePath(groupChatID, nil))
}

func TestImageReply_RelatedImageStaysSeparateFromCurrentImages(t *testing.T) {
	for _, album := range []bool{false, true} {
		t.Run(fmt.Sprintf("album=%t", album), func(t *testing.T) {
			dir := withImagesDir(t)
			o, _, cap := newNativeIntakeRouter(t, &fakeDownloader{fileBytes: []byte("image")})
			t.Cleanup(o.albumBuffer.Stop)
			relatedPath := fmt.Sprintf("%s/tg_111_49.jpg", dir)
			require.NoError(t, os.WriteFile(relatedPath, []byte("original image"), 0o600))
			current := &tele.Message{
				ID: 50, Caption: "compare these", Photo: &tele.Photo{FileID: "current"},
				Sender: dispatchUser(allowedUserID, "alice"),
				Chat:   &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate},
				ReplyTo: &tele.Message{
					ID: 49, Caption: "original caption", Photo: &tele.Photo{FileID: "original"},
					Sender: dispatchUser(allowedUserID, "alice"),
				},
			}
			if album {
				current.AlbumID = "new-album"
			}
			o.Bot.ProcessUpdate(tele.Update{Message: current})
			currentPaths := []string{fmt.Sprintf("%s/tg_111_50.jpg", dir)}
			if album {
				o.Bot.ProcessUpdate(tele.Update{Message: &tele.Message{
					ID: 51, AlbumID: current.AlbumID, Photo: &tele.Photo{FileID: "second"},
					Sender: current.Sender, Chat: current.Chat,
				}})
				o.albumBuffer.flushAlbum(current.AlbumID)
				currentPaths = append(currentPaths, fmt.Sprintf("%s/tg_111_51.jpg", dir))
			}
			cars := cap.snapshot()
			require.Len(t, cars, 1)
			assert.Equal(t, currentPaths, cars[0].Images)
			assert.Equal(t, models.MsgTypePrivate, cars[0].MsgType)
			assert.Equal(t, fmt.Sprintf("original caption\n<list_of_images>\n%s\n</list_of_images>", relatedPath), cars[0].Msg.RelatedMsg)
			assert.Contains(t, cars[0].Msg.Text, "compare these")
			assert.NotContains(t, cars[0].Msg.Text, relatedPath)
			for _, path := range currentPaths {
				assert.Contains(t, cars[0].Msg.Text, path)
				assert.NotContains(t, cars[0].Msg.RelatedMsg, path)
			}
		})
	}
}
