package tgrouter

import (
	"encoding/xml"
	"errors"
	"fmt"
	"io"
	"os"
	"strings"
	"testing"
	"testing/iotest"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
)

func requireFileList(t *testing.T, text, path string, size int64, mime string) {
	t.Helper()
	start := strings.Index(text, "<list_of_files>")
	require.GreaterOrEqual(t, start, 0, "missing file list in %q", text)
	var list struct {
		XMLName xml.Name `xml:"list_of_files"`
		Files   []struct {
			Path string  `xml:"path,attr"`
			Size int64   `xml:"size,attr"`
			MIME *string `xml:"mime,attr"`
		} `xml:"file"`
	}
	decoder := xml.NewDecoder(strings.NewReader(text[start:]))
	require.NoError(t, decoder.Decode(&list))
	require.Len(t, list.Files, 1)
	assert.Equal(t, path, list.Files[0].Path)
	assert.Equal(t, size, list.Files[0].Size)
	require.NotNil(t, list.Files[0].MIME)
	assert.Equal(t, mime, *list.Files[0].MIME)
}

func TestProcessUpdate_DocumentEnqueuesFile(t *testing.T) {
	const payload = "pdf-bytes"
	for _, tt := range []struct {
		name, fileName, mime, wantName string
		chat                           tele.Chat
		wantType                       models.MsgType
	}{
		{"safe base and XML escaping", `../incoming\a&b.pdf`, "application/pdf", "a&b.pdf", tele.Chat{ID: privateChatID, Type: tele.ChatPrivate}, models.MsgTypePrivate},
		{"empty MIME", "readme", "", "readme", tele.Chat{ID: groupChatID, Type: tele.ChatGroup}, models.MsgTypeGroup},
		{"missing name", "", "application/pdf", "document.pdf", tele.Chat{ID: privateChatID, Type: tele.ChatPrivate}, models.MsgTypePrivate},
		{"invalid name", "..", "", "document", tele.Chat{ID: privateChatID, Type: tele.ChatPrivate}, models.MsgTypePrivate},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Chdir(t.TempDir())
			dl := &fakeDownloader{fileBytes: []byte(payload)}
			o, _, cap := newNativeIntakeRouter(t, dl)
			o.Bot.ProcessUpdate(tele.Update{Message: &tele.Message{
				ID:       8,
				Caption:  "a caption",
				Document: &tele.Document{FileID: "fid", MIME: tt.mime, FileName: tt.fileName},
				Sender:   dispatchUser(allowedUserID, "alice"),
				Chat:     &tt.chat,
			}})

			cars := cap.snapshot()
			require.Len(t, cars, 1, "a non-image document should reach the queue")
			path := fmt.Sprintf("./files/%d/8/%s", tt.chat.ID, tt.wantName)
			content, err := os.ReadFile(path)
			require.NoError(t, err)
			assert.Equal(t, payload, string(content))
			assert.Equal(t, []string{path}, cars[0].Files)
			assert.Empty(t, cars[0].Images)
			assert.Equal(t, tt.wantType, cars[0].MsgType)
			assert.True(t, strings.HasPrefix(cars[0].Msg.Text, "a caption\n"))
			requireFileList(t, cars[0].Msg.Text, path, int64(len(payload)), tt.mime)
			assert.Equal(t, 1, dl.fileCalls)
			assert.Empty(t, dl.downloadPath)
		})
	}
}

func TestProcessUpdate_DocumentReplyUsesOnlyLocalRegularFile(t *testing.T) {
	t.Chdir(t.TempDir())
	dl := &fakeDownloader{}
	o, _, cap := newNativeIntakeRouter(t, dl)
	sender := dispatchUser(allowedUserID, "alice")
	replied := &tele.Message{
		ID: 49, Caption: "original caption", Sender: sender,
		Document: &tele.Document{FileID: "previous", MIME: "application/pdf", FileName: "report.pdf"},
	}
	const path = "./files/111/49/report.pdf"
	assert.Equal(t, replied.Caption, buildRelatedMessage(privateChatID, replied))
	require.NoError(t, os.MkdirAll(path, 0o700))
	assert.Equal(t, replied.Caption, buildRelatedMessage(privateChatID, replied))
	require.NoError(t, os.Remove(path))
	require.NoError(t, os.WriteFile(path, []byte("report"), 0o600))

	o.Bot.ProcessUpdate(tele.Update{Message: &tele.Message{
		ID: 50, Text: "summarize the report", Sender: sender, ReplyTo: replied,
		Chat: &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate},
	}})
	cars := cap.snapshot()
	require.Len(t, cars, 1)
	assert.Equal(t, "summarize the report", cars[0].Msg.Text)
	assert.Empty(t, cars[0].Files)
	assert.True(t, strings.HasPrefix(cars[0].Msg.RelatedMsg, "original caption\n"))
	requireFileList(t, cars[0].Msg.RelatedMsg, path, int64(len("report")), "application/pdf")
	assert.Zero(t, dl.fileCalls)
}

func TestProcessUpdate_MixedAlbumWaitsForDocumentDownload(t *testing.T) {
	dir := withImagesDir(t)
	t.Chdir(t.TempDir())
	const payload = "media"
	dl := &fakeDownloader{fileBytes: []byte(payload)}
	o, _, cap := newNativeIntakeRouter(t, dl)
	t.Cleanup(o.albumBuffer.Stop)
	currentTimer := func() (uint64, *time.Timer) {
		t.Helper()
		o.albumBuffer.mu.Lock()
		defer o.albumBuffer.mu.Unlock()
		batch := o.albumBuffer.batches["mixed"]
		require.NotNil(t, batch)
		require.NotNil(t, batch.timer)
		return batch.generation, batch.timer
	}
	chat := &tele.Chat{ID: groupChatID, Type: tele.ChatGroup}
	sender := dispatchUser(allowedUserID, "alice")
	o.Bot.ProcessUpdate(tele.Update{Message: &tele.Message{
		ID: 8, AlbumID: "mixed", Sender: sender, Chat: chat, Photo: &tele.Photo{FileID: "photo"},
	}})
	generation, _ := currentTimer()
	dl.onFile = func() { o.albumBuffer.timerFired("mixed", generation) }
	o.Bot.ProcessUpdate(tele.Update{Message: &tele.Message{
		ID: 9, AlbumID: "mixed", Sender: sender, Chat: chat, Caption: "a mixed album",
		Document: &tele.Document{FileID: "doc", MIME: "text/plain", FileName: "note.txt"},
	}})

	generation, previousTimer := currentTimer()
	dl.downloadErr = errors.New("document download failed")
	o.Bot.ProcessUpdate(tele.Update{Message: &tele.Message{
		ID: 10, AlbumID: "mixed", Sender: sender, Chat: chat,
		Document: &tele.Document{FileID: "broken", MIME: "text/plain", FileName: "broken.txt"},
	}})
	_, rearmedTimer := currentTimer()
	require.NotSame(t, previousTimer, rearmedTimer, "failed album member must rearm the batch timer")
	require.Empty(t, cap.snapshot(), "failed album member must not flush the existing batch early")
	dl.onFile = nil
	o.Bot.ProcessUpdate(tele.Update{Message: &tele.Message{
		ID: 11, AlbumID: "failed-only", Sender: sender, Chat: chat,
		Document: &tele.Document{FileID: "broken", MIME: "text/plain", FileName: "broken.txt"},
	}})
	o.albumBuffer.flushAlbum("mixed")
	o.albumBuffer.flushAlbum("failed-only")

	cars := cap.snapshot()
	require.Len(t, cars, 1)
	path := fmt.Sprintf("./files/%d/9/note.txt", groupChatID)
	imagePath := fmt.Sprintf("%s/tg_%d_8.jpg", dir, groupChatID)
	assert.Equal(t, []string{path}, cars[0].Files)
	assert.Equal(t, []string{imagePath}, cars[0].Images)
	assert.Equal(t, models.MsgTypeGroup, cars[0].MsgType)
	assert.True(t, strings.HasPrefix(cars[0].Msg.Text, "a mixed album\n"))
	assert.Contains(t, cars[0].Msg.Text, buildImageListBlock([]string{imagePath}))
	requireFileList(t, cars[0].Msg.Text, path, int64(len(payload)), "text/plain")
}

func TestProcessUpdate_DocumentFailureKeepsCaptionAndNotifiesAddressedTurns(t *testing.T) {
	for _, tt := range []struct {
		name, caption, notice   string
		private, reply, mention bool
		messageSize             int64
		wantType                models.MsgType
	}{
		{name: "private stream fails after data", caption: "caption", notice: "document", private: true, wantType: models.MsgTypePrivate},
		{name: "private without caption", notice: "document", private: true},
		{name: "unaddressed group with caption", caption: "caption", wantType: models.MsgTypeGroup},
		{name: "reply known oversize", caption: "caption", notice: "128 MiB", reply: true, messageSize: maxDocumentSize + 1, wantType: models.MsgTypeReply},
		{name: "mention stream fails", caption: "@testbot caption", notice: "document", mention: true, wantType: models.MsgTypeMention},
	} {
		t.Run(tt.name, func(t *testing.T) {
			t.Chdir(t.TempDir())
			dl := &fakeDownloader{
				stream: io.MultiReader(strings.NewReader("partial content"), iotest.ErrReader(errors.New("stream failure detail"))),
			}
			o, api, cap := newNativeIntakeRouter(t, dl)
			chat := &tele.Chat{ID: groupChatID, Type: tele.ChatGroup}
			if tt.private {
				chat = &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate}
			}
			msg := &tele.Message{
				ID: 8, Caption: tt.caption, Sender: dispatchUser(allowedUserID, "alice"), Chat: chat,
				Document: &tele.Document{FileID: "fid", FileSize: tt.messageSize, FileName: "broken.txt", MIME: "text/plain"},
			}
			if tt.reply {
				msg.ReplyTo = botReplyMsg()
			}
			if tt.mention {
				msg.CaptionEntities = tele.Entities{mentionEntity(len("@testbot"))}
			}
			o.Bot.ProcessUpdate(tele.Update{Message: msg})

			if tt.messageSize > 0 {
				assert.Zero(t, dl.fileCalls, "known oversized files must not be streamed")
			} else {
				assert.Equal(t, 1, dl.fileCalls)
			}
			items, err := os.ReadDir(fmt.Sprintf("./files/%d/8", chat.ID))
			if !os.IsNotExist(err) {
				require.NoError(t, err)
				assert.Empty(t, items, "partial download must be removed")
			}
			cars := cap.snapshot()
			if tt.caption == "" {
				assert.Empty(t, cars)
			} else {
				require.Len(t, cars, 1)
				assert.Equal(t, tt.wantType, cars[0].MsgType)
				assert.Empty(t, cars[0].Files)
				assert.Contains(t, cars[0].Msg.Text, "caption")
				assert.NotContains(t, cars[0].Msg.Text, "<list_of_files>")
			}
			notices := api.requestsFor("sendMessage")
			if tt.notice == "" {
				assert.Empty(t, notices)
			} else {
				require.Len(t, notices, 1)
				message := notices[0].jsonField(t, "text")
				assert.Contains(t, strings.ToLower(message), strings.ToLower(tt.notice))
				assert.NotContains(t, message, "stream failure detail")
			}
		})
	}
}

func TestCopyDocument_EnforcesStreamingLimit(t *testing.T) {
	const atLimit = "1234"
	var dst strings.Builder
	size, err := copyDocument(&dst, strings.NewReader(atLimit), 4)
	require.NoError(t, err)
	assert.Equal(t, int64(4), size)
	assert.Equal(t, atLimit, dst.String())

	dst.Reset()
	_, err = copyDocument(&dst, strings.NewReader("12345"), 4)
	require.ErrorIs(t, err, errDocumentTooLarge)
}
