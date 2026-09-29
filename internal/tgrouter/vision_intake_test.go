package tgrouter

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
)

// fakeDownloader implements imageDownloader for tests. It writes a marker
// file to localPath so the test can assert the file landed at the expected
// name without a real Telegram connection. partialBytes, when set together
// with downloadErr, leaves a truncated file behind before failing, mirroring
// a download that died mid-transfer.
type fakeDownloader struct {
	fileBytes    []byte
	resolveErr   error
	downloadErr  error
	downloadPath string
	partialBytes []byte
}

func (f *fakeDownloader) FileByID(fileID string) (tele.File, error) {
	if f.resolveErr != nil {
		return tele.File{}, f.resolveErr
	}
	return tele.File{FileID: fileID}, nil
}

func (f *fakeDownloader) Download(file *tele.File, localPath string) error {
	if f.downloadErr != nil {
		if len(f.partialBytes) > 0 {
			if err := os.MkdirAll(filepath.Dir(localPath), 0o755); err != nil {
				return err
			}
			if err := os.WriteFile(localPath, f.partialBytes, 0o644); err != nil {
				return err
			}
			f.downloadPath = localPath
		}
		return f.downloadErr
	}
	f.downloadPath = localPath
	if err := os.MkdirAll(filepath.Dir(localPath), 0o755); err != nil {
		return err
	}
	return os.WriteFile(localPath, f.fileBytes, 0o644)
}

// fakeCtx is a minimal tele.Context for the intake handler tests. It embeds
// the interface so only the methods the handler uses need to be provided;
// all others panic if unexpectedly called. There is deliberately no Accept
// method: Accept is a payment-only API that errors on ordinary messages, so
// any handler call to it must fail loudly here instead of being masked.
type fakeCtx struct {
	tele.Context
	msg  *tele.Message
	chat *tele.Chat
}

func (f *fakeCtx) Message() *tele.Message { return f.msg }
func (f *fakeCtx) Chat() *tele.Chat       { return f.chat }

// capture holds the last enqueued carriage during a test.
type capture struct {
	last *models.Carriage
}

// newIntakeRouterCapture wires a routerOptions with a fake downloader and a
// capture-only queue (via the QueueIntegration.sendFunc test seam). The
// returned capture holds the last enqueued carriage.
func newIntakeRouterCapture(t *testing.T, dl imageDownloader) (*routerOptions, *capture) {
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
	}, cap
}

func TestImageIntake_Photo_DownloadsAndEnqueues(t *testing.T) {
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })

	const chatID int64 = 111
	const msgID = 222
	o, cap := newIntakeRouterCapture(t, &fakeDownloader{fileBytes: []byte("jpeg-bytes")})

	c := &fakeCtx{
		msg: &tele.Message{
			ID:      msgID,
			Caption: "a photo caption",
			Photo: &tele.Photo{
				File: tele.File{FileID: "fid-photo"},
			},
			Sender: &tele.User{Username: "alice"},
		},
		chat: &tele.Chat{ID: chatID, Type: tele.ChatPrivate},
	}

	err := o.imageIntakeHandler(context.Background(), c, false)
	require.NoError(t, err)

	expected := filepath.Join(tmp, "tg_111_222.jpg")
	assert.FileExists(t, expected)
	require.NotNil(t, cap.last)
	assert.Equal(t, []string{expected}, cap.last.Images)
	assert.Equal(t, chatID, cap.last.ChatID)
	assert.Equal(t, models.MsgTypePrivate, cap.last.MsgType)
	// TASK-007: caption is followed by the <list_of_images> block, which carries
	// the rendered image path the model echoes back to vision_analyze.
	assert.True(t, strings.HasPrefix(cap.last.Msg.Text, "a photo caption"))
	assert.Contains(t, cap.last.Msg.Text, "<list_of_images>")
	assert.Contains(t, cap.last.Msg.Text, "</list_of_images>")
	assert.Contains(t, cap.last.Msg.Text, expected)
}

func TestImageIntake_ImageOnly_NoCaption(t *testing.T) {
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })

	o, cap := newIntakeRouterCapture(t, &fakeDownloader{fileBytes: []byte("jpeg-bytes")})

	c := &fakeCtx{
		msg: &tele.Message{
			ID:     5,
			Photo:  &tele.Photo{File: tele.File{FileID: "fid"}},
			Sender: &tele.User{Username: "bob"},
		},
		chat: &tele.Chat{ID: 7, Type: tele.ChatPrivate},
	}

	err := o.imageIntakeHandler(context.Background(), c, false)
	require.NoError(t, err)

	require.NotNil(t, cap.last)
	// Image-only (no caption): Text is exactly the <list_of_images> block,
	// no leading newline / empty caption prefix.
	expectedPath := filepath.Join(tmp, "tg_7_5.jpg")
	assert.Equal(t, buildImageListBlock([]string{expectedPath}), cap.last.Msg.Text)
	assert.Contains(t, cap.last.Msg.Text, "<list_of_images>")
	assert.FileExists(t, expectedPath)
}

func TestImageIntake_Document_NonImageMIME_Ignored(t *testing.T) {
	dl := &fakeDownloader{fileBytes: []byte("pdf-bytes")}
	o, cap := newIntakeRouterCapture(t, dl)

	c := &fakeCtx{
		msg: &tele.Message{
			ID:       9,
			Document: &tele.Document{File: tele.File{FileID: "fid"}, MIME: "application/pdf", FileName: "doc.pdf"},
			Sender:   &tele.User{Username: "carol"},
		},
		chat: &tele.Chat{ID: 10, Type: tele.ChatPrivate},
	}

	err := o.imageIntakeHandler(context.Background(), c, true)
	require.NoError(t, err)
	assert.Nil(t, cap.last, "non-image document must not enqueue")
	assert.Empty(t, dl.downloadPath, "non-image document must not download")
}

func TestImageIntake_Document_ImageMIME_Processed(t *testing.T) {
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })

	o, cap := newIntakeRouterCapture(t, &fakeDownloader{fileBytes: []byte("png-bytes")})

	c := &fakeCtx{
		msg: &tele.Message{
			ID:       33,
			Document: &tele.Document{File: tele.File{FileID: "fid"}, MIME: "image/png", FileName: "pic.PNG"},
			Sender:   &tele.User{Username: "dave"},
		},
		chat: &tele.Chat{ID: 44, Type: tele.ChatPrivate},
	}

	err := o.imageIntakeHandler(context.Background(), c, true)
	require.NoError(t, err)
	assert.FileExists(t, filepath.Join(tmp, "tg_44_33.PNG"))
	require.NotNil(t, cap.last)
	assert.Equal(t, []string{filepath.Join(tmp, "tg_44_33.PNG")}, cap.last.Images)
}

func TestImageIntake_CreatesImagesDir(t *testing.T) {
	tmp := t.TempDir()
	target := filepath.Join(tmp, "nested", "images")
	orig := imagesDir
	imagesDir = target
	t.Cleanup(func() { imagesDir = orig })

	o, cap := newIntakeRouterCapture(t, &fakeDownloader{fileBytes: []byte("jpeg-bytes")})

	_, err := os.Stat(target)
	require.True(t, os.IsNotExist(err), "precondition: images dir absent")

	c := &fakeCtx{
		msg: &tele.Message{
			ID:     1,
			Photo:  &tele.Photo{File: tele.File{FileID: "fid"}},
			Sender: &tele.User{Username: "x"},
		},
		chat: &tele.Chat{ID: 2, Type: tele.ChatPrivate},
	}

	err = o.imageIntakeHandler(context.Background(), c, false)
	require.NoError(t, err)
	assert.DirExists(t, target)
	assert.FileExists(t, filepath.Join(target, "tg_2_1.jpg"))
	require.NotNil(t, cap.last)
}

func TestImageIntake_CancelledContext_NoDownload(t *testing.T) {
	dl := &fakeDownloader{fileBytes: []byte("jpeg-bytes")}
	o, cap := newIntakeRouterCapture(t, dl)

	ctx, cancel := context.WithCancel(context.Background())
	cancel()

	c := &fakeCtx{
		msg: &tele.Message{
			ID:     1,
			Photo:  &tele.Photo{File: tele.File{FileID: "fid"}},
			Sender: &tele.User{Username: "x"},
		},
		chat: &tele.Chat{ID: 2, Type: tele.ChatPrivate},
	}

	err := o.imageIntakeHandler(ctx, c, false)
	require.NoError(t, err)
	assert.Empty(t, dl.downloadPath, "cancelled context must not trigger a download")
	assert.Nil(t, cap.last, "cancelled context must not enqueue")
}

// ---------------------------------------------------------------------------
// Intake failure notification (addressed requests only)
// ---------------------------------------------------------------------------
//
// These tests drive the handler through a native telebot context against the
// recording fake Bot API: the failure notice is a real sendMessage, so both
// its content and its absence are observable.

// addressedPhoto builds a native context for a captioned private-chat photo:
// an addressed request, which must produce a user notice on failure.
func addressedPhoto(o *routerOptions, msgID int) tele.Context {
	return nativeCtx(o.Bot, &tele.Message{
		ID:      msgID,
		Caption: "what is this?",
		Photo:   &tele.Photo{FileID: "fid"},
		Sender:  dispatchUser(allowedUserID, "alice"),
		Chat:    &tele.Chat{ID: privateChatID, Type: tele.ChatPrivate},
	})
}

// TestImageIntake_ResolveFailure_AddressedRequest_NotifiesUser_NoEnqueue
// pins the resolve-failure contract: the user who asked something about the
// image gets a plain-text notice, and no carriage is enqueued.
func TestImageIntake_ResolveFailure_AddressedRequest_NotifiesUser_NoEnqueue(t *testing.T) {
	withImagesDir(t)
	dl := &fakeDownloader{resolveErr: errors.New("file not found")}
	o, api, cap := newNativeIntakeRouter(t, dl)

	err := o.imageIntakeHandler(t.Context(), addressedPhoto(o, 301), false)
	require.NoError(t, err, "an intake failure is logged and notified, never propagated")
	assert.Empty(t, cap.snapshot(), "a failed resolve must not enqueue")

	notices := api.requestsFor("sendMessage")
	require.Len(t, notices, 1, "an addressed request must produce exactly one user notice")
	// The notice must be the static constant: interpolating the failure cause
	// would leak the bot token, which telebot embeds in the file-download
	// error URL, straight into the chat.
	assert.Equal(t, intakeFailureNotice, notices[0].jsonField(t, "text"))
	assert.NotContains(t, notices[0].jsonField(t, "text"), "file not found",
		"the failure cause belongs in the error logs, never in user-visible text")
	assert.NotContains(t, string(notices[0].body), "parse_mode",
		"the notice is plain text in every parse-mode configuration")
}

// TestImageIntake_DownloadFailure_CleansPartialFile_AndNotifies pins the
// download-failure contract: a truncated file left by the failed download is
// removed (the vision tool must never analyze a half-written image), the
// addressed user is notified, and nothing is enqueued.
func TestImageIntake_DownloadFailure_CleansPartialFile_AndNotifies(t *testing.T) {
	tmp := withImagesDir(t)
	dl := &fakeDownloader{
		downloadErr:  errors.New("connection reset"),
		partialBytes: []byte("half-a-jpeg"),
	}
	o, api, cap := newNativeIntakeRouter(t, dl)

	err := o.imageIntakeHandler(t.Context(), addressedPhoto(o, 302), false)
	require.NoError(t, err)
	assert.Empty(t, cap.snapshot(), "a failed download must not enqueue")
	assert.NoFileExists(t, filepath.Join(tmp, "tg_111_302.jpg"),
		"a truncated download must be removed")
	require.Len(t, api.requestsFor("sendMessage"), 1, "an addressed request must notify the user")
}

// TestImageIntake_MkdirFailure_Notifies pins the directory-failure contract:
// when imagesDir cannot be created, the addressed user is still notified and
// nothing is enqueued.
func TestImageIntake_MkdirFailure_Notifies(t *testing.T) {
	// imagesDir occupied by a regular file: MkdirAll must fail.
	blocker := filepath.Join(t.TempDir(), "not-a-directory")
	require.NoError(t, os.WriteFile(blocker, []byte("x"), 0o644))
	orig := imagesDir
	imagesDir = blocker
	t.Cleanup(func() { imagesDir = orig })

	o, api, cap := newNativeIntakeRouter(t, &fakeDownloader{fileBytes: []byte("jpeg")})

	err := o.imageIntakeHandler(t.Context(), addressedPhoto(o, 303), false)
	require.NoError(t, err)
	assert.Empty(t, cap.snapshot(), "a failed mkdir must not enqueue")
	require.Len(t, api.requestsFor("sendMessage"), 1, "an addressed request must notify the user")
}

// TestImageIntake_UnaddressedFailure_Silent pins the no-spam policy: a group
// photo with no caption and no reply addresses nobody, so its failure stays
// log-only - one notice per photo would flood group chats.
func TestImageIntake_UnaddressedFailure_Silent(t *testing.T) {
	withImagesDir(t)
	dl := &fakeDownloader{resolveErr: errors.New("file not found")}
	o, api, cap := newNativeIntakeRouter(t, dl)

	c := nativeCtx(o.Bot, &tele.Message{
		ID:     304,
		Photo:  &tele.Photo{FileID: "fid"},
		Sender: dispatchUser(allowedUserID, "alice"),
		Chat:   &tele.Chat{ID: groupChatID, Type: tele.ChatGroup},
	})

	err := o.imageIntakeHandler(t.Context(), c, false)
	require.NoError(t, err)
	assert.Empty(t, cap.snapshot(), "a failed resolve must not enqueue")
	assert.Empty(t, api.requestsFor("sendMessage"), "an unaddressed group photo must not notify")
}
