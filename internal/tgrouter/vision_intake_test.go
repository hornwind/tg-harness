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
// name without a real Telegram connection.
type fakeDownloader struct {
	fileBytes     []byte
	resolveErr   error
	downloadErr  error
	downloadPath string
}

func (f *fakeDownloader) FileByID(fileID string) (tele.File, error) {
	if f.resolveErr != nil {
		return tele.File{}, f.resolveErr
	}
	return tele.File{FileID: fileID}, nil
}

func (f *fakeDownloader) Download(file *tele.File, localPath string) error {
	if f.downloadErr != nil {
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
// all others panic if unexpectedly called.
type fakeCtx struct {
	tele.Context
	msg  *tele.Message
	chat *tele.Chat
}

func (f *fakeCtx) Message() *tele.Message  { return f.msg }
func (f *fakeCtx) Chat() *tele.Chat        { return f.chat }
func (f *fakeCtx) Accept(_ ...string) error { return nil }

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

func TestImageIntake_DownloadFailure_NoPanic(t *testing.T) {
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })

	dl := &fakeDownloader{downloadErr: errors.New("file too large")}
	o, cap := newIntakeRouterCapture(t, dl)

	c := &fakeCtx{
		msg: &tele.Message{
			ID:     1,
			Photo:  &tele.Photo{File: tele.File{FileID: "fid"}},
			Sender: &tele.User{Username: "x"},
		},
		chat: &tele.Chat{ID: 2, Type: tele.ChatPrivate},
	}

	err := o.imageIntakeHandler(context.Background(), c, false)
	require.NoError(t, err, "download failure is best-effort, not an error")
	assert.Nil(t, cap.last, "failed download must not enqueue")
}
