package tgrouter

import (
	"bytes"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"sync"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
)

// TestSendDocuments_SingleKeepsFileName reproduces the nameless-document
// bug: tele.FromDisk defaults the multipart filename to the on-disk base
// name, but the media pipeline overwrites that default with the exported
// (empty) FileName field, so the upload arrives as filename="" and
// Telegram shows a generic document named "file" with no extension. The
// on-disk name must survive the send.
func TestSendDocuments_SingleKeepsFileName(t *testing.T) {
	var mu sync.Mutex
	var body []byte
	var contentType string

	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("fake api: read body: %v", err)
		}
		mu.Lock()
		body = b
		contentType = r.Header.Get("Content-Type")
		mu.Unlock()
		w.Header().Set("Content-Type", "application/json")
		_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":1,"chat":{"id":1,"type":"private"},"date":1}}`))
	}))
	t.Cleanup(server.Close)

	bot, err := tele.NewBot(tele.Settings{
		URL:   server.URL,
		Token: "test",
	})
	require.NoError(t, err)

	o := &routerOptions{Bot: bot}

	dir := t.TempDir()
	path := filepath.Join(dir, "smoke-Master_Plan.md")
	require.NoError(t, os.WriteFile(path, []byte("# plan\n"), 0o600))

	carriage := &models.Carriage{
		ChatID:  1,
		MsgType: models.MsgTypeIntervalResponse,
	}

	o.sendDocuments(t.Context(), carriage, []string{path})

	mu.Lock()
	defer mu.Unlock()
	require.NotEmpty(t, body, "a request must have reached the fake API")

	mediaType, params, err := mime.ParseMediaType(contentType)
	require.NoError(t, err)
	require.Equal(t, "multipart/form-data", mediaType)

	var docPart *multipart.Part
	mr := multipart.NewReader(bytes.NewReader(body), params["boundary"])
	for {
		part, err := mr.NextPart()
		if err == io.EOF {
			break
		}
		require.NoError(t, err)
		if part.FormName() == "document" {
			docPart = part
			break
		}
	}
	require.NotNil(t, docPart, "request must contain a document part")
	assert.Equal(t, "smoke-Master_Plan.md", docPart.FileName(),
		"multipart filename must be the on-disk base name, not empty")
}
