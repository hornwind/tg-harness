package tgrouter

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"mime"
	"mime/multipart"
	"net/http"
	"net/http/httptest"
	"os"
	"path"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/config"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
)

// apiRequest is one Bot API call observed by the recording fake server.
type apiRequest struct {
	method      string
	contentType string
	body        []byte
}

// fakeAPI records every Bot API method call, in arrival order, and answers
// each with a success result carrying a photo object (telebot's Photo.Send
// dereferences result.Photo after a successful send, so a photo-less result
// would make the client itself panic).
type fakeAPI struct {
	url      string
	mu       sync.Mutex
	requests []apiRequest
}

func (f *fakeAPI) record(method, contentType string, body []byte) {
	f.mu.Lock()
	defer f.mu.Unlock()
	f.requests = append(f.requests, apiRequest{method: method, contentType: contentType, body: body})
}

// snapshot copies the recorded requests so assertions never race the server.
func (f *fakeAPI) snapshot() []apiRequest {
	f.mu.Lock()
	defer f.mu.Unlock()
	return append([]apiRequest(nil), f.requests...)
}

// requestsFor filters the recording down to one Bot API method.
func (f *fakeAPI) requestsFor(method string) []apiRequest {
	var out []apiRequest
	for _, r := range f.snapshot() {
		if r.method == method {
			out = append(out, r)
		}
	}
	return out
}

func newRecordingBotAPI(t *testing.T) *fakeAPI {
	t.Helper()
	f := &fakeAPI{}
	getMe := fmt.Sprintf(
		`{"ok":true,"result":{"id":%d,"is_bot":true,"first_name":"TestBot","username":"%s"}}`,
		fakeBotID, fakeBotUsername)
	// A photo-bearing message: telebot's Photo.Send dereferences
	// result.Photo after a successful send, so a photo-less result would
	// make the client itself panic.
	const okMessage = `{"message_id":1,"chat":{"id":1,"type":"private"},"date":1,"photo":{"file_id":"f1","file_unique_id":"u1","width":1,"height":1}}`

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("fake api: read body: %v", err)
		}
		method := path.Base(r.URL.Path)
		f.record(method, r.Header.Get("Content-Type"), b)
		w.Header().Set("Content-Type", "application/json")
		switch method {
		case "getMe":
			_, _ = w.Write([]byte(getMe))
		case "sendSticker":
			_, _ = w.Write([]byte(`{"ok":true,"result":{"message_id":1,"chat":{"id":42,"type":"private"},"sticker":{"file_id":"sticker-file","file_unique_id":"unique","width":1,"height":1}}}`))
		case "sendMediaGroup":
			// SendAlbum decodes an ARRAY of messages - one per media item:
			// it indexes result[i] for every uploaded attach://i with no
			// bounds check, so a bare object or a short array panics or
			// errors the client-side response handling.
			n := mediaGroupSize(t, r.Header.Get("Content-Type"), b)
			results := make([]string, n)
			for i := range results {
				results[i] = okMessage
			}
			_, _ = fmt.Fprintf(w, `{"ok":true,"result":[%s]}`, strings.Join(results, ","))
		default:
			_, _ = fmt.Fprintf(w, `{"ok":true,"result":%s}`, okMessage)
		}
	}))
	t.Cleanup(srv.Close)
	f.url = srv.URL
	return f
}

// formValue extracts one field from a recorded multipart request.
func (r apiRequest) formValue(t *testing.T, field string) string {
	t.Helper()
	mediaType, params, err := mime.ParseMediaType(r.contentType)
	require.NoError(t, err)
	require.Equal(t, "multipart/form-data", mediaType, "method %s", r.method)
	mr := multipart.NewReader(bytes.NewReader(r.body), params["boundary"])
	for {
		part, err := mr.NextPart()
		if err == io.EOF {
			break
		}
		require.NoError(t, err)
		if part.FormName() == field {
			b, err := io.ReadAll(part)
			require.NoError(t, err)
			return string(b)
		}
	}
	return ""
}

// jsonField extracts one string field from a recorded JSON request.
func (r apiRequest) jsonField(t *testing.T, field string) string {
	t.Helper()
	var m map[string]any
	require.NoError(t, json.Unmarshal(r.body, &m), "method %s", r.method)
	v, ok := m[field].(string)
	require.True(t, ok, "method %s: field %q must be a string, got %#v", r.method, field, m[field])
	return v
}

// mediaEntries parses the sendMediaGroup media array of a recorded request.
func mediaEntries(t *testing.T, r apiRequest) []map[string]any {
	t.Helper()
	raw := r.formValue(t, "media")
	var entries []map[string]any
	require.NoError(t, json.Unmarshal([]byte(raw), &entries))
	return entries
}

// mediaGroupSize counts the media entries of a sendMediaGroup request body.
// Runs on the fake server's goroutine, so it reports errors through assert
// (FailNow is only legal on the test goroutine) and returns 0 on failure.
func mediaGroupSize(t *testing.T, contentType string, body []byte) int {
	t.Helper()
	mediaType, params, err := mime.ParseMediaType(contentType)
	if !assert.NoError(t, err) {
		return 0
	}
	if !assert.Equal(t, "multipart/form-data", mediaType) {
		return 0
	}
	mr := multipart.NewReader(bytes.NewReader(body), params["boundary"])
	for {
		part, err := mr.NextPart()
		if err == io.EOF {
			break
		}
		if !assert.NoError(t, err) {
			return 0
		}
		if part.FormName() == "media" {
			b, err := io.ReadAll(part)
			if !assert.NoError(t, err) {
				return 0
			}
			var entries []map[string]any
			if !assert.NoError(t, json.Unmarshal(b, &entries)) {
				return 0
			}
			return len(entries)
		}
	}
	assert.Fail(t, "sendMediaGroup request has no media field")
	return 0
}

// writeTestImages creates n small JPEG-named files; telebot uploads them
// from disk, so the bytes themselves are irrelevant.
func writeTestImages(t *testing.T, n int) []string {
	t.Helper()
	dir := t.TempDir()
	paths := make([]string, 0, n)
	for i := range n {
		p := filepath.Join(dir, fmt.Sprintf("img_%02d.jpg", i))
		require.NoError(t, os.WriteFile(p, []byte("not-a-real-jpeg"), 0o600))
		paths = append(paths, p)
	}
	return paths
}

// newOutputImagesRouter wires a routerOptions whose bot talks to the
// recording fake API. The global config is pinned to the default parse mode
// (no markup conversion) for the test's duration; without it the config
// singleton stays nil and getTelegramParseMode would nil-deref.
func newOutputImagesRouter(t *testing.T) (*routerOptions, *fakeAPI) {
	t.Helper()
	origCfg := config.GetConfig()
	t.Cleanup(func() { config.SetConfig(origCfg) })
	config.SetConfig(&config.Config{})

	api := newRecordingBotAPI(t)
	bot, err := tele.NewBot(tele.Settings{
		URL:         api.url,
		Token:       "test",
		Synchronous: true,
	})
	require.NoError(t, err)
	return &routerOptions{Bot: bot}, api
}

func outputImagesCarriage(images []string, msg *models.Message) *models.Carriage {
	return &models.Carriage{
		ChatID:  42,
		MsgType: models.MsgTypeOutputImages,
		Msg:     msg,
		Images:  images,
	}
}

// TestHandleQueueResponse_OutputImages_Single_DeliversPhotoWithCaption pins
// the normal generated-image path: one image must go out as a real sendPhoto
// carrying the caption, never as a one-item media group (Telegram rejects
// albums smaller than two items, so delivery would always fail).
func TestHandleQueueResponse_OutputImages_Single_DeliversPhotoWithCaption(t *testing.T) {
	o, api := newOutputImagesRouter(t)

	o.handleQueueResponse(t.Context(), outputImagesCarriage(
		writeTestImages(t, 1),
		&models.Message{Text: "here is your image"},
	))

	photos := api.requestsFor("sendPhoto")
	require.Len(t, photos, 1, "a single image must be delivered via sendPhoto")
	assert.Empty(t, api.requestsFor("sendMediaGroup"),
		"a single image must not be sent as a one-item media group; Telegram rejects it")
	assert.Contains(t, photos[0].formValue(t, "caption"), "here is your image")
}

// TestHandleQueueResponse_OutputImages_CaptionOver1024_CaptionBoundedAndRemainderSentAsText
// pins the caption bound: Telegram caps captions at 1024 characters, so a
// longer text must arrive as a bounded caption plus the remainder as plain
// text, with every character accounted for exactly once.
func TestHandleQueueResponse_OutputImages_CaptionOver1024_CaptionBoundedAndRemainderSentAsText(t *testing.T) {
	o, api := newOutputImagesRouter(t)

	// No separators: the splitter must fall back to a hard rune cut.
	const total = 2000
	body := strings.Repeat("a", total)
	o.handleQueueResponse(t.Context(), outputImagesCarriage(
		writeTestImages(t, 1),
		&models.Message{Text: body},
	))

	photos := api.requestsFor("sendPhoto")
	require.Len(t, photos, 1, "a single image must be delivered via sendPhoto")
	caption := photos[0].formValue(t, "caption")
	assert.LessOrEqual(t, len([]rune(caption)), 1024, "caption must respect Telegram's 1024 cap")

	var delivered strings.Builder
	delivered.WriteString(caption)
	texts := api.requestsFor("sendMessage")
	require.NotEmpty(t, texts, "the overflow past the caption cap must be sent as text")
	for _, r := range texts {
		delivered.WriteString(r.jsonField(t, "text"))
	}
	assert.Equal(t, body, delivered.String(),
		"caption plus overflow messages must reproduce the whole text exactly once")
}

// TestHandleQueueResponse_OutputImages_NilMsg_NoPanic pins the no-message
// shape: an images carriage without Msg must still deliver its photo (no
// caption, no panic).
func TestHandleQueueResponse_OutputImages_NilMsg_NoPanic(t *testing.T) {
	o, api := newOutputImagesRouter(t)

	require.NotPanics(t, func() {
		o.handleQueueResponse(t.Context(), outputImagesCarriage(writeTestImages(t, 1), nil))
	})

	photos := api.requestsFor("sendPhoto")
	require.Len(t, photos, 1, "the image must still be delivered without a Msg")
	assert.Empty(t, photos[0].formValue(t, "caption"), "no Msg means no caption")
}

// TestHandleQueueResponse_OutputImages_EmptyImages_NoPanicNoSend pins the
// empty-images shape: nothing may be sent and the handler must not panic.
func TestHandleQueueResponse_OutputImages_EmptyImages_NoPanicNoSend(t *testing.T) {
	o, api := newOutputImagesRouter(t)

	require.NotPanics(t, func() {
		o.handleQueueResponse(t.Context(), outputImagesCarriage(nil, &models.Message{Text: "attached"}))
	})

	// getMe is harness setup traffic; everything else is a delivery attempt.
	var deliveries []string
	for _, r := range api.snapshot() {
		if r.method != "getMe" {
			deliveries = append(deliveries, r.method)
		}
	}
	assert.Empty(t, deliveries, "no images means no delivery request may leave the router")
}

// TestHandleQueueResponse_OutputImages_MultipleImages_AllDelivered pins the
// many-images shape: every image must reach the media group, not just the
// first one.
func TestHandleQueueResponse_OutputImages_MultipleImages_AllDelivered(t *testing.T) {
	o, api := newOutputImagesRouter(t)

	o.handleQueueResponse(t.Context(), outputImagesCarriage(
		writeTestImages(t, 3),
		&models.Message{Text: "your images"},
	))

	groups := api.requestsFor("sendMediaGroup")
	require.Len(t, groups, 1)
	entries := mediaEntries(t, groups[0])
	assert.Len(t, entries, 3, "all three images must be in the media group")
	assert.Empty(t, api.requestsFor("sendPhoto"))
	assert.Equal(t, "your images", entries[0]["caption"], "the caption rides on the first group item")
}

// TestSendPhotos_Single_UsesSendPhotoNotMediaGroup pins the grouping
// contract at the sender: one photo is a plain sendPhoto (Telegram rejects
// one-item media groups), so sendMediaGroup must never fire.
func TestSendPhotos_Single_UsesSendPhotoNotMediaGroup(t *testing.T) {
	o, api := newOutputImagesRouter(t)

	o.sendPhotos(t.Context(), &models.Carriage{ChatID: 7, MsgType: models.MsgTypeOutputImages},
		writeTestImages(t, 1), transportChunk{Text: "a caption"})

	photos := api.requestsFor("sendPhoto")
	require.Len(t, photos, 1, "one photo must go out as sendPhoto")
	assert.Empty(t, api.requestsFor("sendMediaGroup"), "one photo must not form a media group")
	assert.Equal(t, "a caption", photos[0].formValue(t, "caption"))
}

// TestSendPhotos_Two_SendsValidMediaGroup pins the valid-album shape: two
// photos form exactly one sendMediaGroup whose media array holds both.
func TestSendPhotos_Two_SendsValidMediaGroup(t *testing.T) {
	o, api := newOutputImagesRouter(t)

	o.sendPhotos(t.Context(), &models.Carriage{ChatID: 7, MsgType: models.MsgTypeOutputImages},
		writeTestImages(t, 2), transportChunk{Text: "a caption"})

	groups := api.requestsFor("sendMediaGroup")
	require.Len(t, groups, 1)
	entries := mediaEntries(t, groups[0])
	assert.Len(t, entries, 2)
	assert.Empty(t, api.requestsFor("sendPhoto"))
	assert.Equal(t, "a caption", entries[0]["caption"], "the caption rides on the first item only")
	assert.Empty(t, entries[1]["caption"])
}

// TestSendPhotos_Eleven_SplitsTenAndOne pins the over-limit regrouping:
// eleven photos must leave as one valid ten-item album plus a plain
// sendPhoto for the remainder - never as an eleven-item album Telegram
// would reject. The caption rides on the first album only.
func TestSendPhotos_Eleven_SplitsTenAndOne(t *testing.T) {
	o, api := newOutputImagesRouter(t)

	o.sendPhotos(t.Context(), &models.Carriage{ChatID: 7, MsgType: models.MsgTypeOutputImages},
		writeTestImages(t, 11), transportChunk{Text: "a caption"})

	groups := api.requestsFor("sendMediaGroup")
	require.Len(t, groups, 1, "eleven photos form exactly one full album")
	entries := mediaEntries(t, groups[0])
	assert.Len(t, entries, 10, "the album holds ten items, the Telegram maximum")
	assert.Equal(t, "a caption", entries[0]["caption"])

	photos := api.requestsFor("sendPhoto")
	require.Len(t, photos, 1, "the eleventh photo goes out as a plain sendPhoto")
	assert.Empty(t, photos[0].formValue(t, "caption"), "only the first group carries the caption")
}

// TestSendPhotos_ParseModeKeptWithSendOptions pins the parse-mode contract:
// passing *SendOptions replaces the bot-level parse mode wholesale inside
// telebot, so sendPhotos must set it explicitly - a markup-rendered caption
// would otherwise leave without its parse mode and Telegram would show the
// escape characters as literal text.
func TestSendPhotos_ParseModeKeptWithSendOptions(t *testing.T) {
	o, api := newOutputImagesRouter(t)
	// The harness pins the default mode for other tests; this deployment
	// renders captions, so the mode must appear on the request. The harness
	// cleanup restores the saved config afterwards.
	config.SetConfig(&config.Config{ParseMode: "MarkdownV2"})

	o.sendPhotos(t.Context(), &models.Carriage{ChatID: 7, MsgType: models.MsgTypeOutputImages},
		writeTestImages(t, 1), transportChunk{Text: "rendered caption", Mode: tele.ModeMarkdownV2})
	o.sendPhotos(t.Context(), &models.Carriage{ChatID: 7, MsgType: models.MsgTypeOutputImages},
		writeTestImages(t, 2), transportChunk{Text: "rendered caption", Mode: tele.ModeMarkdownV2})

	photos := api.requestsFor("sendPhoto")
	require.Len(t, photos, 1)
	assert.Equal(t, "MarkdownV2", photos[0].formValue(t, "parse_mode"))

	groups := api.requestsFor("sendMediaGroup")
	require.Len(t, groups, 1)
	for i, e := range mediaEntries(t, groups[0]) {
		assert.Equal(t, "MarkdownV2", e["parse_mode"], "media entry %d", i)
	}
}

// TestStartResponseMonitoring_HandlerPanic_MonitorSurvives pins the monitor
// guard: a response handler that panics on one carriage must not kill the
// monitor goroutine - the next carriage is still dispatched.
func TestStartResponseMonitoring_HandlerPanic_MonitorSurvives(t *testing.T) {
	qi := NewQueueIntegration()

	// Two distinct chat queues so one monitor tick can drain both; unique
	// IDs keep the shared queue-pool singleton clean, and cleanup removes
	// the queues again.
	const (
		chatA int64 = -9100000001
		chatB int64 = -9100000002
	)
	carA := &models.Carriage{ChatID: chatA, MsgType: models.MsgTypeOutputImages}
	carB := &models.Carriage{ChatID: chatB, MsgType: models.MsgTypeOutputImages}
	require.NoError(t, qi.queuePool.GetChatQueue(chatA).Outputs.Offer(carA))
	require.NoError(t, qi.queuePool.GetChatQueue(chatB).Outputs.Offer(carB))
	// No queue cleanup needed: the chat IDs are unique per run and queue
	// deletion is no longer part of the pool's supported surface.

	dispatched := make(chan *models.Carriage, 2)
	handler := func(_ context.Context, c *models.Carriage) {
		dispatched <- c
		if c == carA {
			panic("simulated handler failure on a malformed carriage")
		}
	}

	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	go func() { _ = qi.StartResponseMonitoring(ctx, handler) }()

	// Ticker interval is one second; both carriages go out on the same or
	// consecutive ticks. Ten seconds is a generous ceiling.
	for range 2 {
		select {
		case <-dispatched:
		case <-time.After(10 * time.Second):
			t.Fatal("monitor did not dispatch both carriages within 10s; the first handler panic killed it")
		}
	}
}
