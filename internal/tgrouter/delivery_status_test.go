package tgrouter

import (
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/utils"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

// typingStops counts typing-indicator stop calls observed through the
// notifyStop seam. handleQueueResponse runs synchronously on the caller's
// goroutine, so an unsynchronized counter is race-free.
type typingStops struct {
	count      int
	lastChatID int64
}

// withStopCounter installs a counting notifyStop seam so tests can observe
// exactly when (and how often) the typing indicator is stopped. The
// deterministic seam tests for the single-terminal-stop contract land
// together with that contract's fix: the seam itself does not exist in the
// scattered-NotifyStop code, so the red run for the empty paths (zero
// stops observed) and the multi-chunk path (three scattered stops bypass
// the seam) is taken against the seam-staged, pre-fix code.
func withStopCounter(o *routerOptions) *typingStops {
	ts := &typingStops{}
	o.notifyStop = func(chatID int64) {
		ts.count++
		ts.lastChatID = chatID
	}
	return ts
}

// TestHandleQueueResponse_EmptyText_StopsTypingOnce pins the empty-response
// path: a response whose text is empty delivers nothing, but the typing
// indicator must still stop - otherwise it runs until the notifier's own
// two-minute timeout.
func TestHandleQueueResponse_EmptyText_StopsTypingOnce(t *testing.T) {
	o, api := newOutputImagesRouter(t)
	stops := withStopCounter(o)

	o.handleQueueResponse(t.Context(), &models.Carriage{
		ChatID:  42,
		MsgType: models.MsgTypeReply,
		Msg:     &models.Message{Text: ""},
	})

	assert.Equal(t, 1, stops.count, "an empty response must still stop the typing indicator exactly once")
	assert.Equal(t, int64(42), stops.lastChatID)
	assert.Empty(t, api.requestsFor("sendMessage"), "no text may be sent for an empty response")
}

// TestHandleQueueResponse_CleanupToEmpty_StopsTypingOnce pins the
// filtered-to-empty path: a response consisting solely of stripped markup
// (here: a thinking block) delivers nothing after cleanup, and the typing
// indicator must stop.
func TestHandleQueueResponse_CleanupToEmpty_StopsTypingOnce(t *testing.T) {
	const raw = "<think>internal reasoning only</think>"
	require.Empty(t, utils.CleanupMessage(raw),
		"test premise: the cleanup must strip the whole text")

	o, api := newOutputImagesRouter(t)
	stops := withStopCounter(o)

	o.handleQueueResponse(t.Context(), &models.Carriage{
		ChatID:  42,
		MsgType: models.MsgTypeReply,
		Msg:     &models.Message{Text: raw},
	})

	assert.Equal(t, 1, stops.count, "a response cleaned to empty must still stop the typing indicator exactly once")
	assert.Empty(t, api.requestsFor("sendMessage"))
}

// TestHandleQueueResponse_NilMsg_EarlyReturn_StopsTypingOnce pins the
// nil-message early return: the carriage is dropped, but the typing
// indicator must stop.
func TestHandleQueueResponse_NilMsg_EarlyReturn_StopsTypingOnce(t *testing.T) {
	o, _ := newOutputImagesRouter(t)
	stops := withStopCounter(o)

	o.handleQueueResponse(t.Context(), &models.Carriage{
		ChatID:  42,
		MsgType: models.MsgTypeReply,
		Msg:     nil,
	})

	assert.Equal(t, 1, stops.count, "a dropped carriage must still stop the typing indicator exactly once")
	assert.Equal(t, int64(42), stops.lastChatID)
}

// TestHandleQueueResponse_MultiChunk_StopsExactlyOnce pins the multi-chunk
// path: three delivered chunks must produce exactly one stop, not one per
// chunk.
func TestHandleQueueResponse_MultiChunk_StopsExactlyOnce(t *testing.T) {
	o, api := newOutputImagesRouter(t)
	stops := withStopCounter(o)

	body := strings.Repeat("a", 8100) // 4000 + 4000 + 100
	o.handleQueueResponse(t.Context(), &models.Carriage{
		ChatID:  42,
		MsgType: models.MsgTypeIntervalResponse,
		Msg:     &models.Message{Text: body},
	})

	texts := api.requestsFor("sendMessage")
	require.Len(t, texts, 3, "all three chunks must be delivered")
	assert.Equal(t, 1, stops.count, "a multi-chunk response must stop the typing indicator exactly once, not per chunk")
}

// TestHandleQueueResponse_AttachmentsOnly_StopOnce pins the
// attachments-only path: no text chunks, one document, exactly one stop.
func TestHandleQueueResponse_AttachmentsOnly_StopOnce(t *testing.T) {
	o, api := newOutputImagesRouter(t)
	stops := withStopCounter(o)

	o.handleQueueResponse(t.Context(), &models.Carriage{
		ChatID:  42,
		MsgType: models.MsgTypeReply,
		Msg:     &models.Message{Text: ""},
		Files:   writeTestImages(t, 1),
	})

	assert.Len(t, api.requestsFor("sendDocument"), 1, "the attachment must be delivered")
	assert.Equal(t, 1, stops.count, "an attachments-only response must stop the typing indicator exactly once")
}

// TestHandleQueueResponse_OutputImages_StopOnce pins the generated-image
// path: photo plus caption overflow text, exactly one stop at the end.
func TestHandleQueueResponse_OutputImages_StopOnce(t *testing.T) {
	o, api := newOutputImagesRouter(t)
	stops := withStopCounter(o)

	o.handleQueueResponse(t.Context(), outputImagesCarriage(
		writeTestImages(t, 1),
		&models.Message{Text: "your image"},
	))

	assert.Len(t, api.requestsFor("sendPhoto"), 1)
	assert.Equal(t, 1, stops.count, "an images response must stop the typing indicator exactly once")
}

// TestHandleQueueResponse_NotifierType_DoesNotStop is the exclusion guard:
// a notifier carriage drives the typing loop, so handling it must not stop
// the indicator for that chat.
func TestHandleQueueResponse_NotifierType_DoesNotStop(t *testing.T) {
	o, _ := newOutputImagesRouter(t)
	stops := withStopCounter(o)

	o.handleQueueResponse(t.Context(), &models.Carriage{
		ChatID:  42,
		MsgType: models.MsgTypeNotifier,
		Msg:     &models.Message{Text: ""},
	})

	assert.Zero(t, stops.count, "handling a notifier carriage must never stop the typing indicator")
}
