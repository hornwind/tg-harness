package tgrouter

import (
	"context"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"path"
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

// Scripted Bot API response bodies. Telegram signals flood control as
// HTTP 429 with a parameters.retry_after wait; telebot decodes that into
// tele.FloodError, an unknown-description 500 into a plain error, and the
// canonical "Internal Server Error" description into *tele.Error{Code:500}.
// RetryAfter values stay at 1 second (5 seconds only where the wait is
// cancelled early) so the suite keeps its runtime bounded.
const (
	apiOKMessage   = `{"ok":true,"result":{"message_id":1,"chat":{"id":1,"type":"private"},"date":1,"text":"ok"}}`
	apiFlood1s     = `{"ok":false,"error_code":429,"description":"Too Many Requests: retry after 1","parameters":{"retry_after":1}}`
	apiFlood5s     = `{"ok":false,"error_code":429,"description":"Too Many Requests: retry after 5","parameters":{"retry_after":5}}`
	apiInternal500 = `{"ok":false,"error_code":500,"description":"Internal Server Error"}`
	apiBadGateway  = `{"ok":false,"error_code":502,"description":"Bad Gateway"}`
	apiBadRequest  = `{"ok":false,"error_code":400,"description":"Bad Request: message text is empty"}`
	// A RetryAfter past sendMaxFloodWaitSec: terminal without any wait, and
	// the wrapped flood error must stay unrescuable (delivery unknown).
	apiFlood121 = `{"ok":false,"error_code":429,"description":"Too Many Requests: retry after 121","parameters":{"retry_after":121}}`
	// apiDropConn is a script entry that does not answer at all: the request
	// is recorded, then the raw connection is killed so the client sees a
	// transport error while the upload was already received.
	apiDropConn = "!drop-connection"
)

// scriptedAPI serves a fixed response script in arrival order (defaulting
// to success once exhausted) and records every request. okReqs holds the
// requests the script answered with success, so tests can assert on
// DELIVERED messages even while scripted failures are also being recorded.
type scriptedAPI struct {
	url    string
	mu     sync.Mutex
	reqs   []apiRequest
	okReqs []apiRequest
	script []string
	next   int
}

func newScriptedBotAPI(t *testing.T, script ...string) *scriptedAPI {
	t.Helper()
	s := &scriptedAPI{script: script}
	getMe := fmt.Sprintf(
		`{"ok":true,"result":{"id":%d,"is_bot":true,"first_name":"TestBot","username":"%s"}}`,
		fakeBotID, fakeBotUsername)

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		b, err := io.ReadAll(r.Body)
		if err != nil {
			t.Errorf("scripted api: read body: %v", err)
		}
		method := path.Base(r.URL.Path)
		resp := getMe
		if method != "getMe" {
			req := apiRequest{method: method, contentType: r.Header.Get("Content-Type"), body: b}
			s.mu.Lock()
			if s.next < len(s.script) {
				resp = s.script[s.next]
				s.next++
			}
			s.reqs = append(s.reqs, req)
			if resp == apiOKMessage {
				s.okReqs = append(s.okReqs, req)
			}
			s.mu.Unlock()
		}
		if resp == apiDropConn {
			// The request was fully read and recorded; killing the raw
			// connection leaves the client with a read error and no way to
			// know whether the send would have been accepted.
			hj, ok := w.(http.Hijacker)
			if !ok {
				t.Errorf("scripted api: ResponseWriter cannot hijack")
				return
			}
			conn, _, err := hj.Hijack()
			if err != nil {
				t.Errorf("scripted api: hijack: %v", err)
				return
			}
			_ = conn.Close()
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_, _ = io.WriteString(w, resp)
	}))
	t.Cleanup(srv.Close)
	s.url = srv.URL
	return s
}

// requestCount reports how many Bot API calls of one method were made.
func (s *scriptedAPI) requestCount(method string) int {
	s.mu.Lock()
	defer s.mu.Unlock()
	n := 0
	for _, r := range s.reqs {
		if r.method == method {
			n++
		}
	}
	return n
}

// deliveredTexts returns the "text" fields of the successfully delivered
// messages of one method, in order.
func (s *scriptedAPI) deliveredTexts(t *testing.T, method string) []string {
	t.Helper()
	s.mu.Lock()
	reqs := append([]apiRequest(nil), s.okReqs...)
	s.mu.Unlock()
	var out []string
	for _, r := range reqs {
		if r.method == method {
			out = append(out, r.jsonField(t, "text"))
		}
	}
	return out
}

// newScriptedBotRouter wires a routerOptions whose bot talks to the
// scripted fake API, with the global config pinned to the default parse
// mode (a nil config singleton would make getTelegramParseMode panic).
func newScriptedBotRouter(t *testing.T, script ...string) (*routerOptions, *scriptedAPI) {
	t.Helper()
	origCfg := config.GetConfig()
	t.Cleanup(func() { config.SetConfig(origCfg) })
	config.SetConfig(&config.Config{})

	api := newScriptedBotAPI(t, script...)
	bot, err := tele.NewBot(tele.Settings{
		URL:         api.url,
		Token:       "test",
		Synchronous: true,
	})
	require.NoError(t, err)
	return &routerOptions{Bot: bot}, api
}

// TestHandleQueueResponse_ChunkFloodError_Retried_NoDuplicateDelivery pins
// flood-loss recovery on the response path: chunk 2 hits a 429, the sender
// waits out the RetryAfter, retries, and the delivered log shows every
// chunk exactly once. Today the 429 is only logged, so chunk 2 is silently
// lost.
func TestHandleQueueResponse_ChunkFloodError_Retried_NoDuplicateDelivery(t *testing.T) {
	o, api := newScriptedBotRouter(t, apiOKMessage, apiFlood1s, apiOKMessage)

	body := strings.Repeat("a", 4100) // 4000 + 100: exactly two chunks
	o.handleQueueResponse(t.Context(), &models.Carriage{
		ChatID:  42,
		MsgType: models.MsgTypeIntervalResponse,
		Msg:     &models.Message{Text: body},
	})

	texts := api.deliveredTexts(t, "sendMessage")
	require.Len(t, texts, 2, "both chunks must be delivered; a 429 on one chunk must not lose it")
	assert.Equal(t, body, strings.Join(texts, ""), "delivered chunks must reproduce the response exactly once")
}

// sendOnce returns a fn for sendWithRetry that performs one real bot send
// against the scripted API, so the tests exercise telebot's actual error
// decoding (429 body -> tele.FloodError, canonical 500 -> *tele.Error).
func sendOnce(o *routerOptions) func() error {
	return func() error {
		_, err := o.Bot.Send(tele.ChatID(1), "hello")
		return err
	}
}

// TestSendWithRetry_FloodThenSuccess_HonorsRetryAfter pins the flood-wait
// contract: a 429 with retry_after 1 waits a full second before the retry,
// which then succeeds - two requests total.
func TestSendWithRetry_FloodThenSuccess_HonorsRetryAfter(t *testing.T) {
	o, api := newScriptedBotRouter(t, apiFlood1s)

	start := time.Now()
	err := sendWithRetry(t.Context(), "test part", sendOnce(o))
	elapsed := time.Since(start)

	require.NoError(t, err)
	assert.Equal(t, 2, api.requestCount("sendMessage"), "exactly one flood-hit request plus one retry")
	assert.GreaterOrEqual(t, elapsed, time.Second, "the RetryAfter window must be honored before retrying")
}

// TestSendWithRetry_NonCanonical502_Retries pins the status parsing: a 5xx
// whose description telebot does not map (a real gateway "Bad Gateway") is
// NOT decoded into *tele.Error - it surfaces as a plain error carrying the
// code only inside the message text, "telegram: Bad Gateway (502)". It is
// exactly the transient error class the server-error retry exists for, so
// it must still be retried.
func TestSendWithRetry_NonCanonical502_Retries(t *testing.T) {
	o, api := newScriptedBotRouter(t, apiBadGateway)

	err := sendWithRetry(t.Context(), "test part", sendOnce(o))

	require.NoError(t, err, "a non-canonical 502 is a transient server error and must be retried")
	assert.Equal(t, 2, api.requestCount("sendMessage"), "one failed attempt plus one retry")
}

// TestSendWithRetry_Permanent400_NoRetry pins the client-error contract: a
// 400 is permanent, so the send fails immediately with a single request.
func TestSendWithRetry_Permanent400_NoRetry(t *testing.T) {
	o, api := newScriptedBotRouter(t, apiBadRequest)

	start := time.Now()
	err := sendWithRetry(t.Context(), "test part", sendOnce(o))
	elapsed := time.Since(start)

	require.Error(t, err, "a 400 must surface as an error, not a silent retry loop")
	assert.Equal(t, 1, api.requestCount("sendMessage"), "a client error must never be retried")
	assert.Less(t, elapsed, time.Second, "no backoff may run for a terminal error")
}

// TestSendWithRetry_ServerError_StopsAtMaxAttempts pins the server-error
// contract: 5xx responses back off and retry until the attempt budget is
// exhausted, then the last error surfaces.
func TestSendWithRetry_ServerError_StopsAtMaxAttempts(t *testing.T) {
	o, api := newScriptedBotRouter(t, apiInternal500, apiInternal500, apiInternal500)

	err := sendWithRetry(t.Context(), "test part", sendOnce(o))

	require.Error(t, err, "persistent 5xx must exhaust the attempt budget and fail")
	assert.Equal(t, 3, api.requestCount("sendMessage"), "exactly sendMaxAttempts requests")
	var apiErr *tele.Error
	require.ErrorAs(t, err, &apiErr, "the final telebot error must remain inspectable through the wrapper")
	assert.Equal(t, 500, apiErr.Code)
}

// TestSendWithRetry_CtxCancelledDuringFloodWait_Returns pins the
// shutdown contract: a cancelled context aborts the flood wait, returns
// promptly with context.Canceled, and makes no further request.
func TestSendWithRetry_CtxCancelledDuringFloodWait_Returns(t *testing.T) {
	o, api := newScriptedBotRouter(t, apiFlood5s)

	ctx, cancel := context.WithCancel(t.Context())
	time.AfterFunc(100*time.Millisecond, cancel)

	start := time.Now()
	err := sendWithRetry(ctx, "test part", sendOnce(o))
	elapsed := time.Since(start)

	require.Error(t, err)
	assert.ErrorIs(t, err, context.Canceled, "cancelling during the flood wait must surface context.Canceled")
	assert.Equal(t, 1, api.requestCount("sendMessage"), "no second request may follow the cancellation")
	assert.Less(t, elapsed, 2*time.Second, "the wait must abort at cancellation, not run the full RetryAfter")
}

// TestDefiniteRejection_TruthTable pins the classification contract: only a
// Bot API 4xx Telegram actually returned proves the request was refused
// without delivery. Server errors and transport failures leave the delivery
// state unknown and must never authorize a rescue re-send that could
// duplicate uploaded media.
func TestDefiniteRejection_TruthTable(t *testing.T) {
	for _, tc := range []struct {
		name string
		err  error
		want bool
	}{
		{"decoded canonical 400", &tele.Error{Code: 400, Description: "Bad Request: message text is empty"}, true},
		{"decoded canonical 403", &tele.Error{Code: 403, Description: "Forbidden: bot was blocked by the user"}, true},
		{"non-canonical 400 in the message", errors.New("telegram: Bad Request: caption is too long (400)"), true},
		{"decoded canonical 500", &tele.Error{Code: 500, Description: "Internal Server Error"}, false},
		{"non-canonical 502 in the message", errors.New("telegram: Bad Gateway (502)"), false},
		{"transport read error", &url.Error{Op: "Post", URL: "http://127.0.0.1:1/bot/sendPhoto", Err: io.EOF}, false},
	} {
		t.Run(tc.name, func(t *testing.T) {
			assert.Equal(t, tc.want, definiteRejection(tc.err))
		})
	}
}

// TestDefiniteRejection_FloodErrors_NotRejection pins the flood exclusions
// against errors telebot really produces (a hand-built FloodError cannot
// exist: its inner *Error field is unexported). A genuine tele.FloodError
// and the wrapped error sendWithRetry returns when the wait exceeds the
// ceiling must both stay unrescuable: a dropped flood wait says nothing
// about whether the upload went through.
func TestDefiniteRejection_FloodErrors_NotRejection(t *testing.T) {
	t.Run("flood error value", func(t *testing.T) {
		o, _ := newScriptedBotRouter(t, apiFlood1s)

		err := sendOnce(o)()

		var flood tele.FloodError
		require.ErrorAs(t, err, &flood, "the scripted 429 must decode into a real tele.FloodError")
		assert.False(t, definiteRejection(err), "flood must never authorize a rescue re-send")
	})

	t.Run("flood wait over the ceiling", func(t *testing.T) {
		o, api := newScriptedBotRouter(t, apiFlood121)

		err := sendWithRetry(t.Context(), "test part", sendOnce(o))

		require.Error(t, err)
		assert.Equal(t, 1, api.requestCount("sendMessage"),
			"the ceiling check must abort before any wait or retry")
		assert.False(t, definiteRejection(err),
			"the ceiling wrapper ends in the flood's (429) and must not read as a definite rejection")
	})
}
