package tgrouter

import (
	"context"
	"errors"
	"fmt"
	"strconv"
	"strings"
	"time"

	"github.com/hornwind/tg-harness/pkg/logging"
	tele "gopkg.in/telebot.v4"
)

const (
	// sendMaxAttempts bounds how many times one outbound send is attempted.
	// Telegram's transient failures (flood waits, 5xx) normally clear within
	// one or two retries; beyond that the failure is treated as terminal so
	// the remaining parts of a response still go out.
	sendMaxAttempts = 3
	// sendRetryDelay is the backoff between attempts after a server error.
	sendRetryDelay = 1 * time.Second
	// sendMaxFloodWaitSec caps how long a flood wait is honored. A RetryAfter
	// beyond it means Telegram is asking for minutes of silence, and parking
	// the delivery goroutine that long does more harm than dropping the part.
	sendMaxFloodWaitSec = 120
)

// sendWithRetry invokes fn up to sendMaxAttempts. A tele.FloodError waits
// exactly RetryAfter seconds (a wait longer than sendMaxFloodWaitSec is
// terminal instead) and retries; a server error (status >= 500, however
// telebot shapes it) retries after sendRetryDelay; anything else -
// including every 4xx - never retries. All waits are ctx-aware: a cancelled
// context aborts the wait and the part is reported as undelivered. part
// names the outbound piece for error context (e.g. "text chunk 2 of 3").
func sendWithRetry(ctx context.Context, part string, fn func() error) error {
	var err error
	for attempt := 1; attempt <= sendMaxAttempts; attempt++ {
		if ctxErr := ctx.Err(); ctxErr != nil {
			return fmt.Errorf("send of %s not attempted, context done: %w", part, ctxErr)
		}
		if err = fn(); err == nil {
			return nil
		}
		// After the last attempt no wait can lead to another try, so skip
		// the backoff and report immediately.
		lastAttempt := attempt == sendMaxAttempts
		var flood tele.FloodError
		if errors.As(err, &flood) {
			if flood.RetryAfter > sendMaxFloodWaitSec {
				return fmt.Errorf(
					"send of %s failed: flood wait of %d seconds exceeds the %d second ceiling, dropping the part: %w",
					part, flood.RetryAfter, sendMaxFloodWaitSec, err)
			}
			if lastAttempt {
				break
			}
			if !sleepCtx(ctx, time.Duration(flood.RetryAfter)*time.Second) {
				return fmt.Errorf("send of %s abandoned during flood wait: %w", part, ctx.Err())
			}
			continue
		}
		if code, isAPI := apiStatusCode(err); isAPI && code >= 500 {
			if lastAttempt {
				break
			}
			if !sleepCtx(ctx, sendRetryDelay) {
				return fmt.Errorf("send of %s abandoned during retry backoff: %w", part, ctx.Err())
			}
			continue
		}
		return err
	}
	return fmt.Errorf("send of %s failed after %d attempts: %w", part, sendMaxAttempts, err)
}

// apiStatusCode extracts the HTTP status code of a Telegram API error.
// Canonical errors carry it in *tele.Error.Code; descriptions telebot does
// not know (a real "502 Bad Gateway" or "504 Gateway Timeout" from a
// gateway) surface as plain errors whose only machine-readable trace is the
// trailing parenthesized code telebot formats into every API error message.
// Without parsing it, the transient gateway errors the 5xx retry rule
// exists for would never be retried.
func apiStatusCode(err error) (int, bool) {
	var apiErr *tele.Error
	if errors.As(err, &apiErr) {
		return apiErr.Code, true
	}
	msg := err.Error()
	if !strings.HasSuffix(msg, ")") {
		return 0, false
	}
	open := strings.LastIndexByte(msg, '(')
	if open < 0 {
		return 0, false
	}
	code, convErr := strconv.Atoi(msg[open+1 : len(msg)-1])
	if convErr != nil {
		return 0, false
	}
	return code, true
}

// definiteRejection reports whether err is a Bot API failure Telegram
// definitely returned in the 4xx range other than flood. Such a rejection
// proves the request was refused without delivery, so re-sending the same
// media cannot duplicate it. Flood (429) is excluded because sendWithRetry
// owns the wait-and-ceiling policy for it; 5xx and transport errors are
// excluded because the upload may already have been accepted by the time
// they surface. The status comes from apiStatusCode rather than a raw
// errors.As: non-canonical 4xx rejections (a real "caption is too long")
// surface as plain errors whose only code trace is the trailing
// parenthesized status.
func definiteRejection(err error) bool {
	code, isAPI := apiStatusCode(err)
	return isAPI && code >= 400 && code < 500 && code != 429
}

// sleepCtx blocks for d unless ctx completes first. It reports whether the
// full delay elapsed; false means the context is done and the caller should
// abandon the remaining sends of the current delivery (shutdown). Abandoning
// between sends never duplicates a send: each part is sent exactly once and
// only the not-yet-sent parts are skipped.
func sleepCtx(ctx context.Context, d time.Duration) bool {
	if d <= 0 {
		return ctx.Err() == nil
	}
	timer := time.NewTimer(d)
	defer timer.Stop()
	select {
	case <-ctx.Done():
		return false
	case <-timer.C:
		return true
	}
}

// paceOrAbort sleeps the inter-send pause between consecutive sends of one
// delivery. It reports true when the context completed during the pause,
// after logging the abandonment point (parts sent vs planned) so a shutdown
// delivery gap is diagnosable; the caller must then stop sending. A caller
// that returns on true logs at most one abandonment per sequence.
func paceOrAbort(ctx context.Context, log *logging.Logger, sent, total int, part string) bool {
	if sleepCtx(ctx, interSendPause) {
		return false
	}
	log.WithInt("sent", sent).
		WithInt("total", total).
		WithString("part", part).
		Warn("delivery abandoned: context done, remaining parts will not be sent")
	return true
}
