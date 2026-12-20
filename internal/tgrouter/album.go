package tgrouter

import (
	"context"
	"fmt"
	"sync"
	"sync/atomic"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/logging"
	goopenai "github.com/sashabaranov/go-openai"
	tele "gopkg.in/telebot.v4"
)

// albumFlushDelay is the debounce window for collecting a Telegram media group.
// It is reset on every arriving photo of an album; when it expires with no new
// photo, the buffered album flushes as a single carriage. Telegram sends no
// end-of-album signal, so this quiet-period detection is how we know the burst
// is complete.
//
// 3s was chosen (up from 1.0s) to absorb slow photo delivery on mobile and
// avoid splitting a single album into two carriages (a 1.0s window occasionally
// fired mid-burst under network jitter). Telegram's own media-group burst is
// typically <1s, so 3s still flushes promptly.
//
// Package var (not const) so tests may shorten it, but tests should prefer
// calling flushAlbum directly: that bypasses the real timer entirely and keeps
// the suite deterministic (no real sleeps).
var albumFlushDelay = 3 * time.Second

// albumFile is one buffered photo of an album: its on-disk local path and the
// originating Telegram message ID (kept for diagnostics; the leader's ID is
// what the flushed carriage reports).
type albumFile struct {
	localPath string
	msgID     int
}

// albumGeneration sequences debounce-timer armings across ALL albums from
// one atomic counter. A per-batch counter would restart at the same values
// for a replacement batch created under a reused AlbumID after a flush, and
// a stale callback carrying the old batch's first generation would then
// match the replacement batch and flush it prematurely. Global sequencing
// makes every arming's generation unique, so a callback can only ever match
// the exact arming it came from.
var albumGeneration atomic.Uint64

// albumBatch is the buffered state for one Telegram media group, keyed by
// AlbumID. The chat fields are captured from the leader (first) photo; they are
// identical across an album sent from one chat, so capturing once is correct.
type albumBatch struct {
	chatID          int64
	recipient       string
	chatType        models.MsgType
	sender          string
	leaderMsgID     int
	files           []albumFile
	caption         string // first non-empty caption in arrival order
	forwarded       forwardTag
	replyToBot      bool   // leader's reply-to-bot flag (parity with single-photo intake)
	replyToText     string // leader's related message, including any available image path
	relatedSticker  *models.StickerMetadata
	captionEntities tele.Entities
	timer           *time.Timer
	// generation is the sequencing value of the most recent timer arming;
	// timerFired flushes only when its captured generation still matches.
	generation uint64
}

// albumBuffer collects Telegram album (media-group) photos and flushes each
// album as one carriage. It is safe for concurrent use: OnPhoto/OnDocument
// updates for different albums (and even the same album) may arrive on
// different worker goroutines.
//
// Lifecycle: the per-album debounce timer is a one-shot time.AfterFunc armed
// FRESH on every arriving photo (the previous timer is stopped, never Reset).
// Reset cannot recall a callback that already fired and is parked on the
// mutex, and the Reset/expiry race can leave the timer dead, so the renewed
// batch would flush early or never. Instead every arming carries a unique
// generation: on fire, timerFired flushes only when the batch still exists
// and its generation matches the arming (checked atomically with the
// extraction), which neutralizes stale callbacks.
// flushAlbum deletes the map entry before enqueuing, so a late-arriving photo
// (rare; telebot delivers albums in order) starts a fresh batch instead of
// appending to a flushed one. Pending batches are abandoned
// on shutdown via Stop (never enqueued, so no orphan carriages) - documented v1
// behavior. Stop stops every armed timer and drops the buffered batches without
// calling flushAlbum / without enqueuing, then waits out any flush already past
// batch extraction, so Stop returning guarantees no further enqueue.
type albumBuffer struct {
	mu       sync.Mutex
	batches  map[string]*albumBatch
	router   *routerOptions // reaches queueIntegration at flush time
	stopped  bool           // set by Stop; add and flushAlbum reject once set
	inFlight sync.WaitGroup // flushes between batch extraction and enqueue
}

func newAlbumBuffer(router *routerOptions) *albumBuffer {
	return &albumBuffer{
		batches: make(map[string]*albumBatch),
		router:  router,
	}
}

// Stop abandons every pending album batch: it stops each armed debounce timer
// and drops the buffered photos without enqueuing them. This implements the
// documented v1 shutdown behavior ("pending batches are abandoned on shutdown,
// never enqueued, so no orphan carriages"): a tearing-down queue must not
// receive carriages whose downloads already succeeded. Stop is idempotent.
// A flush already past batch extraction is waited out before Stop returns, so
// callers may tear the queue down as soon as Stop returns.
//
// Call EARLY in the router shutdown sequence, before the worker supervisor and
// queue tear down, so no in-flight AfterFunc callback races the queue teardown.
func (b *albumBuffer) Stop() {
	log := logging.GetLogger().WithString("component", "vision-album")
	b.mu.Lock()
	if b.stopped {
		b.mu.Unlock()
		// A concurrent Stop already drained the batches; it may still be
		// parked in inFlight.Wait below. Wait here too so every Stop caller
		// observes the same guarantee (no enqueue after return).
		b.inFlight.Wait()
		return
	}
	b.stopped = true
	abandoned := len(b.batches)
	for albumID, batch := range b.batches {
		if batch.timer != nil {
			batch.timer.Stop()
		}
		delete(b.batches, albumID)
	}
	b.mu.Unlock()
	b.inFlight.Wait()
	log.WithInt("abandoned", abandoned).Info("album buffer stopped; pending album batches abandoned (not enqueued)")
}

// add appends a downloaded album photo to its batch and (re)starts the
// debounce timer. The photo is NOT enqueued here; flushAlbum does that once
// the burst completes. Mirrors imageIntakeHandler: errors are logged, not
// propagated.
func (b *albumBuffer) add(c tele.Context, localPath, caption string) error {
	tgMsg := c.Message()
	albumID := tgMsg.AlbumID

	b.mu.Lock()
	if b.stopped {
		b.mu.Unlock()
		logging.GetLogger().
			WithString("component", "vision-album").
			WithString("albumID", albumID).
			Debug("album photo dropped during shutdown")
		return nil
	}
	batch, ok := b.batches[albumID]
	if !ok {
		// Leader photo: capture the chat fields needed to build the carriage
		// at flush time. They are identical across an album from one chat.
		// Sender may be nil for channel posts and some forwards; read the
		// username defensively (empty string is the documented fallback).
		sender := ""
		if tgMsg.Sender != nil {
			sender = tgMsg.Sender.Username
		}
		replyToBot := b.router.isReplyToBot(tgMsg)
		replyToText := buildRelatedMessage(c.Chat().ID, tgMsg.ReplyTo)
		batch = &albumBatch{
			chatID:         c.Chat().ID,
			recipient:      c.Chat().Recipient(),
			chatType:       selectMsgType(c.Chat().Type),
			sender:         sender,
			leaderMsgID:    tgMsg.ID,
			replyToBot:     replyToBot,
			replyToText:    replyToText,
			relatedSticker: stickerMetadata(tgMsg.ReplyTo),
		}
		b.batches[albumID] = batch
	}
	if batch.forwarded == "" {
		batch.forwarded = forwardedTag(tgMsg)
	}
	batch.files = append(batch.files, albumFile{localPath: localPath, msgID: tgMsg.ID})
	// First non-empty caption wins (arrival order). A caption on a later photo
	// is only used if no earlier photo carried one. captionEntities is captured
	// from the same photo that owns the caption so classifyImageTurn can detect
	// mentions.
	if batch.caption == "" && caption != "" {
		batch.caption = caption
		batch.captionEntities = tgMsg.CaptionEntities
	}
	// Restart the debounce window by arming a FRESH one-shot timer per
	// arrival instead of Resetting the old one: a Reset cannot recall a
	// callback that already fired and is waiting on the mutex (it would
	// flush the just-renewed batch immediately), and a Reset racing the
	// expiry can leave the timer dead (the batch would never flush). The
	// stopped predecessor's callback, if it does run, is neutralized by the
	// generation check in timerFired.
	gen := albumGeneration.Add(1)
	batch.generation = gen
	if batch.timer != nil {
		batch.timer.Stop()
	}
	batch.timer = time.AfterFunc(albumFlushDelay, func() { b.timerFired(albumID, gen) })
	b.mu.Unlock()

	return nil
}

// timerFired is the debounce expiry callback. It flushes only when the batch
// still exists, the buffer is not stopped, and the batch's current
// generation equals the arming this callback came from. The generation
// mismatch drops every stale callback: one superseded by a later photo's
// re-arming, and one whose batch was flushed and replaced under the same
// AlbumID.
func (b *albumBuffer) timerFired(albumID string, gen uint64) {
	b.extractAndEnqueue(albumID, gen, true)
}

// flushAlbum builds and enqueues ONE carriage for the album, then drops the
// batch. It is the direct test seam: tests call it directly to bypass the
// real timer (deterministic, no sleeps). The timer path goes through
// timerFired, which adds the generation guard.
//
// The map entry is deleted under the lock BEFORE building/enqueuing, so (a) a
// late-arriving photo starts a fresh batch and (b) the potentially blocking
// SendMessageToQueue call does not hold the mutex (other albums can keep
// arriving concurrently).
func (b *albumBuffer) flushAlbum(albumID string) {
	b.extractAndEnqueue(albumID, 0, false)
}

// extractAndEnqueue removes the buffered album and enqueues it as one
// carriage. requireGen gates the removal on the batch's generation still
// matching gen (the timer path): the generation check and the extraction
// happen under ONE lock hold, so a renewal can never land between the check
// and the extraction. A stale callback is thereby rejected atomically -
// checking in one critical section and flushing in a second would let a
// renewal slip in between and still be flushed early.
func (b *albumBuffer) extractAndEnqueue(albumID string, gen uint64, requireGen bool) {
	log := logging.GetLogger().WithString("component", "vision-album")

	b.mu.Lock()
	batch, ok := b.batches[albumID]
	if !ok || b.stopped || (requireGen && batch.generation != gen) {
		// Already flushed (e.g. a duplicate timer fire), never buffered,
		// buffer already stopped, or the arming this callback came from has
		// been superseded by a later arrival.
		b.mu.Unlock()
		return
	}
	// Stop the timer (no-op if it already fired, since AfterFunc is one-shot)
	// and delete before enqueue: a stray late photo starts a fresh batch, and
	// a direct flushAlbum call (the test seam) leaves no armed timer behind.
	if batch.timer != nil {
		batch.timer.Stop()
	}
	delete(b.batches, albumID)
	// Register as in flight WHILE STILL HOLDING the lock: the lock is the
	// happens-before edge that guarantees Stop's inFlight.Wait cannot miss
	// this flush. Stop either sees stopped set and this function returns
	// above, or it waits out the enqueue below.
	b.inFlight.Add(1)
	b.mu.Unlock()
	defer b.inFlight.Done()

	paths := make([]string, 0, len(batch.files))
	for _, f := range batch.files {
		paths = append(paths, f.localPath)
	}

	msgType, caption := b.router.classifyImageTurn(batch.replyToBot, batch.caption, batch.captionEntities, batch.chatType)
	replyToID := 0
	if msgType == models.MsgTypeReply || msgType == models.MsgTypeMention {
		replyToID = batch.leaderMsgID
	}
	text := buildAlbumText(caption, len(paths), paths)
	text = batch.forwarded.wrap(text)

	carriage := models.Carriage{
		Recipient:      batch.recipient,
		ChatID:         batch.chatID,
		MsgType:        msgType,
		ReplyTo:        replyToID,
		Msg:            models.NewMessage(true, batch.leaderMsgID, batch.sender, goopenai.ChatMessageRoleUser, text, "", batch.replyToText),
		Images:         paths,
		RelatedSticker: batch.relatedSticker,
	}
	// The per-update ctx is gone by timer-fire time. The queue Offer is an
	// immediate, non-blocking operation and cannot be canceled mid-flight;
	// shutdown safety comes from the stopped flag and the inFlight wait, not
	// from this context, so a background ctx is correct here.
	if err := b.router.queueIntegration.SendMessageToQueue(context.Background(), &carriage); err != nil {
		log.WithError(err).
			WithString("albumID", albumID).
			WithInt("images", len(paths)).
			Error("failed to send album carriage to queue")
		return
	}
	log.WithString("albumID", albumID).
		WithInt("images", len(paths)).
		Info("album flushed as one carriage")
}

// buildAlbumText composes the user-visible Text for a batched album.
// Layout (Algorithm F): caption (if any) on its own line, then the
// "(album of N images)" note on its own line, then the <list_of_images>
// block (one path per line) produced by buildImageListBlock (TASK-007).
// All joins use fmt.Sprintf (never "+").
func buildAlbumText(caption string, n int, paths []string) string {
	note := fmt.Sprintf("(album of %d images)", n)
	block := buildImageListBlock(paths)
	if caption == "" {
		return fmt.Sprintf("%s\n%s", note, block)
	}
	return fmt.Sprintf("%s\n%s\n%s", caption, note, block)
}

// selectMsgType maps a telebot chat type to the models.MsgType used for
// routing. It is shared by imageIntakeHandler (standalone photos) and the
// album buffer so an album carriage routes identically to a single-photo
// carriage (spec: do not diverge).
func selectMsgType(chatType tele.ChatType) models.MsgType {
	switch chatType {
	case tele.ChatGroup:
		return models.MsgTypeGroup
	case tele.ChatSuperGroup:
		return models.MsgTypeSupergroup
	case tele.ChatChannel:
		return models.MsgTypeChannel
	default:
		return models.MsgTypePrivate
	}
}
