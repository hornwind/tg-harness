package tgrouter

import (
	"context"
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
)

// albumCapture is a multi-carriage recorder for album tests. The existing
// capture (vision_intake_test.go) only holds the last carriage, which cannot
// represent two interleaved albums flushing to two carriages.
type albumCapture struct {
	mu        sync.Mutex
	carriages []*models.Carriage
}

func (a *albumCapture) record(c *models.Carriage) {
	a.mu.Lock()
	a.carriages = append(a.carriages, c)
	a.mu.Unlock()
}

func (a *albumCapture) snapshot() []*models.Carriage {
	a.mu.Lock()
	defer a.mu.Unlock()
	out := make([]*models.Carriage, len(a.carriages))
	copy(out, a.carriages)
	return out
}

// newAlbumRouter wires a routerOptions whose queueIntegration records every
// enqueued carriage into an albumCapture. The albumBuffer is constructed the
// same way Run constructs it (flush reaches queueIntegration via the router
// back-reference).
func newAlbumRouter(t *testing.T) (*routerOptions, *albumBuffer, *albumCapture) {
	t.Helper()
	cap := &albumCapture{}
	qi := &QueueIntegration{
		sendFunc: func(_ context.Context, c *models.Carriage) error {
			cap.record(c)
			return nil
		},
	}
	o := &routerOptions{
		queueIntegration: qi,
		albumBuffer:      nil, // set below so the back-reference resolves to o
	}
	o.albumBuffer = newAlbumBuffer(o)
	return o, o.albumBuffer, cap
}

// albumPhoto builds a fakeCtx representing one photo of an album.
func albumPhoto(chatID int64, msgID int, albumID, caption, sender string) *fakeCtx {
	return &fakeCtx{
		msg: &tele.Message{
			ID:      msgID,
			AlbumID: albumID,
			Caption: caption,
			Photo:   &tele.Photo{File: tele.File{FileID: "fid"}},
			Sender:  &tele.User{Username: sender},
		},
		chat: &tele.Chat{ID: chatID, Type: tele.ChatPrivate},
	}
}

func TestBuildAlbumText_Layouts(t *testing.T) {
	paths := []string{"./images/a.jpg", "./images/b.jpg", "./images/c.jpg"}

	// Image-only album: note on its own line, then the block.
	got := buildAlbumText("", 3, paths)
	require.True(t, strings.HasPrefix(got, "(album of 3 images)\n"), "image-only album must start with the note; got %q", got)
	assert.Contains(t, got, "<list_of_images>")
	assert.Contains(t, got, "</list_of_images>")
	for _, p := range paths {
		assert.Contains(t, got, p)
	}

	// Caption + album: caption, note, block - in that order.
	got = buildAlbumText("look at these", 2, paths)
	noteIdx := strings.Index(got, "(album of 2 images)")
	capIdx := strings.Index(got, "look at these")
	blockIdx := strings.Index(got, "<list_of_images>")
	require.True(t, capIdx >= 0 && noteIdx > capIdx && blockIdx > noteIdx,
		"caption must precede note which must precede block; got %q", got)

	// The note must reflect the actual path count, not a hardcoded number.
	assert.Contains(t, buildAlbumText("", 1, paths[:1]), "(album of 1 images)")
}

func TestAlbumBuffer_MultiplePhotos_OneCarriage(t *testing.T) {
	_, b, cap := newAlbumRouter(t)

	paths := []string{
		"./images/tg_1_10.jpg",
		"./images/tg_1_11.jpg",
		"./images/tg_1_12.jpg",
	}
	// First photo carries the caption; the rest are caption-less.
	require.NoError(t, b.add(albumPhoto(1, 10, "A", "what is this?", "alice"), inboundFile{path: paths[0]}, "what is this?"))
	require.NoError(t, b.add(albumPhoto(1, 11, "A", "", "alice"), inboundFile{path: paths[1]}, ""))
	require.NoError(t, b.add(albumPhoto(1, 12, "A", "", "alice"), inboundFile{path: paths[2]}, ""))

	// Test seam: flush directly, bypassing the real debounce timer.
	b.flushAlbum("A")

	cars := cap.snapshot()
	require.Len(t, cars, 1, "exactly one carriage per album")
	c := cars[0]
	assert.Equal(t, paths, c.Images, "all paths in arrival order")
	assert.Equal(t, int64(1), c.ChatID)
	assert.Equal(t, models.MsgTypePrivate, c.MsgType, "same routing as a standalone photo")
	assert.Equal(t, 10, c.Msg.ID, "leader (first) message ID")
	assert.Contains(t, c.Msg.Text, "(album of 3 images)")
	assert.True(t, strings.HasPrefix(c.Msg.Text, "what is this?\n"), "caption first; got %q", c.Msg.Text)
	for _, p := range paths {
		assert.Contains(t, c.Msg.Text, p)
	}
}

func TestAlbumBuffer_ImageOnly_NoCaption(t *testing.T) {
	_, b, cap := newAlbumRouter(t)

	require.NoError(t, b.add(albumPhoto(7, 1, "B", "", "bob"), inboundFile{path: "./images/b1.jpg"}, ""))
	require.NoError(t, b.add(albumPhoto(7, 2, "B", "", "bob"), inboundFile{path: "./images/b2.jpg"}, ""))
	b.flushAlbum("B")

	cars := cap.snapshot()
	require.Len(t, cars, 1)
	assert.True(t, strings.HasPrefix(cars[0].Msg.Text, "(album of 2 images)"),
		"no caption prefix; got %q", cars[0].Msg.Text)
}

func TestAlbumBuffer_FirstNonEmptyCaptionWins(t *testing.T) {
	// Case 1: empty then non-empty -> non-empty wins.
	_, b1, cap1 := newAlbumRouter(t)
	require.NoError(t, b1.add(albumPhoto(1, 1, "C", "", "u"), inboundFile{path: "./images/c1.jpg"}, ""))
	require.NoError(t, b1.add(albumPhoto(1, 2, "C", "second", "u"), inboundFile{path: "./images/c2.jpg"}, "second"))
	b1.flushAlbum("C")
	require.Len(t, cap1.snapshot(), 1)
	assert.True(t, strings.HasPrefix(cap1.snapshot()[0].Msg.Text, "second\n"),
		"later non-empty caption used when earlier was empty; got %q", cap1.snapshot()[0].Msg.Text)

	// Case 2: non-empty first -> first wins, later ignored.
	_, b2, cap2 := newAlbumRouter(t)
	require.NoError(t, b2.add(albumPhoto(1, 1, "D", "first", "u"), inboundFile{path: "./images/d1.jpg"}, "first"))
	require.NoError(t, b2.add(albumPhoto(1, 2, "D", "second", "u"), inboundFile{path: "./images/d2.jpg"}, "second"))
	b2.flushAlbum("D")
	require.Len(t, cap2.snapshot(), 1)
	assert.True(t, strings.HasPrefix(cap2.snapshot()[0].Msg.Text, "first\n"),
		"first non-empty caption wins; got %q", cap2.snapshot()[0].Msg.Text)
}

func TestAlbumBuffer_InterleavedAlbums_SeparateCarriages(t *testing.T) {
	_, b, cap := newAlbumRouter(t)

	// Interleave two albums; keying by AlbumID isolates them.
	require.NoError(t, b.add(albumPhoto(1, 1, "X", "", "u"), inboundFile{path: "./images/x1.jpg"}, ""))
	require.NoError(t, b.add(albumPhoto(2, 1, "Y", "", "u"), inboundFile{path: "./images/y1.jpg"}, ""))
	require.NoError(t, b.add(albumPhoto(1, 2, "X", "", "u"), inboundFile{path: "./images/x2.jpg"}, ""))
	require.NoError(t, b.add(albumPhoto(2, 2, "Y", "cap-y", "u"), inboundFile{path: "./images/y2.jpg"}, "cap-y"))

	b.flushAlbum("X")
	b.flushAlbum("Y")

	cars := cap.snapshot()
	require.Len(t, cars, 2)

	// Each carriage carries only its own album's paths. Order of flush = X then Y.
	assert.Equal(t, []string{"./images/x1.jpg", "./images/x2.jpg"}, cars[0].Images)
	assert.Equal(t, []string{"./images/y1.jpg", "./images/y2.jpg"}, cars[1].Images)
	assert.Equal(t, int64(1), cars[0].ChatID)
	assert.Equal(t, int64(2), cars[1].ChatID)
}

func TestAlbumBuffer_ConcurrentAdd_OneFlush_AllPaths(t *testing.T) {
	// Race-detector target: fire N photos for one AlbumID from many goroutines
	// and assert exactly one flush carrying all N paths in a stable order.
	_, b, cap := newAlbumRouter(t)

	const n = 20
	paths := make([]string, n)
	for i := range paths {
		paths[i] = filepath.Join("./images", "race_"+itoa(i)+".jpg")
	}

	var wg sync.WaitGroup
	for i := 0; i < n; i++ {
		wg.Add(1)
		go func(i int) {
			defer wg.Done()
			// Each goroutine adds one photo. add() takes the mutex, so this is
			// safe; the test verifies no path is lost and exactly one flush
			// happens.
			_ = b.add(albumPhoto(1, 100+i, "R", "", "u"), inboundFile{path: paths[i]}, "")
		}(i)
	}
	wg.Wait()

	b.flushAlbum("R")

	cars := cap.snapshot()
	require.Len(t, cars, 1, "concurrent adds must yield exactly one carriage")
	require.Len(t, cars[0].Images, n, "no photo lost under concurrency")

	// Arrival order is non-deterministic under concurrency, so assert a set,
	// not a sequence. Every path must be present exactly once.
	want := map[string]int{}
	for _, p := range paths {
		want[p]++
	}
	got := map[string]int{}
	for _, p := range cars[0].Images {
		got[p]++
	}
	assert.Equal(t, want, got, "every path exactly once")
}

func TestAlbumBuffer_FlushCleansUp_NoLeak(t *testing.T) {
	_, b, _ := newAlbumRouter(t)

	require.NoError(t, b.add(albumPhoto(1, 1, "L", "", "u"), inboundFile{path: "./images/l1.jpg"}, ""))
	require.NoError(t, b.add(albumPhoto(1, 2, "L", "", "u"), inboundFile{path: "./images/l2.jpg"}, ""))

	// Capture the timer so we can assert it has been removed from the map.
	b.mu.Lock()
	batch, ok := b.batches["L"]
	require.True(t, ok)
	timer := batch.timer
	b.mu.Unlock()
	require.NotNil(t, timer, "a timer must be armed while the album is buffered")

	b.flushAlbum("L")

	// After flush: the map entry is gone (no leaked batch), so a second flush
	// is a no-op (does not enqueue again).
	b.mu.Lock()
	_, present := b.batches["L"]
	b.mu.Unlock()
	assert.False(t, present, "batch entry deleted after flush (no leak)")

	// The fired one-shot AfterFunc timer must read false from Stop (already
	// fired or stopped). Either way it is not live.
	assert.False(t, timer.Stop(), "timer must not be live after flush fired")
}

func TestAlbumBuffer_FlushTwice_NoDoubleEnqueue(t *testing.T) {
	// A duplicate/late flush of an already-flushed album must not enqueue a
	// second carriage (the entry was deleted before the first enqueue).
	_, b, cap := newAlbumRouter(t)

	require.NoError(t, b.add(albumPhoto(1, 1, "D", "", "u"), inboundFile{path: "./images/d.jpg"}, ""))
	b.flushAlbum("D")
	b.flushAlbum("D") // no-op

	assert.Len(t, cap.snapshot(), 1)
}

func TestImageIntake_AlbumPhoto_BuffersNotEnqueues(t *testing.T) {
	// End-to-end via the real intake handler: a photo with an AlbumID is
	// downloaded and handed to the album buffer; no carriage is enqueued
	// immediately (it waits for the debounce flush). A standalone photo
	// (no AlbumID) still enqueues immediately (TASK-006/007 regression guard).
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })

	o, b, cap := newAlbumRouter(t)
	o.downloader = &fakeDownloader{fileBytes: []byte("jpeg")}

	// Album photo: downloaded + buffered, NOT enqueued.
	cAlbum := &fakeCtx{
		msg: &tele.Message{
			ID:      55,
			AlbumID: "E",
			Photo:   &tele.Photo{File: tele.File{FileID: "fid"}},
			Sender:  &tele.User{Username: "z"},
		},
		chat: &tele.Chat{ID: 9, Type: tele.ChatPrivate},
	}
	require.NoError(t, o.imageIntakeHandler(context.Background(), cAlbum, false))
	assert.Empty(t, cap.snapshot(), "album photo must not enqueue immediately")
	assert.FileExists(t, filepath.Join(tmp, "tg_9_55.jpg"), "album photo still downloaded")

	// Flushing the buffer the handler populated produces the one carriage.
	b.flushAlbum("E")
	cars := cap.snapshot()
	require.Len(t, cars, 1)
	assert.Equal(t, []string{filepath.Join(tmp, "tg_9_55.jpg")}, cars[0].Images)
	assert.Contains(t, cars[0].Msg.Text, "(album of 1 images)")
}

func TestImageIntake_StandalonePhoto_StillImmediate_NoAlbumNote(t *testing.T) {
	// Regression guard for TASK-006/007: a standalone photo (no AlbumID) takes
	// the immediate-enqueue path and its Text carries NO album note.
	tmp := t.TempDir()
	orig := imagesDir
	imagesDir = tmp
	t.Cleanup(func() { imagesDir = orig })

	o, _, cap := newAlbumRouter(t)
	o.downloader = &fakeDownloader{fileBytes: []byte("jpeg")}

	c := &fakeCtx{
		msg: &tele.Message{
			ID:      77,
			AlbumID: "", // standalone
			Photo:   &tele.Photo{File: tele.File{FileID: "fid"}},
			Sender:  &tele.User{Username: "z"},
		},
		chat: &tele.Chat{ID: 9, Type: tele.ChatPrivate},
	}
	require.NoError(t, o.imageIntakeHandler(context.Background(), c, false))

	cars := cap.snapshot()
	require.Len(t, cars, 1, "standalone photo enqueues immediately")
	assert.NotContains(t, cars[0].Msg.Text, "(album of")
}

// itoa avoids a strconv import just for a debug-friendly index in the race
// test path names.
func itoa(i int) string {
	if i == 0 {
		return "0"
	}
	var buf [20]byte
	pos := len(buf)
	for i > 0 {
		pos--
		buf[pos] = byte('0' + i%10)
		i /= 10
	}
	return string(buf[pos:])
}

// Ensure the package-level debounce default is sane and does not accidentally
// hold the suite up if someone later removes the test seam. This is a guard,
// not a real-time test: it never waits for the timer.
func TestAlbumFlushDelay_DefaultIsReasonable(t *testing.T) {
	assert.Greater(t, albumFlushDelay, 100*time.Millisecond)
	assert.LessOrEqual(t, albumFlushDelay, 5*time.Second)
}

// TestAlbumBuffer_StopWaitsForInFlightFlush pins the shutdown contract: a
// flush already past batch extraction must land its carriage before Stop
// returns, so teardown below Stop never races a late enqueue. The queue send
// is gated so the test can hold the flush mid-enqueue.
func TestAlbumBuffer_StopWaitsForInFlightFlush(t *testing.T) {
	entered := make(chan struct{})
	gate := make(chan struct{})
	cap := &albumCapture{}
	qi := &QueueIntegration{
		sendFunc: func(_ context.Context, c *models.Carriage) error {
			cap.record(c)
			close(entered)
			<-gate
			return nil
		},
	}
	b := newAlbumBuffer(&routerOptions{queueIntegration: qi})

	require.NoError(t, b.add(albumPhoto(1, 10, "A", "", "u"), inboundFile{path: "./images/a1.jpg"}, ""))

	go b.flushAlbum("A")
	<-entered // the flush is now blocked inside the queue send

	stopDone := make(chan struct{})
	go func() {
		b.Stop()
		close(stopDone)
	}()

	// Negative window: Stop must still be parked behind the in-flight flush.
	// No channel primitive can prove non-return, so this is a bounded wait.
	select {
	case <-stopDone:
		t.Fatal("Stop returned while a flush was still in flight")
	case <-time.After(250 * time.Millisecond):
	}

	close(gate) // let the flush finish

	select {
	case <-stopDone:
	case <-time.After(5 * time.Second):
		t.Fatal("Stop did not return after the in-flight flush completed")
	}

	assert.Len(t, cap.snapshot(), 1, "the in-flight carriage must have landed before Stop returned")
}

// TestAlbumBuffer_ConcurrentStops_BothWaitForInFlightFlush pins the
// idempotency contract: EVERY Stop caller observes the no-enqueue-after-
// return guarantee, including one that arrives after another Stop already
// set the stopped flag.
func TestAlbumBuffer_ConcurrentStops_BothWaitForInFlightFlush(t *testing.T) {
	entered := make(chan struct{})
	gate := make(chan struct{})
	cap := &albumCapture{}
	qi := &QueueIntegration{
		sendFunc: func(_ context.Context, c *models.Carriage) error {
			cap.record(c)
			close(entered)
			<-gate
			return nil
		},
	}
	b := newAlbumBuffer(&routerOptions{queueIntegration: qi})

	require.NoError(t, b.add(albumPhoto(1, 11, "B", "", "u"), inboundFile{path: "./images/b1.jpg"}, ""))

	go b.flushAlbum("B")
	<-entered // the flush is now blocked inside the queue send

	// First Stop: sets the stopped flag, then parks in its in-flight wait.
	stopA := make(chan struct{})
	go func() {
		b.Stop()
		close(stopA)
	}()
	waitStopped(t, b)

	// Second Stop: takes the already-stopped path; it must park in the same
	// in-flight wait instead of returning early.
	stopB := make(chan struct{})
	go func() {
		b.Stop()
		close(stopB)
	}()

	// Negative window: no channel primitive can prove non-return, so this is
	// a bounded wait.
	select {
	case <-stopB:
		t.Fatal("second Stop returned while a flush was still in flight")
	case <-time.After(250 * time.Millisecond):
	}

	close(gate) // let the flush finish

	select {
	case <-stopB:
	case <-time.After(5 * time.Second):
		t.Fatal("second Stop did not return after the in-flight flush completed")
	}
	select {
	case <-stopA:
	case <-time.After(5 * time.Second):
		t.Fatal("first Stop did not return after the in-flight flush completed")
	}
	assert.Len(t, cap.snapshot(), 1)
}

// waitStopped blocks until the buffer's stopped flag is observable under the
// mutex (bounded, so a broken Stop cannot hang the test).
func waitStopped(t *testing.T, b *albumBuffer) {
	t.Helper()
	deadline := time.Now().Add(5 * time.Second)
	for {
		b.mu.Lock()
		stopped := b.stopped
		b.mu.Unlock()
		if stopped {
			return
		}
		if time.Now().After(deadline) {
			t.Fatal("first Stop never set the stopped flag")
		}
		time.Sleep(time.Millisecond)
	}
}

// TestAlbumBuffer_AddAfterStop_NoBatchNoTimerNoCarriage pins that Stop is
// terminal: a photo arriving after Stop is dropped, not re-buffered - no
// batch, no debounce timer, no carriage.
func TestAlbumBuffer_AddAfterStop_NoBatchNoTimerNoCarriage(t *testing.T) {
	_, b, cap := newAlbumRouter(t)

	b.Stop()

	require.NoError(t, b.add(albumPhoto(1, 10, "Z", "", "u"), inboundFile{path: "./images/z1.jpg"}, ""),
		"add after Stop drops the photo silently, mirroring the shutdown contract")

	b.mu.Lock()
	batch, hasBatch := b.batches["Z"]
	b.mu.Unlock()
	assert.False(t, hasBatch, "no batch may be created after Stop")
	if hasBatch {
		assert.Nil(t, batch.timer, "no debounce timer may be armed after Stop")
	}

	b.flushAlbum("Z")
	assert.Empty(t, cap.snapshot(), "no carriage may be enqueued for a photo added after Stop")
}

// stressTimedCarriage is one recorded flush with its enqueue time, so the
// renewal stress test can reason about WHEN a photo reached the queue, not
// just whether it did.
type stressTimedCarriage struct {
	at time.Time
	c  *models.Carriage
}

// stressRecorder captures only the two photos under test (churn traffic on
// other albums is dropped) together with the enqueue timestamp.
type stressRecorder struct {
	mu     sync.Mutex
	target []stressTimedCarriage
	p1, p2 string
}

func (s *stressRecorder) record(c *models.Carriage) {
	hasP1, hasP2 := false, false
	for _, img := range c.Images {
		if img == s.p1 {
			hasP1 = true
		}
		if img == s.p2 {
			hasP2 = true
		}
	}
	if !hasP1 && !hasP2 {
		return
	}
	s.mu.Lock()
	s.target = append(s.target, stressTimedCarriage{at: time.Now(), c: c})
	s.mu.Unlock()
}

func (s *stressRecorder) snapshot() []stressTimedCarriage {
	s.mu.Lock()
	defer s.mu.Unlock()
	return append([]stressTimedCarriage(nil), s.target...)
}

// TestAlbumTimer_RenewalUnderContention_NoEarlyFlush carries the
// failing-first obligation for the debounce-timer race: it drives the
// production add() path with REAL timers, so it must fail against the
// Reset-based code (the deterministic generation tests land together with
// the fix because their seam does not exist in the racy code).
//
// Per round: photo 1 arms the debounce; photo 2 renews it just before
// expiry while concurrent adds on other albums contend for the buffer
// mutex. The harmful interleaving is the expired callback queuing on the
// mutex while photo 2's add runs Reset - the stale callback then flushes
// the just-renewed batch immediately. A carriage containing photo 2 can
// never legitimately exist before (photo-2 arrival time + debounce delay -
// margin): the batch holding photo 2 is complete only from its arrival, so
// its earliest legal flush is one full delay later. A p1-only carriage
// before that moment is legal (the window closed before photo 2 landed)
// and is ignored.
func TestAlbumTimer_RenewalUnderContention_NoEarlyFlush(t *testing.T) {
	// stressDelay defines both the debounce window and the renewal point.
	const stressDelay = 60 * time.Millisecond
	orig := albumFlushDelay
	albumFlushDelay = stressDelay
	t.Cleanup(func() { albumFlushDelay = orig })

	const (
		rounds   = 12
		churners = 3
		margin   = 8 * time.Millisecond
		// slack absorbs environment timer lateness (observed well past
		// 100ms on WSL2 under -race churn) so a merely LATE flush never
		// reads as lost; only a flush that can never legally happen
		// (before the renewed deadline) is a defect.
		slack = 1 * time.Second
	)
	// renewAt sits ON the debounce boundary, not inside it: the harmful
	// interleaving needs the timer to FIRE before the renewal's Reset runs,
	// with the fired callback still waiting on the contended mutex. A
	// renewal scheduled before the boundary can only produce benign
	// outcomes.
	renewAt := stressDelay

	var earlyFlushes, lostRenewals, doubleFlushes atomic.Int64

	for round := range rounds {
		p1 := fmt.Sprintf("./images/stress_%d_1.jpg", round)
		p2 := fmt.Sprintf("./images/stress_%d_2.jpg", round)
		rec := &stressRecorder{p1: p1, p2: p2}
		qi := &QueueIntegration{
			sendFunc: func(_ context.Context, c *models.Carriage) error {
				rec.record(c)
				return nil
			},
		}
		b := newAlbumBuffer(&routerOptions{queueIntegration: qi})

		albumID := fmt.Sprintf("S%d", round)
		chatID := int64(9000 + round)
		churnChat := int64(9500 + round)

		require.NoError(t, b.add(albumPhoto(chatID, 1, albumID, "", "u"), inboundFile{path: p1}, ""))
		start := time.Now()

		// Mutex churn: concurrent adds for other albums keep b.mu contended
		// so the expired timer callback parks behind other work instead of
		// grabbing the lock instantly.
		churnDone := make(chan struct{})
		var churnWG sync.WaitGroup
		for g := range churners {
			churnWG.Add(1)
			go func(g int) {
				defer churnWG.Done()
				for i := 1; ; i++ {
					select {
					case <-churnDone:
						return
					default:
					}
					_ = b.add(
						albumPhoto(churnChat, i, fmt.Sprintf("%s-churn-%d-%d", albumID, g, i), "", "u"),
						inboundFile{path: fmt.Sprintf("./images/stress_churn_%d_%d_%d.jpg", round, g, i)},
						"",
					)
				}
			}(g)
		}

		time.Sleep(time.Until(start.Add(renewAt)))
		require.NoError(t, b.add(albumPhoto(chatID, 2, albumID, "", "u"), inboundFile{path: p2}, ""))
		renewed := time.Now()

		// The earliest legal flush of the batch holding photo 2 is one full
		// delay after the renewal's arming (which precedes this timestamp:
		// add arms the timer before returning). checkAt stays a margin
		// inside that bound.
		checkAt := renewed.Add(albumFlushDelay - margin)
		if time.Now().After(checkAt) {
			checkAt = time.Now().Add(time.Millisecond)
		}
		// p2Carriages counts flushes that carried the renewal photo; only
		// those are governed by the renewed deadline (a legal p1-only flush
		// happens when the window closed before photo 2 landed).
		p2Carriages := func() int {
			n := 0
			for _, tc := range rec.snapshot() {
				if slices.Contains(tc.c.Images, p2) {
					n++
				}
			}
			return n
		}

		time.Sleep(time.Until(checkAt))
		// Judge by RECORD time, not by what exists at wake-up: the check
		// sleep can oversleep past the legal flush moment under load, and
		// an on-time flush observed late must not read as an early one. A
		// carriage recorded before checkAt remains causally impossible
		// with the generation guard (timers never fire early), so any hit
		// is a real defect.
		for _, tc := range rec.snapshot() {
			if slices.Contains(tc.c.Images, p2) && tc.at.Before(checkAt) {
				earlyFlushes.Add(1)
				t.Logf("round %d: p2 carriage recorded before the legal flush deadline", round)
			}
		}

		// By one full delay plus slack photo 2 must have flushed exactly
		// once - not lost, not flushed twice. The settle loop tracks p2
		// carriages specifically: breaking on any recorded carriage (e.g. a
		// legal p1-only flush) would let a lost renewal slip through in
		// benign rounds.
		settleDeadline := renewed.Add(albumFlushDelay + slack)
		for p2Carriages() == 0 {
			if time.Now().After(settleDeadline) {
				lostRenewals.Add(1)
				b.mu.Lock()
				_, hasBatch := b.batches[albumID]
				b.mu.Unlock()
				t.Logf("renewed album not flushed within settle window: round=%d p2Carriages=%d batchStillBuffered=%v",
					round, p2Carriages(), hasBatch)
				break
			}
			time.Sleep(2 * time.Millisecond)
		}

		close(churnDone)
		churnWG.Wait()
		b.Stop()

		// Exactly one p2-carrying carriage must exist per round: zero means
		// the renewal was lost, more than one means it flushed repeatedly.
		if n := p2Carriages(); n != 1 {
			if n == 0 {
				lostRenewals.Add(1)
			} else {
				doubleFlushes.Add(1)
			}
			t.Logf("round %d ended with %d p2-carrying carriages, want exactly 1", round, n)
		}
	}

	assert.Zero(t, earlyFlushes.Load(),
		"a renewed album flushed before its renewed debounce deadline in some rounds")
	assert.Zero(t, lostRenewals.Load(),
		"the renewed album never flushed within the settle window in some rounds")
	assert.Zero(t, doubleFlushes.Load(),
		"the renewed album flushed more than once in some rounds")
}

// batchGeneration reads a buffered album's current debounce generation under
// the lock, so deterministic timer tests can address a specific arming.
func batchGeneration(t *testing.T, b *albumBuffer, albumID string) uint64 {
	t.Helper()
	b.mu.Lock()
	defer b.mu.Unlock()
	batch, ok := b.batches[albumID]
	require.True(t, ok, "album %s must still be buffered", albumID)
	return batch.generation
}

// TestAlbumTimer_StaleGeneration_DoesNotFlush lands together with the
// generation fix (the timerFired seam does not exist in the racy code). A
// callback from a superseded arming must not flush; the current arming's
// callback must flush exactly once with every photo.
func TestAlbumTimer_StaleGeneration_DoesNotFlush(t *testing.T) {
	_, b, cap := newAlbumRouter(t)

	require.NoError(t, b.add(albumPhoto(1, 10, "G", "", "u"), inboundFile{path: "./images/g1.jpg"}, ""))
	gen1 := batchGeneration(t, b, "G")
	require.NoError(t, b.add(albumPhoto(1, 11, "G", "", "u"), inboundFile{path: "./images/g2.jpg"}, ""))
	gen2 := batchGeneration(t, b, "G")
	require.NotEqual(t, gen1, gen2, "each arrival must move the generation forward")

	// The stale callback (superseded by photo 2's re-arming) is a no-op.
	b.timerFired("G", gen1)
	assert.Empty(t, cap.snapshot(), "a stale timer callback must not flush the renewed batch")

	// The current generation flushes once, with both photos.
	b.timerFired("G", gen2)
	cars := cap.snapshot()
	require.Len(t, cars, 1, "the current generation must flush exactly once")
	assert.Equal(t, []string{"./images/g1.jpg", "./images/g2.jpg"}, cars[0].Images)
}

// TestAlbumTimer_ReplacementBatch_ProtectedFromStaleCallback lands together
// with the generation fix (same seam rationale). After a flush, a new batch
// under the same AlbumID must be immune to a stale callback from the old
// batch: generations are drawn from a global sequence, so the replacement
// never reuses an old arming's value.
func TestAlbumTimer_ReplacementBatch_ProtectedFromStaleCallback(t *testing.T) {
	_, b, cap := newAlbumRouter(t)

	require.NoError(t, b.add(albumPhoto(1, 10, "R", "", "u"), inboundFile{path: "./images/r1.jpg"}, ""))
	require.NoError(t, b.add(albumPhoto(1, 11, "R", "", "u"), inboundFile{path: "./images/r2.jpg"}, ""))
	oldGen := batchGeneration(t, b, "R")

	b.flushAlbum("R")
	require.Len(t, cap.snapshot(), 1, "the direct seam flush enqueues once")

	// A replacement batch arrives under the same AlbumID.
	require.NoError(t, b.add(albumPhoto(1, 12, "R", "", "u"), inboundFile{path: "./images/r3.jpg"}, ""))
	newGen := batchGeneration(t, b, "R")
	require.Greater(t, newGen, oldGen, "the replacement batch must not reuse the old arming's generation")

	b.timerFired("R", oldGen)
	assert.Len(t, cap.snapshot(), 1, "a stale callback must not flush the replacement batch")

	b.timerFired("R", newGen)
	cars := cap.snapshot()
	require.Len(t, cars, 2, "the replacement's own generation flushes it")
	assert.Equal(t, []string{"./images/r3.jpg"}, cars[1].Images)
}

// TestAlbumTimer_AfterStop_DoesNotFlush pins the shutdown coordination: a
// timer callback arriving after Stop must not enqueue, even when it carries
// the current generation.
func TestAlbumTimer_AfterStop_DoesNotFlush(t *testing.T) {
	_, b, cap := newAlbumRouter(t)

	require.NoError(t, b.add(albumPhoto(1, 10, "T", "", "u"), inboundFile{path: "./images/t1.jpg"}, ""))
	gen := batchGeneration(t, b, "T")

	b.Stop()

	b.timerFired("T", gen)
	assert.Empty(t, cap.snapshot(), "a current-generation callback must not flush after Stop")
}
