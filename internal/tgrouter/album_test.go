package tgrouter

import (
	"context"
	"path/filepath"
	"strings"
	"sync"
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
	require.NoError(t, b.add(albumPhoto(1, 10, "A", "what is this?", "alice"), paths[0], "what is this?"))
	require.NoError(t, b.add(albumPhoto(1, 11, "A", "", "alice"), paths[1], ""))
	require.NoError(t, b.add(albumPhoto(1, 12, "A", "", "alice"), paths[2], ""))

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

	require.NoError(t, b.add(albumPhoto(7, 1, "B", "", "bob"), "./images/b1.jpg", ""))
	require.NoError(t, b.add(albumPhoto(7, 2, "B", "", "bob"), "./images/b2.jpg", ""))
	b.flushAlbum("B")

	cars := cap.snapshot()
	require.Len(t, cars, 1)
	assert.True(t, strings.HasPrefix(cars[0].Msg.Text, "(album of 2 images)"),
		"no caption prefix; got %q", cars[0].Msg.Text)
}

func TestAlbumBuffer_FirstNonEmptyCaptionWins(t *testing.T) {
	// Case 1: empty then non-empty -> non-empty wins.
	_, b1, cap1 := newAlbumRouter(t)
	require.NoError(t, b1.add(albumPhoto(1, 1, "C", "", "u"), "./images/c1.jpg", ""))
	require.NoError(t, b1.add(albumPhoto(1, 2, "C", "second", "u"), "./images/c2.jpg", "second"))
	b1.flushAlbum("C")
	require.Len(t, cap1.snapshot(), 1)
	assert.True(t, strings.HasPrefix(cap1.snapshot()[0].Msg.Text, "second\n"),
		"later non-empty caption used when earlier was empty; got %q", cap1.snapshot()[0].Msg.Text)

	// Case 2: non-empty first -> first wins, later ignored.
	_, b2, cap2 := newAlbumRouter(t)
	require.NoError(t, b2.add(albumPhoto(1, 1, "D", "first", "u"), "./images/d1.jpg", "first"))
	require.NoError(t, b2.add(albumPhoto(1, 2, "D", "second", "u"), "./images/d2.jpg", "second"))
	b2.flushAlbum("D")
	require.Len(t, cap2.snapshot(), 1)
	assert.True(t, strings.HasPrefix(cap2.snapshot()[0].Msg.Text, "first\n"),
		"first non-empty caption wins; got %q", cap2.snapshot()[0].Msg.Text)
}

func TestAlbumBuffer_InterleavedAlbums_SeparateCarriages(t *testing.T) {
	_, b, cap := newAlbumRouter(t)

	// Interleave two albums; keying by AlbumID isolates them.
	require.NoError(t, b.add(albumPhoto(1, 1, "X", "", "u"), "./images/x1.jpg", ""))
	require.NoError(t, b.add(albumPhoto(2, 1, "Y", "", "u"), "./images/y1.jpg", ""))
	require.NoError(t, b.add(albumPhoto(1, 2, "X", "", "u"), "./images/x2.jpg", ""))
	require.NoError(t, b.add(albumPhoto(2, 2, "Y", "cap-y", "u"), "./images/y2.jpg", "cap-y"))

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
			_ = b.add(albumPhoto(1, 100+i, "R", "", "u"), paths[i], "")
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

	require.NoError(t, b.add(albumPhoto(1, 1, "L", "", "u"), "./images/l1.jpg", ""))
	require.NoError(t, b.add(albumPhoto(1, 2, "L", "", "u"), "./images/l2.jpg", ""))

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

	require.NoError(t, b.add(albumPhoto(1, 1, "D", "", "u"), "./images/d.jpg", ""))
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
