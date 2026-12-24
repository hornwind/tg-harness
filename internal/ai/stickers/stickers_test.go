package stickers

import (
	"context"
	"errors"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/require"
)

type captionStore struct {
	mu       sync.Mutex
	captions map[string]string
	readErr  error
	writeErr error
	reads    atomic.Int32
}

func (s *captionStore) Get(key string) (string, bool, error) {
	s.reads.Add(1)
	s.mu.Lock()
	defer s.mu.Unlock()
	caption, found := s.captions[key]
	return caption, found, s.readErr
}

func (s *captionStore) Put(key, caption string) error {
	s.mu.Lock()
	defer s.mu.Unlock()
	if s.writeErr != nil {
		return s.writeErr
	}
	if s.captions == nil {
		s.captions = make(map[string]string)
	}
	s.captions[key] = caption
	return nil
}

func stickerCarriage(chatID int64, path string) *models.Carriage {
	return &models.Carriage{
		ChatID: chatID,
		Msg:    models.NewMessage(false, 12, "alice", "user", "", "", ""),
		Sticker: &models.StickerMetadata{
			UniqueID: "shared-sticker", ImagePath: path, Emoji: "🙂",
		},
	}
}

func stickerImage(t *testing.T) string {
	t.Helper()
	path := filepath.Join(t.TempDir(), "sticker.webp")
	require.NoError(t, os.WriteFile(path, []byte("downloaded sticker"), 0o600))
	return path
}

func TestServiceSharesCaptionsAcrossChatsAndResolvesQueuedQuotes(t *testing.T) {
	store := &captionStore{}
	service := NewService(store)
	var calls int
	service.analyze = func(ctx context.Context, data []byte, prompt string) (string, error) {
		calls++
		require.Equal(t, []byte("downloaded sticker"), data)
		require.Equal(t, captionPrompt, prompt)
		require.NotContains(t, prompt, "alice")
		require.NoError(t, ctx.Err())
		return "  A smiling cat waves.\n", nil
	}
	// This reply was queued before the original description existed.
	quote := &models.Carriage{
		Msg:            models.NewMessage(false, 13, "bob", "user", "that one", "", "Sticker from alice."),
		RelatedSticker: &models.StickerMetadata{UniqueID: "shared-sticker", Emoji: "🙂"},
	}
	first := stickerCarriage(1, stickerImage(t))
	require.NoError(t, service.Enrich(t.Context(), first))
	require.Equal(t, "user", first.Msg.Role)
	require.Equal(t, "alice", first.Msg.Username)
	require.Contains(t, first.Msg.Text, "<sticker_from_user>")
	require.Contains(t, first.Msg.Text, "A smiling cat waves.")
	require.Nil(t, first.Sticker)

	second := stickerCarriage(2, "")
	require.NoError(t, service.Enrich(t.Context(), second))
	require.Equal(t, first.Msg.Text, second.Msg.Text)
	require.Equal(t, 1, calls, "a shared cache hit must not read an image or invoke vision")

	require.NoError(t, service.Enrich(t.Context(), quote))
	require.Equal(t, "that one", quote.Msg.Text, "a quote must not replay the sticker as a new user event")
	require.Contains(t, quote.Msg.RelatedMsg, "Sticker from alice.")
	require.Contains(t, quote.Msg.RelatedMsg, "A smiling cat waves.")
	require.Nil(t, quote.RelatedSticker)
	require.NoError(t, service.Enrich(t.Context(), quote))
	require.Equal(t, 1, strings.Count(quote.Msg.RelatedMsg, "<sticker_from_user>"))
	caption, found, err := store.Get("shared-sticker")
	require.NoError(t, err)
	require.True(t, found)
	require.Equal(t, "A smiling cat waves.", caption, "cached text must not contain chat metadata or wrappers")
}

func TestServiceEnrichKeepsForwardedStickersInsideWrapper(t *testing.T) {
	service := NewService(&captionStore{captions: map[string]string{"shared-sticker": "A smiling cat waves."}})
	sticker := &models.StickerMetadata{UniqueID: "shared-sticker"}
	block := render(sticker, "A smiling cat waves.")
	for _, tt := range []struct {
		name, text, want string
	}{
		{"empty", "", block},
		{"ordinary", "Sticker from alice.", "Sticker from alice.\n" + block},
		{"forwarded empty", `<forwarded_message origin="channel"></forwarded_message>`, "<forwarded_message origin=\"channel\">\n" + block + "\n</forwarded_message>"},
		{"forwarded caption", `<forwarded_message origin="user">Caption.</forwarded_message>`, "<forwarded_message origin=\"user\">Caption.\n" + block + "\n</forwarded_message>"},
		{"forwarded without attributes", `<forwarded_message></forwarded_message>`, "<forwarded_message>\n" + block + "\n</forwarded_message>"},
	} {
		t.Run(tt.name, func(t *testing.T) {
			carriage := &models.Carriage{
				Msg:            models.NewMessage(false, 12, "alice", "user", tt.text, "", tt.text),
				Sticker:        sticker,
				RelatedSticker: sticker,
			}
			require.NoError(t, service.Enrich(t.Context(), carriage))
			require.Equal(t, tt.want, carriage.Msg.Text)
			require.Equal(t, tt.want, carriage.Msg.RelatedMsg)
		})
	}
}

func TestServiceFallbackAndCacheFailures(t *testing.T) {
	for _, tt := range []struct {
		name      string
		missingID bool
		noImage   bool
		badPath   bool
		readErr   error
		writeErr  error
		answer    string
		visionErr error
		wantCalls int
		wantCache bool
		wantText  string
	}{
		{name: "missing identity", missingID: true, wantText: "Visual description unavailable."},
		{name: "missing preview", noImage: true, wantText: "Visual description unavailable."},
		{name: "missing file", badPath: true, wantText: "Visual description unavailable."},
		{name: "model failure", visionErr: errors.New("private model error"), wantCalls: 1, wantText: "Visual description unavailable."},
		{name: "blank answer", answer: " \n\t", wantCalls: 1, wantText: "Visual description unavailable."},
		{name: "cache read fails", readErr: errors.New("cache unavailable"), answer: "A cat waves.", wantCalls: 1, wantCache: true, wantText: "A cat waves."},
		{name: "cache write fails", writeErr: errors.New("disk full"), answer: "A cat waves.", wantCalls: 1, wantText: "A cat waves."},
	} {
		t.Run(tt.name, func(t *testing.T) {
			store := &captionStore{readErr: tt.readErr, writeErr: tt.writeErr}
			service := NewService(store)
			calls := 0
			service.analyze = func(context.Context, []byte, string) (string, error) {
				calls++
				return tt.answer, tt.visionErr
			}
			carriage := stickerCarriage(1, stickerImage(t))
			carriage.Sticker.IsPreview = true
			if tt.missingID {
				carriage.Sticker.UniqueID = ""
			}
			if tt.noImage {
				carriage.Sticker.ImagePath = ""
			}
			if tt.badPath {
				carriage.Sticker.ImagePath = filepath.Join(t.TempDir(), "missing.webp")
			}
			require.NoError(t, service.Enrich(t.Context(), carriage))
			require.Contains(t, carriage.Msg.Text, tt.wantText)
			require.Contains(t, carriage.Msg.Text, "Emoji: 🙂")
			require.Contains(t, carriage.Msg.Text, "Static preview only:")
			require.NotContains(t, carriage.Msg.Text, "private model error")
			require.Equal(t, tt.wantCalls, calls)
			store.mu.Lock()
			_, found := store.captions["shared-sticker"]
			store.mu.Unlock()
			require.Equal(t, tt.wantCache, found)
		})
	}
}

func TestServiceConcurrentMissAndCanceledWaiter(t *testing.T) {
	store := &captionStore{}
	service := NewService(store)
	started := make(chan struct{})
	release := make(chan struct{})
	var calls atomic.Int32
	service.analyze = func(ctx context.Context, _ []byte, _ string) (string, error) {
		if calls.Add(1) == 1 {
			close(started)
		}
		select {
		case <-release:
			return "A cat waves.", nil
		case <-ctx.Done():
			return "", ctx.Err()
		}
	}
	path := stickerImage(t)
	leader := stickerCarriage(1, path)
	leaderDone := make(chan error, 1)
	go func() { leaderDone <- service.Enrich(t.Context(), leader) }()
	<-started
	waiter := stickerCarriage(2, path)
	waiterDone := make(chan error, 1)
	go func() { waiterDone <- service.Enrich(t.Context(), waiter) }()
	require.Eventually(t, func() bool { return store.reads.Load() >= 3 }, time.Second, time.Millisecond)
	canceled, cancel := context.WithCancel(t.Context())
	canceledDone := make(chan error, 1)
	go func() { canceledDone <- service.Enrich(canceled, stickerCarriage(3, path)) }()
	require.Eventually(t, func() bool { return store.reads.Load() >= 4 }, time.Second, time.Millisecond)
	cancel()
	select {
	case err := <-canceledDone:
		require.ErrorIs(t, err, context.Canceled)
	case <-time.After(time.Second):
		t.Fatal("canceled waiter remained blocked on another chat's vision request")
	}
	close(release)
	require.NoError(t, <-leaderDone)
	require.NoError(t, <-waiterDone)
	require.Equal(t, int32(1), calls.Load())
	require.Equal(t, leader.Msg.Text, waiter.Msg.Text)
}

func TestServiceCancellationDoesNotCache(t *testing.T) {
	store := &captionStore{}
	service := NewService(store)
	ctx, cancel := context.WithCancel(t.Context())
	service.analyze = func(context.Context, []byte, string) (string, error) {
		cancel()
		return "A cat waves.", nil
	}
	carriage := stickerCarriage(1, stickerImage(t))
	require.ErrorIs(t, service.Enrich(ctx, carriage), context.Canceled)
	store.mu.Lock()
	defer store.mu.Unlock()
	require.Empty(t, store.captions)
	require.Empty(t, carriage.Msg.Text)
}
