package sendsticker

import (
	"context"
	"errors"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/stickers"
	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
)

func testTool(t *testing.T) *Tool {
	t.Helper()
	c, err := stickers.LoadCatalog("test_pack", func(string) (*tele.StickerSet, error) {
		return &tele.StickerSet{Type: tele.StickerRegular, Stickers: []tele.Sticker{{File: tele.File{FileID: "sticker-file"}, Emoji: "🙂"}}}, nil
	})
	require.NoError(t, err)
	return New(c)
}

func TestArgumentsAndAuthority(t *testing.T) {
	tool := testTool(t)
	for _, input := range []string{`{}`, `null`, `[]`, `{`, `{"emoji":1}`, `{"emoji":" "}`, `{"emoji":"🙂","chat_id":1}`, `{"emoji":"🙂"} {}`, `{"emoji":"🙂"} garbage`} {
		_, err := tool.Call(t.Context(), input)
		require.Error(t, err, input)
	}
	_, err := tool.Call(t.Context(), `{"emoji":"🙂"}`)
	require.ErrorContains(t, err, "interactive")
}

func TestAcceptanceAndMasking(t *testing.T) {
	tool := testTool(t)
	calls := 0
	ctx, cancel := context.WithCancel(t.Context())
	defer cancel()
	ctx = Bind(ctx, func(_ context.Context, id string) error {
		calls++
		require.Equal(t, "sticker-file", id)
		cancel()
		return nil
	})
	masked, sender := Consume(ctx)
	require.NotNil(t, sender)
	_, err := tool.Call(masked, `{"emoji":"🙂"}`)
	require.Error(t, err)
	result, err := tool.Call(ctx, `{"emoji":"🙂"}`)
	require.NoError(t, err)
	require.JSONEq(t, `{"status":"queued"}`, result)
	_, err = tool.Call(ctx, `{"emoji":"🙂"}`)
	require.ErrorIs(t, err, context.Canceled)
	require.Equal(t, 1, calls)
}

func TestUnknownEmojiDoesNotQueue(t *testing.T) {
	ctx := Bind(t.Context(), func(context.Context, string) error { t.Fatal("unknown emoji queued"); return nil })
	_, err := testTool(t).Call(ctx, `{"emoji":"unknown"}`)
	require.ErrorContains(t, err, "available emoji: 🙂")
}

func TestQueueFailure(t *testing.T) {
	cause := errors.New("full")
	ctx := Bind(t.Context(), func(context.Context, string) error { return cause })
	_, err := testTool(t).Call(ctx, `{"emoji":"🙂"}`)
	require.ErrorIs(t, err, cause)
}
