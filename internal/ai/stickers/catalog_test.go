package stickers

import (
	"errors"
	"testing"

	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
)

func TestCatalogSelection(t *testing.T) {
	c, err := LoadCatalog("test_pack", func(name string) (*tele.StickerSet, error) {
		require.Equal(t, "test_pack", name)
		return &tele.StickerSet{Type: tele.StickerRegular, Stickers: []tele.Sticker{
			{File: tele.File{FileID: "one"}, Emoji: "🙂"}, {File: tele.File{FileID: "two"}, Emoji: "🙂"}, {File: tele.File{FileID: "three"}, Emoji: "👍"}, {Emoji: "🟢"}, {File: tele.File{FileID: "empty"}},
		}}, nil
	})
	require.NoError(t, err)
	for range 100 {
		id, err := c.Pick("🙂")
		require.NoError(t, err)
		require.Contains(t, []string{"one", "two"}, id)
	}
	_, err = c.Pick("unknown")
	require.ErrorContains(t, err, "available emoji: 👍, 🙂")
	_, err = c.Pick("🟢")
	require.Error(t, err)
}

func TestCatalogRejectsUnusablePacks(t *testing.T) {
	cause := errors.New("network unavailable")
	for _, tc := range []struct {
		name string
		set  *tele.StickerSet
		err  error
	}{
		{name: "network", err: cause}, {name: "missing"}, {name: "custom", set: &tele.StickerSet{Type: tele.StickerCustomEmoji}}, {name: "masks", set: &tele.StickerSet{Type: tele.StickerMask}}, {name: "empty", set: &tele.StickerSet{Type: tele.StickerRegular}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			c, err := LoadCatalog("pack", func(string) (*tele.StickerSet, error) { return tc.set, tc.err })
			require.Error(t, err)
			require.Nil(t, c)
			if tc.err != nil {
				require.ErrorIs(t, err, cause)
			}
		})
	}
}
