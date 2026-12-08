package stickers

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"

	tele "gopkg.in/telebot.v4"
)

// Catalog is an immutable snapshot of a regular sticker pack.
type Catalog struct {
	byEmoji map[string][]string
	emoji   []string
}

func LoadCatalog(name string, lookup func(string) (*tele.StickerSet, error)) (*Catalog, error) {
	set, err := lookup(name)
	if err != nil {
		return nil, fmt.Errorf("load sticker set %q: %w", name, err)
	}
	if set == nil {
		return nil, fmt.Errorf("sticker set %q returned no pack", name)
	}
	if set.Type != tele.StickerRegular || set.ContainsMasks {
		return nil, fmt.Errorf("sticker set %q must be a regular sticker pack", name)
	}
	c := &Catalog{byEmoji: make(map[string][]string)}
	for _, sticker := range set.Stickers {
		if strings.TrimSpace(sticker.Emoji) == "" || strings.TrimSpace(sticker.FileID) == "" || sticker.CustomEmojiID != "" || sticker.MaskPosition != nil || (sticker.Type != "" && sticker.Type != tele.StickerRegular) {
			continue
		}
		c.byEmoji[sticker.Emoji] = append(c.byEmoji[sticker.Emoji], sticker.FileID)
	}
	for emoji := range c.byEmoji {
		c.emoji = append(c.emoji, emoji)
	}
	if len(c.emoji) == 0 {
		return nil, fmt.Errorf("sticker set %q has no usable emoji and file ID pairs", name)
	}
	slices.Sort(c.emoji)
	return c, nil
}

func (c *Catalog) Pick(emoji string) (string, error) {
	if c == nil {
		return "", fmt.Errorf("send_sticker has no loaded sticker pack; ask the operator to configure a regular sticker_set and restart")
	}
	choices := c.byEmoji[emoji]
	if len(choices) == 0 {
		return "", fmt.Errorf("send_sticker found no sticker for emoji %q; retry with one of these available emoji: %s", emoji, strings.Join(c.emoji, ", "))
	}
	return choices[rand.IntN(len(choices))], nil
}
