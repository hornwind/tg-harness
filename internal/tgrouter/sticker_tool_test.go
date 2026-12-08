package tgrouter

import (
	"errors"
	"testing"

	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendsticker"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/stretchr/testify/require"
	tele "gopkg.in/telebot.v4"
)

func TestStickerToolStartupAvailability(t *testing.T) {
	for _, tc := range []struct {
		name, pack string
		fail       bool
		want       bool
	}{
		{name: "disabled"}, {name: "failure", pack: "test_pack", fail: true}, {name: "loaded", pack: "test_pack", want: true},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// A private registry keeps startup registration isolated from global tools.
			registry := tools.NewLangChainToolRegistry()
			calls := 0
			initializeStickerTool(tc.pack, func(string) (*tele.StickerSet, error) {
				calls++
				if tc.fail {
					return nil, errors.New("network unavailable")
				}
				return &tele.StickerSet{Type: tele.StickerRegular, Stickers: []tele.Sticker{{File: tele.File{FileID: "file"}, Emoji: "🙂"}}}, nil
			}, registry.RegisterTool)
			require.Equal(t, tc.want, containsStickerTool(registry))
			if tc.pack == "" {
				require.Zero(t, calls)
			} else {
				require.Equal(t, 1, calls)
			}
		})
	}
}
func containsStickerTool(registry *tools.LangChainToolRegistry) bool {
	for _, name := range registry.ListTools() {
		if name == sendsticker.Name {
			return true
		}
	}
	return false
}

func TestHandleQueueResponse_OutputSticker(t *testing.T) {
	o, api := newOutputImagesRouter(t)
	o.handleQueueResponse(t.Context(), &models.Carriage{ChatID: 42, MsgType: models.MsgTypeOutputSticker, StickerFileID: "sticker-file"})
	requests := api.requestsFor("sendSticker")
	require.Len(t, requests, 1)
	require.Equal(t, "sticker-file", requests[0].jsonField(t, "sticker"))
	require.Equal(t, "42", requests[0].jsonField(t, "chat_id"))
	require.Empty(t, api.requestsFor("sendMessage"))
}
