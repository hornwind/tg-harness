package tgrouter

import (
	"strings"

	"github.com/hornwind/tg-harness/internal/ai/stickers"
	"github.com/hornwind/tg-harness/internal/ai/tools"
	"github.com/hornwind/tg-harness/internal/ai/tools/sendsticker"
	"github.com/hornwind/tg-harness/pkg/logging"
	tele "gopkg.in/telebot.v4"
)

// initializeStickerTool runs before tool catalogs and workers are started.
func initializeStickerTool(name string, lookup func(string) (*tele.StickerSet, error), register func(tools.LangChainTool) error) {
	if strings.TrimSpace(name) == "" || register == nil {
		return
	}
	catalog, err := stickers.LoadCatalog(name, lookup)
	if err == nil {
		err = register(sendsticker.New(catalog))
	}
	if err != nil {
		logging.GetLogger().WithString("sticker_set", name).WithError(err).Warn("Sticker tool unavailable")
	}
}
