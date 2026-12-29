package tgrouter

import (
	"sync/atomic"

	"github.com/hornwind/tg-harness/internal/ai/tools"
)

// botID holds the Telegram bot account ID captured from bot.Me.ID. The zero
// value means identity is unavailable; consumers must report it as unavailable
// instead of deriving a placeholder instance name.
var botID atomic.Int64

// SetBotID stores the Telegram bot account ID for concurrent readers. Passing
// 0 resets the identity to unavailable.
func SetBotID(id int64) {
	botID.Store(id)
}

// BotID returns the stored Telegram bot account ID, or 0 when unset. It is
// safe for concurrent use.
func BotID() int64 {
	return botID.Load()
}

// registerBotIdentity stores the bot account ID and registers the router
// accessor as the tools package provider. The provider is registered before
// the message handler constructs the tool executor so tool initialization can
// read it, while the closure keeps later SetBotID updates visible.
func registerBotIdentity(id int64) {
	SetBotID(id)
	tools.SetBotIDProvider(BotID)
}
