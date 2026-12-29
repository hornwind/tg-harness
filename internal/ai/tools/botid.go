package tools

import "sync"

var (
	botIDProviderMu sync.RWMutex
	botIDProvider   func() int64
)

// SetBotIDProvider registers the callback that supplies the Telegram bot
// account ID to tool initialization. Passing nil clears the provider. It is
// safe for concurrent use.
func SetBotIDProvider(provider func() int64) {
	botIDProviderMu.Lock()
	botIDProvider = provider
	botIDProviderMu.Unlock()
}

// GetBotID returns the Telegram bot account ID reported by the registered
// provider, or 0 when no provider is set or the provider returns a non-positive
// value. It is safe for concurrent use and invokes the provider without holding
// the lock so the callback may read router state.
func GetBotID() int64 {
	botIDProviderMu.RLock()
	provider := botIDProvider
	botIDProviderMu.RUnlock()
	if provider == nil {
		return 0
	}
	id := provider()
	if id <= 0 {
		return 0
	}
	return id
}
