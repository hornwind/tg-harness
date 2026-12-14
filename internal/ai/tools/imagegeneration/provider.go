package imagegeneration

import "github.com/hornwind/tg-harness/pkg/config"

// newProviderClient selects the configured provider transport. Startup
// validation rejects unknown types; direct callers fall back to OpenAI.
func newProviderClient(cfg config.ImageGenerationConfig) ImageGenClientInterface {
	if cfg.ProviderType() == config.ImageGenerationTypeDashScope {
		return NewDashScopeClient(cfg)
	}
	return NewClient(cfg)
}
