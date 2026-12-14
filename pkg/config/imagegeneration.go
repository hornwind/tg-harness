package config

import (
	"fmt"
	"net/url"
)

// ImageGenerationConfig holds the nested image_generation section: the
// provider connection settings and the prompt-extension switch for the
// image-generation tool. The images directory stays a separate flat setting.
//
// Env: these keys carry no explicit binding, and the snake-case TG_BOT
// spellings never resolve for nested keys. However, the production load runs
// a whole-struct decode after the section loads, and that decode resolves
// every leaf through AutomaticEnv, whose nested spelling joins the key path
// with dots: TG_BOT_IMAGE_GENERATION.ENDPOINT overrides endpoint from the
// environment. The flat TG_BOT_IMAGE_GENERATION_ENDPOINT spelling does not
// resolve.
type ImageGenerationConfig struct {
	// Enabled turns the image-generation tool on. Disabled by default:
	// no provider fields are required and the tool is absent.
	Enabled bool `yaml:"enabled" mapstructure:"enabled"`

	// Endpoint is the full OpenAI-compatible API base URL; the SDK appends
	// images/generations. Required when enabled and validated as an
	// absolute HTTP(S) URL with a host.
	Endpoint string `yaml:"endpoint" mapstructure:"endpoint"`

	// APIKey is the bearer credential. Empty is allowed for an
	// unauthenticated local provider. Never logged or rendered.
	APIKey string `yaml:"api_key" mapstructure:"api_key"`

	// Model is the provider image model. Required when enabled.
	Model string `yaml:"model" mapstructure:"model"`

	// PromptExtend is always sent to the provider because the provider
	// default is the opposite of the configured default.
	PromptExtend bool `yaml:"prompt_extend" mapstructure:"prompt_extend"`
}

// DefaultImageGenerationConfig returns the default image_generation
// configuration: disabled, prompt extension off, and empty provider fields.
func DefaultImageGenerationConfig() ImageGenerationConfig {
	return ImageGenerationConfig{
		Enabled:      false,
		Endpoint:     "",
		APIKey:       "",
		Model:        "",
		PromptExtend: false,
	}
}

// GetImageGenerationConfig returns the image_generation configuration from
// the main config. Read it at use time, never at package initialization.
func (c *Config) GetImageGenerationConfig() *ImageGenerationConfig {
	return &c.ImageGeneration
}

// validate checks provider completeness only when the feature is enabled.
// A disabled section requires no provider fields; an enabled section needs
// an absolute HTTP(S) endpoint with a host and a non-empty model. An empty
// API key is permitted for local providers.
func (i *ImageGenerationConfig) validate() error {
	if !i.Enabled {
		return nil
	}
	if i.Endpoint == "" {
		return fmt.Errorf("image_generation.endpoint must not be empty when image generation is enabled")
	}
	parsed, err := url.Parse(i.Endpoint)
	if err != nil {
		return fmt.Errorf("image_generation.endpoint must be an absolute HTTP(S) URL, got %q: %v", i.Endpoint, err)
	}
	if (parsed.Scheme != "http" && parsed.Scheme != "https") || parsed.Host == "" {
		return fmt.Errorf("image_generation.endpoint must be an absolute HTTP(S) URL with a host, got %q", i.Endpoint)
	}
	if i.Model == "" {
		return fmt.Errorf("image_generation.model must not be empty when image generation is enabled")
	}
	return nil
}
