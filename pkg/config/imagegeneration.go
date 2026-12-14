package config

import (
	"fmt"
	"net/url"
)

// Image-generation backend selectors. An empty Type is treated as openai so
// configurations written before the selector existed keep working.
const (
	ImageGenerationTypeOpenAI    = "openai"
	ImageGenerationTypeDashScope = "dashscope"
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

	// Type selects the provider transport: openai (default) or dashscope.
	// An empty value is treated as openai.
	Type string `yaml:"type" mapstructure:"type"`

	// Endpoint is the provider API endpoint. For openai it is the API base
	// URL; the OpenAI SDK appends /images/generations. For dashscope it is
	// the full generation URL, used verbatim, for example
	// https://ap-southeast-1.maas.qwencloudapi.com/api/v1/services/aigc/multimodal-generation/generation.
	// Required when enabled and validated as an absolute HTTP(S) URL with a
	// host. DashScope requires HTTPS.
	Endpoint string `yaml:"endpoint" mapstructure:"endpoint"`

	// APIKey is the bearer credential. Empty is allowed for an
	// unauthenticated local OpenAI-compatible provider; DashScope requires a
	// non-empty key. Never logged or rendered.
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
		Type:         ImageGenerationTypeOpenAI,
		Endpoint:     "",
		APIKey:       "",
		Model:        "",
		PromptExtend: false,
	}
}

// ProviderType returns the configured backend, normalizing an empty value to
// the OpenAI-compatible transport.
func (i ImageGenerationConfig) ProviderType() string {
	if i.Type == "" {
		return ImageGenerationTypeOpenAI
	}
	return i.Type
}

// GetImageGenerationConfig returns the image_generation configuration from
// the main config. Read it at use time, never at package initialization.
func (c *Config) GetImageGenerationConfig() *ImageGenerationConfig {
	return &c.ImageGeneration
}

// validate checks provider completeness only when the feature is enabled.
// A disabled section requires no provider fields; an enabled section needs a
// known backend, an absolute HTTP(S) endpoint with a host, and a non-empty
// model. DashScope additionally requires HTTPS and a non-empty API key; an
// empty API key remains valid for local OpenAI-compatible providers.
func (i *ImageGenerationConfig) validate() error {
	if !i.Enabled {
		return nil
	}
	providerType := i.ProviderType()
	if providerType != ImageGenerationTypeOpenAI && providerType != ImageGenerationTypeDashScope {
		return fmt.Errorf(
			"image_generation.type must be %q or %q, got %q",
			ImageGenerationTypeOpenAI, ImageGenerationTypeDashScope, i.Type,
		)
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
	if providerType == ImageGenerationTypeDashScope && parsed.Scheme != "https" {
		return fmt.Errorf(
			"image_generation.endpoint must use https when image generation type is %q, got %q",
			ImageGenerationTypeDashScope, i.Endpoint,
		)
	}
	if i.Model == "" {
		return fmt.Errorf("image_generation.model must not be empty when image generation is enabled")
	}
	if providerType == ImageGenerationTypeDashScope && i.APIKey == "" {
		return fmt.Errorf(
			"image_generation.api_key must not be empty when image generation type is %q",
			ImageGenerationTypeDashScope,
		)
	}
	return nil
}
