package config

import (
	"fmt"
	"net/url"
	"time"
)

// EmbedderConfig is one embedding provider entry. One entry = one
// registry embedder = one dedicated pkg/langchaingo OpenAI client
// constructed at explicit registry initialization (never via init()).
type EmbedderConfig struct {
	// Name is the unique registry key referenced by graph_memory.embedder_name.
	Name string `yaml:"name" mapstructure:"name"`
	// BaseURL is the absolute OpenAI-compatible base URL, e.g. https://api.example.com/v1.
	BaseURL string `yaml:"url" mapstructure:"url"`
	// APIKey is sent as a bearer token; sourced from the same config/env
	// overlay as model keys. Never logged.
	APIKey string `yaml:"api_key" mapstructure:"api_key"`
	// Model is the embedding model id, e.g. text-embedding-3-small.
	Model string `yaml:"model" mapstructure:"model"`
	// Dimensions is the embedding vector width; positive; must equal the
	// graph_memory.vector_dimension when referenced by enabled graph_memory config.
	Dimensions int `yaml:"dimensions" mapstructure:"dimensions"`
	// RequestTimeout is a duration string (time.ParseDuration); positive.
	// It bounds the WHOLE embedding invocation including retries and waits.
	RequestTimeout string `yaml:"request_timeout" mapstructure:"request_timeout"`
}

// Validate checks the structural constraints of a single entry. Errors are
// self-contained: they name the entry and the field to fix. The API key is
// never included in any error text.
func (e EmbedderConfig) Validate() error {
	if e.Name == "" {
		return fmt.Errorf("embedder entry is missing name; set a unique name so the registry and graph_memory.embedder_name can reference this entry")
	}
	if e.BaseURL == "" {
		return fmt.Errorf("embedder entry %q is missing url; set the absolute OpenAI-compatible base URL, e.g. https://api.example.com/v1", e.Name)
	}
	parsed, err := url.Parse(e.BaseURL)
	if err != nil || !parsed.IsAbs() {
		return fmt.Errorf("embedder entry %q has invalid url %q; use an absolute URL with scheme and host, e.g. https://api.example.com/v1", e.Name, e.BaseURL)
	}
	if e.Model == "" {
		return fmt.Errorf("embedder entry %q is missing model; set the embedding model id, e.g. text-embedding-3-small", e.Name)
	}
	if e.Dimensions <= 0 {
		return fmt.Errorf("embedder entry %q has invalid dimensions %d; dimensions must be positive and equal the embedding model vector width, e.g. 1536", e.Name, e.Dimensions)
	}
	timeout, err := time.ParseDuration(e.RequestTimeout)
	if err != nil {
		return fmt.Errorf("embedder entry %q has invalid request_timeout %q; use a duration string like \"30s\" or \"1m\"", e.Name, e.RequestTimeout)
	}
	if timeout <= 0 {
		return fmt.Errorf("embedder entry %q has non-positive request_timeout %q; use a positive duration like \"30s\"", e.Name, e.RequestTimeout)
	}
	return nil
}

// GetEmbedderConfigs returns the embedder entries from the main config.
func (c *Config) GetEmbedderConfigs() []EmbedderConfig {
	return c.Embedders
}
