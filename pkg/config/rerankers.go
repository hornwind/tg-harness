package config

import (
	"fmt"
	"net/url"
	"slices"
	"time"
)

// RerankerProtocolTEI and RerankerProtocolLlamaCpp are the rerank wire
// protocols accepted by a rerankers entry. Matching is exact and
// case-sensitive; an omitted or empty protocol means TEI.
const (
	RerankerProtocolTEI      = "tei"
	RerankerProtocolLlamaCpp = "llamacpp"
)

// RerankerConfig is one cross-encoder reranker provider entry. One entry
// = one registry reranker = one dedicated HTTP client constructed at
// explicit registry initialization (never via init()).
type RerankerConfig struct {
	// Name is the unique registry key referenced by graph_memory.reranker_name.
	Name string `yaml:"name" mapstructure:"name"`
	// BaseURL is the absolute reranker base URL; the POST goes to <url>/rerank.
	BaseURL string `yaml:"url" mapstructure:"url"`
	// APIKey is sent as a bearer token; empty sends no auth header. Never logged.
	APIKey string `yaml:"api_key" mapstructure:"api_key"`
	// Model is the reranker model id sent to the endpoint, e.g.
	// bge-reranker-v2-m3-q8_0.
	Model string `yaml:"model" mapstructure:"model"`
	// Protocol selects the wire format: "tei" or "llamacpp"; omitted or
	// empty means "tei".
	Protocol string `yaml:"protocol" mapstructure:"protocol"`
	// RequestTimeout is a duration string (time.ParseDuration); positive.
	// It bounds one whole rerank round trip.
	RequestTimeout string `yaml:"request_timeout" mapstructure:"request_timeout"`
}

// Validate checks the structural constraints of a single entry. Errors are
// self-contained: they name the entry and the field to fix. The API key is
// never included in any error text.
func (r RerankerConfig) Validate() error {
	if r.Name == "" {
		return fmt.Errorf("reranker entry is missing name; set a unique name so the registry and graph_memory.reranker_name can reference this entry")
	}
	if r.BaseURL == "" {
		return fmt.Errorf("reranker entry %q is missing url; set the absolute reranker base URL, e.g. http://192.168.66.77:8181", r.Name)
	}
	parsed, err := url.Parse(r.BaseURL)
	if err != nil || !parsed.IsAbs() {
		return fmt.Errorf("reranker entry %q has invalid url %q; use an absolute URL with scheme and host, e.g. http://192.168.66.77:8181", r.Name, r.BaseURL)
	}
	if r.Model == "" {
		return fmt.Errorf("reranker entry %q is missing model; set the reranker model id the endpoint serves, e.g. bge-reranker-v2-m3-q8_0", r.Name)
	}
	if r.Protocol != "" && !slices.Contains([]string{RerankerProtocolTEI, RerankerProtocolLlamaCpp}, r.Protocol) {
		return fmt.Errorf("reranker entry %q has unknown protocol %q; use exactly \"tei\" or \"llamacpp\", or leave it unset for \"tei\"", r.Name, r.Protocol)
	}
	timeout, err := time.ParseDuration(r.RequestTimeout)
	if err != nil {
		return fmt.Errorf("reranker entry %q has invalid request_timeout %q; use a duration string like \"30s\" or \"1m\"", r.Name, r.RequestTimeout)
	}
	if timeout <= 0 {
		return fmt.Errorf("reranker entry %q has non-positive request_timeout %q; use a positive duration like \"30s\"", r.Name, r.RequestTimeout)
	}
	return nil
}

// GetRerankerConfigs returns the reranker entries from the main config.
func (c *Config) GetRerankerConfigs() []RerankerConfig {
	return c.Rerankers
}
