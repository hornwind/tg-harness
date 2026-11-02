package config

import (
	"fmt"
	"slices"
	"time"
)

// GraphMemoryBackends maps graphmemory tiers to configured backend NAMES.
type GraphMemoryBackends struct {
	Default string `yaml:"default" mapstructure:"default"`
	Small   string `yaml:"small" mapstructure:"small"`
}

// GraphMemoryConfig is the optional graphmemory section. Disabled or
// omitted, it has no required references and constructs nothing.
type GraphMemoryConfig struct {
	Enabled bool `yaml:"enabled" mapstructure:"enabled"`
	// Addr is the FalkorDB address, e.g. localhost:6379.
	Addr string `yaml:"addr" mapstructure:"addr"`
	// Username/Password are optional FalkorDB credentials.
	Username string `yaml:"username" mapstructure:"username"`
	Password string `yaml:"password" mapstructure:"password"`
	// Driver timeouts, duration strings; positive (driver errors on zero).
	// Tag keys are snake_case and IDENTICAL in both tags (chatwiki.go
	// precedent): viper lowercases file keys and mapstructure matches
	// case-insensitively but not underscore-insensitively, so divergent
	// yaml/mapstructure spellings silently drop the file value.
	ConnectTimeout string `yaml:"connect_timeout" mapstructure:"connect_timeout"`
	ReadTimeout    string `yaml:"read_timeout" mapstructure:"read_timeout"`
	WriteTimeout   string `yaml:"write_timeout" mapstructure:"write_timeout"`
	QueryTimeout   string `yaml:"query_timeout" mapstructure:"query_timeout"`
	// VectorDimension must equal the referenced embedder's dimensions.
	VectorDimension int `yaml:"vector_dimension" mapstructure:"vector_dimension"`
	// Metric is fixed to "cosine" in the v1 config surface.
	Metric string `yaml:"metric" mapstructure:"metric"`
	// Backends names the tier -> backend-name resolution.
	Backends GraphMemoryBackends `yaml:"backends" mapstructure:"backends"`
	// LanguageInstruction is appended to message zero; optional; empty appends nothing.
	LanguageInstruction string `yaml:"language_instruction" mapstructure:"language_instruction"`
	// EmbedderName references an embedders entry; required only when enabled.
	EmbedderName string `yaml:"embedder_name" mapstructure:"embedder_name"`
}

// DefaultGraphMemoryConfig returns the disabled-by-default section:
// localhost FalkorDB, conservative positive driver timeouts, 1024-dimension
// cosine vectors.
func DefaultGraphMemoryConfig() GraphMemoryConfig {
	return GraphMemoryConfig{
		Enabled:         false,
		Addr:            "localhost:6379",
		ConnectTimeout:  "5s",
		ReadTimeout:     "30s",
		WriteTimeout:    "30s",
		QueryTimeout:    "60s",
		VectorDimension: 1024,
		Metric:          "cosine",
	}
}

// GetGraphMemoryConfig returns the graphmemory section of the main config.
func (c *Config) GetGraphMemoryConfig() *GraphMemoryConfig {
	return &c.GraphMemory
}

// validateGraphMemory enforces the graphmemory section semantics. A disabled
// or omitted section requires no cross-references, but its own value types
// must still be well formed so a malformed section fails the load instead of
// surfacing later. An enabled section must additionally resolve every model
// and embedder reference against the rest of the config. Runtime backend
// registration is NOT proven here; the explicit graphmemory constructor
// rechecks it.
func (c *Config) validateGraphMemory() error {
	g := &c.GraphMemory

	// Timeout value types are checked on every section, disabled or not.
	// Positivity is required only when enabled: the driver errors on zero
	// timeouts, but a disabled section must tolerate partially filled
	// values as long as they parse.
	for _, t := range []struct{ field, value string }{
		{"connect_timeout", g.ConnectTimeout},
		{"read_timeout", g.ReadTimeout},
		{"write_timeout", g.WriteTimeout},
		{"query_timeout", g.QueryTimeout},
	} {
		if t.value == "" {
			if g.Enabled {
				return fmt.Errorf("graphmemory.%s is required when graphmemory is enabled; set a duration like \"30s\"", t.field)
			}
			continue
		}
		d, err := time.ParseDuration(t.value)
		if err != nil {
			return fmt.Errorf("graphmemory.%s %q is not a valid duration; use a duration string like \"30s\" or \"1m\"", t.field, t.value)
		}
		if g.Enabled && d <= 0 {
			return fmt.Errorf("graphmemory.%s must be a positive duration when graphmemory is enabled, got %q; use a duration like \"30s\"", t.field, t.value)
		}
	}
	if g.VectorDimension < 0 {
		return fmt.Errorf("graphmemory.vector_dimension must not be negative, got %d", g.VectorDimension)
	}

	if !g.Enabled {
		return nil
	}

	if g.Addr == "" {
		return fmt.Errorf("graphmemory.addr is required when graphmemory is enabled; set the FalkorDB address, e.g. localhost:6379")
	}
	if g.VectorDimension == 0 {
		return fmt.Errorf("graphmemory.vector_dimension must be positive when graphmemory is enabled, got 0; set it to the referenced embedder's dimensions")
	}
	if g.Metric != "" && g.Metric != "cosine" {
		return fmt.Errorf("graphmemory.metric %q is not supported; the v1 config surface allows only \"cosine\" or empty", g.Metric)
	}

	modelNames := make([]string, len(c.Models))
	for i := range c.Models {
		modelNames[i] = c.Models[i].Name
	}
	for _, tier := range []struct{ field, name string }{
		{"backends.default", g.Backends.Default},
		{"backends.small", g.Backends.Small},
	} {
		switch {
		case tier.name == "":
			return fmt.Errorf("graphmemory.%s is required when graphmemory is enabled; set it to a models[].name entry or the implicit \"default\" alias", tier.field)
		case tier.name == "default":
			// "default" names the implicit alias the backend registry
			// synthesizes from the first configured model when no explicit
			// default model exists; with no models there is nothing to alias.
			if len(c.Models) == 0 {
				return fmt.Errorf("graphmemory.%s cannot use the \"default\" alias because no models are configured; configure at least one model or name an explicit backend", tier.field)
			}
		case !slices.Contains(modelNames, tier.name):
			return fmt.Errorf("graphmemory.%s %q does not name a configured model; set it to a models[].name entry or the implicit \"default\" alias", tier.field, tier.name)
		}
	}

	embedderNames := make([]string, len(c.Embedders))
	for i := range c.Embedders {
		embedderNames[i] = c.Embedders[i].Name
	}
	if g.EmbedderName == "" {
		return fmt.Errorf("graphmemory.embedder_name is required when graphmemory is enabled; set it to the name of an embedders entry")
	}
	if !slices.Contains(embedderNames, g.EmbedderName) {
		return fmt.Errorf("graphmemory.embedder_name %q does not match any embedders entry; add an embedders entry with this name or fix graphmemory.embedder_name", g.EmbedderName)
	}

	return nil
}
