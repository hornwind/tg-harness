package config

import (
	"fmt"
	"math"
	"slices"
	"time"

	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
)

// GraphMemoryBackends maps graphmemory tiers to configured backend NAMES.
type GraphMemoryBackends struct {
	Default string `yaml:"default" mapstructure:"default"`
	Small   string `yaml:"small" mapstructure:"small"`
}

// GraphMemoryEntityTypeConfig is one custom entity type: a safe label plus
// the description carried into extraction prompts.
type GraphMemoryEntityTypeConfig struct {
	Name        string `yaml:"name" mapstructure:"name"`
	Description string `yaml:"description" mapstructure:"description"`
}

// GraphMemoryJournalConfig holds the durable-journal scheduler, retry, and
// admission-cap settings. Durations are strings parsed at validation and by
// the consumer; yaml and mapstructure tags carry the identical snake_case
// key so file values never silently drop.
type GraphMemoryJournalConfig struct {
	WorkerConcurrency int    `yaml:"worker_concurrency" mapstructure:"worker_concurrency"`
	RetryBase         string `yaml:"retry_base" mapstructure:"retry_base"`
	RetryCap          string `yaml:"retry_cap" mapstructure:"retry_cap"`
	MaxAttempts       int    `yaml:"max_attempts" mapstructure:"max_attempts"`
	JobTimeout        string `yaml:"job_timeout" mapstructure:"job_timeout"`
	DrainGrace        string `yaml:"drain_grace" mapstructure:"drain_grace"`
	PerChatLimit      int    `yaml:"per_chat_limit" mapstructure:"per_chat_limit"`
	GlobalLimit       int    `yaml:"global_limit" mapstructure:"global_limit"`
	MaxEntryBytes     int    `yaml:"max_entry_bytes" mapstructure:"max_entry_bytes"`
}

// GraphMemoryToolLimitsConfig holds tool-side input byte caps, measured on
// UTF-8 input bytes. Caps bound size; they do not sanitize copied text.
type GraphMemoryToolLimitsConfig struct {
	MaxRawArgsBytes           int `yaml:"max_raw_args_bytes" mapstructure:"max_raw_args_bytes"`
	MaxNameBytes              int `yaml:"max_name_bytes" mapstructure:"max_name_bytes"`
	MaxTextBytes              int `yaml:"max_text_bytes" mapstructure:"max_text_bytes"`
	MaxSourceDescriptionBytes int `yaml:"max_source_description_bytes" mapstructure:"max_source_description_bytes"`
	MaxQueryBytes             int `yaml:"max_query_bytes" mapstructure:"max_query_bytes"`
}

// GraphMemoryEntityTypesConfig is the custom entity-type surface. Semantic
// checks (safe labels, uniqueness, the reserved built-in label, known
// exclusions) live where types are validated for engine construction, not
// here; this struct only declares the surface and its byte caps.
type GraphMemoryEntityTypesConfig struct {
	Custom              []GraphMemoryEntityTypeConfig `yaml:"custom" mapstructure:"custom"`
	Excluded            []string                      `yaml:"excluded" mapstructure:"excluded"`
	MaxNameBytes        int                           `yaml:"max_name_bytes" mapstructure:"max_name_bytes"`
	MaxDescriptionBytes int                           `yaml:"max_description_bytes" mapstructure:"max_description_bytes"`
}

// GraphMemorySearchConfig holds search caps, episode limits, and the shared
// encoded-result budget applied to complete list envelopes.
type GraphMemorySearchConfig struct {
	NodeCap              int `yaml:"node_cap" mapstructure:"node_cap"`
	FactsCap             int `yaml:"facts_cap" mapstructure:"facts_cap"`
	OverfetchFactor      int `yaml:"overfetch_factor" mapstructure:"overfetch_factor"`
	EpisodesDefaultLimit int `yaml:"episodes_default_limit" mapstructure:"episodes_default_limit"`
	EpisodesMaxLimit     int `yaml:"episodes_max_limit" mapstructure:"episodes_max_limit"`
	ResultBudgetBytes    int `yaml:"result_budget_bytes" mapstructure:"result_budget_bytes"`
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
	// Journal scheduler, retry, and admission caps for durable memory writes.
	Journal GraphMemoryJournalConfig `yaml:"journal" mapstructure:"journal"`
	// Tool-side input byte caps.
	Tools GraphMemoryToolLimitsConfig `yaml:"tools" mapstructure:"tools"`
	// Custom entity-type surface and its byte caps.
	EntityTypes GraphMemoryEntityTypesConfig `yaml:"entity_types" mapstructure:"entity_types"`
	// Search caps, episode limits, and the encoded-result budget.
	Search GraphMemorySearchConfig `yaml:"search" mapstructure:"search"`
}

// DefaultGraphMemoryConfig returns the disabled-by-default section:
// localhost FalkorDB, conservative positive driver timeouts, 1024-dimension
// cosine vectors, plus journal scheduling, tool byte caps, entity-type
// surface, and search shaping defaults.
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
		Journal: GraphMemoryJournalConfig{
			WorkerConcurrency: 4,
			RetryBase:         "30s",
			RetryCap:          "10m",
			MaxAttempts:       5,
			JobTimeout:        "15m",
			DrainGrace:        "30s",
			PerChatLimit:      128,
			GlobalLimit:       4096,
			MaxEntryBytes:     64 * 1024,
		},
		Tools: GraphMemoryToolLimitsConfig{
			MaxRawArgsBytes:           64 * 1024,
			MaxNameBytes:              256,
			MaxTextBytes:              32 * 1024,
			MaxSourceDescriptionBytes: 2 * 1024,
			MaxQueryBytes:             2 * 1024,
		},
		EntityTypes: GraphMemoryEntityTypesConfig{
			Custom:              []GraphMemoryEntityTypeConfig{},
			Excluded:            []string{},
			MaxNameBytes:        64,
			MaxDescriptionBytes: 4 * 1024,
		},
		Search: GraphMemorySearchConfig{
			NodeCap:              10,
			FactsCap:             20,
			OverfetchFactor:      3,
			EpisodesDefaultLimit: 10,
			EpisodesMaxLimit:     50,
			ResultBudgetBytes:    16 * 1024,
		},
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

	if err := validateGraphMemoryNumericLimits(g); err != nil {
		return err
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

// validateGraphMemoryNumericLimits enforces the journal, tool, entity-type,
// and search numeric settings. Duration strings must parse on every section,
// except empty strings on disabled sections (zero-value structs bypass
// SetDefault and must validate clean); positivity follows the section's
// established enabled-only rule, as does the result-budget floor. Relational
// checks are well-formedness and hold for disabled sections that carry
// parsed values.
func validateGraphMemoryNumericLimits(g *GraphMemoryConfig) error {
	var retryBase, retryCap time.Duration
	for _, t := range []struct {
		field  string
		value  string
		parsed *time.Duration
	}{
		{"journal.retry_base", g.Journal.RetryBase, &retryBase},
		{"journal.retry_cap", g.Journal.RetryCap, &retryCap},
		{"journal.job_timeout", g.Journal.JobTimeout, nil},
		{"journal.drain_grace", g.Journal.DrainGrace, nil},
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
		if t.parsed != nil {
			*t.parsed = d
		}
		if g.Enabled && d <= 0 {
			return fmt.Errorf("graphmemory.%s must be a positive duration when graphmemory is enabled, got %q; use a duration like \"30s\"", t.field, t.value)
		}
	}

	for _, n := range []struct {
		field string
		value int
		hint  string
	}{
		{"journal.worker_concurrency", g.Journal.WorkerConcurrency, "the number of cross-chat journal workers"},
		{"journal.max_attempts", g.Journal.MaxAttempts, "the maximum engine attempts per journal job"},
		{"journal.per_chat_limit", g.Journal.PerChatLimit, "the per-chat retained journal entry count"},
		{"journal.global_limit", g.Journal.GlobalLimit, "the global retained journal entry count"},
		{"journal.max_entry_bytes", g.Journal.MaxEntryBytes, "the maximum encoded journal entry size in bytes"},
		{"tools.max_raw_args_bytes", g.Tools.MaxRawArgsBytes, "the maximum raw tool argument JSON size in bytes"},
		{"tools.max_name_bytes", g.Tools.MaxNameBytes, "the maximum episode name size in bytes"},
		{"tools.max_text_bytes", g.Tools.MaxTextBytes, "the maximum episode text size in bytes"},
		{"tools.max_source_description_bytes", g.Tools.MaxSourceDescriptionBytes, "the maximum source description size in bytes"},
		{"tools.max_query_bytes", g.Tools.MaxQueryBytes, "the maximum search query size in bytes"},
		{"entity_types.max_name_bytes", g.EntityTypes.MaxNameBytes, "the maximum custom entity type name size in bytes"},
		{"entity_types.max_description_bytes", g.EntityTypes.MaxDescriptionBytes, "the maximum custom entity type description size in bytes"},
		{"search.node_cap", g.Search.NodeCap, "the search_nodes result cap"},
		{"search.facts_cap", g.Search.FactsCap, "the search_memory_facts result cap"},
		{"search.overfetch_factor", g.Search.OverfetchFactor, "the fact over-fetch factor"},
		{"search.episodes_default_limit", g.Search.EpisodesDefaultLimit, "the get_episodes default limit"},
		{"search.episodes_max_limit", g.Search.EpisodesMaxLimit, "the get_episodes hard cap"},
		{"search.result_budget_bytes", g.Search.ResultBudgetBytes, "the encoded search result budget in bytes"},
	} {
		if n.value < 0 {
			return fmt.Errorf("graphmemory.%s must not be negative, got %d", n.field, n.value)
		}
		if g.Enabled && n.value == 0 {
			return fmt.Errorf("graphmemory.%s must be positive when graphmemory is enabled, got 0; set it to %s", n.field, n.hint)
		}
	}

	if g.Journal.RetryBase != "" && g.Journal.RetryCap != "" && retryCap < retryBase {
		return fmt.Errorf("graphmemory.journal.retry_cap must be greater than or equal to graphmemory.journal.retry_base, got cap %q below base %q; raise the cap or lower the base", g.Journal.RetryCap, g.Journal.RetryBase)
	}
	if g.Search.EpisodesDefaultLimit > g.Search.EpisodesMaxLimit {
		return fmt.Errorf("graphmemory.search.episodes_default_limit %d exceeds graphmemory.search.episodes_max_limit %d; lower the default or raise the cap", g.Search.EpisodesDefaultLimit, g.Search.EpisodesMaxLimit)
	}
	// Division form: the bound cannot overflow the way the product can. The
	// factor guard keeps a disabled zero factor from dividing by zero.
	if g.Search.OverfetchFactor > 0 && g.Search.FactsCap > math.MaxInt32/g.Search.OverfetchFactor {
		return fmt.Errorf("graphmemory.search.facts_cap %d times graphmemory.search.overfetch_factor %d exceeds the candidate limit bound of %d; lower the cap or the factor", g.Search.FactsCap, g.Search.OverfetchFactor, math.MaxInt32)
	}
	// The floor check must stay below the overflow guard: only then is the
	// cap-times-factor product bounded, and an enabled section has positive
	// cap and factor by the checks above. The floor rides the shared leaf
	// codec so the validated minimum and the runtime encoding are one path
	// and cannot drift.
	if g.Enabled {
		candidateLimit := g.Search.FactsCap * g.Search.OverfetchFactor
		if floor := envelope.MinBudgetBytes(candidateLimit); g.Search.ResultBudgetBytes < floor {
			return fmt.Errorf(
				"graphmemory.search.result_budget_bytes %d is below the largest mandatory result envelope of %d bytes across the eight graph tools (read envelopes at facts_cap %d x overfetch_factor %d, plus mutation completion envelopes); raise the budget so every tool's minimal result fits",
				g.Search.ResultBudgetBytes, floor, g.Search.FactsCap, g.Search.OverfetchFactor)
		}
	}

	return nil
}
