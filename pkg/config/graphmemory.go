package config

import (
	"fmt"
	"math"
	"net/url"
	"slices"
	"time"
	"unicode"

	"github.com/hornwind/tg-harness/internal/ai/memory/envelope"
	"github.com/hornwind/tg-harness/internal/graphmemory/search"
)

// GraphMemoryBackendFalkorDB, GraphMemoryBackendMemgraph, and
// GraphMemoryBackendNeo4j are the storage provider names accepted by
// graph_memory.database_backend. Matching is exact and case-sensitive.
const (
	GraphMemoryBackendFalkorDB = "falkordb"
	GraphMemoryBackendMemgraph = "memgraph"
	GraphMemoryBackendNeo4j    = "neo4j"
)

// GraphMemoryExtractionSeparate and GraphMemoryExtractionCombinedEnglish are
// the extraction mode names accepted by graph_memory.single_episode_extraction.
// Matching is exact and case-sensitive.
const (
	GraphMemoryExtractionSeparate        = "separate"
	GraphMemoryExtractionCombinedEnglish = "combined_english"
)

// GraphMemoryBackends maps graph_memory tiers to configured backend NAMES.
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
	Fusion               GraphMemoryFusionConfig `yaml:"fusion" mapstructure:"fusion"`
	NodeCap              int                     `yaml:"node_cap" mapstructure:"node_cap"`
	FactsCap             int                     `yaml:"facts_cap" mapstructure:"facts_cap"`
	OverfetchFactor      int                     `yaml:"overfetch_factor" mapstructure:"overfetch_factor"`
	EpisodesDefaultLimit int                     `yaml:"episodes_default_limit" mapstructure:"episodes_default_limit"`
	EpisodesMaxLimit     int                     `yaml:"episodes_max_limit" mapstructure:"episodes_max_limit"`
	ResultBudgetBytes    int                     `yaml:"result_budget_bytes" mapstructure:"result_budget_bytes"`
	// Cosine floors use the normalized cosine scale (one plus raw cosine,
	// divided by two) in [0, 1]. Nil inherits the builtin recipe floor
	// (normalized 0.6); an explicit zero is a real floor.
	NodeMinCosineScore  *float64 `yaml:"node_min_cosine_score" mapstructure:"node_min_cosine_score"`
	FactsMinCosineScore *float64 `yaml:"facts_min_cosine_score" mapstructure:"facts_min_cosine_score"`
	// BM25 floors use provider score units. Zero disables lexical filtering.
	NodeMinBM25Score  float64 `yaml:"node_min_bm25_score" mapstructure:"node_min_bm25_score"`
	FactsMinBM25Score float64 `yaml:"facts_min_bm25_score" mapstructure:"facts_min_bm25_score"`
	// RerankerMinScore is the cross-encoder reranker floor in sigmoid
	// probability units [0,1], applied INCLUSIVE (score >= floor) after
	// reranking. Nil or explicit zero means no floor. It is ignored while
	// no reranker is enabled.
	RerankerMinScore *float64 `yaml:"reranker_min_score" mapstructure:"reranker_min_score"`
	// RerankerEnabled is a DERIVED carrier set at wiring time only when a
	// reranker resolved; it is deliberately not decodable from file or
	// env, so a stray reranker_enabled key can never enable the path.
	RerankerEnabled bool `yaml:"-" mapstructure:"-"`
}

// GraphMemoryUserContextMinTimeout is the minimum accepted
// graph_memory.user_context.timeout. Below-floor values fail validation when
// user context is enabled; the reader constructor enforces the same floor.
const GraphMemoryUserContextMinTimeout = 5 * time.Second

// GraphMemoryUserContextConfig bounds request-only participant facts.
type GraphMemoryUserContextConfig struct {
	Enabled             bool   `yaml:"enabled" mapstructure:"enabled"`
	UseMessageEmbedding bool   `yaml:"use_message_embedding" mapstructure:"use_message_embedding"`
	TopN                int    `yaml:"top_n" mapstructure:"top_n"`
	MessageTopN         int    `yaml:"message_top_n" mapstructure:"message_top_n"`
	CandidateLimit      int    `yaml:"candidate_limit" mapstructure:"candidate_limit"`
	MaxContextBytes     int    `yaml:"max_context_bytes" mapstructure:"max_context_bytes"`
	Timeout             string `yaml:"timeout" mapstructure:"timeout"`
}

// GraphMemoryBoltConfig is the connection surface for the Bolt-protocol
// providers (memgraph, neo4j). It is ignored entirely while the resolved
// provider is falkordb; likewise the FalkorDB addr/username/password are
// ignored while a Bolt provider is selected - neither set supplies or
// overrides the other.
type GraphMemoryBoltConfig struct {
	// URI is the direct server address, e.g. bolt://localhost:7687. Only
	// bolt://, bolt+s:// and bolt+ssc:// are accepted; neo4j routing
	// schemes are rejected. Credentials must not be embedded in the URI -
	// use Username/Password.
	URI string `yaml:"uri" mapstructure:"uri"`
	// Database names the logical database. Empty resolves at construction
	// to "memgraph" or "neo4j" per the selected provider; the resolved
	// name is always passed as a driver option, never into query text.
	Database string `yaml:"database" mapstructure:"database"`
	// Username/Password are the Bolt credentials. Both empty select no
	// authentication; a nonempty Username selects basic authentication.
	// A Password without a Username is invalid.
	Username string `yaml:"username" mapstructure:"username"`
	Password string `yaml:"password" mapstructure:"password"`
}

// DefaultLanguageInstruction is appended to the end of the system
// message of every live graphmemory extraction call unless the
// operator configures a replacement.
const DefaultLanguageInstruction = "\n\nWrite ALL extracted information - entity names, facts, summaries, and attribute values - in English. Keep proper names, product names, and identifiers exactly as written in the source text."

// GraphMemoryConfig is the optional graph_memory section. Disabled or
// omitted, it has no required references and constructs nothing.
type GraphMemoryConfig struct {
	Enabled bool `yaml:"enabled" mapstructure:"enabled"`
	// AllowDelegated lets delegate_task subagents and orchestrator sessions see
	// and run the graph memory tools. It is off by default, which keeps them
	// main-conversation-only (plus the dreaming maintenance pass).
	AllowDelegated bool `yaml:"allow_delegated" mapstructure:"allow_delegated"`
	// DatabaseBackend selects the storage provider: exactly "falkordb",
	// "memgraph" or "neo4j" (case-sensitive). Empty is the legacy
	// default and resolves to falkordb.
	DatabaseBackend string `yaml:"database_backend" mapstructure:"database_backend"`
	// SingleEpisodeExtraction selects the single-episode extraction mode for
	// text episodes: exactly "separate" or "combined_english" (case-sensitive).
	// Empty is the legacy default and resolves to separate.
	// Experimental; validated only for English-source episodes via the dedicated
	// gate. Do not enable for mixed-language bot traffic — custom instructions
	// win on conflict and would force non-English episodes to English.
	SingleEpisodeExtraction string `yaml:"single_episode_extraction" mapstructure:"single_episode_extraction"`
	// Addr is the FalkorDB address, e.g. localhost:6379. It is used only by
	// the falkordb provider and ignored when a Bolt provider is selected.
	Addr string `yaml:"addr" mapstructure:"addr"`
	// Username/Password are optional FalkorDB credentials; used only by the
	// falkordb provider and ignored when a Bolt provider is selected.
	Username string `yaml:"username" mapstructure:"username"`
	Password string `yaml:"password" mapstructure:"password"`
	// Bolt connection settings for the memgraph/neo4j providers; ignored
	// while the resolved provider is falkordb. A copied legacy addr is NOT
	// a Bolt endpoint - set bolt.uri explicitly.
	Bolt GraphMemoryBoltConfig `yaml:"bolt" mapstructure:"bolt"`
	// Driver timeouts, duration strings; positive (driver errors on zero).
	// ReadTimeout and WriteTimeout are FalkorDB socket timeouts only: Bolt
	// operation bounds come from ConnectTimeout, QueryTimeout, and caller
	// contexts. Tag keys are snake_case and IDENTICAL in both tags (chatwiki.go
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
	// LLMBackends names the tier -> backend-name resolution.
	LLMBackends GraphMemoryBackends `yaml:"llm_backends" mapstructure:"llm_backends"`
	// LanguageInstruction is appended to the end of message zero (the
	// system message) of every live extraction call. It defaults to
	// DefaultLanguageInstruction; a configured non-empty value replaces
	// that default wholesale, and an explicit empty value appends nothing.
	LanguageInstruction string `yaml:"language_instruction" mapstructure:"language_instruction"`
	// EmbedderName references an embedders entry; required only when enabled.
	EmbedderName string `yaml:"embedder_name" mapstructure:"embedder_name"`
	// RerankerName references a rerankers entry; optional. Empty or
	// omitted disables cross-encoder reranking entirely.
	RerankerName string `yaml:"reranker_name" mapstructure:"reranker_name"`
	// Journal scheduler, retry, and admission caps for durable memory writes.
	Journal GraphMemoryJournalConfig `yaml:"journal" mapstructure:"journal"`
	// Tool-side input byte caps.
	Tools GraphMemoryToolLimitsConfig `yaml:"tools" mapstructure:"tools"`
	// Custom entity-type surface and its byte caps.
	EntityTypes GraphMemoryEntityTypesConfig `yaml:"entity_types" mapstructure:"entity_types"`
	// Search caps, episode limits, and the encoded-result budget.
	Search GraphMemorySearchConfig `yaml:"search" mapstructure:"search"`
	// Automatic request-only facts; independent from model-facing graph tools.
	UserContext GraphMemoryUserContextConfig `yaml:"user_context" mapstructure:"user_context"`
}

// DefaultGraphMemoryConfig returns the disabled-by-default section:
// localhost FalkorDB, conservative positive driver timeouts, 1024-dimension
// cosine vectors, plus journal scheduling, tool byte caps, entity-type
// surface, and search shaping defaults.
func DefaultGraphMemoryConfig() GraphMemoryConfig {
	return GraphMemoryConfig{
		Enabled:                 false,
		AllowDelegated:          false,
		DatabaseBackend:         GraphMemoryBackendFalkorDB,
		SingleEpisodeExtraction: GraphMemoryExtractionSeparate,
		Addr:                    "localhost:6379",
		ConnectTimeout:          "5s",
		ReadTimeout:             "30s",
		WriteTimeout:            "30s",
		QueryTimeout:            "60s",
		VectorDimension:         1024,
		Metric:                  "cosine",
		LanguageInstruction:     DefaultLanguageInstruction,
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
			Fusion:               defaultGraphMemoryFusionConfig(),
			NodeCap:              10,
			FactsCap:             20,
			OverfetchFactor:      3,
			EpisodesDefaultLimit: 10,
			EpisodesMaxLimit:     50,
			ResultBudgetBytes:    16 * 1024,
		},
		UserContext: GraphMemoryUserContextConfig{
			UseMessageEmbedding: true,
			TopN:                5,
			MessageTopN:         3,
			CandidateLimit:      30,
			MaxContextBytes:     2048,
			Timeout:             "30s",
		},
	}
}

// GetGraphMemoryConfig returns the graph_memory section of the main config.
func (c *Config) GetGraphMemoryConfig() *GraphMemoryConfig {
	return &c.GraphMemory
}

// ResolvedDatabaseBackend returns the effective storage provider name: an
// empty database_backend is the legacy omitted value and resolves to
// falkordb; any other value is returned as configured. Validation rejects
// unknown nonempty values, so the result is one of the three provider
// constants for any section that passed validation.
func (g *GraphMemoryConfig) ResolvedDatabaseBackend() string {
	if g.DatabaseBackend == "" {
		return GraphMemoryBackendFalkorDB
	}
	return g.DatabaseBackend
}

// ResolvedSingleEpisodeExtraction returns the effective extraction mode: an
// empty single_episode_extraction is the legacy omitted value and resolves
// to separate; any other value is returned as configured. Validation rejects
// unknown nonempty values, so the result is one of the two mode constants
// for any section that passed validation.
func (g *GraphMemoryConfig) ResolvedSingleEpisodeExtraction() string {
	if g.SingleEpisodeExtraction == "" {
		return GraphMemoryExtractionSeparate
	}
	return g.SingleEpisodeExtraction
}

// validateGraphMemory enforces the graph_memory section semantics. A disabled
// or omitted section requires no cross-references, but its own value types
// must still be well formed so a malformed section fails the load instead of
// surfacing later. An enabled section must additionally resolve every model
// and embedder reference against the rest of the config. Runtime backend
// registration is NOT proven here; the explicit graphmemory constructor
// rechecks it.
func (c *Config) validateGraphMemory() error {
	g := &c.GraphMemory
	if options := g.Search.Fusion.Options(); options != nil {
		if err := options.Validate(); err != nil {
			return fmt.Errorf("graph_memory.search.fusion: %w", err)
		}
	}
	for _, floor := range []struct {
		field string
		value *float64
	}{
		{"node_min_cosine_score", g.Search.NodeMinCosineScore},
		{"facts_min_cosine_score", g.Search.FactsMinCosineScore},
	} {
		if floor.value != nil && (math.IsNaN(*floor.value) || math.IsInf(*floor.value, 0) || *floor.value < 0 || *floor.value > 1) {
			return fmt.Errorf("graph_memory.search.%s must be a finite normalized cosine score between 0 and 1", floor.field)
		}
	}
	for _, floor := range []struct {
		field string
		value float64
	}{
		{"node_min_bm25_score", g.Search.NodeMinBM25Score},
		{"facts_min_bm25_score", g.Search.FactsMinBM25Score},
	} {
		if math.IsNaN(floor.value) || math.IsInf(floor.value, 0) || floor.value < 0 {
			return fmt.Errorf("graph_memory.search.%s must be a finite nonnegative provider score, with zero disabling the BM25 floor", floor.field)
		}
	}
	if floor := g.Search.RerankerMinScore; floor != nil && (math.IsNaN(*floor) || math.IsInf(*floor, 0) || *floor < 0 || *floor > 1) {
		return fmt.Errorf("graph_memory.search.reranker_min_score must be a finite sigmoid probability between 0 and 1, with zero disabling the reranker floor")
	}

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
				return fmt.Errorf("graph_memory.%s is required when graph_memory is enabled; set a duration like \"30s\"", t.field)
			}
			continue
		}
		d, err := time.ParseDuration(t.value)
		if err != nil {
			return fmt.Errorf("graph_memory.%s %q is not a valid duration; use a duration string like \"30s\" or \"1m\"", t.field, t.value)
		}
		if g.Enabled && d <= 0 {
			return fmt.Errorf("graph_memory.%s must be a positive duration when graph_memory is enabled, got %q; use a duration like \"30s\"", t.field, t.value)
		}
	}
	if g.VectorDimension < 0 {
		return fmt.Errorf("graph_memory.vector_dimension must not be negative, got %d", g.VectorDimension)
	}

	if err := validateGraphMemoryNumericLimits(g); err != nil {
		return err
	}
	if err := validateGraphMemoryBackend(g); err != nil {
		return err
	}
	if err := validateGraphMemoryExtraction(g); err != nil {
		return err
	}
	if err := validateGraphMemoryUserContext(g); err != nil {
		return err
	}

	if !g.Enabled {
		return nil
	}

	// Only the selected provider's endpoint is required: a Bolt provider
	// needs bolt.uri and must not be forced to carry the inactive FalkorDB
	// address.
	if g.ResolvedDatabaseBackend() == GraphMemoryBackendFalkorDB {
		if g.Addr == "" {
			return fmt.Errorf("graph_memory.addr is required when graph_memory is enabled; set the FalkorDB address, e.g. localhost:6379")
		}
	} else if g.Bolt.URI == "" {
		return fmt.Errorf("graph_memory.bolt.uri is required when graph_memory is enabled and database_backend selects a Bolt provider (memgraph or neo4j); set it to a direct bolt://host:port address")
	}
	if g.VectorDimension == 0 {
		return fmt.Errorf("graph_memory.vector_dimension must be positive when graph_memory is enabled, got 0; set it to the referenced embedder's dimensions")
	}
	if g.Metric != "" && g.Metric != "cosine" {
		return fmt.Errorf("graph_memory.metric %q is not supported; the v1 config surface allows only \"cosine\" or empty", g.Metric)
	}

	modelNames := make([]string, len(c.Models))
	for i := range c.Models {
		modelNames[i] = c.Models[i].Name
	}
	for _, tier := range []struct{ field, name string }{
		{"llm_backends.default", g.LLMBackends.Default},
		{"llm_backends.small", g.LLMBackends.Small},
	} {
		switch {
		case tier.name == "":
			return fmt.Errorf("graph_memory.%s is required when graph_memory is enabled; set it to a models[].name entry or the implicit \"default\" alias", tier.field)
		case tier.name == "default":
			// "default" names the implicit alias the backend registry
			// synthesizes from the first configured model when no explicit
			// default model exists; with no models there is nothing to alias.
			if len(c.Models) == 0 {
				return fmt.Errorf("graph_memory.%s cannot use the \"default\" alias because no models are configured; configure at least one model or name an explicit backend", tier.field)
			}
		case !slices.Contains(modelNames, tier.name):
			return fmt.Errorf("graph_memory.%s %q does not name a configured model; set it to a models[].name entry or the implicit \"default\" alias", tier.field, tier.name)
		}
	}

	embedderNames := make([]string, len(c.Embedders))
	for i := range c.Embedders {
		embedderNames[i] = c.Embedders[i].Name
	}
	if g.EmbedderName == "" {
		return fmt.Errorf("graph_memory.embedder_name is required when graph_memory is enabled; set it to the name of an embedders entry")
	}
	if !slices.Contains(embedderNames, g.EmbedderName) {
		return fmt.Errorf("graph_memory.embedder_name %q does not match any embedders entry; add an embedders entry with this name or fix graph_memory.embedder_name", g.EmbedderName)
	}

	// The reranker reference is optional: empty disables reranking. A
	// nonempty name must resolve against the rerankers list.
	if g.RerankerName != "" {
		rerankerNames := make([]string, len(c.Rerankers))
		for i := range c.Rerankers {
			rerankerNames[i] = c.Rerankers[i].Name
		}
		if !slices.Contains(rerankerNames, g.RerankerName) {
			return fmt.Errorf("graph_memory.reranker_name %q does not match any rerankers entry; add a rerankers entry with this name or fix graph_memory.reranker_name", g.RerankerName)
		}
	}

	return nil
}

func validateGraphMemoryUserContext(g *GraphMemoryConfig) error {
	if !g.Enabled || !g.UserContext.Enabled {
		return nil
	}
	u := g.UserContext
	for _, limit := range []struct {
		field string
		value int
	}{
		{"top_n", u.TopN},
		{"candidate_limit", u.CandidateLimit},
		{"max_context_bytes", u.MaxContextBytes},
	} {
		if limit.value <= 0 {
			return fmt.Errorf("graph_memory.user_context.%s must be positive when user context is enabled, got %d", limit.field, limit.value)
		}
	}
	if u.CandidateLimit < u.TopN {
		return fmt.Errorf("graph_memory.user_context.candidate_limit %d must be greater than or equal to top_n %d", u.CandidateLimit, u.TopN)
	}
	if u.UseMessageEmbedding {
		if u.MessageTopN <= 0 {
			return fmt.Errorf("graph_memory.user_context.message_top_n must be positive when message embeddings are enabled, got %d", u.MessageTopN)
		}
		if u.CandidateLimit < u.MessageTopN {
			return fmt.Errorf("graph_memory.user_context.candidate_limit %d must be greater than or equal to message_top_n %d", u.CandidateLimit, u.MessageTopN)
		}
	}
	timeout, err := time.ParseDuration(u.Timeout)
	if err != nil || timeout <= 0 {
		return fmt.Errorf("graph_memory.user_context.timeout must be a positive duration, got %q", u.Timeout)
	}
	if timeout < GraphMemoryUserContextMinTimeout {
		return fmt.Errorf("graph_memory.user_context.timeout must be at least %s when user context is enabled, got %q", GraphMemoryUserContextMinTimeout, u.Timeout)
	}
	return nil
}

// validateGraphMemoryBackend enforces provider-selection and Bolt
// well-formedness on every section, disabled or not: a nonempty unknown
// provider, a password without a username, a malformed nonempty Bolt URI,
// and a nonempty database name with control characters all fail the load.
// It performs no I/O and checks no cross-references.
func validateGraphMemoryBackend(g *GraphMemoryConfig) error {
	if g.DatabaseBackend != "" && !slices.Contains([]string{
		GraphMemoryBackendFalkorDB,
		GraphMemoryBackendMemgraph,
		GraphMemoryBackendNeo4j,
	}, g.DatabaseBackend) {
		return fmt.Errorf("graph_memory.database_backend %q is not a supported provider; use exactly \"falkordb\", \"memgraph\", or \"neo4j\" (case-sensitive), or leave it unset for \"falkordb\"", g.DatabaseBackend)
	}
	// A password without a username is malformed input, not a missing
	// completeness item, so it fails regardless of provider and enabled state.
	if g.Bolt.Username == "" && g.Bolt.Password != "" {
		return fmt.Errorf("graph_memory.bolt.password is set but graph_memory.bolt.username is empty; set the username as well, or clear both to skip authentication")
	}
	if g.Bolt.URI != "" {
		if err := validateGraphMemoryBoltURI(g.Bolt.URI); err != nil {
			return err
		}
	}
	for _, r := range g.Bolt.Database {
		if unicode.IsControl(r) {
			return fmt.Errorf("graph_memory.bolt.database %q contains control characters; use a plain database name without control characters", g.Bolt.Database)
		}
	}
	return nil
}

// validateGraphMemoryExtraction enforces the extraction-mode enumeration on
// every section, disabled or not: an unknown nonempty mode fails the load
// with an error naming the offending value and both accepted modes. Empty is
// the legacy omitted value and stays valid.
func validateGraphMemoryExtraction(g *GraphMemoryConfig) error {
	if g.SingleEpisodeExtraction != "" && !slices.Contains([]string{
		GraphMemoryExtractionSeparate,
		GraphMemoryExtractionCombinedEnglish,
	}, g.SingleEpisodeExtraction) {
		return fmt.Errorf("graph_memory.single_episode_extraction %q is not a supported mode; use exactly \"separate\" or \"combined_english\" (case-sensitive), or leave it unset for \"separate\"", g.SingleEpisodeExtraction)
	}
	return nil
}

// validateGraphMemoryBoltURI applies the static direct-address rules to a
// nonempty Bolt URI: parseable, no embedded credentials, scheme in
// {bolt, bolt+s, bolt+ssc} (neo4j routing schemes rejected with a routing
// message), and a nonempty host. No error echoes the URI: even without
// userinfo it may carry a credential in its query string.
func validateGraphMemoryBoltURI(uri string) error {
	u, err := url.Parse(uri)
	if err != nil {
		return fmt.Errorf("graph_memory.bolt.uri is not a parseable URI; use a direct address like bolt://localhost:7687")
	}
	// The userinfo check precedes every URI-echoing branch so a password
	// cannot leak through a later message.
	if u.User != nil {
		return fmt.Errorf("graph_memory.bolt.uri contains embedded credentials; remove the user:pass@ part and set graph_memory.bolt.username and graph_memory.bolt.password instead")
	}
	switch u.Scheme {
	case "bolt", "bolt+s", "bolt+ssc":
		// Direct schemes; url.Parse already lowercases the scheme.
	case "neo4j", "neo4j+s", "neo4j+ssc":
		return fmt.Errorf("graph_memory.bolt.uri uses the routing scheme %q; only direct bolt://, bolt+s://, or bolt+ssc:// addresses are supported and cluster routing is deliberately unsupported; point the URI at a single server", u.Scheme)
	default:
		return fmt.Errorf("graph_memory.bolt.uri is not a supported Bolt address; use a direct bolt://, bolt+s://, or bolt+ssc:// URI")
	}
	if u.Host == "" {
		return fmt.Errorf("graph_memory.bolt.uri has no host; use a direct address like bolt://localhost:7687")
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
				return fmt.Errorf("graph_memory.%s is required when graph_memory is enabled; set a duration like \"30s\"", t.field)
			}
			continue
		}
		d, err := time.ParseDuration(t.value)
		if err != nil {
			return fmt.Errorf("graph_memory.%s %q is not a valid duration; use a duration string like \"30s\" or \"1m\"", t.field, t.value)
		}
		if t.parsed != nil {
			*t.parsed = d
		}
		if g.Enabled && d <= 0 {
			return fmt.Errorf("graph_memory.%s must be a positive duration when graph_memory is enabled, got %q; use a duration like \"30s\"", t.field, t.value)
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
			return fmt.Errorf("graph_memory.%s must not be negative, got %d", n.field, n.value)
		}
		if g.Enabled && n.value == 0 {
			return fmt.Errorf("graph_memory.%s must be positive when graph_memory is enabled, got 0; set it to %s", n.field, n.hint)
		}
	}

	if g.Journal.RetryBase != "" && g.Journal.RetryCap != "" && retryCap < retryBase {
		return fmt.Errorf("graph_memory.journal.retry_cap must be greater than or equal to graph_memory.journal.retry_base, got cap %q below base %q; raise the cap or lower the base", g.Journal.RetryCap, g.Journal.RetryBase)
	}
	if g.Search.EpisodesDefaultLimit > g.Search.EpisodesMaxLimit {
		return fmt.Errorf("graph_memory.search.episodes_default_limit %d exceeds graph_memory.search.episodes_max_limit %d; lower the default or raise the cap", g.Search.EpisodesDefaultLimit, g.Search.EpisodesMaxLimit)
	}
	// Division form: the bound cannot overflow the way the product can. The
	// factor guard keeps a disabled zero factor from dividing by zero.
	if g.Search.OverfetchFactor > 0 && g.Search.FactsCap > math.MaxInt32/g.Search.OverfetchFactor {
		return fmt.Errorf("graph_memory.search.facts_cap %d times graph_memory.search.overfetch_factor %d exceeds the candidate limit bound of %d; lower the cap or the factor", g.Search.FactsCap, g.Search.OverfetchFactor, math.MaxInt32)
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
				"graph_memory.search.result_budget_bytes %d is below the largest mandatory result envelope of %d bytes across the eight graph tools (read envelopes at facts_cap %d x overfetch_factor %d, plus mutation completion envelopes); raise the budget so every tool's minimal result fits",
				g.Search.ResultBudgetBytes, floor, g.Search.FactsCap, g.Search.OverfetchFactor)
		}
	}

	return nil
}

// GraphMemoryFusionConfig configures the node/fact hybrid fusion stage.
type GraphMemoryFusionConfig struct {
	Method            search.FusionMethod `yaml:"method" mapstructure:"method"`
	RankConstant      float64             `yaml:"rank_constant" mapstructure:"rank_constant"`
	BM25Weight        float64             `yaml:"bm25_weight" mapstructure:"bm25_weight"`
	CosineWeight      float64             `yaml:"cosine_weight" mapstructure:"cosine_weight"`
	BM25Temperature   float64             `yaml:"bm25_temperature" mapstructure:"bm25_temperature"`
	CosineTemperature float64             `yaml:"cosine_temperature" mapstructure:"cosine_temperature"`
	Normalization     string              `yaml:"normalization" mapstructure:"normalization"`
	Power             float64             `yaml:"power" mapstructure:"power"`
}

func defaultGraphMemoryFusionConfig() GraphMemoryFusionConfig {
	return GraphMemoryFusionConfig{Method: search.FusionRRF, BM25Weight: 1, CosineWeight: 1, BM25Temperature: 1, CosineTemperature: 1, Normalization: "minmax", Power: 1}
}

// Options preserves the all-zero programmatic configuration as legacy fusion.
// Partial nonzero configurations remain explicit and must pass validation.
func (f GraphMemoryFusionConfig) Options() *search.FusionOptions {
	if f == (GraphMemoryFusionConfig{}) {
		return nil
	}
	return &search.FusionOptions{Method: f.Method, RankConstant: f.RankConstant, BM25Weight: f.BM25Weight, CosineWeight: f.CosineWeight, BM25Temperature: f.BM25Temperature, CosineTemperature: f.CosineTemperature, Normalization: f.Normalization, Power: f.Power}
}
