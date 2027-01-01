// ============================================================================
// WARNING: CONFIGURATION PACKAGE - CLI FLAGS STRICTLY PROHIBITED TO MODIFY
// ============================================================================
//
// This package manages the centralized configuration system including CLI flags,
// environment variable binding, and configuration file loading. CLI flag
// definitions are critical to the application initialization flow and affect:
//
// - Application startup and configuration loading
// - Environment variable integration and binding
// - Cobra command system integration
// - Configuration validation and defaults
// - User configuration workflows and expectations
//
// CURRENTLY SUPPORTED FLAGS (DO NOT ADD WITHOUT EXPLICIT REQUEST):
// - config: Path to configuration file
// - token: Telegram bot token (mapped to tg_token)
// - db-path: Database file path (mapped to db_path)
//
// CLI FLAG MODIFICATIONS (SetFlags, bindFlags) ARE STRICTLY PROHIBITED WITHOUT:
// 1. Full architectural review and approval
// 2. Comprehensive impact analysis across initialization flow
// 3. Updated test coverage for all configuration loading scenarios
//
// VIOLATIONS MAY RESULT IN:
// - Configuration loading failures
// - Runtime initialization errors
// - Environment variable binding issues
// - Command-line argument parsing failures
// - Breaking changes to user configuration workflows
// ============================================================================

package config

import (
	"fmt"
	"maps"
	"os"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/go-playground/validator/v10"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/logging"
	"github.com/spf13/cobra"
	"github.com/spf13/viper"
)

// ModelConfig holds configuration for an AI model
type ModelConfig struct {
	Temperature         float32 `yaml:"temperature" mapstructure:"temperature"`
	TopP                float32 `yaml:"top_p" mapstructure:"top_p"`
	FrequencyPenalty    float32 `yaml:"frequency_penalty" mapstructure:"frequency_penalty"`
	PresencePenalty     float32 `yaml:"presence_penalty" mapstructure:"presence_penalty"`
	MaxTokens           int     `yaml:"max_tokens" mapstructure:"max_tokens"`
	Name                string  `yaml:"name" mapstructure:"name"`
	URL                 string  `yaml:"url" mapstructure:"url"`
	APIKey              string  `yaml:"api_key" mapstructure:"api_key"`
	Model               string  `yaml:"model" mapstructure:"model"`
	RequestTimeout      string  `yaml:"request_timeout" mapstructure:"request_timeout"`
	ContextLength       int     `yaml:"context_length" mapstructure:"context_length"`
	TriggerCompactionAt int     `yaml:"trigger_compaction_at" mapstructure:"trigger_compaction_at"`

	// ThinkingMode is the reasoning-effort mode requests to this model use.
	// Optional; empty defaults to xhigh at backend registration. Accepted
	// values: none, minimal, low, medium, high, xhigh, max, auto. On the
	// OpenAI-compatible wire none and auto fall through to xhigh (fork
	// behavior, documented in config-template.yaml).
	ThinkingMode string `yaml:"thinking_mode,omitempty" validate:"omitempty,oneof=none minimal low medium high xhigh max auto" mapstructure:"thinking_mode"`

	// HealthCheck configuration for this model (optional)
	HealthCheck *HealthCheckConfig `yaml:"health_check,omitempty" mapstructure:"health_check"`

	Purpose models.ModelPurpose `yaml:"purpose" mapstructure:"purpose"`

	// Capabilities lists the input modalities the backend supports
	// (e.g. text, image-understanding). Optional; when omitted or empty
	// the backend is registered with [CapabilityText]. Values are
	// validated against the models.Capability enum constants.
	Capabilities []models.Capability `yaml:"capabilities,omitempty" validate:"omitempty,dive,capability" mapstructure:"capabilities"`

	// Parameter scaling configuration (optional)
	// Dynamically adjusts parameters based on context utilization
	Scaling *ScalingConfig `yaml:"scaling,omitempty" mapstructure:"scaling"`

	// JSONSchemaResponseFormat is the per-model capability flag for native
	// json_schema response formats. When true, graphmemory structured calls
	// to this model send the serialized schema verbatim in the per-call
	// json_schema response format and append no schema framing to the
	// messages; when false or omitted, they use the byte-stable
	// schema-as-prompt fallback (fixed framing plus anti-echo preamble).
	// Default false keeps ordinary chat behavior unchanged. Flipping this
	// field per model is the no-code rollback lever when a backend honors
	// native json_schema poorly.
	JSONSchemaResponseFormat bool `yaml:"json_schema_response_format,omitempty" mapstructure:"json_schema_response_format"`
}

// NormalizePurpose canonicalizes model purposes without altering registry names or provider IDs.
func NormalizePurpose(purpose models.ModelPurpose) models.ModelPurpose {
	return models.ModelPurpose(strings.ToLower(strings.TrimSpace(string(purpose))))
}

// ScalingRange defines the scaling behavior for a single parameter.
// Values transition from StartVal (0% utilization) to EndVal (100% utilization).
// Default is used when no stored tokens exist (new conversation).
type ScalingRange struct {
	StartVal float32 `yaml:"start_val" mapstructure:"start_val"` // Value at 0% utilization (new chat)
	EndVal   float32 `yaml:"end_val" mapstructure:"end_val"`     // Value at 100% utilization (near compaction)
	Default  float32 `yaml:"default" mapstructure:"default"`     // Value when no stored tokens (first message)
}

// ScalingConfig holds scaling configuration for all LLM sampling parameters.
// Each parameter can be independently configured with its own scaling range.
type ScalingConfig struct {
	Temperature      ScalingRange `yaml:"temperature" mapstructure:"temperature"`
	TopP             ScalingRange `yaml:"top_p" mapstructure:"top_p"`
	FrequencyPenalty ScalingRange `yaml:"frequency_penalty" mapstructure:"frequency_penalty"`
	PresencePenalty  ScalingRange `yaml:"presence_penalty" mapstructure:"presence_penalty"`
}

// LangChainConfig holds configuration for LangChainGo integration
type LangChainConfig struct {
	// Chat history settings
	ChatHistory ChatHistoryConfig `yaml:"chat_history" mapstructure:"chat_history"`
	// Memory management settings
	Memory MemoryConfig `yaml:"memory" mapstructure:"memory"`
	// Message conversion settings
	Conversion ConversionConfig `yaml:"conversion" mapstructure:"conversion"`
}

// ChatHistoryConfig holds chat history specific configuration
type ChatHistoryConfig struct {
	MaxMessagesPerSession int    `yaml:"max_messages_per_session" mapstructure:"max_messages_per_session"`
	MaxConcurrentSessions int    `yaml:"max_concurrent_sessions" mapstructure:"max_concurrent_sessions"`
	OperationTimeout      string `yaml:"operation_timeout" mapstructure:"operation_timeout"`
}

// MemoryConfig holds memory management configuration
type MemoryConfig struct {
	ConversationBuffer ConversationBufferConfig `yaml:"conversation_buffer" mapstructure:"conversation_buffer"`
}

// ConversationBufferConfig holds conversation buffer memory configuration
type ConversationBufferConfig struct {
	MaxTokenLimit int                 `yaml:"max_token_limit" mapstructure:"max_token_limit"`
	SummaryBuffer SummaryBufferConfig `yaml:"summary_buffer" mapstructure:"summary_buffer"`
}

// SummaryBufferConfig holds summary buffer memory configuration
type SummaryBufferConfig struct {
	MaxTokenLimit int `yaml:"max_token_limit" mapstructure:"max_token_limit"`
}

// ConversionConfig holds message conversion configuration
type ConversionConfig struct {
	PreserveUnknownTypes bool `yaml:"preserve_unknown_types" mapstructure:"preserve_unknown_types"`
	LogUnsupportedTypes  bool `yaml:"log_unsupported_types" mapstructure:"log_unsupported_types"`
	SanitizeContent      bool `yaml:"sanitize_content" mapstructure:"sanitize_content"`
}

// HealthCheckConfig holds health check configuration
type HealthCheckConfig struct {
	// Enabled determines if health checks are active
	Enabled bool `yaml:"enabled" mapstructure:"enabled"`
	// Interval is the time between health checks (e.g., "60s", "5m")
	Interval string `yaml:"interval" mapstructure:"interval"`
	// Timeout is the maximum time to wait for a health check response (e.g., "10s")
	Timeout string `yaml:"timeout" mapstructure:"timeout"`
	// Headers are custom HTTP headers to include in health check requests
	Headers map[string]string `yaml:"headers" mapstructure:"headers"`
	// MaxFailures is the number of consecutive failures before marking as unhealthy
	MaxFailures int `yaml:"max_failures" mapstructure:"max_failures"`
}

// GetInterval returns the parsed interval duration
func (h *HealthCheckConfig) GetInterval() (time.Duration, error) {
	if h.Interval == "" {
		return 60 * time.Second, nil // default
	}
	return time.ParseDuration(h.Interval)
}

// GetTimeout returns the parsed timeout duration
func (h *HealthCheckConfig) GetTimeout() (time.Duration, error) {
	if h.Timeout == "" {
		return 10 * time.Second, nil // default
	}
	return time.ParseDuration(h.Timeout)
}

// DefaultHealthCheckConfig returns the default health check configuration
func DefaultHealthCheckConfig() HealthCheckConfig {
	return HealthCheckConfig{
		Enabled:     false,
		Interval:    "60s",
		Timeout:     "10s",
		Headers:     make(map[string]string),
		MaxFailures: 3,
	}
}

// MCPServerConfig defines the configuration for a single MCP server.
// This struct follows the MCP server configuration specification and
// can be unmarshaled from YAML configuration files.
type MCPServerConfig struct {
	URL   string `yaml:"url" mapstructure:"url" json:"url"`
	Token string `yaml:"token" mapstructure:"token" json:"-"`

	// Command is the executable to run for the MCP server
	// This can be an absolute path or a command in PATH
	// Example: "npx", "python", "/path/to/server"
	Command string `yaml:"command" mapstructure:"command" json:"command"`

	// Args are the command-line arguments to pass to the MCP server
	// Each argument is a separate string in the slice
	// Example: []string{"-y", "task-master-ai"}
	Args []string `yaml:"args" mapstructure:"args" json:"args"`

	// Env contains environment variables to pass to the MCP server process
	// Keys are environment variable names, values are their values
	// Use this for passing sensitive data like API keys
	Env map[string]string `yaml:"env" mapstructure:"env" json:"env"`

	// Timeout specifies the maximum duration to wait for server responses
	// If zero or unspecified, defaults to 30 seconds
	Timeout time.Duration `yaml:"timeout" mapstructure:"timeout" json:"timeout"`
}

// GetTimeout returns the timeout duration, defaulting to 30 seconds if not set or zero
func (mc *MCPServerConfig) GetTimeout() time.Duration {
	if mc.Timeout == 0 {
		return 30 * time.Second
	}
	return mc.Timeout
}

// MCPConfig defines the top-level configuration for all MCP servers.
// This struct can be unmarshaled from a YAML configuration file and
// is used to initialize the MCP client registry.
type MCPConfig struct {
	// Enabled determines whether MCP integration is active
	// When false, no MCP servers will be initialized or connected
	Enabled bool `yaml:"enabled" mapstructure:"enabled" json:"enabled"`

	// Servers is a map of server names to their configurations
	// The server name is used as a unique identifier for logging and management
	// Example: map[string]*MCPServerConfig{"task-master": {...}}
	Servers map[string]*MCPServerConfig `yaml:"servers" mapstructure:"servers" json:"servers"`
}

// Message represents a message in the example dialog
// type Message struct {
// 	Username string `yaml:"username"`
// 	Role     string `yaml:"role"`
// 	Text     string `yaml:"text"`
// }

// Config holds all configuration for the application
type Config struct {
	// Character configuration
	CharacterName string `yaml:"character_name" mapstructure:"character_name"`

	// Logging configuration
	LogLevel string `yaml:"log_level" mapstructure:"log_level"`

	// Telegram configuration
	TgToken    string `yaml:"tg_token" mapstructure:"tg_token"`
	StickerSet string `yaml:"sticker_set" mapstructure:"sticker_set"`

	// Database configuration
	DBPath string `yaml:"db_path" mapstructure:"db_path"`

	// Telegram configuration
	ParseMode string `yaml:"parse_mode" mapstructure:"parse_mode"`

	// AI Models configuration
	Models []ModelConfig `yaml:"models" mapstructure:"models"`

	SteeringModeEnabled bool `yaml:"steering_mode_enabled" mapstructure:"steering_mode_enabled"`

	// OpenAI configuration
	OpenAIAPIKey             string `yaml:"openai_api_key" mapstructure:"openai_api_key"`
	MainSystemPromptFilePath string `yaml:"main_system_prompt_file_path" mapstructure:"main_system_prompt_file_path"`
	GreetPrompt              string `yaml:"greet_prompt" mapstructure:"greet_prompt"`
	CooldownAnswerPrompt     string `yaml:"cooldown_answer_prompt" mapstructure:"cooldown_answer_prompt"`
	ContextCompactionPrompt  string `yaml:"context_compaction_prompt" mapstructure:"context_compaction_prompt"`
	SummarizationPrompt      string `yaml:"summarization_prompt" mapstructure:"summarization_prompt"`
	ReplyAnswerPrompt        string `yaml:"reply_answer_prompt" mapstructure:"reply_answer_prompt"`

	// LangChainGo configuration
	LangChain LangChainConfig `yaml:"langchain" mapstructure:"langchain"`

	// Health check configuration (global defaults)
	HealthCheck HealthCheckConfig `yaml:"health_check" mapstructure:"health_check"`

	// Example dialog configuration
	ExampleDialogue []models.Message `yaml:"example_dialogue" mapstructure:"example_dialogue"`

	// Allowed users configuration
	AllowUsers []int64 `yaml:"allow_users" mapstructure:"allow_users"`
	// Allowed groups configuration
	AllowGroups []int64 `yaml:"allow_groups" mapstructure:"allow_groups"`
	// Admin users configuration: senders allowed to run admin-only
	// commands. Must be a subset of allow_users; startup validation
	// rejects an admin ID that allow_users does not contain, and a
	// non-positive ID. Absent key means no admins (fail-closed).
	AdminUsers []int64 `yaml:"admin_users" mapstructure:"admin_users"`

	// ImageGeneration configuration: nested provider settings for the
	// image_generation tool. Disabled unless enabled explicitly.
	ImageGeneration ImageGenerationConfig `yaml:"image_generation" mapstructure:"image_generation"`

	// Filesystem configuration: nested settings for the native filesystem
	// tools. Disabled unless enabled explicitly; no default allowed
	// directories.
	Filesystem FilesystemConfig `yaml:"filesystem" mapstructure:"filesystem"`

	// Shell configuration: nested settings for the native shell tools.
	// Disabled unless enabled explicitly; YAML-only with no supported
	// environment bindings.
	Shell ShellConfig `yaml:"shell" mapstructure:"shell"`

	ImagesDir string `yaml:"images_dir" mapstructure:"images_dir"`

	// AttachFilesAllowedDirs lists directories whose files the attach_files
	// tool may send to the chat. Optional; when empty the read site applies
	// the default ["./images"]. Entries are relative to the bot process
	// working directory or absolute, and resolve once at startup. Widening
	// this list widens what the model can upload out of the host.
	AttachFilesAllowedDirs []string `yaml:"attach_files_allowed_dirs" mapstructure:"attach_files_allowed_dirs"`

	// AlwaysLoadedSkills lists skill names whose full body is injected into
	// every built context as a <loaded_skill> system message. Optional;
	// default empty list, meaning no always-loaded skills. Names are resolved
	// against the skills directory at Manager construction; a name that does
	// not resolve is skipped with a warning. Read once per Manager
	// construction, so changes require a restart.
	AlwaysLoadedSkills []string `yaml:"always_loaded_skills" mapstructure:"always_loaded_skills"`

	// VisionFetchUserAgent is the User-Agent header the vision_analyze tool
	// sends when downloading an image from an http(s) URL. Optional; a
	// fallback default is applied at the tool-construction read site when
	// empty.
	VisionFetchUserAgent string `yaml:"vision_fetch_user_agent" mapstructure:"vision_fetch_user_agent"`

	// VisionFetchTimeoutSeconds caps a single image-download attempt by the
	// vision_analyze URL fetcher, in seconds. Optional; a fallback default is
	// applied at the tool-construction read site when zero or negative.
	VisionFetchTimeoutSeconds int `yaml:"vision_fetch_timeout_seconds" mapstructure:"vision_fetch_timeout_seconds"`

	// MCP configuration
	MCP MCPConfig `yaml:"mcp" mapstructure:"mcp"`

	// Agents directory configuration
	AgentsDir string `yaml:"agents_dir" mapstructure:"agents_dir"`

	// Aletheia verification system configuration
	Aletheia AletheiaConfig `yaml:"aletheia" mapstructure:"aletheia"`

	// AgentPool configuration
	AgentPool AgentPoolConfig `yaml:"agent_pool" mapstructure:"agent_pool"`
	Worker    WorkerConfig    `yaml:"worker" mapstructure:"worker"`

	// CronTasks configuration
	CronTasks CronTasksConfig `yaml:"cron_tasks" mapstructure:"cron_tasks"`

	// ChatWiki configuration
	ChatWiki ChatWikiConfig `yaml:"chat_wiki" mapstructure:"chat_wiki"`

	// Embedders configuration: one entry per embedding provider
	Embedders []EmbedderConfig `yaml:"embedders" mapstructure:"embedders"`

	// Rerankers configuration: one entry per cross-encoder reranker provider
	Rerankers []RerankerConfig `yaml:"rerankers" mapstructure:"rerankers"`

	// GraphMemory configuration (optional; disabled by default)
	GraphMemory GraphMemoryConfig `yaml:"graph_memory" mapstructure:"graph_memory"`

	// Orchestrator configuration
	Orchestrator OrchestratorConfig `yaml:"orchestrator" mapstructure:"orchestrator"`

	// DelegateTask tool configuration
	DelegateTask DelegateTaskConfig `yaml:"delegate_task" mapstructure:"delegate_task"`

	// Dreaming configuration (optional; an empty jobs list disables it)
	Dreaming DreamingConfig `yaml:"dreaming" mapstructure:"dreaming"`

	// Metrics endpoint configuration (Prometheus /metrics).
	// Disabled by default; when enabled, requires network-layer protection.
	Metrics MetricsConfig `yaml:"metrics" mapstructure:"metrics"`

	// ToolSearch deferred-tool discovery configuration
	ToolSearch ToolSearchConfig `yaml:"tool_search" mapstructure:"tool_search"`

	// EnableMerkleCompaction gates the static-context merkle detection in
	// ctxbuild.Build. Default false: Build skips merkle detection entirely.
	EnableMerkleCompaction bool `yaml:"enable_merkle_compaction" mapstructure:"enable_merkle_compaction"`
}

var (
	// Default configuration values
	defaultConfig = Config{
		TgToken:                  "",
		DBPath:                   "",
		Models:                   []ModelConfig{},
		SteeringModeEnabled:      true,
		OpenAIAPIKey:             "",
		MainSystemPromptFilePath: "",
		GreetPrompt:              "",
		CooldownAnswerPrompt:     "",
		ContextCompactionPrompt:  "",
		SummarizationPrompt:      "",
		ReplyAnswerPrompt:        "",
		LogLevel:                 "debug",
		LangChain: LangChainConfig{
			ChatHistory: ChatHistoryConfig{
				MaxMessagesPerSession: 1000,
				MaxConcurrentSessions: 10000,
				OperationTimeout:      "30s",
			},
			Memory: MemoryConfig{
				ConversationBuffer: ConversationBufferConfig{
					MaxTokenLimit: 2000,
					SummaryBuffer: SummaryBufferConfig{
						MaxTokenLimit: 4000,
					},
				},
			},
			Conversion: ConversionConfig{
				PreserveUnknownTypes: true,
				LogUnsupportedTypes:  true,
				SanitizeContent:      true,
			},
		},
		ExampleDialogue:    []models.Message{},
		AllowUsers:         []int64{},
		AllowGroups:        []int64{},
		AlwaysLoadedSkills: []string{},
		HealthCheck:        DefaultHealthCheckConfig(),
		MCP: MCPConfig{
			Enabled: false,
			Servers: make(map[string]*MCPServerConfig),
		},
		AgentsDir:       "./agents",
		Aletheia:        DefaultAletheiaConfig(),
		AgentPool:       DefaultAgentPoolConfig(),
		Worker:          DefaultWorkerConfig(),
		CronTasks:       DefaultCronTasksConfig(),
		ChatWiki:        DefaultChatWikiConfig(),
		Embedders:       []EmbedderConfig{},
		Rerankers:       []RerankerConfig{},
		GraphMemory:     DefaultGraphMemoryConfig(),
		Orchestrator:    DefaultOrchestratorConfig(),
		DelegateTask:    DefaultDelegateTaskConfig(),
		Dreaming:        DefaultDreamingConfig(),
		Metrics:         DefaultMetricsConfig(),
		ToolSearch:      DefaultToolSearchConfig(),
		ImageGeneration: DefaultImageGenerationConfig(),
		Filesystem:      DefaultFilesystemConfig(),
		Shell:           DefaultShellConfig(),
	}

	// Global config instance with thread-safe access
	globalConfig *Config
	configMutex  sync.RWMutex
)

// GetConfig returns the global configuration instance
// This function is thread-safe and can be called from anywhere in the program
func GetConfig() *Config {
	configMutex.RLock()
	defer configMutex.RUnlock()
	return globalConfig
}

// SetConfig sets the global configuration instance
// This function is thread-safe and should only be called during initialization
func SetConfig(cfg *Config) {
	configMutex.Lock()
	defer configMutex.Unlock()
	globalConfig = cfg
}

// IsInitialized returns true if the global configuration has been initialized
func IsInitialized() bool {
	configMutex.RLock()
	defer configMutex.RUnlock()
	return globalConfig != nil
}

// MustGetConfig returns the global configuration instance or panics if not initialized
// Use this when you're certain the config has been initialized
func MustGetConfig() *Config {
	cfg := GetConfig()
	if cfg == nil {
		panic("Configuration not initialized. Call config.InitConfig() first.")
	}
	return cfg
}

// InitConfig initializes the configuration using Viper
func InitConfig(cmd *cobra.Command) (*Config, error) {
	v := viper.New()

	// Set default values
	setDefaults(v)

	// Bind flags
	if err := bindFlags(cmd, v); err != nil {
		return nil, fmt.Errorf("failed to bind flags: %w", err)
	}

	if err := readConfigFile(v); err != nil {
		return nil, fmt.Errorf("failed to read config file: %w", err)
	}

	// Warn about retired compaction and Aletheia keys while their raw presence
	// is still visible, before typed decoding discards unknown fields.
	warnLegacyCompactionKeys(v)
	warnLegacyAletheiaKeys(v)

	// Check if a specific config file was provided via flag
	// if configFile := cmd.Flag("config"); configFile != nil && configFile.Value.String() != "" {
	// 	// Read config file if specified
	// 	if err := readConfigFile(v); err != nil {
	// 		return nil, fmt.Errorf("failed to read config file: %w", err)
	// 	}
	// }

	// Read the config file
	// if err := v.ReadInConfig(); err != nil {
	// 	if _, ok := err.(viper.ConfigFileNotFoundError); !ok {
	// 		return nil, fmt.Errorf("failed to read config file: %w", err)
	// 	}
	// 	// Config file not found is not an error, just log it
	// 	// The application will use defaults and environment variables
	// }

	// Create config instance
	cfg := &Config{}

	// Load values from Viper
	if err := loadFromViper(v, cfg); err != nil {
		return nil, fmt.Errorf("failed to load config from viper: %w", err)
	}

	// Unmarshal the config file into the AppConfig struct
	// Viper's weak decoding would truncate fractions and convert booleans to integers.
	if _, ok := v.Get("delegate_task.max_depth").(int); !ok {
		return nil, fmt.Errorf("delegate_task.max_depth must be an integer")
	}
	err := v.Unmarshal(&cfg)
	if err != nil {
		return nil, fmt.Errorf("unable to decode into struct, %v", err)
	}

	// Set as global config (even if validation fails)
	SetConfig(cfg)

	// Validate configuration
	if err := cfg.validate(); err != nil {
		return cfg, fmt.Errorf("invalid configuration: %w", err)
	}

	return cfg, nil
}

// setDefaults sets default values in Viper
func setDefaults(v *viper.Viper) {
	// Telegram defaults
	v.SetDefault("tg_token", defaultConfig.TgToken)

	// Database defaults
	v.SetDefault("db_path", defaultConfig.DBPath)

	// Models defaults
	v.SetDefault("models", defaultConfig.Models)
	v.SetDefault("steering_mode_enabled", defaultConfig.SteeringModeEnabled)

	// OpenAI defaults
	v.SetDefault("openai_api_key", defaultConfig.OpenAIAPIKey)
	v.SetDefault("main_system_prompt_file_path", defaultConfig.MainSystemPromptFilePath)
	v.SetDefault("greet_prompt", defaultConfig.GreetPrompt)
	v.SetDefault("cooldown_answer_prompt", defaultConfig.CooldownAnswerPrompt)
	v.SetDefault("summarization_prompt", defaultConfig.SummarizationPrompt)
	v.SetDefault("reply_answer_prompt", defaultConfig.ReplyAnswerPrompt)

	// LangChainGo defaults
	v.SetDefault("langchain.chat_history.max_messages_per_session", defaultConfig.LangChain.ChatHistory.MaxMessagesPerSession)
	v.SetDefault("langchain.chat_history.max_concurrent_sessions", defaultConfig.LangChain.ChatHistory.MaxConcurrentSessions)
	v.SetDefault("langchain.chat_history.operation_timeout", defaultConfig.LangChain.ChatHistory.OperationTimeout)
	v.SetDefault("langchain.memory.conversation_buffer.max_token_limit", defaultConfig.LangChain.Memory.ConversationBuffer.MaxTokenLimit)
	v.SetDefault("langchain.memory.conversation_buffer.summary_buffer.max_token_limit", defaultConfig.LangChain.Memory.ConversationBuffer.SummaryBuffer.MaxTokenLimit)
	v.SetDefault("langchain.conversion.preserve_unknown_types", defaultConfig.LangChain.Conversion.PreserveUnknownTypes)
	v.SetDefault("langchain.conversion.log_unsupported_types", defaultConfig.LangChain.Conversion.LogUnsupportedTypes)
	v.SetDefault("langchain.conversion.sanitize_content", defaultConfig.LangChain.Conversion.SanitizeContent)

	// Health check defaults
	v.SetDefault("health_check.enabled", defaultConfig.HealthCheck.Enabled)
	v.SetDefault("health_check.interval", defaultConfig.HealthCheck.Interval)
	v.SetDefault("health_check.timeout", defaultConfig.HealthCheck.Timeout)
	v.SetDefault("health_check.max_failures", defaultConfig.HealthCheck.MaxFailures)

	// Logging defaults
	v.SetDefault("log_level", defaultConfig.LogLevel)

	// Example dialog defaults
	v.SetDefault("example_dialogue", defaultConfig.ExampleDialogue)

	// Always-loaded skills default: explicit empty list, meaning no
	// always-loaded skills unless the config file or env provides names.
	v.SetDefault("always_loaded_skills", defaultConfig.AlwaysLoadedSkills)

	// MCP defaults
	v.SetDefault("mcp.enabled", false)
	// Note: mcp.timeout default is handled by MCPServerConfig.GetTimeout() method (30s)

	// Agents directory defaults
	v.SetDefault("agents_dir", defaultConfig.AgentsDir)

	// Aletheia defaults. Do not register a default for aletheia.validation_retries:
	// absence must stay distinct from an explicit zero. Do not default retired keys.
	v.SetDefault("aletheia.enabled", defaultConfig.Aletheia.Enabled)
	v.SetDefault("aletheia.max_steps", defaultConfig.Aletheia.MaxSteps)
	v.SetDefault("aletheia.timeout", defaultConfig.Aletheia.Timeout)
	v.SetDefault("aletheia.generator_backend", defaultConfig.Aletheia.GeneratorBackend)
	v.SetDefault("aletheia.verifier_backend", defaultConfig.Aletheia.VerifierBackend)
	v.SetDefault("aletheia.reviser_backend", defaultConfig.Aletheia.ReviserBackend)

	// agent_pool defaults
	v.SetDefault("agent_pool.max_workers", defaultConfig.AgentPool.MaxWorkers)
	v.SetDefault("agent_pool.queue_size", defaultConfig.AgentPool.QueueSize)
	v.SetDefault("agent_pool.non_blocking", defaultConfig.AgentPool.NonBlocking)
	v.SetDefault("agent_pool.task_timeout", defaultConfig.AgentPool.TaskTimeout)

	// Orchestrator defaults
	v.SetDefault("orchestrator.model", defaultConfig.Orchestrator.Model)
	v.SetDefault("orchestrator.rules_dir", defaultConfig.Orchestrator.RulesDir)
	v.SetDefault("orchestrator.max_subagents", defaultConfig.Orchestrator.MaxSubagents)
	v.SetDefault("orchestrator.max_iterations", defaultConfig.Orchestrator.MaxIterations)
	v.SetDefault("orchestrator.compaction.enabled", defaultConfig.Orchestrator.Compaction.Enabled)
	v.SetDefault("orchestrator.compaction.leaf_enabled", defaultConfig.Orchestrator.Compaction.LeafEnabled)
	v.SetDefault("orchestrator.compaction.trigger_ratio", defaultConfig.Orchestrator.Compaction.TriggerRatio)
	v.SetDefault("orchestrator.compaction.target_ratio", defaultConfig.Orchestrator.Compaction.TargetRatio)
	v.SetDefault("orchestrator.compaction.generation_reserve", defaultConfig.Orchestrator.Compaction.GenerationReserve)
	v.SetDefault("orchestrator.compaction.archive_dir", defaultConfig.Orchestrator.Compaction.ArchiveDir)
	v.SetDefault("orchestrator.compaction.cleanup_prompt", defaultConfig.Orchestrator.Compaction.CleanupPrompt)

	// DelegateTask defaults
	v.SetDefault("delegate_task.max_depth", defaultConfig.DelegateTask.MaxDepth)
	v.SetDefault("delegate_task.timeout", defaultConfig.DelegateTask.Timeout)

	// Dreaming defaults
	v.SetDefault("dreaming.model", defaultConfig.Dreaming.Model)
	v.SetDefault("dreaming.word_budget", defaultConfig.Dreaming.WordBudget)
	v.SetDefault("dreaming.run_timeout", defaultConfig.Dreaming.RunTimeout)
	v.SetDefault("dreaming.graph_agent_max_iterations", defaultConfig.Dreaming.GraphAgentMaxIterations)
	v.SetDefault("dreaming.buffer_dir", defaultConfig.Dreaming.BufferDir)
	v.SetDefault("dreaming.jobs", defaultConfig.Dreaming.Jobs)

	// CronTasks defaults
	v.SetDefault("cron_tasks.enabled", defaultConfig.CronTasks.Enabled)
	v.SetDefault("cron_tasks.timezone", defaultConfig.CronTasks.Timezone)
	v.SetDefault("cron_tasks.controller_interval", defaultConfig.CronTasks.ControllerInterval)
	v.SetDefault("cron_tasks.archive_interval", defaultConfig.CronTasks.ArchiveInterval)
	v.SetDefault("cron_tasks.archive_after", defaultConfig.CronTasks.ArchiveAfter)
	v.SetDefault("cron_tasks.archive_dir", defaultConfig.CronTasks.ArchiveDir)

	// ChatWiki defaults
	v.SetDefault("chat_wiki.wiki_dir", defaultConfig.ChatWiki.WikiDir)
	v.SetDefault("chat_wiki.index_prompt", defaultConfig.ChatWiki.IndexPrompt)
	v.SetDefault("chat_wiki.sparse_threshold", defaultConfig.ChatWiki.SparseThreshold)
	// New ChatWiki defaults
	v.SetDefault("chat_wiki.enabled", defaultConfig.ChatWiki.Enabled)
	v.SetDefault("chat_wiki.auto_compile", defaultConfig.ChatWiki.AutoCompile)
	v.SetDefault("chat_wiki.auto_compile_interval", defaultConfig.ChatWiki.AutoCompileInterval)
	v.SetDefault("chat_wiki.timeout", defaultConfig.ChatWiki.Timeout)
	v.SetDefault("chat_wiki.max_files_per_run", defaultConfig.ChatWiki.MaxFilesPerRun)
	v.SetDefault("chat_wiki.context_window", defaultConfig.ChatWiki.ContextWindow)

	// Embedders defaults
	v.SetDefault("embedders", defaultConfig.Embedders)

	// Rerankers defaults
	v.SetDefault("rerankers", defaultConfig.Rerankers)

	// graph_memory defaults
	v.SetDefault("graph_memory.enabled", defaultConfig.GraphMemory.Enabled)
	v.SetDefault("graph_memory.allow_delegated", defaultConfig.GraphMemory.AllowDelegated)
	v.SetDefault("graph_memory.database_backend", defaultConfig.GraphMemory.DatabaseBackend)
	v.SetDefault("graph_memory.single_episode_extraction", defaultConfig.GraphMemory.SingleEpisodeExtraction)
	v.SetDefault("graph_memory.addr", defaultConfig.GraphMemory.Addr)
	v.SetDefault("graph_memory.connect_timeout", defaultConfig.GraphMemory.ConnectTimeout)
	v.SetDefault("graph_memory.read_timeout", defaultConfig.GraphMemory.ReadTimeout)
	v.SetDefault("graph_memory.write_timeout", defaultConfig.GraphMemory.WriteTimeout)
	v.SetDefault("graph_memory.query_timeout", defaultConfig.GraphMemory.QueryTimeout)
	v.SetDefault("graph_memory.vector_dimension", defaultConfig.GraphMemory.VectorDimension)
	v.SetDefault("graph_memory.metric", defaultConfig.GraphMemory.Metric)
	v.SetDefault("graph_memory.language_instruction", defaultConfig.GraphMemory.LanguageInstruction)
	v.SetDefault("graph_memory.journal.worker_concurrency", defaultConfig.GraphMemory.Journal.WorkerConcurrency)
	v.SetDefault("graph_memory.journal.retry_base", defaultConfig.GraphMemory.Journal.RetryBase)
	v.SetDefault("graph_memory.journal.retry_cap", defaultConfig.GraphMemory.Journal.RetryCap)
	v.SetDefault("graph_memory.journal.max_attempts", defaultConfig.GraphMemory.Journal.MaxAttempts)
	v.SetDefault("graph_memory.journal.job_timeout", defaultConfig.GraphMemory.Journal.JobTimeout)
	v.SetDefault("graph_memory.journal.drain_grace", defaultConfig.GraphMemory.Journal.DrainGrace)
	v.SetDefault("graph_memory.journal.per_chat_limit", defaultConfig.GraphMemory.Journal.PerChatLimit)
	v.SetDefault("graph_memory.journal.global_limit", defaultConfig.GraphMemory.Journal.GlobalLimit)
	v.SetDefault("graph_memory.journal.max_entry_bytes", defaultConfig.GraphMemory.Journal.MaxEntryBytes)
	v.SetDefault("graph_memory.tools.max_raw_args_bytes", defaultConfig.GraphMemory.Tools.MaxRawArgsBytes)
	v.SetDefault("graph_memory.tools.max_name_bytes", defaultConfig.GraphMemory.Tools.MaxNameBytes)
	v.SetDefault("graph_memory.tools.max_text_bytes", defaultConfig.GraphMemory.Tools.MaxTextBytes)
	v.SetDefault("graph_memory.tools.max_source_description_bytes", defaultConfig.GraphMemory.Tools.MaxSourceDescriptionBytes)
	v.SetDefault("graph_memory.tools.max_query_bytes", defaultConfig.GraphMemory.Tools.MaxQueryBytes)
	v.SetDefault("graph_memory.entity_types.custom", defaultConfig.GraphMemory.EntityTypes.Custom)
	v.SetDefault("graph_memory.entity_types.excluded", defaultConfig.GraphMemory.EntityTypes.Excluded)
	v.SetDefault("graph_memory.entity_types.max_name_bytes", defaultConfig.GraphMemory.EntityTypes.MaxNameBytes)
	v.SetDefault("graph_memory.entity_types.max_description_bytes", defaultConfig.GraphMemory.EntityTypes.MaxDescriptionBytes)
	v.SetDefault("graph_memory.search.node_cap", defaultConfig.GraphMemory.Search.NodeCap)
	v.SetDefault("graph_memory.search.fusion.method", defaultConfig.GraphMemory.Search.Fusion.Method)
	v.SetDefault("graph_memory.search.fusion.rank_constant", defaultConfig.GraphMemory.Search.Fusion.RankConstant)
	v.SetDefault("graph_memory.search.fusion.bm25_weight", defaultConfig.GraphMemory.Search.Fusion.BM25Weight)
	v.SetDefault("graph_memory.search.fusion.cosine_weight", defaultConfig.GraphMemory.Search.Fusion.CosineWeight)
	v.SetDefault("graph_memory.search.fusion.bm25_temperature", defaultConfig.GraphMemory.Search.Fusion.BM25Temperature)
	v.SetDefault("graph_memory.search.fusion.cosine_temperature", defaultConfig.GraphMemory.Search.Fusion.CosineTemperature)
	v.SetDefault("graph_memory.search.fusion.normalization", defaultConfig.GraphMemory.Search.Fusion.Normalization)
	v.SetDefault("graph_memory.search.fusion.power", defaultConfig.GraphMemory.Search.Fusion.Power)

	v.SetDefault("graph_memory.search.facts_cap", defaultConfig.GraphMemory.Search.FactsCap)
	v.SetDefault("graph_memory.search.overfetch_factor", defaultConfig.GraphMemory.Search.OverfetchFactor)
	v.SetDefault("graph_memory.search.episodes_default_limit", defaultConfig.GraphMemory.Search.EpisodesDefaultLimit)
	v.SetDefault("graph_memory.search.episodes_max_limit", defaultConfig.GraphMemory.Search.EpisodesMaxLimit)
	v.SetDefault("graph_memory.search.result_budget_bytes", defaultConfig.GraphMemory.Search.ResultBudgetBytes)
	v.SetDefault("graph_memory.search.node_min_bm25_score", defaultConfig.GraphMemory.Search.NodeMinBM25Score)
	v.SetDefault("graph_memory.search.facts_min_bm25_score", defaultConfig.GraphMemory.Search.FactsMinBM25Score)
	v.SetDefault("graph_memory.user_context.enabled", defaultConfig.GraphMemory.UserContext.Enabled)
	v.SetDefault("graph_memory.user_context.use_message_embedding", defaultConfig.GraphMemory.UserContext.UseMessageEmbedding)
	v.SetDefault("graph_memory.user_context.top_n", defaultConfig.GraphMemory.UserContext.TopN)
	v.SetDefault("graph_memory.user_context.message_top_n", defaultConfig.GraphMemory.UserContext.MessageTopN)
	v.SetDefault("graph_memory.user_context.candidate_limit", defaultConfig.GraphMemory.UserContext.CandidateLimit)
	v.SetDefault("graph_memory.user_context.max_context_bytes", defaultConfig.GraphMemory.UserContext.MaxContextBytes)
	v.SetDefault("graph_memory.user_context.timeout", defaultConfig.GraphMemory.UserContext.Timeout)

	// Metrics defaults
	v.SetDefault("metrics.enabled", defaultConfig.Metrics.Enabled)
	v.SetDefault("metrics.addr", defaultConfig.Metrics.Addr)
	v.SetDefault("metrics.path", defaultConfig.Metrics.Path)

	// tool_search defaults
	v.SetDefault("tool_search.enabled", defaultConfig.ToolSearch.Enabled)
	v.SetDefault("tool_search.always_eager", defaultConfig.ToolSearch.AlwaysEager)
	v.SetDefault("tool_search.extra_deferred", defaultConfig.ToolSearch.ExtraDeferred)
	v.SetDefault("tool_search.search_limit", defaultConfig.ToolSearch.SearchLimit)
	v.SetDefault("tool_search.schema_budget_bytes", defaultConfig.ToolSearch.SchemaBudgetBytes)
	v.SetDefault("tool_search.search_result_budget_bytes", defaultConfig.ToolSearch.SearchResultBudgetBytes)

	// image_generation defaults. Every leaf gets a default so an
	// environment-only configuration resolves through the dotted
	// AutomaticEnv spelling during the whole-struct decode.
	v.SetDefault("image_generation.enabled", defaultConfig.ImageGeneration.Enabled)
	v.SetDefault("image_generation.type", defaultConfig.ImageGeneration.Type)
	v.SetDefault("image_generation.endpoint", defaultConfig.ImageGeneration.Endpoint)
	v.SetDefault("image_generation.api_key", defaultConfig.ImageGeneration.APIKey)
	v.SetDefault("image_generation.model", defaultConfig.ImageGeneration.Model)
	v.SetDefault("image_generation.prompt_extend", defaultConfig.ImageGeneration.PromptExtend)

	// filesystem defaults. Every leaf gets a default so an environment-only
	// configuration resolves through the whole-struct decode.
	v.SetDefault("filesystem.enabled", defaultConfig.Filesystem.Enabled)
	v.SetDefault("filesystem.allowed_directories", defaultConfig.Filesystem.AllowedDirectories)

	// shell defaults. Shell configuration is YAML-only; keep defaults only
	// for the shared leaves so the whole-struct decode preserves explicit
	// empty lists and does not inject old single-runtime keys.
	shellDefaults := defaultConfig.Shell
	v.SetDefault("shell.enabled", shellDefaults.Enabled)
	v.SetDefault("shell.shell", shellDefaults.Shell)
	v.SetDefault("shell.timeout", shellDefaults.Timeout)
	v.SetDefault("shell.max_output_bytes", shellDefaults.MaxOutputBytes)
}

func SetFlags(cmd *cobra.Command) {
	cmd.PersistentFlags().String("config", "", "config file (default is ./config.yaml)")
	cmd.PersistentFlags().String("token", "", "Telegram bot token")
	cmd.PersistentFlags().String("db-path", "", "Database path")
	cmd.PersistentFlags().String("log-level", defaultConfig.LogLevel, "Logging level")
}

// bindFlags binds command line flags to Viper
func bindFlags(cmd *cobra.Command, v *viper.Viper) error {
	// Check if cmd is nil to prevent panics
	if cmd == nil {
		return fmt.Errorf("command cannot be nil")
	}

	// Check if persistent flag exist before binding
	if configFlag := cmd.PersistentFlags().Lookup("config"); configFlag != nil {
		if err := v.BindPFlag("config", configFlag); err != nil {
			return fmt.Errorf("failed to bind config flag: %w", err)
		}
	}

	// Telegram flag
	if tokenFlag := cmd.PersistentFlags().Lookup("token"); tokenFlag != nil {
		if err := v.BindPFlag("tg_token", tokenFlag); err != nil {
			return fmt.Errorf("failed to bind tg_token flag: %w", err)
		}
	} else {
		return fmt.Errorf("token flag not found")
	}

	// Database flag
	if dbPathFlag := cmd.PersistentFlags().Lookup("db-path"); dbPathFlag != nil {
		if err := v.BindPFlag("db_path", dbPathFlag); err != nil {
			return fmt.Errorf("failed to bind db_path flag: %w", err)
		}
	}

	// Logging flag
	if logLevelFlag := cmd.PersistentFlags().Lookup("log-level"); logLevelFlag != nil {
		if err := v.BindPFlag("log_level", logLevelFlag); err != nil {
			return fmt.Errorf("failed to bind log_level flag: %w", err)
		}
	}

	if err := bindEnvironment(v); err != nil {
		return err
	}

	// cmd.Flags().VisitAll(func(f *pflag.Flag) {
	// 	// Determine the naming convention of the flags when represented in the config file
	// 	configName := f.Name

	// 	// Apply the viper config value to the flag when the flag is not set and viper has a value
	// 	if !f.Changed && v.IsSet(configName) {
	// 		val := v.Get(configName)
	// 		cmd.Flags().Set(f.Name, fmt.Sprintf("%v", val))
	// 	}
	// })

	return nil
}

// bindEnvironment activates viper's environment resolution: the TG_BOT
// prefix, the dash-to-underscore replacer, AutomaticEnv, and the explicit
// bindings for the documented snake-case names. It is factored out of
// bindFlags so tests can run the exact production env setup on their own
// viper instance instead of a partial copy that would drift.
func bindEnvironment(v *viper.Viper) error {
	v.SetEnvPrefix("TG_BOT")

	// Environment variables can't have dashes in them, so bind them to their equivalent
	// keys with underscores, e.g. --favorite-color to TG_BOT_FAVORITE_COLOR
	v.SetEnvKeyReplacer(strings.NewReplacer("-", "_"))

	// Enable automatic environment variable binding
	v.AutomaticEnv()
	// Bind the nested keys to shell-friendly underscore names, including
	// optional keys.
	for _, binding := range []struct {
		key string
		env string
	}{
		{"filesystem.enabled", "TG_BOT_FILESYSTEM_ENABLED"},
		{"filesystem.allowed_directories", "TG_BOT_FILESYSTEM_ALLOWED_DIRECTORIES"},
		{"graph_memory.user_context.enabled", "TG_BOT_GRAPHMEMORY_USER_CONTEXT_ENABLED"},
		{"graph_memory.user_context.use_message_embedding", "TG_BOT_GRAPHMEMORY_USER_CONTEXT_USE_MESSAGE_EMBEDDING"},
		{"graph_memory.user_context.top_n", "TG_BOT_GRAPHMEMORY_USER_CONTEXT_TOP_N"},
		{"graph_memory.user_context.message_top_n", "TG_BOT_GRAPHMEMORY_USER_CONTEXT_MESSAGE_TOP_N"},
		{"graph_memory.user_context.candidate_limit", "TG_BOT_GRAPHMEMORY_USER_CONTEXT_CANDIDATE_LIMIT"},
		{"graph_memory.user_context.max_context_bytes", "TG_BOT_GRAPHMEMORY_USER_CONTEXT_MAX_CONTEXT_BYTES"},
		{"graph_memory.user_context.timeout", "TG_BOT_GRAPHMEMORY_USER_CONTEXT_TIMEOUT"},
		{"graph_memory.search.node_min_cosine_score", "TG_BOT_GRAPHMEMORY_SEARCH_NODE_MIN_COSINE_SCORE"},
		{"graph_memory.search.fusion.method", "TG_BOT_GRAPHMEMORY_SEARCH_FUSION_METHOD"},
		{"graph_memory.search.fusion.rank_constant", "TG_BOT_GRAPHMEMORY_SEARCH_FUSION_RANK_CONSTANT"},
		{"graph_memory.search.fusion.bm25_weight", "TG_BOT_GRAPHMEMORY_SEARCH_FUSION_BM25_WEIGHT"},
		{"graph_memory.search.fusion.cosine_weight", "TG_BOT_GRAPHMEMORY_SEARCH_FUSION_COSINE_WEIGHT"},
		{"graph_memory.search.fusion.bm25_temperature", "TG_BOT_GRAPHMEMORY_SEARCH_FUSION_BM25_TEMPERATURE"},
		{"graph_memory.search.fusion.cosine_temperature", "TG_BOT_GRAPHMEMORY_SEARCH_FUSION_COSINE_TEMPERATURE"},
		{"graph_memory.search.fusion.normalization", "TG_BOT_GRAPHMEMORY_SEARCH_FUSION_NORMALIZATION"},
		{"graph_memory.search.fusion.power", "TG_BOT_GRAPHMEMORY_SEARCH_FUSION_POWER"},

		{"graph_memory.search.facts_min_cosine_score", "TG_BOT_GRAPHMEMORY_SEARCH_FACTS_MIN_COSINE_SCORE"},
		{"graph_memory.search.node_min_bm25_score", "TG_BOT_GRAPHMEMORY_SEARCH_NODE_MIN_BM25_SCORE"},
		{"graph_memory.search.facts_min_bm25_score", "TG_BOT_GRAPHMEMORY_SEARCH_FACTS_MIN_BM25_SCORE"},
		{"graph_memory.reranker_name", "TG_BOT_GRAPHMEMORY_RERANKER_NAME"},
		{"graph_memory.search.reranker_min_score", "TG_BOT_GRAPHMEMORY_SEARCH_RERANKER_MIN_SCORE"},
		{"aletheia.enabled", "TG_BOT_ALETHEIA_ENABLED"},
		{"aletheia.max_steps", "TG_BOT_ALETHEIA_MAX_STEPS"},
		{"aletheia.validation_retries", "TG_BOT_ALETHEIA_VALIDATION_RETRIES"},
		{"aletheia.timeout", "TG_BOT_ALETHEIA_TIMEOUT"},
		{"aletheia.generator_backend", "TG_BOT_ALETHEIA_GENERATOR_BACKEND"},
		{"aletheia.verifier_backend", "TG_BOT_ALETHEIA_VERIFIER_BACKEND"},
		{"aletheia.reviser_backend", "TG_BOT_ALETHEIA_REVISER_BACKEND"},
		{"aletheia.instructions", "TG_BOT_ALETHEIA_INSTRUCTIONS"},
		{"aletheia.generator_prompt.base", "TG_BOT_ALETHEIA_GENERATOR_PROMPT_BASE"},
		{"aletheia.generator_prompt.instructions", "TG_BOT_ALETHEIA_GENERATOR_PROMPT_INSTRUCTIONS"},
		{"aletheia.verifier_prompt.base", "TG_BOT_ALETHEIA_VERIFIER_PROMPT_BASE"},
		{"aletheia.verifier_prompt.instructions", "TG_BOT_ALETHEIA_VERIFIER_PROMPT_INSTRUCTIONS"},
		{"aletheia.reviser_prompt.base", "TG_BOT_ALETHEIA_REVISER_PROMPT_BASE"},
		{"aletheia.reviser_prompt.instructions", "TG_BOT_ALETHEIA_REVISER_PROMPT_INSTRUCTIONS"},
	} {
		if err := v.BindEnv(binding.key, binding.env); err != nil {
			return fmt.Errorf("failed to bind %s: %w", binding.env, err)
		}
	}

	// Explicit bindings keep the documented environment-variable names stable
	// while the Viper keys use the canonical snake_case names.
	if err := v.BindEnv("log_level", "TG_BOT_LOG_LEVEL"); err != nil {
		return fmt.Errorf("failed to bind TG_BOT_LOG_LEVEL: %w", err)
	}
	if err := v.BindEnv("tg_token", "TG_BOT_TG_TOKEN"); err != nil {
		return fmt.Errorf("failed to bind TG_BOT_TG_TOKEN: %w", err)
	}
	if err := v.BindEnv("db_path", "TG_BOT_DB_PATH"); err != nil {
		return fmt.Errorf("failed to bind TG_BOT_DB_PATH: %w", err)
	}
	if err := v.BindEnv("openai_api_key", "TG_BOT_OPENAI_API_KEY"); err != nil {
		return fmt.Errorf("failed to bind TG_BOT_OPENAI_API_KEY: %w", err)
	}
	return nil
}

// Retired Aletheia keys and the flat names advertised by old templates.
const (
	legacyAletheiaMaxAttemptsKey       = "aletheia.max_attempts"
	legacyAletheiaVerifierThresholdKey = "aletheia.verifier_threshold"
	legacyFlatEnvMaxAttempts           = "TG_BOT_ALETHEIA_MAX_ATTEMPTS"
	legacyFlatEnvVerifierThreshold     = "TG_BOT_ALETHEIA_VERIFIER_THRESHOLD"
)

// warnLegacyAletheiaKeys reports retired Aletheia keys present in loaded
// configuration or environment inputs. Each key warns once per load without
// logging its value.
func warnLegacyAletheiaKeys(v *viper.Viper) {
	if v == nil {
		return
	}
	logger := logging.GetLogger()
	if logger == nil {
		return
	}
	for _, entry := range []struct {
		key     string
		flatEnv string
		message string
	}{
		{
			key:     legacyAletheiaMaxAttemptsKey,
			flatEnv: legacyFlatEnvMaxAttempts,
			message: "aletheia.max_attempts is no longer supported and was ignored; set aletheia.max_steps for the solver step budget and optionally aletheia.validation_retries for per-role validation retries; old attempt counts do not translate directly",
		},
		{
			key:     legacyAletheiaVerifierThresholdKey,
			flatEnv: legacyFlatEnvVerifierThreshold,
			message: "aletheia.verifier_threshold is no longer supported and was ignored; remove it and use the verifier's approve, revise, restart, or inconclusive verdicts; old thresholds do not translate directly",
		},
	} {
		if v.InConfig(entry.key) || v.IsSet(entry.key) || os.Getenv(entry.flatEnv) != "" {
			logger.WithString("key", entry.key).Warn(entry.message)
		}
	}
}

// readConfigFile reads configuration from file if specified
func readConfigFile(v *viper.Viper) error {
	// Set default config file name and type
	if cfgFile := v.GetString("config"); cfgFile != "" {
		fmt.Println("Using config file:", cfgFile)
		v.SetConfigFile(cfgFile)
	} else {
		// otherwise, use default
		fmt.Println("Using default config file")
		v.SetConfigName("config")
		v.SetConfigType("yaml")
		v.AddConfigPath(".")
		v.AddConfigPath("./config")
		v.AddConfigPath("$HOME/.openai-tgbot")
	}

	// Read config file if it exists
	if err := v.ReadInConfig(); err != nil {
		if _, ok := err.(viper.ConfigFileNotFoundError); !ok {
			return err
		}
		// Config file not found is not an error, just log it
		// The application will use defaults and environment variables
	}
	v.ConfigFileUsed()
	return nil
}

// loadFromViper loads configuration values from Viper
func loadFromViper(v *viper.Viper, cfg *Config) error {
	if err := validateRawGenerationReserve(v); err != nil {
		return err
	}
	cfg.SteeringModeEnabled = v.GetBool("steering_mode_enabled")

	// Telegram configuration
	cfg.TgToken = v.GetString("tg_token")

	// Database configuration
	cfg.DBPath = v.GetString("db_path")

	// Models configuration
	if err := v.UnmarshalKey("models", &cfg.Models); err != nil {
		return fmt.Errorf("failed to unmarshal models: %w", err)
	}

	// OpenAI configuration
	cfg.OpenAIAPIKey = v.GetString("openai_api_key")
	cfg.MainSystemPromptFilePath = v.GetString("main_system_prompt_file_path")
	cfg.GreetPrompt = v.GetString("greet_prompt")
	cfg.CooldownAnswerPrompt = v.GetString("cooldown_answer_prompt")
	cfg.ReplyAnswerPrompt = v.GetString("reply_answer_prompt")

	// LangChainGo configuration
	if err := v.UnmarshalKey("langchain", &cfg.LangChain); err != nil {
		return fmt.Errorf("failed to unmarshal langchain: %w", err)
	}

	// Health check configuration
	if err := v.UnmarshalKey("health_check", &cfg.HealthCheck); err != nil {
		return fmt.Errorf("failed to unmarshal health_check: %w", err)
	}

	// Logging configuration
	cfg.LogLevel = v.GetString("log_level")

	// Example dialog configuration
	if err := v.UnmarshalKey("example_dialogue", &cfg.ExampleDialogue); err != nil {
		return fmt.Errorf("failed to unmarshal example_dialogue: %w", err)
	}

	// MCP configuration
	if err := v.UnmarshalKey("mcp", &cfg.MCP); err != nil {
		return fmt.Errorf("failed to unmarshal mcp: %w", err)
	}

	// Aletheia configuration
	if err := v.UnmarshalKey("aletheia", &cfg.Aletheia); err != nil {
		return fmt.Errorf("failed to unmarshal aletheia: %w", err)
	}

	// AgentPool configuration
	if err := v.UnmarshalKey("agent_pool", &cfg.AgentPool); err != nil {
		return fmt.Errorf("failed to unmarshal agent_pool: %w", err)
	}

	// Worker configuration: the subtree is validated strictly (exact key
	// allowlist, exact types) before decoding, so unknown or wrong-typed
	// keys fail the load naming the key. Defaults are then backfilled for
	// the keys the file does not carry; present keys keep their decoded
	// values, including deliberately invalid ones that validation rejects.
	subtree, err := strictWorkerSubtree(v)
	if err != nil {
		return fmt.Errorf("invalid worker configuration: %w", err)
	}
	if err := v.UnmarshalKey("worker", &cfg.Worker); err != nil {
		return fmt.Errorf("failed to unmarshal worker: %w", err)
	}
	applyWorkerDefaults(&cfg.Worker, subtree)

	// CronTasks configuration
	if err := v.UnmarshalKey("cron_tasks", &cfg.CronTasks); err != nil {
		return fmt.Errorf("failed to unmarshal cron_tasks: %w", err)
	}

	// ChatWiki configuration
	if err := v.UnmarshalKey("chat_wiki", &cfg.ChatWiki); err != nil {
		return fmt.Errorf("failed to unmarshal chat_wiki: %w", err)
	}

	// Embedders configuration
	if err := v.UnmarshalKey("embedders", &cfg.Embedders); err != nil {
		return fmt.Errorf("failed to unmarshal embedders: %w", err)
	}

	// Rerankers configuration
	if err := v.UnmarshalKey("rerankers", &cfg.Rerankers); err != nil {
		return fmt.Errorf("failed to unmarshal rerankers: %w", err)
	}

	// GraphMemory configuration
	if err := v.UnmarshalKey("graph_memory", &cfg.GraphMemory); err != nil {
		return fmt.Errorf("failed to unmarshal graph_memory: %w", err)
	}

	// Metrics configuration
	if err := v.UnmarshalKey("metrics", &cfg.Metrics); err != nil {
		return fmt.Errorf("failed to unmarshal metrics: %w", err)
	}

	// Image generation configuration. The whole-struct decode after this
	// function resolves environment overrides for the nested leaves.
	if err := v.UnmarshalKey("image_generation", &cfg.ImageGeneration); err != nil {
		return fmt.Errorf("failed to unmarshal image_generation: %w", err)
	}

	// Filesystem configuration. Explicit bindings cover the underscore
	// environment names; the whole-struct decode resolves their values.
	if err := v.UnmarshalKey("filesystem", &cfg.Filesystem); err != nil {
		return fmt.Errorf("failed to unmarshal filesystem: %w", err)
	}

	// Shell configuration. YAML-only: no explicit bindings are added, and
	// the whole-struct decode after this function resolves dotted env leaves.
	if err := v.UnmarshalKey("shell", &cfg.Shell); err != nil {
		return fmt.Errorf("failed to unmarshal shell: %w", err)
	}

	return nil
}

// modelValidator is the singleton validator for per-model config validation.
// It is a separate instance from the cron validator, which carries
// cron-specific rules.
var (
	modelValidator     *validator.Validate
	modelValidatorOnce sync.Once
)

// getModelValidator returns the singleton validator used for per-model
// config validation. It hosts the custom "capability" rule derived from
// the models.Capability constants.
func getModelValidator() *validator.Validate {
	modelValidatorOnce.Do(func() {
		modelValidator = validator.New(validator.WithRequiredStructEnabled())
		// Tag names are compile-time constants; RegisterValidation can only
		// fail on an empty tag, so the error is impossible and discarded.
		_ = modelValidator.RegisterValidation("capability", validateCapability)
	})
	return modelValidator
}

// knownCapabilitiesSet is the accepted set of Capability values, built from
// the models.Capability constants so the constants remain the single source
// of truth. Adding or removing a constant automatically extends or tightens
// validation with no other edit.
var (
	knownCapabilitiesOnce sync.Once
	knownCapabilitiesSet  map[models.Capability]struct{}
)

func knownCapabilities() map[models.Capability]struct{} {
	knownCapabilitiesOnce.Do(func() {
		knownCapabilitiesSet = map[models.Capability]struct{}{
			models.CapabilityText:               {},
			models.CapabilityImageUnderstanding: {},
			models.CapabilityVideoUnderstanding: {},
			models.CapabilityAudioUnderstanding: {},
		}
	})
	return knownCapabilitiesSet
}

// validateCapability is the custom validator/v10 rule registered under the
// tag name "capability". It accepts exactly the values of the
// models.Capability constants and rejects everything else (typos, wrong
// case, whitespace variants, non-string scalars coerced by viper).
func validateCapability(fl validator.FieldLevel) bool {
	val := models.Capability(fl.Field().String())
	_, ok := knownCapabilities()[val]
	return ok
}

// formatModelValidationError turns a validator/v10 failure on a ModelConfig
// into a plain-language error naming the model (or its position in the
// models list) and the offending value, so the message is actionable
// without knowledge of the validator library.
func formatModelValidationError(m *ModelConfig, index int, err error) error {
	name := m.Name
	if name == "" {
		name = fmt.Sprintf("model at position %d", index)
	}
	if verrs, ok := err.(validator.ValidationErrors); ok {
		for _, fe := range verrs {
			if fe.Tag() == "capability" {
				return fmt.Errorf(
					"model %q has invalid capability %q; valid values are %s, %s, %s, %s",
					name,
					fe.Value(),
					models.CapabilityText,
					models.CapabilityImageUnderstanding,
					models.CapabilityVideoUnderstanding,
					models.CapabilityAudioUnderstanding,
				)
			}
			if fe.Field() == "ThinkingMode" {
				return fmt.Errorf(
					"model %q has invalid thinking_mode %q; valid values are none, minimal, low, medium, high, xhigh, max, auto",
					name,
					fe.Value(),
				)
			}
		}
	}
	return fmt.Errorf("model %q failed validation: %w", name, err)
}

// validate checks if the configuration is valid
func validateDuplicateModelNames(models []ModelConfig) error {
	seen := make(map[string]int, len(models))
	for i := range models {
		if first, duplicate := seen[models[i].Name]; duplicate {
			//nolint:staticcheck // startup guidance is written as a complete sentence for operators
			return fmt.Errorf(
				"models[%d].name duplicates models[%d].name (%q). Choose a unique backend name.",
				i, first, models[i].Name,
			)
		}
		seen[models[i].Name] = i
	}
	return nil
}

func (c *Config) validate() error {
	if c.DelegateTask.MaxDepth < 0 {
		return fmt.Errorf("delegate_task.max_depth must be nonnegative")
	}
	if c.TgToken == "" {
		return fmt.Errorf("telegram bot token is required")
	}

	// Model names are registry keys and must be unique across the entire
	// configured list before any registry construction.
	if err := validateDuplicateModelNames(c.Models); err != nil {
		return err
	}

	// ImageGeneration provider completeness: fatal at startup, before any
	// subsystem starts. Executor construction logs and degrades instead,
	// so this must stay in configuration validation.
	if err := c.ImageGeneration.validate(); err != nil {
		return err
	}

	// Filesystem validation is a disabled no-op; invalid allowed-directory
	// entries are handled at tool construction.
	if err := c.Filesystem.validate(); err != nil {
		return err
	}

	// Shell validation is enabled-gated and validates shared settings and
	// every configured environment with environment-scoped paths.
	if err := c.Shell.validate(); err != nil {
		return err
	}

	// Validate CronTasks configuration
	if err := c.CronTasks.Validate(); err != nil {
		return fmt.Errorf("cron_tasks configuration error: %w", err)
	}

	// Dreaming section: own value types and job well-formedness always; the
	// cron-enabled cross-check and the advisory warnings fire only when
	// jobs are configured.
	if err := c.validateDreaming(); err != nil {
		return err
	}

	// Validate Metrics path when the endpoint is enabled. Defense in depth:
	// the lifecycle starter repeats this check before opening the listener.
	if c.Metrics.Enabled {
		if c.Metrics.Path == "" {
			return fmt.Errorf("metrics.path must not be empty when metrics is enabled")
		}
		if !strings.HasPrefix(c.Metrics.Path, "/") {
			return fmt.Errorf("metrics.path must start with %q, got: %s", "/", c.Metrics.Path)
		}
		if strings.Contains(c.Metrics.Path, "..") {
			return fmt.Errorf("metrics.path must not contain %q (path traversal): %s", "..", c.Metrics.Path)
		}
	}

	// Validate ChatWiki configuration
	if c.ChatWiki.WikiDir != "" {
		forbidden := []string{"/", "/etc", "/usr", "/bin", "/sbin", "/var", "/sys", "/proc", "/dev"}
		for _, d := range forbidden {
			if c.ChatWiki.WikiDir == d {
				return fmt.Errorf("chat_wiki.wiki_dir cannot be set to system directory: %s", d)
			}
		}
	}
	if c.ChatWiki.SparseThreshold < 1 {
		return fmt.Errorf("chat_wiki.sparse_threshold must be at least 1, got: %d", c.ChatWiki.SparseThreshold)
	}

	// Validate new ChatWiki fields
	if c.ChatWiki.Enabled {
		if c.ChatWiki.WikiDir == "" {
			return fmt.Errorf("chat_wiki.wiki_dir is required when wiki is enabled")
		}
	}
	if _, err := time.ParseDuration(c.ChatWiki.Timeout); err != nil {
		return fmt.Errorf("chat_wiki.timeout must be a valid duration (e.g., \"600s\"), got: %s", c.ChatWiki.Timeout)
	}
	if c.ChatWiki.MaxFilesPerRun <= 0 || c.ChatWiki.MaxFilesPerRun > 50 {
		return fmt.Errorf("chat_wiki.max_files_per_run must be between 1 and 50, got: %d", c.ChatWiki.MaxFilesPerRun)
	}
	if c.ChatWiki.ContextWindow <= 0 {
		return fmt.Errorf("chat_wiki.context_window must be positive, got: %d", c.ChatWiki.ContextWindow)
	}
	if c.ChatWiki.AutoCompileInterval != "" {
		interval, err := time.ParseDuration(c.ChatWiki.AutoCompileInterval)
		if err != nil {
			return fmt.Errorf("chat_wiki.auto_compile_interval must be a valid duration (e.g., \"30m\"), got: %s", c.ChatWiki.AutoCompileInterval)
		}
		if interval < time.Minute {
			return fmt.Errorf("chat_wiki.auto_compile_interval must be at least 1 minute, got: %s", c.ChatWiki.AutoCompileInterval)
		}
	}

	// Admin IDs must be positive Telegram user IDs and must also be
	// allowed users; a violation is a privilege misconfiguration that
	// must stop startup rather than silently degrade enforcement.
	if len(c.AdminUsers) > 0 {
		allowSet := make(map[int64]struct{}, len(c.AllowUsers))
		for _, id := range c.AllowUsers {
			allowSet[id] = struct{}{}
		}
		var nonPositive, notAllowed []int64
		for _, id := range c.AdminUsers {
			if id <= 0 {
				nonPositive = append(nonPositive, id)
				continue
			}
			if _, ok := allowSet[id]; !ok {
				notAllowed = append(notAllowed, id)
			}
		}
		if len(nonPositive) > 0 {
			return fmt.Errorf("admin_users contains non-positive IDs %v; Telegram user IDs are positive, remove or fix them", nonPositive)
		}
		if len(notAllowed) > 0 {
			return fmt.Errorf("admin_users contains IDs %v that are not in allow_users; every admin_users entry must also appear in allow_users", notAllowed)
		}
	}

	// Embedder entries are validated structurally whenever present, even
	// when no consumer is enabled: a malformed section must fail the load
	// instead of surfacing later at registry construction. Duplicate names
	// would collide as registry keys, so they are rejected here.
	seenEmbedders := make(map[string]struct{})
	for i := range len(c.Embedders) {
		e := c.Embedders[i]
		if err := e.Validate(); err != nil {
			return fmt.Errorf("embedders configuration error (entry %d): %w", i, err)
		}
		if _, dup := seenEmbedders[e.Name]; dup {
			return fmt.Errorf("embedders configuration error (entry %d): duplicate embedder name %q; embedder names must be unique across entries", i, e.Name)
		}
		seenEmbedders[e.Name] = struct{}{}
	}

	// Reranker entries follow the same rule as embedders: structural
	// validation whenever present, duplicate names rejected as registry
	// key collisions.
	seenRerankers := make(map[string]struct{})
	for i := range len(c.Rerankers) {
		r := c.Rerankers[i]
		if err := r.Validate(); err != nil {
			return fmt.Errorf("rerankers configuration error (entry %d): %w", i, err)
		}
		if _, dup := seenRerankers[r.Name]; dup {
			return fmt.Errorf("rerankers configuration error (entry %d): duplicate reranker name %q; reranker names must be unique across entries", i, r.Name)
		}
		seenRerankers[r.Name] = struct{}{}
	}

	// GraphMemory section: own value types always, model/embedder
	// cross-references only when the section is enabled.
	if err := c.validateGraphMemory(); err != nil {
		return err
	}

	// Worker tunables: positive pool numbers and strictly positive
	// parseable durations; bad values fail startup loudly rather than
	// degrading silently. A zero queue size would mean unbounded pool
	// admission, so it is rejected like a negative one.
	if c.Worker.PoolMaxWorkers < 1 {
		return fmt.Errorf("worker.pool_max_workers must be at least 1, got: %d", c.Worker.PoolMaxWorkers)
	}
	if c.Worker.PoolQueueSize < 1 {
		return fmt.Errorf("worker.pool_queue_size must be at least 1, got: %d", c.Worker.PoolQueueSize)
	}
	if _, err := c.Worker.GetIdleRetireTimeout(); err != nil {
		return err
	}
	if _, err := c.Worker.GetSuspendCooldown(); err != nil {
		return err
	}

	// Validate capabilities on each configured model. Unknown values fail
	// fast at startup; the registry trusts this input (no re-validation).
	for i := range c.Models {
		if err := getModelValidator().Struct(&c.Models[i]); err != nil {
			return formatModelValidationError(&c.Models[i], i, err)
		}
	}

	// Aletheia value checks run unconditionally so malformed values fail at
	// load before any work starts; role backend names are cross-checked
	// against configured models only when the tool is enabled.
	if err := c.validateAletheia(); err != nil {
		return err
	}

	if err := c.validateCompaction(); err != nil {
		return err
	}

	return nil
}

// String returns a string representation of the configuration
func (c *Config) String() string {
	var sb strings.Builder

	sb.WriteString("Configuration:\n")
	sb.WriteString("Telegram:\n")
	fmt.Fprintf(&sb, "  Token: %s\n", maskString(c.TgToken))

	sb.WriteString("Database:\n")
	fmt.Fprintf(&sb, "  Path: %s\n", c.DBPath)

	sb.WriteString("Models:\n")
	for i, model := range c.Models {
		fmt.Fprintf(&sb, "  [%d] Name: %s, Model: %s, MaxTokens: %d\n", i, model.Name, model.Model, model.MaxTokens)
		if model.HealthCheck != nil {
			fmt.Fprintf(&sb, "      HealthCheck: %s\n", formatHealthCheck(model.HealthCheck))
		}
	}

	sb.WriteString("OpenAI:\n")
	fmt.Fprintf(&sb, "  API Key: %s\n", maskString(c.OpenAIAPIKey))
	fmt.Fprintf(&sb, "  Main System Prompt File Path: %s\n", c.MainSystemPromptFilePath)
	fmt.Fprintf(&sb, "  Greet Prompt: %s\n", c.GreetPrompt)
	fmt.Fprintf(&sb, "  Cooldown Answer Prompt: %s\n", c.CooldownAnswerPrompt)
	fmt.Fprintf(&sb, "  Reply Answer Prompt: %s\n", c.ReplyAnswerPrompt)

	sb.WriteString("HealthCheck:\n")
	fmt.Fprintf(&sb, "  Enabled: %v\n", c.HealthCheck.Enabled)
	fmt.Fprintf(&sb, "  Interval: %s\n", c.HealthCheck.Interval)
	fmt.Fprintf(&sb, "  Timeout: %s\n", c.HealthCheck.Timeout)
	fmt.Fprintf(&sb, "  MaxFailures: %d\n", c.HealthCheck.MaxFailures)
	if len(c.HealthCheck.Headers) > 0 {
		sb.WriteString("  Headers:\n")
		for key, value := range c.HealthCheck.Headers {
			fmt.Fprintf(&sb, "    %s: %s\n", key, maskString(value))
		}
	}

	sb.WriteString("MCP:\n")
	fmt.Fprintf(&sb, "  Enabled: %v\n", c.MCP.Enabled)
	if c.MCP.Servers != nil {
		fmt.Fprintf(&sb, "  Servers: %d configured\n", len(c.MCP.Servers))
		for name, server := range c.MCP.Servers {
			fmt.Fprintf(&sb, "    [%s] Command: %s, Timeout: %v\n", name, server.Command, server.Timeout)
		}
	}

	sb.WriteString("Aletheia:\n")
	fmt.Fprintf(&sb, "  Enabled: %v\n", c.Aletheia.Enabled)
	fmt.Fprintf(&sb, "  MaxSteps: %d\n", c.Aletheia.MaxSteps)
	fmt.Fprintf(&sb, "  ValidationRetries: %s\n", formatAletheiaValidationRetries(c.Aletheia.ValidationRetries))
	fmt.Fprintf(&sb, "  Timeout: %s\n", c.Aletheia.Timeout)
	fmt.Fprintf(&sb, "  GeneratorBackend: %s\n", c.Aletheia.GeneratorBackend)
	fmt.Fprintf(&sb, "  VerifierBackend: %s\n", c.Aletheia.VerifierBackend)
	fmt.Fprintf(&sb, "  ReviserBackend: %s\n", c.Aletheia.ReviserBackend)
	fmt.Fprintf(&sb, "  InstructionsConfigured: %v\n", strings.TrimSpace(c.Aletheia.Instructions) != "")
	fmt.Fprintf(&sb, "  GeneratorPromptConfigured: %v\n", promptConfigured(c.Aletheia.GeneratorPrompt))
	fmt.Fprintf(&sb, "  VerifierPromptConfigured: %v\n", promptConfigured(c.Aletheia.VerifierPrompt))
	fmt.Fprintf(&sb, "  ReviserPromptConfigured: %v\n", promptConfigured(c.Aletheia.ReviserPrompt))

	sb.WriteString("AgentPool:\n")
	fmt.Fprintf(&sb, "  MaxWorkers: %d\n", c.AgentPool.MaxWorkers)
	fmt.Fprintf(&sb, "  QueueSize: %d\n", c.AgentPool.QueueSize)
	fmt.Fprintf(&sb, "  NonBlocking: %v\n", c.AgentPool.NonBlocking)
	fmt.Fprintf(&sb, "  TaskTimeout: %s\n", c.AgentPool.TaskTimeout)

	sb.WriteString("CronTasks:\n")
	fmt.Fprintf(&sb, "  Enabled: %v\n", c.CronTasks.Enabled)
	fmt.Fprintf(&sb, "  Timezone: %s\n", c.CronTasks.Timezone)
	fmt.Fprintf(&sb, "  ControllerInterval: %s\n", c.CronTasks.ControllerInterval)
	fmt.Fprintf(&sb, "  ArchiveInterval: %s\n", c.CronTasks.ArchiveInterval)
	fmt.Fprintf(&sb, "  ArchiveAfter: %s\n", c.CronTasks.ArchiveAfter)
	fmt.Fprintf(&sb, "  ArchiveDir: %s\n", c.CronTasks.ArchiveDir)
	fmt.Fprintf(&sb, "  Jobs: %d configured\n", len(c.CronTasks.Jobs))
	for _, job := range c.CronTasks.Jobs {
		fmt.Fprintf(&sb, "    [%s] Schedule: %s, ChatID: %d\n", job.Name, job.Schedule, job.ChatID)
	}

	sb.WriteString("ChatWiki:\n")
	fmt.Fprintf(&sb, "  WikiDir: %s\n", c.ChatWiki.WikiDir)
	fmt.Fprintf(&sb, "  IndexPrompt: %s\n", c.ChatWiki.IndexPrompt)
	fmt.Fprintf(&sb, "  SparseThreshold: %d\n", c.ChatWiki.SparseThreshold)
	fmt.Fprintf(&sb, "  Enabled: %v\n", c.ChatWiki.Enabled)
	fmt.Fprintf(&sb, "  AutoCompile: %v\n", c.ChatWiki.AutoCompile)
	fmt.Fprintf(&sb, "  AutoCompileInterval: %s\n", c.ChatWiki.AutoCompileInterval)
	fmt.Fprintf(&sb, "  Timeout: %s\n", c.ChatWiki.Timeout)
	fmt.Fprintf(&sb, "  MaxFilesPerRun: %d\n", c.ChatWiki.MaxFilesPerRun)
	fmt.Fprintf(&sb, "  ContextWindow: %d\n", c.ChatWiki.ContextWindow)

	sb.WriteString("Logging:\n")
	fmt.Fprintf(&sb, "  Level: %s\n", c.LogLevel)

	sb.WriteString("Example Dialog:\n")
	for i, dialog := range c.ExampleDialogue {
		fmt.Fprintf(&sb, "  [%d] Username: %s, Role: %s, Text: %s\n", i, dialog.Username, dialog.Role, dialog.Text)
	}

	sb.WriteString("Allowed users:\n")
	for _, user := range c.AllowUsers {
		fmt.Fprintf(&sb, "  %v\n", user)
	}

	sb.WriteString("Allowed groups:\n")
	for _, group := range c.AllowGroups {
		fmt.Fprintf(&sb, "  %v\n", group)
	}

	sb.WriteString("Admin users:\n")
	for _, admin := range c.AdminUsers {
		fmt.Fprintf(&sb, "  %v\n", admin)
	}

	return sb.String()
}

// maskString returns a masked version of sensitive strings
func maskString(s string) string {
	if len(s) <= 8 {
		return "****"
	}
	return s[:4] + "****" + s[len(s)-4:]
}

// formatHealthCheck returns a formatted string representation of health check configuration
// with sensitive header values masked
func formatHealthCheck(hc *HealthCheckConfig) string {
	if hc == nil {
		return ""
	}

	var sb strings.Builder
	fmt.Fprintf(&sb, "Enabled:%v", hc.Enabled)
	fmt.Fprintf(&sb, " Interval:%s", hc.Interval)
	fmt.Fprintf(&sb, " Timeout:%s", hc.Timeout)
	fmt.Fprintf(&sb, " MaxFailures:%d", hc.MaxFailures)

	if len(hc.Headers) > 0 {
		sb.WriteString(" Headers:{")
		first := true
		for _, k := range slices.Sorted(maps.Keys(hc.Headers)) {
			if !first {
				sb.WriteString(", ")
			}
			fmt.Fprintf(&sb, "%s:%s", k, maskString(hc.Headers[k]))
			first = false
		}
		sb.WriteString("}")
	}

	return sb.String()
}
