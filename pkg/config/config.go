package config

import (
	"fmt"
	"strings"
	"sync"

	"github.com/spf13/cobra"
	"github.com/spf13/viper"
)

// ModelConfig holds configuration for an AI model
type ModelConfig struct {
	Name             string  `yaml:"name"`
	Key              string  `yaml:"key"`
	Model            string  `yaml:"model"`
	MaxTokens        int     `yaml:"maxTokens"`
	Temperature      float64 `yaml:"temperature"`
	TopP             float64 `yaml:"topP"`
	FrequencyPenalty float64 `yaml:"frequencyPenalty"`
	PresencePenalty  float64 `yaml:"presencePenalty"`
}

// Message represents a message in the example dialogue
type Message struct {
	Username string `yaml:"username"`
	Role     string `yaml:"role"`
	Text     string `yaml:"text"`
}

// Config holds all configuration for the application
type Config struct {
	// Logging configuration
	LogLevel string `yaml:"logLEvel"`

	// Telegram configuration
	TgToken string `yaml:"tgToken"`

	// Database configuration
	DbPath string `yaml:"dbPath"`

	// AI Models configuration
	Models []ModelConfig `yaml:"models"`

	// OpenAI configuration
	OpenAIApiKey             string `yaml:"openAIApiKey"`
	MainSystemPromptFilePath string `yaml:"mainSystemPromptFilePath"`
	GreetPrompt              string `yaml:"greetPrompt"`
	CooldownAnswerPrompt     string `yaml:"cooldownAnswerPrompt"`
	ReplyAnswerPrompt        string `yaml:"replyAnswerPrompt"`

	// Example dialogue configuration
	ExampleDialogue []Message `yaml:"exampleDialogue"`
}

var (
	// Default configuration values
	defaultConfig = Config{
		TgToken:                  "",
		DbPath:                   "",
		Models:                   []ModelConfig{},
		OpenAIApiKey:             "",
		MainSystemPromptFilePath: "",
		GreetPrompt:              "",
		CooldownAnswerPrompt:     "",
		ReplyAnswerPrompt:        "",
		LogLevel:                 "debug",
		ExampleDialogue:          []Message{},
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
	bindFlags(cmd, v)

	// Check if a specific config file was provided via flag
	if configFile := cmd.Flag("config"); configFile != nil && configFile.Value.String() != "" {
		v.SetConfigFile(configFile.Value.String())
	} else {
		// Read config file if specified
		if err := readConfigFile(v); err != nil {
			return nil, fmt.Errorf("failed to read config file: %w", err)
		}
	}

	// Read the config file
	if err := v.ReadInConfig(); err != nil {
		if _, ok := err.(viper.ConfigFileNotFoundError); !ok {
			return nil, fmt.Errorf("failed to read config file: %w", err)
		}
		// Config file not found is not an error, just log it
		// The application will use defaults and environment variables
	}

	// Create config instance
	cfg := &Config{}

	// Load values from Viper
	if err := loadFromViper(v, cfg); err != nil {
		return nil, fmt.Errorf("failed to load config from viper: %w", err)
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
	v.SetDefault("tgToken", defaultConfig.TgToken)

	// Database defaults
	v.SetDefault("dbPath", defaultConfig.DbPath)

	// Models defaults
	v.SetDefault("models", defaultConfig.Models)

	// OpenAI defaults
	v.SetDefault("openAIApiKey", defaultConfig.OpenAIApiKey)
	v.SetDefault("mainSystemPromptFilePath", defaultConfig.MainSystemPromptFilePath)
	v.SetDefault("greetPrompt", defaultConfig.GreetPrompt)
	v.SetDefault("cooldownAnswerPrompt", defaultConfig.CooldownAnswerPrompt)
	v.SetDefault("replyAnswerPrompt", defaultConfig.ReplyAnswerPrompt)

	// Logging defaults
	v.SetDefault("logLEvel", defaultConfig.LogLevel)

	// Example dialogue defaults
	v.SetDefault("exampleDialogue", defaultConfig.ExampleDialogue)
}

// bindFlags binds command line flags to Viper
func bindFlags(cmd *cobra.Command, v *viper.Viper) {
	// Set environment variable prefix
	v.SetEnvPrefix("TG_BOT")

	// Environment variables can't have dashes in them, so bind them to their equivalent
	// keys with underscores, e.g. --favorite-color to TG_BOT_FAVORITE_COLOR
	v.SetEnvKeyReplacer(strings.NewReplacer("-", "_"))

	// Enable automatic environment variable binding
	v.AutomaticEnv()

	// Telegram flags
	cmd.Flags().String("token", "", "Telegram bot token")
	v.BindPFlag("tgToken", cmd.Flags().Lookup("token"))

	// Database flags
	cmd.Flags().String("db-path", "", "Database path")
	v.BindPFlag("dbPath", cmd.Flags().Lookup("db-path"))

	// OpenAI flags
	cmd.Flags().String("openai-api-key", "", "OpenAI API key")
	v.BindPFlag("openAIApiKey", cmd.Flags().Lookup("openai-api-key"))
	cmd.Flags().String("main-system-prompt-file-path", "", "Main system prompt file path")
	v.BindPFlag("mainSystemPromptFilePath", cmd.Flags().Lookup("main-system-prompt-file-path"))
	cmd.Flags().String("greet-prompt", "", "Greeting prompt")
	v.BindPFlag("greetPrompt", cmd.Flags().Lookup("greet-prompt"))
	cmd.Flags().String("cooldown-answer-prompt", "", "Cooldown answer prompt")
	v.BindPFlag("cooldownAnswerPrompt", cmd.Flags().Lookup("cooldown-answer-prompt"))
	cmd.Flags().String("reply-answer-prompt", "", "Reply answer prompt")
	v.BindPFlag("replyAnswerPrompt", cmd.Flags().Lookup("reply-answer-prompt"))

	// Logging flags
	cmd.Flags().String("log-level", defaultConfig.LogLevel, "Logging level")
	v.BindPFlag("logLEvel", cmd.Flags().Lookup("log-level"))
}

// readConfigFile reads configuration from file if specified
func readConfigFile(v *viper.Viper) error {
	// Set default config file name and type
	v.SetConfigName("config")
	v.SetConfigType("yaml")
	v.AddConfigPath(".")
	v.AddConfigPath("./config")
	v.AddConfigPath("$HOME/.openai-tgbot")

	// Read config file if it exists
	if err := v.ReadInConfig(); err != nil {
		if _, ok := err.(viper.ConfigFileNotFoundError); !ok {
			return err
		}
		// Config file not found is not an error, just log it
		// The application will use defaults and environment variables
	}

	return nil
}

// loadFromViper loads configuration values from Viper
func loadFromViper(v *viper.Viper, cfg *Config) error {
	// Telegram configuration
	cfg.TgToken = v.GetString("tgToken")

	// Database configuration
	cfg.DbPath = v.GetString("dbPath")

	// Models configuration
	if err := v.UnmarshalKey("models", &cfg.Models); err != nil {
		return fmt.Errorf("failed to unmarshal models: %w", err)
	}

	// OpenAI configuration
	cfg.OpenAIApiKey = v.GetString("openAIApiKey")
	cfg.MainSystemPromptFilePath = v.GetString("mainSystemPromptFilePath")
	cfg.GreetPrompt = v.GetString("greetPrompt")
	cfg.CooldownAnswerPrompt = v.GetString("cooldownAnswerPrompt")
	cfg.ReplyAnswerPrompt = v.GetString("replyAnswerPrompt")

	// Logging configuration
	cfg.LogLevel = v.GetString("logLEvel")

	// Example dialogue configuration
	if err := v.UnmarshalKey("exampleDialogue", &cfg.ExampleDialogue); err != nil {
		return fmt.Errorf("failed to unmarshal exampleDialogue: %w", err)
	}

	return nil
}

// validate checks if the configuration is valid
func (c *Config) validate() error {
	if c.TgToken == "" {
		return fmt.Errorf("telegram bot token is required")
	}

	return nil
}

// String returns a string representation of the configuration
func (c *Config) String() string {
	var sb strings.Builder

	sb.WriteString("Configuration:\n")
	sb.WriteString("Telegram:\n")
	sb.WriteString(fmt.Sprintf("  Token: %s\n", maskString(c.TgToken)))

	sb.WriteString("Database:\n")
	sb.WriteString(fmt.Sprintf("  Path: %s\n", c.DbPath))

	sb.WriteString("Models:\n")
	for i, model := range c.Models {
		sb.WriteString(fmt.Sprintf("  [%d] Name: %s, Model: %s, MaxTokens: %d\n", i, model.Name, model.Model, model.MaxTokens))
	}

	sb.WriteString("OpenAI:\n")
	sb.WriteString(fmt.Sprintf("  API Key: %s\n", maskString(c.OpenAIApiKey)))
	sb.WriteString(fmt.Sprintf("  Main System Prompt File Path: %s\n", c.MainSystemPromptFilePath))
	sb.WriteString(fmt.Sprintf("  Greet Prompt: %s\n", c.GreetPrompt))
	sb.WriteString(fmt.Sprintf("  Cooldown Answer Prompt: %s\n", c.CooldownAnswerPrompt))
	sb.WriteString(fmt.Sprintf("  Reply Answer Prompt: %s\n", c.ReplyAnswerPrompt))

	sb.WriteString("Logging:\n")
	sb.WriteString(fmt.Sprintf("  Level: %s\n", c.LogLevel))

	sb.WriteString("Example Dialogue:\n")
	for i, dialogue := range c.ExampleDialogue {
		sb.WriteString(fmt.Sprintf("  [%d] Username: %s, Role: %s, Text: %s\n", i, dialogue.Username, dialogue.Role, dialogue.Text))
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
