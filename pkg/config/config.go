package config

import (
	"fmt"
	"strings"
	"sync"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/spf13/cobra"
	"github.com/spf13/viper"
)

// ModelConfig holds configuration for an AI model
type ModelConfig struct {
	Name             string  `yaml:"name"`
	Url              string  `yaml:"url"`
	ApiKey           string  `yaml:"apiKey"`
	Model            string  `yaml:"model"`
	MaxTokens        int     `yaml:"maxTokens"`
	Temperature      float32 `yaml:"temperature"`
	TopP             float32 `yaml:"topP"`
	FrequencyPenalty float32 `yaml:"frequencyPenalty"`
	PresencePenalty  float32 `yaml:"presencePenalty"`
}

// Message represents a message in the example dialogue
// type Message struct {
// 	Username string `yaml:"username"`
// 	Role     string `yaml:"role"`
// 	Text     string `yaml:"text"`
// }

// Config holds all configuration for the application
type Config struct {
	// Logging configuration
	LogLevel string `yaml:"logLevel"`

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
	ExampleDialogue []models.Message `yaml:"exampleDialogue"`

	// Allowed users configuration
	AllowUsers []int64 `yaml:"allowUsers"`
	// Allowed groups configuration
	AllowGroups []int64 `yaml:"allowGroups"`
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
		ExampleDialogue:          []models.Message{},
		AllowUsers:               []int64{},
		AllowGroups:              []int64{},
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

	if err := readConfigFile(v); err != nil {
		return nil, fmt.Errorf("failed to read config file: %w", err)
	}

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
	err := v.Unmarshal(&cfg)
	if err != nil {
		return nil, fmt.Errorf("unable to decode into struct, %v", err)
	}

	// Set as global config (even if validation fails)
	SetConfig(cfg)

	// Validate configuration
	// if err := cfg.validate(); err != nil {
	// 	return cfg, fmt.Errorf("invalid configuration: %w", err)
	// }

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
	v.SetDefault("logLevel", defaultConfig.LogLevel)

	// Example dialogue defaults
	v.SetDefault("exampleDialogue", defaultConfig.ExampleDialogue)
}

func SetFlags(cmd *cobra.Command) {
	cmd.PersistentFlags().String("config", "", "config file (default is ./config.yaml)")

	cmd.Flags().String("openai-api-key", "", "OpenAI API key")
	cmd.Flags().String("main-system-prompt-file-path", "", "Main system prompt file path")
	cmd.Flags().String("token", "", "Telegram bot token")
	cmd.Flags().String("greet-prompt", "", "Greeting prompt")
	cmd.Flags().String("db-path", "", "Database path")
	cmd.Flags().String("cooldown-answer-prompt", "", "Cooldown answer prompt")
	cmd.Flags().String("reply-answer-prompt", "", "Reply answer prompt")
	cmd.Flags().String("log-level", defaultConfig.LogLevel, "Logging level")
}

// bindFlags binds command line flags to Viper
func bindFlags(cmd *cobra.Command, v *viper.Viper) {
	// Set environment variable prefix
	v.SetEnvPrefix("TG_BOT")

	v.BindPFlag("config", cmd.PersistentFlags().Lookup("config"))
	// v.AddConfigPath(v.GetString("config"))

	// Telegram flags
	v.BindPFlag("tgToken", cmd.PersistentFlags().Lookup("token"))

	// Database flags
	v.BindPFlag("dbPath", cmd.PersistentFlags().Lookup("db-path"))

	// OpenAI flags
	v.BindPFlag("openAIApiKey", cmd.PersistentFlags().Lookup("openai-api-key"))
	v.BindPFlag("mainSystemPromptFilePath", cmd.PersistentFlags().Lookup("main-system-prompt-file-path"))
	v.BindPFlag("greetPrompt", cmd.PersistentFlags().Lookup("greet-prompt"))
	v.BindPFlag("cooldownAnswerPrompt", cmd.PersistentFlags().Lookup("cooldown-answer-prompt"))
	v.BindPFlag("replyAnswerPrompt", cmd.PersistentFlags().Lookup("reply-answer-prompt"))

	// Logging flags
	v.BindPFlag("logLevel", cmd.PersistentFlags().Lookup("log-level"))

	// Environment variables can't have dashes in them, so bind them to their equivalent
	// keys with underscores, e.g. --favorite-color to TG_BOT_FAVORITE_COLOR
	v.SetEnvKeyReplacer(strings.NewReplacer("-", "_"))

	// Enable automatic environment variable binding
	v.AutomaticEnv()

	// cmd.Flags().VisitAll(func(f *pflag.Flag) {
	// 	// Determine the naming convention of the flags when represented in the config file
	// 	configName := f.Name

	// 	// Apply the viper config value to the flag when the flag is not set and viper has a value
	// 	if !f.Changed && v.IsSet(configName) {
	// 		val := v.Get(configName)
	// 		cmd.Flags().Set(f.Name, fmt.Sprintf("%v", val))
	// 	}
	// })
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
	cfg.LogLevel = v.GetString("logLevel")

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

	sb.WriteString("Allowed users:\n")
	for _, user := range c.AllowUsers {
		sb.WriteString(fmt.Sprintf("  %v\n", user))
	}

	sb.WriteString("Allowed groups:\n")
	for _, group := range c.AllowGroups {
		sb.WriteString(fmt.Sprintf("  %v\n", group))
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
