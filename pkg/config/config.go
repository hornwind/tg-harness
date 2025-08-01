package config

import (
	"fmt"
	"strings"

	"github.com/spf13/cobra"
	"github.com/spf13/viper"
)

// Config holds all configuration for the application
type Config struct {
	// Logging configuration
	Logging struct {
		Level string
	}

	// Telegram configuration
	Telegram struct {
		Token string
	}

	// Database configuration
	Database struct {
		Path string
	}

	// OpenAI configuration
	OpenAI struct {
		APIKey                   string
		MainSystemPromptFilePath string
		GreetPrompt              string
		CooldownAnswerPrompt     string
		ReplyAnswerPrompt        string
	}

	// Example dialogue configuration
	ExampleDialogue []struct {
		Username     string
		Role         string
		Text         string
		Instructions string
		RelatedMsg   string
	}
}

var (
	// Default configuration values
	defaultConfig = Config{
		Telegram: struct {
			Token string
		}{
			Token: "",
		},
		Database: struct {
			Path string
		}{
			Path: "",
		},
		OpenAI: struct {
			APIKey                   string
			MainSystemPromptFilePath string
			GreetPrompt              string
			CooldownAnswerPrompt     string
			ReplyAnswerPrompt        string
		}{
			APIKey:                   "",
			MainSystemPromptFilePath: "",
			GreetPrompt:              "",
			CooldownAnswerPrompt:     "",
			ReplyAnswerPrompt:        "",
		},
		Logging: struct {
			Level string
		}{
			Level: "debug",
		},
	}
)

// InitConfig initializes the configuration using Viper
func InitConfig(cmd *cobra.Command) (*Config, error) {
	v := viper.New()

	// Set default values
	setDefaults(v)

	// Bind flags
	bindFlags(cmd, v)

	// Read config file if specified
	if err := readConfigFile(v); err != nil {
		return nil, fmt.Errorf("failed to read config file: %w", err)
	}

	// Create config instance
	cfg := &Config{}

	// Load values from Viper
	if err := loadFromViper(v, cfg); err != nil {
		return nil, fmt.Errorf("failed to load config from viper: %w", err)
	}

	// Validate configuration
	if err := cfg.validate(); err != nil {
		return nil, fmt.Errorf("invalid configuration: %w", err)
	}

	return cfg, nil
}

// setDefaults sets default values in Viper
func setDefaults(v *viper.Viper) {
	// Telegram defaults
	v.SetDefault("tgToken", defaultConfig.Telegram.Token)

	// Database defaults
	v.SetDefault("dbPath", defaultConfig.Database.Path)

	// OpenAI defaults
	v.SetDefault("openaiApiKey", defaultConfig.OpenAI.APIKey)
	v.SetDefault("mainSystemPromptFilePath", defaultConfig.OpenAI.MainSystemPromptFilePath)
	v.SetDefault("greetPrompt", defaultConfig.OpenAI.GreetPrompt)
	v.SetDefault("cooldownAnswerPrompt", defaultConfig.OpenAI.CooldownAnswerPrompt)
	v.SetDefault("replyAnswerPrompt", defaultConfig.OpenAI.ReplyAnswerPrompt)

	// Logging defaults
	v.SetDefault("logLEvel", defaultConfig.Logging.Level)
}

// bindFlags binds command line flags to Viper
func bindFlags(cmd *cobra.Command, v *viper.Viper) {
	// Telegram flags
	cmd.Flags().String("tgToken", "", "Telegram bot token")

	// Database flags
	cmd.Flags().String("dbPath", "", "Database path")

	// OpenAI flags
	cmd.Flags().String("openaiApiKey", "", "OpenAI API key")
	cmd.Flags().String("mainSystemPromptFilePath", "", "Main system prompt file path")
	cmd.Flags().String("greetPrompt", "", "Greeting prompt")
	cmd.Flags().String("cooldownAnswerPrompt", "", "Cooldown answer prompt")
	cmd.Flags().String("replyAnswerPrompt", "", "Reply answer prompt")

	// Logging flags
	cmd.Flags().String("logLEvel", defaultConfig.Logging.Level, "Logging level")

	// Bind flags to Viper
	v.BindPFlags(cmd.Flags())
}

// readConfigFile reads configuration from file if specified
func readConfigFile(v *viper.Viper) error {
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
	}

	return nil
}

// loadFromViper loads configuration values from Viper
func loadFromViper(v *viper.Viper, cfg *Config) error {
	// Telegram configuration
	cfg.Telegram.Token = v.GetString("tgToken")

	// Database configuration
	cfg.Database.Path = v.GetString("dbPath")

	// OpenAI configuration
	cfg.OpenAI.APIKey = v.GetString("openaiApiKey")
	cfg.OpenAI.MainSystemPromptFilePath = v.GetString("mainSystemPromptFilePath")
	cfg.OpenAI.GreetPrompt = v.GetString("greetPrompt")
	cfg.OpenAI.CooldownAnswerPrompt = v.GetString("cooldownAnswerPrompt")
	cfg.OpenAI.ReplyAnswerPrompt = v.GetString("replyAnswerPrompt")

	// Logging configuration
	cfg.Logging.Level = v.GetString("logLEvel")

	return nil
}

// validate checks if the configuration is valid
func (c *Config) validate() error {
	if c.Telegram.Token == "" {
		return fmt.Errorf("telegram bot token is required")
	}

	return nil
}

// String returns a string representation of the configuration
func (c *Config) String() string {
	var sb strings.Builder

	sb.WriteString("Configuration:\n")
	sb.WriteString("Telegram:\n")
	sb.WriteString(fmt.Sprintf("  Token: %s\n", maskString(c.Telegram.Token)))

	sb.WriteString("Database:\n")
	sb.WriteString(fmt.Sprintf("  Path: %s\n", c.Database.Path))

	sb.WriteString("OpenAI:\n")
	sb.WriteString(fmt.Sprintf("  API Key: %s\n", maskString(c.OpenAI.APIKey)))
	sb.WriteString(fmt.Sprintf("  Main System Prompt File Path: %s\n", c.OpenAI.MainSystemPromptFilePath))
	sb.WriteString(fmt.Sprintf("  Greet Prompt: %s\n", c.OpenAI.GreetPrompt))
	sb.WriteString(fmt.Sprintf("  Cooldown Answer Prompt: %s\n", c.OpenAI.CooldownAnswerPrompt))
	sb.WriteString(fmt.Sprintf("  Reply Answer Prompt: %s\n", c.OpenAI.ReplyAnswerPrompt))

	sb.WriteString("Logging:\n")
	sb.WriteString(fmt.Sprintf("  Level: %s\n", c.Logging.Level))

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
