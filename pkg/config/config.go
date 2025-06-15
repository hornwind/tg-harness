package config

import (
	"fmt"
	"strings"
	"time"

	"github.com/spf13/cobra"
	"github.com/spf13/viper"
)

// Config holds all configuration for the application
type Config struct {
	// Telegram configuration
	Telegram struct {
		Token string
		Debug bool
	}

	// OpenAI configuration
	OpenAI struct {
		APIKey      string
		Model       string
		MaxTokens   int
		Temperature float64
		Timeout     time.Duration
	}

	// Logging configuration
	Logging struct {
		Level      string
		Format     string
		OutputPath string
	}
}

var (
	// Default configuration values
	defaultConfig = Config{
		Telegram: struct {
			Token string
			Debug bool
		}{
			Debug: false,
		},
		OpenAI: struct {
			APIKey      string
			Model       string
			MaxTokens   int
			Temperature float64
			Timeout     time.Duration
		}{
			Model:       "gpt-3.5-turbo",
			MaxTokens:   2000,
			Temperature: 0.7,
			Timeout:     30 * time.Second,
		},
		Logging: struct {
			Level      string
			Format     string
			OutputPath string
		}{
			Level:  "info",
			Format: "json",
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
	v.SetDefault("telegram.debug", defaultConfig.Telegram.Debug)

	// OpenAI defaults
	v.SetDefault("openai.model", defaultConfig.OpenAI.Model)
	v.SetDefault("openai.max_tokens", defaultConfig.OpenAI.MaxTokens)
	v.SetDefault("openai.temperature", defaultConfig.OpenAI.Temperature)
	v.SetDefault("openai.timeout", defaultConfig.OpenAI.Timeout)

	// Logging defaults
	v.SetDefault("logging.level", defaultConfig.Logging.Level)
	v.SetDefault("logging.format", defaultConfig.Logging.Format)
}

// bindFlags binds command line flags to Viper
func bindFlags(cmd *cobra.Command, v *viper.Viper) {
	// Telegram flags
	cmd.Flags().String("telegram-token", "", "Telegram bot token")
	cmd.Flags().Bool("telegram-debug", false, "Enable Telegram debug mode")

	// OpenAI flags
	cmd.Flags().String("openai-api-key", "", "OpenAI API key")
	cmd.Flags().String("openai-model", defaultConfig.OpenAI.Model, "OpenAI model to use")
	cmd.Flags().Int("openai-max-tokens", defaultConfig.OpenAI.MaxTokens, "Maximum tokens per request")
	cmd.Flags().Float64("openai-temperature", defaultConfig.OpenAI.Temperature, "Temperature setting (0-2)")
	cmd.Flags().Duration("openai-timeout", defaultConfig.OpenAI.Timeout, "Request timeout")

	// Logging flags
	cmd.Flags().String("log-level", defaultConfig.Logging.Level, "Logging level")
	cmd.Flags().String("log-format", defaultConfig.Logging.Format, "Log format")
	cmd.Flags().String("log-output", "", "Log output path")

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
	cfg.Telegram.Token = v.GetString("telegram-token")
	cfg.Telegram.Debug = v.GetBool("telegram-debug")

	// OpenAI configuration
	cfg.OpenAI.APIKey = v.GetString("openai-api-key")
	cfg.OpenAI.Model = v.GetString("openai-model")
	cfg.OpenAI.MaxTokens = v.GetInt("openai-max-tokens")
	cfg.OpenAI.Temperature = v.GetFloat64("openai-temperature")
	cfg.OpenAI.Timeout = v.GetDuration("openai-timeout")

	// Logging configuration
	cfg.Logging.Level = v.GetString("log-level")
	cfg.Logging.Format = v.GetString("log-format")
	cfg.Logging.OutputPath = v.GetString("log-output")

	return nil
}

// validate checks if the configuration is valid
func (c *Config) validate() error {
	if c.Telegram.Token == "" {
		return fmt.Errorf("telegram bot token is required")
	}

	if c.OpenAI.MaxTokens <= 0 {
		return fmt.Errorf("openai max tokens must be greater than 0")
	}

	if c.OpenAI.Temperature < 0 || c.OpenAI.Temperature > 2 {
		return fmt.Errorf("openai temperature must be between 0 and 2")
	}

	return nil
}

// String returns a string representation of the configuration
func (c *Config) String() string {
	var sb strings.Builder

	sb.WriteString("Configuration:\n")
	sb.WriteString("Telegram:\n")
	sb.WriteString(fmt.Sprintf("  Token: %s\n", maskString(c.Telegram.Token)))
	sb.WriteString(fmt.Sprintf("  Debug: %v\n", c.Telegram.Debug))

	sb.WriteString("OpenAI:\n")
	sb.WriteString(fmt.Sprintf("  API Key: %s\n", maskString(c.OpenAI.APIKey)))
	sb.WriteString(fmt.Sprintf("  Model: %s\n", c.OpenAI.Model))
	sb.WriteString(fmt.Sprintf("  Max Tokens: %d\n", c.OpenAI.MaxTokens))
	sb.WriteString(fmt.Sprintf("  Temperature: %.2f\n", c.OpenAI.Temperature))
	sb.WriteString(fmt.Sprintf("  Timeout: %s\n", c.OpenAI.Timeout))

	sb.WriteString("Logging:\n")
	sb.WriteString(fmt.Sprintf("  Level: %s\n", c.Logging.Level))
	sb.WriteString(fmt.Sprintf("  Format: %s\n", c.Logging.Format))
	sb.WriteString(fmt.Sprintf("  Output Path: %s\n", c.Logging.OutputPath))

	return sb.String()
}

// maskString returns a masked version of sensitive strings
func maskString(s string) string {
	if len(s) <= 8 {
		return "****"
	}
	return s[:4] + "****" + s[len(s)-4:]
}
