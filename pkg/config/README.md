# Configuration Management

This package provides a centralized configuration management system for the Telegram bot application. It uses Viper for configuration loading and provides thread-safe access to configuration values from anywhere in the program.

## Features

- **Centralized Configuration**: Single source of truth for all application settings
- **Thread-Safe Access**: Safe concurrent access to configuration values
- **Multiple Sources**: Support for config files, environment variables, and command-line flags
- **Type Safety**: Strongly typed configuration structure
- **Validation**: Built-in configuration validation
- **Global Access**: Access configuration from anywhere in the program

## Usage

### Basic Usage

```go
import "github.com/hornwind/tg-harness/pkg/config"

// Get configuration (thread-safe)
cfg := config.GetConfig()
if cfg != nil {
    log.Printf("Log level: %s", cfg.LogLevel)
    log.Printf("Database path: %s", cfg.DbPath)
}
```

### Safe Configuration Access

```go
// Check if config is initialized
if config.IsInitialized() {
    cfg := config.GetConfig()
    // Use configuration
}

// Or use MustGetConfig if you're certain config is initialized
// This will panic if config is not initialized
cfg := config.MustGetConfig()
```

### Configuration Sources

The configuration can be loaded from multiple sources in order of precedence:

1. **Command-line flags** (highest priority)
2. **Environment variables** (prefixed with `TG_BOT_`)
3. **Configuration file** (YAML format)
4. **Default values** (lowest priority)

### Configuration File

Create a `config.yaml` file in your project root:

```yaml
logLEvel: "info"
tgToken: "your-telegram-token"
dbPath: "./data"
openAIApiKey: "your-openai-api-key"
mainSystemPromptFilePath: "./prompts/system.txt"
greetPrompt: "Hello! I'm your AI assistant."
cooldownAnswerPrompt: "Please wait before asking another question."
replyAnswerPrompt: "Here's my response:"

models:
  - name: "gpt-4"
    key: "gpt-4-key"
    model: "gpt-4"
    maxTokens: 4096
    temperature: 0.7
    topP: 0.9
    frequencyPenalty: 0.0
    presencePenalty: 0.0

exampleDialogue:
  - username: "user1"
    role: "user"
    text: "Hello, how are you?"
  - username: "assistant"
    role: "assistant"
    text: "I'm doing well, thank you for asking!"
```

### Environment Variables

Set environment variables with the `TG_BOT_` prefix:

```bash
export TG_BOT_LOG_LEVEL="debug"
export TG_BOT_TG_TOKEN="your-telegram-token"
export TG_BOT_DB_PATH="./data"
export TG_BOT_OPENAI_API_KEY="your-openai-api-key"
```

The compact automatic spellings (e.g. `TG_BOT_LOGLEVEL`) also work; when both spellings are set, the compact form takes precedence.

### Command-Line Flags

```bash
./tg-bot --log-level=debug --token=your-token --db-path=./data --openai-api-key=your-key
```

## Configuration Structure

```go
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
```

## Best Practices

1. **Always check if config is initialized** before using it
2. **Use the safe access methods** (`GetConfig()`) in most cases
3. **Use `MustGetConfig()`** only when you're certain the config is initialized
4. **Validate configuration** before using it in critical operations
5. **Keep sensitive information** (tokens, keys) in environment variables
6. **Use configuration files** for non-sensitive, application-specific settings

## Thread Safety

The configuration system is designed to be thread-safe:

- `GetConfig()` uses read locks for safe concurrent access
- `SetConfig()` uses write locks for safe initialization
- Configuration values are immutable after initialization

## Error Handling

```go
// Initialize configuration
cfg, err := config.InitConfig(cmd)
if err != nil {
    log.Fatalf("Failed to initialize configuration: %v", err)
}

// Use configuration with validation
if cfg.TgToken == "" {
    log.Fatal("Telegram token is required")
}
```

## Examples

See `example_usage.go` for complete examples of how to use the configuration system in different scenarios.
