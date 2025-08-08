package config

import (
	"fmt"
	"log"
)

// ExampleUsage demonstrates how to use the centralized configuration
// from anywhere in the program
func ExampleUsage() {
	// Check if config is initialized
	if !IsInitialized() {
		log.Println("Configuration not yet initialized")
		return
	}

	// Get the configuration (thread-safe)
	cfg := GetConfig()

	// Use configuration values
	fmt.Printf("Log Level: %s\n", cfg.LogLevel)
	fmt.Printf("Database Path: %s\n", cfg.DbPath)
	fmt.Printf("Telegram Token: %s\n", maskString(cfg.TgToken))
	fmt.Printf("OpenAI API Key: %s\n", maskString(cfg.OpenAIApiKey))

	// Access nested configuration
	for i, model := range cfg.Models {
		fmt.Printf("Model %d: %s (%s)\n", i, model.Name, model.Model)
	}

	// Example dialogue
	for i, dialogue := range cfg.ExampleDialogue {
		fmt.Printf("Dialogue %d: %s (%s): %s\n",
			i, dialogue.Username, dialogue.Role, dialogue.Text)
	}
}

// ExampleFunctionInAnotherPackage shows how to use config from any package
func ExampleFunctionInAnotherPackage() {
	// This function could be in any package that imports the config package

	// Safe way to get config
	if cfg := GetConfig(); cfg != nil {
		// Use the configuration
		log.Printf("Using log level: %s", cfg.LogLevel)
	} else {
		log.Println("Configuration not available")
	}

	// Alternative: use MustGetConfig if you're certain config is initialized
	// This will panic if config is not initialized
	// cfg := MustGetConfig()
	// log.Printf("Database path: %s", cfg.DbPath)
}

// ExampleWithValidation shows how to use config with validation
func ExampleWithValidation() {
	cfg := GetConfig()
	if cfg == nil {
		log.Println("Configuration not available")
		return
	}

	// Validate required fields
	if cfg.TgToken == "" {
		log.Println("Warning: Telegram token not set")
	}

	if cfg.OpenAIApiKey == "" {
		log.Println("Warning: OpenAI API key not set")
	}

	if cfg.DbPath == "" {
		log.Println("Warning: Database path not set")
	}
}
