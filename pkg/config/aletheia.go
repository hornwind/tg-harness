// Package config provides configuration management using Viper.
package config

import "time"

// AletheiaConfig holds configuration for the Aletheia verification system.
// Aletheia provides multi-pass answer verification with generator, verifier,
// and reviser backends for improved response quality.
type AletheiaConfig struct {
	// MaxAttempts is the maximum number of revision attempts before returning
	// the best available answer. Each attempt involves generation, verification,
	// and potential revision.
	MaxAttempts int `yaml:"max_attempts" mapstructure:"max_attempts"`

	// VerifierThreshold is the confidence threshold (0.0-1.0) that determines
	// when an answer is considered acceptable. Answers below this threshold
	// trigger revision attempts.
	VerifierThreshold float64 `yaml:"verifier_threshold" mapstructure:"verifier_threshold"`

	// Timeout is the maximum duration for the complete Aletheia workflow
	// including all attempts. Format: "600s", "10m", etc.
	Timeout string `yaml:"timeout" mapstructure:"timeout"`

	// GeneratorBackend is the name of the AI backend used for initial
	// answer generation. Must match a registered backend name.
	GeneratorBackend string `yaml:"generator_backend" mapstructure:"generator_backend"`

	// VerifierBackend is the name of the AI backend used for answer
	// verification and quality assessment. Must match a registered backend name.
	VerifierBackend string `yaml:"verifier_backend" mapstructure:"verifier_backend"`

	// ReviserBackend is the name of the AI backend used for improving
	// answers that failed verification. Must match a registered backend name.
	ReviserBackend string `yaml:"reviser_backend" mapstructure:"reviser_backend"`

	// Enabled determines whether Aletheia verification is active.
	// When false, responses are generated without verification passes.
	Enabled bool `yaml:"enabled" mapstructure:"enabled"`
}

// GetTimeout returns the parsed timeout duration.
// Returns the default of 600 seconds (10 minutes) if not set or invalid.
func (a *AletheiaConfig) GetTimeout() (time.Duration, error) {
	if a.Timeout == "" {
		return 600 * time.Second, nil
	}
	return time.ParseDuration(a.Timeout)
}

// DefaultAletheiaConfig returns the default Aletheia configuration.
// Defaults provide reasonable values for production use:
//   - 5 max attempts for thorough verification
//   - 0.8 threshold for high-quality responses
//   - 10 minute timeout for complex queries
//   - All backends default to "default" (main configured backend)
func DefaultAletheiaConfig() AletheiaConfig {
	return AletheiaConfig{
		MaxAttempts:       5,
		VerifierThreshold: 0.8,
		Timeout:           "600s",
		GeneratorBackend:  "default",
		VerifierBackend:   "default",
		ReviserBackend:    "default",
		Enabled:           true,
	}
}

// GetAletheiaConfig returns the Aletheia configuration from the main config.
// This provides access to Aletheia settings for the verification system.
func (c *Config) GetAletheiaConfig() *AletheiaConfig {
	return &c.Aletheia
}
