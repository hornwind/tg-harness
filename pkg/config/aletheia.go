// Package config provides configuration management using Viper.
package config

import (
	"fmt"
	"slices"
	"strings"
	"time"
)

const (
	defaultAletheiaMaxSteps = 100
	defaultAletheiaTimeout  = "40m"
)

// AletheiaPromptConfig customizes one solver role's prompt.
// An empty Base selects the solver's built-in prompt for that role.
// Non-blank Instructions are appended to the role prompt.
type AletheiaPromptConfig struct {
	Base         string `yaml:"base" mapstructure:"base"`
	Instructions string `yaml:"instructions" mapstructure:"instructions"`
}

// AletheiaConfig configures the Aletheia solve/verify tool and its roles.
type AletheiaConfig struct {
	// Enabled registers the aletheia tool when true. When false, no tool,
	// job owner, or background lifecycle is created.
	Enabled bool `yaml:"enabled" mapstructure:"enabled"`

	// MaxSteps is the solver graph step budget and must be greater than 0.
	MaxSteps int `yaml:"max_steps" mapstructure:"max_steps"`

	// ValidationRetries is the optional per-role validation retry count.
	// Nil selects the solver default of two retries; an explicit zero
	// disables retries, so no default is registered for this key.
	ValidationRetries *int `yaml:"validation_retries" mapstructure:"validation_retries"`

	// Timeout is the job deadline as a positive Go duration string.
	Timeout string `yaml:"timeout" mapstructure:"timeout"`

	// GeneratorBackend is the base backend name for all roles.
	GeneratorBackend string `yaml:"generator_backend" mapstructure:"generator_backend"`

	// VerifierBackend names the verifier backend; empty inherits the generator base.
	VerifierBackend string `yaml:"verifier_backend" mapstructure:"verifier_backend"`

	// ReviserBackend names the reviser backend; empty inherits the generator base.
	ReviserBackend string `yaml:"reviser_backend" mapstructure:"reviser_backend"`

	// Instructions is shared by every role when non-blank.
	Instructions string `yaml:"instructions" mapstructure:"instructions"`

	GeneratorPrompt AletheiaPromptConfig `yaml:"generator_prompt" mapstructure:"generator_prompt"`
	VerifierPrompt  AletheiaPromptConfig `yaml:"verifier_prompt" mapstructure:"verifier_prompt"`
	ReviserPrompt   AletheiaPromptConfig `yaml:"reviser_prompt" mapstructure:"reviser_prompt"`
}

// GetTimeout returns the parsed job deadline.
func (a *AletheiaConfig) GetTimeout() (time.Duration, error) {
	if strings.TrimSpace(a.Timeout) == "" {
		return 0, fmt.Errorf("aletheia.timeout must be a positive duration such as \"40m\", got empty")
	}
	duration, err := time.ParseDuration(a.Timeout)
	if err != nil {
		return 0, fmt.Errorf("aletheia.timeout must be a valid positive duration such as \"40m\", got %q", a.Timeout)
	}
	if duration <= 0 {
		return 0, fmt.Errorf("aletheia.timeout must be greater than 0, got %q", a.Timeout)
	}
	return duration, nil
}

// validateAletheia checks Aletheia value ranges, prompt base syntax, and -
// when the tool is enabled - that role backend names resolve against
// configured models or the implicit "default" alias. Runtime backend
// registration is NOT proven here; tool construction rechecks the registry.
func (c *Config) validateAletheia() error {
	a := &c.Aletheia
	if a.MaxSteps <= 0 {
		return fmt.Errorf("aletheia.max_steps must be greater than 0, got %d", a.MaxSteps)
	}
	if a.ValidationRetries != nil && *a.ValidationRetries < 0 {
		return fmt.Errorf("aletheia.validation_retries must be 0 or greater, got %d", *a.ValidationRetries)
	}
	if _, err := a.GetTimeout(); err != nil {
		return err
	}
	for _, role := range []struct {
		key    string
		prompt AletheiaPromptConfig
	}{
		{key: "aletheia.generator_prompt", prompt: a.GeneratorPrompt},
		{key: "aletheia.verifier_prompt", prompt: a.VerifierPrompt},
		{key: "aletheia.reviser_prompt", prompt: a.ReviserPrompt},
	} {
		if role.prompt.Base != "" && strings.TrimSpace(role.prompt.Base) == "" {
			return fmt.Errorf(
				"%s.base must not be whitespace-only; leave it empty for the built-in prompt or provide prompt text",
				role.key,
			)
		}
	}
	if !a.Enabled {
		return nil
	}
	if strings.TrimSpace(a.GeneratorBackend) == "" {
		return fmt.Errorf(
			"aletheia.generator_backend must not be empty when aletheia is enabled, got %q; set it to a models[].name entry or the implicit \"default\" alias",
			a.GeneratorBackend,
		)
	}
	modelNames := make([]string, len(c.Models))
	for i := range c.Models {
		modelNames[i] = c.Models[i].Name
	}
	if err := validateAletheiaBackend("aletheia.generator_backend", a.GeneratorBackend, modelNames); err != nil {
		return err
	}
	for _, role := range []struct {
		key  string
		name string
	}{
		{key: "aletheia.verifier_backend", name: a.VerifierBackend},
		{key: "aletheia.reviser_backend", name: a.ReviserBackend},
	} {
		if strings.TrimSpace(role.name) == "" {
			continue
		}
		if err := validateAletheiaBackend(role.key, role.name, modelNames); err != nil {
			return err
		}
	}
	return nil
}

// validateAletheiaBackend checks one literal role backend name against the
// configured model names and the implicit "default" alias.
func validateAletheiaBackend(key, name string, modelNames []string) error {
	if name == "default" || slices.Contains(modelNames, name) {
		return nil
	}
	return fmt.Errorf(
		"%s %q does not name a configured model; set it to a models[].name entry or the implicit \"default\" alias",
		key, name,
	)
}

// DefaultAletheiaConfig returns the default Aletheia configuration.
// Validation retries stay unset so the solver default of two retries applies.
func DefaultAletheiaConfig() AletheiaConfig {
	return AletheiaConfig{
		Enabled:          true,
		MaxSteps:         defaultAletheiaMaxSteps,
		Timeout:          defaultAletheiaTimeout,
		GeneratorBackend: "default",
		VerifierBackend:  "default",
		ReviserBackend:   "default",
	}
}

// GetAletheiaConfig returns the Aletheia configuration from the main config.
func (c *Config) GetAletheiaConfig() *AletheiaConfig {
	return &c.Aletheia
}

// promptConfigured reports whether a role prompt has any non-whitespace text
// without exposing the text itself.
func promptConfigured(p AletheiaPromptConfig) bool {
	return strings.TrimSpace(p.Base) != "" || strings.TrimSpace(p.Instructions) != ""
}

// formatAletheiaValidationRetries renders unset retries distinctly from zero.
func formatAletheiaValidationRetries(retries *int) string {
	if retries == nil {
		return "default"
	}
	return fmt.Sprintf("%d", *retries)
}
