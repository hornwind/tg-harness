package aletheia

import (
	"slices"

	"github.com/hornwind/tg-harness/internal/ai/core"
	"github.com/hornwind/tg-harness/pkg/graph"
)

// settings collects option values before New resolves and freezes them. It is
// never stored on a Solver or shared with a run.
type settings struct {
	graphOptions         []graph.CompileOption
	maxValidationRetries int
	instructions         string
	generator            roleSettings
	verifier             roleSettings
	reviser              roleSettings
}

// roleSettings records one role's option values. backendSet distinguishes an
// omitted override from an explicitly supplied nil override.
type roleSettings struct {
	backend    *core.Backend
	backendSet bool
	tools      Toolset
	prompt     RolePrompt
}

// Option configures a Solver during New. Options are applied in call order;
// the last supplied scalar or role value wins, while graph compile options
// accumulate.
type Option func(*settings) error

func defaultSettings() settings {
	return settings{maxValidationRetries: 2}
}

// WithGraphOptions appends graph compile options in call order. The supplied
// slice is copied when the option is created.
func WithGraphOptions(opts ...graph.CompileOption) Option {
	frozen := slices.Clone(opts)
	return func(s *settings) error {
		s.graphOptions = append(s.graphOptions, frozen...)
		return nil
	}
}

// WithMaxValidationRetries sets how many additional validation attempts each
// role may make after a correctable response error. It defaults to two; zero
// disables retries and negative values are rejected by New.
func WithMaxValidationRetries(n int) Option {
	return func(s *settings) error {
		s.maxValidationRetries = n
		return nil
	}
}

// WithGeneratorBackend overrides the base backend for the generator role. A
// nil override is rejected by New.
func WithGeneratorBackend(b *core.Backend) Option {
	return func(s *settings) error {
		s.generator.backend = b
		s.generator.backendSet = true
		return nil
	}
}

// WithVerifierBackend overrides the base backend for the verifier role. A nil
// override is rejected by New.
func WithVerifierBackend(b *core.Backend) Option {
	return func(s *settings) error {
		s.verifier.backend = b
		s.verifier.backendSet = true
		return nil
	}
}

// WithReviserBackend overrides the base backend for the reviser role. A nil
// override is rejected by New.
func WithReviserBackend(b *core.Backend) Option {
	return func(s *settings) error {
		s.reviser.backend = b
		s.reviser.backendSet = true
		return nil
	}
}

// WithGeneratorTools sets the generator role's tool declarations and executor.
func WithGeneratorTools(t Toolset) Option {
	return func(s *settings) error {
		s.generator.tools = t
		return nil
	}
}

// WithVerifierTools sets the verifier role's tool declarations and executor.
func WithVerifierTools(t Toolset) Option {
	return func(s *settings) error {
		s.verifier.tools = t
		return nil
	}
}

// WithReviserTools sets the reviser role's tool declarations and executor.
func WithReviserTools(t Toolset) Option {
	return func(s *settings) error {
		s.reviser.tools = t
		return nil
	}
}

// WithInstructions sets the instructions shared by every role.
func WithInstructions(text string) Option {
	return func(s *settings) error {
		s.instructions = text
		return nil
	}
}

// WithGeneratorPrompt sets the generator role's prompt customization.
func WithGeneratorPrompt(p RolePrompt) Option {
	return func(s *settings) error {
		s.generator.prompt = p
		return nil
	}
}

// WithVerifierPrompt sets the verifier role's prompt customization.
func WithVerifierPrompt(p RolePrompt) Option {
	return func(s *settings) error {
		s.verifier.prompt = p
		return nil
	}
}

// WithReviserPrompt sets the reviser role's prompt customization.
func WithReviserPrompt(p RolePrompt) Option {
	return func(s *settings) error {
		s.reviser.prompt = p
		return nil
	}
}
