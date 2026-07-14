package ctxbuild

import (
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Options holds all configuration for the Manager. Zero value is not usable;
// construct via New, which calls defaultOptions and applies setters.
type Options struct {
	AutoCompactionPercentage   int
	PinnedCompactionPercentage int
	Logger                     *logging.Logger
	SkillsContent              map[string]string
	SystemPromptPath           string
	SystemPrompt               string
	CharacterName              string
	ArchiveDir                 string
	RulesDir                   string
	WikiDir                    string
	SkillsReminder             string
	SkillsDirPath              string
	AvailableAgents            string
	WikiIndexPrompt            string
	PersistedSkills            []string
	ExampleDialogue            []models.Message
}

// Option is a functional setter that mutates Options in place.
type Option func(*Options)

// defaultOptions returns the baseline Options with the module defaults applied.
// PersistedSkills is intentionally nil: callers that need the old
// []string{"improved-thinking"} default must set it explicitly via
// WithPersistedSkills (spec decision note, line 411 / edge case line 647).
func defaultOptions() Options {
	return Options{
		AutoCompactionPercentage:   75,
		PinnedCompactionPercentage: 82,
		ArchiveDir:                 "./archive",
		PersistedSkills:            nil,
	}
}

// apply runs each option closure against the receiver, in order.
func (o *Options) apply(opts ...Option) {
	for _, opt := range opts {
		opt(o)
	}
}

// WithSystemPromptPath sets the path to the system prompt template file.
func WithSystemPromptPath(path string) Option {
	return func(o *Options) {
		if path != "" {
			o.SystemPromptPath = path
		}
	}
}

// WithSystemPrompt sets the system prompt text directly (takes precedence over path).
func WithSystemPrompt(prompt string) Option {
	return func(o *Options) {
		if prompt != "" {
			o.SystemPrompt = prompt
		}
	}
}

// WithCharacterName sets the character name for username suppression (D8).
func WithCharacterName(name string) Option {
	return func(o *Options) {
		if name != "" {
			o.CharacterName = name
		}
	}
}

// WithExampleDialogue sets the example dialogue messages prepended after rules.
func WithExampleDialogue(dialogue []models.Message) Option {
	return func(o *Options) {
		if dialogue != nil {
			o.ExampleDialogue = dialogue
		}
	}
}

// WithRulesDir sets the directory for rule files (top-level *.md only).
func WithRulesDir(dir string) Option {
	return func(o *Options) {
		if dir != "" {
			o.RulesDir = dir
		}
	}
}

// WithAutoCompactionPercentage sets the percentage for automatic compaction (default 75).
func WithAutoCompactionPercentage(pct int) Option {
	return func(o *Options) {
		if pct > 0 && pct <= 100 {
			o.AutoCompactionPercentage = pct
		}
	}
}

// WithPinnedCompactionPercentage sets the percentage for pinned-memory compaction (default 82).
func WithPinnedCompactionPercentage(pct int) Option {
	return func(o *Options) {
		if pct > 0 && pct <= 100 {
			o.PinnedCompactionPercentage = pct
		}
	}
}

// WithArchiveDir sets the directory for archived context messages (default "./archive").
func WithArchiveDir(dir string) Option {
	return func(o *Options) {
		if dir != "" {
			o.ArchiveDir = dir
		}
	}
}

// WithPersistedSkills sets the list of skills to inject on fresh context after compaction.
func WithPersistedSkills(skills []string) Option {
	return func(o *Options) {
		if skills != nil {
			o.PersistedSkills = skills
		}
	}
}

// WithSkillsContent sets the map of skill name to content for injection.
func WithSkillsContent(content map[string]string) Option {
	return func(o *Options) {
		if content != nil {
			o.SkillsContent = content
		}
	}
}

// WithSkillsReminder sets the rendered skills system_reminder text.
func WithSkillsReminder(reminder string) Option {
	return func(o *Options) {
		if reminder != "" {
			o.SkillsReminder = reminder
		}
	}
}

// WithSkillsDirPath sets the skills directory path.
func WithSkillsDirPath(path string) Option {
	return func(o *Options) {
		if path != "" {
			o.SkillsDirPath = path
		}
	}
}

// WithAvailableAgents sets the formatted agents metadata string.
func WithAvailableAgents(agents string) Option {
	return func(o *Options) {
		if agents != "" {
			o.AvailableAgents = agents
		}
	}
}

// WithWikiDir sets the wiki directory for index loading.
func WithWikiDir(dir string) Option {
	return func(o *Options) {
		if dir != "" {
			o.WikiDir = dir
		}
	}
}

// WithWikiIndexPrompt sets the prompt prepended to the wiki index body.
func WithWikiIndexPrompt(prompt string) Option {
	return func(o *Options) {
		if prompt != "" {
			o.WikiIndexPrompt = prompt
		}
	}
}

// WithLogger sets a custom logger. If not set, pkg/logging.GetLogger() is used.
func WithLogger(l *logging.Logger) Option {
	return func(o *Options) {
		if l != nil {
			o.Logger = l
		}
	}
}
