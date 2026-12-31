package ctxbuild

import (
	"github.com/hornwind/tg-harness/internal/messagestorage"
	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Options holds all configuration for the Manager. Zero value is not usable;
// construct via New, which calls defaultOptions and applies setters.
type Options struct {
	AutoCompactionPercentage   int
	PinnedCompactionPercentage int
	Logger                     *logging.Logger
	PersistedSkillsContent     map[string]string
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
	ExampleDialogue            []models.Message

	// ForkToolCatalog is the pre-rendered deferred-tool catalog system
	// message Build emits after rules and before the example dialog. When
	// merkle detection is enabled, the same string is hashed as the
	// tool_catalog leaf, so a catalog change triggers compaction on the next
	// Build. Empty means no catalog message at all.
	ForkToolCatalog string

	// IsolatedToolCatalog is the catalog BuildMinimal emits between the
	// skills reminder and the task prompt. It stays display-only and
	// unhashed: the BuildMinimal path never reads or writes a merkle
	// envelope. Empty means no message.
	IsolatedToolCatalog string

	// EnableMerkleCompaction gates the static-context merkle detection in
	// Build. When false (default), Build skips detection entirely: no
	// envelope reads/writes and no PendingCompaction from static-context
	// changes.
	EnableMerkleCompaction bool

	// CompactionCapture, when set, receives every committed non-empty
	// compaction summary between the merkle write and the archive step.
	// Its error is only logged (as a capture coverage loss) and can never
	// fail the compaction commit. Nil (the default) leaves compaction
	// behavior unchanged.
	CompactionCapture CaptureFunc

	// ChatTarget is the selected main/fork generation target. When set, an
	// active Build rejects any captured record whose recorded API differs
	// from the target API and omits saved reasoning from records whose
	// recorded backend or model differs from the target; portable text and
	// tool exchanges replay across targets. Legacy records without a
	// recorded origin remain compatible Chat input.
	ChatTarget *messagestorage.Origin
}

// Option is a functional setter that mutates Options in place.
type Option func(*Options)

// defaultOptions returns the baseline Options with the module defaults applied.
func defaultOptions() Options {
	return Options{
		AutoCompactionPercentage:   75,
		PinnedCompactionPercentage: 82,
		ArchiveDir:                 "./archive",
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

// WithExampleDialogue sets the example dialog messages prepended after rules.
func WithExampleDialogue(dialog []models.Message) Option {
	return func(o *Options) {
		if dialog != nil {
			o.ExampleDialogue = dialog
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

// WithPersistedSkillsContent sets the caller-resolved skill name-to-body map
// that Build injects. Build emits one <loaded_skill> system message per entry
// in alphabetical order by skill name; entries whose body is empty are
// skipped. The caller owns the full set, including any skills that must
// appear on a fresh or just-compacted context.
func WithPersistedSkillsContent(content map[string]string) Option {
	return func(o *Options) {
		if content != nil {
			o.PersistedSkillsContent = content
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

// WithForkToolCatalog sets the pre-rendered deferred-tool catalog message
// Build emits after rules and before the example dialog. The value is
// injected as display text by the context wiring; an empty value leaves the
// Build output byte-identical to an option-less manager.
func WithForkToolCatalog(catalog string) Option {
	return func(o *Options) {
		if catalog != "" {
			o.ForkToolCatalog = catalog
		}
	}
}

// WithIsolatedToolCatalog sets the catalog message BuildMinimal emits
// between the skills reminder and the task prompt. Empty value skips the
// message entirely.
func WithIsolatedToolCatalog(catalog string) Option {
	return func(o *Options) {
		o.IsolatedToolCatalog = catalog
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

// WithEnableMerkleCompaction toggles the merkle static-context detection
// gate in Build. When false (default), Build skips merkle detection
// entirely.
func WithEnableMerkleCompaction(enabled bool) Option {
	return func(o *Options) {
		o.EnableMerkleCompaction = enabled
	}
}

// CaptureFunc receives a committed compaction summary for one chat. It is
// invoked inside CommitCompaction after the summary write, the history
// switch, and the merkle envelope write, and before the archive step.
// Returning an error only reports the failure for logging; it can never
// fail the compaction commit. The plain function type keeps this package
// independent of any capture consumer.
type CaptureFunc func(chatID int64, summary string) error

// WithCompactionCapture sets the callback that receives each committed
// non-empty compaction summary. A nil callback is ignored.
func WithCompactionCapture(fn CaptureFunc) Option {
	return func(o *Options) {
		if fn != nil {
			o.CompactionCapture = fn
		}
	}
}

// WithChatTarget sets the selected main/fork generation target used to
// validate recorded origins before replaying provider-specific state. A zero
// origin is ignored.
func WithChatTarget(origin messagestorage.Origin) Option {
	return func(o *Options) {
		if origin.API != "" || origin.Backend != "" || origin.Model != "" {
			copied := origin
			o.ChatTarget = &copied
		}
	}
}
