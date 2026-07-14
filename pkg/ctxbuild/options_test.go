package ctxbuild

import (
	"reflect"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/logging"
)

// Cycle 1: defaultOptions() returns the expected baseline values.
func TestDefaultOptions(t *testing.T) {
	o := defaultOptions()
	if o.AutoCompactionPercentage != 75 {
		t.Errorf("AutoCompactionPercentage: got %d, want 75", o.AutoCompactionPercentage)
	}
	if o.PinnedCompactionPercentage != 82 {
		t.Errorf("PinnedCompactionPercentage: got %d, want 82", o.PinnedCompactionPercentage)
	}
	if o.ArchiveDir != "./archive" {
		t.Errorf("ArchiveDir: got %q, want %q", o.ArchiveDir, "./archive")
	}
	if o.PersistedSkills != nil {
		t.Errorf("PersistedSkills: got %v, want nil", o.PersistedSkills)
	}
}

// Cycle 2: apply() invokes every closure passed to it, in order.
func TestApplyOptions(t *testing.T) {
	o := defaultOptions()
	opt1 := func(o *Options) { o.SystemPrompt = "a" }
	opt2 := func(o *Options) { o.CharacterName = "b" }
	opt3 := func(o *Options) { o.RulesDir = "c" }
	o.apply(opt1, opt2, opt3)

	if o.SystemPrompt != "a" {
		t.Errorf("SystemPrompt: got %q, want %q", o.SystemPrompt, "a")
	}
	if o.CharacterName != "b" {
		t.Errorf("CharacterName: got %q, want %q", o.CharacterName, "b")
	}
	if o.RulesDir != "c" {
		t.Errorf("RulesDir: got %q, want %q", o.RulesDir, "c")
	}
}

// Cycle 3: string-field setters apply non-empty values and ignore empty strings.
func TestStringSetters(t *testing.T) {
	cases := []struct {
		name string
		set  func(o *Options) // first call: set a real value
		zero func(o *Options) // second call: try to overwrite with empty
		get  func(o *Options) string
		real string
	}{
		{
			name: "WithSystemPromptPath",
			set:  func(o *Options) { WithSystemPromptPath("/real")(o) },
			zero: func(o *Options) { WithSystemPromptPath("")(o) },
			get:  func(o *Options) string { return o.SystemPromptPath },
			real: "/real",
		},
		{
			name: "WithSystemPrompt",
			set:  func(o *Options) { WithSystemPrompt("hello")(o) },
			zero: func(o *Options) { WithSystemPrompt("")(o) },
			get:  func(o *Options) string { return o.SystemPrompt },
			real: "hello",
		},
		{
			name: "WithCharacterName",
			set:  func(o *Options) { WithCharacterName("Alice")(o) },
			zero: func(o *Options) { WithCharacterName("")(o) },
			get:  func(o *Options) string { return o.CharacterName },
			real: "Alice",
		},
		{
			name: "WithRulesDir",
			set:  func(o *Options) { WithRulesDir("/rules")(o) },
			zero: func(o *Options) { WithRulesDir("")(o) },
			get:  func(o *Options) string { return o.RulesDir },
			real: "/rules",
		},
		{
			name: "WithArchiveDir",
			set:  func(o *Options) { WithArchiveDir("/arc")(o) },
			zero: func(o *Options) { WithArchiveDir("")(o) },
			get:  func(o *Options) string { return o.ArchiveDir },
			real: "/arc",
		},
		{
			name: "WithSkillsReminder",
			set:  func(o *Options) { WithSkillsReminder("remind")(o) },
			zero: func(o *Options) { WithSkillsReminder("")(o) },
			get:  func(o *Options) string { return o.SkillsReminder },
			real: "remind",
		},
		{
			name: "WithSkillsDirPath",
			set:  func(o *Options) { WithSkillsDirPath("/skills")(o) },
			zero: func(o *Options) { WithSkillsDirPath("")(o) },
			get:  func(o *Options) string { return o.SkillsDirPath },
			real: "/skills",
		},
		{
			name: "WithAvailableAgents",
			set:  func(o *Options) { WithAvailableAgents("agents")(o) },
			zero: func(o *Options) { WithAvailableAgents("")(o) },
			get:  func(o *Options) string { return o.AvailableAgents },
			real: "agents",
		},
		{
			name: "WithWikiDir",
			set:  func(o *Options) { WithWikiDir("/wiki")(o) },
			zero: func(o *Options) { WithWikiDir("")(o) },
			get:  func(o *Options) string { return o.WikiDir },
			real: "/wiki",
		},
		{
			name: "WithWikiIndexPrompt",
			set:  func(o *Options) { WithWikiIndexPrompt("prompt")(o) },
			zero: func(o *Options) { WithWikiIndexPrompt("")(o) },
			get:  func(o *Options) string { return o.WikiIndexPrompt },
			real: "prompt",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			// (a) non-empty value sets the field
			o := defaultOptions()
			tc.set(&o)
			if got := tc.get(&o); got != tc.real {
				t.Errorf("after set: got %q, want %q", got, tc.real)
			}

			// (b) empty string does NOT overwrite
			tc.zero(&o)
			if got := tc.get(&o); got != tc.real {
				t.Errorf("after empty overwrite: got %q, want %q (empty must be ignored)", got, tc.real)
			}
		})
	}
}

// Cycle 4: nil-guarded slice/map setters apply non-nil values and ignore nil.
func TestNilGuardedSetters(t *testing.T) {
	t.Run("WithExampleDialogue", func(t *testing.T) {
		real := []models.Message{{Role: "user"}}
		// non-nil sets
		o := defaultOptions()
		WithExampleDialogue(real)(&o)
		if !reflect.DeepEqual(o.ExampleDialogue, real) {
			t.Errorf("after set: got %v, want %v", o.ExampleDialogue, real)
		}
		// nil does not overwrite
		WithExampleDialogue(nil)(&o)
		if !reflect.DeepEqual(o.ExampleDialogue, real) {
			t.Errorf("after nil overwrite: got %v, want %v (nil must be ignored)", o.ExampleDialogue, real)
		}
	})

	t.Run("WithPersistedSkills", func(t *testing.T) {
		real := []string{"improved-thinking"}
		o := defaultOptions()
		WithPersistedSkills(real)(&o)
		if !reflect.DeepEqual(o.PersistedSkills, real) {
			t.Errorf("after set: got %v, want %v", o.PersistedSkills, real)
		}
		WithPersistedSkills(nil)(&o)
		if !reflect.DeepEqual(o.PersistedSkills, real) {
			t.Errorf("after nil overwrite: got %v, want %v (nil must be ignored)", o.PersistedSkills, real)
		}
	})

	t.Run("WithSkillsContent", func(t *testing.T) {
		real := map[string]string{"skill1": "body"}
		o := defaultOptions()
		WithSkillsContent(real)(&o)
		if !reflect.DeepEqual(o.SkillsContent, real) {
			t.Errorf("after set: got %v, want %v", o.SkillsContent, real)
		}
		WithSkillsContent(nil)(&o)
		if !reflect.DeepEqual(o.SkillsContent, real) {
			t.Errorf("after nil overwrite: got %v, want %v (nil must be ignored)", o.SkillsContent, real)
		}
	})
}

// Cycle 5: percentage setters validate 0 < pct <= 100.
func TestPercentageSetters(t *testing.T) {
	cases := []struct {
		name string
		set  func(o *Options, pct int)
		get  func(o *Options) int
	}{
		{
			name: "WithAutoCompactionPercentage",
			set:  func(o *Options, pct int) { WithAutoCompactionPercentage(pct)(o) },
			get:  func(o *Options) int { return o.AutoCompactionPercentage },
		},
		{
			name: "WithPinnedCompactionPercentage",
			set:  func(o *Options, pct int) { WithPinnedCompactionPercentage(pct)(o) },
			get:  func(o *Options) int { return o.PinnedCompactionPercentage },
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			// (a) valid value applies
			o := defaultOptions()
			tc.set(&o, 50)
			if got := tc.get(&o); got != 50 {
				t.Errorf("valid 50: got %d, want 50", got)
			}
			// (b) zero does not apply (keeps default)
			o = defaultOptions()
			tc.set(&o, 0)
			if got := tc.get(&o); got == 0 {
				t.Errorf("zero should be ignored, but field is 0")
			}
			// (c) negative does not apply (keeps default)
			o = defaultOptions()
			tc.set(&o, -1)
			if got := tc.get(&o); got < 0 {
				t.Errorf("negative should be ignored, but field is %d", got)
			}
			// (d) 101 does not apply (keeps default)
			o = defaultOptions()
			tc.set(&o, 101)
			if got := tc.get(&o); got == 101 {
				t.Errorf("101 should be ignored (out of range), but field is 101")
			}
			// boundary: 100 is valid
			o = defaultOptions()
			tc.set(&o, 100)
			if got := tc.get(&o); got != 100 {
				t.Errorf("boundary 100: got %d, want 100", got)
			}
		})
	}
}

// Cycle 6: WithLogger applies non-nil and ignores nil.
func TestLoggerSetter(t *testing.T) {
	// (a) non-nil sets the field
	l := logging.GetLogger()
	if l == nil {
		t.Skip("logging.GetLogger() returned nil; cannot exercise non-nil path")
	}
	o := defaultOptions()
	WithLogger(l)(&o)
	if o.Logger != l {
		t.Errorf("after set: got %v, want %v", o.Logger, l)
	}
	// (b) nil does not overwrite
	WithLogger(nil)(&o)
	if o.Logger != l {
		t.Errorf("after nil overwrite: got %v, want %v (nil must be ignored)", o.Logger, l)
	}
}

// Regression Lock 7: cross-cutting zero-value guard contract.
// Chaining a valid setter followed by a zero-value setter for the same field
// must leave the earlier value in place.
func TestDefensiveGuardContract(t *testing.T) {
	cases := []struct {
		name  string
		first func(o *Options)
		zero  func(o *Options)
		check func(o *Options) bool
		desc  string
	}{
		{
			name:  "string guard: WithSystemPrompt",
			first: func(o *Options) { WithSystemPrompt("real")(o) },
			zero:  func(o *Options) { WithSystemPrompt("")(o) },
			check: func(o *Options) bool { return o.SystemPrompt == "real" },
			desc:  "SystemPrompt == \"real\"",
		},
		{
			name:  "percentage guard: WithAutoCompactionPercentage",
			first: func(o *Options) { WithAutoCompactionPercentage(50)(o) },
			zero:  func(o *Options) { WithAutoCompactionPercentage(0)(o) },
			check: func(o *Options) bool { return o.AutoCompactionPercentage == 50 },
			desc:  "AutoCompactionPercentage == 50",
		},
		{
			name:  "nil guard: WithPersistedSkills",
			first: func(o *Options) { WithPersistedSkills([]string{"a"})(o) },
			zero:  func(o *Options) { WithPersistedSkills(nil)(o) },
			check: func(o *Options) bool {
				return reflect.DeepEqual(o.PersistedSkills, []string{"a"})
			},
			desc: "PersistedSkills still [\"a\"]",
		},
		{
			name:  "string guard: WithArchiveDir",
			first: func(o *Options) { WithArchiveDir("/x")(o) },
			zero:  func(o *Options) { WithArchiveDir("")(o) },
			check: func(o *Options) bool { return o.ArchiveDir == "/x" },
			desc:  "ArchiveDir == \"/x\"",
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			o := defaultOptions()
			tc.first(&o)
			tc.zero(&o)
			if !tc.check(&o) {
				t.Errorf("guard contract violated: expected %s", tc.desc)
			}
		})
	}
}
