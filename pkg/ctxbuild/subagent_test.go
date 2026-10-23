package ctxbuild

import (
	"testing"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// --- Cycle 1: BuildMinimal returns exactly [system, human] with NO DB access ---

// TestBuildMinimal_NoDBAccess proves BuildMinimal never touches the repository:
// a manager with a nil repo field must not panic, proving no m.repo.* dereference.
func TestBuildMinimal_NoDBAccess(t *testing.T) {
	m := &manager{repo: nil}
	contents := m.BuildMinimal("sys", "hello")
	if len(contents) != 2 {
		t.Fatalf("BuildMinimal returned %d messages, want 2", len(contents))
	}
}

// --- Regression Lock 2: BuildMinimal output correctness ---

// TestBuildMinimal_BasicOutput locks Cycle 1: roles and text match the arguments.
func TestBuildMinimal_BasicOutput(t *testing.T) {
	m := &manager{repo: nil}
	contents := m.BuildMinimal("system-prompt-X", "user-prompt-Y")
	if len(contents) != 2 {
		t.Fatalf("len = %d, want 2", len(contents))
	}
	if contents[0].Role != llms.ChatMessageTypeSystem {
		t.Errorf("contents[0].Role = %s, want %s", contents[0].Role, llms.ChatMessageTypeSystem)
	}
	if got := msgContentToText(contents[0]); got != "system-prompt-X" {
		t.Errorf("contents[0] text = %q, want %q", got, "system-prompt-X")
	}
	if contents[1].Role != llms.ChatMessageTypeHuman {
		t.Errorf("contents[1].Role = %s, want %s", contents[1].Role, llms.ChatMessageTypeHuman)
	}
	if got := msgContentToText(contents[1]); got != "user-prompt-Y" {
		t.Errorf("contents[1] text = %q, want %q", got, "user-prompt-Y")
	}
}

// TestBuildMinimal_WithSkillsReminder locks the behavior that when
// Options.SkillsReminder is non-empty, BuildMinimal returns three messages
// in the exact order system(prompt), system(reminder verbatim), human(user).
func TestBuildMinimal_WithSkillsReminder(t *testing.T) {
	m := &manager{opts: Options{SkillsReminder: "<system-reminder>SR-MARKER</system-reminder>"}}
	contents := m.BuildMinimal("sys", "hello")
	if len(contents) != 3 {
		t.Fatalf("len(contents) = %d, want 3", len(contents))
	}
	if contents[0].Role != llms.ChatMessageTypeSystem || msgContentToText(contents[0]) != "sys" {
		t.Errorf("contents[0] mismatch: role=%s text=%q", contents[0].Role, msgContentToText(contents[0]))
	}
	if contents[1].Role != llms.ChatMessageTypeSystem || msgContentToText(contents[1]) != "<system-reminder>SR-MARKER</system-reminder>" {
		t.Errorf("contents[1] (reminder) mismatch: role=%s text=%q", contents[1].Role, msgContentToText(contents[1]))
	}
	if contents[2].Role != llms.ChatMessageTypeHuman || msgContentToText(contents[2]) != "hello" {
		t.Errorf("contents[2] mismatch: role=%s text=%q", contents[2].Role, msgContentToText(contents[2]))
	}
}
