package ctxbuild

import (
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
)

// Control coverage: the replay renderer treats a whitespace-only
// Instructions value as absent. These assertions pin that behavior so the
// send-side alignment cannot silently regress the replay side later.
func TestMessageToText_InstructionsPredicate_IsTrimBased(t *testing.T) {
	t.Parallel()

	for _, v := range []string{"\n", " ", "\t"} {
		cm := ModelToChatMessage(&models.Message{Role: "user", Text: "hi", Instructions: v}, "Bot")
		if cm == nil {
			t.Fatal("expected non-nil ChatMessage")
		}
		if strings.Contains(cm.GetContent(), "<instructions>") {
			t.Fatalf("whitespace-only Instructions %q must not render the tag on replay", v)
		}
	}

	cm := ModelToChatMessage(&models.Message{Role: "user", Text: "hi", Instructions: "prompt text"}, "Bot")
	if !strings.Contains(cm.GetContent(), "<instructions>prompt text</instructions>\n") {
		t.Fatalf("non-blank Instructions must render the tag verbatim, got %q", cm.GetContent())
	}
}
