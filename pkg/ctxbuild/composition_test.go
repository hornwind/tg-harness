package ctxbuild

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

func TestBuild_CompositionMatchesEmissionOrder(t *testing.T) {
	rulesDir := t.TempDir()
	writeRule(t, rulesDir, "alpha.md", "Rule alpha")
	writeRule(t, rulesDir, "beta.md", "Rule beta")

	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("610")
	bkt := bktRaw.(*MockContextBucket)
	if err := bkt.Set(KeyPinnedMemory, []byte("PINNED-MARKER")); err != nil {
		t.Fatalf("Set pinned memory: %v", err)
	}
	if err := bkt.Set(KeyCompactedContext, []byte("PRIOR-SUMMARY-MARKER")); err != nil {
		t.Fatalf("Set prior summary: %v", err)
	}
	storeHistory(t, bkt,
		&models.Message{Role: "user", Text: "inherited user marker"},
		&models.Message{Role: "assistant", Text: "inherited assistant marker"},
	)
	dialog := []models.Message{
		{Role: "user", Text: "example user marker"},
		{Role: "assistant", Text: "example assistant marker"},
	}

	m := New(repo,
		WithSystemPrompt("SYSTEM-MARKER"),
		WithRulesDir(rulesDir),
		WithAvailableAgents("AGENTS-MARKER"),
		WithSkillsReminder("REMINDER-MARKER"),
		WithPersistedSkillsContent(map[string]string{"skill-a": "SKILL-BODY"}),
		WithForkToolCatalog("CATALOG-MARKER"),
		WithExampleDialogue(dialog),
	)
	result, err := m.Build(t.Context(), 610)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	want := Composition{
		ProtectedStatic:       7,
		ProtectedPinnedMemory: 1,
		EligiblePriorSummary:  1,
		ProtectedExamples:     2,
		EligibleInherited:     2,
	}
	if result.Composition != want {
		t.Fatalf("Composition = %+v, want %+v", result.Composition, want)
	}
	msgs := result.Messages
	if len(msgs) != 13 {
		t.Fatalf("len(Messages) = %d, want 13", len(msgs))
	}
	if msgs[7].Role != llms.ChatMessageTypeHuman || msgContentToText(msgs[7]) != "<pinned_memory>\nPINNED-MARKER\n</pinned_memory>" {
		t.Errorf("pinned memory message mismatch at index 7")
	}
	if msgs[8].Role != llms.ChatMessageTypeHuman || msgContentToText(msgs[8]) != "<context_summary>\nPRIOR-SUMMARY-MARKER\n</context_summary>" {
		t.Errorf("prior summary message mismatch at index 8")
	}
	if msgs[9].Role != llms.ChatMessageTypeHuman || msgContentToText(msgs[9]) != "example user marker" {
		t.Errorf("example user message mismatch at index 9")
	}
	if msgs[10].Role != llms.ChatMessageTypeAI || msgContentToText(msgs[10]) != "example assistant marker" {
		t.Errorf("example assistant message mismatch at index 10")
	}
	if msgs[11].Role != llms.ChatMessageTypeHuman || msgContentToText(msgs[11]) != "inherited user marker" {
		t.Errorf("inherited user message mismatch at index 11")
	}
	if msgs[12].Role != llms.ChatMessageTypeAI || msgContentToText(msgs[12]) != "inherited assistant marker" {
		t.Errorf("inherited assistant message mismatch at index 12")
	}
}

func TestBuild_CompositionZeroForNilOptionalSections(t *testing.T) {
	repo := NewMockRepository()
	m := New(repo, WithSystemPrompt("SYSTEM-ONLY"))
	result, err := m.Build(t.Context(), 611)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	want := Composition{ProtectedStatic: 1}
	if result.Composition != want {
		t.Fatalf("Composition = %+v, want %+v", result.Composition, want)
	}
	if len(result.Messages) != 1 {
		t.Fatalf("len(Messages) = %d, want 1", len(result.Messages))
	}
}

func TestBuild_PendingCompactionLeavesCompositionEmpty(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("612")
	bkt := bktRaw.(*MockContextBucket)
	storeHistory(t, bkt, &models.Message{Role: "user", Text: "history"})
	seedMerkleEnvelope(t, bkt, "OLD-SYSTEM", "", "", nil)

	m := New(repo,
		WithSystemPrompt("NEW-SYSTEM"),
		WithEnableMerkleCompaction(true),
	)
	result, err := m.Build(t.Context(), 612)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusPendingCompaction {
		t.Fatalf("Status = %s, want pending compaction", result.Status)
	}
	if result.Composition != (Composition{}) {
		t.Errorf("pending result Composition = %+v, want zero", result.Composition)
	}
	if result.Messages != nil {
		t.Errorf("pending result Messages = %d messages, want nil", len(result.Messages))
	}
}
