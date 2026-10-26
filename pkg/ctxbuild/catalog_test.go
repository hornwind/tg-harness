package ctxbuild

import (
	"testing"

	"github.com/hornwind/tg-harness/internal/models"

	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
)

// TestBuildMinimalEmitsCatalogAfterSkillsBeforeTask pins the isolated-side
// position: the catalog system message lands after the skills reminder and
// before the task prompt, verbatim, only when the option is non-empty.
func TestBuildMinimalEmitsCatalogAfterSkillsBeforeTask(t *testing.T) {
	m := &manager{opts: Options{
		SkillsReminder:      "SR-MARKER",
		IsolatedToolCatalog: "CATALOG-MARKER",
	}}
	contents := m.BuildMinimal("sys", "task")

	if len(contents) != 4 {
		t.Fatalf("BuildMinimal returned %d messages, want 4 (system, reminder, catalog, task)", len(contents))
	}
	want := []struct {
		role llms.ChatMessageType
		text string
	}{
		{llms.ChatMessageTypeSystem, "sys"},
		{llms.ChatMessageTypeSystem, "SR-MARKER"},
		{llms.ChatMessageTypeSystem, "CATALOG-MARKER"},
		{llms.ChatMessageTypeHuman, "task"},
	}
	for i, w := range want {
		if contents[i].Role != w.role || msgContentToText(contents[i]) != w.text {
			t.Errorf("message %d = (%s, %q), want (%s, %q)", i, contents[i].Role, msgContentToText(contents[i]), w.role, w.text)
		}
	}
}

// TestCatalogOptionEmptyChangesNothing pins the legacy byte-identity: an
// option-less manager and one whose catalog options carry empty strings
// produce identical Build and BuildMinimal output, with no catalog message
// anywhere.
func TestCatalogOptionEmptyChangesNothing(t *testing.T) {
	rulesDir := t.TempDir()
	writeRule(t, rulesDir, "a.md", "Rule A body")

	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("500")
	bkt := bktRaw.(*MockContextBucket)
	storeHistory(t, bkt, &models.Message{Role: "user", Text: "hello"})

	dialog := []models.Message{{Role: "user", Text: "example dialog line"}}
	base := New(repo,
		WithSystemPrompt("SP"),
		WithSkillsReminder("SR-MARKER"),
		WithRulesDir(rulesDir),
		WithExampleDialogue(dialog),
	)
	emptyOpt := New(repo,
		WithSystemPrompt("SP"),
		WithSkillsReminder("SR-MARKER"),
		WithRulesDir(rulesDir),
		WithExampleDialogue(dialog),
		WithForkToolCatalog(""),
		WithIsolatedToolCatalog(""),
	)

	baseRes, err := base.Build(t.Context(), 500)
	if err != nil {
		t.Fatalf("base Build error: %v", err)
	}
	emptyRes, err := emptyOpt.Build(t.Context(), 500)
	if err != nil {
		t.Fatalf("empty-option Build error: %v", err)
	}

	if len(baseRes.Messages) != len(emptyRes.Messages) {
		t.Fatalf("Build message counts differ: base %d, empty-option %d", len(baseRes.Messages), len(emptyRes.Messages))
	}
	for i := range baseRes.Messages {
		if baseRes.Messages[i].Role != emptyRes.Messages[i].Role ||
			msgContentToText(baseRes.Messages[i]) != msgContentToText(emptyRes.Messages[i]) {
			t.Errorf("Build message %d differs between option-less and empty-option managers", i)
		}
	}
	for _, mc := range emptyRes.Messages {
		if msgContentToText(mc) == "CATALOG-MARKER" {
			t.Error("an empty catalog option must not emit a message")
		}
	}

	// The minimal side keeps its documented pre-change shape: system,
	// reminder, task - nothing between reminder and task.
	minimal := emptyOpt.BuildMinimal("sys", "task")
	if len(minimal) != 3 {
		t.Fatalf("BuildMinimal returned %d messages, want 3", len(minimal))
	}
	for _, mc := range minimal {
		if msgContentToText(mc) == "CATALOG-MARKER" {
			t.Error("an empty isolated catalog option must not emit a message")
		}
	}
}
