package ctxbuild

import (
	"fmt"
	"strings"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/tmc/langchaingo/llms"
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

// --- Cycle 3: BuildForked success path ---

// TestBuildForked_Success proves the full read/render/convert/append path:
// compacted_context and pinned_memory bytes flow into the rendered system
// message, history is preserved, and the human message is appended last.
func TestBuildForked_Success(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket(fmt.Sprintf("%d", int64(42)))
	bkt := bktRaw.(*MockContextBucket)
	if err := bkt.Set(KeyCompactedContext, []byte("COMPACTED-DATA-123")); err != nil {
		t.Fatalf("set compacted: %v", err)
	}
	if err := bkt.Set(KeyPinnedMemory, []byte("PINNED-DATA-456")); err != nil {
		t.Fatalf("set pinned: %v", err)
	}
	storeHistory(t, bkt,
		&models.Message{Role: "user", Text: "history-user-msg"},
		&models.Message{Role: "assistant", Text: "history-assistant-msg"},
	)

	m := New(repo,
		WithSystemPrompt("SP"),
		WithCharacterName("bot"),
		WithAvailableAgents("<agents>alpha</agents>"),
	)

	contents, err := m.BuildForked(t.Context(), 42, "SP", "user-input")
	if err != nil {
		t.Fatalf("BuildForked error: %v", err)
	}

	// Expected length: 1 (system) + 2 (history) + 1 (human) = 4.
	if len(contents) != 4 {
		t.Fatalf("len(contents) = %d, want 4", len(contents))
	}

	// First element is the system message (system role becomes GenericChatMessage
	// after conversion, so we check the text content, not the role tag).
	systemText := msgContentToText(contents[0])
	if !strings.Contains(systemText, "COMPACTED-DATA-123") {
		t.Errorf("system text missing compacted_context value; got: %s", systemText)
	}
	if !strings.Contains(systemText, "PINNED-DATA-456") {
		t.Errorf("system text missing pinned_memory value; got: %s", systemText)
	}

	// Last element is the human message with the user prompt.
	last := contents[len(contents)-1]
	if last.Role != llms.ChatMessageTypeHuman {
		t.Errorf("last.Role = %s, want %s", last.Role, llms.ChatMessageTypeHuman)
	}
	if got := msgContentToText(last); got != "user-input" {
		t.Errorf("last text = %q, want %q", got, "user-input")
	}
}

// --- Cycle 4: BuildForked character-name suppression (D8) ---

// TestBuildForked_CharacterNameSuppression enforces D8: a forked subagent
// context must NOT carry the parent's CharacterName persona. The history
// message whose Username equals CharacterName must have its <username> tag
// suppressed in the converted output.
func TestBuildForked_CharacterNameSuppression(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket(fmt.Sprintf("%d", int64(7)))
	bkt := bktRaw.(*MockContextBucket)
	storeHistory(t, bkt,
		&models.Message{Role: "user", Username: "bot", Text: "charname-msg-body"},
	)

	m := New(repo,
		WithSystemPrompt("SP"),
		WithCharacterName("bot"),
	)

	contents, err := m.BuildForked(t.Context(), 7, "SP", "go")
	if err != nil {
		t.Fatalf("BuildForked error: %v", err)
	}

	// Flatten the converted history (skip system[0] and human[last]).
	var histFlat strings.Builder
	for _, mc := range contents[1 : len(contents)-1] {
		histFlat.WriteString(msgContentToText(mc))
	}
	flat := histFlat.String()

	// The message body must be present.
	if !strings.Contains(flat, "charname-msg-body") {
		t.Errorf("expected history message body in output; got: %s", flat)
	}
	// The <username>bot</username> tag must NOT appear (D8 suppression).
	wantTag := fmt.Sprintf("<username>%s</username>", "bot")
	if strings.Contains(flat, wantTag) {
		t.Errorf("D8 violation: character-name username tag present in forked output; got: %s", flat)
	}
}

// --- Regression Lock 5: BuildForked empty history ---

// TestBuildForked_EmptyHistory locks Cycle 3: with no history, BuildForked
// returns [system, human] (length 2) with no error.
func TestBuildForked_EmptyHistory(t *testing.T) {
	repo := NewMockRepository()
	m := New(repo, WithSystemPrompt("SP"))

	contents, err := m.BuildForked(t.Context(), 99, "SP", "ping")
	if err != nil {
		t.Fatalf("BuildForked error: %v", err)
	}
	if len(contents) != 2 {
		t.Fatalf("len(contents) = %d, want 2 (system + human)", len(contents))
	}
	last := contents[len(contents)-1]
	if got := msgContentToText(last); got != "ping" {
		t.Errorf("last text = %q, want %q", got, "ping")
	}
}

// --- Cycle 6: BuildForked bucket error falls back to BuildMinimal ---

// TestBuildForked_BucketErrorFallback proves that when GetCtxBucket returns an
// error, BuildForked falls back to BuildMinimal output (system + human, len 2)
// and returns nil error to the caller.
func TestBuildForked_BucketErrorFallback(t *testing.T) {
	repo := NewMockRepository()
	repo.SetErrorOnGet(true)

	logger, obs := newTestLogger()
	m := New(repo,
		WithSystemPrompt("SP"),
		WithLogger(logger),
	)

	contents, err := m.BuildForked(t.Context(), 500, "SP", "fallback-input")
	if err != nil {
		t.Fatalf("BuildForked returned error on bucket failure, want nil: %v", err)
	}
	if len(contents) != 2 {
		t.Fatalf("len(contents) = %d, want 2 (BuildMinimal fallback)", len(contents))
	}
	// Proves it fell back to BuildMinimal: last element is the human prompt.
	last := contents[len(contents)-1]
	if got := msgContentToText(last); got != "fallback-input" {
		t.Errorf("last text = %q, want %q", got, "fallback-input")
	}
	if !hasLogMessage(obs.All(), "minimal context") {
		t.Errorf("expected warn log about minimal context fallback; logs: %v", obs.All())
	}
}

// --- Regression Lock 7: BuildForked system-prompt rendering failure ---

// TestBuildForked_SystemPromptRenderingFails locks Cycle 3: when
// prepareSystemPromptMsg returns an error (empty system prompt triggers
// ErrEmptySystemPrompt), BuildForked still returns valid contents using the
// bare system prompt, with no panic and no returned error.
func TestBuildForked_SystemPromptRenderingFails(t *testing.T) {
	repo := NewMockRepository()
	m := New(repo)

	// Empty system prompt triggers ErrEmptySystemPrompt in prepareSystemPromptMsg.
	contents, err := m.BuildForked(t.Context(), 33, "", "user-msg")
	if err != nil {
		t.Fatalf("BuildForked error on render failure, want nil: %v", err)
	}
	// Expected: [system(bare ""), human("user-msg")].
	if len(contents) != 2 {
		t.Fatalf("len(contents) = %d, want 2", len(contents))
	}
	systemText := msgContentToText(contents[0])
	if systemText != "" {
		t.Errorf("system text = %q, want empty (bare fallback for empty prompt)", systemText)
	}
}
