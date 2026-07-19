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
// pinned_memory and compacted_context are emitted as separate system messages
// in the required order (pinned before compacted), history is preserved, and
// the human message is appended last. Ordering is asserted via flattened text
// so the test stays robust to any future change in how the conversion pipeline
// merges or splits consecutive system messages.
func TestBuildForked_Success(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("42")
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
	)

	contents, err := m.BuildForked(t.Context(), 42, "SP", "user-input")
	if err != nil {
		t.Fatalf("BuildForked error: %v", err)
	}

	var sb strings.Builder
	for _, mc := range contents {
		fmt.Fprintf(&sb, "%s\n---\n", msgContentToText(mc))
	}
	flat := sb.String()

	idxPrompt := strings.Index(flat, "SP")
	idxPinned := strings.Index(flat, "PINNED-DATA-456")
	idxCompacted := strings.Index(flat, "COMPACTED-DATA-123")
	idxHistory := strings.Index(flat, "history-user-msg")
	idxHuman := strings.Index(flat, "user-input")

	if idxPrompt < 0 || idxPinned < 0 || idxCompacted < 0 || idxHistory < 0 || idxHuman < 0 {
		t.Fatalf("missing markers in flattened output: prompt=%d pinned=%d compacted=%d history=%d human=%d\nflat:\n%s",
			idxPrompt, idxPinned, idxCompacted, idxHistory, idxHuman, flat)
	}
	if !(idxPrompt < idxPinned && idxPinned < idxCompacted && idxCompacted < idxHistory && idxHistory < idxHuman) {
		t.Errorf("ordering violation: prompt=%d pinned=%d compacted=%d history=%d human=%d\nflat:\n%s",
			idxPrompt, idxPinned, idxCompacted, idxHistory, idxHuman, flat)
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

// TestBuildForked_Ordering_FR4 asserts the full message ordering for
// BuildForked: system prompt, pinned memory, compacted context, skills
// reminder, history, human. It also locks the rule that BuildForked must
// NOT emit the available-agents text anywhere, even when AvailableAgents
// is explicitly set on the Manager (that option only applies to Build, not
// BuildForked). Ordering is asserted via flattened text so the test is
// robust to any future change in how the conversion pipeline merges or
// splits consecutive system messages.
func TestBuildForked_Ordering_FR4(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("42")
	bkt := bktRaw.(*MockContextBucket)
	if err := bkt.Set(KeyPinnedMemory, []byte("PINNED-MARKER")); err != nil {
		t.Fatalf("set pinned: %v", err)
	}
	if err := bkt.Set(KeyCompactedContext, []byte("COMPACTED-MARKER")); err != nil {
		t.Fatalf("set compacted: %v", err)
	}
	storeHistory(t, bkt,
		&models.Message{Role: "user", Text: "HISTORY-MARKER"},
	)

	m := New(repo,
		WithSystemPrompt("BASE-PROMPT"),
		WithCharacterName("bot"),
		WithSkillsReminder("<system-reminder>SR-MARKER</system-reminder>"),
		// AvailableAgents is set on purpose to prove it must NOT appear in
		// the forked output (the option only applies to Build).
		WithAvailableAgents("AGENTS-MARKER"),
	)

	contents, err := m.BuildForked(t.Context(), 42, "BASE-PROMPT", "USER-INPUT")
	if err != nil {
		t.Fatalf("BuildForked error: %v", err)
	}

	var sb strings.Builder
	for _, mc := range contents {
		fmt.Fprintf(&sb, "%s\n---\n", msgContentToText(mc))
	}
	flat := sb.String()

	idxPrompt := strings.Index(flat, "BASE-PROMPT")
	idxPinned := strings.Index(flat, "PINNED-MARKER")
	idxCompacted := strings.Index(flat, "COMPACTED-MARKER")
	idxSR := strings.Index(flat, "SR-MARKER")
	idxHistory := strings.Index(flat, "HISTORY-MARKER")
	idxHuman := strings.Index(flat, "USER-INPUT")

	if !(idxPrompt >= 0 && idxPinned > idxPrompt && idxCompacted > idxPinned &&
		idxSR > idxCompacted && idxHistory > idxSR && idxHuman > idxHistory) {
		t.Errorf("ordering violation: prompt=%d pinned=%d compacted=%d sr=%d history=%d human=%d\nflat:\n%s",
			idxPrompt, idxPinned, idxCompacted, idxSR, idxHistory, idxHuman, flat)
	}

	// BuildForked must never emit available-agents content, even when set.
	if strings.Contains(flat, "AGENTS-MARKER") {
		t.Errorf("available-agents text leaked into BuildForked output:\n%s", flat)
	}
	if strings.Contains(flat, "<available_agents>") {
		t.Errorf("available_agents wrapper tag leaked into BuildForked output:\n%s", flat)
	}

	last := contents[len(contents)-1]
	if last.Role != llms.ChatMessageTypeHuman {
		t.Errorf("last role = %s, want %s", last.Role, llms.ChatMessageTypeHuman)
	}
}

// TestBuildForked_BucketFallback_WithReminder complements
// TestBuildForked_BucketErrorFallback: when SkillsReminder is set and the
// bucket cannot be opened, BuildForked falls back to BuildMinimal which now
// yields three messages (system, reminder, human). The fallback must still
// log a warn message containing "minimal context".
func TestBuildForked_BucketFallback_WithReminder(t *testing.T) {
	repo := NewMockRepository()
	repo.SetErrorOnGet(true)

	logger, obs := newTestLogger()
	m := New(repo,
		WithSystemPrompt("SP"),
		WithSkillsReminder("<system-reminder>SR</system-reminder>"),
		WithLogger(logger),
	)

	contents, err := m.BuildForked(t.Context(), 500, "SP", "fallback-input")
	if err != nil {
		t.Fatalf("BuildForked returned error on bucket failure, want nil: %v", err)
	}
	if len(contents) != 3 {
		t.Fatalf("len(contents) = %d, want 3 (BuildMinimal fallback with reminder)", len(contents))
	}
	if !hasLogMessage(obs.All(), "minimal context") {
		t.Errorf("expected warn log about minimal context fallback; logs: %v", obs.All())
	}
}

// TestBuildForked_EmptySystemPrompt_NoValidation replaces the deleted
// TestBuildForked_SystemPromptRenderingFails. BuildForked no longer has a
// render-failure fallback path; an empty system prompt is emitted as-is
// (the first message has empty text), and the function returns no error.
// The first content's role is whatever the conversion pipeline produces for
// a system-role message (GenericChatMessage -> generic); we only assert the
// text is empty to lock the "no validation, emit as-is" behavior.
func TestBuildForked_EmptySystemPrompt_NoValidation(t *testing.T) {
	repo := NewMockRepository()
	m := New(repo)

	contents, err := m.BuildForked(t.Context(), 33, "", "user-msg")
	if err != nil {
		t.Fatalf("BuildForked error on empty system prompt, want nil: %v", err)
	}
	if len(contents) < 2 {
		t.Fatalf("len(contents) = %d, want >= 2", len(contents))
	}
	if text := msgContentToText(contents[0]); text != "" {
		t.Errorf("first text = %q, want empty", text)
	}
	last := contents[len(contents)-1]
	if got := msgContentToText(last); got != "user-msg" {
		t.Errorf("last text = %q, want %q", got, "user-msg")
	}
}

// TestBuildForked_EmptySectionSkipping locks the per-section empty-skip
// guarantee for BuildForked: when an optional section's stored bytes are
// empty, neither its wrapper tag nor any content for that section appears
// in the flattened output. Two independent cases are checked: pinned set
// with compacted empty, and compacted set with pinned empty. The first
// case also verifies that available-agents content does not leak even when
// the option is set.
func TestBuildForked_EmptySectionSkipping(t *testing.T) {
	// Case A: pinned set, compacted empty -> only pinned_memory appears.
	repoA := NewMockRepository()
	bktARaw, _ := repoA.GetCtxBucket("7")
	bktA := bktARaw.(*MockContextBucket)
	if err := bktA.Set(KeyPinnedMemory, []byte("PINNED-ONLY")); err != nil {
		t.Fatalf("set pinned: %v", err)
	}
	mA := New(repoA,
		WithSystemPrompt("SP"),
		WithCharacterName("bot"),
		// AvailableAgents is set on purpose to prove it must NOT leak.
		WithAvailableAgents("AGENTS-MARKER"),
	)
	contentsA, err := mA.BuildForked(t.Context(), 7, "SP", "U")
	if err != nil {
		t.Fatalf("BuildForked error: %v", err)
	}
	var sbA strings.Builder
	for _, mc := range contentsA {
		fmt.Fprintf(&sbA, "%s\n---\n", msgContentToText(mc))
	}
	flatA := sbA.String()
	if !strings.Contains(flatA, "PINNED-ONLY") {
		t.Errorf("pinned marker missing:\n%s", flatA)
	}
	if strings.Contains(flatA, "<context_summary>") {
		t.Errorf("empty compacted context leaked a wrapper tag:\n%s", flatA)
	}
	if strings.Contains(flatA, "AGENTS-MARKER") || strings.Contains(flatA, "<available_agents>") {
		t.Errorf("available-agents content leaked into BuildForked output:\n%s", flatA)
	}

	// Case B: compacted set, pinned empty -> only context_summary appears.
	repoB := NewMockRepository()
	bktBRaw, _ := repoB.GetCtxBucket("8")
	bktB := bktBRaw.(*MockContextBucket)
	if err := bktB.Set(KeyCompactedContext, []byte("COMPACTED-ONLY")); err != nil {
		t.Fatalf("set compacted: %v", err)
	}
	mB := New(repoB, WithSystemPrompt("SP"), WithCharacterName("bot"))
	contentsB, err := mB.BuildForked(t.Context(), 8, "SP", "U")
	if err != nil {
		t.Fatalf("BuildForked error: %v", err)
	}
	var sbB strings.Builder
	for _, mc := range contentsB {
		fmt.Fprintf(&sbB, "%s\n---\n", msgContentToText(mc))
	}
	flatB := sbB.String()
	if !strings.Contains(flatB, "COMPACTED-ONLY") {
		t.Errorf("compacted marker missing:\n%s", flatB)
	}
	if strings.Contains(flatB, "<pinned_memory>") {
		t.Errorf("empty pinned memory leaked a wrapper tag:\n%s", flatB)
	}
}
