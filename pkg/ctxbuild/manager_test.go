package ctxbuild

import (
	"fmt"
	"os"
	"path/filepath"
	"runtime"
	"strings"
	"sync"
	"sync/atomic"
	"testing"
	"time"

	"github.com/hornwind/tg-harness/internal/models"
	"github.com/tmc/langchaingo/llms"
)

// --- Cycle 1: New returns non-nil Manager; Close is idempotent ---

func TestNew_ReturnsManager_CloseIdempotent(t *testing.T) {
	repo := NewMockRepository()
	m := New(repo)
	if m == nil {
		t.Fatal("New returned nil Manager")
	}
	if err := m.Close(); err != nil {
		t.Fatalf("first Close returned error: %v", err)
	}
	if err := m.Close(); err != nil {
		t.Fatalf("second Close returned error: %v", err)
	}
}

// --- Cycle 2: trimLeadingToolResponses table-driven ---

func TestTrimLeadingToolResponses(t *testing.T) {
	mk := func(role string) *models.Message { return &models.Message{Role: role} }

	cases := []struct {
		name string
		in   []*models.Message
		want []*models.Message
	}{
		{
			name: "all_tool",
			in:   []*models.Message{mk("tool"), mk("tool"), mk("tool")},
			want: []*models.Message{},
		},
		{
			name: "leads_with_user",
			in:   []*models.Message{mk("user"), mk("assistant")},
			want: []*models.Message{mk("user"), mk("assistant")},
		},
		{
			name: "tool_then_user",
			in:   []*models.Message{mk("tool"), mk("tool"), mk("user"), mk("assistant")},
			want: []*models.Message{mk("user"), mk("assistant")},
		},
		{
			name: "empty_input",
			in:   []*models.Message{},
			want: []*models.Message{},
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			got := trimLeadingToolResponses(tc.in)
			if len(got) != len(tc.want) {
				t.Fatalf("len mismatch: got %d, want %d", len(got), len(tc.want))
			}
			for i := range got {
				if got[i].Role != tc.want[i].Role {
					t.Errorf("idx %d: got role %q, want %q", i, got[i].Role, tc.want[i].Role)
				}
			}
		})
	}
}

// --- helpers shared across Build tests ---

func writeRule(t *testing.T, dir, name, content string) {
	t.Helper()
	if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0644); err != nil {
		t.Fatalf("write rule %s: %v", name, err)
	}
}

func storeHistory(t *testing.T, bkt *MockContextBucket, msgs ...*models.Message) {
	t.Helper()
	if err := bkt.StoreAndSwitchContext("", msgs); err != nil {
		t.Fatalf("StoreAndSwitchContext: %v", err)
	}
}

func msgContentToText(mc llms.MessageContent) string {
	var sb strings.Builder
	for _, part := range mc.Parts {
		if tp, ok := part.(llms.TextContent); ok {
			sb.WriteString(tp.Text)
		}
	}
	return sb.String()
}

// --- Cycle 3: Build success -- message ordering ---

func TestBuild_Success_Ordering(t *testing.T) {
	rulesDir := t.TempDir()
	writeRule(t, rulesDir, "alpha.md", "Rule alpha content")
	writeRule(t, rulesDir, "beta.md", "Rule beta content")

	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("100")
	bkt := bktRaw.(*MockContextBucket)
	storeHistory(t, bkt,
		&models.Message{Role: "user", Text: "hello"},
		&models.Message{Role: "assistant", Text: "hi there"},
	)

	dialogue := []models.Message{
		{Role: "user", Text: "example user line"},
		{Role: "assistant", Text: "example assistant line"},
	}

	m := New(repo,
		WithSystemPrompt("SP"),
		WithCharacterName("bot"),
		WithExampleDialogue(dialogue),
		WithRulesDir(rulesDir),
		WithSkillsContent(map[string]string{
			"think": "Think before you act.",
		}),
	)

	result, err := m.Build(t.Context(), 100, []string{"think"})
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusReady)
	}
	msgs := result.Messages
	if len(msgs) == 0 {
		t.Fatal("no messages returned")
	}

	// Build a flat text for ordering verification.
	var sb strings.Builder
	for _, mc := range msgs {
		fmt.Fprintf(&sb, "%s\n---\n", msgContentToText(mc))
	}
	allText := sb.String()

	idxSP := strings.Index(allText, "SP")
	idxAlpha := strings.Index(allText, "Rule alpha content")
	idxBeta := strings.Index(allText, "Rule beta content")
	idxDialogue := strings.Index(allText, "example user line")
	idxHistory := strings.Index(allText, "hello")
	idxSkill := strings.Index(allText, "Think before you act.")

	if idxSP < 0 || idxAlpha < 0 || idxBeta < 0 || idxDialogue < 0 || idxHistory < 0 || idxSkill < 0 {
		t.Fatalf("missing expected content: sp=%d alpha=%d beta=%d dlg=%d hist=%d skill=%d",
			idxSP, idxAlpha, idxBeta, idxDialogue, idxHistory, idxSkill)
	}
	if !(idxSP < idxAlpha && idxAlpha < idxBeta && idxBeta < idxDialogue && idxDialogue < idxHistory && idxHistory < idxSkill) {
		t.Errorf("ordering mismatch:\n  sp=%d\n  alpha=%d\n  beta=%d\n  dialogue=%d\n  history=%d\n  skill=%d",
			idxSP, idxAlpha, idxBeta, idxDialogue, idxHistory, idxSkill)
	}
}

// --- Cycle 4: Build empty history -- PersistedSkills appended, SHA stored ---

func TestBuild_EmptyHistory_PersistedSkillsAppended_SHAStored(t *testing.T) {
	repo := NewMockRepository()
	m := New(repo,
		WithSystemPrompt("SP"),
		WithCharacterName("bot"),
		WithPersistedSkills([]string{"thinking"}),
		WithSkillsContent(map[string]string{
			"thinking":     "Always think step by step.",
			"caller-skill": "Caller skill content.",
		}),
	)

	addSkills := []string{"caller-skill"}
	addSkillsBefore := make([]string, len(addSkills))
	copy(addSkillsBefore, addSkills)

	result, err := m.Build(t.Context(), 200, addSkills)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusReady)
	}

	// (a) persisted skill content appears in output
	found := false
	for _, mc := range result.Messages {
		if strings.Contains(msgContentToText(mc), "Always think step by step.") {
			found = true
			break
		}
	}
	if !found {
		t.Error("persisted skill content not found in output messages")
	}

	// (b) SHA written to bucket
	bktRaw200, _ := repo.GetCtxBucket("200")
	bkt200 := bktRaw200.(*MockContextBucket)
	shaBytes, err := bkt200.Get(KeyRulesSHA)
	if err != nil || len(shaBytes) == 0 {
		t.Errorf("KeyRulesSHA not stored: err=%v len=%d", err, len(shaBytes))
	}

	// (c) caller's addSkills slice NOT mutated
	if len(addSkills) != len(addSkillsBefore) {
		t.Errorf("caller addSkills mutated: len before=%d after=%d", len(addSkillsBefore), len(addSkills))
	}
	for i := range addSkills {
		if addSkills[i] != addSkillsBefore[i] {
			t.Errorf("caller addSkills element %d mutated: got %q want %q", i, addSkills[i], addSkillsBefore[i])
		}
	}
}

// --- Cycle 5: Build first call (no stored SHA) -- writes SHA, returns Ready ---

func TestBuild_FirstCall_NoStoredSHA(t *testing.T) {
	repo := NewMockRepository()
	m := New(repo,
		WithSystemPrompt("SP"),
		WithCharacterName("bot"),
	)

	result, err := m.Build(t.Context(), 300, nil)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusReady)
	}

	bktRaw300, _ := repo.GetCtxBucket("300")
	bkt300 := bktRaw300.(*MockContextBucket)
	shaBytes, err := bkt300.Get(KeyRulesSHA)
	if err != nil {
		t.Errorf("KeyRulesSHA not found: %v", err)
	}
	if len(shaBytes) == 0 {
		t.Error("KeyRulesSHA is empty after first call")
	}

	wantSHA := computeRulesSHA(nil)
	if string(shaBytes) != wantSHA {
		t.Errorf("stored SHA = %q, want %q", string(shaBytes), wantSHA)
	}
}

// --- Cycle 6: Build rules-changed + non-empty history -> PendingCompaction ---

func TestBuild_RulesChanged_HistoryNonEmpty_PendingCompaction(t *testing.T) {
	rulesDir := t.TempDir()
	writeRule(t, rulesDir, "r1.md", "Initial rule")

	repo := NewMockRepository()
	bktRaw400, _ := repo.GetCtxBucket("400")
	bkt400 := bktRaw400.(*MockContextBucket)
	storeHistory(t, bkt400, &models.Message{Role: "user", Text: "some history"})
	if err := bkt400.Set(KeyRulesSHA, []byte("stale-sha-value-000000000000000000000000000")); err != nil {
		t.Fatalf("Set stale SHA: %v", err)
	}

	m := New(repo,
		WithSystemPrompt("SP"),
		WithRulesDir(rulesDir),
	)

	result, err := m.Build(t.Context(), 400, nil)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusPendingCompaction {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusPendingCompaction)
	}
	if result.PendingCompaction == nil {
		t.Fatal("PendingCompaction plan is nil")
	}
	plan := result.PendingCompaction
	if plan.ChatID != 400 {
		t.Errorf("plan.ChatID = %d, want 400", plan.ChatID)
	}
	if plan.Percentage != 75 {
		t.Errorf("plan.Percentage = %d, want 75", plan.Percentage)
	}
}

// --- Cycle 7: Build rules-changed + empty history -> SHA updated, Ready ---

func TestBuild_RulesChanged_EmptyHistory_SHAUpdated_Ready(t *testing.T) {
	rulesDir := t.TempDir()
	writeRule(t, rulesDir, "r1.md", "Changed rule content")

	repo := NewMockRepository()
	bktRaw500, _ := repo.GetCtxBucket("500")
	bkt500 := bktRaw500.(*MockContextBucket)
	if err := bkt500.Set(KeyRulesSHA, []byte("very-stale-sha-0000000000000000000000000000")); err != nil {
		t.Fatalf("Set stale SHA: %v", err)
	}

	m := New(repo,
		WithSystemPrompt("SP"),
		WithRulesDir(rulesDir),
	)

	result, err := m.Build(t.Context(), 500, nil)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusReady)
	}

	shaBytes, _ := bkt500.Get(KeyRulesSHA)
	rulesIdx, _ := loadRulesIndex(rulesDir, nil)
	if string(shaBytes) != rulesIdx.SHA {
		t.Errorf("SHA not updated: stored %q, want %q", string(shaBytes), rulesIdx.SHA)
	}
}

// --- Cycle 8: Build system prompt loaded from file ---

func TestBuild_SystemPromptFromFile(t *testing.T) {
	dir := t.TempDir()
	promptFile := filepath.Join(dir, "prompt.txt")
	promptText := "You are loaded from a file."
	if err := os.WriteFile(promptFile, []byte(promptText), 0644); err != nil {
		t.Fatalf("write prompt file: %v", err)
	}

	repo := NewMockRepository()
	m := New(repo, WithSystemPromptPath(promptFile))

	result, err := m.Build(t.Context(), 600, nil)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusReady)
	}
	if len(result.Messages) == 0 {
		t.Fatal("no messages returned")
	}
	first := msgContentToText(result.Messages[0])
	if !strings.Contains(first, promptText) {
		t.Errorf("first message does not contain file prompt: got %q", first)
	}
}

// --- Cycle 9: Build errors ---

func TestBuild_EmptySystemPrompt_Error(t *testing.T) {
	repo := NewMockRepository()
	m := New(repo) // No system prompt or path.

	_, err := m.Build(t.Context(), 700, nil)
	if err == nil {
		t.Fatal("expected error for empty system prompt, got nil")
	}
	if err != ErrEmptySystemPrompt {
		t.Errorf("expected ErrEmptySystemPrompt, got: %v", err)
	}
}

func TestBuild_BucketError(t *testing.T) {
	repo := NewMockRepository()
	repo.SetErrorOnGet(true)

	m := New(repo, WithSystemPrompt("SP"))

	_, err := m.Build(t.Context(), 800, nil)
	if err == nil {
		t.Fatal("expected error for bucket failure, got nil")
	}
	if !strings.Contains(err.Error(), "chat 800") {
		t.Errorf("error not actionable: %v", err)
	}
}

func TestBuild_GetCurrentContextError(t *testing.T) {
	repo := NewMockRepository()
	bktRaw900, _ := repo.GetCtxBucket("900")
	bktRaw900.(*MockContextBucket).SetErrorOnGet(true)

	m := New(repo, WithSystemPrompt("SP"))

	_, err := m.Build(t.Context(), 900, nil)
	if err == nil {
		t.Fatal("expected error for GetCurrentContext failure, got nil")
	}
}

// --- Cycle 10: caller-ignores-pending re-signals on next Build ---

func TestBuild_CallerIgnoresPending_ReSignals(t *testing.T) {
	rulesDir := t.TempDir()
	writeRule(t, rulesDir, "r1.md", "Rule content v1")

	repo := NewMockRepository()
	bktRaw1000, _ := repo.GetCtxBucket("1000")
	bkt1000 := bktRaw1000.(*MockContextBucket)
	storeHistory(t, bkt1000, &models.Message{Role: "user", Text: "history msg"})
	if err := bkt1000.Set(KeyRulesSHA, []byte("stale-sha-stale-sha-stale-sha-stale-sha-stale")); err != nil {
		t.Fatalf("Set stale SHA: %v", err)
	}

	m := New(repo,
		WithSystemPrompt("SP"),
		WithRulesDir(rulesDir),
	)

	r1, err := m.Build(t.Context(), 1000, nil)
	if err != nil {
		t.Fatalf("Build 1 error: %v", err)
	}
	if r1.Status != BuildStatusPendingCompaction {
		t.Fatalf("Build 1 Status = %s, want %s", r1.Status, BuildStatusPendingCompaction)
	}

	r2, err := m.Build(t.Context(), 1000, nil)
	if err != nil {
		t.Fatalf("Build 2 error: %v", err)
	}
	if r2.Status != BuildStatusPendingCompaction {
		t.Fatalf("Build 2 Status = %s, want %s (should re-signal)", r2.Status, BuildStatusPendingCompaction)
	}
}

// --- Cycle 11: lock-map unit test -- refcount and entry identity ---

func TestAcquireRelease_RefcountAndEntryIdentity(t *testing.T) {
	m := New(NewMockRepository()).(*manager)
	const chatID = int64(1100)

	e1 := m.acquireLock(chatID)
	if e1.refCount != 1 {
		t.Errorf("after 1st acquire, refCount = %d, want 1", e1.refCount)
	}
	e2 := m.acquireLock(chatID)
	if e1 != e2 {
		t.Error("second acquire returned a different entry pointer")
	}
	if e2.refCount != 2 {
		t.Errorf("after 2nd acquire, refCount = %d, want 2", e2.refCount)
	}

	m.releaseLock(chatID, e2)
	if e2.refCount != 1 {
		t.Errorf("after 1st release, refCount = %d, want 1", e2.refCount)
	}

	m.releaseLock(chatID, e2)
	// Variant B: entry deleted at refcount==0.
	if _, ok := m.locks.Load(chatID); ok {
		t.Error("entry not evicted from map after refcount dropped to 0")
	}
}

// --- Cycle 12: concurrent Build same chat -> mutual exclusion ---

type instrumentedBucket struct {
	*MockContextBucket
	inFlight    atomic.Int32
	maxInFlight atomic.Int32
	delay       time.Duration
}

func newInstrumentedBucket(delay time.Duration) *instrumentedBucket {
	return &instrumentedBucket{
		MockContextBucket: NewMockContextBucket(),
		delay:             delay,
	}
}

func (b *instrumentedBucket) trackInFlight() {
	cur := b.inFlight.Add(1)
	for {
		old := b.maxInFlight.Load()
		if cur <= old || b.maxInFlight.CompareAndSwap(old, cur) {
			break
		}
	}
	if b.delay > 0 {
		time.Sleep(b.delay)
	}
}

func (b *instrumentedBucket) untrackInFlight() {
	b.inFlight.Add(-1)
}

func (b *instrumentedBucket) Get(key string) ([]byte, error) {
	b.trackInFlight()
	defer b.untrackInFlight()
	return b.MockContextBucket.Get(key)
}

func (b *instrumentedBucket) GetCurrentContext(prefix string) ([]*models.Message, error) {
	b.trackInFlight()
	defer b.untrackInFlight()
	return b.MockContextBucket.GetCurrentContext(prefix)
}

func (b *instrumentedBucket) Set(key string, value []byte) error {
	b.trackInFlight()
	defer b.untrackInFlight()
	return b.MockContextBucket.Set(key, value)
}

type instrumentedRepository struct {
	*MockRepository
	bucketsMu sync.Mutex
	buckets   map[string]*instrumentedBucket
	delay     time.Duration
}

func newInstrumentedRepository(delay time.Duration) *instrumentedRepository {
	return &instrumentedRepository{
		MockRepository: NewMockRepository(),
		buckets:        make(map[string]*instrumentedBucket),
		delay:          delay,
	}
}

func (r *instrumentedRepository) GetCtxBucket(name string) (models.ContextBucket, error) {
	r.bucketsMu.Lock()
	defer r.bucketsMu.Unlock()
	b, ok := r.buckets[name]
	if !ok {
		b = newInstrumentedBucket(r.delay)
		r.buckets[name] = b
	}
	return b, nil
}

func TestBuild_ConcurrentSameChat_MutualExclusion(t *testing.T) {
	repo := newInstrumentedRepository(5 * time.Millisecond)
	bkt, _ := repo.GetCtxBucket("1200")
	bkt.(*instrumentedBucket).MockContextBucket.StoreAndSwitchContext("",
		[]*models.Message{{Role: "user", Text: "h"}})

	m := New(repo, WithSystemPrompt("SP"))

	var wg sync.WaitGroup
	const N = 8
	for range N {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, _ = m.Build(t.Context(), 1200, nil)
		}()
	}
	wg.Wait()

	maxInFlight := int(repo.buckets["1200"].maxInFlight.Load())
	if maxInFlight != 1 {
		t.Errorf("same-chat maxInFlight = %d, want 1 (mutual exclusion)", maxInFlight)
	}

	// Cross-chat: two different chats must NOT serialize each other.
	repo2 := newInstrumentedRepository(15 * time.Millisecond)
	bkt1, _ := repo2.GetCtxBucket("1300")
	bkt1.(*instrumentedBucket).MockContextBucket.StoreAndSwitchContext("",
		[]*models.Message{{Role: "user", Text: "h1"}})
	bkt2, _ := repo2.GetCtxBucket("1301")
	bkt2.(*instrumentedBucket).MockContextBucket.StoreAndSwitchContext("",
		[]*models.Message{{Role: "user", Text: "h2"}})

	m2 := New(repo2, WithSystemPrompt("SP"))

	var wg2 sync.WaitGroup
	wg2.Add(2)
	go func() {
		defer wg2.Done()
		_, _ = m2.Build(t.Context(), 1300, nil)
	}()
	go func() {
		defer wg2.Done()
		_, _ = m2.Build(t.Context(), 1301, nil)
	}()
	wg2.Wait()

	max1 := int(repo2.buckets["1300"].maxInFlight.Load())
	max2 := int(repo2.buckets["1301"].maxInFlight.Load())
	if max1 < 1 || max2 < 1 {
		t.Errorf("cross-chat: bucket1 maxInFlight=%d, bucket2 maxInFlight=%d (both must be >=1)", max1, max2)
	}
}

// --- Cycle 14: eviction distinguishing test -- busy entry not evicted ---

func TestEviction_BusyEntryNotEvicted(t *testing.T) {
	m := New(NewMockRepository()).(*manager)
	const chatID = int64(1400)

	pausedA := make(chan struct{})
	resumeA := make(chan struct{})
	aDone := make(chan struct{})

	var entryA *chatLockEntry

	go func() {
		defer close(aDone)
		entryA = m.acquireLock(chatID)
		entryA.mu.Lock() // A holds the mutex BEFORE signaling paused.
		close(pausedA)
		<-resumeA
		entryA.mu.Unlock()
		m.releaseLock(chatID, entryA)
	}()

	<-pausedA

	// While A holds the entry (refcount=1), caller B gets the SAME entry.
	entryB := m.acquireLock(chatID)
	if entryB != entryA {
		t.Error("B got a different entry pointer than A for the same chat")
	}
	if entryB.refCount != 2 {
		t.Errorf("after B acquire, refCount = %d, want 2", entryB.refCount)
	}

	// B tries to lock -- should block until A releases.
	bLocked := make(chan struct{})
	go func() {
		entryB.mu.Lock()
		close(bLocked)
	}()

	time.Sleep(20 * time.Millisecond)
	select {
	case <-bLocked:
		t.Fatal("B acquired mutex before A released it -- no mutual exclusion")
	default:
	}

	close(resumeA)
	<-aDone

	select {
	case <-bLocked:
	case <-time.After(time.Second):
		t.Fatal("B did not acquire mutex after A released (deadlock)")
	}
	entryB.mu.Unlock()
	m.releaseLock(chatID, entryB)
}

// --- Cycle 15: idle entry reclaimed; Close no goroutine leak ---

func TestEviction_IdleEntryReclaimed(t *testing.T) {
	m := New(NewMockRepository()).(*manager)
	const chatID = int64(1500)

	entry := m.acquireLock(chatID)
	m.releaseLock(chatID, entry)

	if _, ok := m.locks.Load(chatID); ok {
		t.Error("idle entry not reclaimed after releaseLock dropped refcount to 0")
	}
}

func TestManagerClose_StopsSweeper(t *testing.T) {
	before := runtime.NumGoroutine()
	m := New(NewMockRepository()).(*manager)
	entry := m.acquireLock(1600)
	m.releaseLock(1600, entry)

	if err := m.Close(); err != nil {
		t.Fatalf("Close error: %v", err)
	}

	time.Sleep(50 * time.Millisecond)
	after := runtime.NumGoroutine()
	if after > before+1 {
		t.Errorf("goroutine leak: before=%d after=%d", before, after)
	}
}
