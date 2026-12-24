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
	"github.com/hornwind/tg-harness/pkg/langchaingo/llms"
	"go.uber.org/zap/zaptest/observer"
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

// seedMerkleEnvelope computes a valid envelope for the given static context
// components (toolCatalog empty: the managers under test set none) and stores
// it under KeyMerkleTree, simulating a prior Build's seed write.
func seedMerkleEnvelope(t *testing.T, bkt *MockContextBucket, systemPrompt, agentReminder, skillsReminder string, rules []Rule) {
	t.Helper()
	root, leaves, err := computeContextMerkle(systemPrompt, agentReminder, skillsReminder, rules, "")
	if err != nil {
		t.Fatalf("computeContextMerkle: %v", err)
	}
	envelope, err := encodeMerkleEnvelope(root, leaves)
	if err != nil {
		t.Fatalf("encodeMerkleEnvelope: %v", err)
	}
	if err := bkt.Set(KeyMerkleTree, envelope); err != nil {
		t.Fatalf("Set KeyMerkleTree: %v", err)
	}
}

// logTriggerField extracts the first "trigger" field value from observed logs.
func logTriggerField(obs *observer.ObservedLogs) (string, bool) {
	for _, entry := range obs.All() {
		for _, field := range entry.Context {
			if field.Key == "trigger" {
				return field.String, true
			}
		}
	}
	return "", false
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

	dialog := []models.Message{
		{Role: "user", Text: "example user line"},
		{Role: "assistant", Text: "example assistant line"},
	}

	m := New(repo,
		WithSystemPrompt("SP"),
		WithCharacterName("bot"),
		WithExampleDialogue(dialog),
		WithRulesDir(rulesDir),
		WithPersistedSkillsContent(map[string]string{
			"think": "Think before you act.",
		}),
	)

	result, err := m.Build(t.Context(), 100)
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
	// Rules precede the loaded skill in the assembled static context prefix;
	// both come after the system prompt and before dialog and history.
	if idxSP >= idxAlpha || idxAlpha >= idxBeta || idxBeta >= idxSkill || idxSkill >= idxDialogue || idxDialogue >= idxHistory {
		t.Errorf("ordering mismatch:\n  sp=%d\n  skill=%d\n  alpha=%d\n  beta=%d\n  dialog=%d\n  history=%d",
			idxSP, idxSkill, idxAlpha, idxBeta, idxDialogue, idxHistory)
	}
}

// --- Merkle gate: seed case (no stored envelope, empty history) ---

func TestBuild_SeedCase_WritesBaseline(t *testing.T) {
	repo := NewMockRepository()
	m := New(repo,
		WithSystemPrompt("SP"),
		WithCharacterName("bot"),
		WithEnableMerkleCompaction(true),
	)

	result, err := m.Build(t.Context(), 300)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusReady)
	}

	bktRaw300, _ := repo.GetCtxBucket("300")
	bkt300 := bktRaw300.(*MockContextBucket)
	envelopeBytes, err := bkt300.Get(KeyMerkleTree)
	if err != nil {
		t.Fatalf("KeyMerkleTree not found after seed Build: %v", err)
	}
	if len(envelopeBytes) == 0 {
		t.Fatal("KeyMerkleTree is empty after seed Build")
	}

	v, root, _, decodeErr := decodeMerkleEnvelope(envelopeBytes)
	if decodeErr != nil {
		t.Fatalf("stored envelope does not decode: %v", decodeErr)
	}
	if v != merkleEnvelopeVersionCurrent {
		t.Errorf("envelope version = %d, want %d", v, merkleEnvelopeVersionCurrent)
	}
	if len(root) == 0 {
		t.Error("envelope root is empty")
	}
}

// --- Merkle gate: changed static context with non-empty history ---

func TestBuild_Changed_ReturnsPendingCompaction(t *testing.T) {
	rulesDir := t.TempDir()
	writeRule(t, rulesDir, "r1.md", "Initial rule")

	repo := NewMockRepository()
	bktRaw400, _ := repo.GetCtxBucket("400")
	bkt400 := bktRaw400.(*MockContextBucket)
	storeHistory(t, bkt400, &models.Message{Role: "user", Text: "some history"})

	// Seed a baseline with a different system prompt so detection finds a change.
	seedMerkleEnvelope(t, bkt400, "OLD-SYSTEM-PROMPT", "", "", nil)

	m := New(repo,
		WithSystemPrompt("SP"),
		WithRulesDir(rulesDir),
		WithEnableMerkleCompaction(true),
	)

	result, err := m.Build(t.Context(), 400)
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
	if len(plan.MerkleEnvelope) == 0 {
		t.Error("plan.MerkleEnvelope is empty/nil -- must carry the new envelope")
	}
}

// --- Merkle gate: empty history seeds baseline, no compaction ---

func TestBuild_EmptyHistory_SeedsNoCompaction(t *testing.T) {
	rulesDir := t.TempDir()
	writeRule(t, rulesDir, "r1.md", "Changed rule content")

	repo := NewMockRepository()
	bktRaw500, _ := repo.GetCtxBucket("500")
	bkt500 := bktRaw500.(*MockContextBucket)

	m := New(repo,
		WithSystemPrompt("SP"),
		WithRulesDir(rulesDir),
		WithEnableMerkleCompaction(true),
	)

	result, err := m.Build(t.Context(), 500)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s (empty history seeds, no compaction)", result.Status, BuildStatusReady)
	}

	envelopeBytes, err := bkt500.Get(KeyMerkleTree)
	if err != nil {
		t.Fatalf("KeyMerkleTree not written after seed: %v", err)
	}
	if len(envelopeBytes) == 0 {
		t.Error("KeyMerkleTree is empty after seed Build")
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

	result, err := m.Build(t.Context(), 600)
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

	_, err := m.Build(t.Context(), 700)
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

	_, err := m.Build(t.Context(), 800)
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

	_, err := m.Build(t.Context(), 900)
	if err == nil {
		t.Fatal("expected error for GetCurrentContext failure, got nil")
	}
}

// --- Merkle gate: caller-ignores-pending re-signals on next Build ---

func TestBuild_CallerIgnoresPending_ReSignals(t *testing.T) {
	rulesDir := t.TempDir()
	writeRule(t, rulesDir, "r1.md", "Rule content v1")

	repo := NewMockRepository()
	bktRaw1000, _ := repo.GetCtxBucket("1000")
	bkt1000 := bktRaw1000.(*MockContextBucket)
	storeHistory(t, bkt1000, &models.Message{Role: "user", Text: "history msg"})

	// Seed a stale envelope with a different system prompt.
	seedMerkleEnvelope(t, bkt1000, "OLD-SP", "", "", nil)

	m := New(repo,
		WithSystemPrompt("SP"),
		WithRulesDir(rulesDir),
		WithEnableMerkleCompaction(true),
	)

	r1, err := m.Build(t.Context(), 1000)
	if err != nil {
		t.Fatalf("Build 1 error: %v", err)
	}
	if r1.Status != BuildStatusPendingCompaction {
		t.Fatalf("Build 1 Status = %s, want %s", r1.Status, BuildStatusPendingCompaction)
	}

	r2, err := m.Build(t.Context(), 1000)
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

func (b *instrumentedBucket) ReadCompactionState(keys []string) ([]*models.Message, map[string][]byte, string, error) {
	b.trackInFlight()
	defer b.untrackInFlight()
	return b.MockContextBucket.ReadCompactionState(keys)
}

func (b *instrumentedBucket) CommitCompactionState(expected []*models.Message, expectedValues map[string][]byte, revision string, tail []*models.Message, updates map[string][]byte) error {
	b.trackInFlight()
	defer b.untrackInFlight()
	return b.MockContextBucket.CommitCompactionState(expected, expectedValues, revision, tail, updates)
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
	if err := bkt.(*instrumentedBucket).StoreAndSwitchContext("",
		[]*models.Message{{Role: "user", Text: "h"}}); err != nil {
		t.Fatalf("seed history: %v", err)
	}

	m := New(repo, WithSystemPrompt("SP"))

	var wg sync.WaitGroup
	const N = 8
	for range N {
		wg.Add(1)
		go func() {
			defer wg.Done()
			_, _ = m.Build(t.Context(), 1200)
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
	if err := bkt1.(*instrumentedBucket).StoreAndSwitchContext("",
		[]*models.Message{{Role: "user", Text: "h1"}}); err != nil {
		t.Fatalf("seed first chat history: %v", err)
	}
	bkt2, _ := repo2.GetCtxBucket("1301")
	if err := bkt2.(*instrumentedBucket).StoreAndSwitchContext("",
		[]*models.Message{{Role: "user", Text: "h2"}}); err != nil {
		t.Fatalf("seed second chat history: %v", err)
	}

	m2 := New(repo2, WithSystemPrompt("SP"))

	var wg2 sync.WaitGroup
	wg2.Add(2)
	go func() {
		defer wg2.Done()
		_, _ = m2.Build(t.Context(), 1300)
	}()
	go func() {
		defer wg2.Done()
		_, _ = m2.Build(t.Context(), 1301)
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

// flattenMessages concatenates all message text parts into a single string
// with a separator, so ordering can be checked via strings.Index on the blob.
// This is robust to whether the conversion pipeline collapses consecutive
// system messages or keeps them separate.
func flattenMessages(msgs []llms.MessageContent) string {
	var sb strings.Builder
	for _, mc := range msgs {
		fmt.Fprintf(&sb, "%s\n---\n", msgContentToText(mc))
	}
	return sb.String()
}

// TestBuild_Ordering_FR1 asserts the full assembly order when every optional
// section is non-empty: system prompt, rules (file-name order), available
// agents, skills reminder, loaded skills (alphabetical by name), pinned
// memory, context summary, example dialog, history.
func TestBuild_Ordering_FR1(t *testing.T) {
	rulesDir := t.TempDir()
	writeRule(t, rulesDir, "alpha.md", "Rule alpha content")
	writeRule(t, rulesDir, "beta.md", "Rule beta content")

	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("100")
	bkt := bktRaw.(*MockContextBucket)
	if err := bkt.Set(KeyPinnedMemory, []byte("PINNED-BODY")); err != nil {
		t.Fatalf("set pinned: %v", err)
	}
	if err := bkt.Set(KeyCompactedContext, []byte("COMPACTED-BODY")); err != nil {
		t.Fatalf("set compacted: %v", err)
	}
	storeHistory(t, bkt, &models.Message{Role: "user", Text: "HISTORY-MARKER"})

	dialog := []models.Message{
		{Role: "user", Text: "EXAMPLE-DIALOG-MARKER"},
	}

	m := New(repo,
		WithSystemPrompt("BASE-SYSTEM-PROMPT"),
		WithCharacterName("bot"),
		WithExampleDialogue(dialog),
		WithRulesDir(rulesDir),
		WithPersistedSkillsContent(map[string]string{
			"zeta":  "SKILL-ZETA-BODY",
			"alpha": "SKILL-ALPHA-BODY",
		}),
		WithAvailableAgents("AGENTS-LIST-MARKER"),
		WithSkillsReminder("<system-reminder>SKILLS-REMINDER-MARKER</system-reminder>"),
	)

	result, err := m.Build(t.Context(), 100)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusReady)
	}

	flat := flattenMessages(result.Messages)

	order := []struct {
		label  string
		marker string
	}{
		{"system prompt", "BASE-SYSTEM-PROMPT"},
		{"rule alpha", "Rule alpha content"},
		{"rule beta", "Rule beta content"},
		{"available agents", "AGENTS-LIST-MARKER"},
		{"skills reminder", "SKILLS-REMINDER-MARKER"},
		{"skill alpha", "SKILL-ALPHA-BODY"},
		{"skill zeta", "SKILL-ZETA-BODY"},
		{"pinned memory", "PINNED-BODY"},
		{"compacted context", "COMPACTED-BODY"},
		{"example dialog", "EXAMPLE-DIALOG-MARKER"},
		{"history", "HISTORY-MARKER"},
	}

	positions := make([]int, len(order))
	for i, item := range order {
		idx := strings.Index(flat, item.marker)
		if idx < 0 {
			t.Fatalf("missing %s (marker %q) in output:\n%s", item.label, item.marker, flat)
		}
		positions[i] = idx
	}

	for i := 1; i < len(positions); i++ {
		if positions[i-1] >= positions[i] {
			t.Fatalf("%s (%d) must precede %s (%d):\n%s",
				order[i-1].label, positions[i-1], order[i].label, positions[i], flat)
		}
	}
}

// TestBuild_SkillsBeforeHistory locks in the headline behavior change: at
// least one loaded_skill message must precede the first history message.
// Skill content is part of the assembled static context prefix.
func TestBuild_SkillsBeforeHistory(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("1700")
	bkt := bktRaw.(*MockContextBucket)
	storeHistory(t, bkt, &models.Message{Role: "user", Text: "HISTORY-MARKER"})

	m := New(repo,
		WithSystemPrompt("SP"),
		WithPersistedSkillsContent(map[string]string{
			"alpha": "SKILL-BODY",
		}),
	)

	result, err := m.Build(t.Context(), 1700)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusReady)
	}

	flat := flattenMessages(result.Messages)

	idxSkill := strings.Index(flat, "SKILL-BODY")
	idxHistory := strings.Index(flat, "HISTORY-MARKER")
	if idxSkill < 0 {
		t.Fatal("skill body not found in output")
	}
	if idxHistory < 0 {
		t.Fatal("history marker not found in output")
	}
	if idxSkill >= idxHistory {
		t.Errorf("skill must precede history: skill=%d history=%d", idxSkill, idxHistory)
	}
}

// TestBuild_SkillAlphabetical asserts that out-of-order map keys are emitted
// in alphabetical order by name. Go map iteration is non-deterministic, so
// the test runs Build many times to amplify any non-deterministic sort bug.
// A single-iteration test could pass by luck.
func TestBuild_SkillAlphabetical(t *testing.T) {
	repo := NewMockRepository()
	m := New(repo,
		WithSystemPrompt("SP"),
		WithPersistedSkillsContent(map[string]string{
			"zeta":  "SKILL-ZETA",
			"alpha": "SKILL-ALPHA",
			"mike":  "SKILL-MIKE",
		}),
	)

	const iterations = 20
	for i := range iterations {
		result, err := m.Build(t.Context(), 1800)
		if err != nil {
			t.Fatalf("iter %d: Build error: %v", i, err)
		}
		if result.Status != BuildStatusReady {
			t.Fatalf("iter %d: Status = %s, want %s", i, result.Status, BuildStatusReady)
		}

		flat := flattenMessages(result.Messages)

		idxAlpha := strings.Index(flat, "SKILL-ALPHA")
		idxMike := strings.Index(flat, "SKILL-MIKE")
		idxZeta := strings.Index(flat, "SKILL-ZETA")
		if idxAlpha < 0 || idxMike < 0 || idxZeta < 0 {
			t.Fatalf("iter %d: missing skill marker(s): alpha=%d mike=%d zeta=%d",
				i, idxAlpha, idxMike, idxZeta)
		}
		if idxAlpha >= idxMike || idxMike >= idxZeta {
			t.Fatalf("iter %d: skills not alphabetical: alpha=%d mike=%d zeta=%d",
				i, idxAlpha, idxMike, idxZeta)
		}
	}
}

// TestBuild_EmptySectionSkipping locks in that when each optional section is
// individually empty, no message and no stray wrapper tag is emitted for it.
// Each subtest toggles exactly one section empty while leaving the others
// populated, then asserts the empty section's wrapper tag (or marker text)
// does not appear in the flattened output.
func TestBuild_EmptySectionSkipping(t *testing.T) {
	rulesDir := t.TempDir()
	writeRule(t, rulesDir, "alpha.md", "Rule alpha content")

	dialog := []models.Message{{Role: "user", Text: "EXAMPLE-DIALOG"}}
	skills := map[string]string{"alpha": "SKILL-BODY"}

	seedAll := func(repo *MockRepository, chatID string) {
		bktRaw, _ := repo.GetCtxBucket(chatID)
		bkt := bktRaw.(*MockContextBucket)
		storeHistory(t, bkt, &models.Message{Role: "user", Text: "HISTORY-MARKER"})
		if err := bkt.Set(KeyPinnedMemory, []byte("PINNED-BODY")); err != nil {
			t.Fatalf("set pinned: %v", err)
		}
		if err := bkt.Set(KeyCompactedContext, []byte("COMPACTED-BODY")); err != nil {
			t.Fatalf("set compacted: %v", err)
		}
	}

	buildReady := func(t *testing.T, m Manager, chatID int64) string {
		t.Helper()
		result, err := m.Build(t.Context(), chatID)
		if err != nil {
			t.Fatalf("Build error: %v", err)
		}
		if result.Status != BuildStatusReady {
			t.Fatalf("Status = %s, want %s", result.Status, BuildStatusReady)
		}
		return flattenMessages(result.Messages)
	}

	t.Run("empty_pinned_memory", func(t *testing.T) {
		repo := NewMockRepository()
		bktRaw, _ := repo.GetCtxBucket("2000")
		bkt := bktRaw.(*MockContextBucket)
		storeHistory(t, bkt, &models.Message{Role: "user", Text: "HISTORY-MARKER"})
		if err := bkt.Set(KeyCompactedContext, []byte("COMPACTED-BODY")); err != nil {
			t.Fatalf("set compacted: %v", err)
		}
		m := New(repo,
			WithSystemPrompt("SP"),
			WithRulesDir(rulesDir),
			WithExampleDialogue(dialog),
			WithPersistedSkillsContent(skills),
			WithAvailableAgents("AGENTS-MARKER"),
			WithSkillsReminder("<system-reminder>SKILLS-REMINDER</system-reminder>"),
		)
		flat := buildReady(t, m, 2000)
		if strings.Contains(flat, "<pinned_memory>") {
			t.Errorf("pinned_memory wrapper leaked when pinned body is empty:\n%s", flat)
		}
	})

	t.Run("empty_compacted_context", func(t *testing.T) {
		repo := NewMockRepository()
		bktRaw, _ := repo.GetCtxBucket("2100")
		bkt := bktRaw.(*MockContextBucket)
		storeHistory(t, bkt, &models.Message{Role: "user", Text: "HISTORY-MARKER"})
		if err := bkt.Set(KeyPinnedMemory, []byte("PINNED-BODY")); err != nil {
			t.Fatalf("set pinned: %v", err)
		}
		m := New(repo,
			WithSystemPrompt("SP"),
			WithRulesDir(rulesDir),
			WithExampleDialogue(dialog),
			WithPersistedSkillsContent(skills),
			WithAvailableAgents("AGENTS-MARKER"),
			WithSkillsReminder("<system-reminder>SKILLS-REMINDER</system-reminder>"),
		)
		flat := buildReady(t, m, 2100)
		if strings.Contains(flat, "<context_summary>") {
			t.Errorf("context_summary wrapper leaked when compacted body is empty:\n%s", flat)
		}
	})

	t.Run("empty_skills_map", func(t *testing.T) {
		repo := NewMockRepository()
		seedAll(repo, "2200")
		m := New(repo,
			WithSystemPrompt("SP"),
			WithRulesDir(rulesDir),
			WithExampleDialogue(dialog),
			WithPersistedSkillsContent(map[string]string{}),
			WithAvailableAgents("AGENTS-MARKER"),
			WithSkillsReminder("<system-reminder>SKILLS-REMINDER</system-reminder>"),
		)
		flat := buildReady(t, m, 2200)
		if strings.Contains(flat, "<loaded_skill") {
			t.Errorf("loaded_skill wrapper leaked when skills map is empty:\n%s", flat)
		}
	})

	t.Run("nil_skills_map", func(t *testing.T) {
		repo := NewMockRepository()
		seedAll(repo, "2300")
		m := New(repo,
			WithSystemPrompt("SP"),
			WithRulesDir(rulesDir),
			WithExampleDialogue(dialog),
			WithAvailableAgents("AGENTS-MARKER"),
			WithSkillsReminder("<system-reminder>SKILLS-REMINDER</system-reminder>"),
		)
		flat := buildReady(t, m, 2300)
		if strings.Contains(flat, "<loaded_skill") {
			t.Errorf("loaded_skill wrapper leaked when skills map is nil:\n%s", flat)
		}
	})

	t.Run("empty_available_agents", func(t *testing.T) {
		repo := NewMockRepository()
		seedAll(repo, "2400")
		m := New(repo,
			WithSystemPrompt("SP"),
			WithRulesDir(rulesDir),
			WithExampleDialogue(dialog),
			WithPersistedSkillsContent(skills),
			WithSkillsReminder("<system-reminder>SKILLS-REMINDER</system-reminder>"),
		)
		flat := buildReady(t, m, 2400)
		if strings.Contains(flat, "<available_agents>") {
			t.Errorf("available_agents wrapper leaked when agents string is empty:\n%s", flat)
		}
	})

	t.Run("empty_skills_reminder", func(t *testing.T) {
		repo := NewMockRepository()
		seedAll(repo, "2500")
		m := New(repo,
			WithSystemPrompt("SP"),
			WithRulesDir(rulesDir),
			WithExampleDialogue(dialog),
			WithPersistedSkillsContent(skills),
			WithAvailableAgents("AGENTS-MARKER"),
		)
		flat := buildReady(t, m, 2500)
		if strings.Contains(flat, "SKILLS-REMINDER") {
			t.Errorf("skills reminder marker leaked when reminder is empty:\n%s", flat)
		}
	})

	t.Run("empty_rules_dir", func(t *testing.T) {
		emptyDir := t.TempDir()
		repo := NewMockRepository()
		seedAll(repo, "2600")
		m := New(repo,
			WithSystemPrompt("SP"),
			WithRulesDir(emptyDir),
			WithExampleDialogue(dialog),
			WithPersistedSkillsContent(skills),
			WithAvailableAgents("AGENTS-MARKER"),
			WithSkillsReminder("<system-reminder>SKILLS-REMINDER</system-reminder>"),
		)
		flat := buildReady(t, m, 2600)
		if strings.Contains(flat, "<rule ") {
			t.Errorf("rule wrapper leaked when rules dir is empty:\n%s", flat)
		}
	})

	t.Run("empty_example_dialog", func(t *testing.T) {
		repo := NewMockRepository()
		seedAll(repo, "2700")
		m := New(repo,
			WithSystemPrompt("SP"),
			WithRulesDir(rulesDir),
			WithExampleDialogue([]models.Message{}),
			WithPersistedSkillsContent(skills),
			WithAvailableAgents("AGENTS-MARKER"),
			WithSkillsReminder("<system-reminder>SKILLS-REMINDER</system-reminder>"),
		)
		flat := buildReady(t, m, 2700)
		if strings.Contains(flat, "EXAMPLE-DIALOG") {
			t.Errorf("example dialog marker leaked when dialog is empty:\n%s", flat)
		}
	})

	t.Run("empty_history", func(t *testing.T) {
		repo := NewMockRepository()
		bktRaw, _ := repo.GetCtxBucket("2800")
		bkt := bktRaw.(*MockContextBucket)
		if err := bkt.Set(KeyPinnedMemory, []byte("PINNED-BODY")); err != nil {
			t.Fatalf("set pinned: %v", err)
		}
		if err := bkt.Set(KeyCompactedContext, []byte("COMPACTED-BODY")); err != nil {
			t.Fatalf("set compacted: %v", err)
		}
		m := New(repo,
			WithSystemPrompt("SP"),
			WithRulesDir(rulesDir),
			WithExampleDialogue(dialog),
			WithPersistedSkillsContent(skills),
			WithAvailableAgents("AGENTS-MARKER"),
			WithSkillsReminder("<system-reminder>SKILLS-REMINDER</system-reminder>"),
		)
		flat := buildReady(t, m, 2800)
		if strings.Contains(flat, "HISTORY-MARKER") {
			t.Errorf("history marker leaked when history is empty:\n%s", flat)
		}
	})
}

// TestBuild_PersistedSkillsContent_EmptyBodySkipped asserts that a skill entry
// whose body is empty string is skipped -- no empty wrapper tag is emitted.
func TestBuild_PersistedSkillsContent_EmptyBodySkipped(t *testing.T) {
	repo := NewMockRepository()
	m := New(repo,
		WithSystemPrompt("SP"),
		WithPersistedSkillsContent(map[string]string{
			"keep": "BODY",
			"skip": "",
		}),
	)

	result, err := m.Build(t.Context(), 2900)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusReady)
	}

	flat := flattenMessages(result.Messages)

	if !strings.Contains(flat, "BODY") {
		t.Errorf("expected kept skill body in output:\n%s", flat)
	}
	if count := strings.Count(flat, "<loaded_skill"); count != 1 {
		t.Errorf("expected exactly one loaded_skill message, got %d:\n%s", count, flat)
	}
}

// TestBuild_IncludesToolNoticeInPlainTurn locks in the history-only notice
// contract: an assistant-role tool notice stored in the main history bucket
// (empty prefix) is visible to an ordinary Build, so a plain private turn can
// decide to retry or tell the user. No reply/mention-specific path is used.
func TestBuild_IncludesToolNoticeInPlainTurn(t *testing.T) {
	const noticeText = "image_generation failed (rate-limited): wait before retrying"

	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("4600")
	bkt := bktRaw.(*MockContextBucket)
	storeHistory(t, bkt,
		&models.Message{Role: "user", Text: "draw a cat"},
		&models.Message{Role: "assistant", Text: noticeText},
	)

	m := New(repo, WithSystemPrompt("SP"))
	result, err := m.Build(t.Context(), 4600)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusReady)
	}

	found := false
	for _, mc := range result.Messages {
		if strings.Contains(msgContentToText(mc), noticeText) {
			found = true
			if mc.Role != llms.ChatMessageTypeAI {
				t.Errorf("tool notice role = %s, want %s", mc.Role, llms.ChatMessageTypeAI)
			}
		}
	}
	if !found {
		t.Fatalf("plain-turn build does not include the tool notice:\n%s", flattenMessages(result.Messages))
	}
}

// TestBuild_NoAddSkillsParameter is a compile-time regression check: Build
// must accept exactly two arguments. The test fails to compile if a third
// parameter is re-added. It also verifies a ready result on a fresh chat.
func TestBuild_NoAddSkillsParameter(t *testing.T) {
	repo := NewMockRepository()
	m := New(repo, WithSystemPrompt("SP"))
	result, err := m.Build(t.Context(), 3000)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusReady)
	}
}

// TestBuild_DedupesStaleSkillsReminderFromHistory locks in the self-healing
// behavior: if the persisted history still holds a stale skills-reminder
// entry (written by the legacy compaction), Build must drop it so the final
// message list contains exactly one copy of the reminder -- the fresh one
// Build itself emits at step 6.6.
//
// Dedup is content-based (Text equality plus Role=="system" for safety), not
// Username-based: Username="system_reminder" is shared with the wiki-index
// message which has different text and must be preserved.
func TestBuild_DedupesStaleSkillsReminderFromHistory(t *testing.T) {
	const reminder = "REMEMBER YOUR SKILLS"

	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("3100")
	bkt := bktRaw.(*MockContextBucket)

	// Persisted chat history contains a stale skills-reminder entry written
	// by the legacy compaction (Role=system, Username=system_reminder), plus
	// a regular user message and a wiki-index message that shares the
	// system_reminder Username but has different text.
	storeHistory(t, bkt,
		&models.Message{
			Role:     "system",
			Username: "system_reminder",
			Text:     reminder,
		},
		&models.Message{Role: "user", Text: "HISTORY-MARKER"},
		&models.Message{
			Role:     "system",
			Username: "system_reminder",
			Text:     "## Wiki Index:\nbody",
		},
	)

	m := New(repo,
		WithSystemPrompt("SP"),
		WithSkillsReminder(reminder),
	)

	result, err := m.Build(t.Context(), 3100)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusReady)
	}

	// Count messages whose text includes the reminder: must be exactly one
	// (the fresh copy Build emits). The stale persisted copy must be dropped.
	count := 0
	for _, mc := range result.Messages {
		if strings.Contains(msgContentToText(mc), reminder) {
			count++
		}
	}
	if count != 1 {
		var flat strings.Builder
		for _, mc := range result.Messages {
			fmt.Fprintf(&flat, "---\n%s\n", msgContentToText(mc))
		}
		t.Fatalf("expected exactly 1 message containing the skills reminder "+
			"(Build's fresh copy); got %d. Dedup must drop the stale persisted "+
			"copy. Full output:\n%s", count, flat.String())
	}

	// The wiki-index message (shares Username=system_reminder but has
	// different text) must survive dedup.
	flat := flattenMessages(result.Messages)
	if !strings.Contains(flat, "## Wiki Index:") {
		t.Errorf("wiki-index message must be preserved by content-based dedup; "+
			"got output:\n%s", flat)
	}
}

// --- Merkle gate: additional integration tests ---

// TestBuild_SeedCase_NonEmptyHistory_NoStoredEnvelope verifies that a non-empty
// history with NO stored envelope triggers a seed (Ready), not compaction.
func TestBuild_SeedCase_NonEmptyHistory_NoStoredEnvelope(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("3200")
	bkt := bktRaw.(*MockContextBucket)
	storeHistory(t, bkt, &models.Message{Role: "user", Text: "history"})

	m := New(repo, WithSystemPrompt("SP"), WithEnableMerkleCompaction(true))
	result, err := m.Build(t.Context(), 3200)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s (seed, not compaction)", result.Status, BuildStatusReady)
	}

	envelopeBytes, err := bkt.Get(KeyMerkleTree)
	if err != nil {
		t.Fatalf("KeyMerkleTree not written: %v", err)
	}
	if len(envelopeBytes) == 0 {
		t.Error("KeyMerkleTree is empty after seed")
	}
}

// TestBuild_Unchanged_ReturnsReady verifies that when the stored envelope
// matches the current static context, Build returns Ready without compaction.
func TestBuild_Unchanged_ReturnsReady(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("3300")
	bkt := bktRaw.(*MockContextBucket)
	storeHistory(t, bkt, &models.Message{Role: "user", Text: "history"})

	m := New(repo,
		WithSystemPrompt("SP"),
		WithAvailableAgents("agents-list"),
		WithSkillsReminder("skills-reminder"),
		WithEnableMerkleCompaction(true),
	)

	// Seed an envelope matching the current options exactly.
	rulesIdx, _ := loadRulesIndex("", nil)
	seedMerkleEnvelope(t, bkt, "SP", "agents-list", "skills-reminder", rulesIdx.Rules)

	result, err := m.Build(t.Context(), 3300)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusReady)
	}
}

// TestBuild_Changed_LogsTrigger verifies that when the system prompt changes,
// the trigger log field is set to "system_prompt".
func TestBuild_Changed_LogsTrigger(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("3400")
	bkt := bktRaw.(*MockContextBucket)
	storeHistory(t, bkt, &models.Message{Role: "user", Text: "history"})

	// Seed an envelope with a different system prompt.
	seedMerkleEnvelope(t, bkt, "OLD-SP", "", "", nil)

	logger, obs := newTestLogger()
	m := New(repo,
		WithSystemPrompt("NEW-SP"),
		WithLogger(logger),
		WithEnableMerkleCompaction(true),
	)

	result, err := m.Build(t.Context(), 3400)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusPendingCompaction {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusPendingCompaction)
	}

	trigger, ok := logTriggerField(obs)
	if !ok {
		t.Fatal("trigger field not found in logs")
	}
	if trigger != "system_prompt" {
		t.Errorf("trigger = %q, want %q", trigger, "system_prompt")
	}
}

// TestBuild_Changed_RulesCulprit verifies that when only rules change, the
// culprit is attributed to "rules".
func TestBuild_Changed_RulesCulprit(t *testing.T) {
	rulesDir := t.TempDir()
	writeRule(t, rulesDir, "r1.md", "v2 rule content")

	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("3500")
	bkt := bktRaw.(*MockContextBucket)
	storeHistory(t, bkt, &models.Message{Role: "user", Text: "history"})

	// Seed an envelope with matching system prompt but no rules.
	seedMerkleEnvelope(t, bkt, "SP", "", "", nil)

	logger, obs := newTestLogger()
	m := New(repo,
		WithSystemPrompt("SP"),
		WithRulesDir(rulesDir),
		WithLogger(logger),
		WithEnableMerkleCompaction(true),
	)

	result, err := m.Build(t.Context(), 3500)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusPendingCompaction {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusPendingCompaction)
	}

	trigger, ok := logTriggerField(obs)
	if !ok {
		t.Fatal("trigger field not found in logs")
	}
	if trigger != "rules" {
		t.Errorf("trigger = %q, want %q", trigger, "rules")
	}
}

// TestBuild_MissingSystemPromptFile_Error verifies that Build returns an error
// mentioning "system prompt" BEFORE the merkle detection runs.
func TestBuild_MissingSystemPromptFile_Error(t *testing.T) {
	repo := NewMockRepository()
	m := New(repo, WithSystemPromptPath("/nonexistent/path/prompt.txt"))

	_, err := m.Build(t.Context(), 3600)
	if err == nil {
		t.Fatal("expected error for missing system prompt file, got nil")
	}
	if !strings.Contains(err.Error(), "system prompt") {
		t.Errorf("error should mention system prompt, got: %v", err)
	}
}

// TestBuild_RulesDirNotAccessible_EmptyRulesLeaf verifies that an inaccessible
// rules directory produces empty rules (not an error) and a warn log.
func TestBuild_RulesDirNotAccessible_EmptyRulesLeaf(t *testing.T) {
	repo := NewMockRepository()
	logger, obs := newTestLogger()
	m := New(repo,
		WithSystemPrompt("SP"),
		WithRulesDir("/nonexistent/rules/dir"),
		WithLogger(logger),
	)

	result, err := m.Build(t.Context(), 3700)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusReady)
	}

	if !hasLogMessage(obs.All(), "rules directory not accessible") {
		t.Error("expected warn log about inaccessible rules directory")
	}
}

// TestBuild_CorruptedStoredEnvelope_Fatal verifies that invalid JSON under
// KeyMerkleTree causes a fatal error propagated from detectContextChange.
func TestBuild_CorruptedStoredEnvelope_Fatal(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("3800")
	bkt := bktRaw.(*MockContextBucket)
	storeHistory(t, bkt, &models.Message{Role: "user", Text: "history"})

	if err := bkt.Set(KeyMerkleTree, []byte("not-valid-json{")); err != nil {
		t.Fatalf("Set corrupt envelope: %v", err)
	}

	m := New(repo, WithSystemPrompt("SP"), WithEnableMerkleCompaction(true))

	_, err := m.Build(t.Context(), 3800)
	if err == nil {
		t.Fatal("expected error for corrupted envelope, got nil")
	}
	if !strings.Contains(err.Error(), "merkle") {
		t.Errorf("error should mention merkle, got: %v", err)
	}
}

// TestBuild_LegacyRulesSHAGate_Removed verifies that the merkle gate writes
// KeyMerkleTree on the seed Build.
func TestBuild_LegacyRulesSHAGate_Removed(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("3900")
	bkt := bktRaw.(*MockContextBucket)

	m := New(repo, WithSystemPrompt("SP"), WithEnableMerkleCompaction(true))
	result, err := m.Build(t.Context(), 3900)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusReady)
	}

	// KeyMerkleTree must be written (seed case).
	if _, err := bkt.Get(KeyMerkleTree); err != nil {
		t.Errorf("KeyMerkleTree not written after seed Build: %v", err)
	}
}

// TestBuild_FlagOff_SkipsDetection verifies that when EnableMerkleCompaction is
// false (the default), Build skips detectContextChange entirely even when a
// stale KeyMerkleTree envelope is seeded and history is non-empty. No
// PendingCompaction is returned and no KeyMerkleTree write occurs.
func TestBuild_FlagOff_SkipsDetection(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("4100")
	bkt := bktRaw.(*MockContextBucket)
	storeHistory(t, bkt, &models.Message{Role: "user", Text: "history"})

	// Seed a stale envelope with a different system prompt. With the flag on
	// this would trigger compaction; with the flag off it must be ignored.
	seedMerkleEnvelope(t, bkt, "OLD-SYSTEM-PROMPT", "", "", nil)
	envelopeBefore, _ := bkt.Get(KeyMerkleTree)

	// Flag is OFF (no WithEnableMerkleCompaction: default is false).
	m := New(repo, WithSystemPrompt("NEW-SP"))

	result, err := m.Build(t.Context(), 4100)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s (flag off skips detection)", result.Status, BuildStatusReady)
	}
	if result.PendingCompaction != nil {
		t.Error("PendingCompaction must be nil when flag is off")
	}

	// KeyMerkleTree must be unchanged (no seed write, no detection read/write).
	envelopeAfter, _ := bkt.Get(KeyMerkleTree)
	if string(envelopeBefore) != string(envelopeAfter) {
		t.Errorf("KeyMerkleTree was modified during Build with flag off: before=%x after=%x", envelopeBefore, envelopeAfter)
	}
}

// TestBuild_FlagOff_CorruptedEnvelope_Ignored verifies that when the flag is
// off, invalid JSON under KeyMerkleTree is never decoded: Build returns Ready
// (no fatal error) and no KeyMerkleTree write occurs. This contrasts with the
// flag-on path where a corrupted envelope is a fatal error.
func TestBuild_FlagOff_CorruptedEnvelope_Ignored(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("4200")
	bkt := bktRaw.(*MockContextBucket)
	storeHistory(t, bkt, &models.Message{Role: "user", Text: "history"})

	corrupted := []byte("not-valid-json{")
	if err := bkt.Set(KeyMerkleTree, corrupted); err != nil {
		t.Fatalf("Set corrupt envelope: %v", err)
	}

	// Flag is OFF (no WithEnableMerkleCompaction: default is false).
	m := New(repo, WithSystemPrompt("SP"))

	result, err := m.Build(t.Context(), 4200)
	if err != nil {
		t.Fatalf("Build error: %v (corrupted envelope must be ignored when flag is off)", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusReady)
	}

	// KeyMerkleTree must be unchanged (no write, no decode attempt).
	after, _ := bkt.Get(KeyMerkleTree)
	if string(after) != string(corrupted) {
		t.Errorf("KeyMerkleTree was modified during Build with flag off: got %q want %q", string(after), string(corrupted))
	}
}

// --- Deferred-tool catalog emission ---

// TestBuildEmitsCatalogBetweenRulesAndDialogue pins the Build position of
// the injected catalog message: after every rule message, before the example
// dialog, verbatim, with the system role.
func TestBuildEmitsCatalogBetweenRulesAndDialogue(t *testing.T) {
	rulesDir := t.TempDir()
	writeRule(t, rulesDir, "a.md", "Rule A body")
	writeRule(t, rulesDir, "b.md", "Rule B body")

	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("300")
	bkt := bktRaw.(*MockContextBucket)
	storeHistory(t, bkt, &models.Message{Role: "user", Text: "hello"})

	dialog := []models.Message{{Role: "user", Text: "example dialog line"}}
	m := New(repo,
		WithSystemPrompt("SP"),
		WithRulesDir(rulesDir),
		WithExampleDialogue(dialog),
		WithForkToolCatalog("CATALOG-MARKER"),
	)

	result, err := m.Build(t.Context(), 300)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s", result.Status, BuildStatusReady)
	}

	idxRule, idxCatalog, idxDialogue, systemRole := -1, -1, -1, llms.ChatMessageType("")
	for i, mc := range result.Messages {
		text := msgContentToText(mc)
		switch {
		case text == "SP":
			systemRole = mc.Role
		case strings.Contains(text, "Rule B body"):
			idxRule = i
		case text == "CATALOG-MARKER":
			idxCatalog = i
			if mc.Role != systemRole {
				t.Errorf("catalog message role = %s, want the system-prompt role %s", mc.Role, systemRole)
			}
		case text == "example dialog line":
			idxDialogue = i
		}
	}
	if idxRule < 0 || idxCatalog < 0 || idxDialogue < 0 {
		t.Fatalf("missing content: rule=%d catalog=%d dialog=%d", idxRule, idxCatalog, idxDialogue)
	}
	if idxRule >= idxCatalog || idxCatalog >= idxDialogue {
		t.Errorf("catalog must sit after rules and before dialog: rule=%d catalog=%d dialog=%d",
			idxRule, idxCatalog, idxDialogue)
	}
}

// TestBuild_Changed_ToolCatalogCulprit verifies that two managers over one
// bucket whose ForkToolCatalog option differs (all other inputs identical)
// produce distinct merkle roots: the first Build seeds the baseline, the
// second returns PendingCompaction with culprit tool_catalog and a plan
// envelope recording the new catalog leaf. Mutation-proof: if the
// tool_catalog leaf were dropped from computation, both managers would
// compute identical roots and the second Build would stay Ready.
func TestBuild_Changed_ToolCatalogCulprit(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("4400")
	bkt := bktRaw.(*MockContextBucket)
	storeHistory(t, bkt, &models.Message{Role: "user", Text: "history"})

	const systemPrompt = "SP"
	const catalogA = "CATALOG-A"
	const catalogB = "CATALOG-B"

	seedManager := New(repo,
		WithSystemPrompt(systemPrompt),
		WithEnableMerkleCompaction(true),
		WithForkToolCatalog(catalogA),
	)
	seedRes, err := seedManager.Build(t.Context(), 4400)
	if err != nil {
		t.Fatalf("seed Build error: %v", err)
	}
	if seedRes.Status != BuildStatusReady {
		t.Fatalf("seed Build Status = %s, want %s (first Build seeds the baseline)",
			seedRes.Status, BuildStatusReady)
	}
	seeded, err := bkt.Get(KeyMerkleTree)
	if err != nil || len(seeded) == 0 {
		t.Fatalf("first Build did not seed the merkle baseline: err=%v len=%d", err, len(seeded))
	}

	logger, obs := newTestLogger()
	changedManager := New(repo,
		WithSystemPrompt(systemPrompt),
		WithEnableMerkleCompaction(true),
		WithForkToolCatalog(catalogB),
		WithLogger(logger),
	)
	res, err := changedManager.Build(t.Context(), 4400)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if res.Status != BuildStatusPendingCompaction {
		t.Fatalf("Status = %s, want %s: a catalog change alone must trigger compaction",
			res.Status, BuildStatusPendingCompaction)
	}
	if res.PendingCompaction == nil {
		t.Fatal("PendingCompaction plan is nil")
	}

	trigger, ok := logTriggerField(obs)
	if !ok {
		t.Fatal("trigger field not found in logs")
	}
	if trigger != "tool_catalog" {
		t.Errorf("trigger = %q, want %q", trigger, "tool_catalog")
	}

	plan := res.PendingCompaction
	if len(plan.MerkleEnvelope) == 0 {
		t.Fatal("plan.MerkleEnvelope is empty/nil -- must carry the new envelope")
	}
	v, _, planLeaves, decodeErr := decodeMerkleEnvelope(plan.MerkleEnvelope)
	if decodeErr != nil {
		t.Fatalf("plan envelope does not decode: %v", decodeErr)
	}
	if v != merkleEnvelopeVersionCurrent {
		t.Fatalf("plan envelope version = %d, want %d", v, merkleEnvelopeVersionCurrent)
	}
	_, wantLeaves, computeErr := computeContextMerkle(systemPrompt, "", "", nil, catalogB)
	if computeErr != nil {
		t.Fatalf("computeContextMerkle: %v", computeErr)
	}
	if string(planLeaves["tool_catalog"]) != string(wantLeaves["tool_catalog"]) {
		t.Error("plan envelope tool_catalog leaf does not record the changed catalog")
	}
}

// TestBuild_LegacyV1Envelope_MigratesToV2 verifies the Build-level v1-to-v2
// migration and, through the migrated baseline's tool_catalog leaf, that Build
// feeds the manager's ForkToolCatalog option string into detection. The stored
// fixture is a hand-crafted legacy envelope literal (four leaves; its contents
// are never parsed) seeded with non-empty history. Build must return Ready
// (re-baseline, no compaction) and persist a current-version envelope whose
// tool_catalog leaf hashes the manager's actual catalog string, not a
// placeholder: under an empty-string detection input the leaf would hash ""
// and this assertion fails.
func TestBuild_LegacyV1Envelope_MigratesToV2(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("4300")
	bkt := bktRaw.(*MockContextBucket)
	storeHistory(t, bkt, &models.Message{Role: "user", Text: "history"})

	legacyEnvelope := []byte(`{"v":1,"root":"0000000000000000000000000000000000000000000000000000000000000000","leaves":{"system_prompt":"0000000000000000000000000000000000000000000000000000000000000000","agent_reminder":"0000000000000000000000000000000000000000000000000000000000000000","skills_reminder":"0000000000000000000000000000000000000000000000000000000000000000","rules":"0000000000000000000000000000000000000000000000000000000000000000"}}`)
	if err := bkt.Set(KeyMerkleTree, legacyEnvelope); err != nil {
		t.Fatalf("seed legacy envelope: %v", err)
	}

	const catalog = "CATALOG-MARKER"
	m := New(repo,
		WithSystemPrompt("SP"),
		WithEnableMerkleCompaction(true),
		WithForkToolCatalog(catalog),
	)

	result, err := m.Build(t.Context(), 4300)
	if err != nil {
		t.Fatalf("Build error: %v", err)
	}
	if result.Status != BuildStatusReady {
		t.Fatalf("Status = %s, want %s: a legacy envelope re-baselines without compaction",
			result.Status, BuildStatusReady)
	}

	stored, err := bkt.Get(KeyMerkleTree)
	if err != nil {
		t.Fatalf("read stored envelope after Build: %v", err)
	}
	v, _, storedLeaves, decodeErr := decodeMerkleEnvelope(stored)
	if decodeErr != nil {
		t.Fatalf("stored envelope does not decode: %v", decodeErr)
	}
	if v != merkleEnvelopeVersionCurrent {
		t.Fatalf("stored envelope version = %d, want %d after migration", v, merkleEnvelopeVersionCurrent)
	}
	if len(storedLeaves) != len(leafNames) {
		t.Fatalf("stored envelope carries %d leaves, want %d", len(storedLeaves), len(leafNames))
	}

	_, wantLeaves, computeErr := computeContextMerkle("SP", "", "", nil, catalog)
	if computeErr != nil {
		t.Fatalf("computeContextMerkle: %v", computeErr)
	}
	if string(storedLeaves["tool_catalog"]) != string(wantLeaves["tool_catalog"]) {
		t.Error("migrated tool_catalog leaf does not hash the manager's ForkToolCatalog option string")
	}
}
