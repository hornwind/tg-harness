package ctxbuild

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"sync/atomic"
	"testing"

	"github.com/hornwind/tg-harness/internal/models"
)

// =============================================================================
// Compaction tests -- PrepareCompaction, CommitCompaction,
// CompactContextWithPinnedMemory. Covers the read-only split,
// finalization with a caller-produced summary and side effects,
// and setting pinned memory / returning a plan (LLM-free).
// =============================================================================

// --- Local test helpers ---

// newCompactionManager builds a manager backed by the given repo with the
// supplied options (applied via the functional-option pattern). Returns the
// concrete *manager so tests can reach unexported fields if needed.
func newCompactionManager(repo models.Repository, opts ...Option) *manager {
	all := append([]Option{WithSystemPrompt("SP")}, opts...)
	return New(repo, all...).(*manager)
}

func storeNHistory(t *testing.T, bkt *MockContextBucket, n int) {
	t.Helper()
	msgs := make([]*models.Message, 0, n)
	for i := range n {
		msgs = append(msgs, &models.Message{
			Role: "user",
			Text: fmt.Sprintf("%s%s", strings.TrimSpace(string(rune('a'+i%26))), repeatChar('x', i)),
		})
	}
	if err := bkt.StoreAndSwitchContext("", msgs); err != nil {
		t.Fatalf("StoreAndSwitchContext: %v", err)
	}
}

func repeatChar(r rune, n int) string {
	if n <= 0 {
		return "0"
	}
	b := make([]byte, 0, n+1)
	for range n {
		b = append(b, byte(r))
	}
	return string(b)
}

// setCountingBucket wraps MockContextBucket to count Set and
// StoreAndSwitchContext invocations (used by Regression Lock 5b: read-only
// contract for PrepareCompaction).
type setCountingBucket struct {
	*MockContextBucket
	setCount   atomic.Int64
	storeCount atomic.Int64
}

func wrapSetCounting(b *MockContextBucket) *setCountingBucket {
	return &setCountingBucket{MockContextBucket: b}
}

func (s *setCountingBucket) Set(key string, value []byte) error {
	s.setCount.Add(1)
	return s.MockContextBucket.Set(key, value)
}

func (s *setCountingBucket) StoreAndSwitchContext(prefix string, msgs []*models.Message) error {
	s.storeCount.Add(1)
	return s.MockContextBucket.StoreAndSwitchContext(prefix, msgs)
}

// --- Cycle 1: PrepareCompaction basic split math ---

func TestPrepareCompaction_BasicSplitMath(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("1001")
	bkt := bktRaw.(*MockContextBucket)
	storeNHistory(t, bkt, 10) // 10 user messages, no prior compacted_context

	m := newCompactionManager(repo)

	plan, err := m.PrepareCompaction(t.Context(), 1001, 75)
	if err != nil {
		t.Fatalf("PrepareCompaction error: %v", err)
	}
	if plan == nil {
		t.Fatal("plan is nil")
	}
	if plan.ChatID != 1001 {
		t.Errorf("plan.ChatID = %d, want 1001", plan.ChatID)
	}
	if plan.Percentage != 75 {
		t.Errorf("plan.Percentage = %d, want 75", plan.Percentage)
	}
	// 10 * 75 / 100 = 7 in head, 3 in tail.
	if len(plan.Head) != 7 {
		t.Errorf("len(Head) = %d, want 7", len(plan.Head))
	}
	if len(plan.Tail) != 3 {
		t.Errorf("len(Tail) = %d, want 3", len(plan.Tail))
	}
}

// --- Regression Lock 2: PrepareCompaction prepends prior compacted_context ---

func TestPrepareCompaction_PriorCompactedContextPrepended(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("1002")
	bkt := bktRaw.(*MockContextBucket)
	if err := bkt.Set(KeyCompactedContext, []byte("PRIOR_SUMMARY")); err != nil {
		t.Fatalf("Set compacted_context: %v", err)
	}
	// Store 4 history messages.
	storeNHistory(t, bkt, 4)

	m := newCompactionManager(repo)

	plan, err := m.PrepareCompaction(t.Context(), 1002, 50)
	if err != nil {
		t.Fatalf("PrepareCompaction error: %v", err)
	}
	// The synthetic prepend counts as message 0: total = 5, head = 2, tail = 3.
	if len(plan.Head) != 2 {
		t.Errorf("len(Head) = %d, want 2 (includes synthetic compacted_context)", len(plan.Head))
	}
	if plan.Head[0].Role != "user" {
		t.Errorf("first head message Role = %q, want %q", plan.Head[0].Role, "user")
	}
	if plan.Head[0].Text != "PRIOR_SUMMARY" {
		t.Errorf("first head message Text = %q, want %q", plan.Head[0].Text, "PRIOR_SUMMARY")
	}
	if plan.Head[0].Username != "previous_compacted_context" {
		t.Errorf("first head message Username = %q, want %q",
			plan.Head[0].Username, "previous_compacted_context")
	}
}

// --- Cycle 3: PrepareCompaction empty history -> nil Head/Tail ---

func TestPrepareCompaction_EmptyHistory(t *testing.T) {
	repo := NewMockRepository()
	// No history stored; bucket auto-created empty.
	m := newCompactionManager(repo)

	plan, err := m.PrepareCompaction(t.Context(), 1003, 75)
	if err != nil {
		t.Fatalf("PrepareCompaction error: %v", err)
	}
	if plan == nil {
		t.Fatal("plan is nil; want non-nil plan with nil Head/Tail")
	}
	if plan.Head != nil {
		t.Errorf("plan.Head = %v, want nil", plan.Head)
	}
	if plan.Tail != nil {
		t.Errorf("plan.Tail = %v, want nil", plan.Tail)
	}
}

// --- Cycle 4: PrepareCompaction percentage <= 0 -> actionable error ---

func TestPrepareCompaction_PercentageZero_Error(t *testing.T) {
	repo := NewMockRepository()
	m := newCompactionManager(repo)

	_, err := m.PrepareCompaction(t.Context(), 1004, 0)
	if !errors.Is(err, ErrInvalidCompactionPercentage) {
		t.Fatalf("percentage=0: expected ErrInvalidCompactionPercentage, got %v", err)
	}
}

func TestPrepareCompaction_PercentageNegative_Error(t *testing.T) {
	repo := NewMockRepository()
	m := newCompactionManager(repo)

	_, err := m.PrepareCompaction(t.Context(), 1005, -5)
	if !errors.Is(err, ErrInvalidCompactionPercentage) {
		t.Fatalf("percentage=-5: expected ErrInvalidCompactionPercentage, got %v", err)
	}
}

// --- Cycle 5: PrepareCompaction bucket error ---

func TestPrepareCompaction_BucketError(t *testing.T) {
	repo := NewMockRepository()
	repo.SetErrorOnGet(true)
	m := newCompactionManager(repo)

	_, err := m.PrepareCompaction(t.Context(), 1006, 75)
	if err == nil {
		t.Fatal("expected error for bucket failure, got nil")
	}
	if !strings.Contains(err.Error(), "prepare compaction") {
		t.Errorf("error does not name the operation: %v", err)
	}
	if !strings.Contains(err.Error(), "1006") {
		t.Errorf("error does not mention chatID: %v", err)
	}
}

// --- Regression Lock 5b: PrepareCompaction is read-only ---

func TestPrepareCompaction_ReadOnly(t *testing.T) {
	// Inject the counting wrapper via a custom repository so that the wrapper
	// is the bucket actually returned by GetCtxBucket.
	bkt := NewMockContextBucket()
	storeNHistory(t, bkt, 8)
	countingRepo := &singleBucketRepo{bucket: wrapSetCounting(bkt)}

	m := newCompactionManager(countingRepo)

	_, err := m.PrepareCompaction(t.Context(), 1007, 75)
	if err != nil {
		t.Fatalf("PrepareCompaction error: %v", err)
	}

	if got := countingRepo.bucket.setCount.Load(); got != 0 {
		t.Errorf("PrepareCompaction performed Set calls: got %d, want 0 (FR-3 read-only)", got)
	}
	if got := countingRepo.bucket.storeCount.Load(); got != 0 {
		t.Errorf("PrepareCompaction performed StoreAndSwitchContext calls: got %d, want 0 (FR-3 read-only)", got)
	}
}

// singleBucketRepo is a minimal Repository whose GetCtxBucket always returns
// the same pre-built bucket (for tests that need to inject wrappers).
type singleBucketRepo struct {
	bucket *setCountingBucket
}

func (r *singleBucketRepo) CreateBucket(string) error                         { return nil }
func (r *singleBucketRepo) DeleteBucket(string) error                         { return nil }
func (r *singleBucketRepo) InitContextBucket(string) error                    { return nil }
func (r *singleBucketRepo) GetCtxBucket(string) (models.ContextBucket, error) { return r.bucket, nil }
func (r *singleBucketRepo) GetBuckets() ([]string, error)                     { return nil, nil }
func (r *singleBucketRepo) GetTgBuckets() ([]string, error)                   { return nil, nil }
func (r *singleBucketRepo) GetRunBucket(string) (models.RunBucket, error) {
	return NewMockRunBucket(), nil
}
func (r *singleBucketRepo) Close() {}

// --- Cycle 6: CommitCompaction sets compacted_context (even when empty) ---

func TestCommitCompaction_SetsCompactedContext(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("1008")
	bkt := bktRaw.(*MockContextBucket)
	storeNHistory(t, bkt, 6)

	m := newCompactionManager(repo)
	plan, err := m.PrepareCompaction(t.Context(), 1008, 50)
	if err != nil {
		t.Fatalf("PrepareCompaction: %v", err)
	}

	if err := m.CommitCompaction(t.Context(), 1008, "", plan); err != nil {
		t.Fatalf("CommitCompaction with empty summary: %v", err)
	}

	got, err := bkt.Get(KeyCompactedContext)
	if err != nil {
		t.Fatalf("KeyCompactedContext not stored: %v", err)
	}
	if string(got) != "" {
		t.Errorf("KeyCompactedContext = %q, want empty string", string(got))
	}
}

// --- Cycle 7: CommitCompaction StoreAndSwitchContext with tail ---

func TestCommitCompaction_StoreAndSwitchContext(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("1009")
	bkt := bktRaw.(*MockContextBucket)
	storeNHistory(t, bkt, 10)

	m := newCompactionManager(repo)
	plan, err := m.PrepareCompaction(t.Context(), 1009, 70)
	if err != nil {
		t.Fatalf("PrepareCompaction: %v", err)
	}
	wantTailLen := len(plan.Tail)

	if err := m.CommitCompaction(t.Context(), 1009, "summary text", plan); err != nil {
		t.Fatalf("CommitCompaction: %v", err)
	}

	stored, err := bkt.GetCurrentContext("")
	if err != nil {
		t.Fatalf("GetCurrentContext: %v", err)
	}
	if len(stored) != wantTailLen {
		t.Errorf("stored context length = %d, want %d (tail length)", len(stored), wantTailLen)
	}
}

// --- Cycle 7b: CommitCompaction rejects malformed and unbound plans ---

func TestCommitCompaction_RejectsMalformedTail(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("1021")
	bkt := bktRaw.(*MockContextBucket)
	storeNHistory(t, bkt, 4)

	m := newCompactionManager(repo)
	plan, err := m.PrepareCompaction(t.Context(), 1021, 50)
	if err != nil {
		t.Fatalf("PrepareCompaction: %v", err)
	}
	// A caller-supplied tail starting with an orphan tool response is a
	// malformed group and must be rejected, not silently trimmed.
	plan.Tail = append([]*models.Message{{Role: "tool", Text: "orphan tool response"}}, plan.Tail...)

	if err := m.CommitCompaction(t.Context(), 1021, "summary", plan); err == nil {
		t.Fatal("expected malformed tail to be rejected")
	}

	stored, err := bkt.GetCurrentContext("")
	if err != nil {
		t.Fatalf("GetCurrentContext: %v", err)
	}
	if len(stored) != 4 {
		t.Fatalf("stored length = %d, want 4 (unchanged after rejected commit)", len(stored))
	}
	if _, getErr := bkt.Get(KeyCompactedContext); getErr == nil {
		t.Fatal("compacted_context must not be written for a rejected plan")
	}

	unbound := &CompactionPlan{
		ChatID: 1021,
		Tail:   []*models.Message{{Role: "user", Text: "hello"}},
	}
	if err := m.CommitCompaction(t.Context(), 1021, "summary", unbound); err == nil {
		t.Fatal("expected unbound plan to be rejected")
	}
}

// --- Cycle 8: CommitCompaction must NOT persist the skills reminder ---

// TestCommitCompaction_DoesNotPersistSkillsReminder locks in FR-7: the
// skills reminder is injected per-turn by Build (step 6.6) and is obsolete
// to persist. CommitCompaction must not prepend a skills-reminder message
// into the stored history, regardless of whether Options.SkillsReminder is
// set. After commit, no stored message may carry the reminder text.
func TestCommitCompaction_DoesNotPersistSkillsReminder(t *testing.T) {
	const reminder = "REMEMBER YOUR SKILLS"

	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("1010")
	bkt := bktRaw.(*MockContextBucket)
	storeNHistory(t, bkt, 10)

	m := newCompactionManager(repo, WithSkillsReminder(reminder))
	plan, err := m.PrepareCompaction(t.Context(), 1010, 70)
	if err != nil {
		t.Fatalf("PrepareCompaction: %v", err)
	}

	if err := m.CommitCompaction(t.Context(), 1010, "summary", plan); err != nil {
		t.Fatalf("CommitCompaction: %v", err)
	}

	stored, err := bkt.GetCurrentContext("")
	if err != nil {
		t.Fatalf("GetCurrentContext: %v", err)
	}
	if len(stored) == 0 {
		t.Fatal("expected non-empty stored history after compaction, got 0")
	}
	for i, msg := range stored {
		if msg != nil && msg.Text == reminder {
			t.Errorf("stored[%d]: skills reminder must not be persisted, "+
				"but found message with Text=%q (Role=%q, Username=%q)",
				i, msg.Text, msg.Role, msg.Username)
		}
		if msg != nil && msg.Username == "system_reminder" && msg.Text == reminder {
			t.Errorf("stored[%d]: legacy system_reminder skills entry must not "+
				"be written; got Role=%q, Username=%q, Text=%q",
				i, msg.Role, msg.Username, msg.Text)
		}
	}
}

// --- Cycle 10: CommitCompaction resets context_length and clears loaded_skills ---

func TestCommitCompaction_ResetsContextLengthAndClearsSkills(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("1014")
	bkt := bktRaw.(*MockContextBucket)
	storeNHistory(t, bkt, 6)

	m := newCompactionManager(repo)
	plan, err := m.PrepareCompaction(t.Context(), 1014, 50)
	if err != nil {
		t.Fatalf("PrepareCompaction: %v", err)
	}

	if err := m.CommitCompaction(t.Context(), 1014, "summary", plan); err != nil {
		t.Fatalf("CommitCompaction: %v", err)
	}

	lengthBytes, err := bkt.Get(KeyContextLength)
	if err != nil {
		t.Fatalf("KeyContextLength not set: %v", err)
	}
	got, err := decodeContextLength(lengthBytes)
	if err != nil {
		t.Fatalf("decodeContextLength: %v", err)
	}
	if got != 512 {
		t.Errorf("context_length = %d, want 512", got)
	}

	skillsBytes, _ := bkt.Get(KeyLoadedSkills)
	if skillsBytes != nil {
		t.Errorf("KeyLoadedSkills = %v, want nil", skillsBytes)
	}
}

// --- Cycle 11: CommitCompaction archive (head) -- non-fatal on archive error ---

func TestCommitCompaction_ArchiveNonFatal(t *testing.T) {
	archiveDir := t.TempDir()
	// Make the archive directory a read-only file so MkdirAll fails.
	blocker := filepath.Join(archiveDir, "context_1015")
	if err := os.WriteFile(blocker, []byte("x"), 0644); err != nil {
		t.Fatalf("setup: %v", err)
	}

	logger, obs := newTestLogger()
	repo := NewMockRepository()
	m := &manager{
		repo:   repo,
		opts:   defaultOptions(),
		logger: logger,
	}
	m.opts.ArchiveDir = archiveDir

	bktRaw, _ := repo.GetCtxBucket("1015")
	bkt := bktRaw.(*MockContextBucket)
	storeNHistory(t, bkt, 6)

	plan, err := m.PrepareCompaction(t.Context(), 1015, 50)
	if err != nil {
		t.Fatalf("PrepareCompaction: %v", err)
	}

	if err := m.CommitCompaction(t.Context(), 1015, "summary", plan); err != nil {
		t.Fatalf("CommitCompaction must not return archive errors: %v", err)
	}

	if !hasLogMessage(obs.All(), "failed to create context archive directory") {
		t.Errorf("expected Warn for archive failure; logs: %v", obs.All())
	}

	// Verify the rest of the commit still happened despite archive failure.
	lengthBytes, _ := bkt.Get(KeyContextLength)
	if len(lengthBytes) == 0 {
		t.Error("context_length not reset despite archive failure")
	}
}

// --- Cycle 12: CommitCompaction merkle envelope persistence ---

// merkleFailBucket wraps MockContextBucket and fails Set only for KeyMerkleTree,
// so earlier Set calls (KeyCompactedContext) still succeed. Used to verify the
// envelope write is non-fatal.
type merkleFailBucket struct {
	*MockContextBucket
}

func (b *merkleFailBucket) Set(key string, value []byte) error {
	if key == KeyMerkleTree {
		return fmt.Errorf("injected merkle write failure")
	}
	return b.MockContextBucket.Set(key, value)
}

// commitFailBucket fails the coherent atomic commit, leaving all state intact.
type commitFailBucket struct {
	*MockContextBucket
}

func (b *commitFailBucket) CommitCompactionState(expected []*models.Message, expectedValues map[string][]byte, revision string, tail []*models.Message, updates map[string][]byte) error {
	return fmt.Errorf("injected atomic commit failure")
}

// fixedCtxRepo returns a single pre-built bucket from every GetCtxBucket call.
// It embeds MockRepository so the other Repository methods are inherited.
type fixedCtxRepo struct {
	*MockRepository
	bucket models.ContextBucket
}

func (r *fixedCtxRepo) GetCtxBucket(string) (models.ContextBucket, error) {
	return r.bucket, nil
}

func TestCommitCompaction_WritesMerkleEnvelope(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("1030")
	bkt := bktRaw.(*MockContextBucket)
	storeNHistory(t, bkt, 6)

	m := newCompactionManager(repo)
	plan, err := m.PrepareCompaction(t.Context(), 1030, 50)
	if err != nil {
		t.Fatalf("PrepareCompaction: %v", err)
	}

	root, leaves, err := computeContextMerkle("SP", "", "", nil, "")
	if err != nil {
		t.Fatalf("computeContextMerkle: %v", err)
	}
	envelope, err := encodeMerkleEnvelope(root, leaves)
	if err != nil {
		t.Fatalf("encodeMerkleEnvelope: %v", err)
	}
	plan.MerkleEnvelope = envelope

	if err := m.CommitCompaction(t.Context(), 1030, "summary", plan); err != nil {
		t.Fatalf("CommitCompaction: %v", err)
	}

	got, err := bkt.Get(KeyMerkleTree)
	if err != nil {
		t.Fatalf("KeyMerkleTree not stored: %v", err)
	}
	if !bytes.Equal(got, envelope) {
		t.Errorf("KeyMerkleTree = %q, want %q", string(got), string(envelope))
	}
}

func TestCommitCompaction_NilEnvelope_PreservesStored(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("1031")
	bkt := bktRaw.(*MockContextBucket)
	storeNHistory(t, bkt, 6)

	existing := []byte("existing-envelope-bytes")
	if err := bkt.Set(KeyMerkleTree, existing); err != nil {
		t.Fatalf("seed KeyMerkleTree: %v", err)
	}

	m := newCompactionManager(repo)
	plan, err := m.PrepareCompaction(t.Context(), 1031, 50)
	if err != nil {
		t.Fatalf("PrepareCompaction: %v", err)
	}
	// plan.MerkleEnvelope stays nil: PrepareCompaction never sets it.

	if err := m.CommitCompaction(t.Context(), 1031, "summary", plan); err != nil {
		t.Fatalf("CommitCompaction: %v", err)
	}

	got, err := bkt.Get(KeyMerkleTree)
	if err != nil {
		t.Fatalf("KeyMerkleTree missing after commit: %v", err)
	}
	if !bytes.Equal(got, existing) {
		t.Errorf("KeyMerkleTree = %q, want %q (nil envelope must preserve stored value)",
			string(got), string(existing))
	}
}

func TestCommitCompaction_AtomicWriteFailure_LeavesPreviousState(t *testing.T) {
	inner := NewMockContextBucket()
	storeNHistory(t, inner, 6)
	repo := &fixedCtxRepo{
		MockRepository: NewMockRepository(),
		bucket:         &commitFailBucket{MockContextBucket: inner},
	}

	logger, obs := newTestLogger()
	m := &manager{
		repo:   repo,
		opts:   defaultOptions(),
		logger: logger,
	}
	plan, err := m.PrepareCompaction(t.Context(), 1032, 50)
	if err != nil {
		t.Fatalf("PrepareCompaction: %v", err)
	}
	root, leaves, err := computeContextMerkle("SP", "", "", nil, "")
	if err != nil {
		t.Fatalf("computeContextMerkle: %v", err)
	}
	envelope, err := encodeMerkleEnvelope(root, leaves)
	if err != nil {
		t.Fatalf("encodeMerkleEnvelope: %v", err)
	}
	plan.MerkleEnvelope = envelope

	if err := m.CommitCompaction(t.Context(), 1032, "summary", plan); err == nil {
		t.Fatal("expected atomic commit failure to propagate")
	}

	if _, getErr := inner.Get(KeyCompactedContext); getErr == nil {
		t.Fatal("compacted_context must not be written when the atomic switch fails")
	}
	if _, getErr := inner.Get(KeyMerkleTree); getErr == nil {
		t.Fatal("merkle baseline must not be written when the atomic switch fails")
	}
	stored, err := inner.GetCurrentContext("")
	if err != nil {
		t.Fatalf("GetCurrentContext: %v", err)
	}
	if len(stored) != 6 {
		t.Fatalf("history length = %d, want 6 (unchanged)", len(stored))
	}
	if hasLogMessage(obs.All(), "context archived after compaction") {
		t.Fatal("archive must not run after a failed commit")
	}
}

// --- Regression Lock 12b: No double compaction (relies on the per-chat lock) ---

func TestCommitCompaction_NoDoubleCompaction(t *testing.T) {
	rulesDir := t.TempDir()
	ruleFile := filepath.Join(rulesDir, "r1.md")
	if err := os.WriteFile(ruleFile, []byte("v1"), 0644); err != nil {
		t.Fatalf("write rule: %v", err)
	}

	repo := newInstrumentedRepository(0)
	bkt, _ := repo.GetCtxBucket("1018")
	inner := bkt.(*instrumentedBucket).MockContextBucket
	if err := inner.StoreAndSwitchContext("",
		[]*models.Message{{Role: "user", Text: "history"}}); err != nil {
		t.Fatalf("seed history: %v", err)
	}
	// Pre-seed a stale merkle envelope so Build's merkle gate detects a root
	// mismatch and returns PendingCompaction on the first call. Built from
	// deliberately different static-context components than the manager uses.
	staleRoot, staleLeaves, err := computeContextMerkle("STALE_SYSTEM_PROMPT", "", "", nil, "")
	if err != nil {
		t.Fatalf("compute stale merkle root: %v", err)
	}
	staleEnvelope, err := encodeMerkleEnvelope(staleRoot, staleLeaves)
	if err != nil {
		t.Fatalf("encode stale merkle envelope: %v", err)
	}
	if err := inner.Set(KeyMerkleTree, staleEnvelope); err != nil {
		t.Fatalf("seed stale merkle envelope: %v", err)
	}

	m := newCompactionManager(repo, WithRulesDir(rulesDir), WithEnableMerkleCompaction(true))

	const N = 5
	var wg sync.WaitGroup
	var storeCount atomic.Int64
	for range N {
		wg.Add(1)
		go func() {
			defer wg.Done()
			ctx := context.Background()
			result, err := m.Build(ctx, 1018)
			if err != nil {
				t.Errorf("Build error: %v", err)
				return
			}
			if result.Status == BuildStatusPendingCompaction {
				// Simulate the caller path: summarize head, then commit.
				// Plans built before an earlier concurrent commit are stale
				// and must fail without writing; exactly one commit succeeds.
				if err := m.CommitCompaction(ctx, 1018, "summary",
					result.PendingCompaction); err != nil {
					if !strings.Contains(err.Error(), "stale compaction") {
						t.Errorf("CommitCompaction error: %v", err)
					}
					return
				}
				storeCount.Add(1)
			}
		}()
	}
	wg.Wait()

	if got := storeCount.Load(); got != 1 {
		t.Errorf("expected exactly 1 StoreAndSwitchContext via CommitCompaction, got %d", got)
	}
}

// --- Cycle 13: CompactContextWithPinnedMemory ---

func TestCompactContextWithPinnedMemory_Success(t *testing.T) {
	repo := NewMockRepository()
	bktRaw, _ := repo.GetCtxBucket("1019")
	bkt := bktRaw.(*MockContextBucket)
	storeNHistory(t, bkt, 10)

	m := newCompactionManager(repo)

	plan, err := m.CompactContextWithPinnedMemory(t.Context(), 1019, "PINNED DATA")
	if err != nil {
		t.Fatalf("CompactContextWithPinnedMemory error: %v", err)
	}
	if plan == nil {
		t.Fatal("plan is nil")
	}
	if _, err := bkt.Get(KeyPinnedMemory); err == nil {
		t.Fatal("pinned memory must not be written before the atomic commit")
	}

	if err := m.CommitCompaction(t.Context(), 1019, "summary", plan); err != nil {
		t.Fatalf("CommitCompaction error: %v", err)
	}
	got, err := bkt.Get(KeyPinnedMemory)
	if err != nil {
		t.Fatalf("KeyPinnedMemory not stored: %v", err)
	}
	if string(got) != "PINNED DATA" {
		t.Errorf("KeyPinnedMemory = %q, want %q", string(got), "PINNED DATA")
	}

	// Default PinnedCompactionPercentage is 82: 10 * 82 / 100 = 8 in head.
	if plan.Percentage != 82 {
		t.Errorf("plan.Percentage = %d, want 82 (PinnedCompactionPercentage default)", plan.Percentage)
	}
	if len(plan.Head) != 8 {
		t.Errorf("len(plan.Head) = %d, want 8", len(plan.Head))
	}
}

func TestCompactContextWithPinnedMemory_EmptyHistory(t *testing.T) {
	repo := NewMockRepository()
	m := newCompactionManager(repo)

	plan, err := m.CompactContextWithPinnedMemory(t.Context(), 1020, "memory")
	if err != nil {
		t.Fatalf("CompactContextWithPinnedMemory error: %v", err)
	}
	if plan == nil {
		t.Fatal("plan is nil")
	}
	if plan.Head != nil {
		t.Errorf("plan.Head = %v, want nil for empty history", plan.Head)
	}
	if plan.Tail != nil {
		t.Errorf("plan.Tail = %v, want nil for empty history", plan.Tail)
	}

	// pinned_memory is applied through the atomic commit, even for empty history.
	if err := m.CommitCompaction(t.Context(), 1020, "summary", plan); err != nil {
		t.Fatalf("CommitCompaction error: %v", err)
	}
	bktRaw, _ := repo.GetCtxBucket("1020")
	bkt := bktRaw.(*MockContextBucket)
	got, _ := bkt.Get(KeyPinnedMemory)
	if string(got) != "memory" {
		t.Errorf("KeyPinnedMemory = %q, want %q", string(got), "memory")
	}
}
